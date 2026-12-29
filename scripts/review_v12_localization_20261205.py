"""D-227: reproduce frozen outer-fold scores, then evaluate localization and failures.

Run from the main repository after copying this file there. Never fit or tune on test images.
"""
from __future__ import annotations

import csv
import hashlib
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(r"D:\CUONG\PTIT")
DATA_ROOT = Path(r"D:\CUONG\OneDrive - ptit.edu.vn\PTIT\HK4")
RUN = ROOT / "runs" / "review_v12_20261205_localization"
for p in (ROOT / "src", ROOT / "scripts"):
    sys.path.insert(0, str(p))

import numpy as np
import torch
from anomalib.models.image.patchcore.torch_model import PatchcoreModel
from sklearn.metrics import roc_auc_score

from explore_cv_v3_variants import score_image
from iad_w1.normal_calibration import smooth_map_3x3
from run_internal_cv_v5 import aggregate
from run_internal_experiment import load_mask, load_view, to_tensor
from run_internal_localization_extra import aupro, pro_curves

MANIFEST = ROOT / "data/manifests/internal_v2/metadata_core.csv"
PRED = ROOT / "runs/internal_cv_core/20261126-nested01/per_image.csv"
FAIL = ROOT / "runs/review_v12_20261203/failure_cases.csv"
ARCHIVE = ROOT / "artifacts/archive_v1.1_20261130/models/patchcore_core"


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def choose(manifest, preds, failures):
    masks = {r["image_id"] for r in manifest if r["annotation_path"].strip()}
    fn = {r["image_id"] for r in failures if r["case"] == "FN_q95"}
    fp = {r["image_id"] for r in failures if r["case"] == "FP_q95" and r["fp_rank"] and float(r["fp_rank"]) <= 4}
    if (len(masks), len(fn), len(fp)) != (13, 13, 4):
        raise ValueError(f"Unexpected declared selection counts: {len(masks)}, {len(fn)}, {len(fp)}")
    selected = masks | fn | fp
    if len(selected) != 28 or len({r["image_id"] for r in preds if r["image_id"] in selected}) != 28:
        raise ValueError("Selected IDs are missing, duplicated, or unexpected")
    return masks, fn, fp, selected


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    os.environ["HF_HUB_OFFLINE"] = "1"
    if RUN.exists():
        raise FileExistsError(f"Refusing to overwrite run: {RUN}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA not available; match archived model environment first")
    manifest, preds, failures = read(MANIFEST), read(PRED), read(FAIL)
    mm = {r["image_id"]: r for r in manifest}
    pp = {r["image_id"]: r for r in preds}
    masks, fn, fp, selected = choose(manifest, preds, failures)
    RUN.mkdir(parents=True)
    (RUN / "maps").mkdir()
    log = {"protocol": "D-227", "started_utc": datetime.now(timezone.utc).isoformat(),
           "command": subprocess.list2cmdline(sys.argv), "python": sys.version,
           "platform": platform.platform(), "torch": torch.__version__,
           "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(0),
           "package_versions": {name: importlib.metadata.version(name) for name in
                                ("anomalib", "numpy", "scipy", "scikit-learn", "Pillow", "torchvision")},
           "helper_sha256": {name: digest(ROOT / "scripts" / name) for name in
                              ("explore_cv_v3_variants.py", "run_internal_cv_v5.py", "run_internal_experiment.py",
                               "run_internal_localization_extra.py")},
           "metadata_sha256": digest(MANIFEST), "predictions_sha256": digest(PRED),
           "failure_list_sha256": digest(FAIL), "analysis_script_sha256": digest(Path(__file__)),
           "models": {}, "inputs": {}, "localization_map": "anomalib Gaussian anomaly map followed by existing 3x3 smoothing",
           "aupro": "per-image, 8-connected components, 4096 quantile bins, FPR<=0.30",
           "fitted_or_tuned": False, "status": "running"}
    (RUN / "metadata.json").write_text(json.dumps(log, indent=2), encoding="utf-8")
    device = torch.device("cuda")
    rows, loc = [], []
    for run in range(5):
        matches = list(ARCHIVE.glob(f"run{run}_*"))
        if len(matches) != 1:
            raise ValueError(f"Expected one saved outer model for fold {run}")
        model_dir = matches[0]
        d = json.loads((model_dir / "model.json").read_text(encoding="utf-8"))
        bank_hash = digest(model_dir / "memory_bank.pt")
        if bank_hash != d["memory_bank_sha256"]:
            raise ValueError(f"Memory bank hash mismatch: {model_dir}")
        log["models"][str(run)] = {"description_sha256": digest(model_dir / "model.json"),
                                   "memory_bank_sha256": bank_hash, "size": d["input_size"],
                                   "aggregation": d["aggregation"]}
        model = PatchcoreModel(backbone=d["backbone"], layers=d["layers"], pre_trained=True,
                               num_neighbors=d["num_neighbors"]).to(device)
        model.memory_bank = torch.load(model_dir / "memory_bank.pt", map_location=device, weights_only=True)
        for image_id in sorted(i for i in selected if int(pp[i]["run"]) == run):
            row, meta = pp[image_id], mm[image_id]
            if row["input_size"] != d["size_name"] or row["aggregation"] != d["aggregation"]:
                raise ValueError(f"Model selection differs for {image_id}")
            path = Path(meta["image_path"])
            image_hash = digest(path)
            if image_hash != meta["image_sha256"]:
                raise ValueError(f"Image hash differs for {image_id}")
            view = load_view(path, "roi", d["roi"])
            tensor = to_tensor(view, tuple(d["input_size"]))
            _, _, grid = score_image(model, tensor, device)
            score = aggregate(grid, d["aggregation"])
            stored = float(row["score"])
            relative = abs(score - stored) / max(abs(stored), 1e-12)
            if relative > .001:
                log.update(status="aborted_score_mismatch", mismatch={"image_id": image_id, "relative": relative})
                (RUN / "metadata.json").write_text(json.dumps(log, indent=2), encoding="utf-8")
                raise ValueError(f"Score reproduction gate failed for {image_id}: {relative}")
            with torch.inference_mode():
                patch = torch.as_tensor(grid, device=device).reshape(1, 1, *grid.shape)
                amap = model.anomaly_map_generator(patch, tuple(d["input_size"]))
                amap = smooth_map_3x3(amap.squeeze().cpu().numpy().astype(np.float32))
            gy, gx = np.unravel_index(int(np.argmax(grid)), grid.shape)
            point = {"image_id": image_id, "sample_id": row["sample_id"], "session": row["session"],
                     "run": run, "label": row["label"], "enrolled": row["enrolled"],
                     "mask": image_id in masks, "fn_q95": image_id in fn, "fp_q95_selected": image_id in fp,
                     "score_original": stored, "score_reproduced": score, "relative_deviation": relative,
                     "threshold_q95": float(row["threshold"]), "margin_q95": score - float(row["threshold"]),
                     "grid_row_zero_based": int(gy), "grid_column_zero_based": int(gx),
                     "grid_height": int(grid.shape[0]), "grid_width": int(grid.shape[1])}
            rows.append(point)
            log["inputs"][image_id] = {"image_sha256": image_hash}
            if image_id in masks:
                mask_path = Path(meta["annotation_path"])
                if not mask_path.is_absolute():
                    mask_path = DATA_ROOT / mask_path
                mask = load_mask(mask_path, "roi", d["roi"], tuple(d["input_size"]))
                if not 0 < int(mask.sum()) < mask.size:
                    raise ValueError(f"Mask has no positives or negatives: {image_id}")
                neg, survival, regions = pro_curves(mask[None, ...], amap[None, ...], bins=4096)
                peak = np.unravel_index(int(np.argmax(amap)), amap.shape)
                loc.append({"image_id": image_id, "sample_id": row["sample_id"], "run": run,
                            "enrolled": row["enrolled"], "pixel_auroc": roc_auc_score(mask.ravel(), amap.ravel()),
                            "peak_in_mask": bool(mask[peak]), "aupro_0_30": aupro(neg.sum(0), survival.sum(0), int(regions.sum()), .30),
                            "mask_regions": int(regions.sum()), "mask_pixels": int(mask.sum()),
                            "map_height": int(amap.shape[0]), "map_width": int(amap.shape[1])})
                log["inputs"][image_id]["mask_sha256"] = digest(mask_path)
                np.savez_compressed(RUN / "maps" / f"{image_id}.npz", grid=grid, anomaly_map=amap, mask=mask)
            else:
                np.savez_compressed(RUN / "maps" / f"{image_id}.npz", grid=grid, anomaly_map=amap)
            print(f"checked {image_id}: fold {run}; relative deviation {relative:.3g}", flush=True)
        del model
        torch.cuda.empty_cache()
    if len(rows) != 28 or len(loc) != 13:
        raise ValueError("Unexpected number of processed images")
    write_csv(RUN / "per_image.csv", rows)
    write_csv(RUN / "localization.csv", loc)
    summary = {}
    for label, subset in [("all", loc), ("enrolled", [x for x in loc if x["enrolled"].lower() == "true"]),
                          ("not_enrolled", [x for x in loc if x["enrolled"].lower() != "true"])]:
        summary[label] = {"images": len(subset), "peak_in_mask": sum(x["peak_in_mask"] for x in subset),
                          "median_pixel_auroc": float(np.median([x["pixel_auroc"] for x in subset])),
                          "median_aupro_0_30": float(np.median([x["aupro_0_30"] for x in subset])),
                          "regions": sum(x["mask_regions"] for x in subset)}
    log.update(status="complete", finished_utc=datetime.now(timezone.utc).isoformat(),
               processed=len(rows), max_relative_deviation=max(x["relative_deviation"] for x in rows))
    (RUN / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (RUN / "metadata.json").write_text(json.dumps(log, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
