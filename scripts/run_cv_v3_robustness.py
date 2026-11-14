"""Digital stress test for protocol D-151 (colour-stratified rotation): RQ4 without new captures.

For each of the five runs the PatchCore (D) and PaDiM (E) models are rebuilt on the same model
images with the same seed; a reproduction gate checks that the nominal test scores match the main
run. Test images are then perturbed with the eleven conditions of D-116 (brightness, uneven light,
shift, rotation) on the full frame before ROI crop and resize, and scored with the frozen per-run
thresholds. Nothing is fitted on perturbed images and nothing is selected from them.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
for extra in (ROOT / "src", ROOT / "scripts"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

import numpy as np
import yaml


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "internal_cv_v3.yaml")
    parser.add_argument("--conditions", type=Path, default=ROOT / "configs" / "internal_robustness_v2.yaml")
    parser.add_argument("--cv-run", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    import torch
    from PIL import Image, ImageOps

    from run_dev_cv_calibration import d_scores
    from run_internal_cv_v3 import S06, operating, run_roles  # noqa: F401  (S06 documents the shared rule)
    from run_internal_experiment import cluster_bootstrap, fit_and_score, image_metrics, read_csv, sha256_file, to_tensor, write_rows
    from run_internal_robustness import crop_view, perturb_image, relative_difference

    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    base = yaml.safe_load((ROOT / config["base_config"]).read_text(encoding="utf-8"))
    conditions = yaml.safe_load(args.conditions.read_text(encoding="utf-8"))["conditions"]
    gate = yaml.safe_load(args.conditions.read_text(encoding="utf-8"))["reproduction_gate"]["max_relative_difference"]
    k, seed, ci = config["folds"]["k"], config["seed"], config["confidence_interval"]
    roi, size = base["variants"]["B"]["roi"], tuple(base["input_size"])
    if args.out_dir.exists() and any(args.out_dir.iterdir()):
        raise FileExistsError(f"Output directory must be empty: {args.out_dir}")

    metadata = {r["image_id"]: r for r in read_csv(ROOT / config["metadata"])}
    per_image = {r["image_id"]: r for r in read_csv(args.cv_run / "per_image.csv")}
    folds = {r["sample_id"]: int(r["fold"]) for r in read_csv(args.cv_run / "folds.csv")}
    runs = {int(r["run"]): r for r in read_csv(args.cv_run / "runs.csv")}
    ids = sorted(metadata)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out_dir.mkdir(parents=True)
    meta: dict[str, Any] = {"status": "running", "started_at_utc": datetime.now(timezone.utc).isoformat(), "protocol": "D-151 (RQ4)",
                            "cv_run": str(args.cv_run), "per_image_sha256": sha256_file(args.cv_run / "per_image.csv"),
                            "conditions": conditions, "command": [sys.executable, *sys.argv], "device": str(device)}
    meta_path = args.out_dir / "run_metadata.json"
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    def full_frame(image_id: str) -> np.ndarray:
        with Image.open(Path(metadata[image_id]["image_path"])) as image:
            return np.asarray(ImageOps.exif_transpose(image).convert("RGB"))

    def roi_tensor(rgb: np.ndarray):
        return to_tensor(crop_view(Image.fromarray(rgb), "roi", roi).copy(), size)

    nominal = {i: roi_tensor(full_frame(i)) for i in ids}
    scores: dict[str, dict[str, dict[str, float]]] = {v: {c: {} for c in conditions} for v in "DE"}
    gate_rows = []
    for r in range(k):
        test_f, _, model_fs = run_roles(r, k)
        model_ids = [i for i in ids if folds[metadata[i]["sample_id"]] in model_fs and metadata[i]["label"] == "OK"]
        test_ids = [i for i in ids if folds[metadata[i]["sample_id"]] == test_f]
        if int(runs[r]["model_images"]) != len(model_ids) or int(runs[r]["test_images"]) != len(test_ids):
            raise SystemExit(f"Run {r}: image counts differ from the main run")
        sets: dict[str, list] = {c: [] for c in conditions}
        for i in test_ids:
            rgb = full_frame(i)
            for c, spec in conditions.items():
                sets[c].append(nominal[i] if c == "nominal" else roi_tensor(perturb_image(rgb, spec)))
        model_tensors = [nominal[i] for i in model_ids]
        pc = fit_and_score("patchcore", base, seed, model_tensors, sets, device)
        pd = fit_and_score("padim", base, seed, model_tensors, sets, device)
        for c in conditions:
            for n, i in enumerate(test_ids):
                scores["D"][c][i] = float(d_scores(pc[c]["maps"][n:n + 1])[0])
                scores["E"][c][i] = float(pd[c]["scores"][n])
        dev_d = relative_difference(np.asarray([scores["D"]["nominal"][i] for i in test_ids]),
                                    np.asarray([float(per_image[i]["score_D"]) for i in test_ids]))
        dev_e = relative_difference(np.asarray([scores["E"]["nominal"][i] for i in test_ids]),
                                    np.asarray([float(per_image[i]["score_E"]) for i in test_ids]))
        gate_rows.append({"run": r, "max_rel_diff_D": dev_d, "max_rel_diff_E": dev_e, "pass": bool(max(dev_d, dev_e) <= gate)})
        print(f"run {r}: gate D {dev_d:.2e} E {dev_e:.2e}", flush=True)
        if max(dev_d, dev_e) > gate:
            meta["status"] = "stopped_reproduction_gate"
            meta["gate"] = gate_rows
            meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            raise SystemExit("Reproduction gate failed")
    write_rows(args.out_dir / "reproduction_gate.csv", gate_rows)

    labels = np.asarray([1 if metadata[i]["label"] == "NG" else 0 for i in ids], dtype=np.uint8)
    groups = np.asarray([metadata[i]["sample_id"] for i in ids])
    enrolled = np.asarray([per_image[i]["enrolled"] == "True" for i in ids])
    thresholds = {v: np.asarray([float(per_image[i][f"threshold_{v}"]) for i in ids]) for v in "DE"}
    rows = []
    for v in "DE":
        base_scores = np.asarray([scores[v]["nominal"][i] for i in ids])
        for c in conditions:
            s = np.asarray([scores[v][c][i] for i in ids])
            for subset, mask in (("enrolled", enrolled), ("all", np.ones(len(ids), bool))):
                idx = np.flatnonzero(mask)
                point = image_metrics(labels[idx], s[idx], None)["image_auroc"]

                def diff(j: np.ndarray, s=s, idx=idx) -> dict[str, float]:
                    jj = idx[j]
                    return {"d": image_metrics(labels[jj], s[jj], None)["image_auroc"]
                            - image_metrics(labels[jj], base_scores[jj], None)["image_auroc"]}

                boot = cluster_bootstrap(groups[idx], diff, ci["resamples"], ci["level"], ci["seed"])
                o = operating(labels[idx], (s[idx] > thresholds[v][idx]).astype(np.uint8))
                rows.append({"variant": v, "condition": c, "subset": subset, "image_auroc": point,
                             "delta_vs_nominal": point - image_metrics(labels[idx], base_scores[idx], None)["image_auroc"],
                             "delta_ci_low": boot["intervals"]["d"][0], "delta_ci_high": boot["intervals"]["d"][1],
                             "tp": o["tp"], "ng": int(labels[idx].sum()), "fp": o["fp"], "ok": int((labels[idx] == 0).sum())})
    write_rows(args.out_dir / "per_condition.csv", rows)
    write_rows(args.out_dir / "per_image_scores.csv", [
        {"image_id": i, **{f"{v}__{c}": scores[v][c][i] for v in "DE" for c in conditions}} for i in ids])
    meta.update({"status": "complete", "finished_at_utc": datetime.now(timezone.utc).isoformat(), "gate": gate_rows})
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for row in rows:
        if row["subset"] == "enrolled":
            print(row["variant"], row["condition"], round(row["image_auroc"], 3), round(row["delta_vs_nominal"], 3),
                  f"{row['tp']}/{row['ng']}", f"{row['fp']}/{row['ok']}")


if __name__ == "__main__":
    main()
