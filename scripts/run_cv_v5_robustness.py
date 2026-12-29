"""Digital stress test on the v5 settings (protocol D-172): RQ4 for the main result, without new captures.

For each of the five runs the PatchCore memory bank is rebuilt at the input size that run chose in
the v5 main run (D-158), on the same model images with the same seed. A reproduction gate checks
that the nominal test scores match the main run. Test images are then perturbed with the eleven
conditions of D-116 on the full frame before ROI crop and resize, aggregated with the run's chosen
rule and compared with the run's frozen q95 and q90 thresholds. Nothing is fitted on perturbed
images and nothing is selected from them.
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
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "internal_cv_v5.yaml")
    parser.add_argument("--conditions", type=Path, default=ROOT / "configs" / "internal_robustness_v2.yaml")
    parser.add_argument("--cv-run", type=Path, required=True, help="v5 main run directory")
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    import torch
    from anomalib.models.image.patchcore.torch_model import PatchcoreModel
    from PIL import Image, ImageOps

    from explore_cv_v3_variants import build_memory_bank, score_image
    from run_internal_cv_v3 import operating, run_roles
    from run_internal_cv_v5 import aggregate, auroc
    from run_internal_experiment import cluster_bootstrap, read_csv, sha256_file, to_tensor, write_rows
    from run_internal_robustness import crop_view, perturb_image, relative_difference
    from run_public_baseline import set_seed

    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    v3 = yaml.safe_load((ROOT / config["v3_config"]).read_text(encoding="utf-8"))
    base = yaml.safe_load((ROOT / v3["base_config"]).read_text(encoding="utf-8"))
    stress = yaml.safe_load(args.conditions.read_text(encoding="utf-8"))
    conditions, gate = stress["conditions"], stress["reproduction_gate"]["max_relative_difference"]
    k, seed, ci = v3["folds"]["k"], v3["seed"], v3["confidence_interval"]
    params, roi = config["model"], base["variants"]["B"]["roi"]
    sizes = {n: tuple(v) for n, v in config["candidates"]["input_sizes"].items()}
    if args.out_dir.exists() and any(args.out_dir.iterdir()):
        raise FileExistsError(f"Output directory must be empty: {args.out_dir}")

    metadata = {r["image_id"]: r for r in read_csv(ROOT / v3["metadata"])}
    per_image = {r["image_id"]: r for r in read_csv(args.cv_run / "per_image.csv")}
    folds = {r["sample_id"]: int(r["fold"]) for r in read_csv(args.cv_run / "folds.csv")}
    runs = {int(r["run"]): r for r in read_csv(args.cv_run / "runs.csv")}
    ids = sorted(metadata)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out_dir.mkdir(parents=True)
    meta: dict[str, Any] = {"status": "running", "started_at_utc": datetime.now(timezone.utc).isoformat(), "protocol": "D-172",
                            "cv_run": str(args.cv_run), "per_image_sha256": sha256_file(args.cv_run / "per_image.csv"),
                            "conditions": conditions, "command": [sys.executable, *sys.argv], "device": str(device)}
    meta_path = args.out_dir / "run_metadata.json"

    def save_meta() -> None:
        meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    save_meta()

    def full_frame(image_id: str) -> np.ndarray:
        with Image.open(Path(metadata[image_id]["image_path"])) as image:
            return np.asarray(ImageOps.exif_transpose(image).convert("RGB"))

    scores: dict[str, dict[str, float]] = {c: {} for c in conditions}
    gate_rows = []
    for r in range(k):
        test_f, _, model_fs = run_roles(r, k)
        name, agg = runs[r]["chosen_input_size"], runs[r]["chosen_aggregation"]
        size = sizes[name]
        model_ids = [i for i in ids if folds[metadata[i]["sample_id"]] in model_fs and metadata[i]["label"] == "OK"]
        test_ids = [i for i in ids if folds[metadata[i]["sample_id"]] == test_f]
        if int(runs[r]["model_images"]) != len(model_ids) or int(runs[r]["test_images"]) != len(test_ids):
            raise SystemExit(f"Run {r}: image counts differ from the main run")

        def roi_tensor(rgb: np.ndarray, size=size):
            return to_tensor(crop_view(Image.fromarray(rgb), "roi", roi).copy(), size)

        set_seed(seed)
        model = PatchcoreModel(backbone=params["backbone"], layers=params["layers"], pre_trained=True,
                               num_neighbors=params["num_neighbors"]).to(device)
        build_memory_bank(model, [roi_tensor(full_frame(i)) for i in model_ids], params["coreset_sampling_ratio"], device)
        for i in test_ids:
            rgb = full_frame(i)
            for c, spec in conditions.items():
                tensor = roi_tensor(rgb if c == "nominal" else perturb_image(rgb, spec))
                scores[c][i] = aggregate(score_image(model, tensor, device)[2], agg)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
        deviation = relative_difference(np.asarray([scores["nominal"][i] for i in test_ids]),
                                        np.asarray([float(per_image[i]["score"]) for i in test_ids]))
        gate_rows.append({"run": r, "input_size": name, "aggregation": agg, "max_rel_diff": deviation, "pass": bool(deviation <= gate)})
        print(f"run {r}: {name} {agg}, gate {deviation:.2e}", flush=True)
        if deviation > gate:
            meta.update({"status": "stopped_reproduction_gate", "gate": gate_rows})
            save_meta()
            raise SystemExit("Reproduction gate failed")
    write_rows(args.out_dir / "reproduction_gate.csv", gate_rows)

    labels = np.asarray([1 if metadata[i]["label"] == "NG" else 0 for i in ids], dtype=np.uint8)
    groups = np.asarray([metadata[i]["sample_id"] for i in ids])
    enrolled = np.asarray([per_image[i]["enrolled"] == "True" for i in ids])
    thr = np.asarray([float(per_image[i]["threshold"]) for i in ids])
    thr2 = np.asarray([float(per_image[i]["threshold_q2"]) for i in ids])
    nominal_margin = np.asarray([scores["nominal"][i] for i in ids]) - thr
    rows = []
    for c in conditions:
        s = np.asarray([scores[c][i] for i in ids])
        margin = s - thr
        for subset, mask in (("enrolled", enrolled), ("all", np.ones(len(ids), bool))):
            idx = np.flatnonzero(mask)
            point = auroc(labels[idx], margin[idx])
            nominal_point = auroc(labels[idx], nominal_margin[idx])

            def diff(j: np.ndarray, margin=margin, idx=idx) -> dict[str, float]:
                jj = idx[j]
                return {"d": auroc(labels[jj], margin[jj]) - auroc(labels[jj], nominal_margin[jj])}

            boot = cluster_bootstrap(groups[idx], diff, ci["resamples"], ci["level"], ci["seed"])
            o95 = operating(labels[idx], (s[idx] > thr[idx]).astype(np.uint8))
            o90 = operating(labels[idx], (s[idx] > thr2[idx]).astype(np.uint8))
            rows.append({"condition": c, "subset": subset, "margin_auroc": point, "delta_vs_nominal": point - nominal_point,
                         "delta_ci_low": boot["intervals"]["d"][0], "delta_ci_high": boot["intervals"]["d"][1],
                         "ng": int(labels[idx].sum()), "ok": int((labels[idx] == 0).sum()),
                         "tp_q95": o95["tp"], "fp_q95": o95["fp"], "tp_q90": o90["tp"], "fp_q90": o90["fp"]})
    write_rows(args.out_dir / "per_condition.csv", rows)
    write_rows(args.out_dir / "per_image_scores.csv", [{"image_id": i, **{c: scores[c][i] for c in conditions}} for i in ids])
    meta.update({"status": "complete", "finished_at_utc": datetime.now(timezone.utc).isoformat(), "gate": gate_rows})
    save_meta()
    for row in rows:
        if row["subset"] == "enrolled":
            print(row["condition"], round(row["margin_auroc"], 3), round(row["delta_vs_nominal"], 3),
                  f"[{row['delta_ci_low']:.3f}; {row['delta_ci_high']:.3f}]",
                  f"q95 {row['tp_q95']}/{row['ng']} {row['fp_q95']}/{row['ok']}", f"q90 {row['tp_q90']}/{row['ng']} {row['fp_q90']}/{row['ok']}")


if __name__ == "__main__":
    main()
