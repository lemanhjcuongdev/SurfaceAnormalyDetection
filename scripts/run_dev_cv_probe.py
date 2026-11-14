"""Development-only cross-validated probe of one PatchCore input variant (protocol D-145).

Same folds, data and model settings as `run_dev_cv_calibration.py` (D-143), but the input view
and size can change. Out-of-fold scores are compared, paired by image, with a reference run
(by default the ROI 256 x 256 run of D-144) using a cluster bootstrap over samples. Test
sessions S08/S09 are never read. Results describe the development data only and do not select
any configuration for the locked test.
"""

from __future__ import annotations

import argparse
import csv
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
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "internal_dev_cv_v3.yaml")
    parser.add_argument("--mode", choices=["roi", "full_frame"], required=True)
    parser.add_argument("--input-size", type=int, nargs=2, metavar=("H", "W"), default=[256, 256])
    parser.add_argument("--reference", type=Path, default=ROOT / "runs" / "internal_dev_cv_v3" / "20261112-cv01" / "oof_scores.csv")
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()

    import torch

    from run_dev_cv_calibration import assign_folds, d_scores, select_development
    from run_internal_experiment import (cluster_bootstrap, fit_and_score, image_metrics, load_view, read_csv,
                                         sha256_file, to_tensor, write_rows)

    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    base = yaml.safe_load((ROOT / config["base_config"]).read_text(encoding="utf-8"))
    split_dir = ROOT / config["split_dir"]
    ci, k, seed = config["confidence_interval"], config["folds"]["k"], config["seed"]
    if args.run_dir.exists() and any(args.run_dir.iterdir()):
        raise FileExistsError(f"Run directory must be empty: {args.run_dir}")

    metadata = {r["image_id"]: r for r in read_csv(split_dir / "metadata.csv")}
    split_of = {r["image_id"]: r["split"] for r in read_csv(split_dir / "assignments.csv")}
    ok_ids, ng_ids = select_development(metadata, split_of, config)
    sample_of = {i: metadata[i]["sample_id"] for i in ok_ids + ng_ids}
    ok_counts: dict[str, int] = {}
    ng_counts: dict[str, int] = {}
    for i in ok_ids:
        ok_counts[sample_of[i]] = ok_counts.get(sample_of[i], 0) + 1
    for i in ng_ids:
        ng_counts[sample_of[i]] = ng_counts.get(sample_of[i], 0) + 1
    fold_of_sample = assign_folds(ok_counts, ng_counts, k)

    reference = {r["image_id"]: r for r in read_csv(args.reference)}
    if set(reference) != set(ok_ids + ng_ids):
        raise SystemExit("Reference run covers different images.")
    if any(int(reference[i]["fold"]) != fold_of_sample[sample_of[i]] for i in reference):
        raise SystemExit("Reference run used different folds.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.run_dir.mkdir(parents=True)
    meta: dict[str, Any] = {
        "status": "running", "started_at_utc": datetime.now(timezone.utc).isoformat(), "protocol": "D-145",
        "command": [sys.executable, *sys.argv], "config_sha256": sha256_file(args.config),
        "mode": args.mode, "input_size": args.input_size, "reference": str(args.reference),
        "reference_sha256": sha256_file(args.reference), "test_sessions_loaded": False,
        "device": str(device), "cuda_device": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
    }
    meta_path = args.run_dir / "run_metadata.json"
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    size = tuple(args.input_size)
    roi = base["variants"]["B"]["roi"] if args.mode == "roi" else None
    tensors = {i: to_tensor(load_view(Path(metadata[i]["image_path"]), args.mode, roi), size) for i in ok_ids + ng_ids}

    oof: dict[str, tuple[float, float]] = {}
    timing = {}
    for f in range(k):
        train = [tensors[i] for i in ok_ids if fold_of_sample[sample_of[i]] != f]
        held = {"ok": [i for i in ok_ids if fold_of_sample[sample_of[i]] == f],
                "ng": [i for i in ng_ids if fold_of_sample[sample_of[i]] == f]}
        outputs = fit_and_score("patchcore", base, seed, train,
                                {name: [tensors[i] for i in ids] for name, ids in held.items() if ids}, device)
        for name, ids in held.items():
            if ids:
                for image_id, pred, dmax in zip(ids, outputs[name]["scores"], d_scores(outputs[name]["maps"])):
                    oof[image_id] = (float(pred), float(dmax))
        timing[f"fold{f}"] = {"train_images": len(train), "fit_seconds": outputs["fit_seconds"],
                              "memory_bank_shape": outputs.get("memory_bank_shape"), "peak_gpu_bytes": outputs["peak_gpu_bytes"]}
        print(f"fold {f}: fit {outputs['fit_seconds']:.1f}s", flush=True)
    meta["timing"] = timing

    ids = ok_ids + ng_ids
    labels = np.asarray([0] * len(ok_ids) + [1] * len(ng_ids), dtype=np.uint8)
    groups = np.asarray([sample_of[i] for i in ids])
    probe = np.asarray([oof[i][1] for i in ids])
    probe_pred = np.asarray([oof[i][0] for i in ids])
    ref = np.asarray([float(reference[i]["d_score_oof"]) for i in ids])
    write_rows(args.run_dir / "oof_scores.csv", [
        {"image_id": i, "sample_id": sample_of[i], "label": "NG" if labels[n] else "OK",
         "fold": fold_of_sample[sample_of[i]], "pred_score_oof": oof[i][0], "d_score_oof": oof[i][1]}
        for n, i in enumerate(ids)])

    def ranking(scores: np.ndarray) -> dict[str, Any]:
        point = image_metrics(labels, scores, None)
        boot = cluster_bootstrap(groups, lambda idx: image_metrics(labels[idx], scores[idx], None),
                                 ci["resamples"], ci["level"], ci["seed"])
        return {**point, "ci": boot["intervals"]}

    def diff(idx: np.ndarray) -> dict[str, float]:
        a, b = image_metrics(labels[idx], probe[idx], None), image_metrics(labels[idx], ref[idx], None)
        return {key: a[key] - b[key] for key in a}

    paired = cluster_bootstrap(groups, diff, ci["resamples"], ci["level"], ci["seed"])
    summary = {
        "probe_d_score": ranking(probe), "probe_pred_score": ranking(probe_pred), "reference_d_score": ranking(ref),
        "probe_minus_reference": {**diff(np.arange(len(ids))), "ci": paired["intervals"]},
        "ok_median_probe": float(np.median(probe[labels == 0])), "ng_median_probe": float(np.median(probe[labels == 1])),
    }
    (args.run_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    meta.update({"status": "complete", "finished_at_utc": datetime.now(timezone.utc).isoformat()})
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
