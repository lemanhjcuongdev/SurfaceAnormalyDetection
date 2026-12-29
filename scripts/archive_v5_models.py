"""Rebuild and save the five PatchCore models of protocol v5 for the defence archive (W10, D-189).

For every run the memory bank of the input size that run chose is rebuilt on the OK images of the three model folds
(same seed and code path as the main run), scored on the calibration and test images of the run, and saved only if
the calibration scores, test scores, thresholds q95/q90 and decisions equal the locked v5 outputs (maximum relative
deviation 1e-6, every decision identical). Nothing is chosen here; no image is displayed.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for extra in (ROOT / "src", ROOT / "scripts"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

import numpy as np
import yaml

from iad_w1.normal_calibration import upper_empirical_quantile

GATE = 1e-6


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "internal_cv_v5.yaml")
    parser.add_argument("--v5-run", type=Path, default=ROOT / "runs" / "internal_cv_v5" / "20261114-run01")
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    import torch
    from anomalib.models.image.patchcore.torch_model import PatchcoreModel

    from explore_cv_v3_variants import build_memory_bank, score_image
    from run_internal_cv_v3 import run_roles
    from run_internal_cv_v5 import aggregate
    from run_internal_experiment import load_view, read_csv, sha256_file, to_tensor, write_rows
    from run_internal_robustness import relative_difference
    from run_public_baseline import set_seed

    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    v3 = yaml.safe_load((ROOT / config["v3_config"]).read_text(encoding="utf-8"))
    base = yaml.safe_load((ROOT / v3["base_config"]).read_text(encoding="utf-8"))
    k, seed, params = v3["folds"]["k"], v3["seed"], config["model"]
    roi = base["variants"]["B"]["roi"]
    sizes = {n: tuple(v) for n, v in config["candidates"]["input_sizes"].items()}
    if args.out_dir.exists() and any(args.out_dir.iterdir()):
        raise FileExistsError(f"Output directory must be empty: {args.out_dir}")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    metadata = {r["image_id"]: r for r in read_csv(ROOT / v3["metadata"])}
    per_image = {r["image_id"]: r for r in read_csv(args.v5_run / "per_image.csv")}
    folds = {r["sample_id"]: int(r["fold"]) for r in read_csv(args.v5_run / "folds.csv")}
    runs = {int(r["run"]): r for r in read_csv(args.v5_run / "runs.csv")}
    ids = sorted(metadata)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    q95, q90 = config["threshold_rule"]["quantile"], config["secondary_quantile"]
    summary = []
    for r in range(k):
        test_f, cal_f, model_fs = run_roles(r, k)
        name, agg = runs[r]["chosen_input_size"], runs[r]["chosen_aggregation"]
        size = sizes[name]
        model_ids = [i for i in ids if folds[metadata[i]["sample_id"]] in model_fs and metadata[i]["label"] == "OK"]
        saved = np.load(args.v5_run / f"run{r}_scores.npz")
        cal_ids, test_ids = [str(i) for i in saved["cal_ids"]], [str(i) for i in saved["test_ids"]]
        tensor = lambda i, size=size: to_tensor(load_view(Path(metadata[i]["image_path"]), "roi", roi), size)  # noqa: E731
        set_seed(seed)
        model = PatchcoreModel(backbone=params["backbone"], layers=params["layers"], pre_trained=True,
                               num_neighbors=params["num_neighbors"]).to(device)
        t0 = datetime.now(timezone.utc)
        info = build_memory_bank(model, [tensor(i) for i in model_ids], params["coreset_sampling_ratio"], device)
        fit_seconds = (datetime.now(timezone.utc) - t0).total_seconds()
        cal = np.asarray([aggregate(score_image(model, tensor(i), device)[2], agg) for i in cal_ids])
        test = np.asarray([aggregate(score_image(model, tensor(i), device)[2], agg) for i in test_ids])
        ref_cal = np.asarray(saved[f"{name}_{agg}_cal"], dtype=np.float64)
        ref_test = np.asarray(saved[f"{name}_{agg}_test"], dtype=np.float64)
        dev_cal, dev_test = relative_difference(cal, ref_cal), relative_difference(test, ref_test)
        t95, t90 = float(upper_empirical_quantile(cal, q95)), float(upper_empirical_quantile(cal, q90))
        thr_ok = abs(t95 - float(runs[r]["threshold_run"])) / float(runs[r]["threshold_run"]) <= GATE and \
            abs(t90 - float(runs[r]["threshold_run_q2"])) / float(runs[r]["threshold_run_q2"]) <= GATE
        dec_ok = all((s > t95) == (per_image[i]["alert"] == "1") and (s > t90) == (per_image[i]["alert_q2"] == "1")
                     for i, s in zip(test_ids, test))
        ok = dev_cal <= GATE and dev_test <= GATE and thr_ok and dec_ok
        print(f"run {r}: {name} {agg}, bank {info['memory_bank']}, fit {fit_seconds:.0f}s, deviation cal {dev_cal:.2e} test {dev_test:.2e},"
              f" thresholds {'ok' if thr_ok else 'DIFFER'}, decisions {'ok' if dec_ok else 'DIFFER'} -> {'PASS' if ok else 'FAIL'}", flush=True)
        if not ok:
            raise SystemExit(f"Run {r}: gate failed, nothing more is saved.")
        folder = args.out_dir / f"run{r}_{name}_{agg}"
        folder.mkdir()
        torch.save(model.memory_bank.cpu(), folder / "memory_bank.pt")
        description = {
            "purpose": "frozen model of protocol v5, run %d (input size and aggregation chosen by nested selection)" % r,
            "protocol": config["protocol"], "source_run": str(args.v5_run), "run": r, "test_fold": test_f, "calibration_fold": cal_f,
            "model_folds": model_fs, "input_size": list(size), "size_name": name, "aggregation": agg, "roi": roi,
            "backbone": params["backbone"], "layers": params["layers"], "num_neighbors": params["num_neighbors"],
            "coreset_sampling_ratio": params["coreset_sampling_ratio"], "seed": seed, "memory_bank": info["memory_bank"],
            "thresholds": {"q95": t95, "q90": t90}, "model_images": len(model_ids), "calibration_images": len(cal_ids),
            "test_images": len(test_ids), "gate": {"max_relative_deviation_calibration": dev_cal, "max_relative_deviation_test": dev_test,
                                                   "thresholds_identical": thr_ok, "decisions_identical": dec_ok},
            "fit_seconds": fit_seconds, "config_sha256": sha256_file(args.config), "metadata_sha256": sha256_file(ROOT / v3["metadata"]),
            "memory_bank_sha256": sha256_file(folder / "memory_bank.pt"), "torch": torch.__version__, "device": str(device),
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "how_to_load": "torch.load(memory_bank.pt) -> PatchcoreModel(...).memory_bank; score = aggregation of the nearest-neighbour patch grid "
                           "(scripts/explore_cv_v3_variants.score_image + run_internal_cv_v5.aggregate)"}
        (folder / "model.json").write_text(json.dumps(description, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        summary.append({"run": r, "size": name, "aggregation": agg, "memory_bank": str(info["memory_bank"]), "deviation_calibration": dev_cal,
                        "deviation_test": dev_test, "thresholds_identical": thr_ok, "decisions_identical": dec_ok})
        del model
        torch.cuda.empty_cache()
    write_rows(args.out_dir / "gate_summary.csv", summary)
    print("all five models saved")


if __name__ == "__main__":
    main()
