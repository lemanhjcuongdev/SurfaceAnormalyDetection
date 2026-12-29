"""Build the frozen model of the on-premise prototype (D-169): run 0 of protocol v5, nothing re-chosen.

PatchCore at 336 x 512 on the OK images of the three model folds of run 0. The selected run supplies the
patch-score aggregation. The OK images of its calibration fold supply q95 and q90.
Reproduction gate: calibration scores and thresholds must match the saved v5 run (relative deviation <= 0.1%).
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
from prototype_core import image_score

RUN, SIZE_NAME = 0, "R512"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "internal_cv_v5.yaml")
    parser.add_argument("--v5-run", type=Path, default=ROOT / "runs" / "internal_cv_v5" / "20261114-run01")
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    import torch
    from anomalib.models.image.patchcore.torch_model import PatchcoreModel

    from explore_cv_v3_variants import build_memory_bank, score_image
    from run_internal_cv_v3 import S06, assign_colour_folds, primary_colours, run_roles
    from run_internal_experiment import load_view, read_csv, sha256_file, to_tensor
    from run_internal_failure_analysis import registry_rows
    from run_public_baseline import set_seed

    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    v3 = yaml.safe_load((ROOT / config["v3_config"]).read_text(encoding="utf-8"))
    base = yaml.safe_load((ROOT / v3["base_config"]).read_text(encoding="utf-8"))
    k, seed, unknown = v3["folds"]["k"], v3["seed"], v3["unknown_colour"]
    size = tuple(config["candidates"]["input_sizes"][SIZE_NAME])
    q, q2 = config["threshold_rule"]["quantile"], config["secondary_quantile"]
    params, roi = config["model"], base["variants"]["B"]["roi"]
    if args.out_dir.exists() and any(args.out_dir.iterdir()):
        raise FileExistsError(f"Output directory must be empty: {args.out_dir}")

    meta_path, reg_path = ROOT / v3["metadata"], ROOT / v3["registry"]
    metadata = {r["image_id"]: r for r in read_csv(meta_path)}
    registry = registry_rows(reg_path)
    ids = sorted(metadata)
    ok_colours: dict[str, list[str]] = {}
    for i in ids:
        if metadata[i]["label"] == "OK":
            ok_colours.setdefault(metadata[i]["sample_id"], []).append(registry[i]["color_finish"])
    primary = primary_colours(ok_colours)
    colour_of = {i: registry[i]["color_finish"] if metadata[i]["label"] == "OK" else primary.get(metadata[i]["sample_id"], unknown)
                 for i in ids}
    samples: dict[str, tuple[str, int, int]] = {}
    for i in ids:
        s = metadata[i]["sample_id"]
        colour, n_ok, n_ng = samples.get(s, (primary.get(s, unknown), 0, 0))
        samples[s] = (colour, n_ok + (metadata[i]["label"] == "OK"), n_ng + (metadata[i]["label"] == "NG"))
    fold_of = assign_colour_folds(samples, k)
    if fold_of != {r["sample_id"]: int(r["fold"]) for r in read_csv(args.v5_run / "folds.csv")}:
        raise SystemExit("Folds differ from the v5 run.")

    test_f, cal_f, model_fs = run_roles(RUN, k)
    in_folds = lambda folds: [i for i in ids if fold_of[metadata[i]["sample_id"]] in folds]  # noqa: E731
    model_ids = [i for i in in_folds(model_fs) if metadata[i]["label"] == "OK"]
    model_colours = sorted({colour_of[i] for i in model_ids})
    cal_ids = [i for i in in_folds([cal_f]) if metadata[i]["label"] == "OK"
               and metadata[i]["capture_session"] != S06 and colour_of[i] in model_colours]
    chosen = next(r for r in read_csv(args.v5_run / "runs.csv") if int(r["run"]) == RUN)
    if chosen["chosen_input_size"] != SIZE_NAME:
        raise SystemExit(f"Run {RUN} chose {chosen['chosen_input_size']}; the prototype serves {SIZE_NAME} only.")
    aggregation = chosen["chosen_aggregation"]
    saved = np.load(args.v5_run / f"run{RUN}_scores.npz")
    if list(saved["cal_ids"]) != cal_ids:
        raise SystemExit("Calibration images differ from the v5 run.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tensor = lambda i: to_tensor(load_view(Path(metadata[i]["image_path"]), "roi", roi), size)  # noqa: E731
    set_seed(seed)
    model = PatchcoreModel(backbone=params["backbone"], layers=params["layers"], pre_trained=True,
                           num_neighbors=params["num_neighbors"]).to(device)
    started = datetime.now(timezone.utc)
    info = build_memory_bank(model, [tensor(i) for i in model_ids], params["coreset_sampling_ratio"], device)
    fit_seconds = (datetime.now(timezone.utc) - started).total_seconds()
    grids = [score_image(model, tensor(i), device)[2] for i in cal_ids]
    cal_scores = np.asarray([image_score(g, aggregation) for g in grids])
    reference = np.asarray(saved[f"{SIZE_NAME}_{aggregation}_cal"], dtype=np.float64)
    deviation = float(np.max(np.abs(cal_scores - reference) / np.abs(reference)))
    q95, q90 = float(upper_empirical_quantile(cal_scores, q)), float(upper_empirical_quantile(cal_scores, q2))
    ref95, ref90 = float(upper_empirical_quantile(reference, q)), float(upper_empirical_quantile(reference, q2))
    gate = deviation <= 1e-3 and abs(q95 - ref95) / ref95 <= 1e-3 and abs(q90 - ref90) / ref90 <= 1e-3
    print(f"bank {info['memory_bank']}, fit {fit_seconds:.0f}s, max relative deviation {deviation:.2e}, q95 {q95:.4f} (v5 {ref95:.4f}),"
          f" q90 {q90:.4f} (v5 {ref90:.4f}), gate {'PASS' if gate else 'FAIL'}")
    if not gate:
        raise SystemExit("Reproduction gate failed; nothing saved.")

    args.out_dir.mkdir(parents=True)
    torch.save(model.memory_bank.cpu(), args.out_dir / "memory_bank.pt")
    known = sorted({registry[i]["color_finish"] for i in ids if metadata[i]["label"] == "OK"})
    description = {
        "model_id": f"run{RUN}-{SIZE_NAME}-{aggregation}-{sha256_file(args.out_dir / 'memory_bank.pt')[:8]}",
        "protocol": "D-169", "source_run": str(args.v5_run), "run": RUN, "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "backbone": params["backbone"], "layers": params["layers"], "num_neighbors": params["num_neighbors"],
        "coreset_sampling_ratio": params["coreset_sampling_ratio"], "seed": seed, "roi": roi, "input_size": list(size),
        "aggregation": aggregation, "thresholds": {"q95": q95, "q90": q90},
        "registered_colours": model_colours, "known_colours": known, "unknown_colour": unknown,
        "model_images": len(model_ids), "calibration_images": len(cal_ids), "memory_bank": info["memory_bank"],
        "colour_scale": [float(min(g.min() for g in grids)), q95], "calibration_scores": [float(v) for v in cal_scores],
        "fit_seconds": fit_seconds, "reproduction": {"max_relative_deviation": deviation, "gate": gate},
        "config_sha256": sha256_file(args.config), "metadata_sha256": sha256_file(meta_path), "device": str(device),
        "torch": torch.__version__,
    }
    (args.out_dir / "model.json").write_text(json.dumps(description, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"saved {description['model_id']} -> {args.out_dir}")


if __name__ == "__main__":
    main()
