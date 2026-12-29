"""Auto-exposure branch of protocol D-193: the five frozen core models score session S06, which none of them ever saw.

Per run the memory bank of the chosen input size is rebuilt on the core model images (same seed and code path) and must
reproduce the calibration and test scores of the core run (relative deviation <= 1e-6); only then the S06 images are
scored and compared with the run's frozen q95/q90 thresholds. Nothing is chosen here. The 336 x 512 patch grids of the
run's test images are saved for the figures.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for extra in (ROOT / "src", ROOT / "scripts"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

import numpy as np
import yaml

GATE = 1e-6


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "internal_cv_core_nested.yaml")
    parser.add_argument("--core-run", type=Path, required=True)
    parser.add_argument("--branch-manifest", type=Path, default=ROOT / "data/manifests/internal_v2/metadata_s06.csv")
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    import torch
    from anomalib.models.image.patchcore.torch_model import PatchcoreModel

    from explore_cv_v3_variants import build_memory_bank, score_image
    from run_internal_cv_v3 import primary_colours, run_roles
    from run_internal_cv_v5 import aggregate
    from run_internal_experiment import load_view, read_csv, sha256_file, to_tensor, write_rows
    from run_internal_failure_analysis import registry_rows
    from run_internal_robustness import relative_difference
    from run_public_baseline import set_seed

    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    v3 = yaml.safe_load((ROOT / config["v3_config"]).read_text(encoding="utf-8"))
    base = yaml.safe_load((ROOT / v3["base_config"]).read_text(encoding="utf-8"))
    k, seed, params, roi = v3["folds"]["k"], v3["seed"], config["model"], base["variants"]["B"]["roi"]
    sizes = {n: tuple(v) for n, v in config["candidates"]["input_sizes"].items()}
    if args.out_dir.exists() and any(args.out_dir.iterdir()):
        raise FileExistsError(f"Output directory must be empty: {args.out_dir}")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    core = {r["image_id"]: r for r in read_csv(ROOT / v3["metadata"])}
    branch = {r["image_id"]: r for r in read_csv(args.branch_manifest)}
    if set(core) & set(branch) or {r["sample_id"] for r in core.values()} & {r["sample_id"] for r in branch.values()}:
        raise SystemExit("Core and branch overlap.")
    registry = registry_rows(ROOT / v3["registry"])
    ok_colours: dict[str, list[str]] = {}
    for i, row in branch.items():
        if row["label"] == "OK":
            ok_colours.setdefault(row["sample_id"], []).append(registry[i]["color_finish"])
    primary = primary_colours(ok_colours)
    colour = {i: registry[i]["color_finish"] if row["label"] == "OK" else primary.get(row["sample_id"], v3["unknown_colour"])
              for i, row in branch.items()}
    folds = {r["sample_id"]: int(r["fold"]) for r in read_csv(args.core_run / "folds.csv")}
    runs = {int(r["run"]): r for r in read_csv(args.core_run / "runs.csv")}
    ids = sorted(core)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows, gates = [], []

    def bank(size, model_ids):
        set_seed(seed)
        model = PatchcoreModel(backbone=params["backbone"], layers=params["layers"], pre_trained=True,
                               num_neighbors=params["num_neighbors"]).to(device)
        build_memory_bank(model, [to_tensor(load_view(Path(core[i]["image_path"]), "roi", roi), size) for i in model_ids],
                          params["coreset_sampling_ratio"], device)
        return model

    for r in range(k):
        test_f, _, model_fs = run_roles(r, k)
        name, agg = runs[r]["chosen_input_size"], runs[r]["chosen_aggregation"]
        model_ids = [i for i in ids if folds[core[i]["sample_id"]] in model_fs and core[i]["label"] == "OK"]
        saved = np.load(args.core_run / f"run{r}_scores.npz")
        cal_ids, test_ids = [str(i) for i in saved["cal_ids"]], [str(i) for i in saved["test_ids"]]
        model = bank(sizes[name], model_ids)
        tensor = lambda i, src, size=sizes[name]: to_tensor(load_view(Path(src[i]["image_path"]), "roi", roi), size)  # noqa: E731
        test_grids = {i: score_image(model, tensor(i, core), device)[2] for i in test_ids}
        cal = np.asarray([aggregate(score_image(model, tensor(i, core), device)[2], agg) for i in cal_ids])
        test = np.asarray([aggregate(test_grids[i], agg) for i in test_ids])
        dev = max(relative_difference(cal, np.asarray(saved[f"{name}_{agg}_cal"], float)),
                  relative_difference(test, np.asarray(saved[f"{name}_{agg}_test"], float)))
        gates.append({"run": r, "input_size": name, "aggregation": agg, "max_relative_deviation": dev, "pass": bool(dev <= GATE)})
        print(f"run {r}: {name} {agg}, gate {dev:.2e}", flush=True)
        if dev > GATE:
            write_rows(args.out_dir / "reproduction_gate.csv", gates)
            raise SystemExit("Reproduction gate failed.")
        t95, t90 = float(runs[r]["threshold_run"]), float(runs[r]["threshold_run_q2"])
        colours = set(runs[r]["model_colours"].split())
        for i in sorted(branch):
            s = aggregate(score_image(model, tensor(i, branch), device)[2], agg)
            rows.append({"run": r, "image_id": i, "sample_id": branch[i]["sample_id"], "label": branch[i]["label"], "colour": colour[i],
                         "enrolled": colour[i] in colours, "input_size": name, "aggregation": agg, "score": s, "threshold_q95": t95,
                         "threshold_q90": t90, "alert_q95": int(s > t95), "alert_q90": int(s > t90)})
        del model
        torch.cuda.empty_cache()
        if name != "R512":
            model = bank(sizes["R512"], model_ids)
            test_grids = {i: score_image(model, to_tensor(load_view(Path(core[i]["image_path"]), "roi", roi), sizes["R512"]), device)[2]
                          for i in test_ids}
            del model
            torch.cuda.empty_cache()
        np.savez_compressed(args.out_dir / f"run{r}_test_grids_R512.npz", ids=np.asarray(test_ids),
                            grids=np.stack([test_grids[i] for i in test_ids]).astype(np.float32))
    write_rows(args.out_dir / "reproduction_gate.csv", gates)
    write_rows(args.out_dir / "s06_per_image.csv", rows)
    (args.out_dir / "run_metadata.json").write_text(json.dumps({
        "protocol": "D-193", "core_run": str(args.core_run), "branch_manifest_sha256": sha256_file(args.branch_manifest),
        "images": dict(Counter(r["label"] for r in branch.values())), "gate": gates, "device": str(device),
        "finished_at_utc": datetime.now(timezone.utc).isoformat(), "command": [sys.executable, *sys.argv]}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8")
    print("done", len(rows))


if __name__ == "__main__":
    main()
