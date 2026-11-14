"""Protocol v4 (D-156): the v3 colour-stratified rotation with a 336 x 512 input, a 99th-percentile image
score and per-colour thresholds.

Folds, run roles and the calibration rule are those of D-151 (reproduced and checked against the main v3
run). Each run builds one PatchCore memory bank on the OK images of its three model folds, scores the
calibration images, freezes one run threshold and one threshold per colour that has enough calibration
images, then scores the test fold. Test labels are read only after every run has frozen its thresholds.

The three changes were chosen from the exploration of D-154/D-155 on these same images, so the result
is confirmatory in form only; it does not replace the need for new data.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
for extra in (ROOT / "src", ROOT / "scripts"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

import numpy as np
import yaml

from iad_w1.normal_calibration import upper_empirical_quantile


# --------------------------------------------------------------------------- pure helpers (unit tested)

def percentile_score(grid: np.ndarray, percentile: float) -> float:
    """Image score: the given percentile (linear interpolation) of all cells of a patch-score grid."""
    return float(np.percentile(np.asarray(grid, dtype=np.float64).ravel(), percentile))


def colour_thresholds(scores: np.ndarray, colours: list[str], quantile: float, min_images: int) -> dict[str, float]:
    """q-quantile (nearest rank) of the scores per colour, for colours with at least `min_images` scores."""
    scores = np.asarray(scores, dtype=np.float64)
    out = {}
    for colour, n in Counter(colours).items():
        if n >= min_images:
            out[colour] = float(upper_empirical_quantile(scores[[c == colour for c in colours]], quantile))
    return out


def threshold_for(colour: str, per_colour: dict[str, float], run_threshold: float) -> float:
    """Threshold applied to a test image: its colour's threshold when one was frozen, else the run's."""
    return per_colour.get(colour, run_threshold)


# --------------------------------------------------------------------------- main

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "internal_cv_v4.yaml")
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()

    import torch
    from anomalib.models.image.patchcore.torch_model import PatchcoreModel

    from explore_cv_v3_variants import build_memory_bank, recall_at_fpr, score_image
    from run_internal_cv_v3 import S06, assign_colour_folds, operating, primary_colours, run_roles
    from run_internal_experiment import cluster_bootstrap, image_metrics, load_view, read_csv, sha256_file, to_tensor, write_rows
    from run_internal_failure_analysis import registry_rows
    from run_public_baseline import set_seed

    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    v3_path = ROOT / config["v3_config"]
    v3 = yaml.safe_load(v3_path.read_text(encoding="utf-8"))
    base_path = ROOT / v3["base_config"]
    base = yaml.safe_load(base_path.read_text(encoding="utf-8"))
    k, seed, ci, unknown = v3["folds"]["k"], v3["seed"], v3["confidence_interval"], v3["unknown_colour"]
    q, min_colour = config["threshold_rule"]["quantile"], config["threshold_rule"]["min_colour_images"]
    params, size, roi = config["model"], tuple(config["input_size"]), base["variants"]["B"]["roi"]
    v3_run, explore_run = ROOT / config["v3_run"], ROOT / config["exploration_run"]
    if args.run_dir.exists() and any(args.run_dir.iterdir()):
        raise FileExistsError(f"Run directory must be empty: {args.run_dir}")

    meta_path, reg_path = ROOT / v3["metadata"], ROOT / v3["registry"]
    metadata = {r["image_id"]: r for r in read_csv(meta_path)}
    registry = registry_rows(reg_path)
    ids = sorted(metadata)
    if Counter(metadata[i]["label"] for i in ids) != Counter({"OK": 191, "NG": 61}):
        raise SystemExit("Unexpected label counts.")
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
    if fold_of != {r["sample_id"]: int(r["fold"]) for r in read_csv(v3_run / "folds.csv")}:
        raise SystemExit("Folds differ from the main v3 run.")
    reference = {r["image_id"]: r for r in read_csv(v3_run / "per_image.csv")}
    explored = {r["image_id"]: r for r in read_csv(explore_run / "per_image.csv")} if (explore_run / "per_image.csv").exists() else {}

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.run_dir.mkdir(parents=True)
    write_rows(args.run_dir / "folds.csv", [
        {"sample_id": s, "colour": samples[s][0], "ok_images": samples[s][1], "ng_images": samples[s][2], "fold": fold_of[s]}
        for s in sorted(samples, key=lambda s: (fold_of[s], s))])
    meta: dict[str, Any] = {
        "status": "running", "official_run": True, "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "protocol": config["protocol"], "nature": config["nature"], "command": [sys.executable, *sys.argv],
        "config_sha256": sha256_file(args.config), "v3_config_sha256": sha256_file(v3_path), "base_config_sha256": sha256_file(base_path),
        "metadata_sha256": sha256_file(meta_path), "registry_sha256": sha256_file(reg_path),
        "v3_reference_sha256": sha256_file(v3_run / "per_image.csv"), "device": str(device), "torch": torch.__version__,
        "cuda_device": torch.cuda.get_device_name(0) if device.type == "cuda" else None, "input_size": list(size),
    }
    meta_out = args.run_dir / "run_metadata.json"

    def save_meta() -> None:
        meta_out.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    save_meta()
    tensors = {i: to_tensor(load_view(Path(metadata[i]["image_path"]), "roi", roi), size) for i in ids}

    records: dict[str, dict[str, Any]] = {}
    grids: dict[str, np.ndarray] = {}
    run_rows = []
    for r in range(k):
        test_f, cal_f, model_fs = run_roles(r, k)
        in_folds = lambda folds: [i for i in ids if fold_of[metadata[i]["sample_id"]] in folds]  # noqa: E731
        model_ids = [i for i in in_folds(model_fs) if metadata[i]["label"] == "OK"]
        model_colours = {colour_of[i] for i in model_ids}
        cal_ids = [i for i in in_folds([cal_f]) if metadata[i]["label"] == "OK"
                   and metadata[i]["capture_session"] != S06 and colour_of[i] in model_colours]
        test_ids = in_folds([test_f])
        if not cal_ids:
            raise SystemExit(f"Run {r}: empty calibration set")
        set_seed(seed)
        model = PatchcoreModel(backbone=params["backbone"], layers=params["layers"], pre_trained=True,
                               num_neighbors=params["num_neighbors"]).to(device)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        started = datetime.now(timezone.utc)
        info = build_memory_bank(model, [tensors[i] for i in model_ids], params["coreset_sampling_ratio"], device)
        fitted = datetime.now(timezone.utc)
        cal = {i: score_image(model, tensors[i], device) for i in cal_ids}
        cal_p = np.asarray([percentile_score(cal[i][2], 99) for i in cal_ids])
        cal_d = np.asarray([cal[i][1] for i in cal_ids])
        thr_run = float(upper_empirical_quantile(cal_p, q))
        thr_d = float(upper_empirical_quantile(cal_d, q))
        per_colour = colour_thresholds(cal_p, [colour_of[i] for i in cal_ids], q, min_colour)
        np.savez_compressed(args.run_dir / f"run{r}_calibration.npz", cal_ids=np.asarray(cal_ids), cal_P=cal_p, cal_D=cal_d,
                            cal_pred=np.asarray([cal[i][0] for i in cal_ids]),
                            cal_colours=np.asarray([colour_of[i] for i in cal_ids]))
        scoring_started = datetime.now(timezone.utc)
        for i in test_ids:
            pred, d, grid = score_image(model, tensors[i], device)
            p = percentile_score(grid, 99)
            records[i] = {"run": r, "fold": test_f, "enrolled": colour_of[i] in model_colours, "pred": pred, "D": d, "P": p,
                          "thr_run": thr_run, "thr_applied": threshold_for(colour_of[i], per_colour, thr_run), "thr_D": thr_d,
                          "colour_threshold_used": colour_of[i] in per_colour}
            grids[i] = grid.astype(np.float16)
        now = datetime.now(timezone.utc)
        run_rows.append({"run": r, "test_fold": test_f, "calibration_fold": cal_f, "model_folds": " ".join(map(str, model_fs)),
                         "model_images": len(model_ids), "calibration_images": len(cal_ids), "test_images": len(test_ids),
                         "model_colours": " ".join(sorted(model_colours)),
                         "calibration_colours": json.dumps(dict(Counter(colour_of[i] for i in cal_ids)), ensure_ascii=False),
                         "threshold_P_run": thr_run, "thresholds_P_colour": json.dumps(per_colour, ensure_ascii=False),
                         "threshold_D": thr_d, "patches": info["patches"], "memory_bank": "x".join(map(str, info["memory_bank"])),
                         "fit_seconds": (fitted - started).total_seconds(),
                         "score_seconds_per_image": (now - scoring_started).total_seconds() / len(test_ids),
                         "run_seconds": (now - started).total_seconds(),
                         "peak_gpu_bytes": int(torch.cuda.max_memory_allocated()) if device.type == "cuda" else None})
        print(f"run {r}: model {len(model_ids)}, calibration {len(cal_ids)}, test {len(test_ids)}; thr P run {thr_run:.2f}, "
              f"colour {per_colour}; D {thr_d:.2f}; {run_rows[-1]['run_seconds']:.0f}s", flush=True)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    write_rows(args.run_dir / "runs.csv", run_rows)
    np.savez_compressed(args.run_dir / "patch_grids.npz", **grids)
    meta["status"] = "thresholds_frozen"
    save_meta()

    # ------------------------------------------------------------------ evaluation (labels read here)
    labels = np.asarray([1 if metadata[i]["label"] == "NG" else 0 for i in ids], dtype=np.uint8)
    groups = np.asarray([metadata[i]["sample_id"] for i in ids])
    sessions = np.asarray([metadata[i]["capture_session"][-3:] for i in ids])
    colours = np.asarray([colour_of[i] for i in ids])
    runs = np.asarray([records[i]["run"] for i in ids])
    enrolled = np.asarray([records[i]["enrolled"] for i in ids])
    score = {v: np.asarray([records[i][v] for i in ids]) for v in ("P", "D", "pred")}
    score["D_v3"] = np.asarray([float(reference[i]["score_D"]) for i in ids])
    alerts = {"P_colour": (score["P"] > np.asarray([records[i]["thr_applied"] for i in ids])).astype(np.uint8),
              "P_run": (score["P"] > np.asarray([records[i]["thr_run"] for i in ids])).astype(np.uint8),
              "D_run": (score["D"] > np.asarray([records[i]["thr_D"] for i in ids])).astype(np.uint8)}
    write_rows(args.run_dir / "per_image.csv", [
        {"image_id": i, "sample_id": groups[n], "session": sessions[n], "colour": colours[n],
         "label": "NG" if labels[n] else "OK", "run": int(runs[n]), "enrolled": bool(enrolled[n]),
         "score_P": score["P"][n], "score_D": score["D"][n], "score_pred": score["pred"][n], "score_D_v3": score["D_v3"][n],
         "threshold_P_run": records[i]["thr_run"], "threshold_P_applied": records[i]["thr_applied"],
         "colour_threshold_used": records[i]["colour_threshold_used"], "threshold_D": records[i]["thr_D"],
         "alert_P_colour": int(alerts["P_colour"][n]), "alert_P_run": int(alerts["P_run"][n]), "alert_D_run": int(alerts["D_run"][n])}
        for n, i in enumerate(ids)])

    def boot(mask: np.ndarray, statistic) -> dict[str, Any]:
        idx = np.flatnonzero(mask)
        return cluster_bootstrap(groups[idx], lambda sub: statistic(idx[sub]), ci["resamples"], ci["level"], ci["seed"])["intervals"]

    def ranking(mask: np.ndarray, v: str) -> dict[str, Any]:
        idx = np.flatnonzero(mask)
        return {**image_metrics(labels[idx], score[v][idx], None), "ci": boot(mask, lambda j: image_metrics(labels[j], score[v][j], None))}

    def op(mask: np.ndarray, v: str) -> dict[str, Any]:
        idx = np.flatnonzero(mask)

        def stat(j: np.ndarray) -> dict[str, float]:
            out = operating(labels[j], alerts[v][j])
            if not (np.isfinite(out["recall"]) and np.isfinite(out["fpr"])):
                raise ValueError("one class")
            return {"recall": out["recall"], "fpr": out["fpr"]}

        return {**operating(labels[idx], alerts[v][idx]), "ci": boot(mask, stat)}

    def paired(mask: np.ndarray, later: str, earlier: str) -> dict[str, Any]:
        def stat(j: np.ndarray) -> dict[str, float]:
            a, b = image_metrics(labels[j], score[later][j], None), image_metrics(labels[j], score[earlier][j], None)
            return {key: a[key] - b[key] for key in a}

        return {**stat(np.flatnonzero(mask)), "ci": boot(mask, stat)}

    summary: dict[str, Any] = {"protocol": config["protocol"], "nature": config["nature"], "counts": {}, "ranking": {},
                               "operating": {}, "paired": {}, "oracle_recall_within_run_P": {}}
    if explored:
        d_explored = np.asarray([float(explored[i]["score_D"]) for i in ids])
        summary["reproduction_max_rel_diff_vs_exploration_D"] = float(np.max(np.abs(score["D"] - d_explored) / d_explored))
    for name, mask in (("enrolled", enrolled), ("all", np.ones(len(ids), dtype=bool))):
        summary["counts"][name] = {"ok": int(((labels == 0) & mask).sum()), "ng": int(((labels == 1) & mask).sum()),
                                   "samples": int(np.unique(groups[mask]).size),
                                   "ng_samples": int(np.unique(groups[mask & (labels == 1)]).size)}
        summary["ranking"][name] = {v: ranking(mask, v) for v in ("P", "D", "pred", "D_v3")}
        summary["operating"][name] = {v: op(mask, v) for v in alerts}
        summary["paired"][name] = {"P-D_v3": paired(mask, "P", "D_v3"), "P-D": paired(mask, "P", "D"), "D-D_v3": paired(mask, "D", "D_v3")}
        oracle = {}
        for fpr in (0.05, 0.10, 0.20):
            tp = fp = 0
            for r in range(k):
                m = mask & (runs == r)
                if (labels[m] == 0).any():
                    a, b = recall_at_fpr(score["P"][m & (labels == 0)], score["P"][m & (labels == 1)], fpr)
                    tp, fp = tp + a, fp + b
            oracle[f"fpr_{fpr:.2f}"] = {"tp": tp, "fp": fp}
        summary["oracle_recall_within_run_P"][name] = oracle
    summary["thresholds"] = {row["run"]: {"P_run": row["threshold_P_run"], "P_colour": json.loads(row["thresholds_P_colour"]),
                                          "D": row["threshold_D"]} for row in run_rows}
    summary["seconds"] = {"fit_per_run": [row["fit_seconds"] for row in run_rows],
                          "score_per_image": [row["score_seconds_per_image"] for row in run_rows]}

    colour_rows, session_rows = [], []
    used = np.asarray([records[i]["colour_threshold_used"] for i in ids])
    for colour in sorted(set(colours)):
        m = colours == colour
        for subset_name, mask in (("enrolled", m & enrolled), ("not_enrolled", m & ~enrolled)):
            if mask.any():
                row = {"colour": colour, "subset": subset_name, "ok": int(((labels == 0) & mask).sum()),
                       "ng": int(((labels == 1) & mask).sum()), "samples": int(np.unique(groups[mask]).size),
                       "colour_threshold_images": int((mask & used).sum())}
                for v in alerts:
                    o = operating(labels[mask], alerts[v][mask])
                    row.update({f"{v}_tp": o["tp"], f"{v}_fp": o["fp"]})
                colour_rows.append(row)
    for session in sorted(set(sessions)):
        m = sessions == session
        row = {"session": session, "ok": int(((labels == 0) & m).sum()), "ng": int(((labels == 1) & m).sum()),
               "enrolled_ok": int(((labels == 0) & m & enrolled).sum()), "enrolled_ng": int(((labels == 1) & m & enrolled).sum())}
        for v in alerts:
            o = operating(labels[m & enrolled], alerts[v][m & enrolled])
            row.update({f"{v}_tp_enrolled": o["tp"], f"{v}_fp_enrolled": o["fp"]})
        if 0 < labels[m].sum() < m.sum():
            row["P_auroc_all"] = image_metrics(labels[m], score["P"][m], None)["image_auroc"]
        session_rows.append(row)
    write_rows(args.run_dir / "per_colour.csv", colour_rows)
    write_rows(args.run_dir / "per_session.csv", session_rows)
    (args.run_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, default=float) + "\n", encoding="utf-8")
    meta.update({"status": "complete", "finished_at_utc": datetime.now(timezone.utc).isoformat()})
    save_meta()
    print(json.dumps({"counts": summary["counts"], "operating_enrolled": summary["operating"]["enrolled"],
                      "auroc_P_enrolled": summary["ranking"]["enrolled"]["P"]["image_auroc"],
                      "paired_enrolled": summary["paired"]["enrolled"]}, ensure_ascii=False, indent=1, default=float))


if __name__ == "__main__":
    main()
