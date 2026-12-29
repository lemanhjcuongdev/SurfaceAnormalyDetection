"""Protocol v5 (D-158): the v3 colour-stratified rotation with nested selection inside each run.

For run r the test fold is never looked at while choosing. One PatchCore memory bank is built per
candidate input size on the OK images of the three model folds. Every candidate setting (input size x
score aggregation x threshold mode) is then judged on images outside the test fold: thresholds are
frozen on the calibration fold's OK images, and the candidate that catches the most NG images of the
model and calibration folds at those thresholds wins (ties: higher inner AUROC, then the simpler
candidate). Only the winning setting is applied to the test fold. Test labels are read at the end.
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

def aggregate(grid: np.ndarray, how: str) -> float:
    """Image score from a patch-score grid: max, mean of the k highest cells (topK) or a percentile (pQ)."""
    flat = np.sort(np.asarray(grid, dtype=np.float64).ravel())[::-1]
    if how == "max":
        return float(flat[0])
    if how.startswith("top"):
        return float(flat[: int(how[3:])].mean())
    if how.startswith("p"):
        return float(np.percentile(flat, float(how[1:])))
    raise ValueError(how)


def candidate_settings(sizes: list[str], aggregations: list[str], modes: list[str]) -> list[tuple[str, str, str]]:
    """All candidates in the declared order (earlier = simpler)."""
    return [(s, a, m) for s in sizes for a in aggregations for m in modes]


def colour_thresholds(scores: np.ndarray, colours: list[str], quantile: float, min_images: int) -> dict[str, float]:
    scores = np.asarray(scores, dtype=np.float64)
    return {c: float(upper_empirical_quantile(scores[[x == c for x in colours]], quantile))
            for c, n in Counter(colours).items() if n >= min_images}


def applied_thresholds(cal_scores: np.ndarray, cal_colours: list[str], colours: list[str], mode: str,
                       quantile: float, min_images: int) -> tuple[float, dict[str, float], np.ndarray]:
    """(run threshold, colour thresholds, threshold per image) for the images with the given colours."""
    run_threshold = float(upper_empirical_quantile(np.asarray(cal_scores, dtype=np.float64), quantile))
    per_colour = colour_thresholds(cal_scores, cal_colours, quantile, min_images) if mode == "colour" else {}
    return run_threshold, per_colour, np.asarray([per_colour.get(c, run_threshold) for c in colours])


def leave_one_sample_out_fpr(scores: np.ndarray, samples: list[str], colours: list[str], mode: str,
                             quantile: float, min_images: int) -> float:
    """False-alarm estimate of the threshold rule on the calibration set: for each sample, freeze the
    threshold(s) on the other samples' images and count alerts on its own images."""
    scores, samples = np.asarray(scores, dtype=np.float64), np.asarray(samples)
    if np.unique(samples).size < 2:
        return float("nan")
    alerts = 0
    for s in np.unique(samples):
        held = samples == s
        rest = ~held
        _, _, thr = applied_thresholds(scores[rest], [c for c, keep in zip(colours, rest) if keep],
                                       [c for c, keep in zip(colours, held) if keep], mode, quantile, min_images)
        alerts += int((scores[held] > thr).sum())
    return alerts / scores.size


def auroc(labels: np.ndarray, scores: np.ndarray) -> float:
    """Rank AUROC with ties counted as one half (no sklearn)."""
    pos, neg = np.asarray(scores)[np.asarray(labels) == 1], np.asarray(scores)[np.asarray(labels) == 0]
    if pos.size == 0 or neg.size == 0:
        return float("nan")
    greater = (pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()
    return float(greater / (pos.size * neg.size))


def select_setting(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Winner among inner results: highest inner recall, then highest inner AUROC, then earliest `order`."""
    return max(rows, key=lambda r: (r["inner_recall"], r["inner_auroc"], -r["order"]))


# --------------------------------------------------------------------------- main

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "internal_cv_v5.yaml")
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
    cand = config["candidates"]
    sizes: dict[str, tuple[int, int]] = {n: tuple(v) for n, v in cand["input_sizes"].items()}
    settings = candidate_settings(list(sizes), cand["aggregations"], cand["threshold_modes"])
    q, q2, min_colour = config["threshold_rule"]["quantile"], config["secondary_quantile"], cand["min_colour_images"]
    params, roi, v3_run = config["model"], base["variants"]["B"]["roi"], ROOT / config["v3_run"]
    if args.run_dir.exists() and any(args.run_dir.iterdir()):
        raise FileExistsError(f"Run directory must be empty: {args.run_dir}")

    meta_path, reg_path = ROOT / v3["metadata"], ROOT / v3["registry"]
    metadata = {r["image_id"]: r for r in read_csv(meta_path)}
    registry = registry_rows(reg_path)
    ids = sorted(metadata)
    if Counter(metadata[i]["label"] for i in ids) != Counter(v3.get("expected_labels", {"OK": 191, "NG": 61})):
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
        "cuda_device": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "candidates": [list(s) for s in settings],
    }
    meta_out = args.run_dir / "run_metadata.json"

    def save_meta() -> None:
        meta_out.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    save_meta()
    images = {i: load_view(Path(metadata[i]["image_path"]), "roi", roi) for i in ids}
    tensors = {name: {i: to_tensor(images[i], size) for i in ids} for name, size in sizes.items()}
    del images

    records: dict[str, dict[str, Any]] = {}
    run_rows, selection_rows = [], []
    for r in range(k):
        test_f, cal_f, model_fs = run_roles(r, k)
        in_folds = lambda folds: [i for i in ids if fold_of[metadata[i]["sample_id"]] in folds]  # noqa: E731
        model_ids = [i for i in in_folds(model_fs) if metadata[i]["label"] == "OK"]
        model_colours = {colour_of[i] for i in model_ids}
        cal_ids = [i for i in in_folds([cal_f]) if metadata[i]["label"] == "OK"
                   and metadata[i]["capture_session"] != S06 and colour_of[i] in model_colours]
        inner_ng = [i for i in in_folds([*model_fs, cal_f]) if metadata[i]["label"] == "NG" and colour_of[i] in model_colours]
        test_ids = in_folds([test_f])
        if not cal_ids or not inner_ng:
            raise SystemExit(f"Run {r}: empty calibration or inner NG set")
        cal_colours = [colour_of[i] for i in cal_ids]
        grids: dict[str, dict[str, np.ndarray]] = {}
        d_scores: dict[str, dict[str, float]] = {}
        timing = {}
        for name, size in sizes.items():
            set_seed(seed)
            model = PatchcoreModel(backbone=params["backbone"], layers=params["layers"], pre_trained=True,
                                   num_neighbors=params["num_neighbors"]).to(device)
            started = datetime.now(timezone.utc)
            info = build_memory_bank(model, [tensors[name][i] for i in model_ids], params["coreset_sampling_ratio"], device)
            fitted = datetime.now(timezone.utc)
            grids[name], d_scores[name] = {}, {}
            for i in [*cal_ids, *inner_ng, *test_ids]:
                _, d, grid = score_image(model, tensors[name][i], device)
                grids[name][i], d_scores[name][i] = grid, d
            timing[name] = {"fit_seconds": (fitted - started).total_seconds(),
                            "score_seconds_per_image": (datetime.now(timezone.utc) - fitted).total_seconds() / (len(cal_ids) + len(inner_ng) + len(test_ids)),
                            "memory_bank": "x".join(map(str, info["memory_bank"]))}
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()
        inner_rows = []
        for order, (name, agg, mode) in enumerate(settings):
            cal_s = np.asarray([aggregate(grids[name][i], agg) for i in cal_ids])
            ng_s = np.asarray([aggregate(grids[name][i], agg) for i in inner_ng])
            thr_run, per_colour, thr_ng = applied_thresholds(cal_s, cal_colours, [colour_of[i] for i in inner_ng], mode, q, min_colour)
            inner_rows.append({"run": r, "order": order, "input_size": name, "aggregation": agg, "threshold_mode": mode,
                               "inner_ng": len(inner_ng), "inner_tp": int((ng_s > thr_ng).sum()),
                               "inner_recall": float((ng_s > thr_ng).mean()),
                               "inner_auroc": auroc(np.r_[np.zeros(len(cal_ids)), np.ones(len(inner_ng))], np.r_[cal_s, ng_s]),
                               "inner_fpr_loso": leave_one_sample_out_fpr(cal_s, [metadata[i]["sample_id"] for i in cal_ids],
                                                                          cal_colours, mode, q, min_colour),
                               "threshold_run": thr_run, "thresholds_colour": json.dumps(per_colour, ensure_ascii=False)})
        chosen = select_setting(inner_rows)
        for row in inner_rows:
            row["chosen"] = row is chosen
        selection_rows.extend(inner_rows)
        name, agg, mode = chosen["input_size"], chosen["aggregation"], chosen["threshold_mode"]
        cal_s = np.asarray([aggregate(grids[name][i], agg) for i in cal_ids])
        test_colours = [colour_of[i] for i in test_ids]
        thr_run, per_colour, thr_test = applied_thresholds(cal_s, cal_colours, test_colours, mode, q, min_colour)
        thr_run2, per_colour2, thr_test2 = applied_thresholds(cal_s, cal_colours, test_colours, mode, q2, min_colour)
        for n, i in enumerate(test_ids):
            records[i] = {"run": r, "enrolled": colour_of[i] in model_colours, "input_size": name, "aggregation": agg,
                          "threshold_mode": mode, "score": aggregate(grids[name][i], agg), "threshold": float(thr_test[n]),
                          "threshold_q2": float(thr_test2[n]), "colour_threshold_used": colour_of[i] in per_colour,
                          "D_R256": d_scores["R256"][i] if "R256" in d_scores else float("nan"),
                          "candidates": {f"{s}|{a}|{m}": aggregate(grids[s][i], a) for s, a, m in settings if m == "run"}}
        np.savez_compressed(args.run_dir / f"run{r}_scores.npz",
                            cal_ids=np.asarray(cal_ids), inner_ng_ids=np.asarray(inner_ng), test_ids=np.asarray(test_ids),
                            **{f"{s}_{a}_{group}": np.asarray([aggregate(grids[s][i], a) for i in group_ids])
                               for s in sizes for a in cand["aggregations"]
                               for group, group_ids in (("cal", cal_ids), ("inner", inner_ng), ("test", test_ids))})
        run_rows.append({"run": r, "test_fold": test_f, "calibration_fold": cal_f, "model_folds": " ".join(map(str, model_fs)),
                         "model_images": len(model_ids), "calibration_images": len(cal_ids), "inner_ng_images": len(inner_ng),
                         "test_images": len(test_ids), "model_colours": " ".join(sorted(model_colours)),
                         "calibration_colours": json.dumps(dict(Counter(cal_colours)), ensure_ascii=False),
                         "chosen_input_size": name, "chosen_aggregation": agg, "chosen_threshold_mode": mode,
                         "inner_recall": chosen["inner_recall"], "inner_auroc": chosen["inner_auroc"], "inner_fpr_loso": chosen["inner_fpr_loso"],
                         "threshold_run": thr_run, "thresholds_colour": json.dumps(per_colour, ensure_ascii=False),
                         "threshold_run_q2": thr_run2, "thresholds_colour_q2": json.dumps(per_colour2, ensure_ascii=False),
                         "timing": json.dumps(timing)})
        print(f"run {r}: chosen {name} {agg} {mode} (inner recall {chosen['inner_recall']:.2f} on {len(inner_ng)} NG, "
              f"inner AUROC {chosen['inner_auroc']:.3f}); thr run {thr_run:.2f}, colour {per_colour}", flush=True)
    write_rows(args.run_dir / "runs.csv", run_rows)
    write_rows(args.run_dir / "selection.csv", selection_rows)
    meta["status"] = "thresholds_frozen"
    save_meta()

    # ------------------------------------------------------------------ evaluation (labels read here)
    labels = np.asarray([1 if metadata[i]["label"] == "NG" else 0 for i in ids], dtype=np.uint8)
    groups = np.asarray([metadata[i]["sample_id"] for i in ids])
    sessions = np.asarray([metadata[i]["capture_session"][-3:] for i in ids])
    colours = np.asarray([colour_of[i] for i in ids])
    runs = np.asarray([records[i]["run"] for i in ids])
    enrolled = np.asarray([records[i]["enrolled"] for i in ids])
    score = np.asarray([records[i]["score"] for i in ids])
    thr = np.asarray([records[i]["threshold"] for i in ids])
    thr2 = np.asarray([records[i]["threshold_q2"] for i in ids])
    margin = score - thr
    d_v3 = np.asarray([float(reference[i]["score_D"]) for i in ids])
    alerts = {"chosen": (score > thr).astype(np.uint8), "chosen_q2": (score > thr2).astype(np.uint8)}
    write_rows(args.run_dir / "per_image.csv", [
        {"image_id": i, "sample_id": groups[n], "session": sessions[n], "colour": colours[n],
         "label": "NG" if labels[n] else "OK", "run": int(runs[n]), "enrolled": bool(enrolled[n]),
         "input_size": records[i]["input_size"], "aggregation": records[i]["aggregation"], "threshold_mode": records[i]["threshold_mode"],
         "score": score[n], "threshold": thr[n], "margin": margin[n], "alert": int(alerts["chosen"][n]),
         "threshold_q2": thr2[n], "alert_q2": int(alerts["chosen_q2"][n]),
         "colour_threshold_used": records[i]["colour_threshold_used"], "score_D_v3": d_v3[n]} for n, i in enumerate(ids)])

    def boot(mask: np.ndarray, statistic) -> dict[str, Any]:
        idx = np.flatnonzero(mask)
        return cluster_bootstrap(groups[idx], lambda sub: statistic(idx[sub]), ci["resamples"], ci["level"], ci["seed"])["intervals"]

    def op(mask: np.ndarray, v: str) -> dict[str, Any]:
        idx = np.flatnonzero(mask)

        def stat(j: np.ndarray) -> dict[str, float]:
            out = operating(labels[j], alerts[v][j])
            if not (np.isfinite(out["recall"]) and np.isfinite(out["fpr"])):
                raise ValueError("one class")
            return {"recall": out["recall"], "fpr": out["fpr"]}

        return {**operating(labels[idx], alerts[v][idx]), "ci": boot(mask, stat)}

    def rank(mask: np.ndarray, values: np.ndarray) -> dict[str, Any]:
        idx = np.flatnonzero(mask)
        return {**image_metrics(labels[idx], values[idx], None), "ci": boot(mask, lambda j: image_metrics(labels[j], values[j], None))}

    summary: dict[str, Any] = {"protocol": config["protocol"], "nature": config["nature"], "counts": {}, "operating": {},
                               "ranking": {}, "per_run_auroc_chosen": {}, "oracle_recall_within_run": {}, "candidates_on_test": {}}
    for name, mask in (("enrolled", enrolled), ("all", np.ones(len(ids), dtype=bool))):
        summary["counts"][name] = {"ok": int(((labels == 0) & mask).sum()), "ng": int(((labels == 1) & mask).sum()),
                                   "samples": int(np.unique(groups[mask]).size), "ng_samples": int(np.unique(groups[mask & (labels == 1)]).size)}
        summary["operating"][name] = {v: op(mask, v) for v in alerts}
        summary["ranking"][name] = {"margin": rank(mask, margin), "D_v3": rank(mask, d_v3)}
        summary["per_run_auroc_chosen"][name] = {
            int(r): image_metrics(labels[mask & (runs == r)], score[mask & (runs == r)], None)["image_auroc"]
            for r in range(k) if 0 < labels[mask & (runs == r)].sum() < (mask & (runs == r)).sum()}
        oracle = {}
        for fpr in (0.05, 0.10, 0.20):
            tp = fp = 0
            for r in range(k):
                m = mask & (runs == r)
                if (labels[m] == 0).any():
                    a, b = recall_at_fpr(score[m & (labels == 0)], score[m & (labels == 1)], fpr)
                    tp, fp = tp + a, fp + b
            oracle[f"fpr_{fpr:.2f}"] = {"tp": tp, "fp": fp}
        summary["oracle_recall_within_run"][name] = oracle
    # every candidate applied to the test fold with its own frozen thresholds: descriptive, never used for selection
    sel = {(row["run"], row["input_size"], row["aggregation"], row["threshold_mode"]): row for row in selection_rows}
    for s, a, m in settings:
        key = f"{s}|{a}|{m}"
        al = np.zeros(len(ids), dtype=np.uint8)
        for n, i in enumerate(ids):
            row = sel[(records[i]["run"], s, a, m)]
            t = json.loads(row["thresholds_colour"]).get(colours[n], row["threshold_run"])
            al[n] = records[i]["candidates"][f"{s}|{a}|run"] > t
        o = operating(labels[enrolled], al[enrolled])
        summary["candidates_on_test"][key] = {"tp": o["tp"], "fp": o["fp"],
                                              "chosen_in_runs": [int(r) for r in range(k) if sel[(r, s, a, m)]["chosen"]]}
    summary["chosen_per_run"] = {int(row["run"]): [row["chosen_input_size"], row["chosen_aggregation"], row["chosen_threshold_mode"]] for row in run_rows}
    summary["thresholds"] = {int(row["run"]): {"run": row["threshold_run"], "colour": json.loads(row["thresholds_colour"])} for row in run_rows}
    summary["timing"] = {int(row["run"]): json.loads(row["timing"]) for row in run_rows}

    colour_rows, session_rows = [], []
    for colour in sorted(set(colours)):
        m = colours == colour
        for subset_name, mask in (("enrolled", m & enrolled), ("not_enrolled", m & ~enrolled)):
            if mask.any():
                o, o2 = operating(labels[mask], alerts["chosen"][mask]), operating(labels[mask], alerts["chosen_q2"][mask])
                colour_rows.append({"colour": colour, "subset": subset_name, "ok": int(((labels == 0) & mask).sum()),
                                    "ng": int(((labels == 1) & mask).sum()), "samples": int(np.unique(groups[mask]).size),
                                    "tp": o["tp"], "fp": o["fp"], "tp_q2": o2["tp"], "fp_q2": o2["fp"]})
    for session in sorted(set(sessions)):
        m = sessions == session
        o = operating(labels[m & enrolled], alerts["chosen"][m & enrolled])
        row = {"session": session, "ok": int(((labels == 0) & m).sum()), "ng": int(((labels == 1) & m).sum()),
               "enrolled_ok": int(((labels == 0) & m & enrolled).sum()), "enrolled_ng": int(((labels == 1) & m & enrolled).sum()),
               "tp_enrolled": o["tp"], "fp_enrolled": o["fp"]}
        if 0 < labels[m].sum() < m.sum():
            row["margin_auroc_all"] = image_metrics(labels[m], margin[m], None)["image_auroc"]
        session_rows.append(row)
    write_rows(args.run_dir / "per_colour.csv", colour_rows)
    write_rows(args.run_dir / "per_session.csv", session_rows)
    (args.run_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, default=float) + "\n", encoding="utf-8")
    meta.update({"status": "complete", "finished_at_utc": datetime.now(timezone.utc).isoformat()})
    save_meta()
    print(json.dumps({"counts": summary["counts"], "operating_enrolled": summary["operating"]["enrolled"],
                      "chosen_per_run": summary["chosen_per_run"], "per_run_auroc": summary["per_run_auroc_chosen"]["enrolled"]},
                     ensure_ascii=False, indent=1, default=float))


if __name__ == "__main__":
    main()
