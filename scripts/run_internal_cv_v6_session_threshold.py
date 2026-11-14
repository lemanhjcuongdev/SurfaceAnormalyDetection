"""Protocol v6 (D-160): the v5 nested selection with thresholds per capture session, computed offline
from the scores saved by the v5 run (no model is rebuilt).

Inside run r every candidate (input size x aggregation) freezes one run threshold and, for each capture
session with at least `--min-session-images` calibration images, a session threshold (q95 nearest rank
of that session's calibration scores). Images of other sessions use the run threshold. The candidate
with the highest inner recall (NG images outside the test fold, judged at these thresholds) wins; ties
go to the higher inner AUROC, then the earlier candidate. Only the winner is applied to the test fold.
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

from iad_w1.normal_calibration import upper_empirical_quantile


# --------------------------------------------------------------------------- pure helpers (unit tested)

def session_thresholds(scores: np.ndarray, sessions: list[str], quantile: float, min_images: int) -> dict[str, float]:
    """q-quantile (nearest rank) of the scores per session, for sessions with at least `min_images` scores."""
    scores = np.asarray(scores, dtype=np.float64)
    return {s: float(upper_empirical_quantile(scores[[x == s for x in sessions]], quantile))
            for s, n in Counter(sessions).items() if n >= min_images}


def thresholds_for(sessions: list[str], per_session: dict[str, float], run_threshold: float) -> np.ndarray:
    return np.asarray([per_session.get(s, run_threshold) for s in sessions], dtype=np.float64)


def leave_one_sample_out_fpr(scores: np.ndarray, samples: list[str], sessions: list[str], quantile: float, min_images: int) -> float:
    """For each calibration sample: thresholds frozen on the other samples' images, alerts counted on its own."""
    scores, samples = np.asarray(scores, dtype=np.float64), np.asarray(samples)
    if np.unique(samples).size < 2:
        return float("nan")
    alerts = 0
    for s in np.unique(samples):
        held = samples == s
        rest_sessions = [x for x, keep in zip(sessions, ~held) if keep]
        run_thr = float(upper_empirical_quantile(scores[~held], quantile))
        thr = thresholds_for([x for x, keep in zip(sessions, held) if keep],
                             session_thresholds(scores[~held], rest_sessions, quantile, min_images), run_thr)
        alerts += int((scores[held] > thr).sum())
    return alerts / scores.size


# --------------------------------------------------------------------------- main

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v5-run", type=Path, default=ROOT / "runs" / "internal_cv_v5" / "20261114-run01")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--quantile", type=float, default=0.95)
    parser.add_argument("--secondary-quantile", type=float, default=0.90)
    parser.add_argument("--min-session-images", type=int, default=5)
    parser.add_argument("--resamples", type=int, default=2000)
    args = parser.parse_args()

    from run_internal_cv_v3 import operating
    from run_internal_cv_v5 import auroc, select_setting
    from run_internal_experiment import cluster_bootstrap, image_metrics, read_csv, sha256_file, write_rows
    from explore_cv_v3_variants import recall_at_fpr

    if args.out_dir.exists() and any(args.out_dir.iterdir()):
        raise FileExistsError(f"Output directory must be empty: {args.out_dir}")
    q, q2, min_n = args.quantile, args.secondary_quantile, args.min_session_images
    v5_rows = read_csv(args.v5_run / "per_image.csv")
    info = {r["image_id"]: r for r in v5_rows}
    ids = sorted(info)
    runs_v5 = read_csv(args.v5_run / "runs.csv")
    k = len(runs_v5)
    candidates = []
    for row in read_csv(args.v5_run / "selection.csv"):
        if int(row["run"]) == 0:
            candidates.append((int(row["order"]), row["input_size"], row["aggregation"]))
    candidates.sort()
    args.out_dir.mkdir(parents=True)
    meta: dict[str, Any] = {"status": "running", "official_run": True, "protocol": "D-160", "started_at_utc": datetime.now(timezone.utc).isoformat(),
                            "command": [sys.executable, *sys.argv], "v5_run": str(args.v5_run),
                            "v5_per_image_sha256": sha256_file(args.v5_run / "per_image.csv"),
                            "v5_selection_sha256": sha256_file(args.v5_run / "selection.csv"),
                            "quantile": q, "secondary_quantile": q2, "min_session_images": min_n,
                            "candidates": [[s, a] for _, s, a in candidates]}
    (args.out_dir / "run_metadata.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    records: dict[str, dict[str, Any]] = {}
    run_rows, selection_rows = [], []
    for r in range(k):
        z = np.load(args.v5_run / f"run{r}_scores.npz")
        cal_ids, inner_ids, test_ids = [str(i) for i in z["cal_ids"]], [str(i) for i in z["inner_ng_ids"]], [str(i) for i in z["test_ids"]]
        cal_sessions = [info[i]["session"] for i in cal_ids]
        inner_sessions, test_sessions = [info[i]["session"] for i in inner_ids], [info[i]["session"] for i in test_ids]
        inner_rows = []
        for order, size, agg in candidates:
            cal_s, inner_s = z[f"{size}_{agg}_cal"].astype(np.float64), z[f"{size}_{agg}_inner"].astype(np.float64)
            thr_run = float(upper_empirical_quantile(cal_s, q))
            per_session = session_thresholds(cal_s, cal_sessions, q, min_n)
            thr_inner = thresholds_for(inner_sessions, per_session, thr_run)
            inner_rows.append({"run": r, "order": order, "input_size": size, "aggregation": agg, "inner_ng": len(inner_ids),
                               "inner_tp": int((inner_s > thr_inner).sum()), "inner_recall": float((inner_s > thr_inner).mean()),
                               "inner_auroc": auroc(np.r_[np.zeros(len(cal_s)), np.ones(len(inner_s))], np.r_[cal_s, inner_s]),
                               "inner_fpr_loso": leave_one_sample_out_fpr(cal_s, [info[i]["sample_id"] for i in cal_ids], cal_sessions, q, min_n),
                               "threshold_run": thr_run, "thresholds_session": json.dumps(per_session, ensure_ascii=False),
                               "sessions_with_threshold": " ".join(sorted(per_session))})
        chosen = select_setting(inner_rows)
        for row in inner_rows:
            row["chosen"] = row is chosen
        selection_rows.extend(inner_rows)
        size, agg = chosen["input_size"], chosen["aggregation"]
        cal_s, test_s = z[f"{size}_{agg}_cal"].astype(np.float64), z[f"{size}_{agg}_test"].astype(np.float64)
        thr_run, per_session = chosen["threshold_run"], json.loads(chosen["thresholds_session"])
        thr_run2 = float(upper_empirical_quantile(cal_s, q2))
        per_session2 = session_thresholds(cal_s, cal_sessions, q2, min_n)
        thr_test, thr_test2 = thresholds_for(test_sessions, per_session, thr_run), thresholds_for(test_sessions, per_session2, thr_run2)
        for n, i in enumerate(test_ids):
            records[i] = {"run": r, "input_size": size, "aggregation": agg, "score": float(test_s[n]), "threshold": float(thr_test[n]),
                          "threshold_q2": float(thr_test2[n]), "session_threshold_used": test_sessions[n] in per_session,
                          "candidates": {f"{s}|{a}": float(z[f"{s}_{a}_test"][n]) for _, s, a in candidates}}
        run_rows.append({"run": r, "calibration_images": len(cal_ids), "calibration_sessions": json.dumps(dict(Counter(cal_sessions)), ensure_ascii=False),
                         "inner_ng_images": len(inner_ids), "test_images": len(test_ids),
                         "chosen_input_size": size, "chosen_aggregation": agg, "inner_recall": chosen["inner_recall"],
                         "inner_auroc": chosen["inner_auroc"], "inner_fpr_loso": chosen["inner_fpr_loso"],
                         "threshold_run": thr_run, "thresholds_session": json.dumps(per_session, ensure_ascii=False),
                         "threshold_run_q2": thr_run2, "thresholds_session_q2": json.dumps(per_session2, ensure_ascii=False)})
        print(f"run {r}: chosen {size} {agg} (inner recall {chosen['inner_recall']:.2f}); thr run {thr_run:.2f}, sessions {per_session}", flush=True)
    write_rows(args.out_dir / "runs.csv", run_rows)
    write_rows(args.out_dir / "selection.csv", selection_rows)
    meta["status"] = "thresholds_frozen"
    (args.out_dir / "run_metadata.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # ------------------------------------------------------------------ evaluation (labels read here)
    labels = np.asarray([1 if info[i]["label"] == "NG" else 0 for i in ids], dtype=np.uint8)
    groups = np.asarray([info[i]["sample_id"] for i in ids])
    sessions = np.asarray([info[i]["session"] for i in ids])
    colours = np.asarray([info[i]["colour"] for i in ids])
    runs = np.asarray([records[i]["run"] for i in ids])
    enrolled = np.asarray([info[i]["enrolled"] == "True" for i in ids])
    score = np.asarray([records[i]["score"] for i in ids])
    thr = np.asarray([records[i]["threshold"] for i in ids])
    thr2 = np.asarray([records[i]["threshold_q2"] for i in ids])
    margin = score - thr
    alerts = {"chosen": (score > thr).astype(np.uint8), "chosen_q2": (score > thr2).astype(np.uint8),
              "v5": np.asarray([int(info[i]["alert"]) for i in ids], dtype=np.uint8)}
    write_rows(args.out_dir / "per_image.csv", [
        {"image_id": i, "sample_id": groups[n], "session": sessions[n], "colour": colours[n], "label": "NG" if labels[n] else "OK",
         "run": int(runs[n]), "enrolled": bool(enrolled[n]), "input_size": records[i]["input_size"], "aggregation": records[i]["aggregation"],
         "score": score[n], "threshold": thr[n], "margin": margin[n], "alert": int(alerts["chosen"][n]),
         "threshold_q2": thr2[n], "alert_q2": int(alerts["chosen_q2"][n]), "session_threshold_used": records[i]["session_threshold_used"],
         "alert_v5": int(alerts["v5"][n])} for n, i in enumerate(ids)])

    def boot(mask: np.ndarray, statistic) -> dict[str, Any]:
        idx = np.flatnonzero(mask)
        return cluster_bootstrap(groups[idx], lambda sub: statistic(idx[sub]), args.resamples, 0.95, 42)["intervals"]

    def op(mask: np.ndarray, v: str) -> dict[str, Any]:
        idx = np.flatnonzero(mask)

        def stat(j: np.ndarray) -> dict[str, float]:
            out = operating(labels[j], alerts[v][j])
            if not (np.isfinite(out["recall"]) and np.isfinite(out["fpr"])):
                raise ValueError("one class")
            return {"recall": out["recall"], "fpr": out["fpr"]}

        return {**operating(labels[idx], alerts[v][idx]), "ci": boot(mask, stat)}

    summary: dict[str, Any] = {"protocol": "D-160", "counts": {}, "operating": {}, "margin_auroc": {}, "per_run_auroc_chosen": {},
                               "oracle_recall_within_run": {}, "candidates_on_test": {}}
    for name, mask in (("enrolled", enrolled), ("all", np.ones(len(ids), dtype=bool))):
        summary["counts"][name] = {"ok": int(((labels == 0) & mask).sum()), "ng": int(((labels == 1) & mask).sum())}
        summary["operating"][name] = {v: op(mask, v) for v in alerts}
        idx = np.flatnonzero(mask)
        summary["margin_auroc"][name] = {**image_metrics(labels[idx], margin[idx], None),
                                         "ci": boot(mask, lambda j: image_metrics(labels[j], margin[j], None))}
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
    sel = {(row["run"], row["input_size"], row["aggregation"]): row for row in selection_rows}
    for _, s, a in candidates:
        al = np.zeros(len(ids), dtype=np.uint8)
        for n, i in enumerate(ids):
            row = sel[(records[i]["run"], s, a)]
            al[n] = records[i]["candidates"][f"{s}|{a}"] > json.loads(row["thresholds_session"]).get(sessions[n], row["threshold_run"])
        o = operating(labels[enrolled], al[enrolled])
        summary["candidates_on_test"][f"{s}|{a}"] = {"tp": o["tp"], "fp": o["fp"], "chosen_in_runs": [int(r) for r in range(k) if sel[(r, s, a)]["chosen"]]}
    summary["chosen_per_run"] = {int(row["run"]): [row["chosen_input_size"], row["chosen_aggregation"]] for row in run_rows}
    summary["thresholds"] = {int(row["run"]): {"run": row["threshold_run"], "session": json.loads(row["thresholds_session"])} for row in run_rows}
    session_rows = []
    for session in sorted(set(sessions)):
        m = sessions == session
        o, o5 = operating(labels[m & enrolled], alerts["chosen"][m & enrolled]), operating(labels[m & enrolled], alerts["v5"][m & enrolled])
        session_rows.append({"session": session, "enrolled_ok": int(((labels == 0) & m & enrolled).sum()), "enrolled_ng": int(((labels == 1) & m & enrolled).sum()),
                             "tp_enrolled": o["tp"], "fp_enrolled": o["fp"], "v5_tp_enrolled": o5["tp"], "v5_fp_enrolled": o5["fp"],
                             "images_with_session_threshold": int(sum(records[i]["session_threshold_used"] for i in np.asarray(ids)[m]))})
    write_rows(args.out_dir / "per_session.csv", session_rows)
    (args.out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, default=float) + "\n", encoding="utf-8")
    meta.update({"status": "complete", "finished_at_utc": datetime.now(timezone.utc).isoformat()})
    (args.out_dir / "run_metadata.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"operating_enrolled": summary["operating"]["enrolled"], "chosen_per_run": summary["chosen_per_run"]}, ensure_ascii=False, indent=1, default=float))


if __name__ == "__main__":
    main()
