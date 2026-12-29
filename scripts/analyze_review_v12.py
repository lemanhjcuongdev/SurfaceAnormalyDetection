"""Analyses requested by the internal review of paper v1.1 (comments M2, M5, M7, M8, M10, M11; D-215).

Everything is computed from saved outputs of the main nested-selection run (no model is rebuilt or rescored):
per_image.csv, runs.csv, selection.csv, folds.csv, run{r}_scores.npz, the core manifest and the image registry.
Bootstrap: the project's cluster bootstrap over specimens (2,000 resamples, seed 42; resamples that lack OK or NG
images are skipped and counted).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from analyze_core_results import bootstrap, rows_of, within_run_auroc  # noqa: E402

NESTED = ROOT / "runs/internal_cv_core/20261126-nested01"
MANIFEST = ROOT / "data/manifests/internal_v2"
REGISTRY = ROOT / "data/metadata/INTERNAL_IMAGE_REGISTRY.xlsx"


def q_rank(values, q):
    v = sorted(values)
    return v[math.ceil(q * len(v)) - 1]


def counts(rows, key):
    tp = sum(r["label"] == "NG" and r[key] == "1" for r in rows)
    fn = sum(r["label"] == "NG" and r[key] == "0" for r in rows)
    fp = sum(r["label"] == "OK" and r[key] == "1" for r in rows)
    tn = sum(r["label"] == "OK" and r[key] == "0" for r in rows)
    return {"TP": tp, "FP": fp, "FN": fn, "TN": tn}


def operating(rows, key):
    c = counts(rows, key)
    rec = c["TP"] / (c["TP"] + c["FN"]) if c["TP"] + c["FN"] else float("nan")
    fpr = c["FP"] / (c["FP"] + c["TN"]) if c["FP"] + c["TN"] else float("nan")
    y = np.array([r["label"] == "NG" for r in rows], dtype=int)
    a = np.array([int(r[key]) for r in rows])
    g = np.array([r["sample_id"] for r in rows])

    def stat(i):
        if y[i].sum() == 0 or (1 - y[i]).sum() == 0:
            raise ValueError
        rr, ff = a[i][y[i] == 1].mean(), a[i][y[i] == 0].mean()
        return {"recall": rr, "fpr": ff, "j": rr - ff}
    return {**c, "recall": rec, "fpr": fpr, "j": rec - fpr, "ci": bootstrap(g, stat)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out-dir", type=Path, default=ROOT / "runs/review_v12_20261203")
    args = parser.parse_args()
    import pandas as pd

    per = rows_of(NESTED / "per_image.csv")
    runs = {int(r["run"]): r for r in rows_of(NESTED / "runs.csv")}
    sel = rows_of(NESTED / "selection.csv")
    folds = rows_of(NESTED / "folds.csv")
    meta = {r["image_id"]: r for r in rows_of(MANIFEST / "metadata.csv")}
    core = {r["image_id"] for r in rows_of(MANIFEST / "metadata_core.csv")}
    s06 = {r["image_id"] for r in rows_of(MANIFEST / "metadata_s06.csv")}
    ok_sheet = pd.read_excel(REGISTRY, "Anh_OK")
    material = {}
    for s, m in zip(ok_sheet.sample_id.astype(str), ok_sheet.material.astype(str)):
        material.setdefault(s, set()).add(m)
    mat = {s: ("|".join(sorted(v))) for s, v in material.items()}
    enrolled = [r for r in per if r["enrolled"] == "True"]
    out: dict = {}

    # ---------------------------------------------------------------- M2 data flow
    def describe(ids, rows=None):
        ids = list(ids)
        specs = sorted({meta[i]["sample_id"] for i in ids})
        return {"images": len(ids), "OK": sum(meta[i]["label"] == "OK" for i in ids),
                "NG": sum(meta[i]["label"] == "NG" for i in ids), "specimens": len(specs),
                "specimens_with_NG": len({meta[i]["sample_id"] for i in ids if meta[i]["label"] == "NG"}),
                "sessions": sorted({meta[i]["capture_session"][-3:] for i in ids}),
                "materials": dict(Counter(mat.get(s, "unknown") for s in specs)),
                "colours": len({r["colour"] for r in rows}) if rows else None}
    per_ids = {r["image_id"]: r for r in per}
    out["M2_flow"] = {
        "all_252": describe(meta), "core_217": describe(core, per), "s06_branch_35": describe(s06),
        "registered_157": describe([r["image_id"] for r in enrolled], enrolled),
        "unregistered_60": describe([r["image_id"] for r in per if r["enrolled"] != "True"],
                                    [r for r in per if r["enrolled"] != "True"]),
        "specimen_overlap_registered_vs_unregistered": sorted(
            {r["sample_id"] for r in enrolled} & {r["sample_id"] for r in per if r["enrolled"] != "True"}),
        "unknown_colour_ng": sum(r["colour"] == "chua_ghi_mau" for r in per),
    }
    metal = [r for r in enrolled if mat.get(r["sample_id"]) == "kim_loai"]
    out["M2_metal_only"] = {
        "rule": "registered images whose specimen material in Anh_OK is kim_loai only; specimens without OK images "
                "(material unknown) and wood/PU leather excluded; locked predictions, no retraining",
        "excluded_specimens": sorted({r["sample_id"] for r in enrolled} - {r["sample_id"] for r in metal}),
        "n": {"OK": sum(r["label"] == "OK" for r in metal), "NG": sum(r["label"] == "NG" for r in metal),
              "specimens": len({r["sample_id"] for r in metal})},
        "q95": operating(metal, "alert"), "q90": operating(metal, "alert_q2")}

    # ---------------------------------------------------------------- M5 per-fold table + leakage check
    fold_of = {f["sample_id"]: int(f["fold"]) for f in folds}
    m5 = []
    for r in range(5):
        z = np.load(NESTED / f"run{r}_scores.npz")
        test_specs = {meta[i]["sample_id"] for i in z["test_ids"]}
        cal_specs = {meta[i]["sample_id"] for i in z["cal_ids"]}
        inner_specs = {meta[i]["sample_id"] for i in z["inner_ng_ids"]}
        model_folds = [int(x) for x in runs[r]["model_folds"].split()]
        fit_specs = {s for s, f in fold_of.items() if f in model_folds}
        fit_ok_specs = {f["sample_id"] for f in folds if int(f["fold"]) in model_folds and int(f["ok_images"]) > 0}
        chosen = [s for s in sel if int(s["run"]) == r and s["chosen"] == "True"][0]
        test_rows = [x for x in enrolled if int(x["run"]) == r]
        m5.append({
            "run": r, "test_fold": int(runs[r]["test_fold"]), "calibration_fold": int(runs[r]["calibration_fold"]),
            "model_folds": model_folds, "n_fit_ok": int(runs[r]["model_images"]),
            "n_cal_ok_registered": int(runs[r]["calibration_images"]), "n_selection_ng": int(runs[r]["inner_ng_images"]),
            "n_test_registered": {"OK": sum(x["label"] == "OK" for x in test_rows), "NG": sum(x["label"] == "NG" for x in test_rows)},
            "n_test_all": int(runs[r]["test_images"]),
            "chosen": f"{chosen['input_size']}/{chosen['aggregation']}", "q95": float(runs[r]["threshold_run"]),
            "q90": float(runs[r]["threshold_run_q2"]), "selection_recall": float(runs[r]["inner_recall"]),
            "selection_tp": f"{chosen['inner_tp']}/{chosen['inner_ng']}", "selection_auroc": float(runs[r]["inner_auroc"]),
            "test_specimens_in_any_selection_step": sorted(test_specs & (cal_specs | inner_specs | fit_specs)),
            "selection_ng_specimens_with_fit_ok": sorted(inner_specs & fit_ok_specs),
            "selection_ng_specimens_in_calibration_fold": sorted(inner_specs & cal_specs)})
    out["M5_runs"] = m5

    # ---------------------------------------------------------------- M7 calibration audit
    m7 = []
    for r in range(5):
        z = np.load(NESTED / f"run{r}_scores.npz")
        chosen = [s for s in sel if int(s["run"]) == r and s["chosen"] == "True"][0]
        key = f"{chosen['input_size']}_{chosen['aggregation']}"
        cal = z[f"{key}_cal"]
        n = len(cal)
        t95, t90 = q_rank(cal, 0.95), q_rank(cal, 0.90)
        cal_spec = np.array([meta[i]["sample_id"] for i in z["cal_ids"]])
        test_rows = [x for x in enrolled if int(x["run"]) == r]
        ok_test = np.array([float(x["score"]) for x in test_rows if x["label"] == "OK"])
        ng_test = np.array([float(x["score"]) for x in test_rows if x["label"] == "NG"])
        loso = []
        for s in np.unique(cal_spec):
            rest = cal[cal_spec != s]
            t = q_rank(rest, 0.95)
            loso.append({"left_out": str(s), "n": int(len(rest)), "q95": float(t),
                         "test_FP": int((ok_test > t).sum()), "test_TP": int((ng_test > t).sum())})
        ties = int(np.sum(np.isclose(cal, t95)))
        m7.append({"run": r, "n_cal": n, "cal_specimens": int(len(np.unique(cal_spec))),
                   "rank_q95": math.ceil(0.95 * n), "rank_q90": math.ceil(0.90 * n),
                   "q95": float(t95), "q90": float(t90), "max_cal": float(cal.max()),
                   "q95_equals_max": bool(np.isclose(t95, cal.max())), "values_tied_at_q95": ties,
                   "matches_saved": bool(np.isclose(t95, float(runs[r]["threshold_run"])) and np.isclose(t90, float(runs[r]["threshold_run_q2"]))),
                   "test_OK": int(len(ok_test)), "test_FP_q95": int((ok_test > t95).sum()), "test_FP_q90": int((ok_test > t90).sum()),
                   "test_FPR_q95": float((ok_test > t95).mean()) if len(ok_test) else None,
                   "test_FPR_q90": float((ok_test > t90).mean()) if len(ok_test) else None,
                   "loso_q95_range": [min(x["q95"] for x in loso), max(x["q95"] for x in loso)],
                   "loso_test_FP_range": [min(x["test_FP"] for x in loso), max(x["test_FP"] for x in loso)],
                   "loso_test_TP_range": [min(x["test_TP"] for x in loso), max(x["test_TP"] for x in loso)],
                   "loso": loso})
    out["M7_calibration"] = m7

    # ---------------------------------------------------------------- M8 sensitivity, specimen level
    m8 = {"bootstrap": {"resamples": 2000, "seed": 42, "unit": "specimen (sample_id), resampled with replacement",
                        "interval": "2.5% and 97.5% percentiles",
                        "invalid_resamples": "skipped when a resample has no OK or no NG image (operating points) "
                                             "or no within-run OK/NG pair (AUROC); number of valid resamples reported",
                        "scope": "conditional on the saved out-of-fold predictions; models, thresholds and splits are "
                                 "not re-estimated inside the bootstrap"}}
    for name, key in (("q95", "alert"), ("q90", "alert_q2")):
        o = operating(enrolled, key)
        loo = []
        for s in sorted({r["sample_id"] for r in enrolled if r["label"] == "NG"}):
            rest = [r for r in enrolled if r["sample_id"] != s]
            c = counts(rest, key)
            loo.append({"left_out": s, "j": c["TP"] / (c["TP"] + c["FN"]) - c["FP"] / (c["FP"] + c["TN"]), **c})
        ng_specs = defaultdict(list)
        ok_specs = defaultdict(list)
        for r in enrolled:
            (ng_specs if r["label"] == "NG" else ok_specs)[r["sample_id"]].append(r[key] == "1")
        m8[name] = {"point": {k: o[k] for k in ("TP", "FP", "FN", "TN", "recall", "fpr", "j")},
                    "ci": o["ci"], "leave_one_ng_specimen_out": loo,
                    "loo_j_range": [min(x["j"] for x in loo), max(x["j"] for x in loo)],
                    "specimens_with_ng": len(ng_specs),
                    "ng_specimens_with_at_least_one_alert": sum(any(v) for v in ng_specs.values()),
                    "ng_specimens_all_images_alerted": sum(all(v) for v in ng_specs.values()),
                    "ok_only_images_specimens_with_false_alert": sum(any(v) for v in ok_specs.values()),
                    "specimens_with_registered_ok": len(ok_specs)}
    out["M8_sensitivity"] = m8

    # ---------------------------------------------------------------- M10 oracle threshold, post hoc
    per_fold, pooled = 0, None
    detail = []
    for r in range(5):
        rr = [x for x in enrolled if int(x["run"]) == r]
        ok_s = [float(x["score"]) for x in rr if x["label"] == "OK"]
        t = q_rank(ok_s, 0.95)
        tp = sum(float(x["score"]) > t for x in rr if x["label"] == "NG")
        fp = sum(float(x["score"]) > t for x in rr if x["label"] == "OK")
        per_fold += tp
        detail.append({"run": r, "n_ok": len(ok_s), "n_ng": sum(x["label"] == "NG" for x in rr), "t": t, "TP": tp, "FP": fp})
    ok_all = np.array([float(x["score"]) for x in enrolled if x["label"] == "OK"])
    ng_all = np.array([float(x["score"]) for x in enrolled if x["label"] == "NG"])
    allowed = math.floor(0.05 * len(ok_all))
    t_pool = np.sort(ok_all)[len(ok_all) - allowed - 1]
    pooled = {"t": float(t_pool), "FP": int((ok_all > t_pool).sum()), "TP": int((ng_all > t_pool).sum()), "allowed_FP": allowed}
    out["M10_oracle"] = {"rule": "post hoc, on test labels; per run: nearest-rank 95% quantile of that run's registered "
                                 "test OK scores, alert if score > t; pooled: one threshold on raw scores of all runs "
                                 "allowing floor(0.05 x 136) = 6 false alarms",
                         "per_run_total_TP": per_fold, "per_run_total_FP": sum(d["FP"] for d in detail),
                         "per_run": detail, "pooled_raw": pooled,
                         "within_run_auroc_check": within_run_auroc(
                             np.array([x["label"] == "NG" for x in enrolled], dtype=int),
                             np.array([float(x["score"]) for x in enrolled]), np.array([int(x["run"]) for x in enrolled]))}

    # ---------------------------------------------------------------- M11 suggestions, workload, cost
    def suggestion(r):
        if r["enrolled"] != "True":
            return "route_unregistered"
        return "NG_alert" if r["alert"] == "1" else "review" if r["alert_q2"] == "1" else "OK"
    tab = Counter((suggestion(r), r["label"]) for r in per)
    n = len(per)
    unreg = [r for r in per if r["enrolled"] != "True"]
    pol90 = len(unreg) + sum(r["alert_q2"] == "1" for r in enrolled)
    pol95 = len(unreg) + sum(r["alert"] == "1" for r in enrolled)
    ng_not_routed_90 = sum(r["label"] == "NG" and r["alert_q2"] == "0" for r in enrolled)
    ng_not_routed_95 = sum(r["label"] == "NG" and r["alert"] == "0" for r in enrolled)
    c95, c90 = counts(enrolled, "alert"), counts(enrolled, "alert_q2")
    out["M11_workload"] = {
        "table_4x2": {s: {"OK": tab[(s, "OK")], "NG": tab[(s, "NG")]} for s in ("OK", "review", "NG_alert", "route_unregistered")},
        "unregistered": {"images": len(unreg), "share": len(unreg) / n, "OK": sum(r["label"] == "OK" for r in unreg),
                         "NG": sum(r["label"] == "NG" for r in unreg)},
        "policy_q90_or_unregistered": {"to_inspector": pol90, "share": pol90 / n, "NG_not_routed": ng_not_routed_90,
                                       "NG_auto_alert": c90["TP"]},
        "policy_q95_or_unregistered": {"to_inspector": pol95, "share": pol95 / n, "NG_not_routed": ng_not_routed_95,
                                       "NG_auto_alert": c95["TP"]},
        "cost_registered": {f"cFN/cFP={k}": {"q95": k * c95["FN"] + c95["FP"], "q90": k * c90["FN"] + c90["FP"]}
                            for k in (1, 2, 5, 10)},
        "cost_note": "C = cFN*FN + cFP*FP with cFP = 1, registered colours only (136 OK, 21 NG); illustrative ratios, "
                     "inspection cost of routed images and inspector miss rate not included"}

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "review_v12_analyses.json").write_text(json.dumps(out, ensure_ascii=False, indent=2, default=str),
                                                           encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k not in ("M7_calibration", "M8_sensitivity")},
                     ensure_ascii=False, indent=1, default=str)[:9000])


if __name__ == "__main__":
    main()
