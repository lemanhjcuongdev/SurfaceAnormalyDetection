"""Statistics of protocol D-193, written and locked before the core runs were started.

Operating points: TP/FP/FN/TN, Recall, FNR, FPR, precision, F1 at q95 (main) and q90 (second), cluster bootstrap over
specimens (2,000 resamples, seed 42) for Recall, FPR and Recall - FPR. Ranking: AUROC over within-run OK/NG pairs only
(scores of different runs are never compared with each other), with the same bootstrap; the raw pooled AUROC and the
per-run values are reported for information. Paired differences use the same resamples. The S06 branch is described per
run. Read-only; own metric code.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from verify_manuscript_numbers import auroc, confusion, rates  # noqa: E402

N, SEED = 2000, 42


def rows_of(p: Path) -> list[dict[str, str]]:
    with p.open(encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def within_run_auroc(y: np.ndarray, s: np.ndarray, run: np.ndarray) -> float:
    """Share of correctly ordered OK/NG pairs (ties count one half), pairs taken inside each run only."""
    won = pairs = 0.0
    for r in np.unique(run):
        m = run == r
        n1, n0 = int(y[m].sum()), int((1 - y[m]).sum())
        if n1 and n0:
            won += auroc(y[m], s[m]) * n1 * n0
            pairs += n1 * n0
    if pairs == 0:
        raise ValueError("no within-run pair")
    return won / pairs


def bootstrap(groups: np.ndarray, stat) -> dict[str, dict[str, float]]:
    rng = np.random.default_rng(SEED)
    uniq = np.unique(groups)
    members = {g: np.flatnonzero(groups == g) for g in uniq}
    coll: dict[str, list[float]] = defaultdict(list)
    for _ in range(N):
        idx = np.concatenate([members[g] for g in rng.choice(uniq, size=len(uniq), replace=True)])
        try:
            for k, v in stat(idx).items():
                coll[k].append(float(v))
        except ValueError:
            continue
    return {k: {"low": float(np.quantile(v, 0.025)), "high": float(np.quantile(v, 0.975)), "valid": len(v)} for k, v in coll.items()}


def operating(rows, key):
    y = np.array([int(r["label"] == "NG") for r in rows])
    a = np.array([int(r[key]) for r in rows])
    g = np.array([r["sample_id"] for r in rows])
    c = confusion(y, a)
    q = rates(c)

    def stat(i):
        if y[i].sum() == 0 or (1 - y[i]).sum() == 0:
            raise ValueError
        rec, fpr = a[i][y[i] == 1].mean(), a[i][y[i] == 0].mean()
        return {"recall": rec, "fpr": fpr, "recall_minus_fpr": rec - fpr}
    ci = bootstrap(g, stat)
    return {**c, **q, "fnr": 1 - q["recall"], "recall_minus_fpr": q["recall"] - q["fpr"], "ci": ci,
            "better_than_random_alerts": ci["recall_minus_fpr"]["low"] > 0}


def ranking(rows, keys):
    y = np.array([int(r["label"] == "NG") for r in rows])
    run = np.array([int(r["run"]) for r in rows])
    g = np.array([r["sample_id"] for r in rows])
    s = {k: np.array([float(r[k]) for r in rows]) for k in keys}
    out = {}
    for k in keys:
        ci = bootstrap(g, lambda i, k=k: {"a": within_run_auroc(y[i], s[k][i], run[i])})["a"]
        per = {}
        for r in np.unique(run):
            m = run == r
            per[int(r)] = {"ok": int((1 - y[m]).sum()), "ng": int(y[m].sum()), "auroc": auroc(y[m], s[k][m]) if 0 < y[m].sum() < m.sum() else None}
        out[k] = {"within_run_auroc": within_run_auroc(y, s[k], run), "ci": ci, "raw_pooled_auroc": auroc(y, s[k]), "per_run": per}
    return out


def paired(rows, pairs):
    y = np.array([int(r["label"] == "NG") for r in rows])
    run = np.array([int(r["run"]) for r in rows])
    g = np.array([r["sample_id"] for r in rows])
    out = {}
    for a, b in pairs:
        sa, sb = np.array([float(r[a]) for r in rows]), np.array([float(r[b]) for r in rows])
        stat = lambda i, sa=sa, sb=sb: {"d": within_run_auroc(y[i], sa[i], run[i]) - within_run_auroc(y[i], sb[i], run[i])}  # noqa: E731
        out[f"{a} - {b}"] = {"point": stat(np.arange(len(y)))["d"], **bootstrap(g, stat)["d"]}
    return out


def paired_decisions(rows, a, b):
    y = np.array([int(r["label"] == "NG") for r in rows])
    x, z = np.array([int(r[a]) for r in rows]), np.array([int(r[b]) for r in rows])
    g = np.array([r["sample_id"] for r in rows])

    def stat(i):
        if y[i].sum() == 0 or (1 - y[i]).sum() == 0:
            raise ValueError
        return {"recall": x[i][y[i] == 1].mean() - z[i][y[i] == 1].mean(), "fpr": x[i][y[i] == 0].mean() - z[i][y[i] == 0].mean()}
    return {"point": stat(np.arange(len(y))), "ci": bootstrap(g, stat),
            "ng_only_first": int(((y == 1) & (x == 1) & (z == 0)).sum()), "ng_only_second": int(((y == 1) & (x == 0) & (z == 1)).sum()),
            "ok_only_first": int(((y == 0) & (x == 1) & (z == 0)).sum()), "ok_only_second": int(((y == 0) & (x == 0) & (z == 1)).sum())}


def table(rows, by, keys):
    out = {}
    for v in sorted({r[by] for r in rows}):
        sub = [r for r in rows if r[by] == v]
        out[v] = {"ok": sum(r["label"] == "OK" for r in sub), "ng": sum(r["label"] == "NG" for r in sub), "specimens": len({r["sample_id"] for r in sub}),
                  **{k: {"tp": sum(int(r[k]) for r in sub if r["label"] == "NG"), "fp": sum(int(r[k]) for r in sub if r["label"] == "OK")} for k in keys}}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--abcde", type=Path, required=True)
    ap.add_argument("--nested", type=Path, required=True)
    ap.add_argument("--branch", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    v3 = rows_of(a.abcde / "per_image.csv")
    v5 = rows_of(a.nested / "per_image.csv")
    e3 = [r for r in v3 if r["enrolled"] == "True"]
    e5 = [r for r in v5 if r["enrolled"] == "True"]
    by3 = {r["image_id"]: r for r in v3}
    merged = [{**r, **{k: by3[r["image_id"]][k] for k in ("score_A", "score_B", "score_D", "score_E", "alert_C", "alert_D", "alert_E")}} for r in e5]
    res: dict = {"counts": {"enrolled": dict(Counter(r["label"] for r in e5)), "specimens": len({r["sample_id"] for r in e5}),
                            "ng_specimens": len({r["sample_id"] for r in e5 if r["label"] == "NG"}), "all": dict(Counter(r["label"] for r in v5))}}
    res["operating_enrolled"] = {"nested_q95": operating(e5, "alert"), "nested_q90": operating(e5, "alert_q2"), "C_q95": operating(e3, "alert_C"),
                                 "D_q95": operating(e3, "alert_D"), "E_q95": operating(e3, "alert_E")}
    res["operating_all"] = {"nested_q95": operating(v5, "alert"), "nested_q90": operating(v5, "alert_q2"), "D_q95": operating(v3, "alert_D")}
    res["ranking_enrolled"] = ranking(merged, ["score", "score_A", "score_B", "score_D", "score_E"])
    res["paired_enrolled"] = paired(merged, [("score_B", "score_A"), ("score_D", "score_B"), ("score_D", "score_E"), ("score", "score_D")])
    res["paired_decisions_D_vs_E"] = paired_decisions(e3, "alert_D", "alert_E")
    res["paired_decisions_nested_vs_D"] = paired_decisions(merged, "alert", "alert_D")
    res["by_colour"] = table(merged, "colour", ["alert", "alert_q2", "alert_D"])
    res["by_session"] = table(merged, "session", ["alert", "alert_q2", "alert_D"])
    res["unenrolled_by_colour"] = table([r for r in v5 if r["enrolled"] != "True"], "colour", ["alert", "alert_q2"])
    res["chosen"] = {r["run"]: {k: r[k] for k in ("chosen_input_size", "chosen_aggregation", "threshold_run", "threshold_run_q2", "inner_recall", "inner_auroc",
                                                  "inner_fpr_loso", "inner_ng_images", "calibration_images", "model_images")} for r in rows_of(a.nested / "runs.csv")}
    if a.branch:
        b = rows_of(a.branch / "s06_per_image.csv")
        sec = {}
        for name, sel in (("enrolled", [r for r in b if r["enrolled"] == "True"]), ("unregistered", [r for r in b if r["enrolled"] != "True"])):
            per = {}
            for r in range(5):
                sub = [x for x in sel if int(x["run"]) == r]
                ng, ok = [x for x in sub if x["label"] == "NG"], [x for x in sub if x["label"] == "OK"]
                per[r] = {"ng": len(ng), "ok": len(ok), "tp_q95": sum(int(x["alert_q95"]) for x in ng), "fp_q95": sum(int(x["alert_q95"]) for x in ok),
                          "tp_q90": sum(int(x["alert_q90"]) for x in ng), "fp_q90": sum(int(x["alert_q90"]) for x in ok)}
            sec[name] = per
        res["s06_branch"] = sec
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=1, ensure_ascii=False, default=lambda o: o.item() if hasattr(o, "item") else str(o)), encoding="utf-8")
    print("written", a.out)


if __name__ == "__main__":
    main()
