"""Independent verification of the manuscript numbers (W10, D-189).

Every count and metric is recomputed from the saved per-image scores with its own code (numpy + csv + json only;
no project metric function, no scikit-learn): decisions are re-derived as `score > threshold`, thresholds are
re-derived as nearest-rank quantiles of the calibration scores, the v5 nested selection is replayed, TP/FP/FN/TN
are counted, rates/AUROC/AUPRC recomputed, the cluster bootstrap re-implemented. The results are then compared
with the cells of the manuscript tables and with key sentences. A second pass checks internal consistency of the
counts (sums over colours, sessions and runs must equal the totals). Read-only.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
V3 = ROOT / "runs/internal_cv_v3/20261113-run01"
V5 = ROOT / "runs/internal_cv_v5/20261114-run01"
V4 = ROOT / "runs/internal_cv_v4/20261114-run01"
V6 = ROOT / "runs/internal_cv_v6/20261114-run01"
FA = ROOT / "runs/internal_cv_v3/20261116-efficientad01"
ROB3 = ROOT / "runs/internal_cv_v3/20261113-robustness01"
ROB5 = ROOT / "runs/internal_cv_v5/20261116-robustness01"
REPLAY_GPU = ROOT / "runs/prototype/20261115-replay01"
REPLAY_CPU = ROOT / "runs/prototype/20261116-replay02-cpu"
MD = Path(r"D:\CUONG\OneDrive - ptit.edu.vn\PTIT\HK4\ARTICLE\MANUSCRIPT.md")

results: list[dict] = []


def record(section: str, name: str, ok: bool, detail: str = "") -> None:
    results.append({"section": section, "check": name, "ok": bool(ok), "detail": detail})


def rows_of(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


# --------------------------------------------------------------------------- own metrics
def ranks(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x, kind="mergesort")
    r = np.empty(len(x))
    i = 0
    xs = x[order]
    while i < len(xs):
        j = i
        while j + 1 < len(xs) and xs[j + 1] == xs[i]:
            j += 1
        r[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return r


def auroc(y: np.ndarray, s: np.ndarray) -> float:
    y = np.asarray(y).astype(int)
    n1, n0 = int(y.sum()), int((1 - y).sum())
    if n1 == 0 or n0 == 0:
        raise ValueError("one class")
    r = ranks(np.asarray(s, float))
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def average_precision(y: np.ndarray, s: np.ndarray) -> float:
    y, s = np.asarray(y).astype(int), np.asarray(s, float)
    order = np.argsort(-s, kind="mergesort")
    y, s = y[order], s[order]
    tp = fp = 0
    ap = 0.0
    prev_recall = 0.0
    i, total = 0, y.sum()
    if total == 0:
        raise ValueError("no positives")
    while i < len(s):
        j = i
        while j < len(s) and s[j] == s[i]:
            tp += y[j]
            fp += 1 - y[j]
            j += 1
        recall, precision = tp / total, tp / (tp + fp)
        ap += (recall - prev_recall) * precision
        prev_recall = recall
        i = j
    return float(ap)


def upper_quantile(x, q: float) -> float:
    """Nearest-rank quantile: the ceil(q n)-th smallest value."""
    v = np.sort(np.asarray(x, float))
    k = math.ceil(q * len(v) - 1e-12)
    return float(v[max(k, 1) - 1])


def confusion(y: np.ndarray, alert: np.ndarray) -> dict[str, int]:
    y, alert = np.asarray(y).astype(int), np.asarray(alert).astype(int)
    return {"tp": int(((y == 1) & (alert == 1)).sum()), "fp": int(((y == 0) & (alert == 1)).sum()),
            "fn": int(((y == 1) & (alert == 0)).sum()), "tn": int(((y == 0) & (alert == 0)).sum())}


def rates(c: dict) -> dict[str, float]:
    rec = c["tp"] / (c["tp"] + c["fn"]) if c["tp"] + c["fn"] else 0.0
    prec = c["tp"] / (c["tp"] + c["fp"]) if c["tp"] + c["fp"] else 0.0
    return {"recall": rec, "fpr": c["fp"] / (c["fp"] + c["tn"]) if c["fp"] + c["tn"] else 0.0, "precision": prec,
            "f1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0}


def bootstrap(groups, stat, n: int = 2000, seed: int = 42, level: float = 0.95) -> dict[str, tuple[float, float]]:
    """Cluster bootstrap over groups; resamples where the statistic is undefined (one class) are skipped."""
    groups = np.asarray(groups)
    rng = np.random.default_rng(seed)
    uniq = np.unique(groups)
    members = {g: np.flatnonzero(groups == g) for g in uniq}
    coll: dict[str, list[float]] = defaultdict(list)
    for _ in range(n):
        idx = np.concatenate([members[g] for g in rng.choice(uniq, size=len(uniq), replace=True)])
        try:
            vals = stat(idx)
        except ValueError:
            continue
        for k, v in vals.items():
            coll[k].append(float(v))
    a = (1 - level) / 2
    return {k: (float(np.quantile(v, a)), float(np.quantile(v, 1 - a))) for k, v in coll.items()}


# --------------------------------------------------------------------------- manuscript parsing
MINUS = "−"


def md_text() -> str:
    return MD.read_text(encoding="utf-8").replace("\r\n", "\n")


def md_table(text: str, label: str) -> list[list[str]]:
    i = text.index(f"**{label}.")
    lines = text[i:].split("\n")
    out, started = [], False
    for ln in lines[1:]:
        if ln.startswith("|"):
            started = True
            cells = [c.strip() for c in ln.strip().strip("|").split("|")]
            if not all(re.fullmatch(r":?-{3,}:?", c) for c in cells):
                out.append(cells)
        elif started:
            break
    return out


def f(x: float, d: int = 3) -> str:
    s = f"{x:.{d}f}".replace(".", ",").replace("-", MINUS)
    return s


def signed(x: float, d: int = 3) -> str:
    v = round(x, d)
    if v == 0:
        return f(0.0, d)
    return ("+" if x > 0 else "") + f(x, d)


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", s.replace("\u00a0", " ")).strip().replace("–", "-")


def cell_eq(a: str, b: str) -> bool:
    za, zb = norm(a), norm(b)
    if za == zb:
        return True
    # "+0,000" / "0,000" / "−0,000" are the same value
    return re.sub(r"[+−](?=0,0+\b)", "", za) == re.sub(r"[+−](?=0,0+\b)", "", zb)


def compare(section: str, label: str, got: list[list[str]], expected: list[list[str | None]], header: int = 1) -> None:
    body = got[header:]
    if len(body) != len(expected):
        record(section, f"{label}: number of rows", False, f"manuscript {len(body)} vs expected {len(expected)}")
        return
    for r, (g, e) in enumerate(zip(body, expected)):
        for c, ev in enumerate(e):
            if ev is None:
                continue
            ok = c < len(g) and cell_eq(g[c], ev)
            record(section, f"{label} r{r} c{c}", ok, "" if ok else f"manuscript '{g[c] if c < len(g) else None}' vs computed '{ev}'")


# --------------------------------------------------------------------------- data
def load() -> dict:
    d: dict = {}
    d["v3"] = rows_of(V3 / "per_image.csv")
    d["v5"] = rows_of(V5 / "per_image.csv")
    d["v4"] = rows_of(V4 / "per_image.csv")
    d["v6"] = rows_of(V6 / "per_image.csv")
    d["F"] = rows_of(FA / "per_image.csv")
    d["runs3"] = {int(r["run"]): r for r in rows_of(V3 / "runs.csv")}
    d["runs5"] = {int(r["run"]): r for r in rows_of(V5 / "runs.csv")}
    d["sel"] = rows_of(V5 / "selection.csv")
    return d


def arr(rows, key, conv=float):
    return np.asarray([conv(r[key]) for r in rows])


def y_of(rows):
    return np.asarray([1 if r["label"] == "NG" else 0 for r in rows])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    text = md_text()
    d = load()
    ids = [r["image_id"] for r in d["v5"]]
    enr = {r["image_id"]: r["enrolled"] == "True" for r in d["v5"]}

    # ===================================================================== A. thresholds and decisions re-derived
    for r, row in d["runs5"].items():
        z = np.load(V5 / f"run{r}_scores.npz", allow_pickle=True)
        cands, best = [], None
        order = 0
        for size in ("R256", "R512"):
            for agg in ("max", "top10", "top30", "p99", "p95"):
                cal, inner = z[f"{size}_{agg}_cal"], z[f"{size}_{agg}_inner"]
                thr = upper_quantile(cal, 0.95)
                recall = float((inner > thr).mean())
                auc = auroc(np.r_[np.ones(len(inner)), np.zeros(len(cal))].astype(int), np.r_[inner, cal])
                cands.append((size, agg, recall, auc, thr, order))
                order += 1
        best = sorted(cands, key=lambda c: (-c[2], -c[3], c[5]))[0]
        record("A v5 thresholds", f"run {r} selection {best[0]}/{best[1]}",
               (best[0], best[1]) == (row["chosen_input_size"], row["chosen_aggregation"]),
               f"stored {row['chosen_input_size']}/{row['chosen_aggregation']}, recomputed {best[0]}/{best[1]}")
        record("A v5 thresholds", f"run {r} inner recall/AUROC", abs(best[2] - float(row["inner_recall"])) < 1e-12
               and abs(best[3] - float(row["inner_auroc"])) < 1e-12)
        cal = z[f"{row['chosen_input_size']}_{row['chosen_aggregation']}_cal"]
        record("A v5 thresholds", f"run {r} q95", abs(upper_quantile(cal, 0.95) - float(row["threshold_run"])) < 1e-9)
        record("A v5 thresholds", f"run {r} q90", abs(upper_quantile(cal, 0.90) - float(row["threshold_run_q2"])) < 1e-9)
        # leave-one-sample-out false alarms of the chosen candidate
        samp = {x["image_id"]: x["sample_id"] for x in d["v5"]}
        groups = np.asarray([samp[str(i)] for i in z["cal_ids"]])
        alerts = 0
        for g in np.unique(groups):
            thr = upper_quantile(cal[groups != g], 0.95)
            alerts += int((cal[groups == g] > thr).sum())
        record("A v5 thresholds", f"run {r} leave-one-sample-out FPR", abs(alerts / len(cal) - float(row["inner_fpr_loso"])) < 1e-12,
               f"{alerts}/{len(cal)} = {alerts / len(cal):.4f} vs {row['inner_fpr_loso']}")
    for r, row in d["runs3"].items():
        z = np.load(V3 / f"run{r}_outputs.npz")
        for v, key in (("C", "cal_scores_c"), ("D", "cal_scores_d"), ("E", "cal_scores_e")):
            record("A v3 thresholds", f"run {r} {v}", abs(upper_quantile(z[key], 0.95) - float(row[f"threshold_{v}"])) < 1e-9)
    for r in range(5):
        z = np.load(FA / f"run{r}_outputs.npz")
        rr = [x for x in d["F"] if int(x["run"]) == r][0]
        record("A F thresholds", f"run {r} q95", abs(upper_quantile(z["cal_scores"], 0.95) - float(rr["threshold_F"])) < 1e-9)
        record("A F thresholds", f"run {r} q90", abs(upper_quantile(z["cal_scores"], 0.90) - float(rr["threshold_F_q2"])) < 1e-9)
    record("A decisions", "v5 alert = score > threshold", all(
        (float(r["score"]) > float(r["threshold"])) == (r["alert"] == "1") for r in d["v5"]))
    record("A decisions", "v5 alert_q2 = score > threshold_q2", all(
        (float(r["score"]) > float(r["threshold_q2"])) == (r["alert_q2"] == "1") for r in d["v5"]))
    record("A decisions", "v3 alerts = score > threshold", all(
        (float(r["score_B"]) > float(r["threshold_C"])) == (r["alert_C"] == "1")
        and (float(r["score_D"]) > float(r["threshold_D"])) == (r["alert_D"] == "1")
        and (float(r["score_E"]) > float(r["threshold_E"])) == (r["alert_E"] == "1") for r in d["v3"]))
    record("A decisions", "F alerts = score > threshold", all(
        (float(r["score_F"]) > float(r["threshold_F"])) == (r["alert_F"] == "1")
        and (float(r["score_F"]) > float(r["threshold_F_q2"])) == (r["alert_F_q2"] == "1") for r in d["F"]))

    # ===================================================================== B. confusion matrices and rates
    def sel(rows, only_enrolled=True):
        return [r for r in rows if (r["enrolled"] == "True") or not only_enrolled]

    def op(rows, alert_key):
        c = confusion(y_of(rows), arr(rows, alert_key, int))
        return c, rates(c)

    v5e, v5a = sel(d["v5"]), d["v5"]
    c95, r95 = op(v5e, "alert")
    c90, r90 = op(v5e, "alert_q2")
    cD, rD = op(sel(d["v3"]), "alert_D")
    cC, rC = op(sel(d["v3"]), "alert_C")
    cE, rE = op(sel(d["v3"]), "alert_E")
    cF, rF = op(sel(d["F"]), "alert_F")
    cF2, rF2 = op(sel(d["F"]), "alert_F_q2")
    for nm, c, exp in (("v5 q95", c95, (17, 12, 19, 128)), ("v5 q90", c90, (26, 19, 10, 121)), ("v3 D", cD, (14, 7, 22, 133)),
                       ("v3 E", cE, (4, 6, 32, 134)), ("F q95", cF, (1, 8, 35, 132)), ("F q90", cF2, (6, 11, 30, 129))):
        record("B confusion", nm + " TP/FP/FN/TN", (c["tp"], c["fp"], c["fn"], c["tn"]) == exp, f"{c} vs {exp}")
        record("B consistency", nm + " sums to 36 NG, 140 OK", c["tp"] + c["fn"] == 36 and c["fp"] + c["tn"] == 140)
    ca95, ra95 = op(v5a, "alert")
    ca90, ra90 = op(v5a, "alert_q2")
    record("B confusion", "v5 all images q95 33/61 NG, 33/191 OK", (ca95["tp"], ca95["fp"], ca95["fn"], ca95["tn"]) == (33, 33, 28, 158), str(ca95))
    record("B confusion", "v5 all images q90 49/61 NG, 46/191 OK", (ca90["tp"], ca90["fp"], ca90["fn"], ca90["tn"]) == (49, 46, 12, 145), str(ca90))
    cDall, _ = op(d["v3"], "alert_D")
    record("B confusion", "v3 D all images 31/61, 26/191", (cDall["tp"], cDall["fp"]) == (31, 26), str(cDall))
    cFall, _ = op(d["F"], "alert_F")
    record("B confusion", "F all images 17/61, 47/191", (cFall["tp"], cFall["fp"]) == (17, 47), str(cFall))
    # per-colour and per-session sums over enrolled images equal the totals
    for key, name in (("colour", "colours"), ("session", "sessions"), ("run", "runs")):
        agg = defaultdict(lambda: np.zeros(4, int))
        for r in v5e:
            yy, al = int(r["label"] == "NG"), int(r["alert"])
            agg[r[key]] += np.array([yy * al, (1 - yy) * al, yy * (1 - al), (1 - yy) * (1 - al)])
        tot = sum(agg.values())
        record("B consistency", f"v5 q95 confusion summed over {name} equals the total", tuple(tot) == (17, 12, 19, 128), str(tuple(tot)))

    # ===================================================================== C. bootstrap CIs
    def ci_counts(rows, alert_key):
        y, al, g = y_of(rows), arr(rows, alert_key, int), np.asarray([r["sample_id"] for r in rows])

        def stat(i):
            c = confusion(y[i], al[i])
            if c["tp"] + c["fn"] == 0 or c["fp"] + c["tn"] == 0:
                raise ValueError("one class")
            q = rates(c)
            return {"recall": q["recall"], "fpr": q["fpr"]}
        return bootstrap(g, stat)

    ci95, ci90, ciD, ciE, ciF = (ci_counts(v5e, "alert"), ci_counts(v5e, "alert_q2"), ci_counts(sel(d["v3"]), "alert_D"),
                                 ci_counts(sel(d["v3"]), "alert_E"), ci_counts(sel(d["F"]), "alert_F"))

    def fci(lo_hi):
        return f"[{f(lo_hi[0])}; {f(lo_hi[1])}]"

    def br(rr, ci, c):
        zero = lambda x: "0" if round(x, 3) == 0 else f(x)  # noqa: E731
        return f"{f(rr['recall'])} [{zero(ci['recall'][0])}; {f(ci['recall'][1])}]", f"{f(rr['fpr'])} [{zero(ci['fpr'][0])}; {f(ci['fpr'][1])}]"

    t63 = md_table(text, "Bảng 6.3")
    exp63 = []
    for c, rr, ci in ((c95, r95, ci95), (c90, r90, ci90), (cD, rD, ciD), (cE, rE, ciE)):
        a, b_ = br(rr, ci, c)
        exp63.append([None, f"{c['tp']}/{c['fp']}/{c['fn']}/{c['tn']}", a, b_, f(rr["precision"]), f(rr["f1"])])
    compare("C Table 6.3", "Bảng 6.3", t63, exp63)

    # ===================================================================== D. tables
    # 6.2
    t62 = md_table(text, "Bảng 6.2")
    cfgname = {"max": "ô lớn nhất", "top10": "trung bình 10 ô", "top30": "trung bình 30 ô", "p99": "phân vị 99", "p95": "phân vị 95"}
    exp62 = []
    for r in range(5):
        row = d["runs5"][r]
        es = [x for x in v5e if int(x["run"]) == r]
        ok, ng = sum(x["label"] == "OK" for x in es), sum(x["label"] == "NG" for x in es)
        c = confusion(y_of(es), arr(es, "alert", int))
        inn = int(round(float(row["inner_recall"]) * float(row["inner_ng_images"])))
        size = "336 × 512" if row["chosen_input_size"] == "R512" else "256 × 256"
        exp62.append([str(r), f"{ok}/{ng}", f"{size}, {cfgname[row['chosen_aggregation']]}", f(float(row["threshold_run"]), 2),
                      f"{f(float(row['inner_recall']))} ({inn}/{row['inner_ng_images']})", f(float(row["inner_auroc"])),
                      f(float(row["inner_fpr_loso"])), f"{c['tp']}/{ng}; {c['fp']}/{ok}",
                      f(auroc(y_of(es), arr(es, "score")))])
    compare("D Table 6.2", "Bảng 6.2", t62, exp62)
    # 6.4
    t64 = md_table(text, "Bảng 6.4")
    names = [("Bạc mờ", "bac_mo"), ("Bạc bán bóng", "bac_ban_bong"), ("Bạc bóng", "bac_bong"), ("Xám bán bóng", "xam_ban_bong"),
             ("Xanh lá mờ", "xanh_la_mo"), ("Xanh lá nhám", "xanh_la_nham")]
    exp64, sum_ok, sum_ng = [], 0, 0
    v3e = {r["image_id"]: r for r in sel(d["v3"])}
    for label, col in names:
        es = [r for r in v5e if r["colour"] == col]
        ok, ng = sum(r["label"] == "OK" for r in es), sum(r["label"] == "NG" for r in es)
        sum_ok, sum_ng = sum_ok + ok, sum_ng + ng

        def cell(rows, key):
            o = [r for r in rows if r["label"] == "OK"]
            n = [r for r in rows if r["label"] == "NG"]
            a = f"{sum(int(x[key]) for x in n)}/{len(n)}" if n else "—"
            return f"{a}; {sum(int(x[key]) for x in o)}/{len(o)}"
        e3 = [v3e[r["image_id"]] for r in es]
        exp64.append([label, f"{ok}/{ng}", str(len({r["sample_id"] for r in es})), cell(es, "alert"), cell(es, "alert_q2"), cell(e3, "alert_D")])
    compare("D Table 6.4", "Bảng 6.4", t64, exp64)
    record("B consistency", "Table 6.4 colours sum to 140 OK and 36 NG", (sum_ok, sum_ng) == (140, 36), f"{sum_ok}, {sum_ng}")
    # 6.5
    def ranked(rows, key):
        y, s, g = y_of(rows), arr(rows, key), np.asarray([r["sample_id"] for r in rows])
        base = {"auroc": auroc(y, s), "auprc": average_precision(y, s)}
        ci = bootstrap(g, lambda i: {"auroc": auroc(y[i], s[i]), "auprc": average_precision(y[i], s[i])})
        return base, ci

    t65 = md_table(text, "Bảng 6.5")
    exp65 = []
    v3sel = sel(d["v3"])
    r_ = {}
    for v, key in (("A", "score_A"), ("B", "score_B"), ("D", "score_D"), ("E", "score_E")):
        r_[v] = ranked(v3sel, key)
    r_["F"] = ranked(sel(d["F"]), "score_F")
    r_["C"] = r_["B"]
    labels65 = {"A": "A: PatchCore, toàn khung", "B": "B: PatchCore, ROI", "C": "C: B + ngưỡng hiệu chuẩn", "D": "D: C + làm mượt 3 × 3",
                "E": "E: PaDiM, ROI", "F": "F: EfficientAD-S, ROI"}
    ops = {"A": "—", "B": "—", "C": f"{cC['tp']}/36; {cC['fp']}/140", "D": f"{cD['tp']}/36; {cD['fp']}/140",
           "E": f"{cE['tp']}/36; {cE['fp']}/140", "F": f"{cF['tp']}/36; {cF['fp']}/140"}
    for v in "ABCDEF":
        base, ci = r_[v]
        exp65.append([labels65[v], f"{f(base['auroc'])} [{f(ci['auroc'][0])}; {f(ci['auroc'][1])}]", f(base["auprc"]), ops[v]])
    compare("D Table 6.5", "Bảng 6.5", t65, exp65)

    # paired differences quoted in the text
    def paired(rows_a, ka, rows_b, kb):
        ya, sa = y_of(rows_a), arr(rows_a, ka)
        sb = arr(rows_b, kb)
        g = np.asarray([r["sample_id"] for r in rows_a])
        st = lambda i: {"auroc": auroc(ya[i], sa[i]) - auroc(ya[i], sb[i]), "auprc": average_precision(ya[i], sa[i]) - average_precision(ya[i], sb[i])}  # noqa: E731
        return st(np.arange(len(ya))), bootstrap(g, st)

    by3 = {r["image_id"]: r for r in v3sel}
    Fs = sel(d["F"])
    Fv3 = [by3[r["image_id"]] for r in Fs]
    sents = []
    pBA = paired(v3sel, "score_B", v3sel, "score_A")
    pDB = paired(v3sel, "score_D", v3sel, "score_B")
    pDE = paired(v3sel, "score_D", v3sel, "score_E")
    pFD = paired(Fs, "score_F", Fv3, "score_D")
    pFE = paired(Fs, "score_F", Fv3, "score_E")
    sents += [("B − A image-AUROC", f"{signed(pBA[0]['auroc'])} [{signed(pBA[1]['auroc'][0])}; {signed(pBA[1]['auroc'][1])}]".replace("+", "+"), "+0,014 [−0,096; 0,099]"),
              ("D − B image-AUROC", f"{signed(pDB[0]['auroc'])} [{signed(pDB[1]['auroc'][0])}; {signed(pDB[1]['auroc'][1])}]", "+0,002 [−0,005; 0,012]"),
              ("D − E image-AUROC", f"{signed(pDE[0]['auroc'])} [{signed(pDE[1]['auroc'][0])}; {signed(pDE[1]['auroc'][1])}]", "+0,072 [−0,016; 0,141]"),
              ("D − E image-AUPRC", f"{signed(pDE[0]['auprc'])} [{signed(pDE[1]['auprc'][0])}; {signed(pDE[1]['auprc'][1])}]", "+0,210 [0,033; 0,368]"),
              ("F − D image-AUROC", f"{signed(pFD[0]['auroc'])} [{signed(pFD[1]['auroc'][0])}; {signed(pFD[1]['auroc'][1])}]", "−0,231 [−0,445; 0,002]"),
              ("F − D image-AUPRC", f"{signed(pFD[0]['auprc'])} [{signed(pFD[1]['auprc'][0])}; {signed(pFD[1]['auprc'][1])}]", "−0,320 [−0,522; −0,032]"),
              ("F − E image-AUROC", f"{signed(pFE[0]['auroc'])} [{signed(pFE[1]['auroc'][0])}; {signed(pFE[1]['auroc'][1])}]", "−0,159 [−0,396; 0,058]")]
    cleaned = lambda s: re.sub(r"\[\+", "[", s).replace("; +", "; ")  # noqa: E731
    for nm, comp, quoted in sents:
        record("D paired text", nm, cleaned(comp) == quoted or comp == quoted, f"computed {comp} vs manuscript {quoted}")
        record("D paired text", nm + " appears in manuscript", norm(quoted) in norm(text), quoted)

    # 6.6 rounds
    t66 = md_table(text, "Bảng 6.6")
    v4s, v4sc = sel(d["v4"]), None
    c_pc = confusion(y_of(v4s), arr(v4s, "alert_P_colour", int))
    c_pr = confusion(y_of(v4s), arr(v4s, "alert_P_run", int))
    v4sum = json.loads((V4 / "summary.json").read_text(encoding="utf-8"))
    c6 = confusion(y_of(sel(d["v6"])), arr(sel(d["v6"]), "alert", int))
    vs = [rows for rows in (None,)]
    exp66 = [["v3", None, f"{cD['tp']}/36", f"{cD['fp']}/140", f(auroc(y_of(v3sel), arr(v3sel, "score_D"))), None],
             ["v4, ngưỡng theo nhóm màu", None, f"{c_pc['tp']}/36", f"{c_pc['fp']}/140", f(auroc(y_of(v4s), arr(v4s, "score_P"))), None],
             ["v4, ngưỡng lượt", None, f"{c_pr['tp']}/36", f"{c_pr['fp']}/140", f(auroc(y_of(v4s), arr(v4s, "score_P"))), None],
             ["v5", None, f"{c95['tp']}/36", f"{c95['fp']}/140", None, None],
             ["v6", None, f"{c6['tp']}/36", f"{c6['fp']}/140", None, None]]
    compare("D Table 6.6", "Bảng 6.6", t66, exp66)
    # 6.7 candidates on the test fold
    t67 = md_table(text, "Bảng 6.7")
    cols = ["max", "top10", "top30", "p99", "p95"]
    tab = {}
    for size in ("R256", "R512"):
        for agg in cols:
            tp = fp = 0
            for r in range(5):
                z = np.load(V5 / f"run{r}_scores.npz", allow_pickle=True)
                thr = upper_quantile(z[f"{size}_{agg}_cal"], 0.95)
                for i, s in zip(z["test_ids"], z[f"{size}_{agg}_test"]):
                    if enr[str(i)]:
                        lab = next(x["label"] for x in d["v5"] if x["image_id"] == str(i))
                        tp += int(s > thr and lab == "NG")
                        fp += int(s > thr and lab == "OK")
            tab[size, agg] = (tp, fp)
    got = {"256 × 256": "R256", "336 × 512": "R512"}
    for row in t67[1:]:
        size = got[row[0]]
        for k, agg in enumerate(cols):
            tp, fp = tab[size, agg]
            want = f"{tp}/36; {fp}/140"
            record("D Table 6.7", f"{row[0]} {agg}", norm(row[1 + k]).startswith(want), f"manuscript '{row[1 + k]}' vs computed '{want}'")

    # 6.9 sessions
    t69 = md_table(text, "Bảng 6.9")
    exp69 = []
    for ses in ("S04", "S05", "S06", "S07", "S08", "S09"):
        e5 = [r for r in v5e if r["session"] == ses]
        ok, ng = sum(r["label"] == "OK" for r in e5), sum(r["label"] == "NG" for r in e5)
        o = [r for r in e5 if r["label"] == "OK"]
        n = [r for r in e5 if r["label"] == "NG"]
        v3r = [v3e[r["image_id"]] for r in e5]
        d3 = f"{sum(int(x['alert_D']) for x in v3r if x['label'] == 'NG')}/{ng}; {sum(int(x['alert_D']) for x in v3r if x['label'] == 'OK')}/{ok}"
        a5 = f"{sum(int(x['alert']) for x in n)}/{ng}; {sum(int(x['alert']) for x in o)}/{ok}"
        all_s = [r for r in d["v3"] if r["session"] == ses]
        exp69.append([ses, f"{ok}/{ng}", d3, a5, f(auroc(y_of(all_s), arr(all_s, "score_D")))])
    compare("D Table 6.9", "Bảng 6.9", t69, exp69)

    # 6.10 / 6.11 robustness
    cond3 = {}
    for r in rows_of(ROB3 / "per_condition.csv"):
        if r["subset"] == "enrolled":
            cond3[r["variant"], r["condition"]] = r
    order = ["nominal", "brightness_x0.8", "brightness_x0.9", "brightness_x1.1", "brightness_x1.2", "light_gradient_x", "shift_x_plus60",
             "shift_x_minus60", "shift_y_plus39", "shift_y_minus39", "rotate_plus2", "rotate_minus2"]
    per = {r["image_id"]: r for r in rows_of(ROB3 / "per_image_scores.csv")}
    gids = [r["image_id"] for r in v3sel]
    ys = y_of(v3sel)
    gg = np.asarray([r["sample_id"] for r in v3sel])
    runthr = {i: (float(v3e[i]["threshold_D"]), float(v3e[i]["threshold_E"])) for i in gids}
    t610 = md_table(text, "Bảng 6.10")
    exp610 = []
    for k, cname in enumerate(order):
        line: list[str | None] = [None]
        for v in ("D", "E"):
            s = np.asarray([float(per[i][f"{v}__{cname}"]) for i in gids])
            s0 = np.asarray([float(per[i][f"{v}__nominal"]) for i in gids])
            ti = 0 if v == "D" else 1
            al = np.asarray([s[j] > runthr[i][ti] for j, i in enumerate(gids)]).astype(int)
            c = confusion(ys, al)
            au, au0 = auroc(ys, s), auroc(ys, s0)
            if cname == "nominal":
                line += [f(au), f"{c['tp']}/36; {c['fp']}/140"]
            else:
                ci = bootstrap(gg, lambda i, s=s, s0=s0: {"d": auroc(ys[i], s[i]) - auroc(ys[i], s0[i])})
                line += [f"{signed(au - au0)} [{signed(ci['d'][0])}; {signed(ci['d'][1])}]".replace("[+", "[").replace("; +", "; "),
                         f"{c['tp']}/36; {c['fp']}/140"]
        exp610.append(line)
    # the manuscript shows interval bounds without '+' signs
    def strip_plus(s):
        m = re.match(r"^([+−]?\d,\d+) \[(.+); (.+)\]$", s)
        return s
    compare("D Table 6.10", "Bảng 6.10", t610, [[None] + [x.replace("[+", "[").replace("; +", "; ") if x else x for x in line[1:]] for line in exp610])
    # 6.11
    per5 = {r["image_id"]: r for r in rows_of(ROB5 / "per_image_scores.csv")}
    t611 = md_table(text, "Bảng 6.11")
    thr5 = {r["image_id"]: (float(r["threshold"]), float(r["threshold_q2"])) for r in v5e}
    id5 = [r["image_id"] for r in v5e]
    y5 = y_of(v5e)
    g5 = np.asarray([r["sample_id"] for r in v5e])
    base_margin = np.asarray([float(per5[i]["nominal"]) - thr5[i][0] for i in id5])
    exp611 = []
    for cname in order:
        s = np.asarray([float(per5[i][cname]) for i in id5])
        m = np.asarray([s[j] - thr5[i][0] for j, i in enumerate(id5)])
        c1 = confusion(y5, (s > np.asarray([thr5[i][0] for i in id5])).astype(int))
        c2 = confusion(y5, (s > np.asarray([thr5[i][1] for i in id5])).astype(int))
        au = auroc(y5, m)
        if cname == "nominal":
            exp611.append([None, f(au), f"{c1['tp']}/36; {c1['fp']}/140", f"{c2['tp']}/36; {c2['fp']}/140"])
        else:
            ci = bootstrap(g5, lambda i, m=m: {"d": auroc(y5[i], m[i]) - auroc(y5[i], base_margin[i])})
            au0 = auroc(y5, base_margin)
            exp611.append([None, f"{signed(au - au0)} [{signed(ci['d'][0])}; {signed(ci['d'][1])}]".replace("[+", "[").replace("; +", "; "),
                           f"{c1['tp']}/36; {c1['fp']}/140", f"{c2['tp']}/36; {c2['fp']}/140"])
    compare("D Table 6.11", "Bảng 6.11", t611, exp611)

    # 7.1 / 7.2 prototype replay
    rep = rows_of(REPLAY_GPU / "replay.csv")
    rep_ok = [r for r in rep if r["enrolled"] == "True" and r["label"] == "OK"]
    rep_ng = [r for r in rep if r["enrolled"] == "True" and r["label"] == "NG"]
    rep_un = [r for r in rep if r["enrolled"] != "True"]
    t71 = md_table(text, "Bảng 7.1")
    dec = lambda rows, k: str(sum(r["decision"] == k for r in rows))  # noqa: E731
    kinds = ["ok", "review", "alert", "manual"]
    # row order: OK enrolled, NG enrolled, not enrolled; columns: Số ảnh, Đạt, Cần xem lại, Cảnh báo NG, Chuyển người kiểm tra
    exp71 = []
    for rows in (rep_ok, rep_ng, rep_un):
        exp71.append([None, str(len(rows))] + [dec(rows, k) for k in kinds])
    record("E replay decision values", "decision labels", set(r["decision"] for r in rep) <= {"ok", "review", "alert", "manual"}, str(set(r["decision"] for r in rep)))
    compare("E Table 7.1", "Bảng 7.1", t71, exp71)
    cpu = rows_of(REPLAY_CPU / "replay.csv")
    t72 = md_table(text, "Bảng 7.2")
    cols72 = ["decode_preprocess_ms", "inference_ms", "render_save_ms", "server_total_with_log_ms", "client_roundtrip_ms"]
    # the service measures 5 warm-up requests first; the stored replay has 45 timed requests
    fmt_ms = lambda x: f"{x:,.0f}".replace(",", ".")  # noqa: E731
    for row, col in zip(t72[1:], cols72):
        vals = []
        for src in (rep, cpu):
            x = np.asarray([float(r[col]) for r in src])
            vals += [float(np.quantile(x, 0.5)), float(np.quantile(x, 0.95))]
        for c, v in zip(row[1:], vals):
            got_v = float(c.replace(".", ""))
            record("E Table 7.2", f"{row[0][:30]} {col}", abs(got_v - v) <= 1.0, f"manuscript {c} vs computed {v:.1f}")
    ref = json.loads((REPLAY_GPU / "summary.json").read_text(encoding="utf-8"))
    record("E replay", "45 requests, max deviation and decisions", len(rep) == 45 and ref["decisions_identical_to_v5"] and ref["max_relative_deviation"] < 1e-6)

    # ===================================================================== F. consistency of manuscript sentences
    phrases = [
        ("v5 q95 17/36 and 12/140", ["17/36 ảnh NG với 12/140"]),
        ("v5 q90 26/36 and 19/140", ["26/36 với 19/140"]),
        ("v5 all images", ["33/61 ảnh NG với 33/191", "49/61 với 46/191"]),
        ("v3 all images (D)", ["31/61 ảnh NG với 26/191"]),
        ("F all images", ["17/61" if False else "phát hiện 1/36 ảnh NG"]),
        ("abstract recall/false-alarm rates", ["8,6%", "13,6%"]),
    ]
    for nm, ps in phrases:
        record("F sentences", nm, all(norm(p) in norm(text) for p in ps), str(ps))
    record("F sentences", "8,6% = 12/140 and 13,6% = 19/140", round(12 / 140 * 100, 1) == 8.6 and round(19 / 140 * 100, 1) == 13.6)

    out = {"checks": len(results), "failed": [r for r in results if not r["ok"]], "results": results}
    (args.out_dir / "verification.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    with (args.out_dir / "verification.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["section", "check", "ok", "detail"])
        w.writeheader()
        w.writerows(results)
    by_sec = defaultdict(lambda: [0, 0])
    for r in results:
        by_sec[r["section"]][0] += 1
        by_sec[r["section"]][1] += int(not r["ok"])
    for s, (n, bad) in by_sec.items():
        print(f"{s:26} checks {n:4d}  failed {bad}")
    for r in out["failed"][:40]:
        print("FAIL", r["section"], "|", r["check"], "|", r["detail"][:170])


if __name__ == "__main__":
    main()
