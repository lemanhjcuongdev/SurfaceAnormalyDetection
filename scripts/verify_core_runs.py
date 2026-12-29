"""Independent check of the D-193 runs: own recomputation with scikit-learn and numpy quantiles, no project metric code.

Thresholds (numpy `inverted_cdf`), the nested choice, decisions, confusion matrices, AUROC (scikit-learn), role separation,
S06 exclusion, the branch decisions and the saved bootstrap intervals (second bootstrap with another random generator).
Prints every check; exit code 1 when one fails.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.metrics import confusion_matrix, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
checks: list[tuple[str, bool, str]] = []


def record(name: str, ok: bool, detail: str = "") -> None:
    checks.append((name, bool(ok), detail))


def rows_of(p: Path) -> list[dict[str, str]]:
    with p.open(encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def q(x, p: float) -> float:
    return float(np.quantile(np.asarray(x, dtype=float), p, method="inverted_cdf"))


def boot_ci(groups, stat, seed, n=2000):
    rng = np.random.RandomState(seed)
    u = np.unique(groups)
    members = {g: np.where(groups == g)[0] for g in u}
    vals = []
    for _ in range(n):
        idx = np.concatenate([members[g] for g in u[rng.randint(0, len(u), len(u))]])
        try:
            vals.append(stat(idx))
        except ValueError:
            continue
    v = np.asarray(vals)
    return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))


def pair_auc(y, s, run):
    won = total = 0.0
    for r in np.unique(run):
        m = run == r
        n1, n0 = int(y[m].sum()), int((1 - y[m]).sum())
        if n1 and n0:
            won += roc_auc_score(y[m], s[m]) * n1 * n0
            total += n1 * n0
    if not total:
        raise ValueError
    return won / total


def check_efficientad(a, cid, meta, per3, runs3, y3, e3, g5) -> None:
    """Thresholds, roles, decisions, counts, within-run AUROC and intervals of F, recomputed from its saved arrays."""
    F = a.efficientad
    perF, runsF = rows_of(F / "per_image.csv"), {int(r["run"]): r for r in rows_of(F / "runs.csv")}
    byF = {r["image_id"]: r for r in perF}
    record("F: per-image ids are the core ids, once each", len(perF) == len(cid) and set(byF) == cid, f"{len(perF)}")
    for r in range(5):
        z, z3 = np.load(F / f"run{r}_outputs.npz"), np.load(a.abcde / f"run{r}_outputs.npz")
        test_ids, cal_ids = [str(i) for i in z["test_ids"]], [str(i) for i in z["cal_ids"]]
        record(f"F run {r}: same test and calibration images as the fixed run",
               sorted(test_ids) == sorted(str(i) for i in z3["test_ids"]) and sorted(cal_ids) == sorted(str(i) for i in z3["cal_ids"]))
        record(f"F run {r}: same image counts per role as the fixed run",
               all(runsF[r][k] == runs3[r][k] for k in ("model_images", "calibration_images", "test_images")),
               "/".join(runsF[r][k] for k in ("model_images", "calibration_images", "test_images")))
        record(f"F run {r}: calibration images are OK", all(meta[i]["label"] == "OK" for i in cal_ids))
        cal = np.asarray(z["cal_scores"], float)
        record(f"F run {r}: q95 and q90 thresholds", abs(q(cal, 0.95) - float(runsF[r]["threshold_F"])) < 1e-9
               and abs(q(cal, 0.90) - float(runsF[r]["threshold_F_q2"])) < 1e-9, f"{q(cal, 0.95):.4f} {q(cal, 0.90):.4f}")
        same = all(abs(float(byF[i]["score_F"]) - float(s)) < 1e-9 and int(byF[i]["run"]) == r
                   and float(byF[i]["threshold_F"]) == float(runsF[r]["threshold_F"]) for i, s in zip(test_ids, z["test_scores"]))
        record(f"F run {r}: per-image score, threshold and run match the saved arrays", same)
    record("F decisions", all((float(r["score_F"]) > float(r["threshold_F"])) == (r["alert_F"] == "1")
                              and (float(r["score_F"]) > float(r["threshold_F_q2"])) == (r["alert_F_q2"] == "1") for r in perF))
    by3 = {r["image_id"]: r for r in per3}
    record("F enrolment equals the fixed run", all(byF[i]["enrolled"] == by3[i]["enrolled"] for i in cid))
    if not a.efficientad_analysis:
        return
    EA = json.loads(a.efficientad_analysis.read_text(encoding="utf-8"))
    eF = [byF[r["image_id"]] for r in e3]
    yF = y3
    g5 = np.array([r["sample_id"] for r in e3])  # groups in the order of e3 (the caller's g5 follows the nested file)
    for name, key in (("F_q95", "alert_F"), ("F_q90", "alert_F_q2")):
        al = np.array([int(r[key]) for r in eF])
        tn, fp, fn, tp = confusion_matrix(yF, al, labels=[0, 1]).ravel()
        want = EA["operating_enrolled"][name]
        record(f"confusion {name}", (int(tp), int(fp), int(fn), int(tn)) == (want["tp"], want["fp"], want["fn"], want["tn"]), f"{tp}/{fp}/{fn}/{tn}")

        def dstat(i, al=al):
            if yF[i].sum() == 0 or (1 - yF[i]).sum() == 0:
                raise ValueError
            return al[i][yF[i] == 1].mean() - al[i][yF[i] == 0].mean()
        lo, hi = boot_ci(g5, dstat, 7)
        ci = want["ci"]["recall_minus_fpr"]
        record(f"bootstrap interval of Recall - FPR, {name}", abs(lo - ci["low"]) < 0.06 and abs(hi - ci["high"]) < 0.06,
               f"[{lo:.3f}; {hi:.3f}] vs [{ci['low']:.3f}; {ci['high']:.3f}]")
    run = np.array([int(r["run"]) for r in e3])
    s = {k: np.array([float(r[k]) for r in src]) for k, src in (("score_F", eF), ("score_D", e3), ("score_E", e3))}
    mine = pair_auc(yF, s["score_F"], run)
    record("within-run AUROC score_F", abs(mine - EA["ranking_enrolled"]["score_F"]["within_run_auroc"]) < 1e-9, f"{mine:.4f}")
    lo, hi = boot_ci(g5, lambda i: pair_auc(yF[i], s["score_F"][i], run[i]), 11)
    ci = EA["ranking_enrolled"]["score_F"]["ci"]
    record("bootstrap interval of within-run AUROC score_F", abs(lo - ci["low"]) < 0.06 and abs(hi - ci["high"]) < 0.06,
           f"[{lo:.3f}; {hi:.3f}] vs [{ci['low']:.3f}; {ci['high']:.3f}]")
    for other in ("score_D", "score_E"):
        d = mine - pair_auc(yF, s[other], run)
        want = EA["paired_enrolled"][f"score_F - {other}"]["point"]
        record(f"paired within-run AUROC F - {other[-1]}", abs(d - want) < 1e-9, f"{d:+.4f}")
    if not a.efficientad_localization:
        return
    L = {r["subset"]: r for r in rows_of(a.efficientad_localization / "localization_F.csv")}
    if a.localization:
        loc = {(r["variant"], r["subset"]): float(r["pixel_auroc"]) for r in rows_of(a.localization / "localization.csv")}
        record("F localisation reads the same B and E maps as Table 6.8",
               all(abs(float(L[sub][f"pixel_auroc_{v}"]) - loc[v, sub]) < 1e-12 for v in "BE" for sub in ("all", "enrolled")))
    if not a.data_root:
        return
    import yaml

    sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]
    from run_internal_experiment import load_mask  # mask loading only; the metric below is scikit-learn

    cfg = yaml.safe_load((ROOT / "configs" / "internal_cv_core.yaml").read_text(encoding="utf-8"))
    base = yaml.safe_load((ROOT / cfg["base_config"]).read_text(encoding="utf-8"))
    roi, size = base["variants"]["B"]["roi"], tuple(base["input_size"])
    files = json.loads((a.efficientad_localization / "run_metadata.json").read_text(encoding="utf-8"))["mask_files"]
    maps = {}
    for r in range(5):
        z = np.load(F / f"run{r}_outputs.npz")
        for n, i in enumerate(str(x) for x in z["test_ids"]):
            maps[i] = z["test_maps"][n].astype(np.float64)
    ids = [i for i in sorted(cid) if meta[i]["label"] == "OK" or i in files]
    masks = {i: np.zeros(size, np.uint8) if meta[i]["label"] == "OK" else load_mask(a.data_root / files[i]["path"], "roi", roi, size) for i in ids}
    per_ng = {r["image_id"]: r for r in rows_of(a.efficientad_localization / "localization_F_per_ng.csv")}
    worst, peaks = 0.0, 0
    for i in per_ng:
        worst = max(worst, abs(roc_auc_score(masks[i].ravel(), maps[i].ravel()) - float(per_ng[i]["pixel_auroc_image"])))
        pk = np.unravel_index(int(np.argmax(maps[i])), maps[i].shape)
        peaks += int(bool(masks[i][pk]) == (per_ng[i]["peak_in_mask"] == "True"))
    record("F per-image pixel-AUROC (scikit-learn)", len(per_ng) == 13 and worst < 1e-9, f"max |diff| {worst:.2e}")
    record("F peak in mask", peaks == len(per_ng), f"{sum(r['peak_in_mask'] == 'True' for r in per_ng.values())}/{len(per_ng)}")
    for sub, keep in (("all", ids), ("enrolled", [i for i in ids if by3[i]["enrolled"] == "True"])):
        got = roc_auc_score(np.concatenate([masks[i].ravel() for i in keep]), np.concatenate([maps[i].ravel() for i in keep]))
        record(f"F pooled pixel-AUROC, {sub}", len(keep) == int(L[sub]["images"]) and abs(got - float(L[sub]["pixel_auroc_F"])) < 1e-9, f"{got:.4f} on {len(keep)}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--nested", type=Path, required=True)
    ap.add_argument("--abcde", type=Path, required=True)
    ap.add_argument("--branch", type=Path)
    ap.add_argument("--robust-nested", type=Path)
    ap.add_argument("--robust-abcde", type=Path)
    ap.add_argument("--analysis", type=Path, required=True, help="JSON of analyze_core_results.py")
    ap.add_argument("--efficientad", type=Path, help="EfficientAD-S run on the core folds (D-197)")
    ap.add_argument("--efficientad-analysis", type=Path, help="JSON of analyze_core_efficientad.py")
    ap.add_argument("--efficientad-localization", type=Path, help="output of run_cv_v3_localization_efficientad.py (D-201)")
    ap.add_argument("--localization", type=Path, help="output of run_cv_v3_localization.py on the core (Table 6.8)")
    ap.add_argument("--data-root", type=Path, help="folder holding the masks; recomputes the pixel-AUROC of F")
    ap.add_argument("--core", type=Path, default=ROOT / "data/manifests/internal_v2/metadata_core.csv")
    ap.add_argument("--s06", type=Path, default=ROOT / "data/manifests/internal_v2/metadata_s06.csv")
    ap.add_argument("--full", type=Path, default=ROOT / "data/manifests/internal_v2/metadata.csv")
    ap.add_argument("--expected-core-ok", type=int, default=177, help="Expected OK images in the selected core label version")
    ap.add_argument("--expected-core-ng", type=int, default=40, help="Expected NG images in the selected core label version")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    A = json.loads(a.analysis.read_text(encoding="utf-8"))
    core, branch, full = rows_of(a.core), rows_of(a.s06), rows_of(a.full)
    cid, bid = {r["image_id"] for r in core}, {r["image_id"] for r in branch}

    # ---- data sets
    record("core = full minus S06", len(core) + len(branch) == len(full) and cid | bid == {r["image_id"] for r in full} and not cid & bid,
           f"{len(core)}+{len(branch)}={len(full)}")
    record("no S06 image in the core", all(r["capture_session"].endswith(("S04", "S05", "S07", "S08", "S09")) for r in core))
    record("branch is exactly session S06", all(r["capture_session"].endswith("S06") for r in branch))
    record("core counts", Counter(r["label"] for r in core) == Counter({"OK": a.expected_core_ok, "NG": a.expected_core_ng}), str(Counter(r["label"] for r in core)))
    record("specimens do not cross", not ({r["sample_id"] for r in core} & {r["sample_id"] for r in branch}))

    per5, runs5 = rows_of(a.nested / "per_image.csv"), {int(r["run"]): r for r in rows_of(a.nested / "runs.csv")}
    per3, runs3 = rows_of(a.abcde / "per_image.csv"), {int(r["run"]): r for r in rows_of(a.abcde / "runs.csv")}
    record("per-image ids of both runs are the core ids", {r["image_id"] for r in per5} == cid and {r["image_id"] for r in per3} == cid)
    folds5 = {r["sample_id"]: int(r["fold"]) for r in rows_of(a.nested / "folds.csv")}
    folds3 = {r["sample_id"]: int(r["fold"]) for r in rows_of(a.abcde / "folds.csv")}
    record("folds identical in both runs", folds5 == folds3)
    meta = {r["image_id"]: r for r in core}

    sizes, aggs = ("R256", "R512"), ("max", "top10", "top30", "p99", "p95")
    by5 = {r["image_id"]: r for r in per5}
    for r in range(5):
        row = runs5[r]
        z = np.load(a.nested / f"run{r}_scores.npz", allow_pickle=True)
        cal_ids, inner_ids, test_ids = [str(i) for i in z["cal_ids"]], [str(i) for i in z["inner_ng_ids"]], [str(i) for i in z["test_ids"]]
        # role separation
        ms = [int(x) for x in row["model_folds"].split()]
        test_s, cal_s = {meta[i]["sample_id"] for i in test_ids}, {meta[i]["sample_id"] for i in cal_ids}
        inner_s = {meta[i]["sample_id"] for i in inner_ids}
        model_s = {s for s, f in folds5.items() if f in ms}
        record(f"run {r}: test specimens outside calibration, inner NG and model", not (test_s & (cal_s | inner_s | model_s)))
        record(f"run {r}: roles", {folds5[s] for s in test_s} == {int(row["test_fold"])} and {folds5[s] for s in cal_s} <= {int(row["calibration_fold"])},
               str(sorted(test_s)[:2]))
        record(f"run {r}: calibration and inner images are the right class", all(meta[i]["label"] == "OK" for i in cal_ids)
               and all(meta[i]["label"] == "NG" for i in inner_ids))
        record(f"run {r}: inner NG outside the test fold", not (set(inner_ids) & set(test_ids)))
        # selection
        best = None
        order = 0
        for size in sizes:
            for agg in aggs:
                cal, inner = np.asarray(z[f"{size}_{agg}_cal"], float), np.asarray(z[f"{size}_{agg}_inner"], float)
                thr = q(cal, 0.95)
                rec = float((inner > thr).mean())
                auc = float(roc_auc_score(np.r_[np.zeros(len(cal)), np.ones(len(inner))], np.r_[cal, inner]))
                cand = (rec, auc, -order, size, agg, thr)
                best = cand if best is None or cand[:3] > best[:3] else best
                order += 1
        record(f"run {r}: chosen setting", (best[3], best[4]) == (row["chosen_input_size"], row["chosen_aggregation"]), f"{best[3]}/{best[4]}")
        cal = np.asarray(z[f"{best[3]}_{best[4]}_cal"], float)
        record(f"run {r}: q95 and q90 thresholds", abs(q(cal, 0.95) - float(row["threshold_run"])) < 1e-9
               and abs(q(cal, 0.90) - float(row["threshold_run_q2"])) < 1e-9, f"{q(cal, 0.95):.3f} {q(cal, 0.90):.3f}")
        test_scores = np.asarray(z[f"{best[3]}_{best[4]}_test"], float)
        same = all(abs(float(by5[i]["score"]) - s) < 1e-9 and float(by5[i]["threshold"]) == float(row["threshold_run"])
                   and int(by5[i]["run"]) == r for i, s in zip(test_ids, test_scores))
        record(f"run {r}: per-image score, threshold and run match the saved arrays", same)
        # leave-one-specimen-out false alarms
        groups = np.asarray([meta[i]["sample_id"] for i in cal_ids])
        al = sum(int((cal[groups == g] > q(cal[groups != g], 0.95)).sum()) for g in np.unique(groups))
        record(f"run {r}: leave-one-specimen-out FPR", abs(al / len(cal) - float(row["inner_fpr_loso"])) < 1e-12, f"{al}/{len(cal)}")
        # fixed-configuration thresholds
        z3 = np.load(a.abcde / f"run{r}_outputs.npz")
        record(f"run {r}: C, D, E thresholds", all(abs(q(z3[f"cal_scores_{v}"], 0.95) - float(runs3[r][f"threshold_{v.upper()}"])) < 1e-9 for v in "cde"))
        record(f"run {r}: fixed runner test ids equal nested test ids", sorted(str(i) for i in z3["test_ids"]) == sorted(test_ids))
        record(f"run {r}: calibration ids equal", sorted(str(i) for i in z3["cal_ids"]) == sorted(cal_ids))

    # ---- decisions
    record("nested decisions", all((float(r["score"]) > float(r["threshold"])) == (r["alert"] == "1") and (float(r["score"]) > float(r["threshold_q2"])) == (r["alert_q2"] == "1") for r in per5))
    record("fixed decisions", all((float(r["score_B"]) > float(r["threshold_C"])) == (r["alert_C"] == "1")
                                  and (float(r["score_D"]) > float(r["threshold_D"])) == (r["alert_D"] == "1")
                                  and (float(r["score_E"]) > float(r["threshold_E"])) == (r["alert_E"] == "1") for r in per3))

    # ---- confusion matrices against the analysis JSON
    e5 = [r for r in per5 if r["enrolled"] == "True"]
    e3 = [r for r in per3 if r["enrolled"] == "True"]
    record("enrolled images identical in both runs", {r["image_id"] for r in e5} == {r["image_id"] for r in e3}, f"{len(e5)}")
    y5 = np.array([int(r["label"] == "NG") for r in e5])
    y3 = np.array([int(r["label"] == "NG") for r in e3])
    g5 = np.array([r["sample_id"] for r in e5])

    def cm(y, al):
        tn, fp, fn, tp = confusion_matrix(y, al, labels=[0, 1]).ravel()
        return int(tp), int(fp), int(fn), int(tn)
    for name, rr, key in (("nested_q95", e5, "alert"), ("nested_q90", e5, "alert_q2"), ("C_q95", e3, "alert_C"), ("D_q95", e3, "alert_D"), ("E_q95", e3, "alert_E")):
        y = y5 if rr is e5 else y3
        got = cm(y, np.array([int(r[key]) for r in rr]))
        want = A["operating_enrolled"][name]
        record(f"confusion {name}", got == (want["tp"], want["fp"], want["fn"], want["tn"]), str(got))
    # ---- bootstrap intervals: second bootstrap, other generator
    al = np.array([int(r["alert"]) for r in e5])
    al2 = np.array([int(r["alert_q2"]) for r in e5])

    def dstat(i, al=al, y=y5):
        if y[i].sum() == 0 or (1 - y[i]).sum() == 0:
            raise ValueError
        return al[i][y[i] == 1].mean() - al[i][y[i] == 0].mean()
    for nm, arr, key in (("nested_q95", al, "alert"), ("nested_q90", al2, "alert_q2")):
        lo, hi = boot_ci(g5, lambda i, arr=arr: dstat(i, arr), 7)
        ci = A["operating_enrolled"][nm]["ci"]["recall_minus_fpr"]
        record(f"bootstrap interval of Recall - FPR, {nm}", abs(lo - ci["low"]) < 0.06 and abs(hi - ci["high"]) < 0.06, f"[{lo:.3f}; {hi:.3f}] vs [{ci['low']:.3f}; {ci['high']:.3f}]")
    # ---- ranking (within-run pairs)
    by3 = {r["image_id"]: r for r in per3}
    run5 = np.array([int(r["run"]) for r in e5])
    for key, get in (("score", lambda r: float(r["score"])), ("score_A", lambda r: float(by3[r["image_id"]]["score_A"])), ("score_B", lambda r: float(by3[r["image_id"]]["score_B"])),
                     ("score_D", lambda r: float(by3[r["image_id"]]["score_D"])), ("score_E", lambda r: float(by3[r["image_id"]]["score_E"]))):
        s = np.array([get(r) for r in e5])
        mine, want = pair_auc(y5, s, run5), A["ranking_enrolled"][key]["within_run_auroc"]
        record(f"within-run AUROC {key}", abs(mine - want) < 1e-9, f"{mine:.4f}")
        lo, hi = boot_ci(g5, lambda i, s=s: pair_auc(y5[i], s[i], run5[i]), 11)
        ci = A["ranking_enrolled"][key]["ci"]
        record(f"bootstrap interval of within-run AUROC {key}", abs(lo - ci["low"]) < 0.06 and abs(hi - ci["high"]) < 0.06, f"[{lo:.3f}; {hi:.3f}] vs [{ci['low']:.3f}; {ci['high']:.3f}]")

    # ---- S06 branch
    if a.branch:
        b = rows_of(a.branch / "s06_per_image.csv")
        gates = rows_of(a.branch / "reproduction_gate.csv")
        record("branch gates", len(gates) == 5 and all(g["pass"] == "True" and float(g["max_relative_deviation"]) <= 1e-6 for g in gates), str([float(g["max_relative_deviation"]) for g in gates]))
        record("branch images are S06 only, all runs", {r["image_id"] for r in b} == bid and len(b) == 5 * len(bid))
        record("branch decisions", all((float(r["score"]) > float(r["threshold_q95"])) == (r["alert_q95"] == "1") and (float(r["score"]) > float(r["threshold_q90"])) == (r["alert_q90"] == "1") for r in b))
        record("branch thresholds are the frozen run thresholds", all(abs(float(r["threshold_q95"]) - float(runs5[int(r["run"])]["threshold_run"])) < 1e-9
                                                                      and abs(float(r["threshold_q90"]) - float(runs5[int(r["run"])]["threshold_run_q2"])) < 1e-9 for r in b))
        record("branch enrolment follows the run's model colours", all((r["enrolled"] == "True") == (r["colour"] in runs5[int(r["run"])]["model_colours"].split()) for r in b))

    # ---- stress tests: nominal scores equal the main runs
    if a.robust_nested:
        per = {r["image_id"]: r for r in rows_of(a.robust_nested / "per_image_scores.csv")}
        ok = all(abs(float(per[r["image_id"]]["nominal"]) - float(r["score"])) < 1e-9 for r in per5 if r["image_id"] in per)
        record("robustness nested: nominal scores equal the main run", ok and set(per) == cid, f"{len(per)} images")
    if a.robust_abcde:
        per = {r["image_id"]: r for r in rows_of(a.robust_abcde / "per_image_scores.csv")}
        ok = all(abs(float(per[r["image_id"]]["D__nominal"]) - float(r["score_D"])) < 1e-6 and abs(float(per[r["image_id"]]["E__nominal"]) - float(r["score_E"])) < 1e-6 for r in per3)
        record("robustness fixed: nominal scores equal the main run", ok and set(per) == cid, f"{len(per)} images")

    # ---- EfficientAD-S (F) on the same folds (D-197, D-198) and its localisation (D-201)
    if a.efficientad:
        check_efficientad(a, cid, meta, per3, runs3, y3, e3, g5)

    bad = [c for c in checks if not c[1]]
    for name, ok, detail in checks:
        print(("PASS " if ok else "FAIL ") + name + (f"  ({detail})" if detail else ""))
    print(f"\n{len(checks)} checks, {len(bad)} failed")
    a.out.write_text(json.dumps([{"check": n, "ok": o, "detail": d} for n, o, d in checks], indent=1, ensure_ascii=False), encoding="utf-8")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
