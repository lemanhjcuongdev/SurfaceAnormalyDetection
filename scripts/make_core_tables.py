"""Markdown tables of the manuscript from the saved run outputs (protocol D-193). Read-only; nothing is chosen here.

Works on any pair of runs with the same file layout, so it is checked against the published all-data tables first.
Counts come straight from the per-image files; intervals from a cluster bootstrap over specimens (2,000, seed 42) with the
resampling order of the project runner.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from analyze_core_results import bootstrap, within_run_auroc  # noqa: E402
from verify_manuscript_numbers import auroc, average_precision, confusion, f, rates, signed, upper_quantile  # noqa: E402

COLOUR_NAMES = {"bac_mo": "Bạc mờ", "xanh_la_nham": "Xanh lá nhám", "do_ban_bong": "Đỏ bán bóng", "xanh_la_mo": "Xanh lá mờ",
                "bac_ban_bong": "Bạc bán bóng", "xam_ban_bong": "Xám bán bóng", "trang_bong": "Trắng bóng", "nau_ban_bong": "Nâu bán bóng",
                "vang_mo": "Vàng mờ", "bac_bong": "Bạc bóng", "den_mo": "Đen mờ", "vang_ban_bong": "Vàng bán bóng",
                "chua_ghi_mau": "Chưa ghi nhóm màu (chỉ có ảnh NG)"}
AGG = {"max": "ô lớn nhất", "top10": "trung bình 10 ô", "top30": "trung bình 30 ô", "p99": "phân vị 99", "p95": "phân vị 95"}
SIZES = {"R256": "256 × 256", "R512": "336 × 512"}
CONDITIONS = [("nominal", "Điều kiện chuẩn (image-AUROC)"), ("brightness_x0.8", "Độ sáng ×0,8"), ("brightness_x0.9", "Độ sáng ×0,9"),
              ("brightness_x1.1", "Độ sáng ×1,1"), ("brightness_x1.2", "Độ sáng ×1,2"), ("light_gradient_x", "Đèn lệch ngang"),
              ("shift_x_plus60", "Dịch ngang +60 pixel"), ("shift_x_minus60", "Dịch ngang −60 pixel"), ("shift_y_plus39", "Dịch dọc +39 pixel"),
              ("shift_y_minus39", "Dịch dọc −39 pixel"), ("rotate_plus2", "Xoay +2°"), ("rotate_minus2", "Xoay −2°")]


def rows_of(p: Path) -> list[dict[str, str]]:
    with p.open(encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def yv(rows):
    return np.array([int(r["label"] == "NG") for r in rows])


def gv(rows):
    return np.array([r["sample_id"] for r in rows])


def md(header: list[str], rows: list[list[str]], align: str) -> str:
    sep = {"l": "---", "r": "---:"}
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join(sep[a] for a in align) + " |"]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines)


def cell(rows, key):
    ok, ng = [r for r in rows if r["label"] == "OK"], [r for r in rows if r["label"] == "NG"]
    a = f"{sum(int(x[key]) for x in ng)}/{len(ng)}" if ng else "—"
    b = f"{sum(int(x[key]) for x in ok)}/{len(ok)}" if ok else "—"
    return f"{a}; {b}"


def enrolled(rows):
    return [r for r in rows if r["enrolled"] == "True"]


def table_selection(nested: Path):
    per, runs = enrolled(rows_of(nested / "per_image.csv")), {int(r["run"]): r for r in rows_of(nested / "runs.csv")}
    out = []
    for r in sorted(runs):
        row, es = runs[r], [x for x in per if int(x["run"]) == r]
        ok, ng = sum(x["label"] == "OK" for x in es), sum(x["label"] == "NG" for x in es)
        c = confusion(yv(es), np.array([int(x["alert"]) for x in es]))
        inn = int(round(float(row["inner_recall"]) * float(row["inner_ng_images"])))
        s = np.array([float(x["score"]) for x in es])
        out.append([str(r), f"{ok}/{ng}", f"{SIZES[row['chosen_input_size']]}, {AGG[row['chosen_aggregation']]}", f(float(row["threshold_run"]), 2),
                    f"{f(float(row['inner_recall']))} ({inn}/{row['inner_ng_images']})", f(float(row["inner_auroc"])), f(float(row["inner_fpr_loso"])),
                    f"{c['tp']}/{ng}; {c['fp']}/{ok}", f(auroc(yv(es), s)) if 0 < ng < len(es) else "—"])
    return md(["Lượt", "Kiểm tra OK/NG", "Cấu hình được chọn", "Ngưỡng q95", "Recall trong lượt", "AUROC trong lượt", "FPR bỏ-từng-vật-mẫu",
               "NG phát hiện; cảnh báo giả", "Image-AUROC phần kiểm tra"], out, "rllrrrrlr")


def operating_row(rows, key, name):
    y, a, g = yv(rows), np.array([int(r[key]) for r in rows]), gv(rows)
    c = confusion(y, a)
    q = rates(c)

    def stat(i):
        if y[i].sum() == 0 or (1 - y[i]).sum() == 0:
            raise ValueError
        rec, fpr = a[i][y[i] == 1].mean(), a[i][y[i] == 0].mean()
        return {"recall": rec, "fpr": fpr, "d": rec - fpr}
    ci = bootstrap(g, stat)
    z = lambda x: "0" if round(x, 3) == 0 else f(x)  # noqa: E731
    return [name, f"{c['tp']}/{c['fp']}/{c['fn']}/{c['tn']}", f"{f(q['recall'])} [{z(ci['recall']['low'])}; {z(ci['recall']['high'])}]",
            f"{f(q['fpr'])} [{z(ci['fpr']['low'])}; {z(ci['fpr']['high'])}]", f"{f(1 - q['recall'])}",
            f"{signed(q['recall'] - q['fpr'])} [{f(ci['d']['low'])}; {f(ci['d']['high'])}]", f(q["precision"]), f(q["f1"])]


def table_operating(nested: Path, abcde: Path, effad: Path | None = None):
    n, v = enrolled(rows_of(nested / "per_image.csv")), enrolled(rows_of(abcde / "per_image.csv"))
    out = [operating_row(n, "alert", "Chọn lồng, q95 (kết quả chính)"), operating_row(n, "alert_q2", "Chọn lồng, q90 (điểm vận hành phụ)"),
           operating_row(v, "alert_D", "Cố định, D: 256 × 256, ô lớn nhất, q95"), operating_row(v, "alert_E", "Cố định, E: PaDiM, q95")]
    if effad:  # EfficientAD-S (F) on the same runs (D-197); its per-image file has the same enrolled images
        out.append(operating_row(enrolled(rows_of(effad / "per_image.csv")), "alert_F", "Cố định, F: EfficientAD-S, q95"))
    return md(["Cấu hình", "TP/FP/FN/TN", "Recall [KTC 95%]", "FPR [KTC 95%]", "FNR", "Recall − FPR [KTC 95%]", "Precision", "F1"], out, "llllrlrr")


def table_colour(nested: Path, abcde: Path):
    n = enrolled(rows_of(nested / "per_image.csv"))
    d = {r["image_id"]: r for r in enrolled(rows_of(abcde / "per_image.csv"))}
    groups = defaultdict(list)
    for r in n:
        groups[r["colour"]].append(r)
    order = sorted(groups, key=lambda c: (-len(groups[c]), c))
    out = []
    for c in order:
        es = groups[c]
        ok, ng = sum(r["label"] == "OK" for r in es), sum(r["label"] == "NG" for r in es)
        out.append([COLOUR_NAMES.get(c, c), f"{ok}/{ng}", str(len({r["sample_id"] for r in es})), cell(es, "alert"), cell(es, "alert_q2"),
                    cell([d[r["image_id"]] for r in es], "alert_D")])
    return md(["Nhóm màu", "Ảnh OK/NG", "Số vật mẫu", "Chọn lồng, q95", "Chọn lồng, q90", "Cố định, D"], out, "llrlll")


def table_ranking(nested: Path, abcde: Path, effad: Path | None = None, *, legacy_margin: bool = False):
    """Within-run AUROC with intervals (main ranking metric of D-193); pooled AUROC/AUPRC only for information.

    Use raw scores for all pooled columns (ERX 4). Scales can differ across folds.
    Set legacy_margin only to reproduce the v1.2 table, which subtracted the
    fold-specific q95 from nested scores before pooling. Within-fold AUROC is unchanged.
    With `effad`, EfficientAD-S (F) is added after E, pooled on its raw score like A-E.
    """
    n = enrolled(rows_of(nested / "per_image.csv"))
    v = {r["image_id"]: r for r in enrolled(rows_of(abcde / "per_image.csv"))}
    rows = [{**r, **{k: v[r["image_id"]][k] for k in ("score_A", "score_B", "score_D", "score_E", "alert_C", "alert_D", "alert_E")}} for r in n]
    variants = [("A: PatchCore, toàn khung", "score_A", "A"), ("B: PatchCore, ROI", "score_B", "B"), ("C: B + ngưỡng hiệu chuẩn", "score_B", "C"),
                ("D: C + làm mượt 3 × 3", "score_D", "D"), ("E: PaDiM, ROI", "score_E", "E")]
    if effad:
        fx = {r["image_id"]: r for r in enrolled(rows_of(effad / "per_image.csv"))}
        if set(fx) != {r["image_id"] for r in rows}:
            raise SystemExit("EfficientAD-S enrolled images differ from the nested run")
        rows = [{**r, "score_F": fx[r["image_id"]]["score_F"], "alert_F": fx[r["image_id"]]["alert_F"]} for r in rows]
        variants.append(("F: EfficientAD-S, ROI", "score_F", "F"))
    variants.append(("Chọn lồng", "score", "N"))
    y, run, g = yv(rows), np.array([int(r["run"]) for r in rows]), gv(rows)
    nok, nng = int((1 - y).sum()), int(y.sum())
    out = []
    ops = {"A": "—", "B": "—", "C": "alert_C", "D": "alert_D", "E": "alert_E", "F": "alert_F", "N": "alert"}
    for name, key, opk in variants:
        s = np.array([float(r[key]) for r in rows])
        ci = bootstrap(g, lambda i, s=s: {"a": within_run_auroc(y[i], s[i], run[i])})["a"]
        pooled = s
        if legacy_margin and key == "score":
            pooled = s - np.array([float(r["threshold"]) for r in rows])
        op = "—" if ops[opk] == "—" else f"{sum(int(r[ops[opk]]) for r in rows if r['label'] == 'NG')}/{nng}; {sum(int(r[ops[opk]]) for r in rows if r['label'] == 'OK')}/{nok}"
        out.append([name, f"{f(within_run_auroc(y, s, run))} [{f(ci['low'])}; {f(ci['high'])}]", f(auroc(y, pooled)), f(average_precision(y, pooled)), op])
    return md(["Biến thể", "AUROC trong lượt [KTC 95%]", "AUROC gộp (tham khảo)", "AUPRC gộp (tham khảo)", "NG phát hiện; cảnh báo giả (q95)"], out, "lrrrl")


def table_paired(nested: Path, abcde: Path):
    n = enrolled(rows_of(nested / "per_image.csv"))
    v = {r["image_id"]: r for r in enrolled(rows_of(abcde / "per_image.csv"))}
    rows = [{**r, **{k: v[r["image_id"]][k] for k in ("score_A", "score_B", "score_D", "score_E")}} for r in n]
    y, run, g = yv(rows), np.array([int(r["run"]) for r in rows]), gv(rows)
    out = []
    for name, a, b in (("B − A", "score_B", "score_A"), ("D − B", "score_D", "score_B"), ("D − E", "score_D", "score_E"), ("Chọn lồng − D", "score", "score_D")):
        sa, sb = np.array([float(r[a]) for r in rows]), np.array([float(r[b]) for r in rows])
        st = lambda i, sa=sa, sb=sb: {"d": within_run_auroc(y[i], sa[i], run[i]) - within_run_auroc(y[i], sb[i], run[i])}  # noqa: E731
        ci = bootstrap(g, st)["d"]
        out.append([name, f"{signed(st(np.arange(len(y)))['d'])} [{f(ci['low'])}; {f(ci['high'])}]"])
    return md(["So sánh", "Δ AUROC trong lượt [KTC 95%]"], out, "lr")


def table_candidates(nested: Path):
    per = rows_of(nested / "per_image.csv")
    lab = {r["image_id"]: (r["label"], r["enrolled"] == "True") for r in per}
    chosen = defaultdict(list)
    for row in rows_of(nested / "runs.csv"):
        chosen[row["chosen_input_size"], row["chosen_aggregation"]].append(int(row["run"]))
    nng = sum(1 for v in lab.values() if v == ("NG", True))
    nok = sum(1 for v in lab.values() if v == ("OK", True))
    out = []
    for size in ("R256", "R512"):
        line = [SIZES[size]]
        for agg in AGG:
            tp = fp = 0
            for p in sorted(nested.glob("run*_scores.npz")):
                z = np.load(p, allow_pickle=True)
                thr = upper_quantile(z[f"{size}_{agg}_cal"], 0.95)
                for i, s in zip(z["test_ids"], z[f"{size}_{agg}_test"]):
                    l, e = lab[str(i)]
                    if e:
                        tp += int(s > thr and l == "NG")
                        fp += int(s > thr and l == "OK")
            c = chosen[size, agg]
            line.append(f"{tp}/{nng}; {fp}/{nok}" + (f" (chọn ở lượt {', '.join(map(str, sorted(c)))})" if c else ""))
        out.append(line)
    return md(["Kích thước", "Ô lớn nhất", "Trung bình 10 ô", "Trung bình 30 ô", "Phân vị 99", "Phân vị 95"], out, "llllll")


def table_sessions(nested: Path, abcde: Path):
    per5, per3 = rows_of(nested / "per_image.csv"), {r["image_id"]: r for r in rows_of(abcde / "per_image.csv")}
    out = []
    for ses in sorted({r["session"] for r in per5}):
        e5 = [r for r in enrolled(per5) if r["session"] == ses]
        ok, ng = sum(r["label"] == "OK" for r in e5), sum(r["label"] == "NG" for r in e5)
        e3 = [per3[r["image_id"]] for r in e5]
        out.append([ses, f"{ok}/{ng}", cell(e3, "alert_D"), cell(e5, "alert"), cell(e5, "alert_q2")])
    return md(["Phiên", "OK/NG đã đăng ký", "Cố định, D (q95)", "Chọn lồng (q95)", "Chọn lồng (q90)"], out, "lllll")


def table_robust_fixed(rob: Path, abcde: Path):
    ids = [r for r in rows_of(abcde / "per_image.csv") if r["enrolled"] == "True"]
    per = {r["image_id"]: r for r in rows_of(rob / "per_image_scores.csv")}
    y, g, run = yv(ids), gv(ids), np.array([int(r["run"]) for r in ids])
    out = []
    for c, label in CONDITIONS:
        line = [label]
        for v in ("D", "E"):
            s = np.array([float(per[r["image_id"]][f"{v}__{c}"]) for r in ids])
            s0 = np.array([float(per[r["image_id"]][f"{v}__nominal"]) for r in ids])
            thr = np.array([float(r[f"threshold_{v}"]) for r in ids])
            k = confusion(y, (s > thr).astype(int))
            st = lambda i, s=s, s0=s0: {"d": within_run_auroc(y[i], s[i], run[i]) - within_run_auroc(y[i], s0[i], run[i])}  # noqa: E731
            if c == "nominal":
                line += [f(within_run_auroc(y, s, run)), f"{k['tp']}/{int(y.sum())}; {k['fp']}/{int((1 - y).sum())}"]
            else:
                ci = bootstrap(g, st)["d"]
                line += [f"{signed(st(np.arange(len(y)))['d'])} [{f(ci['low'])}; {f(ci['high'])}]",
                         f"{k['tp']}/{int(y.sum())}; {k['fp']}/{int((1 - y).sum())}"]
        out.append(line)
    return md(["Điều kiện", "D: Δ AUROC trong lượt [KTC 95%]", "D: NG phát hiện; cảnh báo giả", "E: Δ AUROC trong lượt [KTC 95%]", "E: NG phát hiện; cảnh báo giả"], out, "lrlrl")


def table_robust_nested(rob: Path, nested: Path):
    ids = [r for r in rows_of(nested / "per_image.csv") if r["enrolled"] == "True"]
    per = {r["image_id"]: r for r in rows_of(rob / "per_image_scores.csv")}
    y, g, run = yv(ids), gv(ids), np.array([int(r["run"]) for r in ids])
    t1, t2 = np.array([float(r["threshold"]) for r in ids]), np.array([float(r["threshold_q2"]) for r in ids])
    s0 = np.array([float(per[r["image_id"]]["nominal"]) for r in ids])
    out = []
    for c, label in CONDITIONS:
        s = np.array([float(per[r["image_id"]][c]) for r in ids])
        a, b = confusion(y, (s > t1).astype(int)), confusion(y, (s > t2).astype(int))
        st = lambda i, s=s: {"d": within_run_auroc(y[i], s[i], run[i]) - within_run_auroc(y[i], s0[i], run[i])}  # noqa: E731
        first = f(within_run_auroc(y, s, run)) if c == "nominal" else None
        if first is None:
            ci = bootstrap(g, st)["d"]
            first = f"{signed(st(np.arange(len(y)))['d'])} [{f(ci['low'])}; {f(ci['high'])}]"
        nok = int((1 - y).sum())
        out.append([label, first, f"{a['tp']}/{int(y.sum())}; {a['fp']}/{nok}", f"{b['tp']}/{int(y.sum())}; {b['fp']}/{nok}"])
    return md(["Điều kiện", "Δ AUROC trong lượt [KTC 95%]", "q95: NG phát hiện; cảnh báo giả", "q90: NG phát hiện; cảnh báo giả"], out, "lrll")


def table_s06(branch: Path):
    b = rows_of(branch / "s06_per_image.csv")
    out, tot = [], defaultdict(list)
    for r in range(5):
        line = [str(r)]
        for sub, flag in (("enr", "True"), ("not", "False")):
            rr = [x for x in b if int(x["run"]) == r and x["enrolled"] == flag]
            ng, ok = [x for x in rr if x["label"] == "NG"], [x for x in rr if x["label"] == "OK"]
            for key in ("alert_q95", "alert_q90"):
                tp, fp = sum(int(x[key]) for x in ng), sum(int(x[key]) for x in ok)
                tot[sub, key].append((tp / len(ng) if ng else np.nan, fp / len(ok) if ok else np.nan))
                line.append(f"{tp}/{len(ng)}; {fp}/{len(ok)}")
        out.append(line)
    mean = ["Trung bình"]
    for sub in ("enr", "not"):
        for key in ("alert_q95", "alert_q90"):
            m = np.array(tot[sub, key], float)
            mean.append(f"{f(float(np.nanmean(m[:, 0])))}; {f(float(np.nanmean(m[:, 1])))}")
    out.append(mean)
    return md(["Lượt", "Đã đăng ký, q95 (NG; OK)", "Đã đăng ký, q90", "Chưa đăng ký, q95", "Chưa đăng ký, q90"], out, "lllll")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--nested", type=Path, required=True)
    ap.add_argument("--abcde", type=Path, required=True)
    ap.add_argument("--robust-nested", type=Path)
    ap.add_argument("--robust-abcde", type=Path)
    ap.add_argument("--branch", type=Path)
    ap.add_argument("--efficientad", type=Path, help="EfficientAD-S run on the same folds (D-197): adds row F to tables 6.3 and 6.5")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--legacy-margin", action="store_true", help="Reproduce the original v1.2 pooled nested row only")
    a = ap.parse_args()
    parts = {"selection": table_selection(a.nested), "operating": table_operating(a.nested, a.abcde, a.efficientad), "colour": table_colour(a.nested, a.abcde),
             "ranking": table_ranking(a.nested, a.abcde, a.efficientad, legacy_margin=a.legacy_margin), "paired": table_paired(a.nested, a.abcde), "candidates": table_candidates(a.nested),
             "sessions": table_sessions(a.nested, a.abcde)}
    if a.robust_abcde:
        parts["robust_fixed"] = table_robust_fixed(a.robust_abcde, a.abcde)
    if a.robust_nested:
        parts["robust_nested"] = table_robust_nested(a.robust_nested, a.nested)
    if a.branch:
        parts["s06"] = table_s06(a.branch)
    text = "\n\n".join(f"### {k}\n\n{v}" for k, v in parts.items()) + "\n"
    a.out.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
