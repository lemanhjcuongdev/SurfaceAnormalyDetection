"""Check manuscript tables 3.2, 3.3, 6.8 and 6.10 against the manifests and saved outputs (own counting)."""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
bad = 0


def rows_of(p):
    with p.open(encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def table(md, label):
    i = md.index(f"**{label}.")
    out, started = [], False
    for ln in md[i:].split("\n")[1:]:
        if ln.startswith("|"):
            started = True
            cells = [c.strip() for c in ln.strip().strip("|").split("|")]
            if not all(re.fullmatch(r":?-{3,}:?", c) for c in cells):
                out.append(cells)
        elif started:
            break
    return out[1:]


def check(name, got, want):
    global bad
    ok = got == want
    if not ok:
        bad += 1
    print(("PASS " if ok else "FAIL ") + name + ("" if ok else f": manuscript {got} vs computed {want}"))


def short_checks(md, R):
    """Condensed manuscript (D-204): Table 3.2 = sources and folds; S06, sessions and localisation are sentences."""
    f3 = lambda x: f"{x:.3f}".replace(".", ",")  # noqa: E731
    core_meta = rows_of(ROOT / "data/manifests/internal_v2/metadata_core.csv")
    s06_meta = rows_of(ROOT / "data/manifests/internal_v2/metadata_s06.csv")
    folds = {r["sample_id"]: int(r["fold"]) for r in rows_of(R / "20261126-nested01" / "folds.csv")}
    runs = {int(r["run"]): r for r in rows_of(R / "20261126-nested01" / "runs.csv")}
    per = rows_of(R / "20261126-nested01" / "per_image.csv")
    got = {row[0]: row[1:] for row in table(md, "Bảng 3.2")}

    def block(rows):
        return [str(sum(m["label"] == "OK" for m in rows)), str(sum(m["label"] == "NG" for m in rows)), str(len({m["sample_id"] for m in rows})),
                ", ".join(sorted({m["capture_session"][-3:] for m in rows}))]
    check("3.2 MVTec", got.get("MVTec AD `tile`: xây dựng mô hình / hiệu chuẩn / kiểm tra"), ["184 / 46 / 33", "0 / 0 / 84", "—", "—"])
    check("3.2 core", got.get("Dữ liệu chính"), block(core_meta))
    for r in range(5):
        check(f"3.2 fold {r}", got.get(f"Phần {r}"), block([m for m in core_meta if folds[m["sample_id"]] == r]))
    check("3.2 S06", got.get("Nhánh S06 (đánh giá riêng)"), block(s06_meta))
    # ranges quoted in Section 3.4
    rng = lambda k: f"{min(int(runs[r][k]) for r in runs)}–{max(int(runs[r][k]) for r in runs)}"  # noqa: E731
    for k, txt in (("model_images", "({} ảnh OK;"), ("calibration_images", "{} ảnh OK hiệu chuẩn"), ("inner_ng_images", "({} ảnh mỗi")):
        want = txt.format(rng(k))
        check(f"3.4 {k} {want}", want in md, True)
    # sessions, Section 6.5
    e = [x for x in per if x["enrolled"] == "True"]
    parts = []
    for ses in ("S04", "S05", "S07", "S08", "S09"):
        ng = [x for x in e if x["session"] == ses and x["label"] == "NG"]
        parts.append(f"{sum(int(x['alert']) for x in ng)}/{len(ng)}")
    want = f"q95 {parts[0]} ảnh NG ở S04, {parts[1]} ở S05, {parts[2]} ở S07, {parts[3]} ở S08 và {parts[4]} ở"
    check("6.5 sessions", want in " ".join(md.split()), True)
    # S06 branch, Section 6.5
    b = rows_of(R / "20261126-s06branch01" / "s06_per_image.csv")
    per_run = defaultdict(lambda: defaultdict(list))
    for x in b:
        per_run[x["enrolled"], x["label"]][int(x["run"])].append(x)
    q95 = [sum(int(x["alert_q95"]) for x in per_run["True", "NG"][r]) for r in range(5)]
    q90 = [sum(int(x["alert_q90"]) for x in per_run["True", "NG"][r]) for r in range(5)]
    okn = [sum(int(x["alert_q95"]) for x in per_run["False", "OK"][r]) for r in range(5)]
    n_ng, n_okn = len(per_run["True", "NG"][0]), len(per_run["False", "OK"][0])
    f1 = lambda v: f"{v:.1f}".replace(".", ",")  # noqa: E731
    flat = " ".join(md.split())
    for name, want in (("S06 q95 mean", f"trung bình {f1(np.mean(q95))}/{n_ng} ảnh NG đã đăng ký"), ("S06 q95 range", f"từ {min(q95)}/{n_ng} đến {max(q95)}/{n_ng}"),
                       ("S06 q90 mean", f"{f1(np.mean(q90))}/{n_ng} tại q90"), ("S06 unregistered OK", f"trung bình {f1(np.mean(okn))}/{n_okn} tại q95")):
        check(f"6.5 {name}: {want}", want in flat, True)
    # localisation, Section 6.4
    loc = {(r["variant"], r["subset"]): r for r in rows_of(R / "20261126-localization01" / "localization.csv")}
    ng = defaultdict(list)
    peaks = defaultdict(int)
    for r in rows_of(R / "20261126-localization01" / "localization_per_ng.csv"):
        ng[r["variant"]].append(float(r["pixel_auroc_image"]))
        peaks[r["variant"]] += r["peak_in_mask"] == "True"
    floc = R / "20261128-efficientad-localization01"
    for r in rows_of(floc / "localization_F.csv"):
        lo, hi = json.loads(r["ci_F"])
        loc["F", r["subset"]] = {"pixel_auroc": r["pixel_auroc_F"], "ci_low": lo, "ci_high": hi}
    for r in rows_of(floc / "localization_F_per_ng.csv"):
        ng["F"].append(float(r["pixel_auroc_image"]))
        peaks["F"] += r["peak_in_mask"] == "True"
    for v in "BEF":
        q = loc[v, "all"]
        want = f"{f3(float(q['pixel_auroc']))} [{f3(float(q['ci_low']))}; {f3(float(q['ci_high']))}]"
        check(f"6.4 pooled {v}: {want}", want in flat, True)
    check("B and D pooled equal at 3 decimals", f3(float(loc["B", "all"]["pixel_auroc"])) == f3(float(loc["D", "all"]["pixel_auroc"])), True)
    want = f"{f3(float(np.median(ng['D'])))} với D, {f3(float(np.median(ng['E'])))} với E và {f3(float(np.median(ng['F'])))} với F"
    check(f"6.4 medians: {want}", want in flat, True)
    want = f"{peaks['D']}/13, {peaks['E']}/13 và {peaks['F']}/13"
    check(f"6.4 peaks: {want}", want in flat, True)


def main():
    global bad
    ap = argparse.ArgumentParser()
    ap.add_argument("--manuscript", type=Path, required=True)
    ap.add_argument("--run", type=Path, default=ROOT / "runs/internal_cv_core")
    ap.add_argument("--layout", choices=["long", "short"], default="long",
                    help="short: the condensed manuscript of 28/11 (D-204), where Table 3.2 holds the folds and the S06, session and "
                         "localisation numbers are in the text")
    a = ap.parse_args()
    md = a.manuscript.read_text(encoding="utf-8").replace("\r\n", "\n")
    R = a.run
    if a.layout == "short":
        short_checks(md, R)
        print("FAILURES", bad)
        raise SystemExit(1 if bad else 0)
    names = {"bac_mo": "bạc mờ", "xanh_la_nham": "xanh lá nhám", "do_ban_bong": "đỏ bán bóng", "xanh_la_mo": "xanh lá mờ", "bac_ban_bong": "bạc bán bóng",
             "xam_ban_bong": "xám bán bóng", "trang_bong": "trắng bóng", "nau_ban_bong": "nâu bán bóng", "vang_mo": "vàng mờ", "bac_bong": "bạc bóng",
             "den_mo": "đen mờ", "vang_ban_bong": "vàng bán bóng", "chua_ghi_mau": "chưa ghi nhóm màu (chỉ có ảnh NG)"}
    per = {r["image_id"]: r for r in rows_of(R / "20261126-nested01" / "per_image.csv")}
    s06 = {}
    for r in rows_of(R / "20261126-s06branch01" / "s06_per_image.csv"):
        s06[r["image_id"]] = r
    core_meta = rows_of(ROOT / "data/manifests/internal_v2/metadata_core.csv")
    # colour of core images from the nested run; S06 from the branch
    agg = defaultdict(lambda: [0, 0, set()])
    for r in core_meta:
        c = per[r["image_id"]]["colour"]
        agg["core", c][0 if r["label"] == "OK" else 1] += 1
        agg["core", c][2].add(r["sample_id"])
    for i, r in s06.items():
        agg["s06", r["colour"]][0 if r["label"] == "OK" else 1] += 1
        agg["s06", r["colour"]][2].add(r["sample_id"])
    got = {}
    for row in table(md, "Bảng 3.2"):
        got[row[0]] = row[1:]
    for (part, c), (ok, ng, sp) in agg.items():
        label = ("Dữ liệu chính, " if part == "core" else "Nhánh S06, ") + names[c]
        check(f"3.2 {label}", got.get(label), [str(ok), str(ng), str(len(sp))])
    check("3.2 core total", got["Dữ liệu chính, tổng"], [str(sum(v[0] for k, v in agg.items() if k[0] == "core")), str(sum(v[1] for k, v in agg.items() if k[0] == "core")),
                                                         str(len({r["sample_id"] for r in core_meta}))])
    check("3.2 S06 total", got["Nhánh S06, tổng"], [str(sum(v[0] for k, v in agg.items() if k[0] == "s06")), str(sum(v[1] for k, v in agg.items() if k[0] == "s06")),
                                                    str(len({r["sample_id"] for r in s06.values()}))])
    check("3.2 all", got["Tự thu, tổng"], ["191", "61", "37"])

    folds = {r["sample_id"]: int(r["fold"]) for r in rows_of(R / "20261126-nested01" / "folds.csv")}
    runs = {int(r["run"]): r for r in rows_of(R / "20261126-nested01" / "runs.csv")}
    meta = {r["image_id"]: r for r in core_meta}
    for row in table(md, "Bảng 3.3"):
        r = int(row[0])
        test = [m for m in core_meta if folds[m["sample_id"]] == r]
        ses = sorted({m["capture_session"][-3:] for m in test})
        sp = sorted({m["sample_id"] for m in test})
        e = [x for x in per.values() if int(x["run"]) == r and x["enrolled"] == "True"]
        want = [str(r), f"Phần {r} ({sum(m['label'] == 'OK' for m in test)}/{sum(m['label'] == 'NG' for m in test)})", ", ".join(sp), ", ".join(ses), runs[r]["model_images"],
                runs[r]["calibration_images"], f"{sum(x['label'] == 'OK' for x in e)}/{sum(x['label'] == 'NG' for x in e)}", runs[r]["inner_ng_images"]]
        check(f"3.3 run {r}", row, want)

    loc = {(r["variant"], r["subset"]): r for r in rows_of(R / "20261126-localization01" / "localization.csv")}
    ng = defaultdict(list)
    for r in rows_of(R / "20261126-localization01" / "localization_per_ng.csv"):
        ng[r["variant"]].append(float(r["pixel_auroc_image"]))
    floc = R / "20261128-efficientad-localization01"  # EfficientAD-S (F), D-201
    if floc.is_dir():
        for r in rows_of(floc / "localization_F.csv"):
            lo, hi = json.loads(r["ci_F"])
            loc["F", r["subset"]] = {"pixel_auroc": r["pixel_auroc_F"], "ci_low": lo, "ci_high": hi}
        ng["F"] = [float(r["pixel_auroc_image"]) for r in rows_of(floc / "localization_F_per_ng.csv")]
    f = lambda x: f"{x:.3f}".replace(".", ",")  # noqa: E731
    for row in table(md, "Bảng 6.8"):
        v = row[0][0]
        want = []
        for sub in ("all", "enrolled"):
            q = loc[v, sub]
            want.append(f"{f(float(q['pixel_auroc']))} [{f(float(q['ci_low']))}; {f(float(q['ci_high']))}]")
        want.append(f(float(np.median(ng[v]))))
        check(f"6.8 {v}", row[1:], want)
    peak = {v: sum(r["peak_in_mask"] == "True" for r in rows_of(R / "20261126-localization01" / "localization_per_ng.csv") if r["variant"] == v) for v in "BDE"}
    print("peaks in mask", peak)
    # S06 branch table
    branch = rows_of(R / "20261126-s06branch01" / "s06_per_image.csv")
    cells = {}
    for row in table(md, "Bảng 6.10"):
        if row[0].isdigit():
            r = int(row[0])
            want = [str(r)]
            for flag in ("True", "False"):
                for key in ("alert_q95", "alert_q90"):
                    rr = [x for x in branch if int(x["run"]) == r and x["enrolled"] == flag]
                    ngr, okr = [x for x in rr if x["label"] == "NG"], [x for x in rr if x["label"] == "OK"]
                    want.append(f"{sum(int(x[key]) for x in ngr)}/{len(ngr)}; {sum(int(x[key]) for x in okr)}/{len(okr)}")
            check(f"6.10 run {r}", row, want)
    tot = defaultdict(list)
    for r in range(5):
        for flag in ("True", "False"):
            for key in ("alert_q95", "alert_q90"):
                rr = [x for x in branch if int(x["run"]) == r and x["enrolled"] == flag]
                ngr, okr = [x for x in rr if x["label"] == "NG"], [x for x in rr if x["label"] == "OK"]
                tot[flag, key].append((sum(int(x[key]) for x in ngr), len(ngr), sum(int(x[key]) for x in okr), len(okr)))
    print({k: (round(np.mean([v[0] for v in vv]), 1), vv[0][1], round(np.mean([v[2] for v in vv]), 1), vv[0][3]) for k, vv in tot.items()})
    print("FAILURES", bad)
    raise SystemExit(1 if bad else 0)


if __name__ == "__main__":
    main()
