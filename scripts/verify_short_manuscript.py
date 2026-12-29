"""Independent check of the numbers stated in the sentences of the condensed manuscript (v1.1, D-204/D-205).

Every check recomputes a claim from the saved outputs, manifests or registry with its own code (numpy, scikit-learn,
nearest-rank quantiles) and looks for the resulting phrase in the manuscript text (whitespace and no-break spaces
normalised). Tables 6.2-6.4 are checked elsewhere (check_manuscript_tables.py --layout short), Table 3.2 and the
S06, session and localisation sentences by check_core_data_tables.py --layout short. Literature values, EXIF capture
settings and the human label review are not recomputed here. Prints every check; exit code 1 when one fails.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "runs" / "internal_cv_core"
checks: list[tuple[str, bool, str]] = []


def rows_of(p: Path) -> list[dict[str, str]]:
    with p.open(encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def q(x, p):
    return float(np.quantile(np.asarray(x, float), p, method="inverted_cdf"))


def c3(x):
    return f"{x:.3f}".replace(".", ",").replace("-", "−")


def c2(x):
    return f"{x:.2f}".replace(".", ",")


def pair_auc(y, s, run):
    won = tot = 0.0
    for r in np.unique(run):
        m = run == r
        n1, n0 = int(y[m].sum()), int((1 - y[m]).sum())
        if n1 and n0:
            won += roc_auc_score(y[m], s[m]) * n1 * n0
            tot += n1 * n0
    return won / tot


class Text:
    def __init__(self, md: str):
        body = md.split("\n# Tài liệu tham khảo")[0]
        self.flat = " ".join(body.replace(" ", " ").split())
        self.appendix = " ".join(md.split("# Phụ lục A")[1].replace(" ", " ").split()) if "# Phụ lục A" in md else ""

    def has(self, name: str, phrase: str, where: str = "body") -> None:
        hay = self.flat if where == "body" else self.appendix
        ok = " ".join(phrase.split()) in hay
        checks.append((name, ok, phrase))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manuscript", type=Path, required=True)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    T = Text(a.manuscript.read_text(encoding="utf-8").replace("\r\n", "\n"))

    full = rows_of(ROOT / "data/manifests/internal_v2/metadata.csv")
    core = rows_of(ROOT / "data/manifests/internal_v2/metadata_core.csv")
    s06 = rows_of(ROOT / "data/manifests/internal_v2/metadata_s06.csv")
    per5 = rows_of(R / "20261126-nested01/per_image.csv")
    runs5 = {int(r["run"]): r for r in rows_of(R / "20261126-nested01/runs.csv")}
    per3 = {r["image_id"]: r for r in rows_of(R / "20261126-abcde01/per_image.csv")}
    runs3 = {int(r["run"]): r for r in rows_of(R / "20261126-abcde01/runs.csv")}
    perF = {r["image_id"]: r for r in rows_of(R / "20261126-efficientad01/per_image.csv")}
    runsF = {int(r["run"]): r for r in rows_of(R / "20261126-efficientad01/runs.csv")}
    folds = {r["sample_id"]: int(r["fold"]) for r in rows_of(R / "20261126-nested01/folds.csv")}
    A = json.loads((R / "analysis_core_final.json").read_text(encoding="utf-8"))
    AF = json.loads((R / "analysis_core_efficientad.json").read_text(encoding="utf-8"))

    # ------------------------------------------------------------------ data (Abstract, 3.3, 9)
    lab = Counter(r["label"] for r in full)
    T.has("252 images, 191 OK, 61 NG, 37 specimens", f"{len(full)} ảnh ({lab['OK']} OK, {lab['NG']} NG) của {len({r['sample_id'] for r in full})} vật mẫu")
    days = sorted(r["capture_session"].split("-")[0] for r in full)
    T.has("capture dates", f"({days[0][6:8]}/{days[0][4:6]}–{days[-1][6:8]}/{days[-1][4:6]}/{days[-1][:4]})")
    sessions = sorted({r["capture_session"][-3:] for r in full})
    T.has("six sessions", f"sáu phiên {sessions[0]}–{sessions[-1]}" if len(sessions) == 6 else "six sessions")
    lc = Counter(r["label"] for r in core)
    T.has("core counts", f"{len(core)} ảnh ({lc['OK']} OK, {lc['NG']} NG) của {len({r['sample_id'] for r in core})} vật mẫu")
    ls_ = Counter(r["label"] for r in s06)
    T.has("S06 branch counts", f"{len(s06)} ảnh ({ls_['OK']} OK, {ls_['NG']} NG) của {len({r['sample_id'] for r in s06})} vật mẫu")
    T.has("Abstract: 35 images of one auto-exposure session", f"{len(s06)} ảnh của một phiên phơi sáng tự động")
    ng_s04_s07 = sum(1 for r in full if r["label"] == "NG" and r["capture_session"][-3:] in ("S04", "S05", "S06", "S07"))
    T.has("48 NG of S04-S07", f"{ng_s04_s07} ảnh NG của S04–S07")
    ng_s08_s09 = sum(1 for r in full if r["label"] == "NG" and r["capture_session"][-3:] in ("S08", "S09"))
    T.has("13 NG of S08, S09 with masks", f"{ng_s08_s09} ảnh NG của S08, S09")
    sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]
    from run_internal_failure_analysis import registry_rows  # registry reader only

    reg = registry_rows(ROOT / "data/metadata/INTERNAL_IMAGE_REGISTRY.xlsx")
    masked = [r["image_id"] for r in full if r["label"] == "NG" and r["capture_session"][-3:] in ("S08", "S09")]
    types = Counter(reg[i].get("defect_type", "") for i in masked)
    checks.append(("mask defect types of S08, S09", len(masked) == 13, json.dumps(types, ensure_ascii=False)))
    colours = defaultdict(set)
    for r in per5:
        colours[r["colour"]].add(r["sample_id"])
    named = {c: v for c, v in colours.items() if c != "chua_ghi_mau"}
    T.has("number of colour groups", f"Dữ liệu chính có {len(named)} nhóm màu")
    T.has("silver matte specimens", f"chỉ nhóm bạc mờ có {len(named['bac_mo'])} vật mẫu")
    others = sorted(len(v) for c, v in named.items() if c != "bac_mo")
    T.has("other colour groups", f"các nhóm khác có {others[0]}–{others[-1]} vật mẫu")
    unk = [r for r in per5 if r["colour"] == "chua_ghi_mau"]
    T.has("NG without colour", f"{len(unk)} ảnh NG của {len({r['sample_id'] for r in unk})} vật mẫu chưa ghi nhóm màu")
    checks.append(("images without colour are all NG", all(r["label"] == "NG" for r in unk), ""))
    e5 = [r for r in per5 if r["enrolled"] == "True"]
    ok_e, ng_e = sum(r["label"] == "OK" for r in e5), sum(r["label"] == "NG" for r in e5)
    T.has("enrolled counts", f"({ok_e} OK, {ng_e} NG, {len({r['sample_id'] for r in e5})} vật mẫu, trong đó {len({r['sample_id'] for r in e5 if r['label'] == 'NG'})} vật mẫu có ảnh NG)")
    # session independence (3.4): sessions of the test fold that also have OK images among the model images
    meta = {r["image_id"]: r for r in core}
    exceptions = []
    for r in range(5):
        model_folds = [int(x) for x in runs5[r]["model_folds"].split()]
        model_ses = {m["capture_session"][-3:] for m in core if m["label"] == "OK" and folds[m["sample_id"]] in model_folds}
        test_ses = {m["capture_session"][-3:] for m in core if folds[m["sample_id"]] == r}
        exceptions += [(r, s) for s in test_ses - model_ses]
    checks.append(("only S05 in two runs lacks same-session OK model images", sorted({s for _, s in exceptions}) == ["S05"] and len(exceptions) == 2, str(exceptions)))
    T.has("3.4 session sentence", "trừ S05 ở hai lượt, mọi phiên trong phần kiểm tra đều có ảnh OK cùng phiên")

    # ------------------------------------------------------------------ PatchCore grid (4.2), EfficientAD time (4.6)
    T.has("feature grids", "32 × 32 vị trí ở 256 × 256 và 42 × 64 vị trí ở 336 × 512")
    w_cm, h_cm = 7.5, 4.9  # ROI size on the surface stated in Table 3.1 (estimate)
    c1 = lambda x: f"{x:.1f}".replace(".", ",")  # noqa: E731
    T.has("cell size", f"khoảng {c1(w_cm * 10 / 32)} × {c1(h_cm * 10 / 32)} mm và {c1(h_cm * 10 / 42)} × {c1(w_cm * 10 / 64)} mm")
    hours = [float(runsF[r]["train_seconds"]) / 3600 for r in runsF]
    T.has("EfficientAD-S training hours", f"khoảng {min(hours):.1f}–{max(hours):.1f} giờ".replace(".", ","))
    checks.append(("EfficientAD-S hours in range", 4.0 <= min(hours) and max(hours) < 4.25, f"{min(hours):.2f}–{max(hours):.2f}"))

    # ------------------------------------------------------------------ main results (6.2)
    y = np.array([int(r["label"] == "NG") for r in e5])
    al = np.array([int(r["alert"]) for r in e5])
    al2 = np.array([int(r["alert_q2"]) for r in e5])
    T.has("q95 8/21 and 9/136", f"{int(al[y == 1].sum())}/{ng_e} ảnh NG với {int(al[y == 0].sum())}/{ok_e} cảnh báo giả tại q95")
    T.has("q90", f"{int(al2[y == 1].sum())}/{ng_e} với {int(al2[y == 0].sum())}/{ok_e} và cận dưới {c3(A['operating_enrolled']['nested_q90']['ci']['recall_minus_fpr']['low'])}")
    T.has("q95 lower bound", f"cận dưới của Recall − FPR là {c3(A['operating_enrolled']['nested_q95']['ci']['recall_minus_fpr']['low'])}")
    det_sp = {r["sample_id"] for r in e5 if r["label"] == "NG" and r["alert"] == "1"}
    T.has("detected NG come from four specimens", f"q95 chỉ thuộc {['không', 'một', 'hai', 'ba', 'bốn', 'năm'][len(det_sp)]} trong {len({r['sample_id'] for r in e5 if r['label'] == 'NG'})} vật mẫu có ảnh NG")
    fixed = {k: int(sum(int(per3[r['image_id']][k]) for r in e5 if r["label"] == "NG")) for k in ("alert_D", "alert_E")}
    fixed["alert_F"] = int(sum(int(perF[r["image_id"]]["alert_F"]) for r in e5 if r["label"] == "NG"))
    T.has("fixed configurations", f"(D {fixed['alert_D']}/{ng_e}, E {fixed['alert_E']}/{ng_e}, F {fixed['alert_F']}/{ng_e})")
    for k in ("D_q95", "E_q95"):
        checks.append((f"{k} Recall − FPR interval contains 0", A["operating_enrolled"][k]["ci"]["recall_minus_fpr"]["low"] <= 0, ""))
    checks.append(("F Recall − FPR interval contains 0", AF["operating_enrolled"]["F_q95"]["ci"]["recall_minus_fpr"]["low"] <= 0, ""))
    r512 = sum(runs5[r]["chosen_input_size"] == "R512" for r in runs5)
    T.has("336 × 512 chosen", f"Kích thước 336 × 512 được chọn ở {r512}/5 lượt")
    inn = {r: (int(round(float(runs5[r]["inner_recall"]) * int(runs5[r]["inner_ng_images"]))), int(runs5[r]["inner_ng_images"])) for r in runs5}
    T.has("run 2 inner recall", f"ở lượt 2 không ứng viên nào phát hiện ảnh NG trong lượt ({inn[2][0]}/{inn[2][1]})")
    T.has("run 4 inner recall", f"ở lượt 4 chỉ {inn[4][0]}/{inn[4][1]}")
    th = [float(runs5[r]["threshold_run"]) for r in runs5]
    T.has("threshold range", f"Ngưỡng q95 trải từ {c2(min(th))} đến {c2(max(th))}")
    ideal = 0
    for r in range(5):
        rr = [x for x in e5 if int(x["run"]) == r]
        ok_s = [float(x["score"]) for x in rr if x["label"] == "OK"]
        t95 = q(ok_s, 0.95)
        ideal += sum(float(x["score"]) > t95 for x in rr if x["label"] == "NG")
    T.has("ideal threshold at 5% false alarms", f"cũng chỉ cho {ideal}/{ng_e} ảnh NG ở mức cảnh báo giả 5%")
    allng = sum(int(r["alert"]) for r in per5 if r["label"] == "NG")
    allok = sum(int(r["alert"]) for r in per5 if r["label"] == "OK")
    T.has("all 217 images", f"q95 cho {allng}/{sum(r['label'] == 'NG' for r in per5)} ảnh NG với {allok}/{sum(r['label'] == 'OK' for r in per5)} cảnh báo giả")
    un = [r for r in per5 if r["enrolled"] != "True" and r["label"] == "OK"]
    for col, name in (("do_ban_bong", "đỏ bán bóng"), ("nau_ban_bong", "nâu bán bóng")):
        rr = [r for r in un if r["colour"] == col]
        T.has(f"unregistered {col} at q90", f"{name} {sum(int(r['alert_q2']) for r in rr)}/{len(rr)}")
    old5 = [r for r in rows_of(ROOT / "runs/internal_cv_v5/20261114-run01/per_image.csv") if r["enrolled"] == "True"]
    o_ng = [r for r in old5 if r["label"] == "NG"]
    o_ok = [r for r in old5 if r["label"] == "OK"]
    det = [r for r in o_ng if r["alert"] == "1"]
    T.has("before S06 separation", f"cùng quy trình cho {len(det)}/{len(o_ng)} ảnh NG với {sum(r['alert'] == '1' for r in o_ok)}/{len(o_ok)} cảnh báo giả, nhưng {sum(r['session'] == 'S06' for r in det)} trong {len(det)} ảnh NG phát hiện thuộc S06")
    T.has("RQ1 shares", f"phát hiện {round(100 * al[y == 1].mean())}% ảnh NG ở mức cảnh báo giả {c2(100 * al[y == 0].mean())[:-1]}% và {round(100 * al2[y == 1].mean())}% ở mức {round(100 * al2[y == 0].mean())}%")

    # ------------------------------------------------------------------ ablation (6.3)
    run = np.array([int(r["run"]) for r in e5])
    S = {"A": np.array([float(per3[r["image_id"]]["score_A"]) for r in e5]), "B": np.array([float(per3[r["image_id"]]["score_B"]) for r in e5]),
         "D": np.array([float(per3[r["image_id"]]["score_D"]) for r in e5]), "E": np.array([float(per3[r["image_id"]]["score_E"]) for r in e5]),
         "F": np.array([float(perF[r["image_id"]]["score_F"]) for r in e5]), "N": np.array([float(r["score"]) for r in e5])}
    au = {k: pair_auc(y, v, run) for k, v in S.items()}
    pe = A["paired_enrolled"]
    for name, x, z, key in (("B − A", "B", "A", "score_B - score_A"), ("D − B", "D", "B", "score_D - score_B"), ("D − E", "D", "E", "score_D - score_E"),
                            ("chọn lồng − D", "N", "D", "score - score_D")):
        d = au[x] - au[z]
        checks.append((f"paired {name} point", abs(d - pe[key]["point"]) < 1e-9, f"{d:+.4f}"))
        T.has(f"paired {name}", f"{name} {'+' if d >= 0 else ''}{c3(d)} [{c3(pe[key]['low'])}; {c3(pe[key]['high'])}]")
    d = au["F"] - au["D"]
    pf = AF["paired_enrolled"]["score_F - score_D"]
    T.has("paired F − D", f"F − D {c3(d)} [{c3(pf['low'])}; {c3(pf['high'])}]")
    aD = np.array([int(per3[r["image_id"]]["alert_D"]) for r in e5])
    only_n, only_d = int(((y == 1) & (al == 1) & (aD == 0)).sum()), int(((y == 1) & (al == 0) & (aD == 1)).sum())
    pdn = A["paired_decisions_nested_vs_D"]
    T.has("nested vs D decisions", f"chọn lồng phát hiện nhiều hơn D {only_n - only_d} ảnh NG ({only_n} ảnh chỉ chọn lồng phát hiện, {only_d} ảnh chỉ D)")
    T.has("nested vs D recall difference", f"chênh lệch Recall +{c3(pdn['point']['recall'])} [{c3(pdn['ci']['recall']['low'])}; {c3(pdn['ci']['recall']['high'])}]")
    lab_e = {r["image_id"]: (r["label"], r["enrolled"] == "True") for r in per5}
    cand = {}
    for p in sorted((R / "20261126-nested01").glob("run*_scores.npz")):
        z = np.load(p, allow_pickle=True)
        for size in ("R256", "R512"):
            for agg in ("max", "top10", "top30", "p99", "p95"):
                t = q(z[f"{size}_{agg}_cal"], 0.95)
                tp = fp = 0
                for i, s in zip(z["test_ids"], z[f"{size}_{agg}_test"]):
                    l, e = lab_e[str(i)]
                    if e:
                        tp += int(s > t and l == "NG")
                        fp += int(s > t and l == "OK")
                c = cand.setdefault((size, agg), [0, 0])
                c[0] += tp
                c[1] += fp
    checks.append(("336 × 512 detects at least as many NG for every aggregation",
                   all(cand["R512", g][0] >= cand["R256", g][0] for g in ("max", "top10", "top30", "p99", "p95")), str(cand)))
    best = max(cand.items(), key=lambda kv: (kv[1][0], -kv[1][1]))
    T.has("best fixed candidate", f"cố định tốt nhất ({best[1][0]}/{ng_e} với {best[1][1]}/{ok_e})")

    # ------------------------------------------------------------------ robustness (6.5)
    rob = {r["image_id"]: r for r in rows_of(R / "20261126-robustness-nested01/per_image_scores.csv")}
    t1 = np.array([float(r["threshold"]) for r in e5])
    s0 = np.array([float(rob[r["image_id"]]["nominal"]) for r in e5])
    fp, drop = {}, {}
    for c in ("brightness_x0.8", "brightness_x0.9", "brightness_x1.1", "brightness_x1.2", "light_gradient_x", "shift_x_plus60", "shift_x_minus60",
              "shift_y_plus39", "shift_y_minus39", "rotate_plus2", "rotate_minus2"):
        s = np.array([float(rob[r["image_id"]][c]) for r in e5])
        fp[c] = int(((s > t1) & (y == 0)).sum())
        drop[c] = pair_auc(y, s0, run) - pair_auc(y, s, run)
    geo = ["shift_x_plus60", "shift_x_minus60", "shift_y_plus39", "rotate_plus2", "rotate_minus2"]
    T.has("largest ranking drop", f"giảm nhiều nhất {c3(max(drop.values()))}")
    T.has("false alarms under shift and rotation", f"lên {min(fp[c] for c in geo)}–{max(fp[c] for c in geo)}/{ok_e} ở năm trong sáu điều kiện dịch hoặc xoay (dịch dọc −39 pixel giữ {fp['shift_y_minus39']}/{ok_e})")
    light = [fp[c] for c in fp if c.startswith(("brightness", "light"))]
    T.has("false alarms under light changes", f"giữ {min(light)}–{max(light)}/{ok_e}")
    T.has("Conclusion 21–47/136", f"tăng lên {min(fp[c] for c in geo)}–{max(fp[c] for c in geo)}/{ok_e}")

    # ------------------------------------------------------------------ efficiency (6.6) and prototype (7)
    tim = [json.loads(runs5[r]["timing"])["R512"] for r in runs5]
    rows_bank = [int(t["memory_bank"].split("x")[0]) for t in tim]
    checks.append(("336 × 512 memory bank rows within 28.200–28.800", 28200 <= min(rows_bank) and max(rows_bank) <= 28800, str(rows_bank)))
    fit = [t["fit_seconds"] for t in tim]
    T.has("336 × 512 build seconds", f"mất {round(min(fit))}–{round(max(fit))} giây để dựng mỗi lượt")
    sc = [t["score_seconds_per_image"] for t in tim]
    T.has("336 × 512 scoring seconds", f"khoảng {c2(min(sc))}–{c2(max(sc))} giây để chấm một ảnh")
    lat = {}
    for fam in ("patchcore", "padim", "efficientad"):
        for dev in ("cuda", "cpu"):
            lat[fam, dev] = json.loads((ROOT / f"runs/latency_memory/20261107-internal-{fam}-{dev}/summary.json").read_text(encoding="utf-8"))
    share = [lat[f, "cuda"]["stage_summary"]["read"]["p50_ms"] / lat[f, "cuda"]["stage_summary"]["e2e"]["p50_ms"] for f in ("patchcore", "padim", "efficientad")]
    checks.append(("read share on GPU 58–68%", 0.575 <= min(share) and max(share) < 0.6855, ", ".join(f"{100 * x:.1f}%" for x in share)))
    valid_p95 = [v["stage_summary"]["e2e"]["p95_ms"] for v in lat.values() if v["status"] == "valid"]
    checks.append(("every valid end-to-end p95 under 0.5 s", max(valid_p95) < 500, f"max {max(valid_p95):.1f} ms"))
    checks.append(("PatchCore CPU measurement invalid", lat["patchcore", "cpu"]["status"] == "invalid", ""))
    T.has("GPU inference PatchCore and EfficientAD-S", f"({lat['patchcore', 'cuda']['stage_summary']['model']['p50_ms']:.1f} và {lat['efficientad', 'cuda']['stage_summary']['model']['p50_ms']:.1f} ms)".replace(".", ","))
    mj = json.loads((ROOT / "runs/prototype/20261126-model01/model.json").read_text(encoding="utf-8"))
    T.has("prototype model", f"ngân hàng đặc trưng từ {mj['model_images']} ảnh OK, đầu vào {mj['input_size'][0]} × {mj['input_size'][1]}, điểm phân vị 99 của lưới ô, ngưỡng q95 bằng {c2(mj['thresholds']['q95'])} và q90 bằng {c2(mj['thresholds']['q90'])}")
    checks.append(("prototype aggregation p99", mj["aggregation"] == "p99" and mj["run"] == 0, mj["model_id"]))
    g = json.loads((ROOT / "runs/prototype/20261126-replay01/summary.json").read_text(encoding="utf-8"))
    cp = json.loads((ROOT / "runs/prototype/20261126-replay02-cpu/summary.json").read_text(encoding="utf-8"))
    mant, exp = f"{g['max_relative_deviation']:.1e}".split("e")
    sup = str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹")
    T.has("replay deviations", f"{mant.replace('.', ',')} × 10⁻{str(int(exp[1:])).translate(sup)} với GPU và {c2(100 * cp['max_relative_deviation'])}% với CPU")
    checks.append(("replay: no request error, identical decisions", g["request_errors"] == 0 and cp["request_errors"] == 0 and g["decisions_identical_to_v5"] and cp["decisions_identical_to_v5"], ""))
    T.has("replay suggestions", f"{g['enrolled']['ok_alert']} trong {g['enrolled']['ok']} ảnh OK bị cảnh báo, {g['enrolled']['ng'] - g['enrolled']['ng_alert']} ảnh NG bị bỏ sót như ở lượt 0 và {g['not_enrolled']['manual']} ảnh")
    T.has("round trip p95", f"{round(g['latency_ms']['client_roundtrip_ms']['p95'])} ms với GPU và {round(cp['latency_ms']['client_roundtrip_ms']['p95']):,} ms với CPU".replace(",", "."))
    T.has("replay images", f"gửi lại {g['images']} ảnh kiểm tra của lượt 0")

    # ------------------------------------------------------------------ failure analysis (6.7)
    miss = [r for r in e5 if r["label"] == "NG" and r["alert"] == "0"]
    ms = Counter(r["session"] for r in miss)
    T.has("missed NG by session", f"bỏ sót {len(miss)} ảnh NG thuộc nhóm màu đã đăng ký ({ms['S04']} ở S04, {ms['S05']} ở S05, {ms['S07']} ở S07 và {ms['S08']} ở S08)")
    rv = rows_of(ROOT / "runs/review_13_20261115/index.csv")
    rv_ids = {r["image_id"] for r in rv}
    inrev = [r for r in miss if r["image_id"] in rv_ids]
    notrev = Counter(r["session"] for r in miss if r["image_id"] not in rv_ids)
    T.has("missed NG in the review", f"{len(inrev)} ảnh trong số này đã được người nghiên cứu xem lại")
    T.has("review covered 13 images", f"trong lần rà {len(rv)} ảnh NG khó nhất")
    T.has("missed NG not reviewed", f"{sum(notrev.values())} ảnh bỏ sót còn lại ({notrev['S05']} ở S05, {notrev['S08']} ở S08)")
    cm = [float(r["cell_max"]) for r in rv]
    tr = [float(r["threshold_run"]) for r in rv]
    T.has("cell maxima and thresholds of the review", f"({round(min(cm))}–{round(max(cm))}) không vượt được ngưỡng của lượt ({round(min(tr))}–{round(max(tr))})")
    fpr_ = [r for r in e5 if r["label"] == "OK" and r["alert"] == "1"]
    T.has("false alarms", f"{len(fpr_)} cảnh báo giả tập trung ở S07 ({Counter(r['session'] for r in fpr_)['S07']} ảnh)")
    top = sorted(fpr_, key=lambda r: float(r["score"]) - float(r["threshold"]), reverse=True)[:2]
    checks.append(("two farthest false alarms are silver glossy of one specimen", len({r["sample_id"] for r in top}) == 1 and all(r["colour"] == "bac_bong" for r in top), str([(r["sample_id"], r["score"]) for r in top])))
    T.has("two farthest false alarms", f"vật mẫu {top[0]['sample_id']} có vệt phản xạ (điểm {float(top[0]['score']):.1f} và {float(top[1]['score']):.1f} so với ngưỡng {float(top[0]['threshold']):.1f})".replace(".", ","))

    # ------------------------------------------------------------------ earlier records quoted in Sections 5, 8
    import numpy as _np  # noqa: F401
    old = ROOT / "runs/internal_main_v2/20261107-run01"
    m_all = {r["image_id"]: r for r in full}
    auc_b = []
    for seed in (42, 43, 44):
        z = np.load(old / f"raw_patchcore_roi_seed{seed}.npz", allow_pickle=True)
        yy = np.array([m_all[str(i)]["label"] == "NG" for i in z["test_ids"]]).astype(int)
        auc_b.append(roc_auc_score(yy, np.asarray(z["test_scores"], float)))
    T.has("three seeds of the first session run", f"ba seed 42, 43 và 44 cho image-AUROC của B từ {c3(min(auc_b))} đến {c3(max(auc_b))}")
    za = np.load(old / "raw_patchcore_full_frame_seed42.npz", allow_pickle=True)
    ya = np.array([m_all[str(i)]["label"] == "NG" for i in za["test_ids"]]).astype(int)
    T.has("B − A of the first session run", f"+{c3(auc_b[0] - roc_auc_score(ya, np.asarray(za['test_scores'], float)))} ở lần chạy theo phiên ban đầu")
    from scipy.ndimage import convolve
    z = np.load(old / "raw_patchcore_roi_seed42.npz", allow_pickle=True)
    yy = np.array([m_all[str(i)]["label"] == "NG" for i in z["test_ids"]]).astype(int)
    k = np.outer([1, 2, 1], [1, 2, 1]) / 16.0
    dmax = np.array([convolve(mm.astype(float), k, mode="nearest").max() for mm in z["test_maps"]])
    thr = json.loads((old / "frozen_thresholds.json").read_text(encoding="utf-8"))["42"]["D"]
    T.has("first session run: D detects 2/13 despite AUROC 0.971", f"chỉ {int(((dmax > thr) & (yy == 1)).sum())}/{int(yy.sum())} ảnh NG được phát hiện dù image-AUROC của D là {c3(roc_auc_score(yy, dmax))}")
    cal = [str(i) for i in z["calibration_ids"]]
    unseen = sum(reg[i].get("color_finish", "") in ("do_ban_bong", "nau_ban_bong") for i in cal)
    T.has("calibration images of unseen colours", f"{unseen}/{len(cal)} ảnh hiệu chuẩn thuộc hai nhóm màu")
    hp = rows_of(ROOT / "runs/leakage_audit/20261124-audit01/highpass_pairs_flagged.csv")
    v = [float(r["hp_ncc"]) for r in hp]
    T.has("near-duplicate correlations", f"({c2(min(v))}–{c2(max(v))})")
    T.has("exploration 336 × 512", "(+0,033 [0,005; 0,076] image-AUROC)")  # recorded result of the exploration step (D-155), quoted verbatim

    # ------------------------------------------------------------------ Appendix A thresholds
    fmt = lambda xs: "; ".join(c2(x) for x in xs)  # noqa: E731
    T.has("Appendix: nested q95", "q95 " + fmt([float(runs5[r]["threshold_run"]) for r in range(5)]), "appendix")
    T.has("Appendix: nested q90", "q90 " + fmt([float(runs5[r]["threshold_run_q2"]) for r in range(5)]), "appendix")
    for v_ in "CDE":
        T.has(f"Appendix: {v_}", f"{v_} " + fmt([float(runs3[r][f'threshold_{v_}']) for r in range(5)]), "appendix")
    T.has("Appendix: F q95", "q95 " + "; ".join(f"{float(runsF[r]['threshold_F']):.4f}".replace(".", ",") for r in range(5)), "appendix")
    T.has("Appendix: F q90", "q90 " + "; ".join(f"{float(runsF[r]['threshold_F_q2']):.4f}".replace(".", ",") for r in range(5)), "appendix")
    fold_counts = []
    for r in range(5):
        rr = [m for m in core if folds[m["sample_id"]] == r]
        fold_counts.append(f"{sum(m['label'] == 'OK' for m in rr)}/{sum(m['label'] == 'NG' for m in rr)}")
    T.has("Appendix: fold sizes", "phần 0–4 có " + ", ".join(fold_counts), "appendix")

    bad = [c for c in checks if not c[1]]
    for name, ok, detail in checks:
        print(("PASS " if ok else "FAIL ") + name + (f"  ({detail})" if detail else ""))
    print(f"\n{len(checks)} checks, {len(bad)} failed")
    if a.out:
        a.out.write_text(json.dumps([{"check": n, "ok": o, "detail": d} for n, o, d in checks], indent=1, ensure_ascii=False), encoding="utf-8")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
