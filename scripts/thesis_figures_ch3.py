"""Figures of thesis Chapter 3 (đề án tốt nghiệp, outline v0.3, D-246). Saved outputs only; no model is run.

  hinh3_1  flow of the in-house data: 252 images -> main data (217) and the S06 branch (35); main data -> enrolled
           colour groups (157, main result) and colour groups not enrolled (60, reported apart); new session S10 (26)
           scored once with the locked round-0 configuration. Counts are read from the manifests and the saved
           nested run, and checked against the paper v1.2 (Tables 3.2, 3.3; Section 6.2).
  hinh3_2  MVTec AD tile, PatchCore run of 24/11/2026 (paper Table 6.1): test image 001 of the good class and of each
           of the five defect types (Figure 2.2 uses image 000), the anomaly map on one colour scale and the mask
           outline; image score against the frozen threshold of configuration C (34.73)
  hinh3_3  image scores of the enrolled test images (136 OK, 21 NG) of the nested evaluation against the frozen q95
           and q90 of each round; black-and-white legible (marker shape, line style)

Usage: .venv/Scripts/python.exe -X utf8 scripts/thesis_figures_ch3.py --out-dir runs/thesis_figures_ch3
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
HK4 = Path(r"D:\CUONG\OneDrive - ptit.edu.vn\PTIT\HK4")
MVTEC = HK4 / "RESOURCES" / "MVTec AD" / "tile"
NESTED = ROOT / "runs" / "internal_cv_core" / "20261126-nested01"
TILE_RUN = ROOT / "runs" / "public_tile" / "20261124-clean-patchcore"
S10 = ROOT / "runs" / "internal_s10_review" / "20261205-s10-locked01"
MANIFEST = ROOT / "data" / "manifests" / "internal_v2"
THRESHOLD_C = 34.73  # paper Table 6.1 / Section 6.1, frozen on 46 OK calibration images
TYPES = [("good", "bình thường"), ("crack", "nứt"), ("glue_strip", "dải keo"), ("gray_stroke", "vệt xám"),
         ("oil", "vết dầu"), ("rough", "vùng nhám")]

plt.rcParams.update({"font.family": "Times New Roman", "font.size": 7, "axes.linewidth": 0.6})


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def counts() -> dict:
    core = read_csv(MANIFEST / "metadata_core.csv")
    s06 = read_csv(MANIFEST / "metadata_s06.csv")
    per = read_csv(NESTED / "per_image.csv")

    def tally(rows, label_key="label", sample_key="sample_id"):
        ok = sum(r[label_key] == "OK" for r in rows)
        return {"ok": ok, "ng": len(rows) - ok, "specimens": len({r[sample_key] for r in rows})}

    enrolled = [r for r in per if r["enrolled"] == "True"]
    other = [r for r in per if r["enrolled"] != "True"]
    out = {"core": tally(core), "s06": tally(s06), "enrolled": tally(enrolled), "not_enrolled": tally(other)}
    out["all"] = {k: out["core"][k] + out["s06"][k] for k in ("ok", "ng", "specimens")}
    ng_specimens = {r["sample_id"] for r in enrolled if r["label"] == "NG"}
    out["enrolled"]["specimens_with_ng"] = len(ng_specimens)
    q95 = [(r["label"], int(r["alert"])) for r in enrolled]
    out["enrolled"]["q95_tp_fp"] = [sum(l == "NG" and a for l, a in q95), sum(l == "OK" and a for l, a in q95)]
    expect = {"all": (191, 61, 37), "core": (177, 40, 31), "s06": (14, 21, 6), "enrolled": (136, 21, 20),
              "not_enrolled": (41, 19, 11)}
    for key, (ok, ng, spec) in expect.items():
        got = (out[key]["ok"], out[key]["ng"], out[key]["specimens"])
        assert got == (ok, ng, spec), (key, got)
    assert out["enrolled"]["specimens_with_ng"] == 11 and out["enrolled"]["q95_tp_fp"] == [8, 9], out["enrolled"]
    return out


def box(ax, x, y, w, h, title, lines, dashed=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.6", facecolor="white",
                                edgecolor="black", lw=0.7, linestyle=(0, (3, 2)) if dashed else "solid"))
    ax.text(x + w / 2, y + h - 1.5, title, ha="center", va="top", fontsize=6.6, fontweight="bold")
    ax.text(x + w / 2, y + h - 5.4, "\n".join(lines), ha="center", va="top", fontsize=6.0, linespacing=1.3)


def arrow(ax, x0, y0, x1, y1, style="-|>"):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle=style, mutation_scale=7, lw=0.7, color="black",
                                 shrinkA=0, shrinkB=0))


def figure_3_1(path: Path, c: dict) -> None:
    fig, ax = plt.subplots(figsize=(140 / 25.4, 58 / 25.4))
    ax.set_xlim(0, 140)
    ax.set_ylim(0, 58)
    ax.axis("off")
    a, m, s6 = c["all"], c["core"], c["s06"]
    e, o = c["enrolled"], c["not_enrolled"]
    box(ax, 0, 20, 29, 17, "Ảnh tự thu", [f"{a['ok'] + a['ng']} ảnh: {a['ok']} OK, {a['ng']} NG",
                                          f"{a['specimens']} vật mẫu", "S04–S09"])
    box(ax, 37, 36, 32, 17, "Dữ liệu chính", [f"{m['ok'] + m['ng']} ảnh: {m['ok']} OK, {m['ng']} NG",
                                              f"{m['specimens']} vật mẫu", "S04, S05, S07–S09"])
    box(ax, 37, 9, 32, 17, "Nhánh S06", [f"{s6['ok'] + s6['ng']} ảnh: {s6['ok']} OK, {s6['ng']} NG",
                                         f"{s6['specimens']} vật mẫu", "phơi sáng tự động"])
    box(ax, 77, 41, 38, 15, "Nhóm màu đã đăng ký", [f"{e['ok'] + e['ng']} ảnh: {e['ok']} OK, {e['ng']} NG",
                                                    f"{e['specimens']} vật mẫu, {e['specimens_with_ng']} có ảnh NG"])
    box(ax, 77, 22, 38, 15, "Nhóm màu chưa đăng ký", [f"{o['ok'] + o['ng']} ảnh: {o['ok']} OK, {o['ng']} NG",
                                                      f"{o['specimens']} vật mẫu"])
    box(ax, 77, 3, 38, 15, "Phiên mới S10", ["26 ảnh: 23 OK, 3 NG", "9 vật mẫu mới"], dashed=True)
    arrow(ax, 29, 31, 37, 44)
    arrow(ax, 29, 26, 37, 17)
    arrow(ax, 69, 47, 77, 48.5)
    arrow(ax, 69, 41, 77, 29.5)
    notes = [(48.5, "Kết quả chính,\nnăm lượt"), (29.5, "Báo cáo riêng,\nchuyển người\nkiểm tra"),
             (10.5, "Chấm một lần,\ncấu hình lượt 0\nđã khóa")]
    for y, text in notes:
        arrow(ax, 115, y, 119, y)
        ax.text(120, y, text, ha="left", va="center", fontsize=6.0, linespacing=1.2)
    ax.text(53, 5.5, "Đánh giá riêng, mô hình và\nngưỡng đã khóa của từng lượt", ha="center", va="top",
            fontsize=5.8, linespacing=1.2)
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def figure_3_2(path: Path) -> list[dict]:
    z = np.load(TILE_RUN / "raw_anomaly_maps.npz")
    rows = {r["record_id"]: r for r in read_csv(TILE_RUN / "raw_image_scores.csv")}
    index = {rows[rid]["image_relative_path"]: k for k, rid in enumerate(z["record_ids"])}
    maps, masks = z["anomaly_maps"], z["gt_masks"]
    picks = []
    for code, name in TYPES:
        rel = f"test/{code}/001.png"
        k = index[rel]
        rid = z["record_ids"][k]
        picks.append({"image": rel, "name": name, "k": k, "score": float(rows[rid]["raw_image_score"]),
                      "label": rows[rid]["label"], "sha256": rows[rid]["image_sha256"]})
        assert sha(MVTEC / rel) == rows[rid]["image_sha256"], rel
    vmax = float(max(maps[p["k"]].max() for p in picks))
    vmin = float(min(maps[p["k"]].min() for p in picks))
    fig, axes = plt.subplots(2, 6, figsize=(150 / 25.4, 56 / 25.4), gridspec_kw={"hspace": 0.08, "wspace": 0.05})
    for j, p in enumerate(picks):
        img = Image.open(MVTEC / p["image"]).convert("RGB").resize((256, 256), Image.Resampling.BILINEAR)
        amap = np.asarray(maps[p["k"]]).squeeze()
        mask = np.asarray(masks[p["k"]]).squeeze() > 0
        axes[0, j].imshow(img)
        im = axes[1, j].imshow(amap, cmap="inferno", vmin=vmin, vmax=vmax)
        for ax in axes[:, j]:
            if mask.any():
                ax.contour(mask, levels=[0.5], colors="white", linewidths=0.6)
            ax.set_xticks([])
            ax.set_yticks([])
        sign = ">" if p["score"] > THRESHOLD_C else "≤"
        axes[0, j].set_title(f"({chr(97 + j)}) {p['name']}", fontsize=7, pad=2)
        axes[1, j].set_xlabel(f"điểm {p['score']:.1f} {sign} {THRESHOLD_C}".replace(".", ","), fontsize=6.4,
                              labelpad=2)
    cax = fig.add_axes([0.915, 0.13, 0.010, 0.33])
    cb = fig.colorbar(im, cax=cax)
    cb.ax.tick_params(labelsize=5.5, width=0.4, length=2)
    cb.outline.set_linewidth(0.4)
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    for p in picks:
        p.pop("k")
    return picks


def figure_3_3(path: Path) -> dict:
    per = [r for r in read_csv(NESTED / "per_image.csv") if r["enrolled"] == "True"]
    rng = np.random.default_rng(42)
    fig, ax = plt.subplots(figsize=(150 / 25.4, 58 / 25.4))
    summary = {}
    for r in range(5):
        rows = [x for x in per if int(x["run"]) == r]
        q95 = {round(float(x["threshold"]), 6) for x in rows}
        q90 = {round(float(x["threshold_q2"]), 6) for x in rows}
        assert len(q95) == 1 and len(q90) == 1, (r, q95, q90)
        q95, q90 = q95.pop(), q90.pop()
        ok = [float(x["score"]) for x in rows if x["label"] == "OK"]
        ng = [float(x["score"]) for x in rows if x["label"] == "NG"]
        x0 = r * 1.0
        ax.scatter(x0 - 0.16 + rng.uniform(-0.11, 0.11, len(ok)), ok, s=7, facecolors="white", edgecolors="black",
                   linewidths=0.5, zorder=3, label="Ảnh OK" if r == 0 else None)
        ax.scatter(x0 + 0.16 + rng.uniform(-0.07, 0.07, len(ng)), ng, s=13, marker="^", color="black", zorder=3,
                   label="Ảnh NG" if r == 0 else None)
        ax.hlines(q95, x0 - 0.38, x0 + 0.38, colors="black", linestyles="solid", lw=0.9,
                  label="q95 của lượt" if r == 0 else None)
        ax.hlines(q90, x0 - 0.38, x0 + 0.38, colors="black", linestyles=(0, (2.5, 1.5)), lw=0.8,
                  label="q90 của lượt" if r == 0 else None)
        fp = sum(s > q95 for s in ok)
        tp = sum(s > q95 for s in ng)
        summary[r] = {"q95": q95, "q90": q90, "ok": len(ok), "ng": len(ng), "fp_q95": fp, "tp_q95": tp}
    assert sum(v["tp_q95"] for v in summary.values()) == 8 and sum(v["fp_q95"] for v in summary.values()) == 9
    ax.set_xticks(range(5), [f"Lượt {r}\n{v['fp_q95']}/{v['ok']} OK bị cảnh báo\n{v['tp_q95']}/{v['ng']} NG phát hiện"
                             for r, v in summary.items()], linespacing=1.25)
    ax.set_xlim(-0.55, 4.55)
    ax.set_ylim(20, max(float(x["score"]) for x in per) + 4)
    ax.set_ylabel("Điểm mức ảnh")
    ax.tick_params(labelsize=6.6, width=0.5, length=2.5)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(loc="upper left", fontsize=6.2, frameon=False, ncol=4, handletextpad=0.4, columnspacing=1.2)
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    out = args.out_dir if args.out_dir.is_absolute() else ROOT / args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    c = counts()
    figure_3_1(out / "hinh3_1_luong_du_lieu.png", c)
    mvtec = figure_3_2(out / "hinh3_2_mvtec_ban_do.png")
    rounds = figure_3_3(out / "hinh3_3_diem_theo_luot.png")
    inputs = [MANIFEST / "metadata_core.csv", MANIFEST / "metadata_s06.csv", NESTED / "per_image.csv",
              TILE_RUN / "raw_anomaly_maps.npz", TILE_RUN / "raw_image_scores.csv", Path(__file__)]
    summary = {"protocol": "D-248", "inputs_sha256": {str(p.relative_to(ROOT)): sha(p) for p in inputs},
               "counts": c, "hinh3_2": mvtec, "hinh3_3": rounds}
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({"counts": c, "rounds": rounds}, ensure_ascii=False))
    print("written to", out)


if __name__ == "__main__":
    main()
