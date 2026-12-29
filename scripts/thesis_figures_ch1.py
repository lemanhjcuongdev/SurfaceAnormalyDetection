"""Figures of thesis Chapter 1 (đề án tốt nghiệp, outline v0.3, D-246; drawn in D-251). Diagrams only; no model is run.

  hinh1_1  from the ROI image to the feature grid of WideResNet50-2. The photo is tile (a) of hinh2_4 (an OK ROI tile
           already in the thesis figures), cut out unchanged; grid sizes and channel counts are the ones printed by
           timm 1.0.30 for a 336 x 512 input (READING_NOTES, 13/12/2026)
  hinh1_2  principle of PatchCore after Roth et al. 2022 (Sections 3.1-3.3): memory bank, greedy coreset, nearest-
           neighbour distance. The point clouds and the score grid are synthetic illustrations (seed 42)
  hinh1_3  score distributions of OK and NG images, threshold t and the four outcomes. Synthetic normal curves; the
           caption says the figure is an illustration

Every figure is drawn at its print size (figsize in mm), Times New Roman, at least 7 pt, black and grey only.

Usage: .venv/Scripts/python.exe -X utf8 scripts/thesis_figures_ch1.py --out-dir runs/thesis_figures_ch1
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyArrowPatch, Rectangle  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
HK4 = Path(r"D:\CUONG\OneDrive - ptit.edu.vn\PTIT\HK4")
ROI_TILES = HK4 / "DE_AN" / "figures" / "hinh2_4_anh_roi_mau.jpg"
MM = 1 / 25.4
plt.rcParams.update({"font.family": "Times New Roman", "font.size": 7.5, "mathtext.fontset": "stix"})
BODY, TITLE = 7.5, 8.0


def canvas(w_mm: float, h_mm: float):
    fig = plt.figure(figsize=(w_mm * MM, h_mm * MM))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, w_mm)
    ax.set_ylim(0, h_mm)
    ax.set_aspect("equal")
    ax.axis("off")
    return fig, ax


def box(ax, x, y, w, h, text, face="white", ls="-", size=BODY):
    ax.add_patch(Rectangle((x, y), w, h, facecolor=face, edgecolor="black", lw=0.6, ls=ls))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, linespacing=1.15)


def arrow(ax, a, b, ls="-"):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=6, lw=0.6, color="black", ls=ls,
                                 shrinkA=0, shrinkB=0))


def slab(ax, x, y, w, h, n=4, d=1.1, face="white", ls="-"):
    """A feature map drawn as n stacked sheets (channels), front sheet at (x, y)."""
    for k in range(n - 1, -1, -1):
        ax.add_patch(Rectangle((x + k * d, y + k * d * 0.6), w, h, facecolor=face, edgecolor="black", lw=0.5,
                               ls=ls))


def save(fig, path: Path) -> None:
    fig.savefig(path, dpi=300, facecolor="white")
    plt.close(fig)


def figure_1_1(path: Path) -> dict:
    W, H = 150, 55
    fig, ax = canvas(W, H)
    tiles = Image.open(ROI_TILES)
    assert tiles.size == (2724, 1298), tiles.size  # 3 x 900 + 2 x 12 wide; 2 x (587 + 56) + 12 high
    photo = np.asarray(tiles.crop((0, 0, 900, 587)))
    x0, w = 2.0, 44.0
    h = w * 587 / 900
    y0 = 15.0
    ax.text(x0, 50.5, "(a) Ảnh vào (ROI)", fontsize=TITLE, fontweight="bold", va="center")
    ax.imshow(photo, extent=(x0, x0 + w, y0, y0 + h), zorder=1)
    for j in range(1, 64):
        ax.plot([x0 + w * j / 64] * 2, [y0, y0 + h], color="white", lw=0.12, alpha=0.7, zorder=2)
    for i in range(1, 42):
        ax.plot([x0, x0 + w], [y0 + h * i / 42] * 2, color="white", lw=0.12, alpha=0.7, zorder=2)
    cw, ch = w / 64, h / 42
    cx, cy = x0 + 40 * cw, y0 + 24 * ch
    ax.add_patch(Rectangle((cx, cy), cw, ch, facecolor="none", edgecolor="black", lw=0.9, zorder=3))
    ax.add_patch(Rectangle((x0, y0), w, h, facecolor="none", edgecolor="black", lw=0.6, zorder=3))
    ax.text(x0 + w / 2, y0 - 2.2, "336 × 512 pixel, khoảng 7,5 × 4,9 cm;\nlưới trắng: 42 × 64 ô",
            ha="center", va="top", fontsize=BODY, linespacing=1.15)

    ax.text(52, 50.5, "(b) WideResNet50-2, trọng số giữ nguyên", fontsize=TITLE, fontweight="bold", va="center")
    ax.text(52, 46.0, "Xám: hai tầng PatchCore dùng; viền đứt: không dùng", fontsize=BODY, va="center")
    stages = [("layer1", "84 × 128", "256 kênh", 20, "white", "-"),
              ("layer2", "42 × 64", "512 kênh", 15, "#b8b8b8", "-"),
              ("layer3", "21 × 32", "1024 kênh", 10.5, "#b8b8b8", "-"),
              ("layer4", "11 × 16", "2048 kênh", 7, "white", "--")]
    xs = [54, 70, 85, 99]
    base = 27.0
    ends = []
    for (name, shape, chans, side, face, ls), x in zip(stages, xs):
        sw = side * 0.5
        slab(ax, x, base - side / 2, sw, side, face=face, ls=ls)
        ends.append(x + sw + 3 * 1.1)
        ax.text(x + sw / 2 + 1.6, base - 11.8, f"{name}\n{shape}\n{chans}", ha="center", va="top", fontsize=BODY,
                linespacing=1.15)
    arrow(ax, (x0 + w + 1.0, base), (xs[0] - 0.8, base))
    for e, b in zip(ends[:-1], xs[1:]):
        arrow(ax, (e + 0.3, base), (b - 0.6, base))

    ax.text(116, 50.5, "(c) Một vị trí của lưới", fontsize=TITLE, fontweight="bold", va="center")
    gx, gy, g = 117.0, 31.0, 3.6
    for i in range(3):
        for j in range(3):
            face = "#b8b8b8" if (i, j) == (1, 1) else "white"
            ax.add_patch(Rectangle((gx + j * g, gy + i * g), g, g, facecolor=face, edgecolor="black", lw=0.5))
    ax.annotate("", xy=(gx, gy - 1.2), xytext=(gx + g, gy - 1.2),
                arrowprops=dict(arrowstyle="<->", lw=0.5, shrinkA=0, shrinkB=0))
    ax.text(gx + g / 2, gy - 2.3, "≈ 1,2 mm", ha="center", va="top", fontsize=BODY)
    vx, vy, cell = 137.5, 21.0, 1.55
    for k in range(14):
        ax.add_patch(Rectangle((vx, vy + k * cell), 3.2, cell, facecolor="white", edgecolor="black", lw=0.4))
    ax.text(vx + 1.6, vy + 7 * cell + 0.1, "...", ha="center", va="center", fontsize=BODY, rotation=90)
    arrow(ax, (gx + 2 * g + 0.2, gy + 1.5 * g), (vx - 0.4, vy + 7 * cell))
    ax.text(vx + 1.6, vy - 1.0, "vectơ\n512 số", ha="center", va="top", fontsize=BODY, linespacing=1.1)
    arrow(ax, (xs[1] + 9.0, base + 9.2), (gx + 0.5, gy + 3 * g + 0.5), ls="--")
    save(fig, path)
    return {"photo": "hinh2_4 tile (a), crop 0,0,900,587", "grid": "42 x 64", "size_mm": [W, H]}


def greedy_coreset(points: np.ndarray, k: int, start: int = 0) -> list[int]:
    chosen = [start]
    dist = np.linalg.norm(points - points[start], axis=1)
    for _ in range(k - 1):
        nxt = int(np.argmax(dist))
        chosen.append(nxt)
        dist = np.minimum(dist, np.linalg.norm(points - points[nxt], axis=1))
    return chosen


def scatter_panel(ax, x, y, w, h, pts, size=1.4, color="#7a7a7a", lim=(-3.2, 3.2)):
    ax.add_patch(Rectangle((x, y), w, h, facecolor="white", edgecolor="black", lw=0.5))
    sx = x + (pts[:, 0] - lim[0]) / (lim[1] - lim[0]) * w
    sy = y + (pts[:, 1] - lim[0]) / (lim[1] - lim[0]) * h
    ax.scatter(sx, sy, s=size, color=color, linewidths=0, zorder=3)
    return lambda p: (x + (p[0] - lim[0]) / (lim[1] - lim[0]) * w, y + (p[1] - lim[0]) / (lim[1] - lim[0]) * h)


def figure_1_2(path: Path) -> dict:
    W, H = 150, 65
    fig, ax = canvas(W, H)
    rng = np.random.default_rng(42)
    centres = np.array([[-1.4, 1.0], [1.3, 1.2], [0.2, -1.4]])
    pts = np.concatenate([c + rng.normal(0, 0.55, (70, 2)) for c in centres])
    pts = np.clip(pts, -2.9, 2.9)
    core = greedy_coreset(pts, len(pts) // 10)
    ph, pw = 14.0, 24.0  # point-cloud panels
    xs_net, xs_feat, xs_bank, xs_last = (26, 22), (53, 26), 85, 122

    ax.text(2, 62.5, "(a) Dựng ngân hàng đặc trưng từ ảnh OK", fontsize=TITLE, fontweight="bold", va="center")
    ra = 50.0
    for k in range(3):
        ax.add_patch(Rectangle((3 + k * 1.3, ra - 5.5 + k * 1.3), 14, 9, facecolor="#e6e6e6", edgecolor="black",
                               lw=0.5))
    ax.text(11.6, ra - 7.0, "Ảnh OK\ndựng mô hình", ha="center", va="top", fontsize=BODY, linespacing=1.1)
    box(ax, xs_net[0], ra - 5, xs_net[1], 10, "WideResNet50-2\n(giữ nguyên)")
    box(ax, xs_feat[0], ra - 7, xs_feat[1], 14, "layer2 và layer3:\ntrung bình 3 × 3,\nnối thành vectơ\n1536 số")
    arrow(ax, (20.0, ra), (xs_net[0], ra))
    arrow(ax, (xs_net[0] + xs_net[1], ra), (xs_feat[0], ra))
    scatter_panel(ax, xs_bank, ra - ph / 2, pw, ph, pts)
    ax.text(xs_bank + pw / 2, ra - ph / 2 - 1.2, "Ngân hàng M: mọi vectơ\ncủa mọi ảnh OK (1.1)", ha="center",
            va="top", fontsize=BODY, linespacing=1.1)
    arrow(ax, (xs_feat[0] + xs_feat[1], ra), (xs_bank, ra))
    scatter_panel(ax, xs_last, ra - ph / 2, pw, ph, pts, size=0.9, color="#d0d0d0")
    scatter_panel(ax, xs_last, ra - ph / 2, pw, ph, pts[core], size=4.0, color="black")
    ax.add_patch(Rectangle((xs_last, ra - ph / 2), pw, ph, facecolor="none", edgecolor="black", lw=0.5, zorder=4))
    ax.text(xs_last + pw / 2, ra - ph / 2 - 1.2, "Ngân hàng rút gọn\n(đen: vectơ được giữ)", ha="center", va="top",
            fontsize=BODY, linespacing=1.1)
    arrow(ax, (xs_bank + pw, ra), (xs_last, ra))
    ax.text((xs_bank + pw + xs_last) / 2, ra + 1.0, "coreset\n10%", ha="center", va="bottom", fontsize=BODY,
            linespacing=1.1)

    ax.text(2, 31.0, "(b) Chấm điểm một ảnh", fontsize=TITLE, fontweight="bold", va="center")
    rb = 19.0
    ax.add_patch(Rectangle((4.3, rb - 4.5), 14, 9, facecolor="#e6e6e6", edgecolor="black", lw=0.5))
    ax.text(11.3, rb - 5.7, "Ảnh kiểm tra", ha="center", va="top", fontsize=BODY)
    box(ax, xs_net[0], rb - 5, xs_net[1], 10, "Cùng mạng và\ncách lấy đặc trưng")
    box(ax, xs_feat[0], rb - 5, xs_feat[1], 10, "42 × 64 vectơ m,\nmỗi vị trí một vectơ")
    arrow(ax, (18.3, rb), (xs_net[0], rb))
    arrow(ax, (xs_net[0] + xs_net[1], rb), (xs_feat[0], rb))
    to_b = scatter_panel(ax, xs_bank, rb - ph / 2, pw, ph, pts[core], size=4.0, color="black")
    normal, odd = np.array([-1.0, 0.7]), np.array([2.4, -2.3])
    for p, ls in ((normal, "-"), (odd, "--")):
        near = pts[core][np.argmin(np.linalg.norm(pts[core] - p, axis=1))]
        a, b = to_b(p), to_b(near)
        ax.plot([a[0], b[0]], [a[1], b[1]], color="black", lw=0.6, ls=ls, zorder=4)
        ax.scatter([a[0]], [a[1]], s=9, marker="x", color="black", linewidths=0.7, zorder=5)
    ax.text(xs_bank + pw / 2, rb - ph / 2 - 1.2, "x: vectơ m; đoạn thẳng:\nkhoảng cách tới láng\ngiềng gần nhất",
            ha="center", va="top", fontsize=BODY, linespacing=1.1)
    arrow(ax, (xs_feat[0] + xs_feat[1], rb), (xs_bank, rb))
    gx, gy, gw, gh = xs_last, rb - ph / 2, pw, pw * 42 / 64
    gy = rb - gh / 2
    yy, xx = np.mgrid[0:42, 0:64]
    score = 0.25 + 0.12 * rng.random((42, 64)) + 0.75 * np.exp(-(((yy - 14) / 4.0) ** 2 + ((xx - 44) / 5.0) ** 2))
    ax.imshow(score, cmap="Greys", vmin=0, vmax=1.1, extent=(gx, gx + gw, gy, gy + gh), origin="lower", zorder=2)
    ax.add_patch(Rectangle((gx, gy), gw, gh, facecolor="none", edgecolor="black", lw=0.5, zorder=4))
    ax.text(gx + gw / 2, rb - ph / 2 - 1.2, "Lưới điểm 42 × 64;\ns* là ô lớn nhất (1.2)", ha="center", va="top",
            fontsize=BODY, linespacing=1.1)
    arrow(ax, (xs_bank + pw, rb), (xs_last, rb))
    save(fig, path)
    return {"points": int(len(pts)), "coreset": len(core), "seed": 42, "size_mm": [W, H]}


def figure_1_3(path: Path) -> dict:
    W, H = 130, 58
    fig = plt.figure(figsize=(W * MM, H * MM))
    ax = fig.add_axes([0.03, 0.13, 0.94, 0.84])
    x = np.linspace(0, 10, 801)

    def bell(mu, sd, area):
        return area * np.exp(-0.5 * ((x - mu) / sd) ** 2) / (sd * np.sqrt(2 * np.pi))

    params = {"ok": (3.5, 1.0, 1.0), "ng": (6.8, 1.1, 0.35), "t": 5.0}
    ok, ng, t = bell(*params["ok"]), bell(*params["ng"]), params["t"]
    left, right = x <= t, x >= t
    ax.fill_between(x[left], ok[left], color="#e3e3e3", lw=0)  # TN
    ax.fill_between(x[right], ng[right], color="#9a9a9a", lw=0)  # TP
    ax.fill_between(x[right], ok[right], facecolor="none", hatch="////", edgecolor="black", lw=0)  # FP
    ax.fill_between(x[left], ng[left], facecolor="none", hatch="\\\\\\\\", edgecolor="black", lw=0)  # FN
    ax.plot(x, ok, color="black", lw=0.8)
    ax.plot(x, ng, color="black", lw=0.8, ls="--")
    ax.plot([t, t], [0, 0.5], color="black", lw=1.0)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 0.62)
    ax.set_yticks([])
    ax.set_xticks([])
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_linewidth(0.6)
    ax.set_xlabel("Điểm bất thường s (tăng dần từ trái sang phải)", fontsize=BODY, labelpad=3)
    ax.text(t, 0.58, "ngưỡng t", ha="center", va="center", fontsize=BODY)
    ax.text(t - 0.15, 0.525, "cho qua ←", ha="right", va="center", fontsize=BODY)
    ax.text(t + 0.15, 0.525, "→ cảnh báo khi s > t", ha="left", va="center", fontsize=BODY)
    ax.text(1.5, 0.43, "Ảnh OK (đường liền)", ha="center", fontsize=BODY)
    ax.text(8.0, 0.12, "Ảnh NG (đường đứt)", ha="left", fontsize=BODY)
    ax.annotate("TN: ảnh OK được cho qua", xy=(3.2, 0.22), xytext=(0.15, 0.30), fontsize=BODY,
                arrowprops=dict(arrowstyle="-", lw=0.5, shrinkA=1, shrinkB=0))
    ax.annotate("FN: bỏ sót", xy=(4.75, 0.02), xytext=(0.15, 0.10), fontsize=BODY,
                arrowprops=dict(arrowstyle="-", lw=0.5, shrinkA=1, shrinkB=0))
    ax.annotate("FP: cảnh báo giả", xy=(5.35, 0.07), xytext=(5.9, 0.36), fontsize=BODY,
                arrowprops=dict(arrowstyle="-", lw=0.5, shrinkA=1, shrinkB=0))
    ax.annotate("TP: ảnh NG bị cảnh báo", xy=(7.3, 0.08), xytext=(7.5, 0.28), fontsize=BODY,
                arrowprops=dict(arrowstyle="-", lw=0.5, shrinkA=1, shrinkB=0))
    fig.savefig(path, dpi=300, facecolor="white")
    plt.close(fig)
    return {"ok": list(params["ok"]), "ng": list(params["ng"]), "t": t, "size_mm": [W, H], "synthetic": True}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    out = args.out_dir if args.out_dir.is_absolute() else ROOT / args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    summary = {
        "hinh1_1_luoi_dac_trung.png": figure_1_1(out / "hinh1_1_luoi_dac_trung.png"),
        "hinh1_2_patchcore.png": figure_1_2(out / "hinh1_2_patchcore.png"),
        "hinh1_3_phan_bo_diem.png": figure_1_3(out / "hinh1_3_phan_bo_diem.png"),
    }
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
