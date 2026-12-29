"""Figures of thesis Chapter 2 (đề án tốt nghiệp, outline v0.3, D-246). Diagrams and image grids only; no model is run.

  hinh2_1  inspection workflow: the paper figure 3.1 with the word "đề xuất" removed (committee comment 3); same drawing
  hinh2_2  MVTec AD tile: one normal test image and the first test image (sorted file name) of each of the five defect
           types, with the ground-truth masks underneath; source must be cited in the caption
  hinh2_4  ROI samples of the in-house surface: the T5 candidate (D-241) with tile (b) replaced. Rule for (b), fixed in
           D-247: first OK image by image_id of the same colour group (xanh lá mờ, enrolled) whose ROI shows only the
           flat surface. 195450 and 195514 (M25) show the specimen edge and objects beside it, so (b) is 195645 (M26).
           Local output only; the researcher checks it before it is copied to the thesis folder (task V2).
  hinh2_5  roles of the five specimen-wise parts in the five rounds (Section 3.4 of the paper); black-and-white legible

Usage: .venv/Scripts/python.exe -X utf8 scripts/thesis_figures_ch2.py --out-dir runs/thesis_figures_ch2
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.axes  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from PIL import Image, ImageDraw, ImageFilter, ImageFont  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import make_schematic_figures as schem  # noqa: E402

HK4 = Path(r"D:\CUONG\OneDrive - ptit.edu.vn\PTIT\HK4")
MVTEC = HK4 / "RESOURCES" / "MVTec AD" / "tile"
ROI = [0, 0, 3000, 1957]
TYPES_MVTEC = [("crack", "nứt"), ("glue_strip", "dải keo"), ("gray_stroke", "vệt xám"), ("oil", "vết dầu"),
               ("rough", "vùng nhám")]


def figure_2_1(path: Path) -> None:
    """Paper figure 3.1 without "đề xuất": the texts are swapped while the paper function draws."""
    swap = {"Vận hành (đề xuất)": "Vận hành",
            "Sơ đồ là quy trình đề xuất; quy trình chất lượng tại xưởng chưa được khảo sát.":
            "Quy trình chất lượng tại xưởng chưa được khảo sát."}
    original = matplotlib.axes.Axes.text

    def text(self, x, y, s, *args, **kwargs):
        for old, new in swap.items():
            s = s.replace(old, new)
        return original(self, x, y, s, *args, **kwargs)

    matplotlib.axes.Axes.text = text
    try:
        schem.figure1(path)
    finally:
        matplotlib.axes.Axes.text = original


def figure_2_2(path: Path) -> list[str]:
    tile, gap, label_h = 300, 10, 40
    font = ImageFont.truetype(r"C:\Windows\Fonts\arial.ttf", 22)
    picks = [("good", "bình thường", sorted((MVTEC / "test" / "good").glob("*.png"))[0], None)]
    for code, name in TYPES_MVTEC:
        img = sorted((MVTEC / "test" / code).glob("*.png"))[0]
        picks.append((code, name, img, MVTEC / "ground_truth" / code / f"{img.stem}_mask.png"))
    cols = len(picks)
    canvas = Image.new("RGB", (cols * tile + (cols - 1) * gap, 2 * tile + gap + label_h), "white")
    draw = ImageDraw.Draw(canvas)
    used = []
    for k, (code, name, img, mask) in enumerate(picks):
        x = k * (tile + gap)
        canvas.paste(Image.open(img).convert("RGB").resize((tile, tile), Image.Resampling.LANCZOS), (x, 0))
        m = (Image.open(mask).convert("L").resize((tile, tile), Image.Resampling.NEAREST) if mask
             else Image.new("L", (tile, tile), 0))
        canvas.paste(m.convert("RGB"), (x, tile + gap))
        draw.rectangle([x, tile + gap, x + tile - 1, 2 * tile + gap - 1], outline=(150, 150, 150))
        text = f"({chr(97 + k)}) {name}"
        w = draw.textlength(text, font=font)
        draw.text((x + (tile - w) / 2, 2 * tile + gap + 8), text, fill="black", font=font)
        used.append(str(img.relative_to(MVTEC)))
    canvas.save(path, dpi=(300, 300))
    return used


def figure_2_4(path: Path) -> list[dict[str, str]]:
    from run_internal_experiment import load_mask, load_view

    def read(p: Path) -> list[dict[str, str]]:
        with p.open(encoding="utf-8", newline="") as fh:
            return list(csv.DictReader(fh))

    picks = read(ROOT / "runs" / "thesis_prep_20261208" / "hinh_roi_mau_ung_vien.csv")
    assert picks[1]["image_id"] == "S07-20261023_195450", picks[1]
    picks[1] = dict(picks[1], image_id="S07-20261023_195645")
    meta = {r["image_id"]: r for r in read(ROOT / "data" / "manifests" / "internal_v2" / "metadata.csv")}
    nested = {r["image_id"]: r for r in read(ROOT / "runs" / "internal_cv_core" / "20261126-nested01" / "per_image.csv")}
    new = nested[picks[1]["image_id"]]
    assert (new["label"], new["colour"], new["enrolled"]) == ("OK", "xanh_la_mo", "True"), new
    tile, gap, label_h = (900, 587), 12, 56
    font = ImageFont.truetype(r"C:\Windows\Fonts\arial.ttf", 34)
    colour_vi = {"bac_mo": "bạc mờ", "xanh_la_mo": "xanh lá mờ"}
    type_vi = {"xuoc": "vết xước", "vet_ban_dom": "vết bẩn hoặc đốm", "viet_ve": "vết viết vẽ",
               "nhieu_loai": "nhiều lỗi"}
    canvas = Image.new("RGB", (3 * tile[0] + 2 * gap, 2 * (tile[1] + label_h) + gap), "white")
    draw = ImageDraw.Draw(canvas)
    for k, p in enumerate(picks):
        m = meta[p["image_id"]]
        view = load_view(Path(m["image_path"]), "roi", ROI).resize(tile, Image.Resampling.LANCZOS)
        if p["kind"] == "NG":
            mask = load_mask(HK4 / m["annotation_path"], "roi", ROI, (tile[1], tile[0]))
            mk = Image.fromarray(mask * 255)
            edge = np.asarray(mk.filter(ImageFilter.MaxFilter(7))) > 0
            edge &= ~(np.asarray(mk.filter(ImageFilter.MinFilter(7))) > 0)
            arr = np.asarray(view).copy()
            arr[edge] = (230, 20, 20)
            view = Image.fromarray(arr)
        r, c = divmod(k, 3)
        x, y = c * (tile[0] + gap), r * (tile[1] + label_h + gap)
        canvas.paste(view, (x, y))
        text = (f"({chr(97 + k)}) OK, nhóm màu {colour_vi[p['colour']]}" if p["kind"] == "OK"
                else f"({chr(97 + k)}) NG, {type_vi[p['defect_type']]}")
        w = draw.textlength(text, font=font)
        draw.text((x + (tile[0] - w) / 2, y + tile[1] + 10), text, fill="black", font=font)
    canvas.save(path, "JPEG", quality=90, optimize=True)  # no EXIF is written
    return [{k: p[k] for k in ("image_id", "kind", "colour", "defect_type")} for p in picks]


def figure_2_5(path: Path) -> None:
    parts = [("36 OK, 5 NG", 5), ("35 OK, 10 NG", 6), ("35 OK, 9 NG", 6), ("35 OK, 11 NG", 7), ("36 OK, 5 NG", 7)]
    fig, ax = plt.subplots(figsize=(120 / 25.4, 52 / 25.4))
    ax.set_xlim(0, 6)
    ax.set_ylim(-0.75, 6.75)
    ax.axis("off")
    style = {"test": ("#3a3a3a", "white", "Kiểm tra"), "cal": ("#c8c8c8", "black", "Hiệu chuẩn"),
             "model": ("white", "black", "Xây dựng\nmô hình")}
    for j, (count, n_spec) in enumerate(parts):
        ax.text(1.5 + j, 6.4, f"Phần {j}", ha="center", va="center", fontsize=6.8, fontweight="bold")
        ax.text(1.5 + j, 5.85, count, ha="center", va="center", fontsize=6.0)
        ax.text(1.5 + j, 5.38, f"{n_spec} vật mẫu", ha="center", va="center", fontsize=6.0)
    for r in range(5):
        y = 4.0 - r
        ax.text(0.5, y + 0.5, f"Lượt {r}", ha="center", va="center", fontsize=6.8, fontweight="bold")
        for j in range(5):
            role = "test" if j == r else "cal" if j == (r + 1) % 5 else "model"
            face, ink, label = style[role]
            ax.add_patch(Rectangle((1 + j + 0.04, y + 0.05), 0.92, 0.90, facecolor=face, edgecolor="black", lw=0.6))
            ax.text(1.5 + j, y + 0.5, label, ha="center", va="center", fontsize=6.2, color=ink, linespacing=0.95)
    ax.text(3.5, -0.4, "Ảnh NG thuộc nhóm màu đã đăng ký của bốn phần ngoài phần kiểm tra chỉ dùng để chọn cấu hình.",
            ha="center", va="center", fontsize=6.0)
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    out = args.out_dir if args.out_dir.is_absolute() else ROOT / args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    figure_2_1(out / "hinh2_1_quy_trinh_kiem_tra.png")
    mvtec = figure_2_2(out / "hinh2_2_mvtec_tile.png")
    roi = figure_2_4(out / "hinh2_4_anh_roi_mau.jpg")
    figure_2_5(out / "hinh2_5_vai_tro_nam_phan.png")
    (out / "summary.json").write_text(json.dumps({"hinh2_2": mvtec, "hinh2_4": roi}, ensure_ascii=False, indent=1),
                                      encoding="utf-8")
    print("written to", out)


if __name__ == "__main__":
    main()
