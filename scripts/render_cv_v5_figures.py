"""Render the two manuscript figures for protocol v5 (D-167): localization examples and failure cases.

Fixed selection rules, locked before running (D-167): no image is picked by looking at how it renders.
Data: ROI views and masks as scored (EXIF rotation, ROI-v0.1 crop, 336 x 512); 42 x 64 patch grids from the
v4 run (same folds, zero deviation from the exploration R512 models, D-157); v5 scores, thresholds and
alerts from the v5 run (D-159). No model is rebuilt and no threshold is re-chosen.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for extra in (ROOT / "src", ROOT / "scripts"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

import numpy as np
import yaml

# Defect types confirmed in the 15/11 (D-163) and 06/12 (D-234) reviews for images
# that have no mask and therefore no defect_type in the localization table.
REVIEWED_TYPES = {
    "S04-G007": "xuoc", "S04-G015": "vet_ban_dom", "S04-G023": "vet_ban_dom", "S04-G025": "xuoc",
    "S04-G031": "vet_ban_dom", "S04-G036": "vet_ban_dom", "S06-20261016_191748": "vet_ban_dom",
    "S06-20261016_192525": "vet_ban_dom", "S06-20261016_192649": "vet_ban_dom",
    "S07-20261023_195847": "xuoc", "S07-20261023_200233": "xuoc", "S07-20261023_200410": "xuoc",
    "S09-20261030_194657": "vet_ban_dom",
    "S05-R003": "xuoc", "S05-R004": "xuoc", "S05-R008": "khong_thay_loi",
}
TYPE_LABELS = {"xuoc": "vết xước", "vet_ban_dom": "vết bẩn/đốm", "nhieu_loai": "nhiều loại lỗi",
               "viet_ve": "vết viết vẽ", "chua_ghi": "chưa ghi loại", "khong_thay_loi": "không thấy lỗi"}
PANEL = (400, 262)  # width x height per panel, keeps the 512:336 aspect
LABEL_W = 250
GAP = 8


# --------------------------------------------------------------------------- pure helpers (unit tested)
def median_pick(pairs):
    """Median element of [(value, id), ...]: lower median for even counts, id breaks ties."""
    ordered = sorted(pairs, key=lambda p: (p[0], p[1]))
    return ordered[(len(ordered) - 1) // 2][1]


def median_by_group(records):
    """records: [(group, value, id)] -> {group: id at the group's median value}."""
    groups: dict[str, list] = {}
    for group, value, image_id in records:
        groups.setdefault(group, []).append((value, image_id))
    return {g: median_pick(pairs) for g, pairs in groups.items()}


def select_failure_cases(records, n_low=2, n_near=2, n_fp=2):
    """records: [{image_id, label, alert, score, threshold}] (enrolled, q95).

    Returns [(reason, image_id)]: missed NG with the lowest score/threshold ratio, then the remaining missed
    NG closest to the threshold (ratio nearest 1), then false-alarm OK with the highest ratio.
    """
    ratio = {r["image_id"]: float(r["score"]) / float(r["threshold"]) for r in records}
    missed = sorted((r["image_id"] for r in records if r["label"] == "NG" and not int(r["alert"])),
                    key=lambda i: (ratio[i], i))
    low = missed[:n_low]
    rest = [i for i in missed if i not in low]
    near = sorted(rest, key=lambda i: (abs(1.0 - ratio[i]), i))[:n_near]
    fps = sorted((r["image_id"] for r in records if r["label"] == "OK" and int(r["alert"])),
                 key=lambda i: (-ratio[i], i))[:n_fp]
    return ([("NG bỏ sót, điểm thấp nhất so với ngưỡng", i) for i in low]
            + [("NG bỏ sót, sát ngưỡng nhất", i) for i in near]
            + [("OK cảnh báo giả, tỷ số điểm trên ngưỡng cao nhất", i) for i in fps])


# --------------------------------------------------------------------------- drawing
def font(size):
    from PIL import ImageFont

    try:
        return ImageFont.truetype("C:/Windows/Fonts/arial.ttf", size)
    except OSError:  # pragma: no cover - font is present on this machine
        return ImageFont.load_default()


def grid_overlay(image, grid, lo, hi):
    """ROI view blended with the upsampled patch grid; hottest cell outlined in white."""
    from matplotlib import colormaps
    from PIL import Image, ImageDraw

    norm = np.clip((np.asarray(grid, dtype=np.float64) - lo) / max(hi - lo, 1e-9), 0.0, 1.0)
    rgba = (colormaps["jet"](norm) * 255).astype(np.uint8)
    rgba[..., 3] = 140
    heat = Image.fromarray(rgba, "RGBA").resize(PANEL, Image.Resampling.BILINEAR)
    out = Image.alpha_composite(image.convert("RGBA"), heat)
    r, c = np.unravel_index(int(np.argmax(grid)), grid.shape)
    cw, chh = PANEL[0] / grid.shape[1], PANEL[1] / grid.shape[0]
    ImageDraw.Draw(out).rectangle([c * cw - 2, r * chh - 2, (c + 1) * cw + 2, (r + 1) * chh + 2],
                                  outline=(255, 255, 255, 255), width=2)
    return out.convert("RGB")


def compose(rows, headers, out_path):
    """rows: [(label_lines, [PIL panel, ...])] -> one figure PNG."""
    from PIL import Image, ImageDraw

    ncol = len(headers)
    width = LABEL_W + ncol * (PANEL[0] + GAP) + GAP
    header_h = 34
    height = header_h + len(rows) * (PANEL[1] + GAP) + GAP
    canvas = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    f_head, f_label = font(17), font(15)
    for c, head in enumerate(headers):
        x = LABEL_W + c * (PANEL[0] + GAP) + PANEL[0] // 2
        draw.text((x, header_h // 2), head, fill=(0, 0, 0), font=f_head, anchor="mm")
    for r, (lines, panels) in enumerate(rows):
        y0 = header_h + r * (PANEL[1] + GAP)
        for k, line in enumerate(lines):
            draw.text((8, y0 + 10 + k * 20), line, fill=(0, 0, 0), font=f_label)
        for c, panel in enumerate(panels):
            canvas.paste(panel, (LABEL_W + c * (PANEL[0] + GAP), y0))
    canvas.save(out_path)
    return canvas.size


def compose_blocks(blocks, headers, out_path, per_row=2, label_lines=6):
    """blocks: [(label_lines, [PIL panel, ...])], laid out per_row blocks per row with the label above the panels."""
    from PIL import Image, ImageDraw

    npan = len(headers)
    block_w = npan * (PANEL[0] + GAP)
    label_h = label_lines * 20 + 10
    block_h = label_h + PANEL[1] + GAP
    header_h = 34
    nrow = -(-len(blocks) // per_row)
    canvas = Image.new("RGB", (GAP + per_row * (block_w + GAP), header_h + nrow * block_h + GAP), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    f_head, f_label = font(17), font(15)
    for b in range(per_row):
        for c, head in enumerate(headers):
            x = GAP + b * (block_w + GAP) + c * (PANEL[0] + GAP) + PANEL[0] // 2
            draw.text((x, header_h // 2), head, fill=(0, 0, 0), font=f_head, anchor="mm")
    for k, (lines, panels) in enumerate(blocks):
        x0 = GAP + (k % per_row) * (block_w + GAP)
        y0 = header_h + (k // per_row) * block_h
        for j, line in enumerate(lines):
            draw.text((x0 + 4, y0 + 6 + j * 20), line, fill=(0, 0, 0), font=f_label)
        for c, panel in enumerate(panels):
            canvas.paste(panel, (x0 + c * (PANEL[0] + GAP), y0 + label_h))
    canvas.save(out_path)
    return canvas.size


def mask_panel(mask):
    from PIL import Image

    arr = (np.asarray(mask) > 0).astype(np.uint8) * 255
    return Image.fromarray(arr, "L").convert("RGB").resize(PANEL, Image.Resampling.NEAREST)


def text_panel(text):
    from PIL import Image, ImageDraw

    panel = Image.new("RGB", PANEL, (0, 0, 0))
    ImageDraw.Draw(panel).text((PANEL[0] // 2, PANEL[1] // 2), text, fill=(255, 255, 255), font=font(16), anchor="mm")
    return panel


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v5-run", type=Path, default=ROOT / "runs/internal_cv_v5/20261114-run01")
    parser.add_argument("--v4-run", type=Path, default=ROOT / "runs/internal_cv_v4/20261114-run01")
    parser.add_argument("--grids-dir", type=Path, help="Directory with run*_test_grids_R512.npz (ids, grids); replaces --v4-run.")
    parser.add_argument("--localization", type=Path,
                        default=ROOT / "runs/internal_main_v2/20261107-localization01/localization_per_image.csv")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/internal_cv_v4.yaml")
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    from run_internal_experiment import load_mask, load_view, read_csv

    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    v3 = yaml.safe_load((ROOT / config["v3_config"]).read_text(encoding="utf-8"))
    base = yaml.safe_load((ROOT / v3["base_config"]).read_text(encoding="utf-8"))
    roi = base["variants"]["B"]["roi"]
    metadata = {r["image_id"]: r for r in read_csv(ROOT / v3["metadata"])}
    hk4 = Path(metadata[next(iter(metadata))]["image_path"]).parents[2]
    v5 = {r["image_id"]: r for r in read_csv(args.v5_run / "per_image.csv")}
    if args.grids_dir:
        grids = {}
        for path in sorted(args.grids_dir.glob("run*_test_grids_R512.npz")):
            z = np.load(path)
            grids.update({str(i): g for i, g in zip(z["ids"], z["grids"])})
    else:
        grids = np.load(args.v4_run / "patch_grids.npz")
    reg_types = {r["image_id"]: r["defect_type"] for r in read_csv(args.localization) if r["variant"] == "B"}

    def view(image_id):
        return load_view(Path(metadata[image_id]["image_path"]), "roi", roi).resize(PANEL)

    def label_lines(image_id, first=None):
        v, m = v5[image_id], metadata[image_id]
        kind = TYPE_LABELS[reg_types.get(image_id) or REVIEWED_TYPES.get(image_id, "chua_ghi")]
        lines = [] if first is None else [first]
        lines += [image_id, f"{v['session']} · {m['sample_id']} · {v['label']}", kind,
                  f"điểm {float(v['score']):.1f} / ngưỡng {float(v['threshold']):.1f}",
                  f"cảnh báo: {'có' if v['alert'] == '1' else 'không'}"]
        return lines

    args.out_dir.mkdir(parents=True, exist_ok=True)
    index = []

    # ------------------------------------------------------------------ figure 6.1: localization examples
    masked = [i for i, m in metadata.items() if m.get("annotation_path")]
    picks = median_by_group([(reg_types[i], float(v5[i]["score"]), i) for i in masked])
    order = ["xuoc", "vet_ban_dom", "nhieu_loai", "viet_ve"]
    ok_pool = [(float(r["score"]) - float(r["threshold"]), i) for i, r in v5.items()
               if r["label"] == "OK" and r["enrolled"] == "True"]
    ok_id = median_pick(ok_pool)
    chosen1 = [picks[t] for t in order] + [ok_id]
    lo = min(float(grids[i].min()) for i in chosen1)
    hi = max(float(v5[i]["threshold"]) for i in chosen1)
    rows = []
    for image_id in chosen1:
        img = view(image_id)
        if metadata[image_id].get("annotation_path"):
            mask = mask_panel(load_mask(hk4 / metadata[image_id]["annotation_path"], "roi", roi, (PANEL[1], PANEL[0])))
        else:
            mask = text_panel("ảnh OK, không có lỗi")
        rows.append((label_lines(image_id), [img, mask, grid_overlay(img, grids[image_id], lo, hi)]))
        index.append({"figure": "6.1", "image_id": image_id, "scale_lo": f"{lo:.2f}", "scale_hi": f"{hi:.2f}"})
    size1 = compose(rows, ["Ảnh (ROI)", "Mặt nạ lỗi", "Bản đồ lưới ô (336 × 512)"], args.out_dir / "hinh6_1_dinh_vi_v5.png")

    # ------------------------------------------------------------------ figure 6.2: failure cases
    enrolled = [{"image_id": i, "label": r["label"], "alert": r["alert"], "score": r["score"],
                 "threshold": r["threshold"]} for i, r in v5.items() if r["enrolled"] == "True"]
    cases = select_failure_cases(enrolled)
    lo2 = min(float(grids[i].min()) for _, i in cases)
    hi2 = max(float(v5[i]["threshold"]) for _, i in cases)
    rows2 = []
    for reason, image_id in cases:
        img = view(image_id)
        rows2.append((label_lines(image_id, first=reason), [img, grid_overlay(img, grids[image_id], lo2, hi2)]))
        index.append({"figure": "6.2", "image_id": image_id, "scale_lo": f"{lo2:.2f}", "scale_hi": f"{hi2:.2f}", "reason": reason})
    size2 = compose_blocks(rows2, ["Ảnh (ROI)", "Bản đồ lưới ô (336 × 512)"], args.out_dir / "hinh6_2_ca_loi_v5.png")

    with (args.out_dir / "index.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["figure", "image_id", "scale_lo", "scale_hi", "reason"])
        writer.writeheader()
        writer.writerows(index)
    print(f"hinh6_1 {size1}, hinh6_2 {size2} -> {args.out_dir}")
    for row in index:
        print(row["figure"], row["image_id"], row.get("reason", ""))


if __name__ == "__main__":
    main()
