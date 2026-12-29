"""Candidate figure of ROI sample images for the thesis (task T5, D-241); local file only, nothing is published.

Selection rule, fixed before looking at the images:
  OK:  for the two registered colour groups with the most images in the nested run (enrolled = True), the first OK
       image by sorted image_id.
  NG:  for each defect type in the order xuoc, vet_ban_dom, viet_ve, nhieu_loai, the first masked NG image by sorted
       image_id (defect type from the registry sheet Anh_NG, specimen and mask path from the frozen manifest).
Processing as the published blind-review set (build_label_audit_set.py): EXIF orientation, ROI [0, 0, 3000, 1957],
LANCZOS resize; the coarse hand-drawn mask is outlined in red; output JPEG has no EXIF.
"""
from __future__ import annotations

import csv
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from run_internal_experiment import load_mask, load_view  # noqa: E402
from thesis_prep_20261208 import registry_defect_types  # noqa: E402

ROI = [0, 0, 3000, 1957]
TILE = (900, 587)
OUT = ROOT / "runs" / "thesis_prep_20261208"
HK4 = Path(r"D:\CUONG\OneDrive - ptit.edu.vn\PTIT\HK4")
COLOUR_VI = {"bac_mo": "bạc mờ", "xanh_la_mo": "xanh lá mờ", "bac_ban_bong": "bạc bán bóng",
             "xam_ban_bong": "xám bán bóng", "bac_bong": "bạc bóng"}
TYPE_VI = {"xuoc": "vết xước", "vet_ban_dom": "vết bẩn, đốm", "viet_ve": "vết viết vẽ", "nhieu_loai": "nhiều lỗi"}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def main() -> None:
    meta = {r["image_id"]: r for r in read_csv(ROOT / "data/manifests/internal_v2/metadata.csv")}
    nested = read_csv(ROOT / "runs/internal_cv_core/20261126-nested01/per_image.csv")
    defect = registry_defect_types()
    enrolled = [r for r in nested if r["enrolled"] == "True"]
    groups = [c for c, _ in Counter(r["colour"] for r in enrolled).most_common(2)]
    picks = []
    for colour in groups:
        ok = sorted(r["image_id"] for r in enrolled if r["colour"] == colour and r["label"] == "OK")
        picks.append({"image_id": ok[0], "kind": "OK", "colour": colour, "defect_type": ""})
    colour_of = {r["image_id"]: r["colour"] for r in nested}
    for dtype in ("xuoc", "vet_ban_dom", "viet_ve", "nhieu_loai"):
        ids = sorted(i for i, t in defect.items() if t == dtype and meta[i]["annotation_path"].strip())
        picks.append({"image_id": ids[0], "kind": "NG", "colour": colour_of.get(ids[0], ""), "defect_type": dtype})

    font = ImageFont.truetype(r"C:\Windows\Fonts\times.ttf", 34)
    cols, label_h = 3, 56
    canvas = Image.new("RGB", (cols * TILE[0] + (cols + 1) * 12, 2 * (TILE[1] + label_h) + 3 * 12), "white")
    draw = ImageDraw.Draw(canvas)
    for k, p in enumerate(picks):
        m = meta[p["image_id"]]
        view = load_view(Path(m["image_path"]), "roi", ROI).resize(TILE, Image.Resampling.LANCZOS)
        if p["kind"] == "NG":
            mask = load_mask(HK4 / m["annotation_path"], "roi", ROI, (TILE[1], TILE[0]))
            mk = Image.fromarray(mask * 255)
            edge = np.asarray(mk.filter(ImageFilter.MaxFilter(7))) > 0
            edge &= ~(np.asarray(mk.filter(ImageFilter.MinFilter(7))) > 0)
            arr = np.asarray(view).copy()
            arr[edge] = (230, 20, 20)
            view = Image.fromarray(arr)
        r, c = divmod(k, cols)
        x, y = 12 + c * (TILE[0] + 12), 12 + r * (TILE[1] + label_h + 12)
        canvas.paste(view, (x, y))
        colour = COLOUR_VI.get(p["colour"], p["colour"])
        text = (f"({chr(97 + k)}) Ảnh OK, nhóm màu {colour}" if p["kind"] == "OK"
                else f"({chr(97 + k)}) Ảnh NG, {TYPE_VI[p['defect_type']]}")
        w = draw.textlength(text, font=font)
        draw.text((x + (TILE[0] - w) / 2, y + TILE[1] + 10), text, fill="black", font=font)
        p.update(session=m["capture_session"].split("-")[-1], sample_id=m["sample_id"])
    OUT.mkdir(parents=True, exist_ok=True)
    canvas.save(OUT / "hinh_roi_mau_ung_vien.jpg", "JPEG", quality=88, optimize=True)
    with (OUT / "hinh_roi_mau_ung_vien.csv").open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(picks[0]))
        writer.writeheader()
        writer.writerows(picks)
    print(json.dumps(picks, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
