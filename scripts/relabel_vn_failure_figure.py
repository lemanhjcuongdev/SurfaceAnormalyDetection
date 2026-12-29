"""Relabel the two false-alarm blocks of the Vietnamese failure-case figure (D-229).

The figure picks false alarms by the highest score/threshold ratio (select_failure_cases in
render_cv_v5_figures.py), but the 26/11 artwork labels them "vượt ngưỡng xa nhất" (largest margin).
This repaints only the first label line of blocks 5 and 6 with the corrected text, using the same font, size and
position as compose_blocks (Arial 15 px, x0 + 4, y0 + 6). Panels, scores and every other line stay untouched.
usage: relabel_vn_failure_figure.py IN_PNG OUT_PNG
"""
from __future__ import annotations

import sys
from pathlib import Path

from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))
from render_cv_v5_figures import GAP, PANEL, font  # noqa: E402

NEW_LABEL = "OK cảnh báo giả, tỷ số điểm trên ngưỡng cao nhất"
HEADER_H, LABEL_H, PER_ROW, NPAN = 34, 6 * 20 + 10, 2, 2


def main(src: Path, dst: Path) -> None:
    im = Image.open(src).convert("RGB")
    block_w = NPAN * (PANEL[0] + GAP)
    block_h = LABEL_H + PANEL[1] + GAP
    expected = (GAP + PER_ROW * (block_w + GAP), HEADER_H + 3 * block_h + GAP)
    assert im.size == expected, (im.size, expected)
    draw = ImageDraw.Draw(im)
    for k in (4, 5):
        x0 = GAP + (k % PER_ROW) * (block_w + GAP)
        y0 = HEADER_H + (k // PER_ROW) * block_h
        draw.rectangle((x0 + 2, y0 + 3, x0 + block_w - 4, y0 + 6 + 19), fill=(255, 255, 255))
        draw.text((x0 + 4, y0 + 6), NEW_LABEL, fill=(0, 0, 0), font=font(15))
    im.save(dst)
    print("relabelled", dst, im.size)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
