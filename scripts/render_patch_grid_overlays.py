"""Render patch-grid heatmap overlays for a list of images, from grids saved by run_internal_cv_v4.

Output stays local (runs/ is git-ignored). Used for the label review of the 13 NG images (D-155, D-162):
left = ROI view as scored, right = the same view blended with the 42 x 64 patch grid, hottest cell outlined.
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


def grid_to_rgba(grid: np.ndarray, size: tuple[int, int], lo: float, hi: float):
    """Upsample a patch grid to (width, height) and colour it with a fixed score range [lo, hi]."""
    from matplotlib import colormaps
    from PIL import Image

    norm = np.clip((np.asarray(grid, dtype=np.float64) - lo) / max(hi - lo, 1e-9), 0.0, 1.0)
    rgba = (colormaps["jet"](norm) * 255).astype(np.uint8)
    rgba[..., 3] = 140
    return Image.fromarray(rgba, "RGBA").resize(size, Image.Resampling.BILINEAR)


def render(image, grid: np.ndarray, size: tuple[int, int], lo: float, hi: float, caption: str):
    from PIL import Image, ImageDraw

    width, height = size
    base = image.resize(size, Image.Resampling.BILINEAR).convert("RGBA")
    overlay = Image.alpha_composite(base, grid_to_rgba(grid, size, lo, hi))
    r, c = np.unravel_index(int(np.argmax(grid)), grid.shape)
    cell_w, cell_h = width / grid.shape[1], height / grid.shape[0]
    draw = ImageDraw.Draw(overlay)
    draw.rectangle([c * cell_w - 2, r * cell_h - 2, (c + 1) * cell_w + 2, (r + 1) * cell_h + 2], outline=(255, 255, 255, 255), width=3)
    canvas = Image.new("RGBA", (width * 2 + 12, height + 28), (20, 20, 20, 255))
    canvas.paste(base, (0, 28))
    canvas.paste(overlay, (width + 12, 28))
    ImageDraw.Draw(canvas).text((6, 8), caption, fill=(255, 255, 255, 255))
    return canvas.convert("RGB")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v4-run", type=Path, default=ROOT / "runs/internal_cv_v4/20261114-run01")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/internal_cv_v4.yaml")
    parser.add_argument("--image-ids", nargs="+", required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    from run_internal_experiment import load_view, read_csv

    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    v3 = yaml.safe_load((ROOT / config["v3_config"]).read_text(encoding="utf-8"))
    base = yaml.safe_load((ROOT / v3["base_config"]).read_text(encoding="utf-8"))
    roi = base["variants"]["B"]["roi"]
    height, width = config["input_size"]
    metadata = {r["image_id"]: r for r in read_csv(ROOT / v3["metadata"])}
    per_image = {r["image_id"]: r for r in read_csv(args.v4_run / "per_image.csv")}
    grids = np.load(args.v4_run / "patch_grids.npz")
    # one colour scale for every image: from the lowest cell to the highest run threshold, so colours are comparable
    lo = min(float(grids[i].min()) for i in args.image_ids)
    hi = max(float(per_image[i]["threshold_P_run"]) for i in args.image_ids)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for image_id in args.image_ids:
        rec, grid = per_image[image_id], grids[image_id]
        image = load_view(Path(metadata[image_id]["image_path"]), "roi", roi)
        caption = (f"{image_id}  {rec['session']}  {rec['colour']}  score p99 {float(rec['score_P']):.1f}"
                   f"  / max {float(grid.max()):.1f}  run threshold {float(rec['threshold_P_run']):.1f}")
        out = args.out_dir / f"{image_id}.png"
        render(image, grid, (width, height), lo, hi, caption).save(out)
        rows.append({"image_id": image_id, "heatmap": str(out), "score_p99": rec["score_P"], "cell_max": f"{float(grid.max()):.3f}",
                     "threshold_run": rec["threshold_P_run"], "colour_scale_lo": f"{lo:.3f}", "colour_scale_hi": f"{hi:.3f}"})
    with (args.out_dir / "index.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows)} overlays -> {args.out_dir}")


if __name__ == "__main__":
    main()
