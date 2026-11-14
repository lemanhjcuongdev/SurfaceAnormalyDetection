"""Pixel-level localisation for protocol D-151 (colour-stratified rotation), from the saved test maps.

Every image was tested once; this script gathers each image's map from the run that tested it.
Defect pixels exist only for NG images with a drawn mask (mask_status `da_ve`); NG images without
a mask are left out, OK images count as all-normal. Variants: B (PatchCore map), D (B map smoothed
3 x 3), E (PaDiM map). Pixel-AUROC with a cluster bootstrap over samples on binned histograms
(as in `run_internal_localization.py`). Nothing here changes a threshold or a model.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for extra in (ROOT / "src", ROOT / "scripts"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

import numpy as np
import yaml

from iad_w1.normal_calibration import smooth_map_3x3


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "internal_cv_v3.yaml")
    parser.add_argument("--cv-run", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    from run_internal_experiment import cluster_bootstrap, load_mask, read_csv, sha256_file, write_rows
    from run_internal_localization import auroc_from_counts, binned_counts, pixel_auroc, registry_ng

    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    base = yaml.safe_load((ROOT / config["base_config"]).read_text(encoding="utf-8"))
    ci = config["confidence_interval"]
    roi, size = base["variants"]["B"]["roi"], tuple(base["input_size"])
    if args.out_dir.exists() and any(args.out_dir.iterdir()):
        raise FileExistsError(f"Output directory must be empty: {args.out_dir}")
    metadata = {r["image_id"]: r for r in read_csv(ROOT / config["metadata"])}
    per_image = {r["image_id"]: r for r in read_csv(args.cv_run / "per_image.csv")}
    ng_registry = registry_ng(ROOT / config["registry"])

    maps: dict[str, dict[str, np.ndarray]] = {"B": {}, "D": {}, "E": {}}
    for npz_path in sorted(args.cv_run.glob("run*_outputs.npz")):
        raw = np.load(npz_path)
        for n, image_id in enumerate(str(i) for i in raw["test_ids"]):
            pc = raw["patchcore_test_maps"][n].astype(np.float32)
            maps["B"][image_id] = pc
            maps["D"][image_id] = smooth_map_3x3(pc)
            maps["E"][image_id] = raw["padim_test_maps"][n].astype(np.float32)
    if set(maps["B"]) != set(metadata):
        raise SystemExit("Saved maps do not cover every image exactly once.")

    ids, masks, mask_files = [], [], {}
    for image_id in sorted(metadata):
        row = metadata[image_id]
        if row["label"] == "OK":
            ids.append(image_id)
            masks.append(np.zeros(size, np.uint8))
            continue
        record = ng_registry.get(image_id, {})
        relative = record.get("annotation_path", "").strip()
        if relative and record.get("mask_status") == "da_ve":
            path = args.data_root / relative
            mask = load_mask(path, "roi", roi, size)
            if mask.sum() == 0:
                raise SystemExit(f"Empty mask inside ROI: {image_id}")
            ids.append(image_id)
            masks.append(mask)
            mask_files[image_id] = {"path": relative, "sha256": sha256_file(path)}
    masks_arr = np.stack(masks)
    groups = np.asarray([metadata[i]["sample_id"] for i in ids])
    enrolled = np.asarray([per_image[i]["enrolled"] == "True" for i in ids])
    labels = np.asarray([0 if metadata[i]["label"] == "OK" else 1 for i in ids])
    ng_idx = np.flatnonzero(labels == 1)

    args.out_dir.mkdir(parents=True)
    rows, per_ng = [], []
    for variant in ("B", "D", "E"):
        stack = np.stack([maps[variant][i] for i in ids])
        for subset, keep in (("all", np.ones(len(ids), bool)), ("enrolled", enrolled)):
            idx = np.flatnonzero(keep)
            pos, neg = binned_counts(masks_arr[idx], stack[idx])
            boot = cluster_bootstrap(groups[idx], lambda j: {"pixel_auroc": auroc_from_counts(pos[j].sum(0), neg[j].sum(0))},
                                     ci["resamples"], ci["level"], ci["seed"])
            low, high = boot["intervals"]["pixel_auroc"]
            rows.append({"variant": variant, "subset": subset, "images": int(idx.size),
                         "ng_with_mask": int(labels[idx].sum()), "pixel_auroc": pixel_auroc(masks_arr, stack, idx),
                         "ci_low": low, "ci_high": high, "ci_valid_resamples": boot["valid_resamples"]})
        for k in ng_idx:
            image_id = ids[k]
            peak = np.unravel_index(int(np.argmax(stack[k])), stack[k].shape)
            per_ng.append({"variant": variant, "image_id": image_id, "sample_id": groups[k],
                           "enrolled": bool(enrolled[k]), "pixel_auroc_image": pixel_auroc(masks_arr, stack, np.asarray([k])),
                           "peak_in_mask": bool(masks_arr[k][peak]),
                           "max_in_mask_over_max_outside": float(stack[k][masks_arr[k] > 0].max() / stack[k][masks_arr[k] == 0].max())})
    write_rows(args.out_dir / "localization.csv", rows)
    write_rows(args.out_dir / "localization_per_ng.csv", per_ng)
    (args.out_dir / "run_metadata.json").write_text(json.dumps({
        "protocol": "D-151", "cv_run": str(args.cv_run), "images": len(ids), "ng_with_mask": int(labels.sum()),
        "mask_files": mask_files, "command": [sys.executable, *sys.argv]}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(rows, ensure_ascii=False, indent=1, default=float))


if __name__ == "__main__":
    main()
