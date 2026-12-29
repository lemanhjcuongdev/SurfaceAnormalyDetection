"""Pixel-level localisation of EfficientAD-S (variant F) on the colour-stratified rotation (D-186).

Same images, masks, ROI, map size and cluster bootstrap as `run_cv_v3_localization.py` (Table 6.8): every
image's map comes from the run that tested it (saved by `run_internal_cv_v3_efficientad.py`); OK images count
as all-normal; NG images enter only when they have a drawn mask. Optionally the PatchCore (B) and PaDiM (E)
maps of the v3 run are read too, for paired differences F - B and F - E on the same bootstrap resamples.
Nothing here changes a model or a threshold.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for extra in (ROOT / "src", ROOT / "scripts"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

import numpy as np
import yaml


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "internal_cv_v3.yaml")
    parser.add_argument("--effad-run", type=Path, required=True)
    parser.add_argument("--v3-run", type=Path, required=True)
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
    per_image = {r["image_id"]: r for r in read_csv(args.v3_run / "per_image.csv")}
    ng_registry = registry_ng(ROOT / config["registry"])

    maps: dict[str, dict[str, np.ndarray]] = {"F": {}, "B": {}, "E": {}}
    for npz_path in sorted(args.effad_run.glob("run*_outputs.npz")):
        raw = np.load(npz_path)
        for n, image_id in enumerate(str(i) for i in raw["test_ids"]):
            maps["F"][image_id] = raw["test_maps"][n].astype(np.float32)
    for npz_path in sorted(args.v3_run.glob("run*_outputs.npz")):
        raw = np.load(npz_path)
        for n, image_id in enumerate(str(i) for i in raw["test_ids"]):
            maps["B"][image_id] = raw["patchcore_test_maps"][n].astype(np.float32)
            maps["E"][image_id] = raw["padim_test_maps"][n].astype(np.float32)
    for v in maps:
        if set(maps[v]) != set(metadata):
            raise SystemExit(f"Saved maps of {v} do not cover every image exactly once.")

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

    args.out_dir.mkdir(parents=True, exist_ok=True)
    stacks = {v: np.stack([maps[v][i] for i in ids]) for v in maps}
    rows, per_ng = [], []
    for subset, keep in (("all", np.ones(len(ids), bool)), ("enrolled", enrolled)):
        idx = np.flatnonzero(keep)
        counts = {v: binned_counts(masks_arr[idx], stacks[v][idx]) for v in stacks}

        def stats(j, counts=counts):
            out = {v: auroc_from_counts(counts[v][0][j].sum(0), counts[v][1][j].sum(0)) for v in counts}
            return {"F": out["F"], "F-B": out["F"] - out["B"], "F-E": out["F"] - out["E"]}

        boot = cluster_bootstrap(groups[idx], stats, ci["resamples"], ci["level"], ci["seed"])
        point = {v: pixel_auroc(masks_arr, stacks[v], idx) for v in stacks}
        rows.append({"subset": subset, "images": int(idx.size), "ng_with_mask": int(labels[idx].sum()),
                     "pixel_auroc_F": point["F"], "ci_F": boot["intervals"]["F"],
                     "pixel_auroc_B": point["B"], "pixel_auroc_E": point["E"],
                     "F_minus_B": point["F"] - point["B"], "ci_F_minus_B": boot["intervals"]["F-B"],
                     "F_minus_E": point["F"] - point["E"], "ci_F_minus_E": boot["intervals"]["F-E"],
                     "ci_valid_resamples": boot["valid_resamples"]})
    for k in ng_idx:
        image_id = ids[k]
        peak = np.unravel_index(int(np.argmax(stacks["F"][k])), stacks["F"][k].shape)
        per_ng.append({"image_id": image_id, "sample_id": groups[k], "enrolled": bool(enrolled[k]),
                       "pixel_auroc_image": pixel_auroc(masks_arr, stacks["F"], np.asarray([k])),
                       "peak_in_mask": bool(masks_arr[k][peak])})
    write_rows(args.out_dir / "localization_F.csv", [{**r, "ci_F": json.dumps(r["ci_F"]),
                                                      "ci_F_minus_B": json.dumps(r["ci_F_minus_B"]),
                                                      "ci_F_minus_E": json.dumps(r["ci_F_minus_E"])} for r in rows])
    write_rows(args.out_dir / "localization_F_per_ng.csv", per_ng)
    (args.out_dir / "run_metadata.json").write_text(json.dumps({
        "protocol": "D-186 (descriptive, same procedure as Table 6.8 / D-153)", "effad_run": str(args.effad_run),
        "v3_run": str(args.v3_run), "images": len(ids), "ng_with_mask": int(labels.sum()), "mask_files": mask_files,
        "command": [sys.executable, *sys.argv]}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(rows, ensure_ascii=False, indent=1, default=float))
    print("F peak in mask:", sum(r["peak_in_mask"] for r in per_ng), "/", len(per_ng),
          "| median per-image pixel-AUROC:", float(np.median([r["pixel_auroc_image"] for r in per_ng])))


if __name__ == "__main__":
    main()
