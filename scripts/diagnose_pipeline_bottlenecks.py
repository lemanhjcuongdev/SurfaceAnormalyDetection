"""Descriptive diagnostics: why ROI, calibration and smoothing add little over PatchCore (D-145).

Reads stored outputs only; no model is fitted and nothing here selects a threshold, ROI or
configuration. Sources: v2 run01 maps and scores, the failure-analysis table, development
cross-validation scores (D-144), the W4 public MVTec AD tile run, defect masks and the image
registry (read-only). Results are descriptive and may only motivate pre-registered work.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
for extra in (ROOT / "src", ROOT / "scripts"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

import numpy as np

from iad_w1.normal_calibration import smooth_map_3x3

INPUT = 256
CELL = 8  # WideResNet50-2 layer2 stride at 256 x 256 input -> 32 x 32 patch grid


# --------------------------------------------------------------------------- pure helpers (unit tested)

def coverage_stats(mask: np.ndarray, input_hw: tuple[int, int] = (INPUT, INPUT), cell: int = CELL) -> dict[str, float]:
    """Describe how much of the PatchCore patch grid one binary defect mask occupies.

    The mask is the analysed region at native resolution. It is area-averaged to the model
    input size, then to the feature cells (cell x cell input pixels). `max_window3_coverage`
    is the largest defect fraction inside any 3 x 3 block of cells, which matches the 3 x 3
    average pooling PatchCore applies to layer2 features.
    """
    import cv2
    from scipy.ndimage import distance_transform_edt

    h, w = mask.shape
    area = float(mask.mean())
    resized = cv2.resize(mask.astype(np.float32), (input_hw[1], input_hw[0]), interpolation=cv2.INTER_AREA)
    gh, gw = input_hw[0] // cell, input_hw[1] // cell
    cells = resized[: gh * cell, : gw * cell].reshape(gh, cell, gw, cell).mean(axis=(1, 3))
    padded = np.pad(cells, 1)
    window = sum(padded[dy:dy + gh, dx:dx + gw] for dy in range(3) for dx in range(3)) / 9.0
    scale = math.sqrt((input_hw[0] / h) * (input_hw[1] / w))
    thickness = 2.0 * float(distance_transform_edt(mask).max()) if mask.any() else 0.0
    ys, xs = np.nonzero(mask)
    return {
        "area_fraction": area,
        "input_pixels": float(resized.sum()),
        "cells_touched": int((cells > 0).sum()),
        "max_cell_coverage": float(cells.max()),
        "max_window3_coverage": float(window.max()),
        "thickness_native_px": thickness,
        "thickness_input_px": thickness * scale,
        "bbox_min_side_input_px": float(min((ys.max() - ys.min() + 1) * input_hw[0] / h,
                                            (xs.max() - xs.min() + 1) * input_hw[1] / w)) if mask.any() else 0.0,
    }


def icc_oneway(values: np.ndarray, groups: np.ndarray) -> dict[str, float]:
    """ICC(1) from one-way random-effects ANOVA with unbalanced groups."""
    labels = np.unique(groups)
    n_total, g = values.size, labels.size
    sizes = np.asarray([np.sum(groups == lab) for lab in labels], dtype=float)
    means = np.asarray([values[groups == lab].mean() for lab in labels])
    grand = values.mean()
    ssb = float(np.sum(sizes * (means - grand) ** 2))
    ssw = float(sum(np.sum((values[groups == lab] - m) ** 2) for lab, m in zip(labels, means)))
    msb, msw = ssb / (g - 1), ssw / (n_total - g)
    k0 = (n_total - np.sum(sizes ** 2) / n_total) / (g - 1)
    icc = (msb - msw) / (msb + (k0 - 1) * msw)
    return {"icc1": float(icc), "groups": int(g), "images": int(n_total), "k0": float(k0),
            "between_share_of_ss": ssb / (ssb + ssw)}


def hanley_mcneil_se(auc: float, n_pos: int, n_neg: int) -> float:
    q1, q2 = auc / (2 - auc), 2 * auc ** 2 / (1 + auc)
    var = (auc * (1 - auc) + (n_pos - 1) * (q1 - auc ** 2) + (n_neg - 1) * (q2 - auc ** 2)) / (n_pos * n_neg)
    return math.sqrt(var)


def auroc(labels: np.ndarray, scores: np.ndarray) -> float:
    from sklearn.metrics import roc_auc_score

    return float(roc_auc_score(labels, scores))


# --------------------------------------------------------------------------- main

def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def summarise(values: list[float]) -> dict[str, float]:
    a = np.asarray(values, dtype=float)
    return {"n": int(a.size), "min": float(a.min()), "median": float(np.median(a)), "max": float(a.max())}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True, help="HK4 folder (masks, MVTec AD tile).")
    parser.add_argument("--registry", type=Path, default=ROOT / "data" / "metadata" / "INTERNAL_IMAGE_REGISTRY.xlsx")
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    from PIL import Image
    from scipy.stats import spearmanr

    from run_internal_experiment import load_mask
    from run_internal_failure_analysis import registry_rows

    v2 = ROOT / "runs" / "internal_main_v2"
    run01, failure = v2 / "20261107-run01", v2 / "20261108-failure01"
    cv01 = ROOT / "runs" / "internal_dev_cv_v3" / "20261112-cv01"
    w4 = ROOT / "runs" / "public_w4_cd" / "20261027-cd-run01"
    split_dir = ROOT / "data" / "manifests" / "internal_v2"
    if args.out_dir.exists() and any(args.out_dir.iterdir()):
        raise FileExistsError(f"Output directory must be empty: {args.out_dir}")
    args.out_dir.mkdir(parents=True)

    metadata = {r["image_id"]: r for r in read_csv(split_dir / "metadata.csv")}
    split_of = {r["image_id"]: r["split"] for r in read_csv(split_dir / "assignments.csv")}
    registry = registry_rows(args.registry)
    per_image = {r["image_id"]: r for r in read_csv(failure / "failure_per_image.csv")}
    out: dict[str, Any] = {}

    # 1. Defect size against the patch grid: internal test NG (ROI and full frame) vs MVTec AD tile.
    roi = [0, 0, 3000, 1957]
    mask_rows = []
    for image_id, row in per_image.items():
        if row["label"] != "NG":
            continue
        path = args.data_root / metadata[image_id]["annotation_path"]

        with Image.open(path) as image:
            full = np.asarray(image.convert("L")) > 0
        x, y, w, h = roi
        for view, region in (("roi", full[y:y + h, x:x + w]), ("full_frame", full)):
            stats = coverage_stats(region)
            mask_rows.append({"source": "internal_test", "view": view, "image_id": image_id,
                              "defect_type": row["defect_type"], "d_score": float(row["D_score"]),
                              "detected_d": row["D_outcome"] == "TP",
                              "mask_max_over_threshold": float(row["D_mask_max_over_threshold"]), **stats})
        # sanity: same mask path as the localisation runs
        assert load_mask(path, "roi", roi, (INPUT, INPUT)).shape == (INPUT, INPUT)
    tile_root = args.data_root / "RESOURCES" / "MVTec AD" / "tile"
    tile_scores = {r["image_relative_path"]: r for r in read_csv(w4 / "w4_test_scores.csv")}
    manifest = read_csv(ROOT / "data" / "manifests" / "mvtec_tile_w1_seed42.csv")

    for rec in manifest:
        if rec["split"] != "test" or rec["label_binary"] != "1":
            continue
        with Image.open(tile_root / rec["mask_relative_path"]) as image:
            mask = np.asarray(image.convert("L")) > 0
        stats = coverage_stats(mask)
        mask_rows.append({"source": "mvtec_tile", "view": "full_frame", "image_id": rec["image_relative_path"],
                          "defect_type": rec["defect_type"],
                          "d_score": float(tile_scores[rec["image_relative_path"]]["d_smoothed_max"]),
                          "detected_d": tile_scores[rec["image_relative_path"]]["d_decision"] == "1",
                          "mask_max_over_threshold": "", **stats})
    with (args.out_dir / "defect_size_vs_patch_grid.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(mask_rows[0]))
        writer.writeheader()
        writer.writerows(mask_rows)
    size_summary: dict[str, Any] = {}
    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in mask_rows:
        groups[(r["source"], r["view"])].append(r)
    for (source, view), rows in groups.items():
        size_summary[f"{source}/{view}"] = {k: summarise([r[k] for r in rows]) for k in
                                            ("area_fraction", "input_pixels", "max_cell_coverage", "max_window3_coverage",
                                             "thickness_native_px", "thickness_input_px", "cells_touched")}
    tile_by_type: dict[str, list[float]] = defaultdict(list)
    for r in groups[("mvtec_tile", "full_frame")]:
        tile_by_type[r["defect_type"]].append(r["max_window3_coverage"])
    size_summary["mvtec_tile_window3_by_type_median"] = {k: float(np.median(v)) for k, v in tile_by_type.items()}
    internal = groups[("internal_test", "roi")]
    size_summary["internal_roi_detected_vs_missed_window3"] = {
        "detected": [r["max_window3_coverage"] for r in internal if r["detected_d"]],
        "missed_median": float(np.median([r["max_window3_coverage"] for r in internal if not r["detected_d"]])),
    }

    size_summary["internal_roi_spearman_window3_vs_mask_max_over_threshold"] = float(
        spearmanr([r["max_window3_coverage"] for r in internal], [r["mask_max_over_threshold"] for r in internal]).statistic)
    out["defect_size"] = size_summary

    # 2. Is the extra 3 x 3 smoothing redundant? anomalib already applies a Gaussian blur (sigma 4).
    npz = np.load(run01 / "raw_patchcore_roi_seed42.npz")
    test_maps = npz["test_maps"]
    raw_max = test_maps.reshape(len(test_maps), -1).max(axis=1)
    smooth_max = np.asarray([smooth_map_3x3(m).max() for m in test_maps])
    rel = (raw_max - smooth_max) / raw_max
    test_ids = [str(i) for i in npz["test_ids"]]
    labels = np.asarray([1 if metadata[i]["label"] == "NG" else 0 for i in test_ids])
    out["smoothing_redundancy"] = {
        "anomalib_gaussian_sigma": 4, "anomalib_kernel": 33,
        "relative_drop_of_map_max_median": float(np.median(rel)), "relative_drop_max": float(rel.max()),
        "spearman_raw_vs_smoothed_max": float(spearmanr(raw_max, smooth_max).statistic),
        "auroc_map_max_raw": auroc(labels, raw_max), "auroc_map_max_smoothed": auroc(labels, smooth_max),
        "auroc_pred_score_C": auroc(labels, npz["test_scores"]),
    }

    # 3. Threshold transfer: are calibration OK and test OK exchangeable? Tile vs internal.
    tile_cal = np.asarray([float(r["raw_image_score"]) for r in read_csv(w4 / "calibration_scores.csv")])
    tile_test_ok = np.asarray([float(r["c_raw_score"]) for r in tile_scores.values() if r["label_binary"] == "0"])
    tile_test_ng = np.asarray([float(r["c_raw_score"]) for r in tile_scores.values() if r["label_binary"] == "1"])
    w4_thr = json.loads((w4 / "frozen_thresholds.json").read_text(encoding="utf-8"))["threshold_c_raw_image_score"]
    cal_ids = [str(i) for i in npz["calibration_ids"]]
    cal_d = np.asarray([smooth_map_3x3(m).max() for m in npz["calibration_maps"]])
    d_thr = json.loads((run01 / "frozen_thresholds.json").read_text(encoding="utf-8"))["42"]["D"]
    test_d = smooth_max

    def mann_whitney_shift(a: np.ndarray, b: np.ndarray) -> float:
        """P(a > b) for independent draws: 0.5 means exchangeable."""
        return float(np.mean([[1.0 if x > y else 0.5 if x == y else 0.0 for y in b] for x in a]))

    out["threshold_transfer"] = {
        "tile": {"calibration_median": float(np.median(tile_cal)), "test_ok_median": float(np.median(tile_test_ok)),
                 "p_calibration_gt_test_ok": mann_whitney_shift(tile_cal, tile_test_ok), "threshold": w4_thr,
                 "test_ng_min_over_threshold": float(tile_test_ng.min() / w4_thr),
                 "test_ok_max_over_threshold": float(tile_test_ok.max() / w4_thr)},
        "internal_D": {"calibration_median": float(np.median(cal_d)), "test_ok_median": float(np.median(test_d[labels == 0])),
                       "p_calibration_gt_test_ok": mann_whitney_shift(cal_d, test_d[labels == 0]), "threshold": d_thr,
                       "test_ng_median_over_threshold": float(np.median(test_d[labels == 1]) / d_thr),
                       "test_ok_max_over_threshold": float(test_d[labels == 0].max() / d_thr)},
    }

    # 4. Composition of the sets by registry surface class (geometry_class, color_finish).
    def composition(ids: list[str], field: str) -> dict[str, int]:
        return dict(Counter(registry.get(i, {}).get(field, "") or "(trống)" for i in ids))

    model_ids = sorted(i for i, s in split_of.items() if s == "model")
    test_ok_ids = [i for i, lab in zip(test_ids, labels) if lab == 0]
    out["composition"] = {
        field: {"model": composition(model_ids, field), "calibration": composition(cal_ids, field),
                "test_ok": composition(test_ok_ids, field)}
        for field in ("geometry_class", "color_finish")
    }
    by_geo: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for i, s in zip(cal_ids, cal_d):
        by_geo["calibration"][registry.get(i, {}).get("geometry_class", "")].append(float(s))
    for i, s in zip(test_ok_ids, test_d[labels == 0]):
        by_geo["test_ok"][registry.get(i, {}).get("geometry_class", "")].append(float(s))
    out["d_score_by_geometry"] = {k: {g: summarise(v) for g, v in d.items()} for k, d in by_geo.items()}

    # 5. How much of the OK score variance sits between physical samples?
    ok_scores = np.concatenate([cal_d, test_d[labels == 0]])
    ok_groups = np.asarray([metadata[i]["sample_id"] for i in cal_ids] + [metadata[i]["sample_id"] for i in test_ok_ids])
    cv_rows = read_csv(cv01 / "oof_scores.csv")
    cv_ok = [r for r in cv_rows if r["label"] == "OK"]
    out["ok_score_structure"] = {
        "calibration_plus_test_ok_D": icc_oneway(ok_scores, ok_groups),
        "development_oof_ok_D": icc_oneway(np.asarray([float(r["d_score_oof"]) for r in cv_ok]),
                                           np.asarray([r["sample_id"] for r in cv_ok])),
    }

    # 6. Development data: does comparing a part with OK images of the same sample separate NG better?
    #    (descriptive; deployment would need per-product references, not per-part ones)
    by_sample: dict[str, list[tuple[str, float]]] = defaultdict(list)
    for r in cv_ok:
        by_sample[r["sample_id"]].append((r["image_id"], float(r["d_score_oof"])))
    normed, normed_labels, raw, raw_labels = [], [], [], []
    for r in cv_rows:
        score = float(r["d_score_oof"])
        ref = [s for image_id, s in by_sample.get(r["sample_id"], []) if image_id != r["image_id"]]
        if ref:
            normed.append(score / float(np.median(ref)))
            normed_labels.append(1 if r["label"] == "NG" else 0)
            raw.append(score)
            raw_labels.append(normed_labels[-1])
    out["development_same_sample_reference"] = {
        "images": len(normed), "ng": int(sum(normed_labels)),
        "auroc_raw_same_subset": auroc(np.asarray(raw_labels), np.asarray(raw)),
        "auroc_ratio_to_same_sample_ok_median": auroc(np.asarray(normed_labels), np.asarray(normed)),
    }

    # 7. Statistical power of the locked test for image-AUROC differences.
    n_pos, n_neg = int(labels.sum()), int((labels == 0).sum())
    ablation = {r["comparison"]: r for r in read_csv(run01 / "table6_ablation.csv") if r["metric"] == "image_auroc"}
    ba = ablation["B-A"]
    se_ba = (float(ba["ci_high"]) - float(ba["ci_low"])) / (2 * 1.96)
    out["power"] = {
        "n_ng": n_pos, "n_ok": n_neg, "ng_samples": int(np.unique([metadata[i]["sample_id"] for i, l in zip(test_ids, labels) if l]).size),
        "hanley_mcneil_se_auc_0.94": hanley_mcneil_se(0.94, n_pos, n_neg),
        "hanley_mcneil_se_auc_0.97": hanley_mcneil_se(0.97, n_pos, n_neg),
        "bootstrap_se_B_minus_A": se_ba,
        "minimum_detectable_difference_80pct_power": (1.96 + 0.8416) * se_ba,
        "largest_possible_gain_over_A": 1.0 - float(read_auc(run01, "A")),
    }
    (args.out_dir / "summary.json").write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))


def read_auc(run_dir: Path, variant: str) -> float:
    for row in read_csv(run_dir / "table5_main_results.csv"):
        if row["variant"] == variant:
            return float(row["image_auroc"])
    raise KeyError(variant)


if __name__ == "__main__":
    main()
