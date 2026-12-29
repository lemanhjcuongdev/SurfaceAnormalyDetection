"""Thesis preparation numbers (D-241), computed only from saved outputs; no model is built or run.

T1  NG images and specimens by defect type, per branch (core 217 images, S06 branch 35 images).
    Specimen, session and label come from the frozen manifest (internal_v2); defect_type comes from the
    registry sheet Anh_NG keyed by image_id. The registry's sample_id column for NG rows is not used: it
    disagrees with the manifest for the S08/S09 rows (known since D-105).
T2  IoU and Dice under the rule of D-117 (a pixel is positive when the map value exceeds the locked image
    threshold), reported for description only:
      - MVTec AD tile, variant D: 3 x 3 smoothed PatchCore map against threshold_d (46 calibration OK images).
        Variant C is not reported because its image score is not on the map scale (D-117).
      - Nested selection, the 13 S08/S09 NG images with masks: saved maps of D-227 against each run's q95
        and q90 thresholds. Masks are coarse brush strokes (D-178), so the numbers describe overlap with a
        coarse mask, not boundary accuracy.
T3  Recall, FNR, FPR, Precision and F1 on MVTec AD tile from the saved confusion counts of C and D, cross-checked
    against the saved per-image decisions.
Nothing here selects a configuration, threshold, ROI or post-processing step.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from iad_w1.normal_calibration import smooth_map_3x3  # noqa: E402

MANIFEST = ROOT / "data" / "manifests" / "internal_v2"
REGISTRY = ROOT / "data" / "metadata" / "INTERNAL_IMAGE_REGISTRY.xlsx"
NESTED = ROOT / "runs" / "internal_cv_core" / "20261126-nested01" / "per_image.csv"
LOC = ROOT / "runs" / "review_v12_20261205_localization"
MV_RAW = ROOT / "runs" / "public_tile" / "20261124-clean-patchcore"
MV_CD = ROOT / "runs" / "public_w4_cd" / "20261124-clean-cd"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def registry_defect_types() -> dict[str, str]:
    import openpyxl

    wb = openpyxl.load_workbook(REGISTRY, read_only=True, data_only=True)
    rows = wb["Anh_NG"].iter_rows(values_only=True)
    header = next(rows)
    out = {}
    for row in rows:
        rec = dict(zip(header, row))
        if rec.get("image_id"):
            out[str(rec["image_id"])] = str(rec.get("defect_type") or "")
    return out


def t1() -> dict:
    defect = registry_defect_types()
    enrolled = {r["image_id"]: r["enrolled"] == "True" for r in read_csv(NESTED)}
    rows, totals = [], {}
    for branch, name in (("core", "metadata_core.csv"), ("s06", "metadata_s06.csv")):
        meta = read_csv(MANIFEST / name)
        ng = [r for r in meta if r["label"] == "NG"]
        missing = [r["image_id"] for r in ng if r["image_id"] not in defect]
        if missing:
            raise ValueError(f"NG images without registry row: {missing}")
        totals[branch] = {
            "images": len(meta), "ok": sum(r["label"] == "OK" for r in meta), "ng": len(ng),
            "specimens": len({r["sample_id"] for r in meta}),
            "ng_specimens": len({r["sample_id"] for r in ng}),
        }
        groups = defaultdict(list)
        for r in ng:
            groups[defect[r["image_id"]]].append(r)
        for dtype in sorted(groups):
            g = groups[dtype]
            row = {"branch": branch, "defect_type": dtype, "ng_images": len(g),
                   "ng_specimens": len({r["sample_id"] for r in g}),
                   "sessions": " ".join(sorted({r["capture_session"].split("-")[-1] for r in g}))}
            if branch == "core":
                e = [r for r in g if enrolled[r["image_id"]]]
                row["ng_images_enrolled"] = len(e)
                row["ng_specimens_enrolled"] = len({r["sample_id"] for r in e})
            else:
                row["ng_images_enrolled"] = ""
                row["ng_specimens_enrolled"] = ""
            rows.append(row)
        # Distinct totals: one specimen can carry several defect types, so the column sums above double-count.
        total = {"branch": branch, "defect_type": "TONG_KHONG_TRUNG", "ng_images": len(ng),
                 "ng_specimens": len({r["sample_id"] for r in ng}),
                 "sessions": " ".join(sorted({r["capture_session"].split("-")[-1] for r in ng}))}
        if branch == "core":
            e = [r for r in ng if enrolled[r["image_id"]]]
            total["ng_images_enrolled"] = len(e)
            total["ng_specimens_enrolled"] = len({r["sample_id"] for r in e})
        else:
            total["ng_images_enrolled"] = ""
            total["ng_specimens_enrolled"] = ""
        rows.append(total)
    write_csv(OUT / "t1_defect_types.csv", rows)
    return {"totals": totals, "rows": rows}


def iou_dice(pred: np.ndarray, truth: np.ndarray) -> tuple[float, float, int, int, int]:
    inter = int(np.logical_and(pred, truth).sum())
    p, t = int(pred.sum()), int(truth.sum())
    union = p + t - inter
    iou = inter / union if union else float("nan")
    dice = 2 * inter / (p + t) if (p + t) else float("nan")
    return iou, dice, inter, p, t


def t2_mvtec() -> dict:
    z = np.load(MV_RAW / "raw_anomaly_maps.npz")
    ids, raw, gt = list(z["record_ids"]), z["anomaly_maps"], z["gt_masks"].astype(bool)
    frozen = json.loads((MV_CD / "frozen_thresholds.json").read_text(encoding="utf-8"))
    thr = float(frozen["threshold_d_smoothed_map_max"])
    scores = {r["record_id"]: r for r in read_csv(MV_CD / "w4_test_scores.csv")}
    rows, inter_all, pred_all, true_all = [], 0, 0, 0
    for k, rid in enumerate(ids):
        dmap = smooth_map_3x3(raw[k])
        saved = float(scores[rid]["d_smoothed_max"])
        if abs(float(dmap.max()) - saved) > 1e-3 * max(1.0, abs(saved)):
            raise ValueError(f"D map max differs from saved score for {rid}")
        pred = dmap > thr
        iou, dice, inter, p, t = iou_dice(pred, gt[k])
        inter_all, pred_all, true_all = inter_all + inter, pred_all + p, true_all + t
        rows.append({"record_id": rid, "path": scores[rid]["image_relative_path"],
                     "label": int(scores[rid]["label_binary"]), "detected": int(scores[rid]["d_decision"]),
                     "pred_pixels": p, "mask_pixels": t, "intersection": inter,
                     "iou": iou if t else "", "dice": dice if t else ""})
    write_csv(OUT / "t2_mvtec_iou_dice_D.csv", rows)
    ng = [r for r in rows if r["label"] == 1]
    ok = [r for r in rows if r["label"] == 0]
    return {
        "threshold_d": thr, "images": len(rows), "ng_images": len(ng), "ok_images": len(ok),
        "pooled_iou": inter_all / (pred_all + true_all - inter_all),
        "pooled_dice": 2 * inter_all / (pred_all + true_all),
        "mean_iou_ng": float(np.mean([r["iou"] for r in ng])),
        "median_iou_ng": float(np.median([r["iou"] for r in ng])),
        "mean_dice_ng": float(np.mean([r["dice"] for r in ng])),
        "median_dice_ng": float(np.median([r["dice"] for r in ng])),
        "ok_images_with_positive_pixels": sum(r["pred_pixels"] > 0 for r in ok),
        "ng_images_with_overlap": sum(r["intersection"] > 0 for r in ng),
    }


def t2_nested() -> dict:
    per = {r["image_id"]: r for r in read_csv(LOC / "per_image.csv")}
    nested = {r["image_id"]: r for r in read_csv(NESTED)}
    rows = []
    pooled = {"q95": [0, 0, 0], "q90": [0, 0, 0]}
    for path in sorted((LOC / "maps").glob("*.npz")):
        z = np.load(path)
        if "mask" not in z.files:
            continue
        image_id = path.stem
        amap, mask = z["anomaly_map"], z["mask"].astype(bool)
        n = nested[image_id]
        if abs(float(n["threshold"]) - float(per[image_id]["threshold_q95"])) > 1e-9:
            raise ValueError(f"q95 threshold differs for {image_id}")
        score = float(n["score"])
        row = {"image_id": image_id, "sample_id": n["sample_id"], "session": n["session"], "run": n["run"],
               "enrolled": n["enrolled"], "score": score, "map_max": float(amap.max()),
               "mask_pixels": int(mask.sum()), "map_pixels": int(mask.size)}
        for name, key in (("q95", "threshold"), ("q90", "threshold_q2")):
            thr = float(n[key])
            pred = amap > thr
            iou, dice, inter, p, t = iou_dice(pred, mask)
            pooled[name][0] += inter
            pooled[name][1] += p
            pooled[name][2] += t
            row.update({f"thr_{name}": thr, f"detected_{name}": int(score > thr), f"pred_pixels_{name}": p,
                        f"intersection_{name}": inter, f"iou_{name}": iou, f"dice_{name}": dice})
        rows.append(row)
    if len(rows) != 13:
        raise ValueError(f"Expected 13 masked maps, got {len(rows)}")
    write_csv(OUT / "t2_nested_iou_dice.csv", rows)
    out = {"images": len(rows), "enrolled": sum(r["enrolled"] == "True" for r in rows)}
    for name in ("q95", "q90"):
        inter, p, t = pooled[name]
        out[name] = {
            "pooled_iou": inter / (p + t - inter), "pooled_dice": 2 * inter / (p + t),
            "mean_iou": float(np.mean([r[f"iou_{name}"] for r in rows])),
            "median_iou": float(np.median([r[f"iou_{name}"] for r in rows])),
            "mean_dice": float(np.mean([r[f"dice_{name}"] for r in rows])),
            "images_with_positive_pixels": sum(r[f"pred_pixels_{name}"] > 0 for r in rows),
            "images_with_overlap": sum(r[f"intersection_{name}"] > 0 for r in rows),
            "images_detected": sum(r[f"detected_{name}"] for r in rows),
        }
    return out


def t3() -> dict:
    metrics = json.loads((MV_CD / "w4_test_metrics.json").read_text(encoding="utf-8"))
    scores = read_csv(MV_CD / "w4_test_scores.csv")
    out = {}
    for variant, key, col in (("C", "C_raw_image_score", "c_decision"), ("D", "D_fixed_3x3_smoothed_map", "d_decision")):
        c = metrics[key]["counts"]
        y = np.array([int(r["label_binary"]) for r in scores])
        d = np.array([int(r[col]) for r in scores])
        check = {"tp": int(((y == 1) & (d == 1)).sum()), "fp": int(((y == 0) & (d == 1)).sum()),
                 "fn": int(((y == 1) & (d == 0)).sum()), "tn": int(((y == 0) & (d == 0)).sum())}
        if check != {k: int(c[k]) for k in check}:
            raise ValueError(f"Saved counts differ from decisions for {variant}")
        tp, fp, fn, tn = c["tp"], c["fp"], c["fn"], c["tn"]
        recall = tp / (tp + fn)
        precision = tp / (tp + fp)
        out[variant] = {**check, "threshold": metrics[key]["threshold"], "recall": recall, "fnr": fn / (tp + fn),
                        "fpr": fp / (fp + tn), "precision": precision,
                        "f1": 2 * precision * recall / (precision + recall)}
    return out


def main() -> None:
    global OUT
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out-dir", type=Path, default=ROOT / "runs" / "thesis_prep_20261208")
    args = parser.parse_args()
    OUT = args.out_dir
    OUT.mkdir(parents=True, exist_ok=True)
    inputs = [MANIFEST / "metadata_core.csv", MANIFEST / "metadata_s06.csv", REGISTRY, NESTED,
              LOC / "per_image.csv", MV_RAW / "raw_anomaly_maps.npz", MV_CD / "frozen_thresholds.json",
              MV_CD / "w4_test_metrics.json", MV_CD / "w4_test_scores.csv", Path(__file__)]
    summary = {
        "protocol": "D-241", "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.version.split()[0], "numpy": np.__version__,
        "command": [sys.executable, *sys.argv],
        "inputs_sha256": {str(p.relative_to(ROOT)): sha(p) for p in inputs},
        "t1_defect_types": t1(), "t2_mvtec_D": t2_mvtec(), "t2_nested": t2_nested(), "t3_mvtec": t3(),
        "model_or_threshold_changed": False,
    }
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("t1_defect_types", "t2_mvtec_D", "t2_nested", "t3_mvtec")},
                     ensure_ascii=False, indent=1))


OUT: Path

if __name__ == "__main__":
    main()
