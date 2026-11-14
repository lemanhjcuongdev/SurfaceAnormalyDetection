"""Offline analyses on the saved patch grids of the D-154 exploratory variants (no model is built).

For each variant: image score = max / mean of top-k / percentile of the patch-score grid, nested q95
threshold per run as in D-151, recall and FPR on enrolled images; per-colour thresholds when a colour
has at least `--min-colour` calibration images (else the run threshold); and the list of enrolled NG
images missed by every variant. Descriptive only.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np

from run_internal_experiment import image_metrics, read_csv
from iad_w1.normal_calibration import upper_empirical_quantile


def aggregate(grid: np.ndarray, how: str) -> float:
    flat = np.sort(grid.astype(np.float32).ravel())[::-1]
    if how == "max":
        return float(flat[0])
    if how.startswith("top"):
        return float(flat[: int(how[3:])].mean())
    if how.startswith("p"):
        return float(np.percentile(flat, float(how[1:])))
    raise ValueError(how)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--explore-dir", type=Path, default=ROOT / "runs" / "internal_cv_v3" / "explore_20261113")
    parser.add_argument("--tags", nargs="+", default=["V0", "R384", "R512", "C100", "GRAY", "L12", "R768"])
    parser.add_argument("--min-colour", type=int, default=5)
    args = parser.parse_args()
    hows = ["max", "top3", "top10", "top30", "p99", "p95"]
    out: dict = {}
    missed_by_all: set | None = None
    per_image_rows = {}
    for tag in args.tags:
        d = args.explore_dir / tag
        if not (d / "summary.json").exists():
            continue
        rows = read_csv(d / "per_image.csv")
        grids = np.load(d / "patch_grids.npz")
        ids = [r["image_id"] for r in rows]
        info = {r["image_id"]: r for r in rows}
        labels = np.asarray([1 if info[i]["label"] == "NG" else 0 for i in ids])
        enrolled = np.asarray([info[i]["enrolled"] == "True" for i in ids])
        runs = np.asarray([int(info[i]["run"]) for i in ids])
        colours = np.asarray([info[i]["colour"] for i in ids])
        # calibration scores per run are not stored per grid; approximate nested thresholds from the OK test images
        # of the *other* runs (out-of-fold OK scores), as in D-143, so every aggregation is treated the same way.
        res = {}
        for how in hows:
            s = np.asarray([aggregate(grids[i], how) for i in ids])
            ok = (labels == 0) & enrolled
            alerts = np.zeros(len(ids), dtype=np.uint8)
            thr_run = {}
            for r in range(5):
                ref = s[ok & (runs != r)]
                thr_run[r] = upper_empirical_quantile(ref, 0.95)
                m = runs == r
                alerts[m] = s[m] > thr_run[r]
            # per-colour thresholds
            alerts_c = np.zeros(len(ids), dtype=np.uint8)
            for r in range(5):
                for c in set(colours[runs == r]):
                    ref = s[ok & (runs != r) & (colours == c)]
                    thr = upper_empirical_quantile(ref, 0.95) if ref.size >= args.min_colour else thr_run[r]
                    m = (runs == r) & (colours == c)
                    alerts_c[m] = s[m] > thr
            e = enrolled
            res[how] = {
                "auroc_enrolled": image_metrics(labels[e], s[e], None)["image_auroc"],
                "tp": int((alerts & e & (labels == 1)).sum()), "fp": int((alerts & e & (labels == 0)).sum()),
                "tp_colour_thr": int((alerts_c & e & (labels == 1)).sum()), "fp_colour_thr": int((alerts_c & e & (labels == 0)).sum()),
            }
            if how == "max":
                missed = {i for n, i in enumerate(ids) if labels[n] and enrolled[n] and not alerts[n]}
                missed_by_all = missed if missed_by_all is None else missed_by_all & missed
                for n, i in enumerate(ids):
                    if labels[n] and enrolled[n]:
                        per_image_rows.setdefault(i, {"image_id": i, "sample": info[i]["sample_id"], "session": info[i]["session"],
                                                      "colour": colours[n]})[tag] = f"{s[n]:.1f}/{thr_run[runs[n]]:.1f}"
        out[tag] = res
        print(tag)
        for how, v in res.items():
            print(f"  {how:6s} AUROC {v['auroc_enrolled']:.3f}  nested q95: TP {v['tp']:2d}/36 FP {v['fp']:2d}/140 | per-colour thr: TP {v['tp_colour_thr']:2d} FP {v['fp_colour_thr']:2d}")
    print("enrolled NG missed by every variant (max, nested q95):", sorted(missed_by_all or []))
    (args.explore_dir / "aggregation_analysis.json").write_text(json.dumps(
        {"results": out, "missed_by_all": sorted(missed_by_all or []), "per_ng_image": list(per_image_rows.values())},
        ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with (args.explore_dir / "per_ng_image.csv").open("w", encoding="utf-8", newline="") as f:
        rows = list(per_image_rows.values())
        w = csv.DictWriter(f, fieldnames=sorted({k for r in rows for k in r}, key=lambda k: (k not in ("image_id", "sample", "session", "colour"), k)))
        w.writeheader(); w.writerows(rows)


if __name__ == "__main__":
    main()
