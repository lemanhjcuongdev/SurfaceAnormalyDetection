"""Failure-case table for internal review v1.1, comment M13 (D-216).

Reads only saved out-of-fold predictions (internal_cv_core/20261126-nested01/per_image.csv) and the manifest.
Lists every registered-colour NG image missed at q95 and the false alerts at q95, chosen by a fixed rule:
all false alerts sorted by margin (score - threshold), largest first; the table keeps the top 4.
No model is rebuilt and no threshold is changed.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "runs/internal_cv_core/20261126-nested01"
MANIFEST = ROOT / "data/manifests/internal_v2/metadata.csv"
AUDIT = ROOT / "runs/label_audit_20261202/mapping.csv"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=ROOT / "runs/review_v12_20261203/failure_cases.csv")
    args = parser.parse_args()

    pred = pd.read_csv(RUN / "per_image.csv")
    reg = pred[pred.enrolled.astype(str) == "True"].copy()
    meta = pd.read_csv(MANIFEST, dtype=str).fillna("")
    audit = pd.read_csv(AUDIT, dtype=str)
    reg = reg.merge(meta[["image_id", "annotation_path"]], on="image_id", how="left")
    reg = reg.merge(audit[["image_id", "code", "part", "role", "defect_type"]], on="image_id", how="left")
    reg["has_mask"] = reg.annotation_path.fillna("") != ""
    reg["alert_q90"] = reg.alert_q2

    fn = reg[(reg.label == "NG") & (reg.alert == 0)].copy()
    fn["case"] = "FN_q95"
    fp = reg[(reg.label == "OK") & (reg.alert == 1)].sort_values("margin", ascending=False).copy()
    fp["case"] = "FP_q95"
    fp["fp_rank"] = range(1, len(fp) + 1)
    cols = ["case", "image_id", "sample_id", "session", "colour", "run", "defect_type", "has_mask", "score",
            "threshold", "margin", "alert_q90", "code", "part", "role"]
    table = pd.concat([fn.sort_values(["sample_id", "image_id"])[cols], fp[cols + ["fp_rank"]]], ignore_index=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out, index=False, quoting=csv.QUOTE_MINIMAL)

    summary = {
        "registered_NG": int((reg.label == "NG").sum()), "FN_q95": len(fn), "FP_q95": len(fp),
        "FN_by_sample": fn.groupby("sample_id").size().to_dict(),
        "FN_by_defect_type": fn.defect_type.fillna("?").value_counts().to_dict(),
        "FN_caught_at_q90": int(fn.alert_q90.sum()),
        "FN_with_mask": int(fn.has_mask.sum()),
        "FN_in_blind_review": int(fn.code.notna().sum()),
        "FN_margin_range": [round(float(fn.margin.min()), 2), round(float(fn.margin.max()), 2)],
        "FP_top4": fp.head(4)[["image_id", "sample_id", "margin"]].round(2).to_dict("records"),
        "FP_by_sample": fp.groupby("sample_id").size().to_dict(),
    }
    (args.out.parent / "failure_cases_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                                                                 encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(table.drop(columns=["role"]).round(2).to_string())


if __name__ == "__main__":
    main()
