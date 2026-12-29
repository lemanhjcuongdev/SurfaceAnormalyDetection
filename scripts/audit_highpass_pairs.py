"""Exhaustive same-frame screen for the internal images (D-185, follow-up of `audit_data_leakage.py`).

Every image is reduced to its high-frequency content (512 x 384 grey, minus a Gaussian blur, unit norm), and
the normalised cross-correlation is computed for all pairs. Two frames of one piece in the same placement
(burst, re-saved copy) keep their fine texture and correlate strongly; different pieces do not. Pairs of
different samples above the flag level are listed with their folds, so a possible duplicate across the
train/calibration/test boundary can be checked by the researcher. Nothing is displayed.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def read(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def highpass(path: Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_REDUCED_GRAYSCALE_4)
    if img.shape[0] < img.shape[1]:
        img = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    img = cv2.resize(img, (384, 512), interpolation=cv2.INTER_AREA).astype(np.float32)
    hp = img - cv2.GaussianBlur(img, (0, 0), 3)
    hp -= hp.mean()
    return (hp / (np.linalg.norm(hp) + 1e-9)).ravel()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-dir", type=Path, required=True)
    parser.add_argument("--metadata", type=Path, default=ROOT / "data/manifests/internal_v2/metadata.csv")
    parser.add_argument("--v3-run", type=Path, default=ROOT / "runs/internal_cv_v3/20261113-run01")
    parser.add_argument("--flag", type=float, default=0.20)
    args = parser.parse_args()
    meta = read(args.metadata)
    per = {r["image_id"]: r for r in read(args.v3_run / "per_image.csv")}
    fold = {r["sample_id"]: int(r["fold"]) for r in read(args.v3_run / "folds.csv")}
    ids = [m["image_id"] for m in meta]
    sample = {m["image_id"]: m["sample_id"] for m in meta}
    name = {m["image_id"]: Path(m["image_path"]).name for m in meta}
    x = np.stack([highpass(Path(m["image_path"])) for m in meta])
    c = x @ x.T
    iu = np.triu_indices(len(ids), 1)
    vals = c[iu]
    same_sample = np.array([sample[ids[a]] == sample[ids[b]] for a, b in zip(*iu)])
    flagged = []
    for a, b, v, s in zip(iu[0], iu[1], vals, same_sample):
        if not s and v >= args.flag:
            ia, ib = ids[a], ids[b]
            flagged.append({"image_a": ia, "file_a": name[ia], "sample_a": sample[ia], "fold_a": fold[sample[ia]],
                            "session_a": per[ia]["session"], "label_a": per[ia]["label"],
                            "image_b": ib, "file_b": name[ib], "sample_b": sample[ib], "fold_b": fold[sample[ib]],
                            "session_b": per[ib]["session"], "label_b": per[ib]["label"],
                            "colour": per[ia]["colour"] + "/" + per[ib]["colour"], "hp_ncc": round(float(v), 4),
                            "cross_fold": fold[sample[ia]] != fold[sample[ib]]})
    flagged.sort(key=lambda r: -r["hp_ncc"])
    out = args.audit_dir / "highpass_pairs_flagged.csv"
    with out.open("w", encoding="utf-8", newline="") as fh:
        fields = list(flagged[0]) if flagged else ["image_a", "image_b", "hp_ncc"]
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(flagged)
    q = lambda xs, p: round(float(np.percentile(xs, p)), 4)  # noqa: E731
    diff, same = vals[~same_sample], vals[same_sample]
    summary = {"pairs": int(len(vals)), "flag_level": args.flag,
               "different_samples": {"n": int(len(diff)), "median": q(diff, 50), "p99": q(diff, 99),
                                     "p99_9": q(diff, 99.9), "max": q(diff, 100)},
               "same_sample": {"n": int(len(same)), "median": q(same, 50), "p90": q(same, 90), "max": q(same, 100),
                               "share_above_flag": round(float((same >= args.flag).mean()), 4)},
               "flagged_different_sample_pairs": len(flagged),
               "flagged_cross_fold": sum(r["cross_fold"] for r in flagged),
               "flagged_same_session": sum(r["session_a"] == r["session_b"] for r in flagged)}
    (args.audit_dir / "highpass_pairs_summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))
    for r in flagged[:25]:
        print(r["hp_ncc"], r["image_a"], r["sample_a"], "f", r["fold_a"], r["label_a"], "|", r["image_b"], r["sample_b"],
              "f", r["fold_b"], r["label_b"], "|", r["colour"])


if __name__ == "__main__":
    main()
