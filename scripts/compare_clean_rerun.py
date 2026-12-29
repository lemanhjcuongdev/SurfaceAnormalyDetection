"""Compare a clean rerun with the original run of the same locked config (W9, D-185).

Reports, per numeric column of per_image.csv, the largest absolute and relative difference over images matched
by image_id, whether every alert/decision column is identical, whether the fold table is identical, and the
largest difference between the two summary.json files (every numeric leaf). Nothing is recomputed.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path


def read(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def num(x: str):
    try:
        v = float(x)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def leaves(obj, prefix=""):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from leaves(v, f"{prefix}/{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from leaves(v, f"{prefix}[{i}]")
    elif isinstance(obj, (int, float)) and not isinstance(obj, bool):
        yield prefix, float(obj)
    else:
        yield prefix, obj


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--original", type=Path, required=True)
    ap.add_argument("--rerun", type=Path, required=True)
    ap.add_argument("--files", nargs="*", default=["per_image.csv"])
    ap.add_argument("--key", default="image_id")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    report: dict = {"original": str(args.original), "rerun": str(args.rerun)}
    for name in args.files:
        a = {r[args.key]: r for r in read(args.original / name)}
        b = {r[args.key]: r for r in read(args.rerun / name)}
        cols = [c for c in next(iter(a.values())) if c != args.key]
        res = {"rows_original": len(a), "rows_rerun": len(b), "same_keys": set(a) == set(b), "columns": {}}
        for c in cols:
            diffs, rel, mismatched_text = [], [], 0
            for k in set(a) & set(b):
                x, y = num(a[k].get(c, "")), num(b[k].get(c, ""))
                if x is not None and y is not None:
                    diffs.append(abs(x - y))
                    rel.append(abs(x - y) / max(abs(x), 1e-12))
                elif a[k].get(c) != b[k].get(c):
                    mismatched_text += 1
            res["columns"][c] = {"max_abs": max(diffs) if diffs else None, "max_rel": max(rel) if rel else None,
                                 "text_mismatches": mismatched_text}
        decision_cols = [c for c in cols if c.startswith(("alert", "chosen", "enrolled", "label", "run"))]
        res["decisions_identical"] = all(res["columns"][c]["text_mismatches"] == 0 and
                                         (res["columns"][c]["max_abs"] in (None, 0.0)) for c in decision_cols)
        report[name] = res
    for extra in ("folds.csv",):
        if (args.original / extra).exists() and (args.rerun / extra).exists():
            report[extra + " identical"] = (args.original / extra).read_bytes().replace(b"\r\n", b"\n") == \
                (args.rerun / extra).read_bytes().replace(b"\r\n", b"\n")
    if (args.original / "summary.json").exists() and (args.rerun / "summary.json").exists():
        la = dict(leaves(json.loads((args.original / "summary.json").read_text(encoding="utf-8"))))
        lb = dict(leaves(json.loads((args.rerun / "summary.json").read_text(encoding="utf-8"))))
        worst, other = (None, 0.0), []
        for k in set(la) | set(lb):
            x, y = la.get(k), lb.get(k)
            if isinstance(x, float) and isinstance(y, float):
                d = abs(x - y)
                if d > worst[1]:
                    worst = (k, d)
            elif x != y:
                other.append(k)
        report["summary.json"] = {"leaves": len(la), "max_abs_diff": worst[1], "at": worst[0],
                                  "non_numeric_differences": other[:20]}
    text = json.dumps(report, indent=1, ensure_ascii=False, default=str)
    if args.out:
        args.out.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
