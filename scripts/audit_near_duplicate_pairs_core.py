"""Evidence for the three cross-specimen pairs flagged by the surface-correlation audit (D-185), on the core split (D-193).

For each pair: specimens, sessions, capture date and time (from the file name), labels, the registry's colour, material,
geometry class and surface family, the fold of each specimen in the core split, the role of each image in every run
(model / calibration / inner NG / test) and how the images were scored. A pair inside one fold cannot leak between roles;
a pair across folds can, and the direction of the possible bias is stated. Nothing is changed; no image is opened.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]


def rows_of(p: Path) -> list[dict[str, str]]:
    with p.open(encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    from run_internal_failure_analysis import registry_rows  # registry reader only

    reg = registry_rows(ROOT / "data/metadata/INTERNAL_IMAGE_REGISTRY.xlsx")
    meta = {r["image_id"]: r for r in rows_of(ROOT / "data/manifests/internal_v2/metadata.csv")}
    core = {r["image_id"] for r in rows_of(ROOT / "data/manifests/internal_v2/metadata_core.csv")}
    R = ROOT / "runs/internal_cv_core/20261126-nested01"
    folds = {r["sample_id"]: int(r["fold"]) for r in rows_of(R / "folds.csv")}
    runs = {int(r["run"]): r for r in rows_of(R / "runs.csv")}
    per = {r["image_id"]: r for r in rows_of(R / "per_image.csv")}
    import numpy as np

    inner = {}
    for r in range(5):
        z = np.load(R / f"run{r}_scores.npz", allow_pickle=True)
        inner[r] = {str(i) for i in z["inner_ng_ids"]}
    pairs = rows_of(ROOT / "runs/leakage_audit/20261124-audit01/highpass_pairs_flagged.csv")
    out = []
    for p in pairs:
        side = []
        for k in ("a", "b"):
            i = p[f"image_{k}"]
            m, g = meta[i], reg.get(i, {})
            f = folds.get(m["sample_id"])
            roles = {}
            for r in range(5):
                if f is None:
                    roles[r] = "S06 branch (scored only)"
                elif f == int(runs[r]["test_fold"]):
                    roles[r] = "test"
                elif f == int(runs[r]["calibration_fold"]):
                    roles[r] = "calibration" if m["label"] == "OK" else ("inner NG" if i in inner[r] else "unused")
                else:
                    roles[r] = "model" if m["label"] == "OK" else ("inner NG" if i in inner[r] else "unused")
            fn = Path(m["image_path"]).name
            side.append({"image_id": i, "sample_id": m["sample_id"], "label": m["label"], "session": m["capture_session"],
                         "file_time": fn[:15], "colour": g.get("color_finish", ""), "material": g.get("material", ""),
                         "geometry_class": g.get("geometry_class", ""), "surface_family": g.get("surface_family", ""),
                         "in_core": i in core, "core_fold": f, "roles_by_run": roles,
                         "core_result": {kk: per[i][kk] for kk in ("run", "enrolled", "score", "threshold", "alert")} if i in per else None})
        same_fold = side[0]["core_fold"] == side[1]["core_fold"]
        contact = [r for r in range(5) if {side[0]["roles_by_run"][r], side[1]["roles_by_run"][r]} & {"test"}
                   and ({side[0]["roles_by_run"][r], side[1]["roles_by_run"][r]} - {"test", "unused"})]
        out.append({"hp_ncc": float(p["hp_ncc"]), "pair": side, "same_core_fold": same_fold,
                    "runs_where_one_is_test_and_the_other_has_a_role": contact,
                    "same_registry_attributes": all(side[0][k] == side[1][k] for k in ("colour", "material", "geometry_class", "surface_family"))})
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    for o in out:
        s0, s1 = o["pair"]
        print(f"ncc {o['hp_ncc']:.2f} | {s0['image_id']} ({s0['sample_id']}, {s0['label']}, {s0['session']}, {s0['colour']}, {s0['material']}, fold {s0['core_fold']})"
              f" ~ {s1['image_id']} ({s1['sample_id']}, {s1['label']}, {s1['session']}, {s1['colour']}, {s1['material']}, fold {s1['core_fold']})")
        print(f"     same attributes {o['same_registry_attributes']}; same fold {o['same_core_fold']}; runs with contact {o['runs_where_one_is_test_and_the_other_has_a_role']}")
        for s in (s0, s1):
            print("       ", s["image_id"], s["roles_by_run"], s["core_result"], s["geometry_class"], s["surface_family"])


if __name__ == "__main__":
    main()
