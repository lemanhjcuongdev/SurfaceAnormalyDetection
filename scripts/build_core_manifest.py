"""Core manifest without session S06 (protocol D-193): S06 was shot with auto exposure and the data SOP keeps it out of
the core test. The 35 S06 images go to a separate manifest (auto-exposure branch). Deterministic; no image is opened.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/manifests/internal_v2/metadata.csv"
SESSION = "S06"


def split_rows(rows: list[dict[str, str]], session: str = SESSION) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """(core rows, branch rows); a row belongs to the branch when its capture session ends with the session code."""
    branch = [r for r in rows if r["capture_session"].split("-")[-1] == session]
    core = [r for r in rows if r["capture_session"].split("-")[-1] != session]
    shared = {r["sample_id"] for r in branch} & {r["sample_id"] for r in core}
    if shared:
        raise ValueError(f"Specimens on both sides: {sorted(shared)}")
    return core, branch


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--out-dir", type=Path, default=SOURCE.parent)
    args = parser.parse_args()
    with args.source.open(encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))
    core, branch = split_rows(rows)
    for name, part in (("metadata_core.csv", core), ("metadata_s06.csv", branch)):
        path = args.out_dir / name
        with path.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(part)
        print(name, len(part), dict(Counter(r["label"] for r in part)), "specimens", len({r["sample_id"] for r in part}),
              "sha256", hashlib.sha256(path.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
