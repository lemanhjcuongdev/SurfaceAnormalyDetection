"""Compare every numeric table of the manuscript that comes from the core runs with the generated tables, cell by cell.

Reads the Markdown produced by make_core_tables.py and the manuscript Markdown; prints every difference. The first column
(row labels) and header texts may differ; everything after it must match exactly (minus signs normalised).
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MAP = {"selection": "Bảng 6.2", "operating": "Bảng 6.3", "colour": "Bảng 6.4", "ranking": "Bảng 6.5", "candidates": "Bảng 6.7",
       "sessions": "Bảng 6.9", "robust_fixed": "Bảng 6.11", "robust_nested": "Bảng 6.12"}
SHORT_MAP = {"operating": "Bảng 6.2", "ranking": "Bảng 6.3", "robust_nested": "Bảng 6.4"}


def parse(text: str) -> dict[str, list[list[str]]]:
    out = {}
    for part in re.split(r"(?m)^### ", text):
        if not part.strip():
            continue
        name, _, body = part.partition("\n")
        out[name.strip()] = table_rows(body)
    return out


def table_rows(body: str) -> list[list[str]]:
    rows = []
    for line in body.split("\n"):
        if line.startswith("|"):
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            if not all(re.fullmatch(r":?-{3,}:?", c) for c in cells):
                rows.append(cells)
    return rows


def manuscript_table(md: str, label: str) -> list[list[str]]:
    i = md.index(f"**{label}.")
    lines = md[i:].split("\n")
    out, started = [], False
    for ln in lines[1:]:
        if ln.startswith("|"):
            started = True
            cells = [c.strip() for c in ln.strip().strip("|").split("|")]
            if not all(re.fullmatch(r":?-{3,}:?", c) for c in cells):
                out.append(cells)
        elif started:
            break
    return out


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", s.replace(" ", " ").replace("–", "-")).strip()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tables", type=Path, required=True)
    ap.add_argument("--manuscript", type=Path, required=True)
    ap.add_argument("--layout", choices=["long", "short"], default="long",
                    help="short: condensed manuscript of 28/11 (D-204) with the operating, ablation and robustness tables only")
    a = ap.parse_args()
    gen, md = parse(a.tables.read_text(encoding="utf-8")), a.manuscript.read_text(encoding="utf-8").replace("\r\n", "\n")
    bad = total = 0
    mapping = MAP if a.layout == "long" else SHORT_MAP
    for name, label in mapping.items():
        if name not in gen:
            print("missing in generated tables:", name)
            continue
        g, m = gen[name], manuscript_table(md, label)
        g_body, m_body = g[1:], m[1:]
        if len(g_body) != len(m_body):
            bad += 1
            print(f"{label}: rows {len(m_body)} vs generated {len(g_body)}")
            continue
        for gr, mr in zip(g_body, m_body):
            for c in range(1, max(len(gr), len(mr))):
                total += 1
                x, y = norm(gr[c]) if c < len(gr) else "", norm(mr[c]) if c < len(mr) else ""
                if x != y:
                    bad += 1
                    print(f"{label} [{mr[0][:30]}] col {c}: manuscript '{y}' vs generated '{x}'")
    print(f"{total} cells compared, {bad} differences")
    raise SystemExit(1 if bad else 0)


if __name__ == "__main__":
    main()
