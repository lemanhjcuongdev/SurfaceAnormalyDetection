"""Word count of the thesis draft per section against the page plan (outline v0.3, D-246).

A word is a whitespace-separated token of a body paragraph. Headings, captions (lines starting with **Hình or **Bảng),
table rows, image lines, formula lines, placeholders in square brackets and the draft notes before "# MỞ ĐẦU" are
not counted, the same convention as the page simulation (simulate_thesis_pages.py, PLAN).

Usage: .venv/Scripts/python.exe -X utf8 scripts/thesis_word_count.py <BAN_THAO.md> [--json out.json]
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "artifacts" / "word_tools"))
from simulate_thesis_pages import PLAN  # noqa: E402


def budgets() -> dict[str, int]:
    out, current = {}, None
    for item in PLAN:
        if item[0] in ("P", "H1", "H2", "H3", "M", "M2", "K"):
            current = item[1].lower()
            out.setdefault(current, 0)
        elif item[0] == "W" and current is not None:
            out[current] += item[1]
    return out


def sections(text: str) -> list[tuple[str, int]]:
    body = text[text.index("# MỞ ĐẦU"):]
    rows, name, words = [], None, 0
    for line in body.splitlines():
        s = line.strip()
        if s.startswith("#"):
            if name is not None:
                rows.append((name, words))
            name = re.sub(r"^#+\s*", "", s)
            name = re.sub(r"^(CHƯƠNG \d+\.\s*|\d+(\.\d+)*\.?\s+)", "", name)
            words = 0
            continue
        if (not s or s.startswith(("|", "![", "$$", "**Hình", "**Bảng", "[")) or s == "(Chưa viết.)"):
            continue
        words += len(s.split())
    rows.append((name, words))
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("draft", type=Path)
    ap.add_argument("--json", type=Path)
    args = ap.parse_args()
    plan = budgets()
    rows = []
    for name, words in sections(args.draft.read_text(encoding="utf-8")):
        target = plan.get(name.lower())
        if target is None:
            for key, value in plan.items():  # chapter titles are upper case in the draft
                if key == name.lower():
                    target = value
        ratio = words / target if target else None
        flag = "" if not target or not words else ("  > +5%" if ratio > 1.05 else "  < -10%" if ratio < 0.90 else "")
        rows.append({"section": name, "words": words, "plan": target})
        print(f"{words:5d} / {target if target is not None else '-':>5}  {name[:70]}{flag}")
    if args.json:
        args.json.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
