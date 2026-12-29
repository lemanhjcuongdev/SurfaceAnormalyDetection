"""Measure how much of each paragraph of a sent manuscript survives in a revised one (minimal-edit rule, D-229).

usage: check_min_edit.py BASE.md NEW.md [--threshold 0.7] [--diff] [--json OUT]

A paragraph is a block separated by blank lines (headings, tables and captions included). For every BASE
paragraph the script finds the NEW paragraph (or two neighbouring NEW paragraphs, when a block was split) that
keeps the most of its words in the same order (difflib on word tokens) and reports the share of BASE words kept.
Additions do not lower the score; deletions and rewording do. Paragraphs below the threshold are listed as
rewritten; NEW paragraphs that match no BASE paragraph are listed as additions. Exit code 1 when any BASE
paragraph is below the threshold.
"""
from __future__ import annotations

import argparse
import difflib
import json
import re
import sys
from collections import Counter
from pathlib import Path

TOKEN = re.compile(r"\S+")


def blocks(text: str) -> list[tuple[int, str]]:
    """Blank-line separated blocks with their first line number (1-based)."""
    out, buf, start = [], [], 0
    for i, line in enumerate(text.splitlines(), 1):
        if line.strip():
            if not buf:
                start = i
            buf.append(line)
        elif buf:
            out.append((start, "\n".join(buf)))
            buf = []
    if buf:
        out.append((start, "\n".join(buf)))
    return out


def tokens(block: str) -> list[str]:
    return TOKEN.findall(block.replace("**", " "))


def kept(base: list[str], new: list[str]) -> int:
    sm = difflib.SequenceMatcher(None, base, new, autojunk=False)
    return sum(m.size for m in sm.get_matching_blocks())


def word_diff(base: list[str], new: list[str]) -> str:
    sm = difflib.SequenceMatcher(None, base, new, autojunk=False)
    parts = []
    for op, a0, a1, b0, b1 in sm.get_opcodes():
        if op == "equal":
            parts.append(" ".join(base[a0:a1]))
        if op in ("delete", "replace"):
            parts.append("[-" + " ".join(base[a0:a1]) + "-]")
        if op in ("insert", "replace"):
            parts.append("{+" + " ".join(new[b0:b1]) + "+}")
    return " ".join(parts)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("base", type=Path)
    parser.add_argument("new", type=Path)
    parser.add_argument("--threshold", type=float, default=0.7)
    parser.add_argument("--diff", action="store_true", help="print the word diff of every changed paragraph")
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    base = [(ln, b, tokens(b)) for ln, b in blocks(args.base.read_text(encoding="utf-8"))]
    new = [(ln, b, tokens(b)) for ln, b in blocks(args.new.read_text(encoding="utf-8"))]
    new_counts = [Counter(t) for _, _, t in new]
    used_new = [0] * len(new)
    rows = []
    for ln, text, tok in base:
        if not tok:
            continue
        c = Counter(tok)
        overlap = [sum(min(v, nc[k]) for k, v in c.items()) for nc in new_counts]
        cand = sorted(range(len(new)), key=lambda j: -overlap[j])[:4]
        best = (0, None, None)
        for j in cand:
            for lo, hi in ((j, j), (j - 1, j), (j, j + 1)):
                if lo < 0 or hi >= len(new):
                    continue
                joined = [w for k in range(lo, hi + 1) for w in new[k][2]]
                k_ = kept(tok, joined)
                if k_ > best[0]:
                    best = (k_, lo, hi)
        share = best[0] / len(tok)
        if best[1] is not None:
            for k in range(best[1], best[2] + 1):
                used_new[k] = max(used_new[k], best[0])
        new_tok = [w for k in range(best[1], best[2] + 1) for w in new[k][2]] if best[1] is not None else []
        status = ("giữ nguyên" if share == 1.0 and len(new_tok) == len(tok) else
                  "thêm ý, không xóa" if share == 1.0 else
                  "sửa nhỏ" if share >= 0.9 else
                  "sửa vừa" if share >= args.threshold else
                  "viết lại" if share >= 0.3 else "xóa hoặc viết lại hoàn toàn")
        rows.append({"base_line": ln, "new_line": new[best[1]][0] if best[1] is not None else None,
                     "words": len(tok), "kept": round(share, 3), "status": status,
                     "excerpt": " ".join(tok[:18]), "diff": word_diff(tok, new_tok) if share < 1.0 or
                     len(new_tok) != len(tok) else ""})

    additions = []
    for j, (ln, text, tok) in enumerate(new):
        if tok and max((kept(tok, b[2]) for b in base if Counter(tok) & Counter(b[2])), default=0) / len(tok) < 0.5:
            additions.append({"new_line": ln, "words": len(tok), "excerpt": " ".join(tok[:18])})

    order = ["giữ nguyên", "thêm ý, không xóa", "sửa nhỏ", "sửa vừa", "viết lại", "xóa hoặc viết lại hoàn toàn"]
    summary = Counter(r["status"] for r in rows)
    print(f"Bản gốc: {args.base}\nBản mới: {args.new}")
    print("Đoạn của bản gốc theo mức sửa (tỷ lệ từ cũ được giữ, ngưỡng viết lại < "
          f"{args.threshold:.0%}):")
    for s in order:
        print(f"  {s:<28} {summary.get(s, 0)}")
    print(f"  đoạn mới thêm (không khớp đoạn cũ) {len(additions)}")
    flagged = [r for r in rows if r["kept"] < args.threshold]
    for title, sel in (("VIẾT LẠI / XÓA", flagged),
                       ("SỬA VỪA", [r for r in rows if args.threshold <= r["kept"] < 0.9])):
        if sel:
            print(f"\n== {title} ==")
            for r in sel:
                print(f"- dòng gốc {r['base_line']} → dòng mới {r['new_line']}: giữ {r['kept']:.0%} của "
                      f"{r['words']} từ | {r['excerpt']} …")
                if args.diff:
                    print("  " + r["diff"])
    if args.diff:
        small = [r for r in rows if r["kept"] >= 0.9 and r["diff"]]
        if small:
            print("\n== SỬA NHỎ HOẶC THÊM Ý ==")
            for r in small:
                print(f"- dòng gốc {r['base_line']} → dòng mới {r['new_line']}: giữ {r['kept']:.0%}")
                print("  " + r["diff"])
    if additions:
        print("\n== ĐOẠN MỚI THÊM ==")
        for a in additions:
            print(f"- dòng mới {a['new_line']} ({a['words']} từ): {a['excerpt']} …")
    if args.json:
        args.json.write_text(json.dumps({"rows": rows, "additions": additions}, ensure_ascii=False, indent=1),
                             encoding="utf-8")
    sys.exit(1 if flagged else 0)


if __name__ == "__main__":
    main()
