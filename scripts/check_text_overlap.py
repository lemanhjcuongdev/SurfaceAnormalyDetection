"""Word-for-word overlap between a manuscript (Markdown) and the reference PDFs kept on this computer.

Nothing is uploaded. It lists every run of at least N consecutive words that also appears in a PDF, so that each one
can be read: a technical term or a fixed name is normal, a copied sentence is not. It does not replace the similarity
report of the school or the journal, which compares with many more sources.

usage: check_text_overlap.py MANUSCRIPT.md PDF_FOLDER [--min-words 7] [--other FILE.md ...]
needs: pymupdf (uv run --no-project --with pymupdf python -X utf8 ...)
"""
from __future__ import annotations

import argparse
import re
import unicodedata
from pathlib import Path


def words(text: str) -> list[str]:
    text = unicodedata.normalize("NFC", text).replace("’", "'")
    return re.findall(r"[^\W_]+(?:'[^\W_]+)?", text.lower())


def pdf_text(path: Path) -> str:
    import fitz

    with fitz.open(path) as pdf:
        text = "\n".join(page.get_text() for page in pdf)
    text = unicodedata.normalize("NFKC", text)
    return re.sub(r"(\w)-\s*\n\s*(\w)", r"\1\2", text)  # words cut at the end of a line


def manuscript_paragraphs(path: Path) -> list[tuple[int, str]]:
    out = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if re.match(r"^#\s+(?:References|Tài liệu tham khảo|Danh mục tài liệu tham khảo)\s*$", line, re.I):
            break
        out.append((number, line))
    return out


def runs(tokens: list[str], source: list[str], n: int) -> list[tuple[int, int]]:
    """Maximal runs of tokens (start, length >= n) that occur in source as consecutive words."""
    grams = {}
    for i in range(len(source) - n + 1):
        grams.setdefault(tuple(source[i:i + n]), []).append(i)
    found, i = [], 0
    while i <= len(tokens) - n:
        best = 0
        for j in grams.get(tuple(tokens[i:i + n]), []):
            k = n
            while i + k < len(tokens) and j + k < len(source) and tokens[i + k] == source[j + k]:
                k += 1
            best = max(best, k)
        if best:
            found.append((i, best))
            i += best
        else:
            i += 1
    return found


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("manuscript", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--min-words", type=int, default=7)
    parser.add_argument("--other", type=Path, nargs="*", default=[], help="extra text sources (Markdown)")
    args = parser.parse_args()

    lines = manuscript_paragraphs(args.manuscript)
    tokens, where = [], []
    for number, line in lines:
        for w in words(line):
            tokens.append(w)
            where.append(number)
    covered: set[int] = set()
    sources = [(p.stem[:60], words(pdf_text(p))) for p in sorted(args.folder.glob("*.pdf"))]
    sources += [(p.stem[:60], words(p.read_text(encoding="utf-8"))) for p in args.other]
    for name, source in sources:
        found = runs(tokens, source, args.min_words)
        note = "  (too little text could be read from this file)" if len(source) < 500 else ""
        print(f"{name}: {len(source)} words, {len(found)} shared runs{note}")
        for start, length in found:
            covered.update(range(start, start + length))
            print(f"    line {where[start]}, {length} words: {' '.join(tokens[start:start + length])}")
    print(f"\n{args.manuscript.name}: {len(tokens)} words; {len(covered)} words ({100 * len(covered) / len(tokens):.2f}%) "
          f"lie in shared runs of at least {args.min_words} words")


if __name__ == "__main__":
    main()
