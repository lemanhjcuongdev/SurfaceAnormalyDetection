"""Are the Vietnamese and the English manuscript at the same version? (D-242)

Compares ARTICLE/MANUSCRIPT.md (Vietnamese) with ARTICLE/MANUSCRIPT_EN.md (English), block by block (a block is what
stands between two blank lines), and reports, in Vietnamese:
  1. structure: same order of headings, paragraphs, tables (same rows and columns) and figures;
  2. content that must be equal in both languages: numbers, citations, table and figure numbers;
  3. figures: every English figure exists and has the same size in pixels as the Vietnamese one;
  4. one-sided edits: a block or a figure changed in one language since the last accepted check, but not in the other;
  5. Vietnamese words left in the English version;
  6. Word files older than the Markdown.
After both versions have been edited and read again, --accept stores the new state.

usage: check_bilingual_sync.py ARTICLE_FOLDER [--accept "reason"] [--verbose]
exit code 0 = in sync, 1 = something to do.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

LEDGER = Path(__file__).resolve().parents[1] / "artifacts" / "bilingual_sync" / "ledger.json"
VN_LETTERS = re.compile(r"[ăâđêôơưĂÂĐÊÔƠƯ\u1ea0-\u1ef9]")
MONTH_NAMES = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
               "November", "December"]
MONTHS = {m: i for i, m in enumerate(MONTH_NAMES, 1)} | {m[:3]: i for i, m in enumerate(MONTH_NAMES, 1)}
MON = "|".join(sorted(MONTHS, key=len, reverse=True))
WORD_NUMBERS_VN = {"một": 1, "hai": 2, "ba": 3, "bốn": 4, "năm": 5, "sáu": 6, "bảy": 7, "tám": 8, "chín": 9, "mười": 10}
WORD_NUMBERS_EN = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
                   "ten": 10}
SUPERSCRIPT = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁻", "0123456789-")


# --------------------------------------------------------------------------- reading
def blocks(path: Path) -> list[dict]:
    """Blocks with their type and section; references and the appendix included."""
    out, section = [], "(đầu bài)"
    for part in re.split(r"\n\s*\n", path.read_text(encoding="utf-8").replace("\r\n", "\n")):
        text = part.strip("\n")
        if not text.strip():
            continue
        heading = re.match(r"(#{1,6}) (.*)", text)
        if heading:
            kind, section = f"heading{len(heading.group(1))}", heading.group(2).strip()
        elif text.lstrip().startswith("|"):
            rows = [r for r in text.splitlines() if r.strip().startswith("|")]
            kind = f"table {len(rows)}x{rows[0].count('|') - 1}"
            if section in ("Trang tiêu đề", "Title page"):
                kind = "title table"  # the Vietnamese page has one more row (the English title)
        elif text.startswith("!["):
            kind = "figure"
        elif re.match(r"\*\*(Bảng|Table|Hình|Figure) ", text):
            kind = "caption"
        elif text.startswith(">"):
            kind = "status"
        else:
            kind = "paragraph"
        out.append({"kind": kind, "text": text, "section": section})
    return out


def digest(text: str) -> str:
    return hashlib.sha256(re.sub(r"\s+", " ", text).strip().encode("utf-8")).hexdigest()[:16]


def file_digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


# --------------------------------------------------------------------------- numbers and citations
def clean(s: str) -> str:
    s = re.sub(r"https?://\S+|doi:\s*\S+", " ", s)
    s = re.sub(r"\]\([^)]*\)", "] ", s)  # file names of pictures
    s = re.sub(r"`[^`]*`", " ", s)  # code, file names, hashes
    return s.translate(SUPERSCRIPT).replace("{,}", ",")


def canonical(token: str) -> str:
    return token if "." in token else str(int(token))


def numbers(text: str, lang: str) -> Counter:
    s = clean(text)
    if lang == "en":
        s = re.sub(r"\b(\d{1,2})–(\d{1,2}) (" + MON + r")\b\.?( 2026)?",
                   lambda m: f" {m[1]} {m[2]} {MONTHS[m[3]]} {m[4] or ''} ", s)
        s = re.sub(r"\b(\d{1,2}) (" + MON + r")\b\.?( 2026)?", lambda m: f" {m[1]} {MONTHS[m[2]]} {m[3] or ''} ", s)
        s = re.sub(r"\b(\d+)(st|nd|rd|th)\b", r"\1", s)
    out = []
    for m in re.finditer(r"\d+(?:[.,]\d+)*", s):
        t = m.group(0)
        thousands, decimal = (".", ",") if lang == "vi" else (",", ".")
        if re.fullmatch(rf"\d{{1,3}}(?:\{thousands}\d{{3}})+(?:\{decimal}\d+)?", t):
            t = t.replace(thousands, "")
        out.append(canonical(t.replace(decimal, ".")))
    return Counter(out)


def number_difference(vi: str, en: str) -> tuple[list[str], list[str]]:
    """Numbers found in one version only; a number written as a word in the other version is accepted."""
    a, b = numbers(vi, "vi"), numbers(en, "en")
    only_vi, only_en = a - b, b - a

    def spelled(text: str, table: dict[str, int]) -> Counter:
        return Counter(str(table[w]) for w in re.findall(r"[^\W\d_]+", text.lower()) if w in table)

    only_vi -= spelled(en, WORD_NUMBERS_EN)
    only_en -= spelled(vi, WORD_NUMBERS_VN)
    return sorted(only_vi.elements()), sorted(only_en.elements())


def citations(text: str) -> Counter:
    return Counter(re.findall(r"\[(\d{1,2})\]", re.sub(r"`[^`]*`", " ", text)))


# --------------------------------------------------------------------------- check
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--accept", metavar="REASON", default=None, help="store the current state as synchronised")
    parser.add_argument("--ledger", type=Path, default=LEDGER)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()
    files = {"vi": args.folder / "MANUSCRIPT.md", "en": args.folder / "MANUSCRIPT_EN.md"}
    doc = {k: blocks(p) for k, p in files.items()}
    old = json.loads(args.ledger.read_text(encoding="utf-8")) if args.ledger.is_file() else None
    todo: list[str] = []

    kinds = {k: [b["kind"] for b in d] for k, d in doc.items()}
    if kinds["vi"] != kinds["en"]:
        for i, (a, b) in enumerate(zip(doc["vi"], doc["en"])):
            if a["kind"] != b["kind"]:
                todo.append(f"Cấu trúc lệch từ khối {i + 1}: bản Việt là {a['kind']} (mục “{a['section']}”), "
                            f"bản Anh là {b['kind']} (mục “{b['section']}”).")
                break
        else:
            todo.append(f"Số khối khác nhau: bản Việt {len(doc['vi'])}, bản Anh {len(doc['en'])}.")
    pairs = list(zip(doc["vi"], doc["en"]))

    accepted = {tuple(x) for x in old["accepted_number_differences"]} if old else set()
    differences = []
    for i, (a, b) in enumerate(pairs):
        if a["kind"] == "status":
            continue
        only_vi, only_en = number_difference(a["text"], b["text"])
        if only_vi or only_en:
            key = (digest(a["text"]), digest(b["text"]))
            differences.append(key)
            if key not in accepted:
                todo.append(f"Số khác nhau, mục “{a['section']}”, khối {i + 1}: chỉ bản Việt {only_vi}; chỉ bản Anh {only_en}.\n"
                            f"      “{a['text'][:90]}…”")
        if a["kind"] == b["kind"] and citations(a["text"]) != citations(b["text"]):
            todo.append(f"Trích dẫn khác nhau, mục “{a['section']}”, khối {i + 1}.")
        leftover = [w for w in re.findall(r"[^\W\d_]+", re.sub(r"`[^`]*`", " ", b["text"])) if VN_LETTERS.search(w)]
        if leftover and not re.match(r"\[\d+\]", b["text"]):
            todo.append(f"Còn chữ tiếng Việt trong bản Anh, mục “{b['section']}”: {' '.join(leftover[:8])}")

    figures = []
    for (a, b) in pairs:
        if a["kind"] == b["kind"] == "figure":
            paths = [args.folder / re.search(r"\]\(([^)]+)\)", x["text"]).group(1) for x in (a, b)]
            missing = [p.name for p in paths if not p.is_file()]
            if missing:
                todo.append(f"Thiếu tệp hình: {missing}")
                continue
            figures.append({"vi": paths[0].name, "en": paths[1].name, "vi_hash": file_digest(paths[0]),
                            "en_hash": file_digest(paths[1])})
            from PIL import Image

            sizes = [Image.open(p).size for p in paths]
            if sizes[0] != sizes[1]:
                todo.append(f"Hình khác cỡ: {paths[0].name} {sizes[0]} và {paths[1].name} {sizes[1]}.")
            if figures[-1]["vi_hash"] == figures[-1]["en_hash"]:
                todo.append(f"Bản Anh đang dùng nguyên hình tiếng Việt: {paths[0].name}")

    both_changed = 0
    if old:
        seen = {tuple(x) for x in old["pairs"]}
        vi_known, en_known = {x[0] for x in seen}, {x[1] for x in seen}
        for i, (a, b) in enumerate(pairs):
            if a["kind"] == "status":
                continue
            key = (digest(a["text"]), digest(b["text"]))
            if key in seen:
                continue
            vi_new, en_new = key[0] not in vi_known, key[1] not in en_known
            if vi_new and en_new:
                both_changed += 1
                if args.verbose:
                    print(f"  cả hai bản đều sửa, mục “{a['section']}”, khối {i + 1}")
            elif vi_new or en_new:
                side, other = ("Việt", "Anh") if vi_new else ("Anh", "Việt")
                todo.append(f"Chỉ bản {side} đã sửa, chưa cập nhật bản {other}: mục “{a['section']}”, khối {i + 1}.\n"
                            f"      “{(a if vi_new else b)['text'][:90]}…”")
        stored = {f["vi"]: f for f in old["figures"]}
        for f in figures:
            g = stored.get(f["vi"])
            if g and g["vi_hash"] != f["vi_hash"] and g["en_hash"] == f["en_hash"]:
                todo.append(f"Hình tiếng Việt {f['vi']} đã đổi, hình tiếng Anh {f['en']} chưa dựng lại.")
    elif not args.accept:
        todo.append("Chưa có mốc đồng bộ nào; chạy lại với --accept sau khi đã rà hai bản.")

    warnings = []
    for lang, pattern in (("vi", "*v0.xx.docx"), ("en", "*v0.xx_EN.docx")):
        for word in args.folder.glob(pattern):
            if word.stat().st_mtime < files[lang].stat().st_mtime:
                warnings.append(f"Word cũ hơn Markdown: {word.name}")

    print(f"bản Việt {len(doc['vi'])} khối, bản Anh {len(doc['en'])} khối, {len(figures)} cặp hình; "
          f"mốc đồng bộ gần nhất: {old['accepted_at'] if old else 'chưa có'}")
    if both_changed:
        print(f"{both_changed} khối được sửa ở cả hai bản từ mốc đó")
    for w in warnings:
        print("CHÚ Ý:", w)
    if args.accept:
        blocking = [t for t in todo if not t.startswith(("Chỉ bản", "Số khác nhau", "Hình tiếng Việt"))]
        if blocking:
            print("KHÔNG GHI MỐC, còn lỗi:\n- " + "\n- ".join(blocking))
            sys.exit(1)
        args.ledger.parent.mkdir(parents=True, exist_ok=True)
        args.ledger.write_text(json.dumps({
            "accepted_at": datetime.now().isoformat(timespec="seconds"), "reason": args.accept,
            "pairs": [[digest(a["text"]), digest(b["text"])] for a, b in pairs],
            "accepted_number_differences": [list(d) for d in differences], "figures": figures},
            ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"Đã ghi mốc đồng bộ: {args.ledger}")
        return
    if todo:
        print("CHƯA ĐỒNG BỘ:\n- " + "\n- ".join(todo))
        sys.exit(1)
    print("ĐỒNG BỘ")


if __name__ == "__main__":
    main()
