"""Flag AI-writing tells in Vietnamese or English academic prose (style rule D-229).

usage: check_ai_style.py FILE [--lang vi|en] [--json OUT] [--all]

FILE may be Markdown, plain text or .docx (document text is read from word/document.xml). Fenced code, inline code
and URLs are ignored. Findings:
  error   cliché or inflated words, empty trailing clauses, prompt leftovers ("Dưới đây là", "Tóm lại", "In
          conclusion"), em dash joining clauses, Markdown symbols left in a .docx, contrast template used more than three times
  warn    contrast template ("không chỉ … mà còn", "not only … but also"), straight double quotes in prose, bold
          inside a paragraph, list item that opens with a bold label, sentence-initial connector used > 2 times,
          hedged or evaluative words that need a number or a test behind them
  info    paragraphs whose sentences all have about the same length (coefficient of variation < 0.25)
Exit code 1 when any error is found. The lists are a screen, not a verdict: every hit is read in context.
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

VI_ERROR = ["hành trình", "khám phá", "then chốt", "định hình", "đa dạng", "phong phú", "nổi bật", "vượt trội",
            "đột phá", "toàn diện", "mạnh mẽ", "hứa hẹn", "triển vọng", "ngày càng", "đóng vai trò quan trọng",
            "đóng vai trò then chốt", "thời đại số", "trong thời đại", "bối cảnh hiện nay", "không thể phủ nhận",
            "vô cùng", "cực kỳ", "chìa khóa", "bức tranh toàn cảnh", "sâu sắc", "góp phần khẳng định",
            "góp phần nâng cao", "cho thấy tầm quan trọng", "mở ra hướng", "mở ra triển vọng", "minh chứng cho",
            "dưới đây là", "sau đây là", "tóm lại", "nhìn chung", "điều thú vị là", "đáng kinh ngạc"]
VI_WARN = ["tiềm năng", "đáng kể", "tối ưu", "góp phần", "khẳng định", "quan trọng", "hiệu quả cao", "rõ rệt",
           "đáng chú ý", "nổi trội", "linh hoạt", "hiện đại", "tiên tiến", "vượt bậc"]
VI_OPENERS = ["Ngoài ra", "Bên cạnh đó", "Hơn nữa", "Đặc biệt", "Đáng chú ý", "Có thể thấy", "Nhìn chung", "Như vậy",
              "Tóm lại", "Nói cách khác", "Trên thực tế", "Thực tế cho thấy", "Điều này cho thấy", "Điều này",
              "Qua đó", "Do đó", "Vì vậy", "Tuy nhiên", "Mặt khác", "Đây là", "Đây chỉ là", "Kết quả này"]
VI_CONTRAST = [r"không chỉ\b.{0,120}?\bmà còn", r"(?:đây|điều này)?\s*không phải (?:là )?.{0,80}?,?\s*mà là",
               r",\s*(?:chứ )?không phải (?:là )?(?:một |các |những )?"]
EN_ERROR = ["delve", "crucial", "pivotal", "landscape", "realm", "tapestry", "underscore", "showcase", "leverage",
            "seamless", "holistic", "comprehensive", "groundbreaking", "cutting-edge", "meticulous", "intricate",
            "foster", "navigate", "navigating", "shed light", "pave the way", "paves the way", "a testament to",
            "it is worth noting", "it is important to note", "plays a crucial role", "plays a pivotal role",
            "plays a vital role", "in today's", "ever-evolving", "game-changer", "unlock", "harness", "elevate",
            "streamline", "in conclusion", "in summary", "to sum up", "embark", "unveil", "vibrant", "bustling"]
EN_WARN = ["robust", "novel", "state-of-the-art", "significant", "significantly", "notable", "remarkable",
           "substantial", "effective", "efficient", "powerful", "promising", "valuable", "key", "essential"]
EN_OPENERS = ["Moreover", "Furthermore", "Additionally", "Notably", "Importantly", "Interestingly", "Overall",
              "However", "Thus", "Therefore", "In addition", "Consequently", "Indeed", "Hence"]
EN_CONTRAST = [r"\bnot only\b.{0,120}?\bbut also\b", r"\bnot (?:just|merely)\b.{0,80}?\bbut\b",
               r"\bit is not\b.{0,80}?,\s*but\b", r",\s*not (?:a|an|the|as)\b", r"\brather than\b"]
CAPTION = re.compile(r"^\*\*(Bảng|Hình|Table|Figure|Fig\.)\b")


def read_lines(path: Path) -> tuple[list[str], bool]:
    if path.suffix.lower() == ".docx":
        xml = zipfile.ZipFile(path).read("word/document.xml").decode("utf-8")
        paras = []
        for p in re.findall(r"<w:p[ >].*?</w:p>", xml, flags=re.S):
            text = "".join(re.findall(r"<w:t(?: [^>]*)?>([^<]*)</w:t>", p))
            paras.append(text.replace("&amp;", "&").replace("&lt;", "<").replace("&gt;", ">")
                         .replace("&quot;", '"').replace("&apos;", "'"))
        return paras, True
    return path.read_text(encoding="utf-8").splitlines(), False


def strip_code(line: str) -> str:
    line = re.sub(r"`[^`]*`", " ", line)
    line = re.sub(r"https?://\S+", " ", line)
    line = re.sub(r"!\[[^\]]*\]\([^)]*\)", " ", line)
    return line


def sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?;])\s+(?=[A-ZÀ-Ỹ\d“(])", text)
    return [p for p in parts if len(p.split()) >= 3]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("file", type=Path)
    parser.add_argument("--lang", choices=["vi", "en"], default="vi")
    parser.add_argument("--json", type=Path)
    parser.add_argument("--all", action="store_true", help="also print info findings")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    lines, is_docx = read_lines(args.file)
    err_words, warn_words = (VI_ERROR, VI_WARN) if args.lang == "vi" else (EN_ERROR, EN_WARN)
    openers = VI_OPENERS if args.lang == "vi" else EN_OPENERS
    contrast = VI_CONTRAST if args.lang == "vi" else EN_CONTRAST
    findings = []
    opener_hits = defaultdict(list)
    contrast_hits = []
    in_code = False

    def add(sev, ln, kind, text):
        findings.append({"severity": sev, "line": ln, "kind": kind, "text": text[:160]})

    for ln, raw in enumerate(lines, 1):
        if raw.strip().startswith("```"):
            in_code = not in_code
            continue
        if in_code or not raw.strip():
            continue
        line = strip_code(raw)
        low = line.lower()
        is_table = line.lstrip().startswith("|")
        is_heading = line.lstrip().startswith("#")
        for w in err_words:
            for m in re.finditer(r"(?<![\wÀ-ỹ])" + re.escape(w) + r"(?![\wÀ-ỹ])", low):
                add("error", ln, f"từ sáo rỗng: “{w}”", line[max(0, m.start() - 50): m.end() + 50])
        for w in warn_words:
            for m in re.finditer(r"(?<![\wÀ-ỹ])" + re.escape(w) + r"(?![\wÀ-ỹ])", low):
                add("warn", ln, f"cần số hoặc kiểm định đi kèm: “{w}”", line[max(0, m.start() - 50): m.end() + 50])
        for pat in contrast:
            for m in re.finditer(pat, low):
                contrast_hits.append(ln)
                add("warn", ln, "khuôn tương phản", line[max(0, m.start() - 20): m.end() + 20])
        # em dash joining clauses (a table cell holding only a dash is fine)
        cells = [c.strip() for c in line.split("|")] if is_table else [line]
        for c in cells:
            if c != "—" and re.search(r"[\wÀ-ỹ)\]%]\s*—\s*[\wÀ-ỹ(\[]", c):
                add("error", ln, "gạch ngang dài nối ý", c)
        if not is_table and "doi" not in low and not re.search(r"\b10\.\d{4,9}/", line) and re.search(r"[A-Za-zÀ-ỹ]/\d|\d/[A-Za-zÀ-ỹ]", line):
            add("info", ln, "viết tắt bằng dấu gạch chéo (ví dụ “ảnh/37”)", line)
        if not is_table and not is_heading:
            for s in sentences(line):
                if len(s.split()) > 55 or s.count(";") >= 3:
                    add("info", ln, f"câu rất dài ({len(s.split())} từ, {s.count(';')} dấu chấm phẩy)", s)
        if not is_table and re.search(r'"[^"\n]{2,}"', line):
            add("warn", ln, "dấu nháy thẳng", line)
        if not is_heading and "**" in line and not CAPTION.match(line.strip()):
            add("warn", ln, "in đậm trong đoạn", line)
        if re.match(r"^\s*(?:[-*+]|\d+\.)\s+\*\*[^*]+\*\*\s*[:：]", line):
            add("warn", ln, "danh sách mở đầu bằng nhãn in đậm", line)
        if is_docx and re.search(r"\*\*|^#{1,6}\s|^>\s", raw):
            add("error", ln, "ký hiệu Markdown còn sót", raw)
        if not is_table and not is_heading:
            for s in sentences(line):
                for o in openers:
                    if re.match(re.escape(o) + r"\b", s.strip(" *_“(")):
                        opener_hits[o].append(ln)
            sents = sentences(line)
            if len(sents) >= 4:
                lens = [len(s.split()) for s in sents]
                cv = statistics.pstdev(lens) / statistics.mean(lens)
                if cv < 0.25:
                    add("info", ln, f"nhịp câu đều (CV {cv:.2f}, {len(sents)} câu)", line)
    for o, hits in opener_hits.items():
        if len(hits) > 2:
            add("warn", hits[0], f"từ nối đầu câu “{o}” dùng {len(hits)} lần (dòng {', '.join(map(str, hits))})", o)
    if len(contrast_hits) > 3:
        add("error", contrast_hits[0], f"khuôn tương phản dùng {len(contrast_hits)} lần; giữ ít nhất có thể",
            ", ".join(map(str, contrast_hits)))

    count = Counter(f["severity"] for f in findings)
    print(f"{args.file} ({args.lang}): {count.get('error', 0)} lỗi, {count.get('warn', 0)} cảnh báo, "
          f"{count.get('info', 0)} ghi chú")
    for sev in ("error", "warn", "info"):
        if sev == "info" and not args.all:
            continue
        sel = [f for f in findings if f["severity"] == sev]
        if sel:
            print(f"\n== {sev.upper()} ==")
            for f in sorted(sel, key=lambda f: f["line"]):
                print(f"- dòng {f['line']}: {f['kind']} | {f['text']}")
    if args.json:
        args.json.write_text(json.dumps(findings, ensure_ascii=False, indent=1), encoding="utf-8")
    sys.exit(1 if count.get("error") else 0)


if __name__ == "__main__":
    main()
