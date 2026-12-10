#!/usr/bin/env python3
"""Đối chiếu data/1_raw_data.json với văn bản hợp nhất 135/VBHN-VPQH (data/raw/135-vbhn-vpqh.pdf).

Kiểm tra:
  1. Điều nào có tiêu đề trong PDF mà không có trong dữ liệu, và ngược lại.
  2. Chương hoặc điều nào được ghi "(được bãi bỏ)", kèm chú thích nêu văn bản bãi bỏ.
  3. Với mỗi điều trong dữ liệu: tỉ lệ token của nội dung có mặt trong đoạn tương ứng của PDF.
     Tỉ lệ thấp nghĩa là nội dung trong dữ liệu không thuộc điều đó (ví dụ bị gộp từ điều khác).
  4. Tiêu đề điều viết bằng ký tự lạ (Ð U+00D0 thay cho Đ U+0110), loại lỗi làm tách điều sai.

Chỉ chạy trên macOS: văn bản PDF được trích bằng PDFKit qua osascript.
Chạy: .venv-v2/bin/python tools/data_quality/check_raw_against_source.py [--output data_quality/source_check.json]
"""
from __future__ import annotations

import argparse
import collections
import json
import re
import subprocess
import tempfile
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HEADING = re.compile(r"(?m)^([ĐÐ])iều (\d+)\.(\d*)\s*([^\n]*)")
REPEALED_CHAPTER = re.compile(r"(?m)^Chương ([IVXLC]+?)(\d+)\s*\(được bãi bỏ\)")
JXA = """
ObjC.import("PDFKit");
var doc = $.PDFDocument.alloc.initWithURL($.NSURL.fileURLWithPath("{pdf}"));
var parts = [];
for (var i = 0; i < doc.pageCount; i++) {{ parts.push(ObjC.unwrap(doc.pageAtIndex(i).string)); }}
$.NSString.alloc.initWithUTF8String(parts.join("\\n")).writeToFileAtomicallyEncodingError("{out}", true, $.NSUTF8StringEncoding, null);
"""


def pdf_text(pdf: Path) -> str:
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "source.txt"
        subprocess.run(["osascript", "-l", "JavaScript", "-e", JXA.format(pdf=pdf.resolve(), out=out)],
                       check=True, capture_output=True)
        return unicodedata.normalize("NFC", out.read_text(encoding="utf-8"))


def footnote(text: str, number: str) -> str:
    match = re.search(rf"(?m)^{number} ([^\n]*(?:\n(?![\d<]|Điều|Chương)[^\n]*)*)", text)
    return " ".join(match.group(1).split()) if match else ""


def tokens(text: str) -> collections.Counter:
    return collections.Counter(re.findall(r"[^\W_]+", re.sub(r"\[\d+\]", " ", text).lower()))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pdf", default=str(ROOT / "data/raw/135-vbhn-vpqh.pdf"))
    parser.add_argument("--raw", default=str(ROOT / "data/1_raw_data.json"))
    parser.add_argument("--min-recall", type=float, default=0.95)
    parser.add_argument("--output", default="")
    args = parser.parse_args()

    text = pdf_text(Path(args.pdf))
    raw = {int(a["article_id"]): {k: unicodedata.normalize("NFC", v) if isinstance(v, str) else v
                                  for k, v in a.items()}
           for a in json.loads(Path(args.raw).read_text(encoding="utf-8"))}

    # Chú thích có thể trích "Điều N" của văn bản khác ở đầu dòng. Chỉ nhận tiêu đề có số điều
    # tăng dần và nhảy không quá 25 (khoảng trống lớn nhất là Chương XII, Điều 90–107).
    heads, last = [], 0
    for m in HEADING.finditer(text):
        number = int(m.group(2))
        if last < number <= last + 25:
            heads.append((number, m.start(), m.group(1), m.group(3), m.group(4).strip()))
            last = number
    segments, first = {}, {}
    for (number, start, letter, note, title), nxt in zip(heads, heads[1:] + [(None, len(text), "", "", "")]):
        if number not in segments:
            segments[number] = text[start:nxt[1]]
            first[number] = (letter, note, title)

    repealed = []
    for m in REPEALED_CHAPTER.finditer(text):
        repealed.append({"unit": f"Chương {m.group(1)}", "footnote": footnote(text, m.group(2))})
    for number, (letter, note, title) in sorted(first.items()):
        if "bãi bỏ" in title:
            repealed.append({"unit": f"Điều {number}", "footnote": footnote(text, note) if note else ""})

    odd_letters = [{"article": n, "heading": f"{v[0]}iều {n}. {v[2][:60]}"} for n, v in sorted(first.items()) if v[0] != "Đ"]
    low_recall = []
    for number, article in sorted(raw.items()):
        source = tokens(segments.get(number, ""))
        own = tokens(article["content"])
        recall = sum(min(c, source[w]) for w, c in own.items()) / max(1, sum(own.values()))
        if recall < args.min_recall:
            low_recall.append({"article": number, "recall": round(recall, 3),
                               "raw_chars": len(article["content"]), "source_chars": len(segments.get(number, ""))})

    report = {
        "source_pdf": str(Path(args.pdf).relative_to(ROOT)) if Path(args.pdf).is_relative_to(ROOT) else args.pdf,
        "articles_in_source": len(segments),
        "articles_in_raw": len(raw),
        "in_source_not_raw": sorted(set(segments) - set(raw)),
        "in_raw_not_source": sorted(set(raw) - set(segments)),
        "repealed_units": repealed,
        "headings_with_non_standard_D": odd_letters,
        "raw_articles_with_low_recall": low_recall,
    }
    print(f"Điều có tiêu đề trong PDF: {report['articles_in_source']} | trong dữ liệu: {report['articles_in_raw']}")
    print(f"Có trong PDF, không có trong dữ liệu: {report['in_source_not_raw']}")
    print(f"Có trong dữ liệu, không có trong PDF: {report['in_raw_not_source']}")
    for item in repealed:
        print(f"Bãi bỏ: {item['unit']}: {item['footnote'][:150]}")
    for item in odd_letters:
        print(f"Tiêu đề dùng ký tự lạ: {item['heading']}")
    for item in low_recall:
        print(f"Nội dung lệch nguồn (token có trong PDF < {args.min_recall:.0%}): {item}")
    if args.output:
        Path(args.output).write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
