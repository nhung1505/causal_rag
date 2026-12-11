"""Sửa lỗi tách điều của data/1_raw_data.json cho pipeline v2. Dữ liệu v1 giữ nguyên.

Lỗi đã biết (đối chiếu bằng tools/data_quality/check_raw_against_source.py): tiêu đề Điều 317 trong văn bản
hợp nhất 135/VBHN-VPQH viết bằng "Ð" (U+00D0) thay cho "Đ" (U+0110), nên toàn bộ Điều 317 bị gộp vào nội dung
Điều 316.

Cách sửa tổng quát:
  * đổi U+00D0 thành U+0110 trong tiêu đề và nội dung;
  * tách mọi tiêu đề "Điều N." nằm giữa nội dung của một điều khác (N chưa có trong dữ liệu) thành bản ghi riêng;
  * gán lại quy tắc v1 mang mã điều bị gộp cho điều có một khoản chứa cả điều kiện lẫn hệ quả của quy tắc.
"""
from __future__ import annotations

import re
import unicodedata

ETH = "\u00d0"  # Ð, trông giống Đ (U+0110)
HEADING = re.compile(r"(?m)^Điều (\d+)\.\s*([^\n]*)$")
REPEALED = re.compile(r"\(được bãi bỏ\)")
SPLIT_NOTE = "tách khỏi nội dung Điều {source}"


def _norm(text: str) -> str:
    text = unicodedata.normalize("NFC", text or "")
    text = re.sub(r"\[\d+\]", "", text)
    return re.sub(r"\s+", " ", text).strip().lower().rstrip(":;. ")


def fix_raw_articles(raw: list[dict]) -> tuple[list[dict], list[dict]]:
    """Trả về (bản ghi đã sửa, sắp theo mã điều; nhật ký sửa)."""
    ids = {int(a["article_id"]) for a in raw}
    fixed: list[dict] = []
    log: list[dict] = []
    for article in raw:
        a = dict(article)
        source = int(a["article_id"])
        for key in ("article_title", "content"):
            if ETH in a[key]:
                a[key] = a[key].replace(ETH, "Đ")
                log.append({"article": source, "fix": f"thay U+00D0 bằng U+0110 trong {key}"})
        cuts = [m for m in HEADING.finditer(a["content"])
                if m.start() > 0 and int(m.group(1)) != source and int(m.group(1)) not in ids]
        if not cuts:
            fixed.append(a)
            continue
        content = a["content"]
        fixed.append({**a, "content": content[:cuts[0].start()].rstrip() + "\n"})
        ends = [m.start() for m in cuts[1:]] + [len(content)]
        for m, end in zip(cuts, ends):
            number, title, segment = int(m.group(1)), m.group(2).strip(), content[m.start():end]
            if REPEALED.search(title):
                # điều đã bãi bỏ chỉ còn dòng tiêu đề: bỏ khỏi nội dung, không tạo bản ghi
                log.append({"article": number, "fix": f"bỏ dòng tiêu đề điều đã bãi bỏ khỏi nội dung Điều {source}",
                            "removed_text": segment.strip()})
                continue
            ids.add(number)
            fixed.append({**a, "article_id": type(article["article_id"])(number), "article_title": title,
                          "content": segment.rstrip() + "\n"})
            log.append({"article": number, "fix": SPLIT_NOTE.format(source=source), "title": title})
    fixed.sort(key=lambda r: int(r["article_id"]))
    return fixed, log


def _khoan_blocks(content: str) -> list[str]:
    return re.split(r"(?<=[.:;]) (?=\d+\. )", _norm(content))


def fix_v1_rules(v1: list[dict], raw_fixed: list[dict], raw_log: list[dict]) -> tuple[list[dict], list[dict]]:
    """Gán lại quy tắc v1 của điều bị gộp. Trả về (quy tắc v1 đã sửa, nhật ký)."""
    split: dict[int, list[int]] = {}
    for entry in raw_log:
        m = re.match(SPLIT_NOTE.format(source=r"(\d+)") + "$", entry["fix"])
        if m:
            split.setdefault(int(m.group(1)), []).append(entry["article"])
    if not split:
        return v1, []
    by_id = {int(a["article_id"]): a for a in raw_fixed}
    blocks = {aid: _khoan_blocks(by_id[aid]["content"]) for src, parts in split.items() for aid in (src, *parts)}
    out: list[dict] = []
    log: list[dict] = []
    for rule in v1:
        source = int(rule["article_id"])
        if source not in split:
            out.append(rule)
            continue
        cond, eff = _norm(rule.get("condition", "")), _norm(rule.get("effect", ""))
        owners = [aid for aid in (source, *split[source]) if any(cond in b and eff in b for b in blocks[aid])]
        if len(owners) == 1 and owners[0] != source:
            target = owners[0]
            new = dict(rule)
            new["article_id"] = type(rule["article_id"])(target)
            new["article_title"] = by_id[target]["article_title"]
            new["content"] = by_id[target]["content"]
            out.append(new)
            log.append({"v1_rule": str(rule["index"]), "from": source, "to": target})
        else:
            out.append(rule)
            if len(owners) != 1:
                log.append({"v1_rule": str(rule["index"]), "from": source, "to": None,
                            "note": f"không xác định được điều sở hữu ({owners})"})
    return out, log
