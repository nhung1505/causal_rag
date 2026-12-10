"""Phân tích cấu trúc khoản/điểm của điều luật BLHS và định vị nguồn của mỗi quy tắc.

Văn bản trong data/1_raw_data.json có dạng:
    Điều 134. Tội cố ý gây thương tích ...
    1. Người nào cố ý ... thuộc một trong các trường hợp sau đây, thì bị phạt ...:
    a) Dùng vũ khí, ...;
    ...
    2. Phạm tội thuộc một trong các trường hợp sau đây, thì bị phạt tù từ 02 năm đến 06 năm:
Chú thích hợp nhất dạng [123] được loại bỏ khi so khớp.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

FOOTNOTE = re.compile(r"\[\d+\]")
KHOAN_RE = re.compile(r"^\s*(\d+)(?:\[\d+\])?\.(?:\[\d+\])?\s+(.*)$")
POINT_RE = re.compile(r"^\s*([a-zđ])(?:\[\d+\])?\)(?:\[\d+\])?\s*(.*)$")


def norm(s: str) -> str:
    s = unicodedata.normalize("NFC", FOOTNOTE.sub("", s or ""))
    s = re.sub(r"\s+", " ", s).strip().lower()
    return s.rstrip(" :;.,")


@dataclass
class Point:
    letter: str
    text: str


@dataclass
class Khoan:
    number: int
    head: str                      # câu dẫn của khoản
    points: list[Point] = field(default_factory=list)

    @property
    def is_list_head(self) -> bool:
        h = norm(self.head)
        return bool(re.search(r"(sau đây|như sau)$", h)) or self.head.rstrip().endswith(":")

    @property
    def penalty(self) -> str:
        """Phần 'thì bị phạt ...' của câu dẫn (rỗng nếu không có)."""
        m = re.search(r"thì (bị|còn bị|có thể bị)?\s*(.*)$", FOOTNOTE.sub("", self.head))
        return m.group(0) if m else ""


@dataclass
class Article:
    article_id: int
    title: str
    preamble: list[str]
    khoans: list[Khoan]

    @property
    def is_offense(self) -> bool:
        return self.title.lower().startswith("tội ")

    def khoan(self, n: int) -> Khoan | None:
        return next((k for k in self.khoans if k.number == n), None)


def parse_article(article_id: int, title: str, content: str) -> Article:
    title, content = unicodedata.normalize("NFC", title or ""), unicodedata.normalize("NFC", content or "")
    lines = [l for l in (content or "").split("\n") if l.strip()]
    if lines and lines[0].lower().startswith("điều "):
        lines = lines[1:]
    pre, khoans = [], []
    cur: Khoan | None = None
    for line in lines:
        if re.match(r"^\s*(Chương [IVXLC]+|Mục \d+)\b", line):
            break  # tiêu đề chương/mục của phần sau bị dính vào cuối điều
        mk, mp = KHOAN_RE.match(line), POINT_RE.match(line)
        if mk:
            cur = Khoan(int(mk.group(1)), mk.group(2).strip())
            khoans.append(cur)
        elif mp and cur is not None:
            cur.points.append(Point(mp.group(1), mp.group(2).strip()))
        elif mp and cur is None:
            # điều không đánh số khoản nhưng có điểm (ví dụ Điều 51 cũ)
            cur = Khoan(0, " ".join(pre))
            khoans.append(cur)
            cur.points.append(Point(mp.group(1), mp.group(2).strip()))
        elif cur is None:
            pre.append(line.strip())
        else:
            if cur.points:
                cur.points[-1].text += " " + line.strip()
            else:
                cur.head += " " + line.strip()
    if not khoans and pre:
        # điều chỉ có một đoạn, không đánh số khoản: coi là khoản 1
        khoans = [Khoan(1, " ".join(pre))]
        pre = []
    return Article(article_id, FOOTNOTE.sub("", title).strip(), pre, khoans)


@dataclass
class Location:
    khoan: int | None
    point: str | None
    kind: str          # POINT_EXACT | POINT_FUZZY | KHOAN_HEAD | PREAMBLE | UNLOCATED
    score: float


def _overlap(a: str, b: str) -> float:
    ta, tb = set(re.findall(r"\w+", a)), set(re.findall(r"\w+", b))
    return len(ta & tb) / max(1, len(ta))


def locate(article: Article, condition: str, effect: str) -> Location:
    c = re.sub(r"^[a-zđ]\)\s*", "", norm(condition))
    e = norm(effect)
    e_core = re.sub(r"^(thì |còn |có thể |)*(bị |được |)", "", e)[:40]
    best = Location(None, None, "UNLOCATED", 0.0)
    for k in article.khoans:
        k_ok = bool(e_core) and e_core in norm(k.head)
        for p in k.points:
            pt = norm(p.text)
            if c == pt:
                # ưu tiên điểm có khoản chứa đúng khung hình phạt
                score = 2.0 + (1.0 if k_ok else 0.0)
                if score > best.score:
                    best = Location(k.number, p.letter, "POINT_EXACT", score)
            else:
                s = _overlap(c, pt) + (0.3 if k_ok else 0.0)
                if s > best.score and s >= 0.75:
                    best = Location(k.number, p.letter, "POINT_FUZZY", s)
        s = _overlap(c, norm(k.head)) + (0.3 if k_ok else 0.0)
        if s > best.score and s >= 0.7:
            best = Location(k.number, None, "KHOAN_HEAD", s)
    if best.kind == "UNLOCATED" and article.preamble:
        s = _overlap(c, norm(" ".join(article.preamble)))
        if s >= 0.6:
            best = Location(None, None, "PREAMBLE", s)
    return best
