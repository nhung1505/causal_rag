#!/usr/bin/env python3
"""Dựng bộ quy tắc v2 (Việc 2) một cách tất định, không gọi LLM.

Đầu vào : data/1_raw_data.json, data/blhs_rules_final_all_normalized.json (v1, chỉ đọc)
          Trước khi dựng, raw_fixes.py sửa lỗi tách điều trong bộ nhớ (Điều 317 bị gộp vào Điều 316) và
          gán lại các quy tắc v1 tương ứng. Hai file đầu vào không bị sửa.
Đầu ra  : data/v2/raw_articles_v2.json (dữ liệu thô đã sửa, cùng định dạng 1_raw_data.json)
          data/v2/blhs_rules_v2.json   (CausalRule chuẩn: nhiều điều kiện, ngoại lệ, tình thái)
          data/v2/events_v2.json        (danh mục sự kiện)
          data/v2/build_report.json     (thống kê, truy vết v1 -> v2, nhật ký sửa đầu vào)

Thay đổi chính so với v1
------------------------
Phần các tội phạm (điều có tiêu đề "Tội ..."), dựng lại từ cấu trúc khoản/điểm của văn bản luật:
  * Phép hội ngầm định: [hành vi của Tội X] ∧ [tình tiết] -> [thuộc khoản k Điều X].
    (v1: [tình tiết] -> [khung] nên "Có tổ chức" kích hoạt khung của mọi tội.)
  * Khung hình phạt có ngoại lệ: [thuộc khoản k] -> [áp dụng khung khoản k],
    trừ khi thuộc một khoản nặng hơn của cùng điều (so mức tối đa theo Điều 9).
  * Điểm liệt kê "các hành vi sau đây" ở khoản 1 -> phép tuyển sinh ra [hành vi của Tội X].
  * Giải tham chiếu "khoản/điểm ... Điều này", "Điều N của Bộ luật này".
  * "nếu không thuộc trường hợp quy định tại các điều ..." -> ngoại lệ [phạm tội theo Điều N].
  * Khoản pháp nhân thương mại: thêm điều kiện [là pháp nhân thương mại], chủ thể đúng,
    ngoại lệ theo bậc; bỏ quy tắc chỉ có câu dẫn "bị phạt như sau:".
  * Bổ sung các điểm có trong luật mà v1 bỏ sót.
Phần chung và các quy tắc không dựng lại được: giữ quy tắc v1, nhưng
  * tách tình thái "có thể" thành sự kiện riêng (…__co_the),
  * tách phạm vi "về tội X" khỏi sự kiện chung (ví dụ "Không chịu TNHS về tội không tố giác"),
  * đổi sự kiện có "Điều này/tội này" dùng chung giữa nhiều điều thành sự kiện theo điều,
  * bỏ ký hiệu điểm "a)" đầu điều kiện.
Giới hạn còn lại (ghi trong báo cáo): phép tuyển "hoặc" bên trong một điểm chưa tách.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from article_structure import Article, Khoan, locate, norm, parse_article  # noqa: E402
from raw_fixes import fix_raw_articles, fix_v1_rules  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "1_raw_data.json"
V1 = ROOT / "data" / "blhs_rules_final_all_normalized.json"
OUT = ROOT / "data" / "v2"
VERSION = "v2.0-structural"
VI_LETTERS = list("abcdđeghiklmnopqrstuvxy")

# ------------------------------------------------------------------ tiện ích


def nfc(obj):
    """Chuẩn hóa Unicode NFC mọi chuỗi (382/406 điều trong dữ liệu thô không ở dạng NFC)."""
    if isinstance(obj, str):
        return unicodedata.normalize("NFC", obj)
    if isinstance(obj, list):
        return [nfc(x) for x in obj]
    if isinstance(obj, dict):
        return {k: nfc(v) for k, v in obj.items()}
    return obj


def slug(s: str, n: int = 60) -> str:
    s = s.replace("đ", "d").replace("Đ", "D")
    s = unicodedata.normalize("NFD", s)
    s = "".join(c for c in s if unicodedata.category(c) != "Mn").lower()
    s = re.sub(r"[^a-z0-9]+", "_", s).strip("_")
    return s[:n].rstrip("_")


def cap(s: str) -> str:
    s = re.sub(r"\s+", " ", s).strip().rstrip(" ;:,.")
    return s[:1].upper() + s[1:] if s else s


def lowerfirst(s: str) -> str:
    return s[:1].lower() + s[1:] if s else s


def strip_letter(s: str) -> str:
    return re.sub(r"^\s*[a-zđ]\)(\[\d+\])?\s*", "", s or "")


def clean(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"\[\d+\]", "", strip_letter(s))).strip().rstrip(" ;:,.")


def modality_of(text: str) -> str:
    t = norm(text)
    if re.search(r"\bcó thể\b", t):
        return "POSSIBLE_GRANTED" if re.search(r"có thể (được|quyết định|xét|miễn|giảm|hoãn|tạm|tha|xóa|cho)", t) else "POSSIBLE_IMPOSED"
    if re.search(r"^(không được|cấm)\b", t):
        return "PROHIBITED"
    if re.search(r"(được xác định là|xác định đây là|là tình tiết|được coi là|^là )", t):
        return "DEFINITIONAL"
    if re.search(r"^(đương nhiên )?được\b", t) or re.search(r"\bthì được\b", t):
        return "GRANTED"
    if re.search(r"^(phải|bị|buộc|vẫn phải|còn bị)\b|\bthì bị\b|phạt", t):
        return "IMPOSED"
    return "UNSPECIFIED"


def vi_range(a: str, b: str) -> list[str]:
    i, j = VI_LETTERS.index(a), VI_LETTERS.index(b)
    return VI_LETTERS[i:j + 1]


def letter_list(s: str) -> list[str]:
    return [x for x in re.split(r"\s*(?:,|và)\s*", s.strip()) if x in VI_LETTERS]


# --------------------------------------------------------- phân tích hình phạt

NUM = r"(\d+(?:[.,]\d+)?)"


def parse_penalty(text: str) -> dict:
    t = norm(text)
    out: dict = {"text": cap(text)}
    yrs = []
    for a, ua, b, ub in re.findall(rf"tù từ {NUM} (năm|tháng) đến {NUM} (năm|tháng)", t):
        yrs.append(float(b.replace(",", ".")) / (12 if ub == "tháng" else 1))
        out["prison_min_years"] = float(a.replace(",", ".")) / (12 if ua == "tháng" else 1)
    for b, ub in re.findall(rf"tù (?:đến|tới) {NUM} (năm|tháng)", t):
        yrs.append(float(b) / (12 if ub == "tháng" else 1))
    for b in re.findall(rf"\btù {NUM} năm\b", t):
        yrs.append(float(b))
    for b, ub in re.findall(rf"cải tạo không giam giữ (?:đến|tới) {NUM} (năm|tháng)", t):
        out["non_custodial_max_years"] = float(b) / (12 if ub == "tháng" else 1)
    if yrs:
        out["prison_max_years"] = max(yrs)
    out["life_imprisonment"] = "chung thân" in t
    out["death_penalty"] = "tử hình" in t
    out["fine"] = "phạt tiền" in t
    out["warning"] = "cảnh cáo" in t
    # Điều 9: phân loại theo mức cao nhất của khung
    if out["death_penalty"] or out["life_imprisonment"] or out.get("prison_max_years", 0) > 15:
        cls, sev = "DAC_BIET_NGHIEM_TRONG", 100
    elif out.get("prison_max_years", 0) > 7:
        cls, sev = "RAT_NGHIEM_TRONG", 50 + out["prison_max_years"]
    elif out.get("prison_max_years", 0) > 3:
        cls, sev = "NGHIEM_TRONG", 20 + out["prison_max_years"]
    elif out.get("prison_max_years") or out["fine"] or out.get("non_custodial_max_years") or out["warning"]:
        cls, sev = "IT_NGHIEM_TRONG", 1 + out.get("prison_max_years", 0)
    else:
        cls, sev = None, None
    out["crime_class_dieu9"] = cls
    out["severity_score"] = sev
    if out["death_penalty"]:
        out["severity_score"] = 120
    elif out["life_imprisonment"]:
        out["severity_score"] = 110 if out.get("prison_max_years", 0) <= 20 else 115
    elif out.get("prison_max_years", 0) > 15:
        out["severity_score"] = 80 + out["prison_max_years"]
    return out


QUALITATIVE = re.compile(
    r"^(có tổ chức|có tính chất (chuyên nghiệp|côn đồ)|tái phạm|lợi dụng|phạm tội (\d+|hai) lần|đối với|"
    r"vì (động cơ|vụ lợi|mục đích)|dùng (thủ đoạn|vũ khí)|trong (thời chiến|chiến đấu|tình trạng|khu vực|hoàn cảnh)|"
    r"có tính chất|lạm dụng|gây ảnh hưởng xấu|để (che giấu|lại)|là người|người phạm tội là|câu kết|"
    r"hành hung|xúc phạm|thực hiện tội phạm|giết|làm nhục|tàn ác|man rợ|đã bị|khi |sử dụng mạng|"
    r"buôn bán|mua bán|nhằm|bỏ trốn|chống lại|thuê|kích động|lôi kéo)",
    re.I)
CONSTITUTIVE = re.compile(r"(\d|trở lên|đặc biệt lớn|rất lớn|số lượng lớn|gây (thiệt hại|hậu quả|thương tích|tổn hại|ô nhiễm|chết)|làm chết|dẫn đến|tỷ lệ tổn thương)", re.I)


def is_qualitative(text: str) -> bool:
    t = norm(clean(text))
    if QUALITATIVE.search(t):
        return True
    return not CONSTITUTIVE.search(t)


def split_penalty(head: str) -> tuple[str, str]:
    """Tách 'điều kiện, thì bị phạt ...' thành (điều kiện, hình phạt)."""
    h = re.sub(r"\[\d+\]", "", head)
    m = re.search(r",?\s*thì\s+((?:còn\s+)?(?:có thể\s+)?(?:bị|phạt|áp dụng).*)$", h, flags=re.I)
    if m:
        return h[: m.start()].strip(), m.group(1).strip()
    return h.strip(), ""


# ------------------------------------------------------------------- builder


class Builder:
    def __init__(self, raw: list[dict], v1: list[dict]):
        self.raw = {int(a["article_id"]): a for a in raw}
        self.v1 = v1
        self.articles = {i: parse_article(i, a["article_title"], a["content"]) for i, a in self.raw.items()}
        self.events: dict[str, dict] = {}
        self.rules: list[dict] = []
        self.rule_ids: set[str] = set()
        self.v1_status: dict[str, str] = {}
        self.stats = Counter()
        self.warnings: list[str] = []
        # chỉ mục sự kiện v1: tên/văn bản chuẩn hóa -> id
        self.v1_name_index: dict[str, str] = {}
        self.v1_event_names: dict[str, str] = {}
        self.v1_event_articles: dict[str, set] = defaultdict(set)
        for r in v1:
            for side in ("condition", "effect"):
                eid = r[f"{side}_event"]
                self.v1_event_names.setdefault(eid, r.get(f"{side}_event_name") or eid)
                self.v1_event_articles[eid].add(int(r["article_id"]))
                self.v1_name_index.setdefault(norm(r.get(f"{side}_event_name", "")), eid)
                self.v1_name_index.setdefault(norm(clean(r[side])), eid)
        self.v1_loc = {}
        for r in v1:
            A = self.articles.get(int(r["article_id"]))
            L = locate(A, r["condition"], r["effect"]) if A else None
            m = re.match(r"^\s*([a-zđ])\)", r["condition"])
            if L and m and L.khoan is not None:
                L.point = m.group(1)  # ký hiệu điểm ghi trong điều kiện đáng tin hơn so khớp mờ
            self.v1_loc[str(r["index"])] = L

    # ---- sự kiện
    def event(self, eid: str, name: str, kind: str, *, article=None, modality="UNSPECIFIED",
              source_text: str = "", **meta) -> str:
        e = self.events.get(eid)
        if e is None:
            e = {"event_id": eid, "event_name": cap(name), "kind": kind, "article_scope": article,
                 "modality": modality, "source_texts": [], "metadata": {}}
            self.events[eid] = e
        if source_text and clean(source_text) not in e["source_texts"] and len(e["source_texts"]) < 8:
            e["source_texts"].append(clean(source_text))
        e["metadata"].update(meta)
        return eid

    def text_event(self, text: str, kind: str, article: int) -> str:
        """Sự kiện cho một cụm điều kiện: dùng lại id v1 nếu trùng tên, nếu không thì tạo mới."""
        t = clean(text)
        eid = self.v1_name_index.get(norm(t))
        if eid and re.search(r"(điều này|khoản này|tội này)", norm(t)):
            eid = None  # không dùng lại sự kiện mang tham chiếu cục bộ
        if not eid:
            full = slug(t, 400)
            eid = full if len(full) <= 70 else f"{slug(t, 60)}_{hashlib.sha1(full.encode()).hexdigest()[:6]}"
            if re.search(r"(điều này|khoản này|tội này)", norm(t)):
                eid = f"d{article}__{eid}"
            self.stats["events_new_from_text"] += 1
        name = self.v1_event_names.get(eid, t) if eid in self.v1_event_names else t
        return self.event(eid, name, kind, article=None if not eid.startswith("d") else article,
                          modality=modality_of(t), source_text=t)

    # ---- quy tắc
    def rule(self, rid: str, article: int, subject: str, conds: list[str], effect: str, *,
             exceptions: list[str] = (), cond_texts: list[str] | None = None, effect_text: str = "",
             effect_modality: str = "UNSPECIFIED", rule_text: str = "", tags: list[str] = (),
             sources: list[str] = (), loc: dict | None = None, causal_type: str = "") -> None:
        conds = list(dict.fromkeys(conds))
        exceptions = [x for x in dict.fromkeys(exceptions) if x not in conds and x != effect]
        if effect in conds:
            self.warnings.append(f"self-loop bỏ qua: {rid}")
            return
        base, n = rid, 2
        while rid in self.rule_ids:
            rid, n = f"{base}_{n}", n + 1
        self.rule_ids.add(rid)
        if cond_texts is None or len(cond_texts) != len(conds):
            cond_texts = [self.events[c]["event_name"] for c in conds]
        A = self.articles.get(article)
        self.rules.append({
            "rule_id": rid,
            "article_id": article,
            "legal_subject": subject,
            "conditions": [{"event_id": c, "state": "TRUE"} for c in conds],
            "exceptions": [{"event_id": x, "state": "TRUE"} for x in exceptions],
            "effect": {"event_id": effect, "state": "TRUE"},
            "condition_texts": cond_texts,
            "effect_text": effect_text or self.events[effect]["event_name"],
            "rule_text": rule_text,
            "article_title": A.title if A else "",
            "condition_modalities": [self.events[c]["modality"] for c in conds],
            "effect_modality": effect_modality,
            "causal_type": causal_type,
            "quality_status": "STRUCTURAL_V2" if "STRUCTURAL" in tags else "LEGACY_V1_FIXED",
            "source_scope": "",
            "event_normalization_version": VERSION,
            "metadata": {"transform_tags": list(tags), "source_v1_rule_ids": list(sources),
                         "source_location": loc or {}},
        })
        self.stats["rules"] += 1
        if len(conds) > 1:
            self.stats["rules_multi_condition"] += 1
        if exceptions:
            self.stats["rules_with_exceptions"] += 1

    # ---------------------------------------------------------- phần các tội phạm
    def khoan_type(self, A: Article, k: Khoan) -> str:
        h = norm(k.head)
        if h.startswith("pháp nhân thương mại phạm tội") or h.startswith("pháp nhân thương mại thực hiện"):
            return "PHAP_NHAN"
        if re.match(r"^(người phạm tội|người nào phạm tội này) còn (có thể )?bị", h):
            return "SUPPLEMENT"
        if re.match(r"^(người|người nào) chuẩn bị", h):
            return "PREPARATION"
        if "thì bị" in h or "thì phạt" in h or any("thì bị" in norm(p.text) for p in k.points):
            _, ptxt = split_penalty(k.head)
            if not ptxt and k.points:
                _, ptxt = split_penalty(k.points[0].text)
            if parse_penalty(ptxt).get("crime_class_dieu9"):
                return "PENALTY"
            return "OTHER"
        if re.search(r"(trước khi|chủ động|tự nguyện).*(miễn|giảm)", h) or "miễn trách nhiệm" in h:
            return "EXEMPTION"
        return "OTHER"

    def build_offense(self, A: Article) -> set[str]:
        X = A.article_id
        title = A.title
        handled_khoans: set[int] = set()
        types = {k.number: self.khoan_type(A, k) for k in A.khoans}
        pen = [k for k in A.khoans if types[k.number] == "PENALTY"]
        if not pen:
            return handled_khoans
        first = pen[0]
        conduct_head, first_pen = split_penalty(first.head)
        hn = norm(conduct_head)
        style = ("BEHAVIOR_LIST" if "hành vi sau đây" in hn and first.points else
                 "CASE_LIST" if "trường hợp sau đây" in hn and first.points else
                 "POINT_LIST" if first.points else "PLAIN")
        conduct = self.event(f"d{X}__hanh_vi", f"Thực hiện hành vi của {lowerfirst(title)} (Điều {X})",
                             "CONDUCT", article=X, modality="UNSPECIFIED",
                             source_text=re.sub(r"^người nào\s*", "", conduct_head, flags=re.I))
        cau_thanh = self.event(f"d{X}__cau_thanh", f"Hành vi cấu thành {lowerfirst(title)} (Điều {X})",
                               "OFFENSE_CONSTITUTED", article=X)
        pham_toi = self.event(f"d{X}__pham_toi", f"Phạm {lowerfirst(title)} (Điều {X})", "OFFENSE",
                              article=X, modality="UNSPECIFIED")
        # loại trừ: "nếu không thuộc trường hợp quy định tại các điều 193, 194 và 195"
        excl = []
        for m in re.finditer(r"(?:nếu không thuộc|trừ) (?:trường hợp|các trường hợp) quy định tại (?:các )?điều ([\d,\s và]+)", norm(first.head)):
            for n_ in re.findall(r"\d+", m.group(1)):
                if int(n_) != X:
                    excl.append(self.event(f"d{n_}__pham_toi", f"Phạm tội theo Điều {n_}", "OFFENSE",
                                           article=int(n_)))
        if excl:
            self.stats["articles_with_exclusion_exceptions"] += 1

        # mức nặng của từng khoản để đặt ngoại lệ "khoản nặng hơn"
        sev = {}
        for k in pen:
            _, p = split_penalty(k.head)
            sev[k.number] = parse_penalty(p).get("severity_score") or (k.number * 0.1)
        tt = {k.number: self.event(f"d{X}__k{k.number}_tinh_tiet",
                                   f"Thuộc trường hợp khoản {k.number} Điều {X} ({lowerfirst(title)})",
                                   "KHOAN_CASE", article=X) for k in pen}
        # sự kiện cho từng điểm
        point_ev: dict[tuple[int, str], str] = {}
        point_txt: dict[str, str] = {}
        point_khoan: dict[str, int] = {}
        v1_at = defaultdict(list)
        for r in self.v1:
            if int(r["article_id"]) != X:
                continue
            L = self.v1_loc[str(r["index"])]
            if L and L.khoan is not None:
                v1_at[(L.khoan, L.point)].append(r)
        for k in A.khoans:
            for p in k.points:
                body, _ = split_penalty(p.text)
                src = v1_at.get((k.number, p.letter))
                if src and norm(clean(src[0]["condition"])) == norm(clean(body)) and \
                        not re.search(r"(điều này|khoản này)", norm(body)):
                    eid = src[0]["condition_event"]
                    self.event(eid, self.v1_event_names.get(eid, body), "CIRCUMSTANCE",
                               modality="UNSPECIFIED", source_text=body)
                else:
                    eid = self.text_event(body, "CIRCUMSTANCE", X)
                point_ev[(k.number, p.letter)] = eid
                point_txt[eid] = body
                point_khoan.setdefault(eid, k.number)

        def refs(text: str, k_num: int):
            """Trả (danh sách phương án, phần dư) cho các tham chiếu trong text."""
            t = norm(text)
            m = re.search(r"(?:nhưng |mà |và )?(?:thuộc )?(?:một trong )?(?:các )?(?:trường hợp )?quy định tại các điểm từ điểm ([a-zđ]) đến điểm ([a-zđ]) khoản (\d+) điều này", t)
            if m:
                ks = int(m.group(3))
                alts = [[point_ev[(ks, L)]] for L in vi_range(m.group(1), m.group(2)) if (ks, L) in point_ev]
                return alts, t[: m.start()].strip(" ,"), "RANGE"
            m = re.search(r"(?:nhưng |mà |và )?(?:thuộc )?(?:một trong )?(?:các )?(?:trường hợp )?quy định tại (?:các )?điểm ([a-zđ ,và]+?) khoản (\d+) điều này", t)
            if m:
                ks = int(m.group(2))
                alts = [[point_ev[(ks, L)]] for L in letter_list(m.group(1)) if (ks, L) in point_ev]
                return alts, t[: m.start()].strip(" ,"), "LIST"
            m = re.search(r"không thuộc (?:các |một trong các )?trường hợp quy định tại khoản (\d+) điều này", t)
            if m and int(m.group(1)) in tt:
                return [["__NOT__" + tt[int(m.group(1))]]], t[: m.start()].strip(" ,"), "NEG_KHOAN"
            m = re.search(r"(?:thuộc )?(?:các |một trong các )?trường hợp quy định tại khoản (\d+) điều này", t)
            if m and int(m.group(1)) in tt:
                return [[tt[int(m.group(1))]]], t[: m.start()].strip(" ,"), "KHOAN"
            m = re.search(r"(?:các )?hành vi quy định tại khoản (\d+) điều này", t)
            if m:
                return [[conduct]], (t[: m.start()] + t[m.end():]).strip(" ,"), "CONDUCT_REF"
            m = re.search(r",?\s*nếu không thuộc (?:các )?trường hợp quy định tại (?:các )?điều ([\d,\s và]+?)(?: của bộ luật này)?$", t)
            if m:
                negs = ["__NOT__" + self.event(f"d{n_}__pham_toi", f"Phạm tội theo Điều {n_}", "OFFENSE", article=int(n_))
                        for n_ in re.findall(r"\d+", m.group(1)) if int(n_) != X]
                return [negs], t[: m.start()].strip(" ,"), "NEG_EXTERNAL"
            m = re.search(r"(?:thuộc )?trường hợp quy định tại điều (\d+) của bộ luật này", t)
            if m:
                n_ = m.group(1)
                return [[self.event(f"thuoc_truong_hop_dieu_{n_}", f"Thuộc trường hợp quy định tại Điều {n_}",
                                    "CROSS_REFERENCE", article=int(n_))]], t[: m.start()].strip(" ,"), "EXTERNAL"
            return None, t, None

        def with_base(alt: list[str]) -> list[str]:
            """Thêm điều kiện nền: tình tiết định tính cần tội đã cấu thành, định lượng chỉ cần hành vi."""
            pos = [a for a in alt if not a.startswith("__NOT__")]
            if any(a in (conduct, cau_thanh, pham_toi) or a in tt.values() for a in pos):
                return alt
            if not pos:
                return [conduct] + alt
            if any(a.startswith("thuoc_truong_hop_dieu_") for a in alt):
                return [pham_toi] + alt
            if any(point_khoan.get(a) == first.number for a in pos):
                return [conduct] + alt
            qual = all(is_qualitative(point_txt.get(a, self.events[a]["event_name"])) for a in pos)
            return [cau_thanh if qual else conduct] + alt

        def residual_event(res: str) -> str | None:
            res = re.sub(r"^(phạm tội|thực hiện)\s*(trong trường hợp|thuộc trường hợp)?\s*", "", res).strip(" ,")
            res = re.sub(r"\s*(nhưng|mà|và|hoặc)$", "", res).strip(" ,")
            if not res or res in ("phạm tội",):
                return None
            return self.text_event(res, "CIRCUMSTANCE", X)

        sources_used: set[str] = set()

        def src_ids(kn, letter=None):
            ids = [str(r["index"]) for r in v1_at.get((kn, letter), [])]
            if letter is None:
                ids += [str(r["index"]) for (kk, ll), rs in v1_at.items() if kk == kn and ll is None for r in rs]
            ids = list(dict.fromkeys(ids))
            sources_used.update(ids)
            return ids

        def add_case_rules(kn: int, conds_alts: list[list[str]], tag: str, text: str, letter=None):
            for i, alt in enumerate(conds_alts):
                neg = [a[7:] for a in alt if a.startswith("__NOT__")]
                pos = [a for a in alt if not a.startswith("__NOT__")]
                self.rule(f"v2_d{X}_k{kn}{letter or ''}_{i}", X, "Người phạm tội", pos, tt[kn],
                          exceptions=excl + neg, effect_modality="DEFINITIONAL",
                          rule_text=f"Nếu {'; '.join(self.events[c]['event_name'] for c in pos)} thì thuộc trường hợp khoản {kn} Điều {X}.",
                          tags=["STRUCTURAL", tag] + (["NEGATIVE_REFERENCE"] if neg else []),
                          sources=src_ids(kn, letter), loc={"khoan": kn, "point": letter, "text": clean(text)})

        def add_point_rule(kn, ev, text, letter, tag_suffix="POINT"):
            """Tình tiết định tính cần tội đã cấu thành; tình tiết định lượng tự cấu thành tội."""
            if kn == first.number:
                add_case_rules(kn, [[conduct, ev]], f"CONJ_BASE_{tag_suffix}", text, letter)
                return
            if is_qualitative(text):
                add_case_rules(kn, [[cau_thanh, ev]], f"CONJ_CONSTITUTED_{tag_suffix}_QUALITATIVE", text, letter)
            else:
                add_case_rules(kn, [[conduct, ev]], f"CONJ_BASE_{tag_suffix}_CONSTITUTIVE", text, letter)
                self.rule(f"v2_d{X}_k{kn}{letter or ''}_cau_thanh", X, "Người phạm tội", [conduct, ev], cau_thanh,
                          exceptions=excl, effect_modality="DEFINITIONAL",
                          tags=["STRUCTURAL", "CONSTITUTES_OFFENSE"], loc={"khoan": kn, "point": letter})

        # khoản 1 (khoản phạt đầu tiên)
        handled_khoans.add(first.number)
        if style == "BEHAVIOR_LIST":
            for p in first.points:
                self.rule(f"v2_d{X}_k{first.number}{p.letter}_hv", X, "Người phạm tội",
                          [point_ev[(first.number, p.letter)]], conduct, effect_modality="DEFINITIONAL",
                          tags=["STRUCTURAL", "DISJ_BEHAVIOR_POINT"], sources=src_ids(first.number, p.letter),
                          loc={"khoan": first.number, "point": p.letter, "text": clean(p.text)})
            res = re.sub(r"^.*?hành vi sau đây", "", norm(conduct_head)).strip(" ,")
            if res and not re.search(r"\d", res) and not res.startswith(("không nhằm", "nhằm")):
                res = ""
                self.stats["articles_residual_merged_into_conduct"] += 1
            ev = residual_event(res)
            add_case_rules(first.number, [[conduct] + ([ev] if ev else [])], "BASE_THRESHOLD", res)
            self.stats["articles_behavior_list"] += 1
        elif style == "CASE_LIST":
            pre = re.sub(r"\s*thuộc một trong các trường hợp sau đây.*$", "", norm(conduct_head))
            m = re.search(r"\bmà (.*)$", pre)
            res = m.group(1) if m else ""
            m3 = None if m else re.match(r"^(.*?)\s+trị giá (.+?) hoặc (dưới .+?)\s*nhưng$", pre)
            if m3:  # "... trị giá A hoặc dưới B nhưng thuộc một trong các trường hợp sau đây" (Điều 172, 173, ...)
                obj = "Tài sản" if "tài sản" in m3.group(1) else "Vật phạm pháp"
                res = f"{obj} trị giá {m3.group(2)} hoặc {obj.lower()} trị giá {m3.group(3)} nhưng"
                self.stats["articles_threshold_alternative"] += 1
            elif res and not re.search(r"\d", res) and not res.startswith(("không nhằm", "nhằm")):
                res = ""  # phần còn lại chỉ là mô tả hành vi, không phải điều kiện riêng
                self.stats["articles_residual_merged_into_conduct"] += 1
            m2 = re.match(r"^(.*) hoặc (.*?)\s*nhưng$", res)
            if m2:  # "A hoặc B nhưng thuộc một trong các trường hợp sau đây"
                ea, eb = residual_event(m2.group(1)), residual_event(m2.group(2))
                if ea:
                    add_case_rules(first.number, [[conduct, ea]], "BASE_THRESHOLD", m2.group(1))
                for p in first.points:
                    add_case_rules(first.number, [[conduct] + ([eb] if eb else []) + [point_ev[(first.number, p.letter)]]],
                                   "CONJ_BASE_POINT", p.text, p.letter)
            else:
                eb = residual_event(res) if res else None
                for p in first.points:
                    add_case_rules(first.number, [[conduct] + ([eb] if eb else []) + [point_ev[(first.number, p.letter)]]],
                                   "CONJ_BASE_POINT", p.text, p.letter)
            self.stats["articles_case_list"] += 1
        elif style == "POINT_LIST":  # "lợi ích nào sau đây", "các điều sau đây": điểm là phương án đi kèm hành vi
            for p in first.points:
                add_case_rules(first.number, [[conduct, point_ev[(first.number, p.letter)]]],
                               "CONJ_BASE_POINT", p.text, p.letter)
            self.stats["articles_point_list"] += 1
        else:
            has_variants = any(norm(split_penalty(k.head)[0]).startswith("người nào") or
                               norm(split_penalty(k.head)[0]).startswith(norm(conduct_head)[:25])
                               for k in pen[1:] if not k.points)
            if has_variants and len(pen) > 1:
                v = self.text_event(re.sub(r"^người nào\s*", "", conduct_head, flags=re.I), "CONDUCT_VARIANT", X)
                add_case_rules(first.number, [[v]], "CONDUCT_VARIANT", conduct_head)
                self.rule(f"v2_d{X}_k{first.number}_variant_conduct", X, "Người phạm tội", [v], conduct,
                          effect_modality="DEFINITIONAL", tags=["STRUCTURAL", "CONDUCT_VARIANT"],
                          loc={"khoan": first.number})
            else:
                add_case_rules(first.number, [[conduct]], "BASE_PLAIN", conduct_head)
            self.stats["articles_plain"] += 1

        # các khoản phạt nặng hơn
        for k in pen[1:]:
            handled_khoans.add(k.number)
            body, _ = split_penalty(k.head)
            hb = norm(body)
            if k.points:
                for p in k.points:
                    ptxt, _ = split_penalty(p.text)
                    alts, res, kind = refs(ptxt, k.number)
                    if alts:
                        ev = residual_event(res)
                        add_case_rules(k.number, [with_base(([ev] if ev else []) + a) for a in alts],
                                       f"REF_{kind}", p.text, p.letter)
                    else:
                        add_point_rule(k.number, point_ev[(k.number, p.letter)], ptxt, p.letter)
            elif re.match(r"^(người nào|người [^,]{0,40} nào)\b", hb) or hb.startswith(norm(conduct_head)[:25]):
                ev = self.text_event(re.sub(r"^người nào\s*", "", body, flags=re.I), "CONDUCT_VARIANT", X)
                add_case_rules(k.number, [[ev]], "CONDUCT_VARIANT", body)
                self.rule(f"v2_d{X}_k{k.number}_variant_conduct", X, "Người phạm tội", [ev], conduct,
                          effect_modality="DEFINITIONAL", tags=["STRUCTURAL", "CONDUCT_VARIANT"],
                          loc={"khoan": k.number})
            else:
                alts, res, kind = refs(body, k.number)
                if alts:
                    ev = residual_event(res)
                    add_case_rules(k.number, [with_base(([ev] if ev else []) + a) for a in alts], f"REF_{kind}", body)
                else:
                    ev = residual_event(hb)
                    if ev:
                        add_point_rule(k.number, ev, hb, None, tag_suffix="HEAD")
                    else:
                        add_case_rules(k.number, [[cau_thanh]], "CONJ_BASE_HEAD", body)

        self.rule(f"v2_d{X}_k{first.number}_cau_thanh", X, "Người phạm tội", [tt[first.number]], cau_thanh,
                  effect_modality="DEFINITIONAL", tags=["STRUCTURAL", "CONSTITUTES_OFFENSE"], loc={"khoan": first.number})

        # khung hình phạt: [thuộc khoản k] -> [áp dụng khung k], trừ khoản nặng hơn
        for k in pen:
            _, ptext = split_penalty(k.head)
            if not ptext and k.points:
                _, ptext = split_penalty(k.points[0].text)
            P = parse_penalty(ptext)
            base_sev = sev[first.number]
            if k.number == first.number:
                # khung cơ bản bị thay bởi mọi khoản riêng (tăng nặng hoặc giảm nhẹ)
                higher = [tt[m.number] for m in pen if m.number != k.number]
            elif sev[k.number] < base_sev:
                higher = []  # khung giảm nhẹ: ưu tiên hơn khung cơ bản
                self.stats["mitigated_khoans"] += 1
            else:
                higher = [tt[m.number] for m in pen if m.number not in (k.number, first.number)
                          and sev[m.number] > sev[k.number] and sev[m.number] >= base_sev]
            kh = self.event(f"d{X}__k{k.number}_khung", f"Áp dụng khung hình phạt khoản {k.number} Điều {X}: {lowerfirst(cap(ptext))}",
                            "PENALTY_FRAME", article=X, modality="IMPOSED", source_text=ptext, penalty=P)
            self.rule(f"v2_d{X}_k{k.number}_khung", X, "Người phạm tội", [tt[k.number]], kh,
                      exceptions=higher, effect_text=cap(ptext), effect_modality="IMPOSED",
                      rule_text=f"Nếu thuộc trường hợp khoản {k.number} Điều {X} và không thuộc khoản nặng hơn thì {lowerfirst(cap(ptext))}.",
                      tags=["STRUCTURAL", "PENALTY_FRAME"] + (["HIGHER_KHOAN_EXCEPTION"] if higher else []),
                      loc={"khoan": k.number}, causal_type="PENALTY")
            self.rule(f"v2_d{X}_k{k.number}_pham_toi", X, "Người phạm tội", [tt[k.number]], pham_toi,
                      effect_modality="DEFINITIONAL", tags=["STRUCTURAL", "OFFENSE_ESTABLISHED"], loc={"khoan": k.number})
            if not P.get("crime_class_dieu9"):
                self.warnings.append(f"Điều {X} khoản {k.number}: không phân tích được hình phạt '{ptext[:60]}'")

        # khoản hình phạt bổ sung, chuẩn bị phạm tội, pháp nhân
        for k in A.khoans:
            t = types[k.number]
            if t == "SUPPLEMENT":
                handled_khoans.add(k.number)
                _, txt = re.match(r"^(người phạm tội|người nào phạm tội này)\s*(.*)$", norm(k.head)).groups()
                mod = modality_of(txt)
                ev = self.event(f"d{X}__k{k.number}_bo_sung" + ("__co_the" if mod.startswith("POSSIBLE") else ""),
                                f"{cap(txt)} (khoản {k.number} Điều {X})", "SUPPLEMENTARY_PENALTY", article=X,
                                modality=mod, source_text=k.head)
                self.rule(f"v2_d{X}_k{k.number}_bo_sung", X, "Người phạm tội", [pham_toi], ev, effect_text=cap(txt),
                          effect_modality=mod, tags=["STRUCTURAL", "SUPPLEMENTARY"], sources=src_ids(k.number),
                          loc={"khoan": k.number})
            elif t == "PREPARATION":
                handled_khoans.add(k.number)
                body, ptext = split_penalty(k.head)
                prep = self.event(f"d{X}__chuan_bi", f"Chuẩn bị phạm {lowerfirst(title)} (Điều {X})", "PREPARATION",
                                  article=X, source_text=body)
                kh = self.event(f"d{X}__k{k.number}_khung", f"Áp dụng khung hình phạt khoản {k.number} Điều {X} (chuẩn bị phạm tội): {lowerfirst(cap(ptext))}",
                                "PENALTY_FRAME", article=X, modality="IMPOSED", penalty=parse_penalty(ptext))
                self.rule(f"v2_d{X}_k{k.number}_chuan_bi", X, "Người chuẩn bị phạm tội", [prep], kh,
                          effect_text=cap(ptext), effect_modality="IMPOSED", tags=["STRUCTURAL", "PREPARATION"],
                          sources=src_ids(k.number), loc={"khoan": k.number}, causal_type="PENALTY")
            elif t == "PHAP_NHAN":
                handled_khoans.add(k.number)
                self.build_phap_nhan(A, k, tt, conduct, pham_toi, refs, residual_event, src_ids, with_base)
        # đánh dấu v1 đã được thay thế và bảo đảm mỗi quy tắc v1 bị thay có ít nhất một quy tắc v2 trỏ về
        sup_khoans = [k.number for k in A.khoans if types[k.number] == "SUPPLEMENT"]
        by_khoan = defaultdict(list)
        for rr in self.rules:
            if rr["article_id"] == X and rr["metadata"]["source_location"].get("khoan") is not None:
                by_khoan[rr["metadata"]["source_location"]["khoan"]].append(rr)
        for r in self.v1:
            if int(r["article_id"]) != X:
                continue
            sid = str(r["index"])
            L = self.v1_loc[sid]
            kn = L.khoan if L else None
            eff = norm(r["effect"])
            if kn is None and sup_khoans and re.match(r"^(còn )?(có thể )?bị", eff) and \
                    re.search(r"(bị kết án|phạm tội)", norm(r["condition"])):
                kn = sup_khoans[0]  # hình phạt bổ sung: v1 ghi "bị kết án về tội X"
                self.events[pham_toi]["source_texts"].append(clean(r["condition"]))
            if kn not in handled_khoans:
                continue
            if re.search(r"như sau$", eff):
                self.v1_status[sid] = "DROPPED_HEADER_ONLY"
                continue
            self.v1_status[sid] = "REPLACED_STRUCTURAL"
            if not any(sid in rr["metadata"]["source_v1_rule_ids"] for rr in by_khoan.get(kn, [])):
                targets = [rr for rr in by_khoan.get(kn, []) if "PENALTY_FRAME" in rr["metadata"]["transform_tags"]] \
                    or by_khoan.get(kn, [])
                if targets:
                    targets[0]["metadata"]["source_v1_rule_ids"].append(sid)
                    targets[0]["metadata"].setdefault("linked_by_khoan", []).append(sid)
        return handled_khoans

    def build_phap_nhan(self, A, k, tt, conduct, pham_toi, refs, residual_event, src_ids, with_base):
        X = A.article_id
        pn = self.event("la_phap_nhan_thuong_mai", "Chủ thể là pháp nhân thương mại", "SUBJECT_STATUS")
        grades = []
        for p in k.points:
            body, ptext = split_penalty(p.text)
            b = norm(body)
            sup = re.match(r"^pháp nhân thương mại còn (có thể )?bị (.*)$", b)
            if sup:
                txt = "còn " + (sup.group(1) or "") + "bị " + sup.group(2)
                mod = modality_of(txt)
                ev = self.event(f"d{X}__pn_{p.letter}" + ("__co_the" if mod.startswith("POSSIBLE") else ""),
                                f"Pháp nhân thương mại {txt} (Điều {X})", "SUPPLEMENTARY_PENALTY", article=X, modality=mod)
                self.rule(f"v2_d{X}_pn_{slug(p.letter)}", X, "Pháp nhân thương mại", [pn, pham_toi], ev,
                          effect_modality=mod, tags=["STRUCTURAL", "PHAP_NHAN", "SUPPLEMENTARY"],
                          sources=src_ids(k.number, p.letter), loc={"khoan": k.number, "point": p.letter})
                continue
            alts, res, kind = refs(body, k.number)
            grade = None
            m = re.search(r"khoản (\d+) điều này", b)
            if m:
                grade = int(m.group(1))
            if not alts:
                ev = residual_event(b)
                alts, kind = [[conduct] + ([ev] if ev else [])], "INLINE"
            else:
                alts = [with_base(a) for a in alts]
            if kind == "CONDUCT_REF":
                ev = residual_event(res)
                alts = [[conduct] + ([ev] if ev else [])]
                grade = grade or 1
            mod = modality_of(ptext or "bị phạt")
            ev = self.event(f"d{X}__pn_{slug(p.letter)}", f"Pháp nhân thương mại {lowerfirst(cap(ptext))} (điểm {p.letter} khoản {k.number} Điều {X})",
                            "PENALTY_FRAME_PHAP_NHAN", article=X, modality=mod, source_text=ptext,
                            penalty=parse_penalty(ptext))
            grades.append((grade, ev, p.letter, alts, ptext, kind))
        for grade, ev, letter, alts, ptext, kind in grades:
            higher = [e for g, e, *_ in grades if grade is not None and g is not None and g > grade]
            for i, alt in enumerate(alts):
                self.rule(f"v2_d{X}_pn_{slug(letter)}_{i}", X, "Pháp nhân thương mại", [pn] + alt, ev,
                          exceptions=higher, effect_text=cap(ptext), effect_modality="IMPOSED",
                          tags=["STRUCTURAL", "PHAP_NHAN", f"REF_{kind}"] + (["HIGHER_GRADE_EXCEPTION"] if higher else []),
                          sources=src_ids(k.number, letter), loc={"khoan": k.number, "point": letter}, causal_type="PENALTY")
            self.stats["phap_nhan_point_rules"] += 1

    # --------------------------------------------------------------- quy tắc v1
    def legacy(self, r: dict, tag: str) -> None:
        sid = str(r["index"])
        X = int(r["article_id"])
        ctext, etext = clean(r["condition"]), clean(r["effect"])
        if re.search(r"như sau$", norm(r["effect"])):
            self.v1_status[sid] = "DROPPED_HEADER_ONLY"
            return
        tags = ["LEGACY", tag]
        cid, eid = r["condition_event"], r["effect_event"]
        cname = r.get("condition_event_name") or ctext
        ename = r.get("effect_event_name") or etext
        subject = r.get("legal_subject", "")
        if re.search(r"pháp nhân thương mại", norm(ctext + " " + r.get("rule_text", ""))) and "pháp nhân" not in norm(subject):
            subject = "Pháp nhân thương mại"
            tags.append("SUBJECT_FIXED")

        def adjust(eid, name, text):
            t = norm(text)
            new_id, new_name, tg = eid, name, []
            # tham chiếu cục bộ dùng chung giữa nhiều điều
            if re.search(r"(điều này|khoản này|tội này)", t) and len(self.v1_event_articles[eid]) > 1:
                new_id, tg = f"d{X}__{eid}", tg + ["LOCAL_REFERENCE_SCOPED"]
            # phạm vi "về tội X"
            m = re.search(r"về (?:các )?tội ([^,;]+)", t)
            if m and slug(m.group(1), 30) not in new_id and re.search(r"trách nhiệm hình sự", t):
                new_id = f"{new_id}__ve_toi_{slug(m.group(1), 40)}"
                new_name = f"{re.sub(r'^(Có thể )', '', name)} về tội {m.group(1)}"
                tg.append("SCOPE_SPLIT")
            # tình thái "có thể"
            base_name = re.sub(r"^có thể\s+", "", new_name, flags=re.I)
            if re.search(r"\bcó thể\b", t):
                if not new_id.startswith("co_the") and not new_id.endswith("__co_the"):
                    new_id, tg = new_id + "__co_the", tg + ["MODALITY_SPLIT"]
                new_name = "Có thể " + lowerfirst(base_name)
            else:
                new_name = cap(base_name)
            return new_id, new_name, tg

        cid2, cname2, tg1 = adjust(cid, cname, ctext)
        eid2, ename2, tg2 = adjust(eid, ename, etext)
        if cid2 == eid2:
            self.v1_status[sid] = "DROPPED_SELF_LOOP"
            return
        cmod, emod = modality_of(ctext), modality_of(etext)
        self.event(cid2, cname2, "LEGACY", modality=cmod, source_text=ctext)
        self.event(eid2, ename2, "LEGACY", modality=emod, source_text=etext)
        if ctext != r["condition"].strip():
            tags.append("TEXT_CLEANED")
        self.rule(f"v2_v1_{sid}", X, subject, [cid2], eid2, cond_texts=[ctext], effect_text=etext,
                  effect_modality=emod, rule_text=r.get("rule_text", ""), tags=tags + tg1 + tg2, sources=[sid],
                  causal_type=r.get("causal_type", ""))
        self.v1_status[sid] = "KEPT_LEGACY" + ("_ADJUSTED" if tg1 or tg2 else "")

    # ------------------------------------------------------- quy tắc viết tay
    def apply_manual(self) -> None:
        from manual_rules import RULES as MANUAL
        replaced = {str(i) for m in MANUAL for i in m["replaces"]}
        before = len(self.rules)
        self.rules = [r for r in self.rules
                      if not ("LEGACY" in r["metadata"]["transform_tags"]
                              and set(r["metadata"]["source_v1_rule_ids"]) & replaced)]
        self.rule_ids = {r["rule_id"] for r in self.rules}
        self.stats["rules"] -= before - len(self.rules)
        for m in MANUAL:
            def ev(pair, kind="MANUAL"):
                eid, name = pair
                return self.event(eid, name or eid, kind, modality=modality_of(name) if name else "UNSPECIFIED")
            conds = [ev(c) for c in m["conditions"]]
            exc = [ev(c) for c in m["exceptions"]]
            eff = ev(m["effect"])
            self.events[eff]["modality"] = m["effect_modality"]
            self.rule(m["rule_id"], m["article"], m["subject"], conds, eff, exceptions=exc,
                      effect_modality=m["effect_modality"],
                      tags=["MANUAL_V2"] + (["MANUAL_NOTE"] if m["note"] else []),
                      sources=[str(i) for i in m["replaces"]],
                      loc={"text": m["source"], "note": m["note"]})
            for i in m["replaces"]:
                self.v1_status[str(i)] = "REPLACED_MANUAL"
        self.stats["manual_rules"] = len(MANUAL)

    # ------------------------------------------------------ Việc 1: nối liên điều
    def apply_links(self) -> None:
        import linking_rules as L
        n0 = len(self.rules)
        frames = [r for r in self.rules
                  if r["causal_type"] == "PENALTY" and "pháp nhân" not in r["legal_subject"].lower()]
        # Điều 9: khung được áp dụng -> mức cao nhất của khung -> loại tội phạm
        for r in frames:
            if "PREPARATION" in r["metadata"]["transform_tags"]:
                continue
            P = self.events[r["effect"]["event_id"]]["metadata"].get("penalty", {})
            cls = P.get("crime_class_dieu9")
            if not cls:
                continue
            tgt = self.event(L.CLASS_EVENT_DIEU9[cls], f"Mức cao nhất của khung hình phạt thuộc loại tội phạm {L.CLASS_NAME[cls]}",
                             "LEGACY")
            self.rule(f"l9_{r['effect']['event_id']}", r["article_id"], "Cơ quan tiến hành tố tụng",
                      [r["effect"]["event_id"]], tgt, effect_modality="DEFINITIONAL",
                      rule_text=f"Khung hình phạt này có mức cao nhất thuộc nhóm tội phạm {L.CLASS_NAME[cls]} (Điều 9).",
                      tags=["LINK_V1", "LINK_DIEU9"], loc={"text": "Điều 9 khoản 1"}, causal_type="CLASSIFICATION")
        # Điều 27 khoản 2 (v1 bỏ sót): loại tội -> thời hiệu; thời hiệu + đã qua thời hạn -> hết thời hiệu
        for cls, n in L.THOI_HIEU_NAM.items():
            th = self.event(f"thoi_hieu_truy_cuu_{n}_nam", f"Thời hiệu truy cứu trách nhiệm hình sự là {n:02d} năm",
                            "LEGAL_STATUS", modality="DEFINITIONAL")
            self.rule(f"l27_k2_{n}", 27, "Cơ quan tiến hành tố tụng", [self.event(L.CLASS_RESULT[cls], f"Tội phạm {L.CLASS_NAME[cls]}", "LEGACY")],
                      th, exceptions=[self.event(L.KHONG_AP_DUNG_THOI_HIEU, "Không áp dụng thời hiệu truy cứu trách nhiệm hình sự", "LEGACY")],
                      effect_modality="DEFINITIONAL", tags=["LINK_V1", "LINK_DIEU27"],
                      loc={"text": f"Điều 27 khoản 2 điểm {'abcd'[list(L.THOI_HIEU_NAM).index(cls)]}; ngoại lệ Điều 28"})
            qua = self.event(f"da_qua_{n}_nam_ke_tu_ngay_thuc_hien_toi_pham", f"Đã qua {n:02d} năm kể từ ngày tội phạm được thực hiện", "FACT")
            self.rule(f"l27_het_{n}", 27, "Cơ quan tiến hành tố tụng", [th, qua],
                      self.event(L.HET_THOI_HIEU, "Hết thời hiệu truy cứu trách nhiệm hình sự", "LEGACY"),
                      exceptions=[self.event(L.TINH_LAI, "Tính lại thời hiệu truy cứu trách nhiệm hình sự", "LEGACY")],
                      effect_modality="DEFINITIONAL", tags=["LINK_V1", "LINK_DIEU27"], loc={"text": "Điều 27 khoản 1–3"})
        # Khả năng pháp lý -> sự kiện thực chỉ khi có quyết định của cơ quan có thẩm quyền
        # (Điều 62, 66 đã có quy tắc viết tay; bổ sung cho các điều còn lại có cặp X__co_the / X)
        for e in sorted(self.events):
            base = e[: -len("__co_the")] if e.endswith("__co_the") else None
            if not base or base not in self.events:
                continue
            if any(r["effect"]["event_id"] == base and any(c["event_id"] == e for c in r["conditions"]) for r in self.rules):
                continue
            arts = sorted({r["article_id"] for r in self.rules if r["effect"]["event_id"] == e})
            dec = self.event(f"quyet_dinh_ap_dung__{base}",
                             f"Cơ quan có thẩm quyền quyết định: {lowerfirst(self.events[base]['event_name'])}", "DECISION")
            self.rule(f"l_quyet_dinh_{base}", arts[0], "Cơ quan có thẩm quyền", [e, dec], base,
                      effect_modality="GRANTED", tags=["LINK_V1", "LINK_DECISION"],
                      loc={"text": f"Quyết định áp dụng quy định 'có thể' của Điều {', '.join(map(str, arts))}"})
        # Suy luận thời gian (không phải quy tắc luật): đã qua 20 năm ⇒ đã qua 15 ⇒ 10 ⇒ 05 năm
        ns = sorted(L.THOI_HIEU_NAM.values())
        for hi, lo in zip(ns[1:], ns[:-1]):
            self.rule(f"fact_da_qua_{hi}_nam_suy_ra_{lo}_nam", 27, "",
                      [f"da_qua_{hi}_nam_ke_tu_ngay_thuc_hien_toi_pham"], f"da_qua_{lo}_nam_ke_tu_ngay_thuc_hien_toi_pham",
                      effect_modality="DEFINITIONAL", tags=["FACT_ENTAILMENT"],
                      loc={"text": "suy luận thời gian, không phải quy tắc luật"})
        # Điều 28: không áp dụng thời hiệu
        grp = self.event(L.NHOM_KHONG_THOI_HIEU, "Tội phạm thuộc nhóm không áp dụng thời hiệu truy cứu", "LEGACY")
        for X in [*L.CHUONG_XIII, *L.CHUONG_XXVI]:
            if f"d{X}__pham_toi" in self.events:
                self.rule(f"l28_d{X}", 28, "Cơ quan tiến hành tố tụng", [f"d{X}__pham_toi"], grp,
                          effect_modality="DEFINITIONAL", tags=["LINK_V1", "LINK_DIEU28"],
                          loc={"text": "Điều 28 khoản 1" if X < 200 else "Điều 28 khoản 2"})
        for X in (353, 354):
            for k in (3, 4):
                if f"d{X}__k{k}_tinh_tiet" in self.events:
                    self.rule(f"l28_d{X}_k{k}", 28, "Cơ quan tiến hành tố tụng", [f"d{X}__k{k}_tinh_tiet"], grp,
                              effect_modality="DEFINITIONAL", tags=["LINK_V1", "LINK_DIEU28"], loc={"text": "Điều 28 khoản 3"})
        # Điều 66 khoản 2 điểm a (một phần): bị kết án về tội tại Chương XIII, XXVI, Điều 299
        for X in [*L.CHUONG_XIII, *L.CHUONG_XXVI, 299]:
            if f"d{X}__pham_toi" in self.events:
                self.rule(f"l66_d{X}", 66, "Người bị kết án", [f"d{X}__pham_toi"],
                          "bi_ket_an_ve_toi_chuong_xiii_xxvi_hoac_dieu_299", effect_modality="DEFINITIONAL",
                          tags=["LINK_V1", "LINK_DIEU66"], loc={"text": "Điều 66 khoản 2 điểm a"})
        # Điều 17: định nghĩa phạm tội có tổ chức -> tình tiết "Có tổ chức"
        for src, dst, art in L.ALIASES:
            self.rule(f"l_alias_{src}", art, "Người phạm tội", [src], dst, effect_modality="DEFINITIONAL",
                      tags=["LINK_V1", "LINK_ALIAS"], loc={"text": f"Điều {art} (định nghĩa)"})
        # Điều 12 (+ Điều 14 khoản 3): tuổi chịu TNHS, theo từng điều tội phạm
        a1416 = self.event(*L.AGE_14_16, "SUBJECT_STATUS")
        a14 = self.event(*L.AGE_UNDER_14, "SUBJECT_STATUS")
        danh_muc = self.event(L.DANH_MUC_14_16, "Người từ đủ 14 đến dưới 16 tuổi phạm tội thuộc danh mục Điều 12 khoản 2", "LEGACY")
        offense_articles = sorted({int(e[1:].split("__")[0]) for e in self.events if e.endswith("__pham_toi") and e[1:].split("__")[0].isdigit()})
        frames_by_art: dict[int, list[dict]] = {}
        for r in self.rules:
            if (r["causal_type"] == "PENALTY" or "SUPPLEMENTARY" in r["metadata"]["transform_tags"]) and \
                    "pháp nhân" not in r["legal_subject"].lower():
                frames_by_art.setdefault(r["article_id"], []).append(r)
        for X in offense_articles:
            if not frames_by_art.get(X):
                continue
            liable = self.event(f"d{X}__chiu_tnhs_nguoi_14_16", f"Người từ đủ 14 đến dưới 16 tuổi phải chịu TNHS về tội tại Điều {X}",
                                "LEGAL_STATUS", article=X)
            if X in L.DIEU12_K2:
                for r in self.rules:
                    if r["article_id"] == X and "PENALTY_FRAME" in r["metadata"]["transform_tags"]:
                        cls = self.events[r["effect"]["event_id"]]["metadata"].get("penalty", {}).get("crime_class_dieu9")
                        if cls in ("RAT_NGHIEM_TRONG", "DAC_BIET_NGHIEM_TRONG"):
                            k_tt = r["conditions"][0]["event_id"]
                            self.rule(f"l12_k2_{k_tt}", 12, "Người từ đủ 14 tuổi đến dưới 16 tuổi", [a1416, k_tt], liable,
                                      effect_modality="IMPOSED", tags=["LINK_V1", "LINK_DIEU12"], loc={"text": "Điều 12 khoản 2"})
                self.rule(f"l12_danh_muc_d{X}", 12, "Người từ đủ 14 tuổi đến dưới 16 tuổi", [liable], danh_muc,
                          effect_modality="DEFINITIONAL", tags=["LINK_V1", "LINK_DIEU12"], loc={"text": "Điều 12 khoản 2"})
            if X in (123, 168) and f"d{X}__chuan_bi" in self.events:
                self.rule(f"l14_k3_d{X}", 14, "Người từ đủ 14 tuổi đến dưới 16 tuổi", [a1416, f"d{X}__chuan_bi"], liable,
                          effect_modality="IMPOSED", tags=["LINK_V1", "LINK_DIEU14_K3"], loc={"text": "Điều 14 khoản 3"})
            no = self.event(f"d{X}__khong_chiu_tnhs_do_tuoi", f"Không chịu TNHS về tội tại Điều {X} do chưa đủ tuổi", "LEGAL_STATUS", article=X)
            if any(r["effect"]["event_id"] == liable for r in self.rules):
                # tội thuộc danh mục: không chịu TNHS khi không suy ra được trách nhiệm (phủ định có phân tầng)
                self.rule(f"l12_khong_d{X}", 12, "Người từ đủ 14 tuổi đến dưới 16 tuổi", [a1416, liable], no,
                          effect_modality="DEFINITIONAL", tags=["LINK_V1", "LINK_DIEU12", "NEGATIVE_CONDITION"],
                          loc={"text": "Điều 12 khoản 2 (không phải tội rất/đặc biệt nghiêm trọng)"})
                self.rules[-1]["conditions"][1]["state"] = "FALSE"
            else:
                self.rule(f"l12_khong_d{X}", 12, "Người từ đủ 14 tuổi đến dưới 16 tuổi", [a1416], no,
                          effect_modality="DEFINITIONAL", tags=["LINK_V1", "LINK_DIEU12"],
                          loc={"text": "Điều 12 khoản 2 (tội không thuộc danh mục)"})
            self.rule(f"l12_duoi14_d{X}", 12, "Người chưa đủ 14 tuổi", [a14], no, effect_modality="DEFINITIONAL",
                      tags=["LINK_V1", "LINK_DIEU12"], loc={"text": "Điều 12 (chưa đủ 14 tuổi)"})
            for r in frames_by_art[X]:
                if not any(x["event_id"] == no for x in r["exceptions"]):
                    r["exceptions"].append({"event_id": no, "state": "TRUE"})
                    r["metadata"]["transform_tags"].append("AGE_EXCEPTION")
            self.stats["articles_with_age_exception"] += 1
        # Điều 39, 40 khoản 2: khung có tù chung thân / tử hình -> khả năng bị áp dụng, trừ người dưới 18 tuổi
        duoi18 = self.event(L.DUOI_18, "Người dưới 18 tuổi phạm tội", "LEGACY")
        self.rule("fact_tuoi_14_16_la_duoi_18", 39, "", [a1416], duoi18, effect_modality="DEFINITIONAL",
                  tags=["FACT_ENTAILMENT"], loc={"text": "suy luận tuổi, không phải quy tắc luật"})
        nhom = self.event(L.NHOM_KHONG_TU_HINH, "Thuộc nhóm không áp dụng hình phạt tử hình", "LEGACY")
        self.rule("l40_k2_duoi_18", 40, "Người dưới 18 tuổi phạm tội", [duoi18], nhom, effect_modality="DEFINITIONAL",
                  tags=["LINK_V1", "LINK_DIEU40"], loc={"text": "Điều 40 khoản 2"})
        for r in frames:
            tags = r["metadata"]["transform_tags"]
            if "PENALTY_FRAME" not in tags or "PREPARATION" in tags:
                continue
            frame = r["effect"]["event_id"]
            X = r["article_id"]
            m = re.search(r"__k(\d+)_khung$", frame)
            if not m:
                continue
            k = int(m.group(1))
            P = self.events[frame]["metadata"].get("penalty", {})
            for flag, kind, art, exc, loc in (("life_imprisonment", "tu_chung_than", 39, duoi18, "Điều 39"),
                                              ("death_penalty", "tu_hinh", 40, nhom, "Điều 40 khoản 1, 2")):
                if not P.get(flag):
                    continue
                name = "tù chung thân" if kind == "tu_chung_than" else "tử hình"
                ev = self.event(f"{frame[: -len('_khung')]}_{kind}__co_the",
                                f"Có thể bị phạt {name} theo khoản {k} Điều {X}", "PENALTY_OPTION",
                                article=X, modality="POSSIBLE_IMPOSED")
                self.rule(f"l{art}_{frame}", art, "Người phạm tội", [frame], ev, exceptions=[exc],
                          effect_text=f"Có thể bị phạt {name}", effect_modality="POSSIBLE_IMPOSED",
                          rule_text=f"Khung hình phạt khoản {k} Điều {X} có hình phạt {name}; không áp dụng cho "
                                    f"{'người dưới 18 tuổi phạm tội' if art == 39 else 'các trường hợp tại Điều 40 khoản 2'}.",
                          tags=["LINK_V1", f"LINK_DIEU{art}"], loc={"text": loc})
                self.stats[f"penalty_option_rules_dieu{art}"] += 1
        self.stats["link_rules"] = len(self.rules) - n0

    # ------------------------------------------------- khoản phân theo vai trò
    ROLE_EVENTS = {  # vai trò ở khoản 1 -> sự kiện (dùng chung giữa các điều, luôn đi cùng [cấu thành tội X])
        "người tổ chức": ("vai_tro_nguoi_to_chuc", "Là người tổ chức"),
        "người xúi giục": ("vai_tro_nguoi_xui_giuc", "Là người xúi giục"),
        "người hoạt động đắc lực": ("vai_tro_nguoi_hoat_dong_dac_luc", "Là người hoạt động đắc lực"),
        "gây hậu quả nghiêm trọng": ("gay_hau_qua_nghiem_trong", "Gây hậu quả nghiêm trọng"),
    }

    def fix_role_based_khoans(self) -> None:
        """Điều có khoản 1 "Người tổ chức, ... hoặc gây hậu quả nghiêm trọng" và khoản 2 "Người đồng phạm khác".

        Hành vi ở câu dẫn của điều đã cấu thành tội; khoản được xác định theo vai trò. Bộ dựng chung coi khoản 1
        là khung cơ bản (chỉ cần hành vi), nên người chỉ được biết là "thực hiện hành vi" bị xếp vào khoản 1.
        Sửa: [hành vi] -> [cấu thành tội] -> [phạm tội]; [cấu thành tội] ∧ [vai trò] -> [thuộc khoản 1].
        """
        fixed = []
        for X, A in sorted(self.articles.items()):
            heads = {k.number: norm(split_penalty(k.head)[0]) for k in A.khoans}
            if not (heads.get(1, "").startswith("người tổ chức") and heads.get(2, "").startswith("người đồng phạm khác")):
                continue
            conduct, cau_thanh, pham_toi, tt1 = f"d{X}__hanh_vi", f"d{X}__cau_thanh", f"d{X}__pham_toi", f"d{X}__k1_tinh_tiet"
            removed = [r for r in self.rules if r["article_id"] == X and (
                (r["effect"]["event_id"] == tt1 and [c["event_id"] for c in r["conditions"]] == [conduct])
                or (r["effect"]["event_id"] == cau_thanh and [c["event_id"] for c in r["conditions"]] == [tt1]))]
            if not removed:
                continue
            sources = [s for r in removed for s in r["metadata"]["source_v1_rule_ids"]]
            ids = {r["rule_id"] for r in removed}
            self.rules = [r for r in self.rules if r["rule_id"] not in ids]
            self.rule_ids -= ids
            self.stats["rules"] -= len(ids)
            self.rule(f"v2_d{X}_cau_thanh_cau_dan", X, "Người phạm tội", [conduct], cau_thanh,
                      effect_modality="DEFINITIONAL", tags=["STRUCTURAL", "CONSTITUTES_OFFENSE", "ROLE_BASED_KHOAN"],
                      loc={"text": f"câu dẫn Điều {X}"})
            self.rule(f"v2_d{X}_pham_toi_cau_dan", X, "Người phạm tội", [cau_thanh], pham_toi,
                      effect_modality="DEFINITIONAL", tags=["STRUCTURAL", "OFFENSE_ESTABLISHED", "ROLE_BASED_KHOAN"],
                      loc={"text": f"câu dẫn Điều {X}"})
            roles = [(phrase, eid, name) for phrase, (eid, name) in self.ROLE_EVENTS.items() if phrase in heads[1]]
            for i, (phrase, eid, name) in enumerate(roles):
                self.event(eid, name, "CIRCUMSTANCE", source_text=phrase)
                self.rule(f"v2_d{X}_k1_vai_tro_{i}", X, "Người phạm tội", [cau_thanh, eid], tt1,
                          cond_texts=[self.events[cau_thanh]["event_name"], name],
                          effect_text=self.events[tt1]["event_name"], effect_modality="DEFINITIONAL",
                          tags=["STRUCTURAL", "ROLE_BASED_KHOAN"], sources=sources if i == 0 else [],
                          loc={"khoan": 1, "text": phrase})
            fixed.append((X, [p for p, *_ in roles]))
        self.stats["role_based_articles"] = len(fixed)
        self.role_based_articles = fixed

    # ------------------------------------------------------------------ chạy
    def run(self) -> None:
        handled = {}
        for X, A in sorted(self.articles.items()):
            if A.title.lower().startswith("tội "):
                handled[X] = self.build_offense(A)
                self.stats["offense_articles"] += 1
        for r in self.v1:
            sid = str(r["index"])
            if sid in self.v1_status:
                continue
            X = int(r["article_id"])
            tag = "OFFENSE_UNSTRUCTURED_KHOAN" if X in handled else "GENERAL_PART"
            self.legacy(r, tag)
        self.fix_role_based_khoans()
        self.apply_manual()
        self.apply_links()
        # sự kiện được dùng nhưng chưa có trong danh mục (không xảy ra nếu đúng)
        used = {l["event_id"] for r in self.rules for l in (*r["conditions"], *r["exceptions"], r["effect"])}
        missing = used - set(self.events)
        for m in missing:
            self.event(m, m, "UNKNOWN")
        self.warnings += [f"sự kiện thiếu trong danh mục: {m}" for m in sorted(missing)]
        # bỏ sự kiện không được dùng
        self.events = {k: v for k, v in self.events.items() if k in used}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", type=Path, default=OUT)
    args = ap.parse_args()
    raw = nfc(json.loads(RAW.read_text(encoding="utf-8")))
    raw, raw_fix_log = fix_raw_articles(raw)
    v1_bytes = V1.read_bytes()
    v1 = nfc(json.loads(v1_bytes))
    v1 = v1 if isinstance(v1, list) else next(v for v in v1.values() if isinstance(v, list))
    v1, v1_fix_log = fix_v1_rules(v1, raw, raw_fix_log)
    b = Builder(raw, v1)
    b.run()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    raw_v2 = args.out_dir / "raw_articles_v2.json"
    raw_v2.write_text(json.dumps(raw, ensure_ascii=False, indent=1), encoding="utf-8")
    (args.out_dir / "blhs_rules_v2.json").write_text(json.dumps(b.rules, ensure_ascii=False, indent=1), encoding="utf-8")
    (args.out_dir / "events_v2.json").write_text(json.dumps(list(b.events.values()), ensure_ascii=False, indent=1), encoding="utf-8")
    tags = Counter(t for r in b.rules for t in r["metadata"]["transform_tags"])
    report = {
        "version": VERSION,
        "inputs": {"raw_sha256": hashlib.sha256(RAW.read_bytes()).hexdigest(),
                   "v1_rules_sha256": hashlib.sha256(v1_bytes).hexdigest(),
                   "raw_articles_v2_sha256": hashlib.sha256(raw_v2.read_bytes()).hexdigest()},
        "input_fixes": {"raw_articles": raw_fix_log, "v1_rules_reassigned": v1_fix_log},
        "counts": {
            "v1_rules": len(v1), "v2_rules": len(b.rules), "v2_events": len(b.events),
            **dict(b.stats),
            "rules_multi_condition": sum(len(r["conditions"]) > 1 for r in b.rules),
            "rules_with_exceptions": sum(bool(r["exceptions"]) for r in b.rules),
            "rules_with_negative_condition": sum(any(c["state"] == "FALSE" for c in r["conditions"]) for r in b.rules),
            "v1_status": dict(Counter(b.v1_status.values())),
            "v1_rules_unaccounted": len(v1) - len(b.v1_status),
            "event_kinds": dict(Counter(e["kind"] for e in b.events.values())),
            "event_modalities": dict(Counter(e["modality"] for e in b.events.values())),
            "conditions_per_rule": dict(sorted(Counter(len(r["conditions"]) for r in b.rules).items())),
            "transform_tags": dict(tags.most_common()),
        },
        "warnings": b.warnings[:200],
        "n_warnings": len(b.warnings),
        "v1_to_v2": b.v1_status,
    }
    (args.out_dir / "build_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    c = report["counts"]
    print(json.dumps({k: c[k] for k in ("v1_rules", "v2_rules", "v2_events", "rules_multi_condition",
                                         "rules_with_exceptions", "v1_status", "v1_rules_unaccounted",
                                         "conditions_per_rule")}, ensure_ascii=False, indent=1))
    print("warnings:", len(b.warnings))


if __name__ == "__main__":
    main()
