"""Văn bản tiếng Việt cho benchmark v2: mẫu câu cố định, sinh tất định từ sự kiện của bộ quy tắc v2.

Câu hỏi = [tình huống] + [giả định can thiệp, nếu có] + [câu hỏi mở hoặc nhận định cần đánh giá].
Bản diễn đạt lại (nếu có) chỉ thay phần tình huống và được lưu riêng.
"""
from __future__ import annotations

import re
import unicodedata

from kb import AGE_14_16, AGE_UNDER_14, AGE_UNDER_18, CLASS_VI

FOOT = re.compile(r"\[\d+\]")
BAD_NAME = re.compile(r"(điều này|khoản này|tội này|điều \d+|khoản \d+|điểm [a-zđ]\b|sau đây|như sau)", re.I)

SPECIAL = {
    "dong_pham_co_su_cau_ket_chat_che":
        "người này cùng những người khác thực hiện hành vi và giữa họ có sự câu kết chặt chẽ",
    "da_tai_pham_chua_xoa_an_tich_va_lai_co_y_pham_toi":
        "người này đã tái phạm, chưa được xóa án tích mà lại thực hiện hành vi phạm tội do cố ý",
    "pham_toi_moi_trong_thoi_hieu_truy_cuu":
        "trong thời hạn đó, người này lại thực hiện một tội phạm mới có mức cao nhất của khung hình phạt trên 01 năm tù",
    "tron_tranh_va_bi_truy_na":
        "trong thời hạn đó, người này cố tình trốn tránh và đã có quyết định truy nã",
    "tim_kiem_sua_soan_cong_cu_phuong_tien_de_thuc_hien_toi_pham":
        "người này đã tìm kiếm, sửa soạn công cụ, phương tiện",
}
MODAL_PHRASE = {
    "mien_trach_nhiem_hinh_su": "miễn trách nhiệm hình sự",
    "co_tinh_tiet_giam_nhe_trach_nhiem_hinh_su": "coi là có tình tiết giảm nhẹ trách nhiệm hình sự",
    "mien_chap_hanh_hinh_phat": "miễn chấp hành hình phạt",
    "mien_toan_bo_hinh_phat": "miễn chấp hành toàn bộ hình phạt",
    "mien_phan_tien_phat_con_lai": "miễn chấp hành phần tiền phạt còn lại",
    "mien_phan_hinh_phat_con_lai": "miễn chấp hành phần hình phạt còn lại",
    "tha_tu_truoc_thoi_han_co_dieu_kien": "tha tù trước thời hạn có điều kiện",
    "tam_dinh_chi_chap_hanh_hinh_phat_tu": "tạm đình chỉ chấp hành hình phạt tù",
    "xoa_an_tich": "xóa án tích",
}


def clean(s: str) -> str:
    return re.sub(r"\s+", " ", FOOT.sub("", s or "")).strip().rstrip(" ;:,.")


def lf(s: str) -> str:
    s = clean(s)
    return s[:1].lower() + s[1:] if s else s


def uf(s: str) -> str:
    s = clean(s)
    return s[:1].upper() + s[1:] if s else s


def norm(s: str) -> str:
    s = unicodedata.normalize("NFC", s or "").lower()
    s = re.sub(r"[“”\"'‘’()\[\]:;,.!?]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def name(kb, e: str) -> str:
    return clean(kb.events.get(e, {}).get("event_name", e))


CLASS_WORDS = {"ít nghiêm trọng", "nghiêm trọng", "rất nghiêm trọng", "đặc biệt nghiêm trọng"}


def good_name(kb, e: str) -> bool:
    n = name(kb, e)
    return bool(n) and 4 <= len(n) <= 200 and not BAD_NAME.search(n) and norm(n) not in CLASS_WORDS


def crime(kb, X: int) -> str:
    t = clean(kb.raw[X]["article_title"])
    return lf(t[4:]) if t.lower().startswith("tội ") else lf(t)


def dimension(text: str) -> str:
    """Đại lượng của một tình tiết định lượng: phần đứng trước con số đầu tiên (rỗng nếu không có số)."""
    t = norm(text)
    m = re.search(r"\d", t)
    if not m:
        return ""
    head = re.sub(r"\b(từ|trị giá|có|là|đến|dưới|trên|khối lượng|thể tích|số lượng|mà|của)\s*$", "", t[: m.start()].strip())
    return " ".join(head.split()[:4])


def ptext(kb, X: int, k: int) -> str:
    n = name(kb, kb.frame_event(X, k))
    n = n.split(":", 1)[1] if ":" in n else n
    return re.sub(r"^(thì\s+)?(bị\s+)", "", clean(n).strip(), flags=re.I)


def fact(kb, e: str) -> str:
    if e in SPECIAL:
        return SPECIAL[e]
    m = re.match(r"d(\d+)__hanh_vi$", e)
    if m:
        return f"thực hiện hành vi {crime(kb, int(m.group(1)))}"
    m = re.match(r"muc_dich_thuc_hien_toi_pham_dieu_(\d+)$", e)
    if m:
        return f"nhằm thực hiện tội {crime(kb, int(m.group(1)))}"
    m = re.match(r"d(\d+)__pham_toi$", e)
    if m:
        return f"hành vi này đồng thời đã cấu thành tội {crime(kb, int(m.group(1)))}"
    m = re.match(r"quyet_dinh_ap_dung__(.+)$", e)
    if m and m.group(1) in MODAL_PHRASE:
        return f"cơ quan có thẩm quyền đã quyết định cho người này được {MODAL_PHRASE[m.group(1)]}"
    n = name(kb, e)
    if n.startswith("Tòa án quyết định"):
        return "Tòa án đã quyết định" + n[len("Tòa án quyết định"):]
    return lf(n)


def short(kb, e: str) -> str:
    """Tên ngắn của một bước suy luận (dùng trong câu trả lời chuẩn)."""
    for pat, fmt in ((r"d(\d+)__k(\d+)_tinh_tiet$", "thuộc trường hợp khoản {k} Điều {X}"),
                     (r"d(\d+)__k(\d+)_khung$", None)):
        m = re.match(pat, e)
        if m:
            X, k = int(m.group(1)), int(m.group(2))
            if fmt:
                return fmt.format(X=X, k=k)
            return f"khung hình phạt khoản {k} Điều {X} ({ptext(kb, X, k)})"
    for suffix, fmt in (("__cau_thanh", "cấu thành tội {c}"), ("__pham_toi", "phạm tội {c}"),
                        ("__hanh_vi", "thực hiện hành vi {c}"), ("__chuan_bi", "chuẩn bị phạm tội {c}")):
        m = re.match(rf"d(\d+){suffix}$", e)
        if m:
            return fmt.format(c=crime(kb, int(m.group(1))))
    return lf(name(kb, e))


def scenario(kb, facts, *, unknown=(), false_facts=(), age_unknown=False) -> str:
    conduct, circ, other, years = [], [], [], []
    age = ""
    for e in facts:
        if e == AGE_14_16:
            age = "Người thực hiện hành vi mới 15 tuổi."
            continue
        if e == AGE_UNDER_14:
            age = "Người thực hiện hành vi mới 13 tuổi."
            continue
        if e == AGE_UNDER_18:
            age = age or "Người thực hiện hành vi mới 17 tuổi."
            continue
        m = re.match(r"da_qua_(\d+)_nam_", e)
        if m:
            years.append(int(m.group(1)))
        elif re.match(r"d\d+__hanh_vi$", e) or e in kb.behavior_events:
            conduct.append(fact(kb, e))
        elif kb.events.get(e, {}).get("kind") == "CIRCUMSTANCE":
            circ.append(fact(kb, e))
        else:
            other.append(fact(kb, e))
    parts = ["Tình huống:"]
    if conduct:
        parts.append(f"Một người {'; '.join(sorted(conduct))}.")
    if circ:
        parts.append(f"Các tình tiết đã được xác định: {'; '.join(sorted(circ))}.")
    if other:
        parts.append(("Các dữ kiện khác" if conduct or circ else "Các dữ kiện")
                     + f" đã được xác định: {'; '.join(sorted(other))}.")
    if age:
        parts.append(age)
    if years:
        parts.append(f"Đã qua {max(years):02d} năm kể từ ngày thực hiện hành vi.")
    if false_facts:
        parts.append("Đã xác định là không có: " + "; ".join(f"“{fact(kb, x)}”" for x in false_facts) + ".")
    for u in unknown:
        ph = fact(kb, u)
        if ph.startswith(("cơ quan có thẩm quyền đã quyết định", "Tòa án đã quyết định")):
            parts.append(f"Chưa rõ {ph} hay chưa.")
        elif kb.events.get(u, {}).get("kind") == "CIRCUMSTANCE":
            parts.append(f"Chưa xác định được có tình tiết “{ph}” hay không.")
        else:
            parts.append(f"Chưa xác định được việc “{ph}” có xảy ra hay không.")
    if age_unknown:
        parts.append("Chưa xác định được người thực hiện hành vi đã đủ 16 tuổi hay mới 15 tuổi.")
    return " ".join(parts)


def mphrase(kb, m: str) -> str:
    for cls, ev in (("RAT_NGHIEM_TRONG", "toi_pham_rat_nghiem_trong"), ("DAC_BIET_NGHIEM_TRONG", "toi_pham_dac_biet_nghiem_trong"),
                    ("NGHIEM_TRONG", "toi_pham_nghiem_trong"), ("IT_NGHIEM_TRONG", "toi_pham_it_nghiem_trong")):
        if m == ev:
            return f"việc hành vi được xác định là {CLASS_VI[cls]}"
    if m == "pham_toi_co_to_chuc":
        return "việc xác định đây là trường hợp phạm tội có tổ chức"
    if m == "chuan_bi_pham_toi":
        return "việc xác định hành vi trên là chuẩn bị phạm tội"
    if kb.events.get(m, {}).get("kind") == "CIRCUMSTANCE":
        return f"tình tiết “{fact(kb, m)}”"
    return f"sự kiện “{lf(name(kb, m))}”"


def intervention(kb, m: str) -> str:
    return f"Giả sử không có {mphrase(kb, m)}, còn các dữ kiện đã nêu vẫn giữ nguyên."


def interventions(kb, ms) -> str:
    """Giả định can thiệp lên một hoặc nhiều sự kiện (thứ tự cố định để câu hỏi tất định)."""
    ms = list(ms)
    if len(ms) == 1:
        return intervention(kb, ms[0])
    return f"Giả sử không có {', '.join(mphrase(kb, m) for m in ms[:-1])} và {mphrase(kb, ms[-1])}, " \
           f"còn các dữ kiện đã nêu vẫn giữ nguyên."


def claim(text: str) -> str:
    return f"Nhận định: “{text}” Nhận định này đúng, sai hay chưa đủ căn cứ để kết luận?"


def ask(text: str) -> str:
    return f"Câu hỏi: {text}"


# ------------------------------------------------------------- nội dung nhận định / câu hỏi
def c_frame(kb, X, k, still=False):
    return f"Người này {'vẫn ' if still else ''}bị xử lý theo khung hình phạt: {ptext(kb, X, k)}."


def c_age_frame(kb, X, k):
    # Không nêu mức hình phạt: với người dưới 18 tuổi, mức án do Luật Tư pháp người chưa thành niên 2024
    # quy định, nằm ngoài dữ liệu. Nhận định chỉ khẳng định trách nhiệm hình sự theo khoản (Điều 12).
    return f"Người này phải chịu trách nhiệm hình sự theo khoản {k} của điều luật quy định tội này."


C_LIFE = "Người này có thể bị phạt tù chung thân."
C_DEATH = "Người này có thể bị phạt tử hình."


def c_frame_limit(kb, X, k, n):
    return (f"Người này bị xử lý theo khung hình phạt: {ptext(kb, X, k)}, và thời hiệu truy cứu trách nhiệm hình sự "
            f"đối với hành vi này là {n:02d} năm.")


def c_class(cls, still=False):
    return f"Hành vi này {'vẫn ' if still else ''}là {CLASS_VI[cls]}."


def c_limit(n, still=False):
    return f"Thời hiệu truy cứu trách nhiệm hình sự đối với hành vi này {'vẫn ' if still else ''}là {n:02d} năm."


C_EXPIRED = "Người này không còn bị truy cứu trách nhiệm hình sự vì đã hết thời hiệu."
C_NO_LIMIT = "Không áp dụng thời hiệu truy cứu trách nhiệm hình sự đối với hành vi này."
C_PREP = "Người này phải chịu trách nhiệm hình sự về hành vi chuẩn bị phạm tội."
C_PREP_STILL = "Người này vẫn phải chịu trách nhiệm hình sự về hành vi chuẩn bị phạm tội."
Q_FRAME = "Theo Bộ luật Hình sự, người này bị xử lý theo khung hình phạt nào?"
Q_CLASS = "Theo cách phân loại tội phạm của Bộ luật Hình sự, hành vi này thuộc loại tội phạm nào?"
Q_LIMIT = "Thời hiệu truy cứu trách nhiệm hình sự đối với hành vi này là bao nhiêu năm?"


def c_consequence(kb, C, still=False):
    return f"Tình huống này {'vẫn ' if still else ''}dẫn đến hệ quả pháp lý ‘{lf(name(kb, C))}’."


def q_bridge(kb, C):
    return f"Theo Bộ luật Hình sự, sự kiện pháp lý trung gian nào nối các dữ kiện trên với hệ quả “{lf(name(kb, C))}”?"


def c_direct(kb, A, C):
    return f"‘{uf(name(kb, A))}’ trực tiếp dẫn đến ‘{lf(name(kb, C))}’ mà không cần qua sự kiện pháp lý trung gian nào."


def c_modal(actual: str, possible: bool):
    return f"Người này {'có thể được' if possible else 'được'} {MODAL_PHRASE[actual]}."
