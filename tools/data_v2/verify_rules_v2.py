#!/usr/bin/env python3
"""Kiểm tra ngữ nghĩa bộ quy tắc v2 bằng LegalSCM (chạy: python3 tools/data_v2/verify_rules_v2.py).

Mỗi kiểm tra so v1 với v2 trên cùng một ngữ cảnh, để thấy rõ thay đổi hành vi.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from causal_core.legal_scm import LegalSCM  # noqa: E402
from causal_core.schema import EventState  # noqa: E402

T = EventState.TRUE


def load():
    v1 = json.loads((ROOT / "data" / "blhs_rules_final_all_normalized.json").read_text(encoding="utf-8"))
    v1 = v1 if isinstance(v1, list) else next(v for v in v1.values() if isinstance(v, list))
    v2 = json.loads((ROOT / "data" / "v2" / "blhs_rules_v2.json").read_text(encoding="utf-8"))
    return LegalSCM.from_legacy_records(v1), LegalSCM.from_records(v2), v1, v2


def st(scm, ctx, ev, interventions=None):
    return scm.infer(ctx, interventions=interventions).state_of(ev).value.upper()


results = []


def check(name, cond, detail):
    results.append((name, bool(cond), detail))
    print(("PASS " if cond else "FAIL ") + name + "\n     " + detail)


def main():
    s1, s2, v1, v2 = load()
    print(f"v1: {len(s1.rules)} quy tắc, {len(s1.event_ids)} sự kiện | v2: {len(s2.rules)} quy tắc, {len(s2.event_ids)} sự kiện\n")

    # 1. Phép hội: tình tiết chung "Có tổ chức" không còn tự kích hoạt khung của mọi tội
    ctx = {"co_to_chuc": T}
    v1_res = s1.infer(ctx)
    v1_fired = [e for e in s1.event_ids if v1_res.state_of(e) is T and e != "co_to_chuc"]
    v2_res = s2.infer(ctx)
    v2_fired = [e for e in s2.event_ids if v2_res.state_of(e) is T and e != "co_to_chuc"]
    check("1. 'Có tổ chức' một mình không kích hoạt khung hình phạt nào",
          len(v2_fired) == 0, f"v1 suy ra {len(v1_fired)} sự kiện TRUE (ví dụ {v1_fired[:2]}); v2 suy ra {len(v2_fired)}")

    # 2. Điều 191: cần hành vi + tình tiết; chọn khung nặng nhất nhờ ngoại lệ
    k1 = next(r for r in v2 if r["rule_id"] == "v2_d191_k1a_0")["conditions"][1]["event_id"]
    base = {"d191__hanh_vi": T, k1: T}
    a = {e: st(s2, base, f"d191__k{e}_khung") for e in (1, 2, 3)}
    check("2a. Điều 191, chỉ khoản 1: áp dụng khung 1", a == {1: "TRUE", 2: "FALSE", 3: "FALSE"}, str(a))
    ctx = {**base, "co_to_chuc": T}
    a = {e: st(s2, ctx, f"d191__k{e}_khung") for e in (1, 2, 3)}
    check("2b. Điều 191 + 'Có tổ chức': khung 2 thay khung 1 (ngoại lệ khoản nặng hơn)",
          a == {1: "FALSE", 2: "TRUE", 3: "FALSE"}, str(a))
    ctx2 = {**ctx, "phao_no_120_kilogam_tro_len": T}
    a = {e: st(s2, ctx2, f"d191__k{e}_khung") for e in (1, 2, 3)}
    check("2c. Thêm 'Pháo nổ 120 kg trở lên': khung 3", a == {1: "FALSE", 2: "FALSE", 3: "TRUE"}, str(a))
    a = {e: st(s2, ctx2, f"d191__k{e}_khung", {"d191__k3_tinh_tiet": EventState.FALSE}) for e in (1, 2, 3)}
    check("2d. do(thuộc khoản 3 = FALSE): khung 2 được khôi phục", a == {1: "FALSE", 2: "TRUE", 3: "FALSE"}, str(a))
    a = st(s2, {"d191__hanh_vi": T, "co_to_chuc": T}, "d191__k2_khung")
    check("2e. 'Có tổ chức' + hành vi nhưng chưa cấu thành tội: không áp dụng khung 2 (tình tiết định tính)",
          a != "TRUE", a)
    a = st(s2, {**ctx, "d244__pham_toi": T}, "d191__k2_khung")
    check("2f. Ngoại lệ 'nếu không thuộc Điều 244': khi đã phạm tội theo Điều 244 thì không áp dụng Điều 191",
          a != "TRUE", a)

    # 3. Pháp nhân: cần chủ thể pháp nhân; bậc nặng chặn bậc nhẹ
    ctxp = {**ctx2, "la_phap_nhan_thuong_mai": T}
    a = {L: st(s2, ctxp, f"d191__pn_{L}") for L in ("a", "b", "c")}
    check("3a. Pháp nhân, khoản 3: chỉ áp dụng điểm c", a == {"a": "FALSE", "b": "FALSE", "c": "TRUE"}, str(a))
    a = st(s2, ctx2, "d191__pn_c")
    check("3b. Không phải pháp nhân: không áp dụng hình phạt của pháp nhân", a != "TRUE", a)

    # 4. Ví dụ xuyên suốt BLHS_MH_0081 vẫn suy ra được (phần chung giữ nguyên)
    for s, nm in ((s1, "v1"), (s2, "v2")):
        a = st(s, {"chong_tra_ro_rang_qua_muc_can_thiet": T}, "co_tinh_tiet_giam_nhe_trach_nhiem_hinh_su")
        check(f"4. {nm}: Chống trả quá mức -> Vượt quá giới hạn PVCĐ -> Có tình tiết giảm nhẹ", a == "TRUE", a)

    # 5. Tình thái (quy tắc viết tay, đối chiếu nguyên văn luật)
    #  5a. Điều 70 "đương nhiên được xóa án tích" vẫn là sự kiện thực; khả năng "có thể" của Điều 69 thì không
    #  5b. Điều 72: đủ 4 điều kiện -> Tòa án quyết định xóa án tích (luật không ghi "có thể"); thiếu 1 điều kiện -> không
    c72 = {"co_bieu_hien_tien_bo_ro_ret": T, "da_lap_cong": T,
           "duoc_co_quan_to_chuc_hoac_chinh_quyen_dia_phuong_de_nghi": T,
           "da_bao_dam_mot_phan_ba_thoi_han_xoa_an_tich": T}
    a, b = st(s2, c72, "xoa_an_tich"), st(s2, {k: v for k, v in c72.items() if k != "da_lap_cong"}, "xoa_an_tich")
    check("5a. Điều 72: đủ 4 điều kiện -> xóa án tích; thiếu 'đã lập công' -> không", a == "TRUE" and b != "TRUE", f"{a} / {b}")
    # 5c. Điều 62 khoản 2: 'có thể được miễn' chỉ thành 'được miễn' khi có quyết định của Tòa án
    c62 = {"bi_ket_an_cai_tao_khong_giam_giu_hoac_tu_den_03_nam": T, "chua_chap_hanh_hinh_phat": T,
           "de_nghi_cua_vien_truong_vien_kiem_sat": T, "mac_benh_hiem_ngheo": T}
    a = (st(s2, c62, "mien_chap_hanh_hinh_phat__co_the"), st(s2, c62, "mien_chap_hanh_hinh_phat"),
         st(s2, {**c62, "toa_an_quyet_dinh_mien_chap_hanh_hinh_phat": T}, "mien_chap_hanh_hinh_phat"))
    check("5b. Điều 62: khả năng miễn (TRUE), chưa có quyết định (không miễn), có quyết định (miễn)",
          a[0] == "TRUE" and a[1] != "TRUE" and a[2] == "TRUE", str(a))
    a = st(s2, {k: v for k, v in c62.items() if k != "de_nghi_cua_vien_truong_vien_kiem_sat"}, "mien_chap_hanh_hinh_phat__co_the")
    check("5c. Điều 62: thiếu đề nghị của Viện trưởng VKS thì không phát sinh khả năng miễn", a != "TRUE", a)
    # 5d. Điều 66 khoản 4: phải 'cố ý' và 'trong thời gian thử thách'
    c66 = {"tha_tu_truoc_thoi_han_co_dieu_kien": T, "co_y_vi_pham_nghia_vu_02_lan_tro_len": T}
    a = (st(s2, c66, "co_the_bi_huy_quyet_dinh_tha_tu_truoc_thoi_han"),
         st(s2, {**c66, "trong_thoi_gian_thu_thach_tha_tu": T}, "co_the_bi_huy_quyet_dinh_tha_tu_truoc_thoi_han"))
    check("5d. Điều 66: vi phạm ngoài thời gian thử thách không dẫn đến hủy tha tù; trong thời gian thử thách thì có thể",
          a[0] != "TRUE" and a[1] == "TRUE", str(a))
    # 5e. Điều 66 khoản 1 và 2: đủ điều kiện nhưng thuộc khoản 2 (ví dụ tội Chương XIII) thì không được tha tù
    c66k1 = {"dang_chap_hanh_an_tu_ve_toi_it_nghiem_trong": T, "pham_toi_lan_dau": T,
             "co_nhieu_tien_bo_y_thuc_cai_tao_tot": T, "co_noi_cu_tru_ro_rang": T,
             "da_chap_hanh_xong_phat_tien_boi_thuong_an_phi": T, "da_chap_hanh_mot_phan_hai_muc_phat_tu": T}
    a = (st(s2, c66k1, "tha_tu_truoc_thoi_han_co_dieu_kien__co_the"),
         st(s2, {**c66k1, "bi_ket_an_ve_toi_chuong_xiii_xxvi_hoac_dieu_299": T}, "tha_tu_truoc_thoi_han_co_dieu_kien__co_the"))
    check("5e. Điều 66: đủ khoản 1 -> có thể tha tù; thuộc khoản 2 -> không", a[0] == "TRUE" and a[1] != "TRUE", str(a))
    # 5f. Điều 14: ngoại lệ nhóm tội phạm (Điều 109/113/299); khoản 3 về tuổi; nối sang điều tội phạm
    a = (st(s2, {"thanh_lap_tham_gia_nhom_toi_pham": T}, "chuan_bi_pham_toi"),
         st(s2, {"thanh_lap_tham_gia_nhom_toi_pham": T, "thanh_lap_tham_gia_nhom_toi_pham_theo_dieu_109_113_299": T}, "chuan_bi_pham_toi"))
    check("5f. Điều 14 khoản 1: thành lập nhóm tội phạm là chuẩn bị phạm tội, trừ trường hợp Điều 109/113/299",
          a[0] == "TRUE" and a[1] != "TRUE", str(a))
    base14 = {"tim_kiem_sua_soan_cong_cu_phuong_tien_de_thuc_hien_toi_pham": T, "nguoi_tu_du_14_den_duoi_16_tuoi": T}
    E14 = "chiu_trach_nhiem_hinh_su__ve_chuan_bi_pham_toi"
    a = (st(s2, {**base14, "muc_dich_thuc_hien_toi_pham_dieu_168": T}, E14),
         st(s2, {**base14, "muc_dich_thuc_hien_toi_pham_dieu_134": T}, E14),
         st(s2, {**base14, "muc_dich_thuc_hien_toi_pham_dieu_134": T}, "d134__k6_khung"))
    check("5g. Điều 14 khoản 3: người 14–16 tuổi chuẩn bị cướp (Điều 168) chịu TNHS; chuẩn bị Điều 134 thì không",
          a[0] == "TRUE" and a[1] != "TRUE", str(a))
    a = st(s2, {"tim_kiem_sua_soan_cong_cu_phuong_tien_de_thuc_hien_toi_pham": T, "muc_dich_thuc_hien_toi_pham_dieu_134": T},
           "d134__k6_khung")
    check("5h. Liên điều: chuẩn bị (Điều 14) + mục đích Điều 134 -> khung chuẩn bị phạm tội của Điều 134",
          a == "TRUE", a)

    # 9. Việc 1 — nối liên điều
    k3 = {"d191__hanh_vi": T, "phao_no_120_kilogam_tro_len": T}  # Điều 191 khoản 3: tù 05–10 năm
    a = (st(s2, k3, "toi_pham_rat_nghiem_trong"), st(s2, k3, "thoi_hieu_truy_cuu_15_nam"),
         st(s2, {**k3, "da_qua_15_nam_ke_tu_ngay_thuc_hien_toi_pham": T}, "khong_bi_truy_cuu_trach_nhiem_hinh_su"))
    check("9a. Điều 191 k3 -> tội rất nghiêm trọng (Điều 9) -> thời hiệu 15 năm (Điều 27) -> quá 15 năm: không bị truy cứu",
          a == ("TRUE", "TRUE", "TRUE"), str(a))
    k1 = {"d191__hanh_vi": T, next(r for r in v2 if r["rule_id"] == "v2_d191_k1a_0")["conditions"][1]["event_id"]: T}
    a = (st(s2, k1, "toi_pham_it_nghiem_trong"), st(s2, k1, "toi_pham_rat_nghiem_trong"), st(s2, k1, "thoi_hieu_truy_cuu_5_nam"))
    check("9b. Điều 191 k1 (tiền/tù đến 05 năm) -> tội nghiêm trọng, không phải rất nghiêm trọng",
          a[1] == "FALSE", str(a) + " (khung k1 Điều 191: phạt tiền hoặc tù 06 tháng–05 năm => nghiêm trọng)")
    a = st(s2, {**k1, "da_qua_10_nam_ke_tu_ngay_thuc_hien_toi_pham": T,
                "tinh_lai_thoi_hieu_truy_cuu_trach_nhiem_hinh_su": T}, "khong_bi_truy_cuu_trach_nhiem_hinh_su")
    check("9c. Thời hiệu được tính lại (Điều 27 khoản 3) -> chưa hết thời hiệu", a != "TRUE", a)
    r109 = sorted([r for r in v2 if r["effect"]["event_id"] == "d109__k1_tinh_tiet"], key=lambda r: len(r["conditions"]))[0]
    c109 = {l["event_id"]: T for l in r109["conditions"]}
    a = (st(s2, c109, "khong_ap_dung_thoi_hieu_truy_cuu_trach_nhiem_hinh_su"),
         st(s2, {**c109, "da_qua_20_nam_ke_tu_ngay_thuc_hien_toi_pham": T}, "khong_bi_truy_cuu_trach_nhiem_hinh_su"))
    check("9d. Điều 109 (Chương XIII) -> không áp dụng thời hiệu (Điều 28): quá 20 năm vẫn bị truy cứu",
          a[0] == "TRUE" and a[1] != "TRUE", str(a))
    c134 = sorted([r for r in v2 if r["effect"]["event_id"] == "d134__k3_tinh_tiet"], key=lambda r: len(r["conditions"]))[0]
    c134 = {l["event_id"]: T for l in c134["conditions"] if not l["event_id"].endswith("__cau_thanh")}
    a = (st(s2, c134, "d134__k3_khung"), st(s2, {**c134, "nguoi_tu_du_14_den_duoi_16_tuoi": T}, "d134__k3_khung"),
         st(s2, {**c134, "nguoi_tu_du_14_den_duoi_16_tuoi": T}, "chiu_trach_nhiem_hinh_su"))
    check("9e. Điều 134 k3 (rất nghiêm trọng, thuộc danh mục Điều 12): người 14–16 tuổi vẫn bị áp dụng khung, chịu TNHS",
          a == ("TRUE", "TRUE", "TRUE"), str(a))
    k1_134 = sorted([r for r in v2 if r["effect"]["event_id"] == "d134__k1_tinh_tiet"], key=lambda r: len(r["conditions"]))[0]
    c = {l["event_id"]: T for l in k1_134["conditions"]}
    a = (st(s2, c, "d134__k1_khung"), st(s2, {**c, "nguoi_tu_du_14_den_duoi_16_tuoi": T}, "d134__k1_khung"),
         st(s2, {**ctx, "nguoi_tu_du_14_den_duoi_16_tuoi": T}, "d191__k2_khung"),
         st(s2, {**c134, "nguoi_chua_du_14_tuoi": T}, "d134__k3_khung"))
    check("9f. Người 14–16 tuổi: không áp dụng khung k1 Điều 134 (ít nghiêm trọng), không áp dụng Điều 191 (ngoài danh mục); "
          "người chưa đủ 14 tuổi: không áp dụng khung nào",
          a[0] == "TRUE" and a[1] != "TRUE" and a[2] != "TRUE" and a[3] != "TRUE", str(a))
    prep = {"tim_kiem_sua_soan_cong_cu_phuong_tien_de_thuc_hien_toi_pham": T, "nguoi_tu_du_14_den_duoi_16_tuoi": T}
    pk = lambda X: next(r["effect"]["event_id"] for r in v2 if r["article_id"] == X and "PREPARATION" in r["metadata"]["transform_tags"])
    a = (st(s2, {**prep, "muc_dich_thuc_hien_toi_pham_dieu_168": T}, pk(168)),
         st(s2, {**prep, "muc_dich_thuc_hien_toi_pham_dieu_134": T}, pk(134)))
    check("9g. Điều 14 khoản 3: người 14–16 tuổi chuẩn bị cướp (Điều 168) bị áp dụng khung chuẩn bị; chuẩn bị Điều 134 thì không",
          a[0] == "TRUE" and a[1] != "TRUE", str(a))
    chain = {"dong_pham_co_su_cau_ket_chat_che": T, **base}
    a = (st(s2, chain, "co_to_chuc"), st(s2, chain, "d191__k2_khung"), st(s2, chain, "thoi_hieu_truy_cuu_10_nam"))
    check("9h. Chuỗi liên điều Điều 17 -> 191 -> 9 -> 27: câu kết chặt chẽ -> có tổ chức -> khung 2 Điều 191 -> thời hiệu 10 năm",
          a == ("TRUE", "TRUE", "TRUE"), str(a))

    # 6. Phạm vi: "không chịu TNHS về tội không tố giác" tách khỏi "Không chịu TNHS"
    r19 = [r["effect"]["event_id"] for r in v2 if r["article_id"] == 19]
    check("6. Điều 19: hệ quả mang phạm vi 'về tội ...'", any("__ve_toi_" in e for e in r19), str(r19))

    # 7. Không còn sự kiện tham chiếu cục bộ dùng chung giữa nhiều điều
    by = {}
    for r in v2:
        for l in (*r["conditions"], r["effect"]):
            by.setdefault(l["event_id"], set()).add(r["article_id"])
    import re
    bad = [e for e, arts in by.items() if len(arts) > 1 and re.search(r"(dieu_nay|khoan_\d+_dieu_nay|toi_nay)", e)]
    check("7. Không có sự kiện 'Điều này/khoản này/tội này' dùng chung giữa các điều", not bad, str(bad[:5]))

    # 8. Không còn quy tắc chỉ có câu dẫn "như sau"
    hdr = [r["rule_id"] for r in v2 if re.search(r"như sau\s*:?$", r["effect_text"].strip().lower())]
    check("8. Không còn hệ quả chỉ là câu dẫn 'như sau:'", not hdr, str(hdr[:5]))

    # 10. Điều 317 tách khỏi Điều 316 (tiêu đề dùng ký tự Ð trong dữ liệu thô)
    food_316 = [r["rule_id"] for r in v2 if r["article_id"] == 316
                and "thực phẩm" in (" ".join(r["condition_texts"]) + r["effect_text"])]
    frames_317 = sorted(r["rule_id"] for r in v2 if re.match(r"v2_d317_k\d+_khung$", r["rule_id"]))
    check("10. Điều 317 được tách khỏi Điều 316: Điều 316 không còn quy tắc về an toàn thực phẩm, Điều 317 có khung riêng",
          not food_316 and len(frames_317) >= 3, f"quy tắc thực phẩm còn ở Điều 316: {len(food_316)}; khung Điều 317: {frames_317}")

    # 11. Điều 39, 40: tù chung thân / tử hình không áp dụng cho người dưới 18 tuổi
    r123 = sorted([r for r in v2 if r["effect"]["event_id"] == "d123__k1_tinh_tiet"], key=lambda r: len(r["conditions"]))[0]
    c123 = {l["event_id"]: T for l in r123["conditions"]}
    minor = {**c123, "nguoi_tu_du_14_den_duoi_16_tuoi": T}
    a = (st(s2, c123, "d123__k1_tu_chung_than__co_the"), st(s2, c123, "d123__k1_tu_hinh__co_the"),
         st(s2, minor, "d123__k1_khung"), st(s2, minor, "d123__k1_tu_chung_than__co_the"),
         st(s2, minor, "d123__k1_tu_hinh__co_the"))
    check("11. Điều 39, 40: người lớn phạm tội tại khoản 1 Điều 123 có thể bị tù chung thân, tử hình; người 15 tuổi vẫn "
          "chịu TNHS theo khoản 1 nhưng không",
          a == ("TRUE", "TRUE", "TRUE", "FALSE", "FALSE"), str(a))

    # 12. Điều 109, 111, 112: khoản xác định theo vai trò, không phải theo hành vi
    a = (st(s2, {"d112__hanh_vi": T}, "d112__pham_toi"), st(s2, {"d112__hanh_vi": T}, "d112__k1_khung"),
         st(s2, {"d112__hanh_vi": T}, "d112__k2_khung"),
         st(s2, {"d112__hanh_vi": T, "vai_tro_nguoi_to_chuc": T}, "d112__k1_khung"),
         st(s2, {"d112__hanh_vi": T, "nguoi_dong_pham_khac": T}, "d112__k2_khung"),
         st(s2, {"d112__hanh_vi": T, "da_qua_20_nam_ke_tu_ngay_thuc_hien_toi_pham": T}, "khong_bi_truy_cuu_trach_nhiem_hinh_su"))
    check("12. Điều 112: chỉ biết hành vi thì đã phạm tội nhưng chưa xác định khoản; người tổ chức -> khoản 1; "
          "đồng phạm khác -> khoản 2; vẫn không áp dụng thời hiệu (Điều 28)",
          a == ("TRUE", "FALSE", "FALSE", "TRUE", "TRUE", "FALSE"), str(a))

    n_fail = sum(1 for *_, ok, _ in [(r[0], r[1], r[2]) for r in results] if not ok)
    print(f"\n{len(results) - n_fail}/{len(results)} kiểm tra đạt")
    (ROOT / "data" / "v2" / "verify_report.json").write_text(json.dumps(
        [{"check": n, "pass": ok, "detail": d} for n, ok, d in results], ensure_ascii=False, indent=1), encoding="utf-8")
    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main()
