"""Việc 1: quy tắc nối liên điều cho bộ v2 (đối chiếu nguyên văn BLHS).

  Điều 9   khung hình phạt của khoản được áp dụng -> mức cao nhất của khung -> loại tội phạm
  Điều 27  loại tội phạm -> thời hiệu truy cứu; [thời hiệu N năm] ∧ [đã qua N năm] -> hết thời hiệu
  Điều 28  tội thuộc Chương XIII, XXVI, khoản 3–4 Điều 353, 354 -> không áp dụng thời hiệu (ngoại lệ của Điều 27)
  Điều 12  người từ đủ 14 đến dưới 16 tuổi chỉ chịu TNHS về tội rất nghiêm trọng / đặc biệt nghiêm trọng
           tại 28 điều được liệt kê; người chưa đủ 14 tuổi không chịu TNHS -> ngoại lệ của mọi khung hình phạt
           (thể nhân) theo từng điều; Điều 14 khoản 3: chuẩn bị phạm tội tại Điều 123, 168
  Điều 17  "phạm tội có tổ chức" (định nghĩa) -> tình tiết "Có tổ chức" ở các điều tội phạm
  Điều 39  khung có tù chung thân -> có thể bị phạt tù chung thân, trừ người dưới 18 tuổi phạm tội
  Điều 40  khung có tử hình -> có thể bị phạt tử hình, trừ nhóm không áp dụng tử hình ở khoản 2
           (người dưới 18 tuổi khi phạm tội, phụ nữ có thai, phụ nữ nuôi con dưới 36 tháng tuổi, người đủ 75 tuổi)
Chương được xác định từ tiêu đề chương trong văn bản (Chương XIII: Điều 108–122; XXVI: Điều 421–425).
"""
from __future__ import annotations

CLASS_EVENT_DIEU9 = {  # sự kiện điều kiện của các quy tắc Điều 9 đã có trong v1
    "IT_NGHIEM_TRONG": "khung_hinh_phat_cao_nhat_den_03_nam_tu",
    "NGHIEM_TRONG": "khung_hinh_phat_cao_nhat_tren_03_nam_den_07_nam_tu",
    "RAT_NGHIEM_TRONG": "khung_hinh_phat_cao_nhat_tren_07_nam_den_15_nam_tu",
    "DAC_BIET_NGHIEM_TRONG": "khung_hinh_phat_cao_nhat_tren_15_nam_tu_tu_chung_than_hoac_tu_hinh",
}
CLASS_NAME = {"IT_NGHIEM_TRONG": "ít nghiêm trọng", "NGHIEM_TRONG": "nghiêm trọng",
              "RAT_NGHIEM_TRONG": "rất nghiêm trọng", "DAC_BIET_NGHIEM_TRONG": "đặc biệt nghiêm trọng"}
CLASS_RESULT = {"IT_NGHIEM_TRONG": "toi_pham_it_nghiem_trong", "NGHIEM_TRONG": "toi_pham_nghiem_trong",
                "RAT_NGHIEM_TRONG": "toi_pham_rat_nghiem_trong", "DAC_BIET_NGHIEM_TRONG": "toi_pham_dac_biet_nghiem_trong"}
THOI_HIEU_NAM = {"IT_NGHIEM_TRONG": 5, "NGHIEM_TRONG": 10, "RAT_NGHIEM_TRONG": 15, "DAC_BIET_NGHIEM_TRONG": 20}
CHUONG_XIII = range(108, 123)
CHUONG_XXVI = range(421, 426)
DIEU12_K2 = [123, 134, 141, 142, 143, 144, 150, 151, 168, 169, 170, 171, 173, 178, 248, 249, 250, 251, 252, 265,
             266, 286, 287, 289, 290, 299, 303, 304]
AGE_14_16 = ("nguoi_tu_du_14_den_duoi_16_tuoi", "Người từ đủ 14 tuổi đến dưới 16 tuổi")
AGE_UNDER_14 = ("nguoi_chua_du_14_tuoi", "Người chưa đủ 14 tuổi")
DANH_MUC_14_16 = "nguoi_tu_du_14_den_duoi_16_tuoi_pham_toi_thuoc_danh_muc"  # sự kiện v1 của Điều 12 -> chịu TNHS
KHONG_AP_DUNG_THOI_HIEU = "khong_ap_dung_thoi_hieu_truy_cuu_trach_nhiem_hinh_su"
NHOM_KHONG_THOI_HIEU = "toi_pham_thuoc_nhom_khong_ap_dung_thoi_hieu_truy_cuu"  # sự kiện v1 của Điều 28
HET_THOI_HIEU = "het_thoi_hieu_truy_cuu_trach_nhiem_hinh_su"  # sự kiện v1 của Điều 27 -> không bị truy cứu
TINH_LAI = "tinh_lai_thoi_hieu_truy_cuu_trach_nhiem_hinh_su"
ALIASES = [  # (định nghĩa ở phần chung, tình tiết ở các điều tội phạm, điều nguồn)
    ("pham_toi_co_to_chuc", "co_to_chuc", 17),
]
DUOI_18 = "nguoi_duoi_18_tuoi_pham_toi"  # sự kiện v1 của Điều 39
NHOM_KHONG_TU_HINH = "thuoc_nhom_khong_ap_dung_tu_hinh"  # sự kiện v1 của Điều 40 khoản 2
