"""Quy tắc viết tay cho phần chung (Điều 14, 62, 66, 72), đối chiếu nguyên văn BLHS (VBHN 135/VBHN-VPQH).

Mỗi mục: rule_id, article, subject, conditions [(event_id, tên)], effect (event_id, tên),
exceptions [(event_id, tên)], effect_modality, source (khoản/điểm), replaces (index quy tắc v1).
Sự kiện "…__co_the" là khả năng pháp lý; chỉ trở thành sự kiện thực khi có quyết định của Tòa án
(quy tắc *_quyet_dinh). Sự kiện đã có trong v2 được dùng lại đúng id để giữ liên kết.
"""

E = lambda i, n: (i, n)  # noqa: E731

# ---- sự kiện dùng chung
VKS = E("de_nghi_cua_vien_truong_vien_kiem_sat", "Có đề nghị của Viện trưởng Viện kiểm sát")
KHONG_NGUY_HIEM = E("khong_con_nguy_hiem_cho_xa_hoi", "Xét thấy người đó không còn nguy hiểm cho xã hội")
BENH = E("mac_benh_hiem_ngheo", "Mắc bệnh hiểm nghèo")
TU_14_16 = E("nguoi_tu_du_14_den_duoi_16_tuoi", "Người từ đủ 14 tuổi đến dưới 16 tuổi")
CB = E("chuan_bi_pham_toi", "Chuẩn bị phạm tội")
THA_TU = E("tha_tu_truoc_thoi_han_co_dieu_kien", "Được tha tù trước thời hạn có điều kiện")
THU_THACH = E("trong_thoi_gian_thu_thach_tha_tu", "Trong thời gian thử thách của tha tù trước thời hạn")
CQ_THA = E("de_nghi_cua_co_quan_thi_hanh_an_hinh_su", "Có đề nghị của cơ quan thi hành án hình sự có thẩm quyền")

RULES: list[dict] = []


def R(rid, art, subject, conds, effect, *, exc=(), mod="UNSPECIFIED", src="", replaces=(), note=""):
    RULES.append(dict(rule_id=rid, article=art, subject=subject, conditions=list(conds), effect=effect,
                      exceptions=list(exc), effect_modality=mod, source=src, replaces=list(replaces), note=note))


# ======================================================== Điều 14. Chuẩn bị phạm tội
NHOM_LOAI_TRU = E("thanh_lap_tham_gia_nhom_toi_pham_theo_dieu_109_113_299",
                  "Thành lập hoặc tham gia nhóm tội phạm thuộc Điều 109, điểm a khoản 2 Điều 113 hoặc điểm a khoản 2 Điều 299")
for i, (eid, name) in enumerate([
        ("tim_kiem_sua_soan_cong_cu_phuong_tien_de_thuc_hien_toi_pham", "Tìm kiếm, sửa soạn công cụ, phương tiện để thực hiện tội phạm"),
        ("tao_ra_dieu_kien_khac_de_thuc_hien_toi_pham", "Tạo ra những điều kiện khác để thực hiện tội phạm"),
        ("thuc_hien_hanh_vi_chuan_bi_cho_toi_pham", "Thực hiện hành vi chuẩn bị cho tội phạm")]):
    R(f"m_d14_k1_{i}", 14, "Người thực hiện hành vi", [(eid, name)], CB, mod="DEFINITIONAL", src="khoản 1",
      replaces=[29] if i == 2 else [])
R("m_d14_k1_nhom", 14, "Người thực hiện hành vi",
  [E("thanh_lap_tham_gia_nhom_toi_pham", "Thành lập, tham gia nhóm tội phạm")], CB,
  exc=[NHOM_LOAI_TRU], mod="DEFINITIONAL", src="khoản 1 (ngoại lệ: Điều 109, 113 khoản 2 điểm a, 299 khoản 2 điểm a)",
  note="v1 bỏ mất ngoại lệ 'trừ trường hợp ...'")
DS_K2 = [108, 109, 110, 111, 112, 113, 114, 115, 116, 117, 118, 119, 120, 121, 123, 134, 168, 169, 207, 299, 300,
         301, 302, 303, 324]
for n in DS_K2:
    R(f"m_d14_k2_d{n}", 14, "Người chuẩn bị phạm tội",
      [CB, E(f"muc_dich_thuc_hien_toi_pham_dieu_{n}", f"Mục đích là thực hiện tội phạm quy định tại Điều {n}")],
      E(f"d{n}__chuan_bi", f"Chuẩn bị phạm tội quy định tại Điều {n}"), mod="DEFINITIONAL", src="khoản 2")
    R(f"m_d14_k2_tnhs_d{n}", 14, "Người chuẩn bị phạm tội", [E(f"d{n}__chuan_bi", "")],
      E("chiu_trach_nhiem_hinh_su__ve_chuan_bi_pham_toi", "Chịu trách nhiệm hình sự về hành vi chuẩn bị phạm tội"),
      exc=[] if n in (123, 168) else [TU_14_16], mod="IMPOSED", src="khoản 2, 3",
      replaces=[30] if n == DS_K2[0] else [],
      note="khoản 3: người từ đủ 14 đến dưới 16 tuổi chỉ chịu TNHS khi chuẩn bị phạm tội tại Điều 123, 168")

# ======================================================== Điều 62. Miễn chấp hành hình phạt
MIEN = E("mien_chap_hanh_hinh_phat", "Được miễn chấp hành hình phạt")
MIEN_CT = E("mien_chap_hanh_hinh_phat__co_the", "Có thể được miễn chấp hành hình phạt")
R("m_d62_k1", 62, "Người bị kết án", [E("duoc_dac_xa_hoac_dai_xa", "Được đặc xá hoặc đại xá")], MIEN,
  mod="GRANTED", src="khoản 1", replaces=[170])
K2_BASE = [E("bi_ket_an_cai_tao_khong_giam_giu_hoac_tu_den_03_nam", "Bị kết án cải tạo không giam giữ hoặc tù có thời hạn đến 03 năm"),
           E("chua_chap_hanh_hinh_phat", "Chưa chấp hành hình phạt"), VKS]
for i, alt in enumerate([[E("lap_cong_sau_khi_bi_ket_an", "Sau khi bị kết án đã lập công")], [BENH],
                         [E("chap_hanh_tot_phap_luat", "Chấp hành tốt pháp luật"),
                          E("hoan_canh_gia_dinh_dac_biet_kho_khan", "Có hoàn cảnh gia đình đặc biệt khó khăn"), KHONG_NGUY_HIEM]]):
    R(f"m_d62_k2{'abc'[i]}", 62, "Người bị kết án", K2_BASE + alt, MIEN_CT, mod="POSSIBLE_GRANTED",
      src=f"khoản 2 điểm {'abc'[i]}", replaces=[[171], [172], [173]][i],
      note="v1 thiếu 'theo đề nghị của Viện trưởng VKS'" if i == 2 else "")
R("m_d62_k12_quyet_dinh", 62, "Tòa án", [MIEN_CT, E("toa_an_quyet_dinh_mien_chap_hanh_hinh_phat", "Tòa án quyết định miễn chấp hành hình phạt")],
  MIEN, mod="GRANTED", src="khoản 2 (quyết định của Tòa án)")
TOAN_BO_CT = E("mien_toan_bo_hinh_phat__co_the", "Có thể được miễn chấp hành toàn bộ hình phạt")
for i, alt in enumerate([[E("da_lap_cong_lon", "Đã lập công lớn")], [BENH]]):
    R(f"m_d62_k3_{i}", 62, "Người bị kết án",
      [E("bi_ket_an_tu_tren_03_nam", "Bị kết án phạt tù có thời hạn trên 03 năm"), E("chua_chap_hanh_hinh_phat", ""),
       *alt, KHONG_NGUY_HIEM, VKS], TOAN_BO_CT, mod="POSSIBLE_GRANTED", src="khoản 3", replaces=[174] if i == 0 else [])
PHAN_CT = E("mien_phan_hinh_phat_con_lai__co_the", "Có thể được miễn chấp hành phần hình phạt còn lại")
for i, alt in enumerate([[E("da_lap_cong", "Đã lập công")],
                         [E("chap_hanh_tot_phap_luat", ""), E("hoan_canh_gia_dinh_dac_biet_kho_khan", "")]]):
    R(f"m_d62_k4_{i}", 62, "Người bị kết án",
      [E("bi_ket_an_tu_den_03_nam", "Bị kết án phạt tù đến 03 năm"),
       E("da_duoc_tam_dinh_chi_chap_hanh_hinh_phat", "Đã được tạm đình chỉ chấp hành hình phạt"),
       E("trong_thoi_gian_tam_dinh_chi", "Trong thời gian được tạm đình chỉ"), *alt, KHONG_NGUY_HIEM, VKS],
      PHAN_CT, mod="POSSIBLE_GRANTED", src="khoản 4")
TIEN_CT = E("mien_phan_tien_phat_con_lai__co_the", "Có thể được miễn chấp hành phần tiền phạt còn lại")
K5 = [E("bi_ket_an_phat_tien", "Bị kết án phạt tiền"), E("da_tich_cuc_chap_hanh_mot_phan_tien_phat", "Đã tích cực chấp hành được một phần hình phạt tiền"), VKS]
R("m_d62_k5_0", 62, "Người bị kết án", K5 + [
    E("lam_vao_hoan_canh_kinh_te_dac_biet_kho_khan_keo_dai", "Lâm vào hoàn cảnh kinh tế đặc biệt khó khăn kéo dài do thiên tai, hỏa hoạn, tai nạn hoặc ốm đau"),
    E("khong_the_tiep_tuc_chap_hanh_phan_tien_phat_con_lai", "Không thể tiếp tục chấp hành phần tiền phạt còn lại")],
  TIEN_CT, mod="POSSIBLE_GRANTED", src="khoản 5", replaces=[175])
R("m_d62_k5_1", 62, "Người bị kết án", K5 + [E("da_lap_cong_lon", "")], TIEN_CT, mod="POSSIBLE_GRANTED", src="khoản 5")
R("m_d62_k6", 62, "Người bị kết án",
  [E("bi_phat_cam_cu_tru_hoac_quan_che", "Bị phạt cấm cư trú hoặc quản chế"),
   E("da_chap_hanh_mot_phan_hai_thoi_han_hinh_phat", "Đã chấp hành được một phần hai thời hạn hình phạt"),
   E("cai_tao_tot", "Cải tạo tốt"), E("de_nghi_cua_co_quan_co_tham_quyen", "Có đề nghị của cơ quan có thẩm quyền")],
  PHAN_CT, mod="POSSIBLE_GRANTED", src="khoản 6", replaces=[176])
for ct, actual in ((TOAN_BO_CT, E("mien_toan_bo_hinh_phat", "Được miễn chấp hành toàn bộ hình phạt")),
                   (PHAN_CT, E("mien_phan_hinh_phat_con_lai", "Được miễn chấp hành phần hình phạt còn lại")),
                   (TIEN_CT, E("mien_phan_tien_phat_con_lai", "Được miễn chấp hành phần tiền phạt còn lại"))):
    R(f"m_d62_quyet_dinh_{actual[0]}", 62, "Tòa án",
      [ct, E(f"toa_an_quyet_dinh_{actual[0]}", f"Tòa án quyết định: {actual[1][:1].lower() + actual[1][1:]}")],
      actual, mod="GRANTED", src="khoản 3–6 (quyết định của Tòa án)")
    R(f"m_d62_k7_{actual[0]}", 62, "Người được miễn chấp hành hình phạt", [actual],
      E("van_phai_thuc_hien_nghia_vu_dan_su", "Vẫn phải thực hiện nghĩa vụ dân sự"), mod="IMPOSED", src="khoản 7")

# ======================================================== Điều 66. Tha tù trước thời hạn có điều kiện
DU_DK = E("du_dieu_kien_tha_tu_truoc_thoi_han", "Đủ điều kiện tha tù trước thời hạn")
LOAI_TRU_66 = E("d66__thuoc_khoan_2_khong_ap_dung", "Thuộc trường hợp không áp dụng tha tù trước thời hạn (khoản 2 Điều 66)")
K1_COMMON = [E("pham_toi_lan_dau", "Phạm tội lần đầu"), E("co_nhieu_tien_bo_y_thuc_cai_tao_tot", "Có nhiều tiến bộ, có ý thức cải tạo tốt"),
             E("co_noi_cu_tru_ro_rang", "Có nơi cư trú rõ ràng"),
             E("da_chap_hanh_xong_phat_tien_boi_thuong_an_phi", "Đã chấp hành xong hình phạt tiền, nghĩa vụ bồi thường thiệt hại và án phí")]
BASES = [[E("dang_chap_hanh_an_tu_ve_toi_it_nghiem_trong", "Đang chấp hành án phạt tù về tội phạm ít nghiêm trọng")],
         [E("dang_chap_hanh_an_tu_ve_toi_nghiem_trong_tro_len", "Đang chấp hành án phạt tù về tội phạm nghiêm trọng, rất nghiêm trọng hoặc đặc biệt nghiêm trọng"),
          E("da_duoc_giam_thoi_han_chap_hanh_an_tu", "Đã được giảm thời hạn chấp hành án phạt tù")]]
THOI_GIAN = [[E("da_chap_hanh_mot_phan_hai_muc_phat_tu", "Đã chấp hành được ít nhất một phần hai mức phạt tù (hoặc 15 năm nếu chung thân đã giảm)")],
             [E("thuoc_doi_tuong_uu_tien_tha_tu", "Là người có công với cách mạng, thân nhân người có công, người đủ 70 tuổi trở lên, người khuyết tật nặng hoặc phụ nữ nuôi con dưới 36 tháng tuổi"),
              E("da_chap_hanh_mot_phan_ba_muc_phat_tu", "Đã chấp hành được ít nhất một phần ba mức phạt tù (hoặc 12 năm nếu chung thân đã giảm)")]]
for i, b in enumerate(BASES):
    for j, t in enumerate(THOI_GIAN):
        R(f"m_d66_k1_{i}{j}", 66, "Người đang chấp hành án phạt tù", b + K1_COMMON + t, DU_DK,
          exc=[LOAI_TRU_66], mod="DEFINITIONAL", src="khoản 1 điểm a–e", replaces=[])
R("m_d66_k1_kha_nang", 66, "Người đang chấp hành án phạt tù", [DU_DK],
  E("tha_tu_truoc_thoi_han_co_dieu_kien__co_the", "Có thể được tha tù trước thời hạn có điều kiện"),
  mod="POSSIBLE_GRANTED", src="khoản 1", replaces=[185])
for i, (eid, name) in enumerate([
        ("bi_ket_an_ve_toi_chuong_xiii_xxvi_hoac_dieu_299", "Bị kết án về tội tại Chương XIII, Chương XXVI hoặc Điều 299"),
        ("bi_ket_an_10_nam_tu_tro_len_toi_chuong_xiv_do_co_y", "Bị kết án 10 năm tù trở lên về tội tại Chương XIV do cố ý"),
        ("bi_ket_an_07_nam_tu_tro_len_toi_168_169_248_251_252", "Bị kết án 07 năm tù trở lên về tội tại Điều 168, 169, 248, 251 hoặc 252"),
        ("bi_ket_an_tu_hinh_duoc_an_giam", "Bị kết án tử hình được ân giảm"),
        ("thuoc_truong_hop_khoan_3_dieu_40", "Thuộc trường hợp quy định tại khoản 3 Điều 40")]):
    R(f"m_d66_k2_{i}", 66, "Người bị kết án", [(eid, name)], LOAI_TRU_66, mod="DEFINITIONAL", src=f"khoản 2 điểm {'ab'[i > 2]}")
R("m_d66_k3", 66, "Tòa án", [E("tha_tu_truoc_thoi_han_co_dieu_kien__co_the", ""), CQ_THA,
                              E("toa_an_quyet_dinh_tha_tu_truoc_thoi_han", "Tòa án quyết định tha tù trước thời hạn có điều kiện")],
  THA_TU, mod="GRANTED", src="khoản 3")
R("m_d66_k3_nghia_vu", 66, "Người được tha tù trước thời hạn", [THA_TU],
  E("phai_thuc_hien_nghia_vu_trong_thoi_gian_thu_thach", "Phải thực hiện các nghĩa vụ trong thời gian thử thách"),
  mod="IMPOSED", src="khoản 3", replaces=[186])
for i, v in enumerate([E("co_y_vi_pham_nghia_vu_02_lan_tro_len", "Cố ý vi phạm nghĩa vụ 02 lần trở lên"),
                       E("bi_xu_phat_vi_pham_hanh_chinh_02_lan_tro_len", "Bị xử phạt vi phạm hành chính 02 lần trở lên")]):
    R(f"m_d66_k4_{i}", 66, "Tòa án", [THA_TU, THU_THACH, v],
      E("co_the_bi_huy_quyet_dinh_tha_tu_truoc_thoi_han", "Có thể bị hủy quyết định tha tù trước thời hạn và buộc chấp hành phần hình phạt tù còn lại"),
      mod="POSSIBLE_IMPOSED", src="khoản 4 đoạn 1", replaces=[187] if i == 0 else [],
      note="v1 mất 'cố ý' và 'trong thời gian thử thách'")
R("m_d66_k4_toi_moi", 66, "Tòa án", [THA_TU, THU_THACH, E("thuc_hien_hanh_vi_pham_toi_moi", "Thực hiện hành vi phạm tội mới")],
  E("tong_hop_hinh_phat_cua_nhieu_ban_an", "Tổng hợp hình phạt của nhiều bản án"), mod="IMPOSED", src="khoản 4 đoạn 2 (dẫn Điều 56)",
  replaces=[188])
R("m_d66_k5", 66, "Tòa án", [THA_TU, E("da_chap_hanh_mot_phan_hai_thoi_gian_thu_thach", "Đã chấp hành được ít nhất một phần hai thời gian thử thách"),
                              E("co_nhieu_tien_bo", "Có nhiều tiến bộ"), CQ_THA],
  E("co_the_duoc_rut_ngan_thoi_gian_thu_thach", "Có thể được rút ngắn thời gian thử thách"), mod="POSSIBLE_GRANTED", src="khoản 5",
  replaces=[189])

# ======================================================== Điều 72. Xóa án tích trong trường hợp đặc biệt
R("m_d72_dieu_kien", 72, "Người bị kết án",
  [E("co_bieu_hien_tien_bo_ro_ret", "Có những biểu hiện tiến bộ rõ rệt"), E("da_lap_cong", ""),
   E("duoc_co_quan_to_chuc_hoac_chinh_quyen_dia_phuong_de_nghi", "Được cơ quan, tổ chức nơi công tác hoặc chính quyền địa phương nơi cư trú đề nghị"),
   E("da_bao_dam_mot_phan_ba_thoi_han_xoa_an_tich", "Đã bảo đảm được ít nhất một phần ba thời hạn tại khoản 2 Điều 70 và khoản 2 Điều 71")],
  E("du_dieu_kien_xoa_an_tich_dac_biet", "Đủ điều kiện xóa án tích đặc biệt"), mod="DEFINITIONAL", src="Điều 72")
R("m_d72_xoa_an_tich", 72, "Tòa án", [E("du_dieu_kien_xoa_an_tich_dac_biet", "")],
  E("xoa_an_tich", "Được xóa án tích"), mod="GRANTED", src="Điều 72", replaces=[201],
  note="Luật ghi 'Tòa án quyết định việc xóa án tích' (không phải 'có thể'); v1 ghi 'có thể quyết định'")
