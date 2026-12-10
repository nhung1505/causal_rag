# Nhãn AI (Kiro) cho mẫu sự kiện review_v1: (mapping, modality_lost, should_split, notes)
# Mặc định: CORRECT, 0, 0. should_split chỉ áp dụng cho ĐIỀU KIỆN có phương án thay thế/hội;
# danh sách lựa chọn hình phạt ("phạt tiền ... hoặc phạt tù ...") không tính là cần tách.
# TOO_BROAD/WRONG được gán theo tính chất của sự kiện đích (gộp khái niệm khác nghĩa), nên mọi
# lần xuất hiện ánh xạ vào cùng sự kiện đó nhận cùng nhãn.
DEFAULT = ("CORRECT", "0", "0", "")
LABELS = {
 "E003": ("WRONG", "0", "0", "HEADER_ONLY: 'Bị phạt như sau:' không có nội dung, dùng chung 35 điều"),
 "E074": ("WRONG", "0", "0", "HEADER_ONLY: 'Bị phạt như sau:' không có nội dung, dùng chung 35 điều"),
 "E063": ("WRONG", "0", "0", "CROSS_ARTICLE_REFERENCE: 'khoản 3 Điều này' dùng chung 21 điều khác nhau"),
 "E067": ("WRONG", "0", "0", "CROSS_ARTICLE_REFERENCE: 'khoản 3 Điều này' dùng chung 21 điều khác nhau"),
 "E006": ("CORRECT", "0", "1", "UNRESOLVED_REFERENCE trong tên sự kiện"),
 "E010": ("TOO_BROAD", "0", "0", "MODALITY_MERGE: gộp 'được', 'có thể', 'đương nhiên được' xóa án tích"),
 "E059": ("TOO_BROAD", "1", "0", "MODALITY_MERGE: 'có thể quyết định' bị gán vào 'Được xóa án tích'"),
 "E040": ("TOO_BROAD", "0", "0", "MODALITY_MERGE: gộp 'bị' và 'có thể' đình chỉ vĩnh viễn"),
 "E075": ("TOO_BROAD", "0", "0", "MODALITY_MERGE: gộp 'bị' và 'có thể' đình chỉ vĩnh viễn"),
 "E051": ("TOO_BROAD", "0", "0", "MODALITY_MERGE + SCOPE_LOST: gộp 'có thể được' và 'được miễn ... về tội định phạm'"),
 "E072": ("TOO_BROAD", "0", "0", "MODALITY_MERGE + SCOPE_LOST: gộp 'có thể được' và 'được miễn ... về tội định phạm'"),
 "E054": ("TOO_BROAD", "0", "0", "MODALITY_MERGE: gộp 'được' và 'có thể được' tha tù"),
 "E020": ("TOO_BROAD", "0", "0", "SCOPE_LOST: gộp TNHS chung với TNHS về tội cụ thể (che giấu, không tố giác)"),
 "E045": ("TOO_BROAD", "0", "0", "SCOPE_LOST: gộp TNHS chung với TNHS về tội cụ thể"),
 "E033": ("TOO_BROAD", "0", "0", "SCOPE_LOST: gộp 'không chịu TNHS' chung với 'không chịu TNHS về tội X'"),
 "E080": ("TOO_BROAD", "0", "0", "SCOPE_LOST: 'không chịu TNHS về tội không tố giác' thành 'Không chịu TNHS' (sai về pháp lý)"),
 "E022": ("TOO_BROAD", "0", "0", "DETAIL_LOST: gộp các thời hạn hoãn khác nhau"),
 "E097": ("TOO_BROAD", "0", "0", "DETAIL_LOST: gộp các thời hạn hoãn khác nhau"),
 "E058": ("TOO_BROAD", "0", "0", "DETAIL_LOST: gộp các tỷ lệ khấu trừ khác nhau (1:1 tù, 1:3 cải tạo)"),
 "E098": ("TOO_BROAD", "0", "0", "DETAIL_LOST: gộp các tỷ lệ khấu trừ khác nhau"),
 "E092": ("TOO_BROAD", "0", "1", "DETAIL_LOST: mất 'gây thiệt hại' và 'quốc phòng, an ninh'"),
 "E018": ("CORRECT", "0", "0", "UNRESOLVED_LIST trong cụm gốc"),
 "E031": ("CORRECT", "0", "1", ""), "E034": ("CORRECT", "0", "1", ""), "E035": ("CORRECT", "0", "1", ""),
 "E062": ("CORRECT", "0", "1", ""), "E077": ("CORRECT", "0", "1", ""), "E079": ("CORRECT", "0", "1", ""),
 "E086": ("CORRECT", "0", "1", ""), "E088": ("CORRECT", "0", "1", ""), "E099": ("CORRECT", "0", "1", ""),
 "E043": ("CORRECT", "0", "1", ""), "E100": ("CORRECT", "0", "1", "hệ quả gồm hai phần (miễn TNHS và trả lại của)"),
}
