# Báo cáo rà soát dữ liệu v1: nhãn do AI chấm (Kiro)

> **Lưu ý:** đây là nhãn do mô hình AI chấm, không phải rà soát thủ công của chuyên gia. Chỉ nên dùng làm nhãn sơ bộ hoặc làm người chấm thứ hai. Trước khi đưa số liệu vào luận văn, cần có người chấm độc lập ít nhất một phần mẫu và báo cáo Cohen's κ.

- Nguồn: `data/blhs_rules_final_all_normalized.json` (sha256 `bc0189a1…`), seed 42.
- File nhãn: `rules_review_sample_AI.csv`, `events_review_sample_AI.csv`. Hai file gốc `*_review_sample.csv` vẫn để trống.
- Mã nhãn: `tools/data_quality/ai_labels_rules.py`, `ai_labels_events.py`. Chạy lại bằng `apply_ai_labels.py`.
- Số liệu chi tiết: `review_scores_AI.json`.

## Cách chấm

- Mỗi quy tắc được đối chiếu với nguyên văn điều luật.
  - 75/150 quy tắc có điều kiện trùng nguyên văn một điểm định khung ở phần các tội phạm, và hệ quả trùng câu dẫn của đúng khoản đó. Script kiểm tra tự động xác nhận 74/75 khớp đúng khung. Ca còn lại (R046) là tình tiết giảm nhẹ ở Điều 51, cũng đúng.
  - 75 quy tắc còn lại (phần chung, khoản cơ bản, quy tắc diễn đạt lại) được đọc và chấm từng quy tắc.
- `h_faithful` đo độ trung thực với khoản hoặc điểm nguồn. Việc quy tắc định khung **không ghi yếu tố cấu thành cơ bản của tội** được ghi riêng bằng `h_missing_info=1` (mã `BASE_OFFENSE_OMITTED`), không tính là sai.

## Kết quả: quy tắc (150 mẫu, có trọng số theo tầng cho 2.884 quy tắc)

| Chỉ số | Ước lượng | CI 95% |
|---|---|---|
| Trung thực với khoản/điểm nguồn | **88,4%** | [82,8; 94,1] |
| Điều kiện đầy đủ | 88,6% | [82,9; 94,3] |
| Có phép hội (kể cả ngầm định: tội cơ bản ∧ tình tiết) | 89,6% | [85,7; 93,5] |
| Có phép tuyển (phương án thay thế) | 37,3% | [28,7; 46,0] |
| Có ngoại lệ liên quan | 0,6% | [0,1; 1,0] |
| Thiếu thông tin pháp lý quan trọng | 84,3% | [79,3; 89,3] |

Theo tầng, tỉ lệ trung thực là: P1 24/25, P2 22/25, S1 29/31, S2 31/39, S3 28/30. Tầng S2 (Điều 201–300) thấp nhất, chủ yếu do các quy tắc về pháp nhân.

**Các loại lỗi (16 quy tắc không trung thực; một quy tắc có thể mang nhiều mã):**

| Mã | Số quy tắc trong mẫu | Mô tả |
|---|---|---|
| `SUBJECT_SHOULD_BE_PHAP_NHAN` | 7 | Khoản xử lý pháp nhân thương mại nhưng chủ thể ghi "Người phạm tội" |
| `POINT_LETTER_PREFIX` | 6 | Điều kiện còn ký hiệu điểm "a)", "b)"… |
| `UNRESOLVED_REFERENCE` | 5 | "khoản 2/3 Điều này" không được thay bằng nội dung thật |
| `UNRESOLVED_LIST` | 5 | "các hành vi sau đây" nhưng không liệt kê hành vi |
| `CONDITION_WEAKENED` | 2 | Mất điều kiện chặt (ví dụ "cố ý", "trong thời gian thử thách") |
| `EXCEPTION_DROPPED` | 1 | Mất ngoại lệ "trừ trường hợp…" (Điều 14) |
| `MODALITY_ADDED` | 1 | Thêm "có thể" khi luật quy định bắt buộc (Điều 72) |

**Tình thái của hệ quả theo luật:** NONE 117, MUST 14, POSSIBLE 14, GRANTED 4, PROHIBITED 1. Có 3 quy tắc POSSIBLE và 3 quy tắc GRANTED đang bị gán `UNSPECIFIED`.

**Bộ dò từ khóa "hoặc":** bỏ sót 6/63 phép tuyển, không có báo động sai. Có thể dùng bộ dò này để ước lượng nhanh trên toàn bộ dữ liệu.

## Kết quả: chuẩn hóa sự kiện (100 lần xuất hiện, không trọng số)

| Tầng | n | Ánh xạ đúng |
|---|---|---|
| T1: bị gộp ở bước đồng nghĩa | 40 | 77,5% |
| T2: sự kiện có từ 3 cách diễn đạt trở lên | 16 | **50,0%** |
| T3: ngẫu nhiên | 44 | 93,2% |

Phân bố nhãn: CORRECT 80, TOO_BROAD 16, WRONG 4. Mã lỗi: `MODALITY_MERGE` 7, `SCOPE_LOST` 6, `DETAIL_LOST` 5, `HEADER_ONLY` 2, `CROSS_ARTICLE_REFERENCE` 2.

Ví dụ quan trọng:

- *Không chịu trách nhiệm hình sự* gộp cả "không phải chịu TNHS **về tội không tố giác**". Điều này sai về pháp lý: người đó vẫn có thể chịu TNHS về tội khác.
- *Được xóa án tích* gộp "được", "có thể quyết định" và "đương nhiên được" xóa án tích.
- *Bị phạt như sau:* là một sự kiện không có nội dung, dùng chung cho 35 điều.

## Mức độ phổ biến trên toàn bộ 2.884 quy tắc (đếm tự động)

| Vấn đề | Số quy tắc | Số điều |
|---|---|---|
| Hệ quả chỉ là câu dẫn "… như sau:" | 36 | 36 |
| Điều kiện tham chiếu "khoản/điểm … Điều này" | 124 | 54 |
| trong đó bị gộp thành sự kiện dùng chung giữa các điều | 71 | (6 sự kiện) |
| Điều kiện bắt đầu bằng ký hiệu điểm "a)" | 112 | |
| Điều kiện còn "sau đây/như sau" chưa giải | 115 | 106 |

Benchmark 250 câu không dùng quy tắc nào thuộc các nhóm trên. Vì vậy các lỗi này **không ảnh hưởng đến kết quả 96,80%**. Tuy vậy, chúng sẽ tạo liên kết giả khi mở rộng đồ thị (Việc 1). Ví dụ, sự kiện "C) Phạm tội thuộc trường hợp quy định tại khoản 3 Điều này" đang nối 21 điều luật khác nhau.

## Ý nghĩa cho các việc tiếp theo

1. **Việc 2 (tách AND/OR) có cơ sở rõ ràng.** Khoảng 37% quy tắc có phép tuyển, và gần 90% có phép hội nếu tính phép hội ngầm định "tội cơ bản ∧ tình tiết định khung". Việc nối tình tiết định khung với tội cơ bản là cách trực tiếp nhất để tạo quy tắc nhiều tiền đề thật.
2. **Cần sửa trước Việc 1:** thay tham chiếu "khoản X Điều này" bằng nội dung thật; tách hoặc gán đúng chủ thể pháp nhân; bỏ ký hiệu điểm; loại sự kiện chỉ là câu dẫn.
3. **Chuẩn hóa sự kiện:** tách tình thái (được / có thể được / đương nhiên được) và phạm vi ("về tội X"). Tầng T2 chỉ đúng 50%, nên các sự kiện được gộp nhiều nhất cần rà soát lại.
