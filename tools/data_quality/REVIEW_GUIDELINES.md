# Hướng dẫn rà soát dữ liệu (Việc 4)

Mục tiêu: đo độ chính xác của bước trích xuất quy tắc (a1) và chuẩn hóa sự kiện (a2) trên mẫu ngẫu nhiên, để báo cáo trong luận văn và làm mốc so sánh cho các phiên bản dữ liệu sau.

- File chấm: `data_quality/review_v1/rules_review_sample.csv` và `events_review_sample.csv`.
- Chỉ điền các cột bắt đầu bằng `h_`, cùng cột `reviewer` (ghi tên viết tắt). Không sửa các cột khác.
- Các cột `auto_*` chỉ là gợi ý do máy dò từ khóa. Chúng có thể sai và **không** thay cho đánh giá của bạn.
- Luôn đối chiếu với cột `article_content`, tức nguyên văn điều luật. Không dựa vào hiểu biết bên ngoài điều luật đó.
- Nếu có hai người chấm, mỗi người chấm trên **bản sao riêng** và không trao đổi trong lúc chấm. Sau đó chạy script tính độ đồng thuận (Cohen's κ).

## A. File quy tắc (`rules_review_sample.csv`)

| Cột | Giá trị | Cách chấm |
|---|---|---|
| `h_faithful` | `1` / `0` | `1` nếu toàn bộ quy tắc (điều kiện → hệ quả) đúng với điều luật và không thêm nội dung ngoài điều luật. |
| `h_condition_correct` | `1` / `partial` / `0` | `partial` nếu đúng nhưng thiếu một phần điều kiện (ví dụ bỏ mất một vế "và"). |
| `h_effect_correct` | `1` / `partial` / `0` | Như trên, áp dụng cho hệ quả. Sai khung hình phạt, sai số năm thì chấm `0`. |
| `h_subject_correct` | `1` / `0` / `na` | Chủ thể pháp lý có đúng không. Chấm `na` nếu điều luật không xác định chủ thể. |
| `h_has_conjunction` | `1` / `0` | Điều kiện **theo luật** có từ hai yếu tố trở lên phải thỏa đồng thời không (dù đã bị gộp thành một câu). |
| `h_has_disjunction` | `1` / `0` | Điều kiện có các phương án thay thế ("hoặc", liệt kê a), b), c)…) không. |
| `h_has_exception` | `1` / `0` | Điều luật có ngoại lệ ("trừ trường hợp…", "nếu không…") liên quan đến quy tắc này không. |
| `h_modality_effect` | `MUST` / `GRANTED` / `POSSIBLE` / `PROHIBITED` / `NONE` | Tình thái của hệ quả theo luật: "phải/bị" → `MUST`; "được" → `GRANTED`; "có thể (được)" → `POSSIBLE`; "không được/cấm" → `PROHIBITED`; câu định nghĩa hoặc khung hình phạt → `NONE`. |
| `h_missing_info` | `1` / `0` | Quy tắc bỏ mất thông tin pháp lý quan trọng (mức hình phạt bổ sung, điều kiện thời gian…). |
| `h_notes` | tự do | Ghi lý do khi chấm `0` hoặc `partial`. |

Ví dụ với quy tắc 47 (Điều 22): `h_faithful=1`, `h_condition_correct=1`, `h_has_conjunction=1` (vì có "rõ ràng quá mức cần thiết **và** không phù hợp…"), `h_has_disjunction=0`, `h_modality_effect=NONE` (câu định nghĩa).

## B. File sự kiện (`events_review_sample.csv`)

Mỗi dòng là một lần một cụm điều kiện hoặc hệ quả (`surface_text`) được ánh xạ về sự kiện chuẩn hóa (`event_name`). Cột `other_variants_sample` liệt kê các cách diễn đạt khác đang được gộp vào cùng sự kiện đó.

| Cột | Giá trị | Cách chấm |
|---|---|---|
| `h_mapping` | `CORRECT` / `TOO_BROAD` / `TOO_NARROW` / `WRONG` | `CORRECT`: cùng khái niệm pháp lý. `TOO_BROAD`: sự kiện chuẩn hóa gộp cả những khái niệm khác nghĩa, ví dụ "Miễn TNHS" bị gộp với "Không phải chịu TNHS". `TOO_NARROW`: lẽ ra phải gộp vào một sự kiện khác đã có. `WRONG`: khác nghĩa hoàn toàn. |
| `h_modality_lost` | `1` / `0` | `1` nếu cụm gốc có tình thái ("có thể được", "phải") mà tên sự kiện chuẩn hóa làm mất hoặc đổi tình thái. |
| `h_should_split` | `1` / `0` | `1` nếu cụm gốc nên tách thành nhiều sự kiện (do có "và" hoặc "hoặc"). |
| `h_notes` | tự do | Ghi lý do. |

## C. Số liệu sẽ báo cáo

- Độ chính xác trích xuất: tỉ lệ `h_faithful=1`, kèm khoảng tin cậy 95% (Wilson), tính chung và theo từng tầng.
- Tỉ lệ quy tắc có phép hội, phép tuyển hoặc ngoại lệ bị gộp. Con số này cho biết cần tách bao nhiêu ở Việc 2.
- Phân bố tình thái thật so với nhãn `modality` hiện có.
- Độ chính xác chuẩn hóa sự kiện (`h_mapping=CORRECT`) theo từng tầng, và tỉ lệ mất tình thái.
- Nếu có hai người chấm: Cohen's κ cho các cột `h_faithful`, `h_mapping`, `h_modality_effect`.
