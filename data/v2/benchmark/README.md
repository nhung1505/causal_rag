# Benchmark v2 (Việc 3)

Benchmark này được sinh tự động từ bộ quy tắc v2 (`data/v2/blhs_rules_v2.json`). **Mọi nhãn chuẩn đều do LegalSCM tính**, không suy từ tính đạt được trên đồ thị. Benchmark cũ (`data/blhs_multihop_benchmark_250.json`) được giữ nguyên.

Phiên bản hiện tại: `3.1-v2-legalscm-gold-branching` (547 câu). Bản trước (`3.0`, 429 câu) có hai lỗi nhãn đã sửa ở bản này, xem mục "Thay đổi so với bản 3.0".

| File | Nội dung |
|---|---|
| `blhs_benchmark_v2.json` | 547 câu hỏi (toàn bộ) |
| `blhs_benchmark_v2_test.json`, `blhs_benchmark_v2_dev.json` | Tách theo cụm: 384 câu test và 163 câu dev. Không cụm nào nằm ở cả hai phần |
| `blhs_benchmark_v2_verify_report.json` | Kết quả kiểm tra độc lập |
| `benchmark_v1_vs_v2.json` | So sánh với benchmark cũ |

Lệnh sinh lại và kiểm tra:

```bash
.venv-v2/bin/python tools/benchmark_v2/generate.py          # khoảng 25–40 phút trên M1 8 GB; chạy trong terminal riêng, không để máy ngủ
.venv-v2/bin/python tools/benchmark_v2/verify_benchmark.py  # tính lại nhãn từ gold_spec + nạp bằng Bước 7
.venv-v2/bin/python tools/benchmark_v2/compare_benchmarks.py
.venv-v2/bin/python tools/data_quality/branching_stats.py --output data_quality/branching_stats.json
```

Benchmark đọc `data/v2/raw_articles_v2.json` (dữ liệu thô đã sửa lỗi tách điều) do `tools/data_v2/build_rules_v2.py` ghi ra, nên phải dựng lại bộ quy tắc v2 trước khi sinh lại benchmark.

## Cách xây dựng câu hỏi

- **Cấu trúc câu hỏi:** câu hỏi gồm *tình huống* (chỉ các dữ kiện gốc), có thể kèm *giả định can thiệp*, rồi đến *câu hỏi mở* hoặc *nhận định cần đánh giá*. Tình huống không nêu các sự kiện trung gian của chuỗi suy luận.
- **Cách gán nhãn:** với nhận định, bộ sinh duyệt mọi cách gán TRUE/FALSE cho các dữ kiện được nêu là "chưa xác định".
  - Nhận định đúng ở mọi cách gán thì nhãn là `SUPPORTED`.
  - Nhận định sai ở mọi cách gán thì nhãn là `REJECT_DIRECT_CLAIM`.
  - Nhận định phụ thuộc vào dữ kiện chưa biết thì nhãn là `UNCERTAIN`.
  - Nhận định ghép hai hệ quả (họ `multi_consequence`) chỉ đúng khi cả hai hệ quả đều đúng.
- **Câu can thiệp:** dùng `do(X = FALSE)` trên một hoặc hai sự kiện. Mỗi câu ghi kèm kết luận của phép xóa nút tô-pô (`counterfactual_verification_target.topological_ablation`) để chẩn đoán.
- **Giới hạn cụm:** mỗi cụm (một điều luật hoặc một chuỗi) có tối đa 3 câu. Một đường suy luận được dùng tối đa 5 lần.
- **Đặc tả máy kiểm được:** mỗi câu có `evaluation.gold_spec` gồm dữ kiện, dữ kiện chưa biết, can thiệp và nhận định, để bất kỳ ai cũng tính lại được nhãn.

| Họ câu hỏi | Số câu | Nội dung |
|---|---:|---|
| `frame_open`, `frame_claim` | 45 + 90 | Khung hình phạt áp dụng. Nhận định đúng, nhận định khung nhẹ hơn khi có tình tiết tăng nặng, và trường hợp còn thiếu một tình tiết |
| `crime_class` | 45 | Loại tội phạm (khung → Điều 9) |
| `limitation` | 55 | Thời hiệu (Điều 9 → 27). Không áp dụng thời hiệu (Điều 28). Chưa rõ có bị truy nã hay không (Điều 27 khoản 3) |
| `age` | 43 | Tuổi chịu TNHS (Điều 12): 15 tuổi với tội trong hoặc ngoài danh mục, dưới 14 tuổi, chưa rõ tuổi. Nhận định chỉ khẳng định trách nhiệm hình sự theo khoản, không nêu mức hình phạt |
| `penalty_option` | 26 | Khả năng bị tù chung thân, tử hình (Điều 39, 40): người đã thành niên, người 17 tuổi, người 15 tuổi |
| `preparation` | 19 | Chuẩn bị phạm tội (Điều 14 khoản 1–3) |
| `intervention` | 75 | `do()` trên: phạm tội có tổ chức (Đ17), tái phạm nguy hiểm (Đ53), loại tội (Đ9), chuẩn bị phạm tội (Đ14), sự kiện cầu nối ở phần chung. Có cả trường hợp cần thiết và không cần thiết |
| `convergence` | 25 | **Hội tụ:** hai tình tiết độc lập cùng làm một khoản được áp dụng. Bỏ một tình tiết thì khung giữ nguyên (15 câu); bỏ cả hai thì quay về khung cơ bản (10 câu) |
| `competing` | 50 | **Nhánh cạnh tranh:** có tình tiết của hai khoản, khoản nặng hơn loại trừ khoản nhẹ. Nhận định khung nhẹ (15), câu hỏi mở (10), bỏ tình tiết khoản nặng thì khung nhẹ được áp dụng trở lại (15) hoặc khung nặng không còn (10) |
| `multi_consequence` | 20 | **Một tình huống, hai hệ quả:** nhận định ghép khung hình phạt và thời hiệu. Có 10 câu sai một phần (thời hiệu sai) |
| `modality` | 34 | "Có thể được" và "được" (Điều 29, 51, 62, 66, 68, 71…), có hoặc chưa có quyết định, thiếu điều kiện |
| `direct_edge`, `bridge_event` | 11 + 9 | Bác bỏ khẳng định quan hệ trực tiếp; tìm sự kiện trung gian |

## Can thiệp cấu trúc và phép xóa nút

Benchmark có 125 câu dùng `do()`. Ở 110 câu có chẩn đoán xóa nút, **60 câu cho kết luận khác** can thiệp cấu trúc và 50 câu cho cùng kết luận:

| Họ | Loại | Số câu | Xóa nút so với `do()` |
|---|---|---:|---|
| `intervention` | cần thiết | 50 | khác ở 40, trùng ở 10 |
| `intervention` | không cần thiết | 25 | trùng |
| `convergence` | bỏ một tình tiết (không cần thiết) | 15 | trùng |
| `convergence` | bỏ cả hai tình tiết (cùng cần thiết) | 10 | khác ở cả 10: sau khi xóa hai nút, khung vẫn đạt được trên đồ thị qua các tình tiết khác không có trong tình huống |
| `competing` | bỏ tình tiết khoản nặng (khung nặng cần thiết) | 10 | khác ở cả 10 |
| `competing` | bỏ tình tiết khoản nặng (khung nhẹ được áp dụng trở lại) | 15 | xóa nút không biểu diễn được, vì đồ thị không có ngoại lệ |

Phép xóa nút sai ở các câu "cần thiết" vì nó chỉ hỏi đích còn đạt được hay không, kể cả qua những tình tiết không có trong tình huống. Ở 15 câu kích hoạt lại, kết luận phụ thuộc vào việc khoản nặng *loại trừ* khoản nhẹ, một quan hệ mà đồ thị tô-pô không có. Đây là dữ liệu trực tiếp cho luận điểm "do() khác xóa nút" của luận văn.

## Mức rẽ nhánh trong lời giải

Đo bằng `tools/data_quality/branching_stats.py` trong thế giới thực tế (trước can thiệp):

| | Bản 3.0 (429 câu) | Bản 3.1 (547 câu) |
|---|---:|---:|
| Câu có hội tụ thực sự (hai quy tắc đã kích hoạt cùng suy ra một bước của lời giải) | 29 (6,8%) | 59 (10,8%) |
| Câu có nhánh cạnh tranh bị ngoại lệ chặn | 238 (55,5%) | 330 (60,3%) |
| Trung vị số quy tắc trong lời giải | 2 | 3 |

## So sánh với benchmark cũ

| | Cũ (250 câu) | v2 (547 câu) |
|---|---:|---:|
| Chuỗi suy luận khác nhau | 71 | 509 |
| Số câu tối đa dùng chung một chuỗi | 14 | 5 |
| Nhãn SUPPORTED / REJECT / UNCERTAIN | 230 / 20 / 0 | 260 / 216 / 71 |
| Điều luật được dùng | 57 | 265 |
| Câu can thiệp `do()` | 7 | 125 |
| Câu nêu nguyên văn ≥2 sự kiện chuẩn (không phải dữ kiện đề cho) | 145 | 12 |
| Câu nêu nguyên văn sự kiện trung gian | 54 | 13 |
| Câu có đường chuẩn đi qua ≥2 điều | 249 | 183 |

Ở dòng cuối, chuỗi hai bước của v1 gần như luôn nối hai điều (ví dụ 22 → 51), vì các sự kiện cầu nối v1 chỉ tồn tại giữa các điều. Ở v2, nhiều câu hỏi nằm trong một điều (tình tiết → khoản → khung). Con số này vì vậy không có nghĩa là v2 kém đa bước hơn. Dùng `evaluation.difficulty.articles_on_path` để lọc các câu liên điều.

## Thay đổi so với bản 3.0

1. **Điều 317 tách khỏi Điều 316.** Trong dữ liệu thô, tiêu đề Điều 317 viết bằng ký tự "Ð" (U+00D0), nên cả Điều 317 bị gộp vào Điều 316. Bộ dựng v2 giờ tách lại (`tools/data_v2/raw_fixes.py`) và gán 22 quy tắc v1 về đúng Điều 317. Không câu nào trong bản 3.1 trích Điều 316 cho nội dung an toàn thực phẩm.
2. **Sửa 12 câu `age/S`.** Bản 3.0 gán SUPPORTED cho nhận định "người 15 tuổi bị xử lý theo khung …", trong đó 4 câu nêu tù chung thân hoặc tử hình, trái với Điều 39 và 40. Bản 3.1 đổi nhận định thành "phải chịu trách nhiệm hình sự theo khoản …", vì mức hình phạt áp dụng cho người dưới 18 tuổi do Luật Tư pháp người chưa thành niên 2024 quy định, nằm ngoài dữ liệu. Câu hỏi về tù chung thân và tử hình chuyển sang họ `penalty_option`, có nhãn dựa trên Điều 39, 40.
3. **Điều 109, 111, 112:** khoản 1 áp dụng cho người tổ chức, người hoạt động đắc lực hoặc gây hậu quả nghiêm trọng, không phải cho mọi người thực hiện hành vi. Bộ quy tắc v2 đã sửa; bản 3.1 không còn câu nào xếp người chỉ được biết là đã thực hiện hành vi vào khoản 1.
4. **Thêm ba họ câu hỏi nhiều nhánh** (`convergence`, `competing`, `multi_consequence`) và họ `penalty_option`.

## Giới hạn

1. **Câu hỏi sinh bằng mẫu câu** (32 mẫu mở đầu). Câu hỏi chưa được diễn đạt lại bằng LLM và chưa được người có chuyên môn luật rà soát.
2. **Vẫn chủ yếu đo tính hợp lệ nội tại:** benchmark sinh từ chính bộ quy tắc mà hệ thống dùng. Nếu quy tắc sai, nhãn cũng sai theo. Độ trung thực của quy tắc v1 ước lượng khoảng 88% (`data_quality/review_v1`, do AI chấm).
3. **Thiếu so với chỉ tiêu:** `bridge_event` 9/20, `direct_edge` R 6/15, `intervention` chain_NN 5/10, `modality` R_missing 5/10, `age` R_class 6/8, `penalty_option` R_17_death 1/4 và R_15_death 0/3, `preparation` R_age 3/6. Lý do: phần chung có ít chuỗi hai bước hợp lệ, và sau Luật 86/2025 chỉ còn ít khung có tử hình.
4. **Tên nhãn `REJECT_DIRECT_CLAIM` được giữ để tương thích** với Bước 7, 10, 11, nhưng nghĩa đã rộng hơn: "nhận định bị bác bỏ". `10_generate_system_baselines.py` tự nhận ra benchmark v2 qua `metadata.label_semantics` và dùng prompt định nghĩa lại nhãn (`--label-semantics v2`).
5. **Bước 2–4 chưa chạy với BGE-M3 trên dữ liệu v2.** Bước 3 (`conjunction_aware`) và Bước 4 (`query_grounded`) đã hoàn thiện và chạy được trên máy cục bộ bằng bản giả. Khi đường 0 là chuỗi chuẩn, Bước 4 commit 485/547 câu và cả 485 đều đúng nhãn. Cách chạy và số liệu: `data/v2/README.md`, mục "Chạy Bước 2–11 trên v2".
6. **Nhãn và Bước 4 dùng chung bộ quy tắc.** Khi Bước 4 ánh xạ đúng dữ kiện, LegalSCM của Bước 4 tính lại đúng phép tính đã sinh nhãn. Kết quả của Full LegalSCM trên benchmark này vì vậy đo chủ yếu hai việc: ánh xạ câu hỏi vào sự kiện, và Bước 3 có truy xuất được đường neo nhận định hay không. Nó không đo việc quy tắc có đúng luật hay không. Cần bộ câu hỏi do người viết và người chấm độc lập để đo phần này.
