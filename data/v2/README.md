# Bộ quy tắc BLHS v2 (Việc 2 và Việc 1)

Dữ liệu v1 (`data/blhs_rules_final_all_normalized.json`) **không bị sửa** và vẫn là dữ liệu của kết quả luận văn (git tag `data-v1-thesis`). v2 được sinh **tất định**, không gọi LLM, từ văn bản luật, bộ v1, 90 quy tắc viết tay cho Điều 14, 62, 66, 72 và lớp nối liên điều (`tools/data_v2/linking_rules.py`). Chạy trên Python 3.9 và 3.15 cho ra kết quả giống hệt nhau.

```bash
/usr/bin/python3 -m venv .venv-v2 && .venv-v2/bin/pip install networkx pandas   # một lần
.venv-v2/bin/python tools/data_v2/build_rules_v2.py    # quy tắc + danh mục sự kiện
.venv-v2/bin/python tools/data_v2/verify_rules_v2.py   # 33 kiểm tra ngữ nghĩa bằng LegalSCM
.venv-v2/bin/python tools/data_v2/sweep_frames_v2.py   # quét chọn khung trên mọi điều tội phạm
.venv-v2/bin/python tools/data_v2/build_graph_v2.py    # Bước 1 cho v2: GraphML + file phẳng cho Bước 2
.venv-v2/bin/python tools/data_v2/stats_v2.py          # thống kê v1 so với v2
```

| File | Nội dung |
|---|---|
| `raw_articles_v2.json` | Dữ liệu thô đã sửa lỗi tách điều (Điều 317 tách khỏi Điều 316), cùng định dạng `data/1_raw_data.json`. Dùng làm corpus cho Vanilla RAG khi chạy trên v2 |
| `blhs_rules_v2.json` | 8.581 quy tắc dạng `CausalRule` chuẩn (`conditions[]`, `exceptions[]`, `effect`), đọc trực tiếp bằng `LegalSCM.from_records` |
| `events_v2.json` | 5.061 sự kiện có `kind`, `modality`, `article_scope`, văn bản nguồn. Khung hình phạt có `metadata.penalty` (mức tối đa, chung thân, tử hình, phân loại theo Điều 9) |
| `legal_causal_knowledge_graph_v2.graphml` | Đồ thị dị thể: 14.082 nút, 55.187 cạnh, gồm cạnh `HAS_EXCEPTION` mới |
| `blhs_rules_v2_flat.json` | Một dòng mỗi quy tắc theo định dạng phẳng của v1, thêm `condition_events`, `exception_events`. Đủ các cột bắt buộc của `2_build_causal_memory.py` |
| `legal_causal_graph_stats_v2.json`, `legal_causal_two_hop_chains_v2.csv` | Thống kê của Bước 1 |
| `build_report.json` | Thống kê, cảnh báo, ánh xạ từng quy tắc v1 sang trạng thái trong v2 |
| `verify_report.json`, `sweep_frames_report.json`, `stats_v1_vs_v2.json` | Kết quả kiểm tra |

## Mô hình hóa phần các tội phạm (sinh tự động)

```
[hành vi của Tội X] ∧ [tình tiết định lượng khoản k]   → [thuộc khoản k Điều X]
[tội X đã cấu thành] ∧ [tình tiết định tính khoản k]   → [thuộc khoản k Điều X]   (Có tổ chức, Tái phạm nguy hiểm…)
[thuộc khoản k] → [áp dụng khung khoản k]   ngoại lệ: thuộc khoản tăng nặng nặng hơn
[thuộc khoản 1] → [áp dụng khung khoản 1]   ngoại lệ: thuộc bất kỳ khoản riêng nào (tăng nặng hoặc giảm nhẹ)
[điểm a) … của "các hành vi sau đây"]      → [hành vi của Tội X]             (phép tuyển)
[là pháp nhân thương mại] ∧ [thuộc khoản k] → [hình phạt pháp nhân bậc k]   ngoại lệ: bậc cao hơn
"nếu không thuộc trường hợp quy định tại Điều N" → ngoại lệ [phạm tội theo Điều N]
```

## Quy tắc viết tay (`tools/data_v2/manual_rules.py`)

Các quy tắc này được đối chiếu với nguyên văn luật, và thay 15 quy tắc v1.

- **Điều 14:**
  - Khôi phục ngoại lệ "trừ trường hợp Điều 109, 113, 299".
  - Nối khoản 2 với 25 điều tội phạm có khoản "chuẩn bị phạm tội": [chuẩn bị phạm tội] ∧ [mục đích phạm tội Điều N] → [chuẩn bị phạm tội Điều N] → khung của Điều N.
  - Khoản 3 về tuổi thành ngoại lệ.
- **Điều 62, 66:** viết đủ phép hội của từng khoản. Các điều kiện v1 bỏ mất đã được thêm lại, gồm "theo đề nghị của Viện trưởng VKS", "cố ý", "trong thời gian thử thách". Khoản 2 Điều 66 thành ngoại lệ của khoản 1.
- **Khả năng và quyết định:** "có thể được miễn/tha" (`…__co_the`) chỉ trở thành sự kiện thực khi có thêm [Tòa án quyết định …].
- **Điều 72:** luật ghi "Tòa án quyết định việc xóa án tích", không có "có thể". v1 đã ghi sai thành "có thể".

## Việc 1: lớp nối liên điều (`linking_rules.py`, `Builder.apply_links`)

| Nối | Quy tắc | Nội dung |
|---|---:|---|
| Điều 9 | 862 | Khung của khoản được áp dụng → mức cao nhất của khung → loại tội phạm. Dùng các quy tắc Điều 9 có sẵn trong v1 |
| Điều 27 | 8 | Loại tội → thời hiệu 05/10/15/20 năm (v1 bỏ sót khoản 2). [thời hiệu] ∧ [đã qua N năm] → hết thời hiệu, ngoại lệ: tính lại thời hiệu |
| Điều 28 | 23 | Chương XIII (Điều 108–122), XXVI (421–425), khoản 3–4 Điều 353, 354 → không áp dụng thời hiệu, là ngoại lệ của Điều 27 |
| Điều 12 | 728 | Theo từng điều: người 14–16 tuổi chỉ chịu TNHS về khoản rất/đặc biệt nghiêm trọng của 28 điều được liệt kê; người chưa đủ 14 tuổi không chịu TNHS. Kết quả này thành ngoại lệ của 1.107 quy tắc khung và hình phạt bổ sung của thể nhân. Dùng 28 quy tắc có điều kiện phủ định (FALSE) có phân tầng |
| Điều 14 khoản 3 | 2 | Người 14–16 tuổi chuẩn bị phạm tội tại Điều 123, 168 |
| Điều 66 khoản 2 | 20 | Phạm tội thuộc Chương XIII, XXVI, Điều 299 → không được tha tù trước thời hạn |
| Điều 39 | 58 | Khung có tù chung thân → *có thể bị phạt tù chung thân* (theo từng khung), ngoại lệ: người dưới 18 tuổi phạm tội. Thêm một phép suy tuổi: người 14–16 tuổi là người dưới 18 tuổi |
| Điều 40 khoản 2 | 11 | Khung có tử hình → *có thể bị phạt tử hình* (theo từng khung), ngoại lệ: nhóm không áp dụng tử hình (người dưới 18 tuổi khi phạm tội, phụ nữ có thai, phụ nữ nuôi con dưới 36 tháng tuổi, người đủ 75 tuổi) |
| Điều 17 | 1 | "Phạm tội có tổ chức" (định nghĩa) → tình tiết "Có tổ chức" ở 155 quy tắc của các điều tội phạm. Đây là cặp duy nhất khớp tự động giữa định nghĩa ở phần chung và tình tiết ở phần tội phạm |

Chương được xác định từ các tiêu đề chương trong văn bản. Chương XII (Điều 90–107, người dưới 18 tuổi phạm tội) không có trong dữ liệu nguồn vì đã bị bãi bỏ từ 01/01/2026 theo điểm a khoản 1 Điều 177 Luật Tư pháp người chưa thành niên số 59/2024/QH15. Điều 292 bị bãi bỏ theo khoản 141 Điều 1 Luật số 12/2017/QH14. **Điều 317 vẫn có hiệu lực nhưng bị gộp vào nội dung Điều 316** trong `data/1_raw_data.json`, vì tiêu đề trong văn bản hợp nhất viết bằng ký tự "Ð" (U+00D0) thay cho "Đ" (U+0110). Đối chiếu đầy đủ: `tools/data_quality/check_raw_against_source.py`, kết quả ở `data_quality/source_check.json`.

**Khoản xác định theo vai trò (Điều 109, 111, 112).** Ở ba điều này, câu dẫn mô tả hành vi, khoản 1 áp dụng cho "người tổ chức, người (xúi giục,) người hoạt động đắc lực hoặc gây hậu quả nghiêm trọng", khoản 2 cho "người đồng phạm khác". Bộ dựng chung coi khoản 1 là khung cơ bản, nên ai chỉ được biết là đã thực hiện hành vi cũng bị xếp vào khoản 1. Bản này sửa lại: hành vi → cấu thành tội → phạm tội; [cấu thành tội] ∧ [vai trò] → khoản 1. Khi chưa biết vai trò thì chưa xác định khoản.

Ví dụ chuỗi liên điều (kiểm tra 9h): *câu kết chặt chẽ* →(Điều 17) *phạm tội có tổ chức* → *có tổ chức* →(Điều 191, ∧ tội đã cấu thành) *thuộc khoản 2* → *khung khoản 2* →(Điều 9) *tội nghiêm trọng* →(Điều 27) *thời hiệu 10 năm*.

**Chưa nối (cố ý):**
- *Điều 52* (tình tiết tăng nặng chung) với các tình tiết định khung: khoản 2 Điều 52 cấm tính hai lần, cần ngoại lệ theo từng khoản.
- *Điều 53* (tái phạm nguy hiểm) với loại tội: tạo vòng lặp, vì loại tội phụ thuộc khung, mà khung lại phụ thuộc tái phạm nguy hiểm.
- *Điều 54* (cần ít nhất hai tình tiết giảm nhẹ): phép đếm không biểu diễn được bằng phép hội.

## Kết quả kiểm tra

- `verify_rules_v2.py`: **33/33 đạt**. Ví dụ, ở v1, chỉ riêng "Có tổ chức" đã suy ra **44** khung hình phạt của 44 tội; ở v2 là 0. Các kiểm tra 5a–5h bao phủ toàn bộ quy tắc viết tay. Các kiểm tra 9a–9h bao phủ toàn bộ lớp nối liên điều. Kiểm tra 10 xác nhận Điều 317 đã tách khỏi Điều 316; kiểm tra 11 xác nhận Điều 39, 40 chặn tù chung thân và tử hình với người dưới 18 tuổi; kiểm tra 12 xác nhận khoản của Điều 109, 111, 112 được xác định theo vai trò.
- `sweep_frames_v2.py`: **843/843** khoản ở 298 điều có ít nhất 2 khung. Với ngữ cảnh tối thiểu của khoản k, chỉ đúng khung k được áp dụng.
- `build_graph_v2.py`: đồ thị sự kiện không có chu trình. Mọi quy tắc trong file phẳng đều có nút RULE và nút EVENT tương ứng trong GraphML, đúng phép kiểm tra nhất quán mà Bước 2 sẽ chạy.

## So sánh v1 và v2

| Chỉ số | v1 | v2 |
|---|---:|---:|
| Quy tắc | 2.884 | 8.581 |
| Quy tắc nhiều điều kiện | 0 | 4.008 |
| Quy tắc có ngoại lệ | 0 | 1.794 |
| Điều kiện còn ký hiệu điểm "a)" | 112 | 0 |
| Điều kiện còn "khoản/điểm … Điều này" | 124 | 33 (*) |
| Điều kiện còn "sau đây/như sau" | 115 | 2 |
| Hệ quả chỉ là câu dẫn "như sau:" | 36 | 0 |
| Quy tắc pháp nhân sai chủ thể | 51 | 0 |
| Chuỗi dài nhất (bước) | 2 | 11 |
| Chuỗi hai bước mà hai quy tắc thuộc hai điều khác nhau | 101 | 2.025 |
| Số lần chuyển điều tối đa trên một đường | 1 | 3 |
| Liên kết quy tắc giữa hai điều khác nhau | – | 495 |

(*) Cả 33 trường hợp là tham chiếu nằm bên trong mô tả của một điểm. Các sự kiện này đã được gắn phạm vi theo điều, nên không còn bị dùng chung giữa các điều.

**Lưu ý khi đọc số chuỗi.** v2 có 2.351 sự kiện cầu nối và 15.111 chuỗi hai bước, phần lớn là chuỗi cấu trúc *bên trong một điều*. Khi báo cáo tính đa bước, hãy dùng số **chuỗi hai bước liên điều**: 101 ở v1, 2.025 ở v2.

## Đối chiếu với lỗi do AI chấm ở `data_quality/review_v1`

Mẫu có 16 quy tắc v1 bị chấm là không trung thực. 12 quy tắc đã được thay bằng quy tắc cấu trúc. 4 quy tắc phần chung (Điều 14, 62, 66, 72) đã được thay bằng quy tắc viết tay.

## Giới hạn còn lại

1. **Phép tuyển bên trong một điểm** ("A hoặc B" trong cùng câu) chưa được tách.
2. **Phân loại tình tiết định tính hay định lượng** dùng heuristic từ khóa. Khi heuristic sai theo hướng định tính, quy tắc chỉ chặt hơn mức cần thiết chứ không suy ra sai.
3. **Phần chung còn 225 quy tắc dạng v1.** Đây là các điều 1–89 ngoài Điều 14, 62, 66, 72. Chúng mới được sửa tình thái, phạm vi và tham chiếu. Cần viết tay tương tự cho các điều quan trọng như Điều 51, 52, 54, 65.
4. **Bước 2–4 đã sẵn sàng cho v2 nhưng chưa chạy với BGE-M3.** Máy cục bộ không có `faiss`, `sentence-transformers` và mô hình BGE-M3, nên mới chạy thử bằng bản giả (mục "Chạy Bước 2–11 trên v2" bên dưới).
5. Điều 316 khoản 4 không phân tích được hình phạt (cảnh báo trong `build_report.json`).

## Chạy Bước 2–11 trên v2

### Thay đổi ở Bước 3, 4, 10

Mọi thay đổi đều phải bật bằng tham số. Khi không bật, Bước 3 và Bước 4 cho output giống hệt bản trước, còn Bước 10 giữ nguyên prompt, fingerprint và cổng commit của v1 (phép kiểm ở mục con kế tiếp).

- **Bước 3, `conjunction_aware=True`** (`--conjunction-aware` khi chạy riêng, `--conjunction-aware-retrieval` ở Bước 10). Ở v2, cạnh A→C có thể đến từ quy tắc [A, B]→C. Điểm của path được nhân với `0.4 + 0.6·support`. Support của một hop là mức câu hỏi nhắc tới các điều kiện còn lại (B) của quy tắc tốt nhất trên cạnh đó: cosine(câu hỏi, B) chia cho cosine của event seed tốt nhất, cắt về [0, 1]. Điều kiện đã nằm trên path tính là 1. Support của path là giá trị nhỏ nhất theo hop. Output có thêm `conjunction_support`, `conjunction_factor` và `steps[].co_conditions`.
- **Bước 4, `factual_context_mode=query_grounded`** (`--factual-context-mode` khi chạy riêng, `--scm-factual-context query_grounded` ở Bước 10, chỉ dùng với nhãn v2):
  1. Ánh xạ tình huống thành dữ kiện đúng/sai, dữ kiện chưa xác định và giả định "không có X".
  2. Mỗi cách gán đúng/sai cho các dữ kiện chưa xác định (tối đa 4 nhóm) là một thế giới; giả định "không có X" là `do(X = FALSE)` trong thế giới đó.
  3. Nhận định đúng ở mọi thế giới thì `SUPPORTED`, sai ở mọi thế giới thì `REJECT_DIRECT_CLAIM`, còn lại `UNCERTAIN`. Câu hỏi mở chỉ được kết luận `SUPPORTED`, khi hệ quả của đường 0 đúng ở mọi thế giới.
  4. Bước 4 chỉ kết luận khi ánh xạ được mọi mệnh đề và nhận định được **neo** vào đường 0 của Bước 3. Neo có ba mức: đường chứa sự kiện mà nhận định nói tới (`event`); đường chứa điều kiện hoặc ngoại lệ của quy tắc tạo ra sự kiện đó (`mechanism`); hoặc đường chứa một sự kiện đúng trong tình huống, do quy tắc của cùng điều luật tạo ra (`provision`, ví dụ đường tới khung khoản 3 khi nhận định nói khung khoản 1). Mức thứ hai và thứ ba cần thiết vì nhận định sai thường không nằm trên đường bằng chứng: đường bằng chứng dẫn tới hệ quả đúng cạnh tranh.
  5. Nhận định "A trực tiếp dẫn đến C" được xét ở mức quy tắc: đúng khi có quy tắc mà điều kiện duy nhất là A (route `grounded_direct_rule`). Ở v2, cạnh A→C có thể chỉ đến từ quy tắc nhiều điều kiện.
- **Bước 10:** cổng commit có nhánh cho route `legal_scm_query_grounded` (ánh xạ đủ, có neo, có thế giới, không xung đột trạng thái) và `grounded_direct_rule`. `UNCERTAIN` được commit khi nó là kết luận của Bước 4, tức nhận định đúng ở một số thế giới và sai ở các thế giới khác. Hai khóa `scm_factual_context`, `conjunction_aware_retrieval` chỉ vào fingerprint khi được bật.

### Kiểm tra cục bộ (không cần embedding)

| Lệnh (`.venv-v2/bin/python -u …`) | Kết quả |
|---|---|
| `tools/experiments_v2/check_step10_v1_invariants.py` | 5/5 lần chạy v1 giữ nguyên prompt, fingerprint, phiên bản; cổng commit tính lại trùng 250/250 câu của `full_legal_scm` |
| `tools/experiments_v2/check_step4_v1_regression.py` | Bước 4 (`seed_only`) cho output giống hệt bản git 250/250, quyết định trùng bản đã lưu 250/250 |
| `tools/experiments_v2/check_step3_v1_regression.py` | Bước 3 mặc định cho output giống hệt bản git 250/250 (cả hai bản dùng cùng bộ nhớ giả) |
| `tools/experiments_v2/measure_fact_grounding.py --split dev` | Ánh xạ dữ kiện đúng hoàn toàn 89,6% (dev), 91,1% (test); nhận định ánh xạ đúng 100% cả hai phần |
| `tools/experiments_v2/check_claim_alignment.py --split dev` | Nhận định khớp đúng sự kiện 127/127 (dev), 315/315 (test); 0 lần khớp nhầm sự kiện anh em |
| `tools/experiments_v2/check_step4_v2_oracle_path.py` | Xem đoạn dưới |
| `tools/experiments_v2/lexical_proxy_pipeline.py`, `check_step10_v2_prepare.py` | Chạy Bước 2 → 3 → 4 → cổng commit với bản giả TF-IDF băm thay cho faiss/BGE-M3: Bước 2 tạo 13.642 bản ghi (8.581 RULE, 5.061 EVENT), qua kiểm tra nhất quán với graph. Số liệu chỉ để kiểm tra mã |

**Đường oracle** (`check_step4_v2_oracle_path.py`, chi tiết từng câu ở `data_quality/step4_v2_oracle_path.json`): đường 0 được thay bằng chuỗi sự kiện chuẩn của câu hỏi, nên đây là cận trên khi Bước 3 truy xuất đúng. Lượt "đường sai" dùng chuỗi chuẩn của một câu thuộc cụm khác: số câu được commit phải ít và đều phải đúng.

| | dev | test |
|---|---:|---:|
| Số câu | 163 | 384 |
| Bước 4 được commit (đường oracle) | 141 | 344 |
| Trong đó đúng nhãn | 141 | 344 |
| Đường sai: commit / đúng nhãn | 3 / 3 | 15 / 15 |

Theo nhãn (cả hai phần): `SUPPORTED` 242/260 câu được commit, `REJECT_DIRECT_CLAIM` 172/216, `UNCERTAIN` 71/71. 62 câu không được commit: 47 câu có mệnh đề không ánh xạ được (chủ yếu các dữ kiện mà bộ sinh diễn đạt khác tên sự kiện, như "người này cùng những người khác thực hiện hành vi và giữa họ có sự câu kết chặt chẽ" so với "Đồng phạm có sự câu kết chặt chẽ", và mục đích phạm tội của điều không có trong danh mục Điều 14), 10 câu không neo được (chủ yếu `limitation` R_dieu28), 5 câu có chuỗi chuẩn chỉ một sự kiện. Mức neo của các câu được commit: `event` 295, `mechanism` 80, `provision` 28, câu hỏi mở 71, quan hệ trực tiếp 11.

Đây chưa phải kết quả của hệ thống: số câu commit thật phụ thuộc đường 0 mà Bước 3 tìm được bằng BGE-M3. Với bản giả TF-IDF băm trên 163 câu dev (`lexical_proxy_pipeline.py`, `data_quality/lexical_proxy_pipeline_dev.json`):

| Bước 3 | Đường 0 chạm điều luật chuẩn | Đường 0 chứa hệ quả chuẩn | Bước 4 commit | Commit đúng |
|---|---:|---:|---:|---:|
| `conjunction_aware` tắt | 113 | 13 | 63 | 63 |
| `conjunction_aware` bật | 136 | 30 | 92 | 92 |

Ở cấu hình tắt, nhiều đường 0 đi từ một tình tiết chung (ví dụ "gây thương tích … 61% trở lên") sang khoản của một điều luật khác, vì cạnh của quy tắc [hành vi tội Y ∧ tình tiết] → khoản Y không cần câu hỏi nhắc tới hành vi tội Y. Số liệu này chỉ để so sánh tương đối; cần đo lại bằng BGE-M3.

Hai lỗi tìm thấy khi chạy đường oracle trên test đã được sửa bằng quy tắc tổng quát, nên số liệu test của các phép kiểm này không còn hoàn toàn "mù":
- Tên tội trong tên sự kiện phải khớp nguyên cụm. Token là âm tiết, nên "khủng bố" và "công bố" chung "bố"; trước khi sửa, "nhằm thực hiện tội cố ý công bố thông tin sai lệch…" bị gán nhầm cho "nhằm thực hiện tội khủng bố". Sửa lỗi này chỉ đổi kết quả của 2 câu test.
- Nhận định "bị xử lý theo khung hình phạt: P" chỉ được so với các sự kiện khung (`d{X}__k{k}_khung`), ưu tiên điều luật của hành vi trong tình huống. Trước khi sửa, "phạt tù chung thân hoặc tử hình" bị gán cho một sự kiện chung cùng chữ của quy tắc v1. Quy tắc này thu hẹp tập sự kiện của nhận định ở 55 câu dev và 139 câu test.

### Lệnh trên máy chủ

Máy chủ cần cùng môi trường với lần chạy v1 (`faiss`, `sentence-transformers`, BGE-M3, Ollama `qwen3:8b`). Đồng bộ các file `2_…py`, `3_…py`, `4_…py`, `7_…py`, `9_…py`, `10_…py`, `11_…py`, thư mục `causal_core/`, `tools/experiments_v2/` và `data/v2/`.

```bash
# 1. Bước 2: bộ nhớ v2 (13.642 bản ghi). Phải thấy "Graph consistency check: OK"
#    và "Memory, embeddings và FAISS index khớp nhau."
python 2_build_causal_memory.py \
  --input data/v2/blhs_rules_v2_flat.json \
  --graph data/v2/legal_causal_knowledge_graph_v2.graphml \
  --memory-output data/v2/causal_memory_v2.csv \
  --index-output data/v2/causal_memory_v2.index \
  --embeddings-output data/v2/causal_memory_v2_embeddings.npy \
  --model BAAI/bge-m3 --batch-size 16

# 2. Chọn cấu hình Bước 3 trên dev, không gọi LLM (Bước 3 + Bước 4 + cổng commit).
#    So số câu commit và số commit đúng giữa bốn cấu hình; chọn một cấu hình rồi giữ nguyên cho test.
for h in 2 3; do for c in on off; do
  python tools/experiments_v2/check_step10_v2_prepare.py --resources real --limit 0 \
    --max-hops $h --conjunction $c --output data_quality/step3_tuning_dev_h${h}_${c}.json
done; done

# 3. Bước 10 trên test. H và CONJ lấy từ bước 2 (CONJ=--conjunction-aware-retrieval hoặc để trống).
H=2; CONJ=--conjunction-aware-retrieval
V2=(--graph data/v2/legal_causal_knowledge_graph_v2.graphml --memory data/v2/causal_memory_v2.csv
    --causal-index data/v2/causal_memory_v2.index --embeddings data/v2/causal_memory_v2_embeddings.npy
    --rules data/v2/blhs_rules_v2.json)
run10 () {  # run10 <tên lần chạy> <mode> [tham số khác]
  local name=$1 mode=$2; shift 2
  local dir=data/baselines/system_level_v2/test/$name
  python 10_generate_system_baselines.py --mode $mode --model qwen3:8b \
    --benchmark data/v2/benchmark/blhs_benchmark_v2_test.json \
    --output $dir/predictions.json --jsonl-output $dir/predictions.jsonl \
    --errors-output $dir/errors.json --run-log $dir/run_log.json --work-dir $dir/intermediate "$@"
}
run10 llm_only              llm_only
run10 llm_only_no_abstain   llm_only --llm-decision-policy no_abstention
run10 vanilla_rag           vanilla_rag --corpus data/v2/raw_articles_v2.json \
  --article-index data/v2/vanilla_rag_articles_v2.index \
  --article-index-meta data/v2/vanilla_rag_articles_v2_meta.json --rebuild-article-index
run10 causal_path_rag       causal_path_rag "${V2[@]}" --max-hops $H $CONJ
run10 full_legal_scm        full_legal_scm  "${V2[@]}" --max-hops $H $CONJ --scm-factual-context query_grounded
run10 full_legal_scm_seed   full_legal_scm  "${V2[@]}" --max-hops $H $CONJ   # đối chứng: Bước 4 kiểu v1

# 4. So sánh (Bước 11 gọi Bước 7 cho từng lần chạy)
D=data/baselines/system_level_v2/test
python 11_compare_system_baselines.py --benchmark data/v2/benchmark/blhs_benchmark_v2_test.json \
  --output-dir evaluation_results/system_level_comparison_v2_test --reference full_legal_scm \
  --predictions llm_only=$D/llm_only/predictions.json llm_only_no_abstain=$D/llm_only_no_abstain/predictions.json \
    vanilla_rag=$D/vanilla_rag/predictions.json causal_path_rag=$D/causal_path_rag/predictions.json \
    full_legal_scm=$D/full_legal_scm/predictions.json full_legal_scm_seed=$D/full_legal_scm_seed/predictions.json
```

Thời gian tham khảo: lần chạy v1 (250 câu) trên máy chủ mất 230–260 giây cho LLM-only, 560–600 giây cho Vanilla RAG và Causal Path RAG, 957 giây cho Full LegalSCM. Graph v2 lớn gấp khoảng ba lần, và Bước 10 nạp lại graph cho từng câu ở Bước 4, nên Full LegalSCM trên 384 câu có thể chậm hơn nhiều.
