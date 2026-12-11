# Kịch bản trình bày luận văn (khoảng 30 phút)

**Cách dùng**

- "Trang N" là số hiện ở góc phải dưới của slide (trùng số trang trong `main.pdf`).
- Đoạn chữ thường là lời nói. Phần *[nghiêng trong ngoặc vuông]* là gợi ý thao tác: chỉ vào đâu, bấm chuyển khi nào.
- Gặp công thức thì chỉ cần nói ý ở dòng "Diễn giải", không cần đọc ký hiệu.
- Mốc thời gian để tự kiểm tra: hết trang 11 khoảng 6 phút; hết trang 27 khoảng 18 phút; hết trang 31 khoảng 20,5 phút; hết trang 41 khoảng 27,5 phút.
- Nếu bị chậm giờ, rút gọn trang 23 (biểu diễn thưa), trang 31 (cấu hình) và trang 18 (lát cắt đồ thị), mỗi trang còn một đến hai câu.
- Phụ lục (trang 47–55) không trình bày. Chỉ mở khi hội đồng hỏi (xem phần "Chuẩn bị hỏi đáp" ở cuối).

---

## Mở đầu

### Trang 2 · Trang tiêu đề (khoảng 40 giây)

Kính thưa Hội đồng, thưa các thầy cô. Em là Nguyễn Thị Nhung, học viên cao học chuyên ngành Khoa học Máy tính, mã học viên 20251329M. Hôm nay em xin trình bày luận văn với đề tài "Cải thiện Multi-hop Question Answering bằng cách kết hợp Causal Graph và Counterfactual Reasoning trong RAG", do TS. Nguyễn Quốc Tuấn và PGS.TS. Nguyễn Thị Kim Anh hướng dẫn. Hệ thống em xây dựng có tên là LegalSCM-RAG, áp dụng cho hỏi đáp pháp luật đa bước tiếng Việt trên Bộ luật Hình sự.

### Trang 3 · Nội dung trình bày (khoảng 15 giây)

Bài trình bày của em gồm năm phần: giới thiệu bài toán, dữ liệu và phương pháp, thiết lập thực nghiệm, kết quả và phân tích, và cuối cùng là kết luận.

---

## Phần 1 · Giới thiệu (khoảng 5,5 phút)

### Trang 4 · Trang chia phần

Trước hết, em xin giới thiệu bài toán và động lực nghiên cứu.

### Trang 5 · LLM trả lời trôi chảy nhưng chưa đủ căn cứ pháp lý (khoảng 50 giây)

Các mô hình ngôn ngữ lớn hiện nay trả lời rất trôi chảy. Nhưng với câu hỏi pháp luật, một câu trả lời đáng tin cần hai thứ cùng lúc: căn cứ là điều luật cụ thể, và một chuỗi lập luận kiểm tra được, đi từ điều kiện, qua sự kiện trung gian, đến hệ quả pháp lý.

RAG giải quyết một phần bằng cách truy xuất tài liệu trước khi sinh câu trả lời. *[Chỉ vào sơ đồ "RAG cơ bản"]* Tuy nhiên, RAG thường xem các đoạn văn là độc lập với nhau. *[Chỉ vào sơ đồ "Điều bài toán cần"]* Trong khi đó, bài toán pháp luật cần một chuỗi có hướng: điều kiện dẫn tới sự kiện trung gian theo điều a, rồi sự kiện đó dẫn tới hệ quả theo điều b.

Thông điệp của slide này là: truy xuất đúng tài liệu chưa chắc đã dẫn đến suy luận đúng.

### Trang 6 · Ví dụ xuyên suốt (khoảng 60 giây)

Để các thầy cô dễ theo dõi, em dùng một câu hỏi thật trong benchmark làm ví dụ xuyên suốt cả bài, mã BLHS_MH_0081. Câu hỏi là: kết quả "Có tình tiết giảm nhẹ trách nhiệm hình sự" bắt nguồn từ sự kiện nào trước khi đi qua bước "Vượt quá giới hạn phòng vệ chính đáng"?

*[Chỉ vào chuỗi ba ô]* Đáp án là "Chống trả rõ ràng quá mức cần thiết". Muốn tìm ra đáp án phải nối hai điều luật: rule 47 thuộc Điều 22 về phòng vệ chính đáng, và rule 106 thuộc Điều 51 về các tình tiết giảm nhẹ.

Câu này khó vì ba lý do: phải suy luận ngược từ hệ quả về điều kiện, phải nối hai điều luật khác nhau, và phải đi qua một sự kiện cầu nối không phải là đáp án. *[Chỉ vào hộp đỏ]* Khi chỉ đưa câu hỏi cho LLM mà không kèm tài liệu, mô hình trả lời "không đủ thông tin", tức nhãn UNCERTAIN. Em sẽ quay lại ví dụ này ở từng bước của phương pháp.

### Trang 7 · Bài toán (khoảng 50 giây)

Bài toán được phát biểu như sau. Đầu vào gồm câu hỏi q, một đồ thị có hướng G với nút là sự kiện pháp lý và cạnh là rule, cùng tập rule R quy định ngữ nghĩa suy luận. Đầu ra không chỉ là câu trả lời: hệ thống phải trả về đường suy luận P*, quyết định z, tập bằng chứng, câu trả lời và các điều luật trích dẫn.

Quyết định z có ba nhãn. SUPPORTED khi luật hỗ trợ quan hệ được hỏi. REJECT_DIRECT_CLAIM khi câu hỏi khẳng định một quan hệ "trực tiếp" hoặc cho rằng "bỏ qua được bước trung gian", trong khi luật chỉ hỗ trợ chuỗi gián tiếp. UNCERTAIN khi không đủ căn cứ.

*[Chỉ vào dòng đỏ cuối slide]* Em xin lưu ý: "nhân quả" trong luận văn là quan hệ phụ thuộc quy phạm trích từ luật, không phải hiệu ứng nhân quả ước lượng từ dữ liệu quan sát.

### Trang 8 · Nghiên cứu liên quan (khoảng 50 giây)

Về nghiên cứu liên quan, em chia thành năm hướng. Hướng RAG và truy xuất dense, như Lewis 2020, Self-RAG hay RAPTOR, vẫn dùng bằng chứng chủ yếu là các đoạn văn độc lập. Hướng hỏi đáp đa bước, như HotpotQA và MuSiQue, cho thấy cần nhiều bằng chứng liên kết với nhau. Hướng RAG trên đồ thị và quan hệ nhân quả, như GraphRAG, Think-on-Graph và CausalRAG, tổ chức bằng chứng theo quan hệ; nhưng việc đi tới được một nút trên đồ thị không tự cho biết ngữ nghĩa của quy tắc pháp luật. Hướng suy luận phản thực và mô hình nhân quả cấu trúc của Pearl phân biệt can thiệp với xóa nút, nhưng chưa được đưa vào pipeline RAG pháp luật. Cuối cùng, logic ba giá trị và lập trình logic trên đại số tuyến tính cho ngữ nghĩa điểm bất động, nhưng ít được kết hợp với truy xuất.

### Trang 9 · Khoảng trống nghiên cứu (khoảng 40 giây)

Từ đó, khoảng trống em xác định là: chưa có framework hỏi đáp pháp luật nào làm đồng thời năm việc *[đọc lướt danh sách]*: truy xuất và xếp hạng đường suy luận nhiều bước; biểu diễn trạng thái pháp lý chưa đầy đủ bằng ba giá trị; xử lý phép hội trong một rule và phép tuyển giữa các rule; phân biệt xóa nút với can thiệp cấu trúc; và chỉ commit những quyết định đã được xác minh. *[Chỉ vào ba vòng tròn]* LegalSCM-RAG nằm ở giao của ba hướng: truy xuất ngữ nghĩa, kết nối cấu trúc và quy tắc hình thức.

### Trang 10 · Bốn câu hỏi nghiên cứu (khoảng 45 giây)

Luận văn trả lời bốn câu hỏi nghiên cứu. RQ1: truy xuất có cấu trúc trên rule, sự kiện và đường dẫn có tìm đúng căn cứ tốt hơn truy xuất điều luật thô không. RQ2: truy xuất theo đường dẫn có chọn đúng chuỗi suy luận nhiều bước không. RQ3: bước xác minh LegalSCM có cải thiện quyết định so với chỉ truy xuất đường dẫn không, và lợi ích đến từ loại xác minh nào. RQ4: xét đầu–cuối, câu trả lời và trích dẫn có tốt hơn các hệ thống so sánh không. Ở phần kết luận, em sẽ trả lời từng câu bằng số liệu và kiểm định.

### Trang 11 · Đóng góp (khoảng 45 giây)

Đóng góp của luận văn gồm ba nhóm. Về dữ liệu: 2.884 quy tắc điều kiện–hệ quả từ 395 điều của Bộ luật Hình sự, một đồ thị 5.134 nút và 14.420 cạnh, và một benchmark 250 câu hỏi đa bước có đáp án chuẩn. Về phương pháp: truy xuất và xếp hạng đường suy luận, mô hình quy tắc ba giá trị, xác minh theo loại câu hỏi và cổng commit. Về đánh giá: so sánh có kiểm soát năm cấu hình với kiểm định theo cặp.

*[Chỉ vào các con số lớn]* Kết quả chính: Full LegalSCM đạt 96,80% Decision Accuracy, cao hơn Causal Path RAG 8,0 điểm, với giá trị p sau hiệu chỉnh Holm là 0,0011.

---

## Phần 2 · Dữ liệu và phương pháp (khoảng 11,5 phút)

### Trang 12 · Trang chia phần

Tiếp theo, em xin trình bày dữ liệu và phương pháp.

### Trang 13 · LegalSCM-RAG: hai pha, năm bước (khoảng 55 giây)

Đây là kiến trúc tổng thể. Hệ thống có hai pha. *[Chỉ hàng trên]* Pha ngoại tuyến chạy một lần: từ 406 điều của Bộ luật Hình sự, em trích xuất rule và chuẩn hóa sự kiện, rồi dựng đồ thị nhân quả pháp lý ở Bước 1 và bộ nhớ vector ở Bước 2. *[Chỉ hàng dưới]* Pha thứ hai chạy cho từng câu hỏi: Bước 3 truy xuất đường dẫn; Bước 4 xác minh bằng LegalSCM theo loại câu hỏi; sau đó cổng commit quyết định có dùng kết quả xác minh hay không; và Bước 5 sinh câu trả lời kèm trích dẫn.

Điểm mới chính nằm ở Bước 4: một bước xác minh có chọn lọc đặt giữa truy xuất và sinh câu trả lời. *[Chỉ xuống chân slide của trang sau]* Từ slide sau, thanh nhỏ dưới chân trang cho biết em đang ở bước nào của pipeline.

### Trang 14 · Dữ liệu nguồn (khoảng 40 giây)

Dữ liệu nguồn là văn bản hợp nhất số 135 của Bộ luật Hình sự, do Văn phòng Quốc hội ban hành ngày 05/09/2025. Dữ liệu thô gồm 406 điều. Sau trích xuất có 2.884 rule từ 395 điều; 11 điều không sinh ra rule nào. Trung bình mỗi điều có 7,30 rule, nhiều nhất là Điều 251 với 41 rule. Toàn bộ rule cuối đều đã qua rà soát.

Điều quan trọng ở slide này là: đơn vị tri thức của hệ thống là rule điều kiện–hệ quả gắn với điều luật nguồn, không phải đoạn văn.

### Trang 15 · Tiền xử lý (a1): trích xuất quy tắc (khoảng 45 giây)

Bước tiền xử lý thứ nhất là trích xuất rule bằng LLM. Mỗi điều luật được đưa cho Qwen3-8B với temperature bằng 0, đầu ra bắt buộc theo JSON schema. Mỗi rule gồm chủ thể, điều kiện, hệ quả và một câu luật theo mẫu "Nếu… thì…", chỉ dùng nội dung có trong điều luật.

*[Chỉ vào ví dụ bên phải]* Ví dụ, khoản 2 Điều 22 định nghĩa thế nào là vượt quá giới hạn phòng vệ chính đáng. Từ đó ta có rule 47: điều kiện là chống trả rõ ràng quá mức cần thiết, hệ quả là người phòng vệ được xác định là vượt quá giới hạn phòng vệ chính đáng.

### Trang 16 · Tiền xử lý (a2): chuẩn hóa sự kiện (khoảng 50 giây)

Bước thứ hai là chuẩn hóa sự kiện, và đây là bước giúp nối các điều luật với nhau. Nhiều cách diễn đạt của cùng một sự kiện, như "phải chịu trách nhiệm hình sự" hay "bị truy cứu trách nhiệm hình sự", được gom về một mã sự kiện. Các khái niệm chỉ gần nghĩa thì không gộp, ví dụ "miễn trách nhiệm hình sự" khác "không phải chịu trách nhiệm hình sự". Ứng viên được chọn bằng một điểm từ vựng, rồi LLM quyết định dùng sự kiện có sẵn hay tạo mới, với ngưỡng 0,60. Kết quả có 1.814 sự kiện chuẩn.

*[Chỉ vào hình bên phải]* Với ví dụ của em: hệ quả của rule 47 và điều kiện của rule 106 trở thành cùng một sự kiện. Nhờ vậy, Điều 22 được nối với Điều 51.

### Trang 17 · Bước 1: đồ thị nhân quả pháp lý (khoảng 50 giây)

Bước 1 dựng một đồ thị dị thể với bốn loại nút: điều luật, rule, sự kiện và chủ thể. *[Chỉ vào cạnh CAUSES]* Mỗi rule tạo một cạnh CAUSES từ sự kiện điều kiện sang sự kiện hệ quả, và cạnh này mang mã rule cùng điều luật nguồn. Khi hệ quả của rule trước trùng với điều kiện của rule sau, hai rule nối thành một chuỗi.

*[Chỉ vào bảng]* Đồ thị có 5.134 nút, 14.420 cạnh, 2.122 cặp sự kiện nhân quả khác nhau, 14 sự kiện cầu nối và 112 chuỗi hai bước; đồ thị sự kiện không có chu trình.

Em lưu ý: đồ thị chỉ dùng để truy xuất và phân tích; ngữ nghĩa suy luận là do tập rule quyết định.

### Trang 18 · Lát cắt thật của đồ thị (khoảng 45 giây)

Đây là một lát cắt thật của đồ thị quanh ví dụ. *[Chỉ vào đường đậm]* Đường của ví dụ đi từ "chống trả rõ ràng quá mức cần thiết", qua rule 47 đến "vượt quá giới hạn phòng vệ chính đáng", rồi qua rule 106 đến "có tình tiết giảm nhẹ trách nhiệm hình sự".

Lát cắt này chứa 3 trong 14 sự kiện cầu nối. Ta thấy cả hiện tượng rẽ nhánh, khi "vượt quá giới hạn" dẫn tới hai hệ quả, và hội tụ, khi phòng vệ chính đáng và tình thế cấp thiết cùng dẫn đến "không bị coi là tội phạm". Hội tụ chính là phép tuyển giữa các rule.

### Trang 19 · Bước 2: bộ nhớ nhân quả (khoảng 45 giây)

Bước 2 xây bộ nhớ để tìm kiếm ngữ nghĩa. Mỗi rule và mỗi sự kiện được mô tả bằng văn bản, mã hóa bằng BGE-M3 thành vector 1.024 chiều, chuẩn hóa L2 rồi lưu trong FAISS. Tổng cộng có 4.698 vector: 2.884 rule và 1.814 sự kiện.

*[Chỉ vào công thức]* Vì vector đã được chuẩn hóa nên tích vô hướng chính là cosine, và chỉ mục IndexFlatIP tìm kiếm chính xác, không xấp xỉ.

*[Chỉ vào hộp ví dụ]* Với ví dụ, ba sự kiện xếp đầu khi tìm kiếm đúng là ba sự kiện của chuỗi, và rule gần câu hỏi nhất là rule 106, với cosine 0,653.

### Trang 20 · Bước 3: truy xuất đường dẫn (khoảng 50 giây)

Bước 3 truy xuất đường dẫn theo hướng của câu hỏi. *[Đọc nhanh danh sách bên trái]* Câu hỏi được mã hóa; FAISS lấy 100 kết quả gần nhất; từ đó chọn tối đa 8 sự kiện và 8 rule làm điểm xuất phát. Hệ thống suy ra hướng tìm từ ý định câu hỏi, xuôi, ngược hoặc cả hai, rồi mở rộng trên đồ thị tối đa 2 bước.

*[Chỉ vào phễu]* Với ví dụ, cụm "bắt nguồn từ" cho biết cần tìm ngược. Từ 100 kết quả, hệ thống có 33 đường ứng viên, trong đó chỉ một đường đủ 2 bước, và cuối cùng giữ 12 bằng chứng.

Khác với RAG thường, ngữ cảnh ở đây gồm cả sự kiện, rule và quan hệ có hướng nối chúng.

### Trang 21 · Xếp hạng đường dẫn (khoảng 50 giây)

Khi có nhiều đường ứng viên, hệ thống phải xếp hạng. Trực giác là: đường tốt bắt đầu từ điểm gần câu hỏi, được rule hỗ trợ, đi qua sự kiện cầu nối và đủ số bước.

*[Chỉ vào công thức]* Điểm được cài đặt gồm 0,54 lần độ gần của điểm xuất phát, 0,28 lần mức hỗ trợ của rule, cộng điểm thưởng cho sự kiện cầu nối và thưởng 0,18 nếu đường đủ 2 bước.

*[Chỉ vào hộp ví dụ]* Với ví dụ, đường đúng P0 đạt 0,705 và đứng đầu trong 33 đường, còn đường một bước tốt nhất chỉ đạt 0,481. Ở ví dụ này đường đúng đứng đầu, nhưng ở Phần 4 em sẽ cho thấy trên toàn benchmark, xếp hạng đường vẫn là nút thắt.

### Trang 22 · Bước 4: ba trạng thái (khoảng 55 giây)

Bây giờ em đến Bước 4, phần cốt lõi của luận văn. Trực giác đầu tiên: thông tin pháp lý thường chưa đầy đủ, và "chưa biết" khác với "sai". Vì vậy mỗi sự kiện có ba trạng thái: TRUE, FALSE và UNKNOWN. UNKNOWN nghĩa là thiếu hoặc xung đột hỗ trợ, không phải một giá trị nằm giữa 0 và 1.

Một rule kích hoạt khi mọi điều kiện của nó được thỏa, đó là phép AND trong rule. Một hệ quả đúng khi có ít nhất một rule kích hoạt, đó là phép OR giữa các rule. Hệ thống lặp đến khi trạng thái không đổi nữa, gọi là điểm bất động.

*[Chỉ vào bảng]* Với ví dụ: ban đầu chỉ biết "chống trả rõ ràng quá mức cần thiết" là TRUE. Sau rule 47, "vượt quá giới hạn" thành TRUE; sau rule 106, "có tình tiết giảm nhẹ" thành TRUE. Quá trình hội tụ sau 3 vòng và không có xung đột. Kết luận chỉ được chấp nhận khi chuỗi rule thực sự suy ra được hệ quả.

### Trang 23 · Biểu diễn thưa (khoảng 40 giây)

Slide này viết lại ngữ nghĩa đó dưới dạng ma trận thưa. Mỗi sự kiện có hai kênh hỗ trợ, đúng và sai. Rule kích hoạt khi đủ mọi điều kiện trong thân và không bị ngoại lệ chặn; hệ quả có hỗ trợ khi ít nhất một rule kích hoạt; rồi lặp tới điểm bất động.

*[Chỉ vào khối bên phải]* Trong thực nghiệm, ma trận điều kiện có kích thước 2.884 nhân 1.814, và 187 sự kiện có từ hai rule hỗ trợ trở lên.

*[Chỉ vào dòng đỏ]* Em cũng nêu rõ một giới hạn: hiện mỗi rule chỉ có một tiền đề dương, nên phép hội chưa được kiểm chứng bằng thực nghiệm.

### Trang 24 · Ba route xác minh (khoảng 50 giây)

Không phải câu hỏi nào cũng được xác minh giống nhau. Hệ thống có ba route. Route FACTUAL dành cho câu hỏi dạng "A có dẫn đến Y không": gán điểm xuất phát là TRUE, và yêu cầu hệ quả được suy ra là TRUE, mọi bước có rule kích hoạt, không có xung đột; 230 câu đi route này. Route DIRECT dành cho câu hỏi khẳng định quan hệ trực tiếp: xác định hai đầu mút với độ tin cậy từ 0,80 trở lên, rồi kiểm tra có cạnh trực tiếp không; có 13 câu. Route INTERVENTION dành cho câu hỏi "bỏ qua bước m thì Y còn xảy ra không": chạy can thiệp do(X_m = 0); có 7 câu.

*[Chỉ vào ví dụ DIRECT]* Ví dụ câu 0221 khẳng định "chống trả rõ ràng quá mức cần thiết" trực tiếp gây ra "chịu trách nhiệm hình sự". Đồ thị chỉ có đường gián tiếp qua "vượt quá giới hạn", nên hệ thống bác bỏ khẳng định này.

### Trang 25 · Can thiệp do(X_m = 0) không phải là xóa nút (khoảng 60 giây)

Đây là điểm em muốn nhấn mạnh về mặt phương pháp: can thiệp do(X_m = 0) không phải là xóa nút.

*[Chỉ bên trái]* Xóa nút là chẩn đoán tô-pô: bỏ nút m khỏi đồ thị và hỏi "còn đường khác từ A đến Y không". *[Chỉ bên phải]* Can thiệp cấu trúc thì giữ nguyên đồ thị, cố định m bằng FALSE, bỏ cơ chế sinh ra m, rồi suy luận lại theo luật và hỏi "theo luật, Y còn được suy ra không".

*[Chỉ vào hộp ví dụ]* Ví dụ câu 0223 hỏi có thể bỏ qua bước "tình thế cấp thiết" để kết luận trực tiếp không. Trong thế giới thực tế, cả chuỗi đều TRUE. Khi can thiệp đặt "tình thế cấp thiết" bằng FALSE, "không bị coi là tội phạm" chuyển từ TRUE sang FALSE. Vậy sự kiện trung gian là cần thiết, không thể bỏ qua, và hệ thống trả lời REJECT_DIRECT_CLAIM.

### Trang 26 · Cổng commit (khoảng 50 giây)

Bộ xác minh không phải lúc nào cũng có đủ căn cứ, nên em thêm một cổng commit. *[Chỉ vào sơ đồ]* Quyết định của bộ xác minh chỉ có hiệu lực khi đạt cả bốn điều kiện: xác định được sự kiện, đường chính hợp lệ, điểm xác minh từ 0,55 trở lên, và kết quả nhất quán. Khi không đạt, hệ thống không ép trả lời UNCERTAIN mà giữ ngữ cảnh của Bước 3 để LLM tự quyết định.

*[Chỉ vào hộp ví dụ]* Với ví dụ: đường chính hợp lệ, mọi bước có rule kích hoạt, không có xung đột, điểm 0,577 lớn hơn 0,55, nên quyết định được commit.

Như vậy, Full LegalSCM là một hệ lai có chọn lọc: kết luận hình thức khi đủ căn cứ, quay về ngữ cảnh truy xuất khi không đủ.

### Trang 27 · Bước 5: sinh câu trả lời (khoảng 45 giây)

Bước 5 sinh câu trả lời. LLM nhận câu hỏi, đường suy luận, quyết định và bằng chứng, rồi diễn đạt thành câu trả lời kèm trích dẫn. Để so sánh công bằng, mọi hệ thống dùng cùng Qwen3-8B, cùng prompt, JSON schema, parser và seed; trích dẫn chỉ được lấy trong tập điều luật được cung cấp.

*[Chỉ vào dải năm ô]* Tóm lại ví dụ qua năm bước: đồ thị có sẵn chuỗi rule 47 sang rule 106; bộ nhớ tìm đúng ba sự kiện; truy xuất theo hướng ngược đưa đường đúng lên hạng 1; xác minh factual cho kết quả TRUE và được commit; câu trả lời cuối là SUPPORTED, sự kiện trước là "chống trả rõ ràng quá mức cần thiết", trích Điều 22 và Điều 51.

---

## Phần 3 · Thực nghiệm và đánh giá (khoảng 2,5 phút)

### Trang 28 · Trang chia phần

Tiếp theo là phần thiết lập thực nghiệm.

### Trang 29 · Benchmark (khoảng 50 giây)

Để đánh giá, em xây dựng benchmark 250 câu hỏi đa bước từ đồ thị. *[Chỉ vào biểu đồ]* Nhiều nhất là câu hỏi đa bước xuôi với 70 câu; suy luận ngược, loại của ví dụ, có 45 câu; tiếp theo là sự kiện cầu nối, giải thích chuỗi, câu hỏi có/không, hội tụ và rẽ nhánh.

Về nhãn: 230 câu SUPPORTED, 20 câu REJECT, không có câu UNCERTAIN. 20 mẫu âm gồm 13 câu khẳng định cạnh trực tiếp và 7 câu bỏ qua sự kiện trung gian.

*[Chỉ vào hộp đỏ]* Em xin lưu ý: câu hỏi và đồ thị cùng một nguồn, nên thực nghiệm này đo tính hợp lệ nội tại. Benchmark cần được rà soát thủ công trước khi dùng làm chuẩn chính thức.

### Trang 30 · Năm cấu hình (khoảng 50 giây)

Em so sánh năm cấu hình. *[Chỉ từ trên xuống]* Hai cấu hình closed-book chỉ đưa câu hỏi cho LLM: một bản cho phép trả lời UNCERTAIN, một bản buộc phải chọn SUPPORTED hoặc REJECT để làm đối chứng độ nhạy. Vanilla RAG đưa thêm 5 điều luật thô tìm bằng BGE-M3 và FAISS. Causal Path RAG đưa thêm đường dẫn, rule và sự kiện của Bước 3. Full LegalSCM có thêm xác minh và cổng commit của Bước 4.

Mọi cấu hình dùng cùng bộ sinh, prompt, schema và tham số giải mã; Causal Path RAG và Full dùng chung một đầu ra truy xuất. Vì vậy, so sánh Full với Causal Path RAG cô lập được đóng góp của Bước 4.

### Trang 31 · Cấu hình chung, chỉ số và kiểm định (khoảng 45 giây)

Cấu hình chung: Qwen3-8B làm bộ sinh, BGE-M3 làm embedding, nhiệt độ 0,1, seed 42, ngân sách ngữ cảnh 18.000 ký tự, ngưỡng commit 0,55 và ngưỡng grounding 0,80.

Về chỉ số, ngoài Decision Accuracy em dùng thêm Balanced Accuracy và Macro-F1 vì dữ liệu lệch lớp. Câu trả lời đo bằng Token-F1 và ROUGE-L; trích dẫn đo bằng F1 trên tập điều luật; truy xuất đo bằng Recall@5 và MRR.

Mọi so sánh đều theo cặp trên cùng 250 câu: khoảng tin cậy bootstrap 95%, kiểm định McNemar chính xác cho quyết định, kiểm định đổi dấu ngẫu nhiên cho các chỉ số liên tục, và hiệu chỉnh Holm khi so sánh nhiều lần.

---

## Phần 4 · Kết quả và phân tích (khoảng 7 phút)

### Trang 32 · Trang chia phần

Sau đây em xin trình bày kết quả.

### Trang 33 · Kết quả chính (khoảng 60 giây)

*[Chỉ vào hàng Full LegalSCM]* Full LegalSCM đạt Decision Accuracy 96,80%, Balanced Accuracy 98,26% và Macro-F1 91,67%, cao nhất ở cả ba chỉ số quyết định.

*[Chỉ vào dải ba ô bên dưới]* Nhìn theo từng thành phần: Vanilla RAG đạt 55,20; thay điều luật thô bằng ngữ cảnh đường dẫn đưa con số lên 88,80, tăng 33,60 điểm; thêm xác minh LegalSCM tăng tiếp 8,00 điểm, lên 96,80.

Tuy nhiên, các chỉ số văn bản là Answer F1, ROUGE-L và Citation F1 của Full và Causal Path RAG gần như bằng nhau. Đổi lại, Full chậm hơn, mất 3,238 giây cho mỗi câu.

### Trang 34 · Accuracy thô dễ gây hiểu lầm (khoảng 50 giây)

Vì sao em báo cáo thêm Balanced Accuracy và Macro-F1? Vì dữ liệu lệch 230 trên 20: một bộ phân loại luôn đoán SUPPORTED đã đạt 92% Accuracy. *[Chỉ vào đường nét đứt màu đỏ]* Đó là đường nét đứt này.

Hai cấu hình closed-book cho thấy rõ điều này. Bản cho phép abstain trả UNCERTAIN cho 220 trên 250 câu, nên chỉ đúng 11 câu. Bản buộc chọn thì đoán REJECT cho 247 câu và chỉ đạt 9,20%. Nghĩa là bỏ lựa chọn abstain chỉ tạo ra thiên lệch bác bỏ, không làm mô hình hiểu luật hơn. Em cũng lưu ý đây là hành vi khi không có bằng chứng, không phản ánh năng lực pháp luật tổng quát của Qwen3-8B.

### Trang 35 · Mức tăng 8,0 điểm có ý nghĩa thống kê (khoảng 55 giây)

Vậy mức tăng 8 điểm có ý nghĩa thống kê không? *[Chỉ vào bảng 2×2]* Trên cùng 250 câu, cả hai hệ thống cùng đúng 219 câu và cùng sai 5 câu. Kiểm định McNemar chỉ dựa vào các cặp bất đồng: 23 câu chỉ Full đúng, so với 3 câu chỉ Causal Path RAG đúng.

Kết quả: chênh lệch 8,0 điểm, khoảng tin cậy 95% từ 4,4 đến 12,0; p bằng 8,8 nhân 10 mũ trừ 5, sau hiệu chỉnh Holm là 0,0011. Macro-F1 tăng từ 76,30 lên 91,67; F1 của lớp REJECT tăng từ 59,02 lên 85,11.

Ngược lại, chênh lệch về Answer F1, ROUGE-L và Citation F1 đều dưới 1 điểm, khoảng tin cậy chứa 0, p Holm bằng 1. Như vậy, cải thiện có ý nghĩa nằm ở quyết định, chưa phải ở câu trả lời dạng văn bản.

### Trang 36 · Lợi ích đến từ việc sửa các lần bác bỏ nhầm (khoảng 45 giây)

Lợi ích đó đến từ đâu? *[So sánh hai bảng, chỉ vào ô đỏ 23 và 7]* Causal Path RAG bác bỏ nhầm 23 câu lẽ ra là SUPPORTED; Full LegalSCM chỉ còn 7. Với 20 mẫu âm, Full đúng cả 20, Causal Path RAG đúng 18. Precision của lớp REJECT tăng từ 43,90% lên 74,07%; recall của lớp SUPPORTED tăng từ 88,70% lên 96,52%.

Nói cách khác, trên cùng một ngữ cảnh truy xuất, bộ xác minh chủ yếu sửa những lần LLM bác bỏ nhầm các câu được luật hỗ trợ.

### Trang 37 · Mọi lỗi của Full xảy ra khi thiếu đường chính (khoảng 50 giây)

Slide này kiểm toán từng câu theo route. *[Đi theo sơ đồ từ trái sang phải]* 230 câu đi route factual, trong đó 210 câu được commit và 20 câu phải quay về ngữ cảnh Bước 3 vì không có đường chính. 13 câu cạnh trực tiếp và 7 câu can thiệp đều được commit.

*[Chỉ ô viền xanh]* Trong 230 câu đã commit, Full không sai câu nào; 23 câu chỉ Full đúng đến từ 21 câu factual và 2 câu cạnh trực tiếp. *[Chỉ ô viền đỏ]* Cả 8 lỗi của Full đều nằm trong 20 câu fallback.

Em xin nói thẳng một điểm: can thiệp được yêu cầu và thực thi đủ 7 trên 7 câu, nhưng Causal Path RAG cũng đúng cả 7 câu này. Vì vậy luận văn chưa tách được lợi ích riêng của can thiệp.

### Trang 38–39 · Ví dụ xuyên suốt: năm câu trả lời (khoảng 55 giây)

Quay lại ví dụ xuyên suốt, đây là câu trả lời của năm hệ thống. *[Chỉ từng hàng]* Hai bản closed-book trả lời không đủ thông tin. Vanilla RAG đúng nhãn SUPPORTED nhưng nội dung sai, vì chọn "phạm tội trong trường hợp vượt quá giới hạn phòng vệ chính đáng". Causal Path RAG nhận đúng hai điều luật 22 và 51 nhưng lại kết luận không đủ căn cứ.

*[Bấm chuyển trang để hiện hộp xanh]* Full LegalSCM trả lời đúng: SUPPORTED, sự kiện trước là "chống trả rõ ràng quá mức cần thiết", trích Điều 22 và 51. Điều đáng chú ý là Full nhận đúng 8 bằng chứng như Causal Path RAG; khác biệt duy nhất là có kết quả xác minh trong prompt.

Ví dụ này minh họa thông điệp: truy xuất đúng chưa đủ; xác minh biến bằng chứng đúng thành quyết định đúng.

### Trang 40 · Nút thắt ở xếp hạng đường (khoảng 50 giây)

Vậy phần còn yếu của hệ thống là gì? *[Chỉ biểu đồ trái]* Về truy xuất, Recall@5 theo điều luật của Causal Path RAG là 75,40%, so với 60,07% của Vanilla RAG. *[Chỉ biểu đồ phải]* Nhưng với đường suy luận, đường đúng nằm trong tập ứng viên ở 75,42% số câu, mà chỉ 38,56% được xếp đầu. Khoảng cách là 36,86 điểm.

Nghĩa là đường phù hợp thường đã được tìm thấy nhưng chưa được xếp đầu, và cả 8 lỗi của Full đều xảy ra khi không có đường chính. Vì vậy, ưu tiên tiếp theo là cải thiện xếp hạng đường và grounding.

### Trang 41 · Đánh đổi thời gian (khoảng 40 giây)

Cuối cùng là chi phí. *[Chỉ vào mũi tên trên biểu đồ]* Full LegalSCM mất 3,238 giây mỗi câu, so với 1,947 giây của Causal Path RAG, tức chậm hơn khoảng 66%; cả 250 câu chạy trong khoảng 16 phút. Một phần chi phí là do Bước 4 nạp lại đồ thị và bộ nhớ cho từng câu, nên có thể giảm bằng cách nạp một lần cho cả lượt chạy. Tóm lại, hệ thống đổi thêm khoảng 1,29 giây mỗi câu để được thêm 8,0 điểm Decision Accuracy.

---

## Phần 5 · Kết luận (khoảng 2,5 phút)

### Trang 42 · Trang chia phần

Cuối cùng, em xin trình bày kết luận.

### Trang 43 · Trả lời bốn câu hỏi nghiên cứu (khoảng 60 giây)

Em xin trả lời lại bốn câu hỏi nghiên cứu. RQ1: có. Truy xuất có cấu trúc đạt Recall@5 theo điều luật 75,40%, cao hơn 60,07% của Vanilla RAG. RQ2: đạt một phần. Đường đúng có trong tập ứng viên ở 75,42% số câu nhưng chỉ 38,56% đứng đầu, nên xếp hạng là nút thắt. RQ3: có, đối với quyết định. Decision Accuracy tăng 8,0 điểm với p Holm bằng 0,0011, lợi ích đến từ route factual và route cạnh trực tiếp; lợi ích riêng của can thiệp chưa tách được. RQ4: có so với closed-book và Vanilla RAG, nhưng chưa có khác biệt có ý nghĩa so với Causal Path RAG về câu trả lời và trích dẫn.

### Trang 44 · Hạn chế (khoảng 50 giây)

Em xin nêu các hạn chế của luận văn. Về tính hợp lệ nội tại: câu hỏi được sinh từ chính đồ thị mà hệ thống truy xuất, và chưa được rà soát thủ công. Về tính hợp lệ bên ngoài: mới chỉ có Bộ luật Hình sự, cần thêm câu hỏi do chuyên gia viết. Về thống kê: chỉ có 20 mẫu âm và 7 câu can thiệp; Token-F1 và ROUGE-L chỉ đo mức trùng từ, ví dụ câu "không đủ thông tin" vẫn đạt 36,67%. Về cấu trúc: mỗi rule mới có một tiền đề, và LegalSCM là mô hình quy tắc tất định, không phải khám phá nhân quả.

Vì vậy, con số 96,80% là bằng chứng nội tại trong môi trường có kiểm soát, chưa phải năng lực tư vấn pháp lý.

### Trang 45 · Kết luận và hướng phát triển (khoảng 45 giây)

Tóm lại, luận văn đề xuất LegalSCM-RAG, kết hợp truy xuất đường dẫn nhân quả, suy luận ba giá trị và xác minh có chọn lọc. Trên 250 câu hỏi, hệ thống đạt 96,80% Decision Accuracy, cao hơn Causal Path RAG 8,0 điểm và có ý nghĩa thống kê.

Hướng phát triển gồm: mở rộng benchmark cho can thiệp và rule nhiều tiền đề; cải thiện xếp hạng đường và grounding; ép tính nhất quán giữa câu trả lời và quyết định; đánh giá bởi chuyên gia trên câu hỏi ngoài đồ thị; và giảm thời gian chạy.

### Trang 46 · Cảm ơn (khoảng 15 giây)

Em xin chân thành cảm ơn TS. Nguyễn Quốc Tuấn và PGS.TS. Nguyễn Thị Kim Anh đã tận tình hướng dẫn em, và cảm ơn Hội đồng đã lắng nghe. Em rất mong nhận được câu hỏi và góp ý của các thầy cô.

---

## Chuẩn bị hỏi đáp

Mỗi câu gồm gợi ý trả lời và trang nên mở. Các ý đánh dấu **[cần bạn bổ sung]** là chỗ tôi không có thông tin trong repo, bạn tự điền cho đúng thực tế.

**1. Vì sao gọi là "nhân quả" khi đây chỉ là quy tắc pháp luật?**
Dạ, "nhân quả" trong luận văn là quan hệ phụ thuộc quy phạm điều kiện–hệ quả trích từ luật, không ước lượng từ dữ liệu. LegalSCM là mô hình quy tắc tất định có can thiệp cấu trúc theo nghĩa của Pearl, không phải khám phá nhân quả. *(Trang 7, 44; Phụ lục A2 trang 49.)*

**2. 96,80% có cao quá không?**
Dạ, con số này đo tính hợp lệ nội tại, vì câu hỏi sinh từ chính đồ thị. Bài toán không tầm thường: Vanilla RAG chỉ đạt 55,20% trên cùng dữ liệu. Để khẳng định năng lực thực tế cần câu hỏi do chuyên gia viết, nằm ngoài đồ thị; đây là hướng phát triển em đã nêu. *(Trang 29, 44.)*

**3. Nếu cả hai hệ thống đều đúng 7/7 câu can thiệp, lợi ích của do(X_m = 0) ở đâu?**
Dạ, luận văn chưa tách được lợi ích riêng của can thiệp, em đã nêu ở hạn chế. 23 câu cải thiện đến từ route factual (21 câu) và route cạnh trực tiếp (2 câu). Đóng góp của phần can thiệp hiện nằm ở cách hình thức hóa đúng, phân biệt với xóa nút; cần benchmark can thiệp lớn hơn để đo lợi ích. *(Trang 37; Phụ lục A3 trang 50.)*

**4. Vì sao Answer F1 và Citation F1 không tăng?**
Dạ, hai hệ thống dùng cùng bộ sinh và cùng bằng chứng; bộ xác minh thay đổi quyết định chứ không thay đổi cách diễn đạt. Token-F1 và ROUGE-L chỉ đo trùng từ, nên câu trả lời sai vẫn có thể đạt điểm khá. Hướng tiếp theo là ép tính nhất quán giữa câu trả lời và quyết định. *(Trang 35, 44; Phụ lục A4 trang 51.)*

**5. Hệ thống khác gì CausalRAG của Wang và cộng sự (2025)?**
Dạ, "Causal Path RAG" trong luận văn là Bước 3 của chính pipeline này khi bỏ Bước 4, dùng làm ablation, không phải hệ thống của Wang và cộng sự. So với CausalRAG, LegalSCM-RAG dùng rule trích từ luật có nguồn điều luật, ngữ nghĩa ba giá trị, xác minh theo loại câu hỏi, phân biệt can thiệp với xóa nút, và có cổng commit. *(Trang 8, 30.)*

**6. Tám lỗi còn lại của Full do đâu?**
Dạ, cả 8 lỗi đều thuộc nhóm không có đường chính nên phải quay về ngữ cảnh Bước 3; 7 trong 8 câu là suy luận ngược. Không có lỗi nào sau khi bộ xác minh đã commit. Nguyên nhân nằm ở truy xuất và xếp hạng đường. *(Trang 37, 40; Phụ lục A6 trang 53.)*

**7. Rule do LLM trích xuất có đáng tin không?**
Dạ, bước trích xuất dùng temperature 0, đầu ra theo JSON schema và chỉ dùng nội dung trong điều luật. Toàn bộ 2.884 rule cuối đều mang nhãn đã rà soát (2.654 rule nhãn CURATED_FROM_STATUTORY_CLAUSE, 230 rule nhãn CURATED). Vẫn có thể còn sai sót, nên đánh giá bởi chuyên gia là hướng tiếp theo. *(Trang 14, 15.)* **[cần bạn bổ sung: ai rà soát, rà soát như thế nào và ý nghĩa của hai nhãn.]**

**8. Ngưỡng 0,55 và 0,80 được chọn thế nào?**
Dạ, các ngưỡng được cố định trước khi chạy và dùng chung cho mọi câu hỏi và mọi cấu hình. **[cần bạn bổ sung: cách chọn ngưỡng. Nếu chưa phân tích độ nhạy theo ngưỡng thì nói thẳng đây là việc cần bổ sung.]** *(Trang 31.)*

**9. Vì sao dùng Qwen3-8B?**
Dạ, đây là mô hình mở, chạy cục bộ qua Ollama, và cả năm cấu hình dùng chung một mô hình để so sánh công bằng. **[cần bạn bổ sung lý do khác nếu có.]** *(Trang 31.)*

**10. Dữ liệu lệch lớp 230/20, kết quả có đáng tin không?**
Dạ, vì vậy em báo cáo thêm Balanced Accuracy và Macro-F1, cùng chỉ số theo từng lớp. Full đúng 20/20 mẫu âm và F1 lớp REJECT đạt 85,11%. *(Trang 34, 36; Phụ lục A5 trang 52.)*

**11. Nếu hội đồng hỏi về "có thể được" và "được" trong luật** (câu hỏi về modality)
Dạ, hiện modality được lưu kèm rule nhưng chưa được dùng khi suy luận, và một số sự kiện "có thể được" đã bị gộp với "được" khi chuẩn hóa. Như vậy có chỗ mô hình suy từ khả năng sang sự kiện chắc chắn. Đây là hạn chế em sẽ sửa bằng cách tách sự kiện theo modality hoặc thêm điều kiện cho các rule mang tính khả năng. *(Chưa có trên slide; chỉ dùng nếu bị hỏi.)*
