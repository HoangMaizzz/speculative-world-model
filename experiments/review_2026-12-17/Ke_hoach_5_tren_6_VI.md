# Đề xuất nâng bài lên mức 5/6 tại ICML 2027

Đánh giá sau M4, EAGLE-3 tuned và P81, dựa trên hai tài liệu trong thư mục cập nhật ngày 18/12. Các ngưỡng bên dưới là đề xuất để phân bổ thời gian nghiên cứu. Chúng chưa được đăng ký trước và không phải điều kiện của hội nghị.

## Quyết định chính

**Cập nhật sau khi tác giả chạy A1.** Giữ R/U/K/E làm hình giải thích cho C1–C2. Rút đề xuất chấm thêm điểm lý thuyết cho công thức và dự báo 4,7–5,0 dựa vào thuật toán chưa thành công. Trong bốn tuần còn lại, ưu tiên hai nhóm Spec-Bench, kiểm tra GB10 và hoàn thiện bản thảo. Tạm dừng B1–B3. Phần dưới giữ thiết kế cũ để tra cứu.

Theo [hướng dẫn reviewer ICML 2027](https://icml.cc/Conferences/2027/ReviewerInstructions), mức 5 cần tác động cao trong ít nhất một chuyên ngành hoặc tương đối cao ở nhiều chuyên ngành, với bằng chứng và khả năng tái lập tốt. Thêm một bảng tốc độ trên T4 chỉ xử lý một phần tiêu chí này.

### Cách định vị với công trình trước

| Công trình | Phần đã có | Câu hỏi nên dành cho bài này |
|---|---|---|
| [Staged Speculative Decoding](https://arxiv.org/abs/2308.04623), [Ouroboros](https://arxiv.org/abs/2402.13720) | Nhiều tầng và tăng tốc quá trình tạo nháp bằng cụm từ | Với đường greedy Q cố định, mỗi nguồn thay đổi số lượt kiểm bên trong Q bao nhiêu và vì sao? |
| [SSSD](https://aclanthology.org/2026.acl-long.1530/) | N-gram, lựa chọn dựa trên phần cứng | Thêm bộ nhớ khi nào dẫn đến cạnh tranh ở cùng ngân sách? |
| [How Far Can Draft Trees Go?](https://arxiv.org/abs/2612.18604) | Oracle tối ưu thông lượng theo trạng thái trên không gian cây đề xuất hữu hạn | Tìm số lượt Q tối thiểu trên toàn đoạn nháp có nhiều gói, tách phần do tập ứng viên và phần do cách dựng cây. Mục tiêu này hẹp hơn tối ưu thông lượng. |
| [CaDDTree](https://arxiv.org/abs/2606.01813), [TreeSpark](https://arxiv.org/abs/2609.22098) | Chi phí, hiệu chỉnh và phân bổ ngân sách cây cho các loại drafter khác | Dùng nhãn số gói Q khi đổi cách hợp nhất nguồn, kiểm tra chuyển miền ở cùng W. |
| [Hybrid verified decoding](https://research.thoughtworks.com/library/hybrid-verified-decoding) | Dùng replay để ước lượng lợi ích chọn cache hay model | So sánh nhiều cách dựng cây bên trong Q trên cùng nháp, không cần đổi loại drafter. |

Đây là rà soát có mục tiêu. Trước khi dùng từ “first”, cần đối chiếu kỹ giả thiết và thuật toán với phần phụ lục các công trình gần nhất. Mình sẽ bỏ claim ưu tiên tuyệt đối.

## A. Hình minh họa kết nối C1 và C2

### A1. Cận đạt được khi biết trước đường nháp

Xét một vòng có n ≥ 1 token nháp greedy của Q, đã cắt tại EOS hoặc horizon. Mỗi gói chứa tối đa W nút ứng viên và trả thêm một token từ Q, kể cả token gây trượt. W không tính gốc. Tại vị trí i < n, cho biết token thật có thuộc top-k sau hợp nhất nguồn hay không. Tập ứng viên tại một prefix phải như nhau với mọi cách chia gói. Giữ cố định trạng thái bộ nhớ trong vòng hoặc yêu cầu nó là hàm của prefix. Loại các ràng buộc hình dạng bắt buộc, giới hạn độ sâu phụ và việc đổi điểm theo vị trí bắt đầu gói. Cho phép chọn một chuỗi đơn dọc đường đúng.

Gọi b₁,…,bₘ là các vị trí i < n mà token thật vắng khỏi top-k, thêm b₀ = 0 và bₘ₊₁ = n. Số gói tối thiểu của oracle biết đường nháp bằng

**N* = Σⱼ ceil((bⱼ − bⱼ₋₁)/(W + 1)).**

Mỗi vị trí vắng mặt bắt buộc là token cuối của một gói vì không có nút để đi tiếp. Mỗi gói tiến tối đa W + 1 token. Đó là cận dưới theo từng đoạn. Để đạt cận, chia từng đoạn thành các khối dài tối đa W + 1, đưa các token trừ token cuối của mỗi khối vào một chuỗi rồi lấy token cuối từ Q. Lập luận chỉ áp dụng cho mục tiêu số gói, chưa bao gồm thời gian hay ràng buộc kernel. Nếu giới hạn độ sâu độc lập là D thì cần xét thêm giới hạn này, đồng thời kiểm tra lại tính khả thi của chuỗi.

Trong W32, H ≤ 16, công thức cho tổng số lượt Q trên R vòng rút gọn thành

**N = R + U + K + E.**

- U đếm vị trí nội bộ vắng token đúng sau bước tạo ứng viên sơ bộ, gồm giới hạn top-8 theo từng nguồn và backoff của cài đặt này. U không đo toàn bộ văn bản thô.
- K đếm vị trí còn token đúng trong tập đó nhưng bị loại khi hợp nhất lấy top-6.
- E = N − N* là số gói dư so với oracle cùng tập top-6. Bao gồm nhiều nguyên nhân như xếp hạng, phân bổ nút, độ sâu và việc thay đổi ranh giới gói. E không phải số lượt chắc chắn lấy lại được bằng một ranker.
- Bỏ token cuối mỗi vòng khỏi U và K vì mỗi vòng vốn phải kết thúc. Nếu H dài hơn W+1 phải dùng công thức theo đoạn. Khi thay đổi luật dừng, R và đường đi cũng có thể đổi.

Điểm thêm so với P70 là có giá trị tối ưu đạt được cho ngân sách bất kỳ và có thể so sánh **chênh lệch** giữa hai chính sách trên một đường đi. Đẳng thức kế toán riêng lẻ có chứng minh ngắn. Đóng góp mạnh phụ thuộc vào việc dùng nó để thiết kế, dự đoán và kiểm chứng ngoài mẫu.

### A2. Pilot đã chạy trên 400 câu

Dùng log `fuse_only+mem_all`, lần lượt từ `full_eval_results_placement.zip` và `full_eval_results_llamagrid.zip`. Đối chiếu từng vòng với số gói trên GPU trước khi so sánh. Giữ nguyên nháp, lịch sử, hậu tố và thứ tự output trước đó. Replay đối chứng bỏ 3.000 tài liệu nạp sẵn, vẫn giữ seed và bộ nhớ trực tuyến. Đây là so sánh CPU có điều kiện trên trace đã nạp kho.

| Tập | R | U bỏ kho → có kho | K bỏ kho → có kho | E bỏ kho → có kho | Tổng bỏ kho → có kho |
|---|---:|---:|---:|---:|---:|
| Qwen toán | 4.477 | 13.981 → 8.566 | 2.028 → 2.699 | 5.337 → 6.898 | 25.823 → 22.640 |
| Llama toán | 4.776 | 15.629 → 10.156 | 2.180 → 3.309 | 5.161 → 6.782 | 27.746 → 25.023 |

- Qwen giảm U 5.415, tăng K 671, tăng E 1.561. Với oracle chọn đường trong top-6 của từng cấu hình, chênh lệch khi thêm kho là 20.486 − 15.742 = 4.744 lượt. Với production, chênh lệch là 25.823 − 22.640 = 3.183 lượt, tức **67,1%** chênh lệch của oracle.
- Llama giảm U 5.473, tăng K 1.129, tăng E 1.621. Chênh lệch của oracle là 22.585 − 18.241 = 4.344 lượt. Production tiết kiệm 27.746 − 25.023 = 2.723 lượt, tức **62,7%** chênh lệch của oracle.
- Trên chính các trace này, oracle chọn bật/tắt kho cho từng câu chỉ tiết kiệm thêm 10/22.640 và 23/25.023 lượt so với luôn bật, đều dưới 0,1%. Bỏ hướng định tuyến cả câu nếu chỉ nhắm tới số lượt Q trong hai thiết lập này. Bộ nhớ, thời gian nạp và độ trễ truy xuất là mục tiêu khác.
- Đây là tỉ số giữa hai hiệu số trên trace cố định. Top-6 thay đổi khi thêm kho. Tỉ số có thể vượt 100% nếu E giảm, nên không diễn giải thành hiệu suất so với trần tuyệt đối. Mức giảm U có cả token ngoài top-6. E là phần dư, không cô lập cạnh tranh nguồn. Số lượt bỏ kho Qwen trên GPU là 25.819, chênh 4 với replay.
- Quy hoạch động đã đối chiếu 36.855 tổ hợp n từ 1 đến 12 và W dưới mô hình lý tưởng. Kiểm tra 9.253/9.253 vòng chỉ xác nhận replay khớp số gói của arm thực tế. Vì E tính bằng phép trừ, cộng các phần lại không kiểm chứng độc lập công thức. Ở H ≤ 16, W = 32, N* trùng oracle đường nháp trong top-6 với cùng giả thiết. Không tính đây là đóng góp lý thuyết mới.

Chạy lại từ thư mục gốc bằng Python với hai lệnh sau.

```powershell
python -B review_2026-12-17/path_origins_test.py
python -B review_2026-12-17/path_budget_pilot.py
```

Dữ liệu từng câu ở [path_budget_pilot.csv](path_budget_pilot.csv). Mã phụ thuộc [experiments_common.py](experiments_common.py), [check_replay.py](check_replay.py) và các archive gốc. Không cần GPU.

## B. Thí nghiệm sau phản hồi

### Kết quả A1 do tác giả cung cấp, mang tính thăm dò

Giữ tối đa hai vị trí top-6 cho history và rejected suffix trên cùng trace. Đối chứng giữ 0 vị trí tái tạo production theo báo cáo của tác giả. Qwen toán giảm từ 22.640 xuống 22.559 lượt (0,36%), Llama toán từ 25.023 xuống 24.937 (0,34%). Chưa có log A1 trong gói review để kiểm tra độc lập. Không cộng kết quả này vào sổ dự đoán đăng ký trước. Chưa đo A2, A3 hay oracle theo vòng. Mức sàn A1 giảm khoảng 2,2% theo tác giả và ngưỡng 3% ở B1 đo hai đại lượng khác nhau.

### Ưu tiên hai nhóm [Spec-Bench](https://sites.google.com/view/spec-bench)

Chọn trước MT-Bench và summarization, mỗi nhóm 80 mẫu gốc. Đo riêng từng nhóm. Giả thuyết chính là tương tác giữa nhóm tác vụ và việc bật index của prompt trong Q. Giữ nguyên prompt P, lịch sử token sinh trong lượt hiện tại, suffix và kho ngoài. So W32 có và không index prompt, kèm P greedy và một baseline mạnh chọn trên dev. Với hội thoại cố định cùng lịch sử cho mọi arm, bootstrap theo hội thoại. Với tóm tắt báo riêng prefill, decode và E2E. Dùng số lượt Q trên token, ms/token, độ khớp output. Đo H cố định cho cơ chế và adaptive cho tốc độ. Kiểm tra trực tiếp chênh lệch hiệu ứng giữa hai nhóm, kèm CI 95%. Mở rộng sang ba nhóm ngoài toán còn lại nếu đủ thời gian. Đây là tập con của benchmark.

### Lưu để tra cứu, tạm dừng B1–B3

### B1. Kiểm tra cơ chế và dư địa trước khi viết thuật toán mới

**Giả thuyết.** Khi nhiều nguồn tranh nhau cùng ngân sách, mở rộng tập ứng viên có thể làm U giảm nhưng K và E tăng. Tín hiệu bất đồng giữa nguồn giúp tìm các trường hợp chính sách hợp nhất hiện tại tốn thêm gói.

1. Bắt đầu trên 3 thiết lập Qwen toán, Llama toán, Qwen code. Với code, thu trace cố định H=16 nếu chưa có. Pilot CPU trên log dừng thích nghi chỉ dùng để thăm dò với chiều dài quan sát. Không dùng nó xác nhận tác động khi thay chính sách. Dùng 40–60 câu mỗi bộ để loại nhánh kém.
2. Lưu bảng theo vị trí gồm prefix, nguồn đề xuất token đúng, hạng trước và sau hợp nhất, điểm dừng thực, vị trí cuối gói và độ sâu. Bổ sung ma trận chuyển nhóm thiếu / bị loại top-k / bị dừng dù còn trong top-k / đi qua. Cần tính E độc lập bằng đếm điểm dừng rồi so với phần dư N − N*. Lặp trên W=4, 8, 16, 32, 64 và H=8, 16 để kiểm tra cả trường hợp W+1 < H.
3. Giữ W=32 và k=6. Thử bốn chính sách, đều dùng cùng tập nguồn và cách tính điểm gốc.
   - A0 là production.
   - A1 dành tối đa 2 trong 6 vị trí cho token tốt nhất của lịch sử và hậu tố khi chúng tồn tại. Loại trùng, hoàn lại chỗ trống, giữ cách phân bổ nút cũ.
   - A2 giữ nguyên top-6. Ưu tiên tối đa 8 trong 32 nút cho các nhánh top-6 có hỗ trợ từ lịch sử hoặc hậu tố. Luôn giữ đủ tổ tiên và trừ chi phí tổ tiên vào 8 nút, trả nút thừa cho heap gốc. Không tạo ứng viên mới.
   - A3 kết hợp A1 và A2. Giữ số nút tối đa, giới hạn chiều sâu và số nguồn như nhau. Thêm đối chứng bảo vệ ngẫu nhiên cùng số nút, với 3 seed, để kiểm tra tác dụng của chọn nguồn.
4. Trên cùng đường nháp, tính ba oracle theo tổng số lượt Q. Chọn một A cho cả tập, chọn A tốt nhất từng câu, chọn A tốt nhất từng vòng. Oracle từng vòng chỉ khả thi như cận hồi cứu cho tập chính sách này khi trạng thái vòng sau độc lập với A. Nếu chính sách cập nhật bộ nhớ theo gói, phải replay lại trạng thái. Tách phần dư địa của thay đổi thuật toán tĩnh và phần của quyết định theo vòng.
5. **Điểm quyết định.** Nếu oracle từng vòng chỉ hơn chính sách tĩnh tốt nhất dưới 3% số lượt Q trên cả ba bộ, bỏ bộ chọn động theo vòng. Nếu được ít nhất 6% trên hai bộ, thử B2. Khoảng giữa hai mức, ước tính chi phí triển khai trước. Nếu một chính sách tĩnh đã thắng rõ, dùng trực tiếp nó. Oracle giới hạn trong A0–A3 không phải oracle xếp hạng hoàn hảo.

### B2. Dùng chi phí cả vòng làm nhãn thay cho dự đoán token

**Khác biệt với P81.** P81 bổ sung tín hiệu cho bộ xếp hạng. Ở đây, một đường greedy Q đã ghi cung cấp được chi phí cho nhiều hành động trên cùng vòng. Mô hình được chấm bằng số lượt Q hoặc thời gian phải trả khi quyết định sai. Trường hợp hai thứ hạng khác nhau nhưng cùng số gói có nhãn chi phí bằng nhau.

- Lấy đặc trưng trước gói đầu tiên từ phần truy xuất sẵn có, gồm trùng top-1 giữa nguồn, số token chỉ một nguồn đề xuất, chênh điểm hạng 6–7, độ dài khóa, tỉ trọng điểm lịch sử, tuổi hậu tố và số lượt Q ở vòng trước. Không dùng token tương lai, nháp của vòng đang chọn, độ phủ tính trên đường thật hoặc logits chưa có. Kiểm tra cả chi phí lấy đặc trưng.
- Đặt nhãn L(r,a) là số gói của hành động a trên vòng r nhân thời gian Q đo ở cấu hình tương ứng, cộng chi phí dựng cây và chọn hành động. Thử bảng 8–16 ô hoặc cây quyết định sâu ≤3 dự đoán chênh lệch L với A0. Chọn hành động có chi phí dự kiến thấp nhất, quay về A0 khi bằng nhau hoặc thiếu dữ liệu. Nếu học offline, gọi rõ đây là bộ điều khiển học nhẹ, giữ W32 gốc làm phiên bản không huấn luyện.
- So với A0, bucket W32, biến thể P81, A tĩnh tốt nhất chọn trên dev, W64 và bucket W64. W64 là đối chiếu tốc độ và tài nguyên. W32 là đối chiếu công bằng về số nút. Kiểm tra hoán vị nhãn và bỏ từng nhóm đặc trưng. So thêm cùng mô hình dự đoán đúng token thay vì số gói để tách hiệu quả của mục tiêu học.
- Dùng dữ liệu cũ cho phát triển. Huấn luyện trên Qwen toán rồi đóng băng, chuyển trực tiếp sang Llama và code. Lặp đổi miền nếu đủ dữ liệu. Đánh giá xác nhận trên prompt mới, không gọi 100 câu cuối từng được xem ở P81 là test độc lập. Khởi tạo lại index ở từng split, hoặc công bố rõ giao thức cập nhật theo thời gian chỉ dùng quá khứ.
- **Ngưỡng ra GPU đề xuất.** Giảm ≥6% lượt Q so với A0 và ≥2 điểm phần trăm hơn bucket trên ít nhất hai miền, không làm miền còn lại tệ hơn 1%. Kiểm tra lợi sau overhead dự kiến ≥2% E2E. Nếu đổi số nút thực hay chiều dài, đo lại chi phí mỗi lượt. Đừng nhân thẳng % Q với tốc độ hệ thống.
- **Xác nhận GPU.** Cặp A0 và chính sách mới ở H cố định để xác nhận cơ chế, sau đó bật adaptive stopping cho cả hai. Cùng seed, cùng giới hạn, đo cả build, index và update. Mục tiêu đủ thuyết phục là ≥3% giảm ms/token so với bản khả dụng mạnh nhất chọn trên dev trong ít nhất hai thiết lập, CI ghép cặp loại trừ 0 và lợi còn sau khi chuyển miền. Nếu chỉ giảm Q mà chậm hơn, giữ nó như kết quả phân tích.

### B3. Đề xuất dài hạn về đánh giá chính sách dừng thích nghi

Ở Qwen code, +8,15% là độ lệch tương đối tổng lượt Q của replay ngược có điều kiện so với arm đích. Lợi kho đo được 11,42%, replay thuận 9,13%, ngược 18,07%. Hai chiều kẹp giá trị đo ở 5/5 cặp đã thử. Chưa có bảo đảm ngoài các cặp đó. Không dùng +8,15% làm sai số dự báo mức tiết kiệm.

- Thử trước trên 20–30 câu ngắn, greedy, tắt nhánh P phụ. Ghi đường P tuần tự một lần. Ở mỗi prefix P mà chính sách mới thực sự tới, lấy nháp greedy Q đến H tối đa và các thống kê cần cho stopping. Cache theo prefix, model, precision và trạng thái cần thiết. Nếu thiếu nháp thì chạy Q bổ sung, hạch toán chi phí này. Không nối đoạn Q từ prefix khác.
- Mô phỏng từng gói, tính lại luật dừng, tìm tiền tố Q khớp P, phát token sửa hoặc bonus theo quy tắc thật, cập nhật lịch sử và hậu tố từ chính đường mô phỏng. Với P greedy tất định, đường P tuần tự đủ cho bước so khớp chuỗi này. Nếu cần logits ngoài đường, nhánh hedge, feedback từ ứng viên bị loại hay thời gian đo trực tiếp, ghi thêm dữ liệu hoặc giới hạn phạm vi. Không tuyên bố chính xác toàn hệ thống, đặc biệt ở FP16.
- So với replay giữ nguyên điểm dừng, trung bình hai chiều nếu có cả hai trace, và chạy GPU từng phương án. Lưới 2 mức kho × 2 W × 3 luật dừng gồm cố định, ngưỡng tĩnh, chi phí. Ghi sai số số Q, số vòng P, tỷ lệ khớp từng câu, sai số ms/token, thứ hạng, và regret = ms/token phương án được chọn chia cho ms/token tốt nhất đã đo trừ 1.
- Đo GPU-giờ dựng cache và lượng lưu trữ, số Q bổ sung, số lượt P tránh được và điểm hòa vốn theo số chính sách. So trên cùng số cấu hình. Nếu chi phí dựng cache cao hơn chạy thật hoặc lựa chọn không tốt hơn replay cũ, thu hẹp claim.
- Mốc thử nghiệm là sai tổng số Q <1% mỗi thiết lập, regret ≤2% ở ít nhất 2/3 thiết lập và tổng GPU-giờ giảm ít nhất 2× cho lưới 12 cấu hình. Kiểm chính xác từng vòng trong chế độ tất định trước, tách sai số số học khi chạy thật. Chi phí ms/token phải được đánh giá riêng.

### B4. GB10 — kiểm tra điều kiện hòa vốn ngoài mẫu

1. Đóng băng cấu hình và dự báo trước khi xem E2E. Đo riêng chi phí Q một token, Q theo W, P tuần tự, P verify theo chiều dài và số nhánh, lookup/build/update, đồng bộ và chuyển thiết bị. Chia theo độ dài context và đo phần thực sự nằm trên đường thời gian chính khi có chạy chồng lấp.
2. Dùng số lượt từ replay và chi phí GB10 dự đoán dấu và biên độ lợi của từng cặp. Ở cùng đường cố định, lợi khi thời gian Q tiết kiệm vượt chi phí tăng thêm. Khi adaptive, tính cả biến động số vòng P, độ dài verify và nhánh. Ghi lại trường hợp mô hình dự báo sai.
3. Tối thiểu dùng Llama toán và Qwen code, batch 1. So P greedy có KV cache, vanilla SD, baseline không huấn luyện mạnh theo dev, W32 bỏ kho, W32 đủ nguồn, W64, chính sách B2 nếu qua ngưỡng. Với Llama thêm EAGLE-3 tuned trên dev GB10. Đo batch 4 nếu mọi phương pháp so sánh chạy đúng. Nếu thiếu thời gian, ưu tiên hai cặp W32 với/không kho và W32 với baseline mạnh trên cả hai workload.
4. Dùng cùng backend tối ưu khi làm được. Nếu khác backend, công bố riêng, đo AR tham chiếu của mỗi backend và ghi rõ tỉ số speedup chuẩn hóa. So tốc độ trực tiếp trong cùng phiên khi cấu hình tương thích. Thống nhất chat template, EOS, max_new_tokens, cache và cách tính prefill. Đếm cả token vượt cap và thời gian tính chúng.
5. Báo ms/token, token/s, p50/p95 theo request, peak memory, thời gian xây corpus, số request tới hòa vốn. Báo riêng latency batch 1 và throughput batch 4. Nếu hiệu ứng mất ở GB10, kiểm tra xem mô hình chi phí có dự báo đúng và công bố vùng áp dụng.

### B5. Phương án dự phòng nếu cần tập trung vào lịch sử dài hơn

Dùng [MT-Bench-101](https://arxiv.org/abs/2402.14762) hoặc một tập nhiều lượt có giấy phép phù hợp. Kiểm tra ngôn ngữ và chat template với model đang dùng. Chọn theo hội thoại, tách nhóm tác vụ trước khi chạy. Đề xuất 20 hội thoại dev và 100 hội thoại test có ít nhất hai lượt nếu đủ, tăng theo phương sai pilot. Giữ nguyên lịch sử tham chiếu hoặc lịch sử do P tạo trước cho mọi arm khi đo từng lượt. Nếu chạy đối thoại tự sinh toàn phiên, báo riêng vì chênh lệch ở lượt đầu làm thay đổi prompt sau.

**Dự đoán có thể bác bỏ.** Sau khi tính đến lịch sử có sẵn trong prompt, index riêng của phiên mang lại ít lợi ở lượt đầu, có thể giúp ở các lượt sửa, viết lại hoặc tham chiếu thông tin cũ. Corpus ngoài miền có thể tăng K và E nhanh hơn mức giảm U. Kiểm thử tác động ở nhóm khác ngoài toán, lập trình và ở các vị trí khác nhau trong phiên.

- Cùng prompt và cùng ngân sách, dùng thiết kế 2×2 bật/tắt index lượt trước trong cùng phiên và bật/tắt kho ngoài. Chỉ thay nguồn truy xuất của Q. Bảo đảm phần lịch sử đã được index từ prompt không bị đếm hai lần. Nếu lịch sử trước đã nằm toàn bộ trong index, tắt riêng phần đó hoặc so với đối chứng nhân đôi trọng số trên cùng token. Không xóa context của P để tạo đối chứng.
- Dùng nguồn ngoài chỉ từ dev/train tách biệt. Với chi phí cho phép, thêm arm kho lệch miền cùng số token và arm đảo phiên làm placebo trên dữ liệu benchmark công khai. Tắt chia sẻ giữa các phiên test trong thí nghiệm chính.
- Báo hiệu ứng nguồn theo lượt, tỷ lệ U/K/E trên 100 token nội bộ ở H cố định, chi phí cập nhật, ms/token và latency toàn lượt ở adaptive. Bootstrap theo hội thoại. Nếu hiệu ứng gần 0, phân biệt dư thừa với prompt, thiếu độ phủ và cạnh tranh. Báo cả kết quả âm.

## C. Giao thức chung và thứ tự sử dụng tài nguyên

| Ưu tiên | Việc | Quyết định tiếp theo |
|---|---|---|
| 1 · CPU | Hoàn thiện hình R/U/K/E, chú thích A1 | Phân biệt số đo trực tiếp và replay |
| 2 · Chuẩn bị | Khóa giả thuyết Spec-Bench, xây script GB10 | Lưu cấu hình và tiêu chí trước khi chạy |
| 3 · GPU hiện có | MT-Bench và summarization, thử 10 mẫu/nhóm để dự toán trước | Giữ đủ arm đối chứng, sau đó mới mở thêm nhóm |
| 4 · GB10 | Microbenchmark, lưu dự đoán, đo E2E cùng phiên | Viết phạm vi áp dụng, cân nhắc batch 4 |
| 5 · Manuscript | Viết song song từ đầu, kết thúc bằng bảng giả thuyết, dự đoán và kết quả | Chọn một đóng góp chính. Đưa nhánh phụ vào appendix. |

- Chọn trước một so sánh chính. Sau pilot dùng phương sai chênh lệch theo cặp để lập cỡ mẫu cho hiệu ứng tối thiểu mong muốn. 150–200 prompt mới mỗi thiết lập là điểm khởi đầu dự toán, không mặc định đủ power. Tính GPU-giờ từ tổng thời gian thực trên 10–20 prompt đại diện nhân theo quy mô từng arm và số lần lặp, cộng chi phí warm-up, khởi tạo và checkpoint.
- Dùng thứ tự Williams cân bằng cả vị trí và arm đứng trước, warm-up cố định, ít nhất 3 lần lặp theo phiên cho chênh lệch nhỏ nếu có thể. Ghi device, dtype, backend, revision, clock và thời điểm đo. Ghép cặp theo prompt. Với bộ nhớ cập nhật liên tiếp, chạy lại vài thứ tự độc lập, bootstrap theo block liên tiếp hoặc phiên để phản ánh phụ thuộc. Dùng tỷ số của tổng thời gian trên tổng token, không lấy trung bình tỷ số từng câu. Báo CI 95%, công khai mọi phép thử phụ và hiệu chỉnh khi kiểm định nhiều giả thuyết đồng cấp.
- Đối chiếu ba khái niệm riêng gồm nháp giữa hai arm, output giữa arm, output với P tuần tự. Với EAGLE-3 tuned hiện có, 110/160 khớp toàn chuỗi và 146/160 khớp sau cắt 256. Khi chạy lại, dùng cùng tiêu chí dừng. Kiểm tra các trường hợp lệch còn thiếu trong audit FP32 trước khi khẳng định đã bao phủ tất cả.
- Cách ghi P69 là “mức cải thiện tốt nhất trong tập phương án chọn tài liệu đã thử”. Tìm kiếm tham lam trên pool giới hạn chưa cho cận trên toàn cục. Giữ P71 là giải thích sau khi quan sát nháp. Bổ sung bảng đính chính sổ dự đoán còn nhiều mốc cũ và chỉ ra dữ liệu từng được dùng phát triển.

## D. Gói kết quả đáng để đề xuất 5/6

Ưu tiên kiểm chứng một dự đoán có thể bác bỏ về giá trị của từng nguồn bộ nhớ trên tác vụ mới, kèm mô hình chi phí dự đoán được mức hòa vốn trên phần cứng khác. Phát hành script tái lập, trace mẫu được phép chia sẻ và cấu hình. Không dựa vào một nhánh thuật toán chưa đo để dự báo điểm.

Nếu chỉ đạt thêm GB10 và một workload mới nhưng chưa chứng minh giá trị khoa học vượt ra ngoài cấu hình đã chạy, mình vẫn nghiêng 4/6. Không nên trì hoãn bản thảo để thử thêm nhiều biến thể chưa có bằng chứng về dư địa.
