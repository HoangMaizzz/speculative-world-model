# Phản biện và kế hoạch sửa bài về bộ nhớ cho drafter

**Đánh giá ngày 17/12/2026 · 3/6, Weak Reject · Độ tin cậy 4/5**

Mình sẽ tiếp tục hướng này. Kết quả đáng giá nhất là bạn có thể thay đổi chính sách truy xuất trên CPU, dự báo số lượt gọi Q rồi kiểm chứng bằng GPU. Điểm yếu lớn nhất nằm ngay trong phạm vi của phép đo ấy. Một câu trong abstract hiện làm người đọc hiểu rằng replay xác định được kết quả cho mọi cách dừng. Log của chính bạn cho thấy cần thu hẹp câu đó.

Mình xem bản báo cáo như hồ sơ nghiên cứu và lấy C1–C3 ở dòng 143–157 làm phiên bản đang được đề xuất. Điểm trình bày phản ánh khả năng kiểm tra các kết luận trong tài liệu hiện tại. Chưa có bản thảo hoàn chỉnh để đánh giá bố cục hình và bảng cuối cùng.

| Tiêu chí | Điểm | Lý do chính |
|---|---:|---|
| Độ vững khoa học | 2/4 | Tái tạo được phép đếm. Phát biểu về luật dừng và trần chọn tài liệu rộng hơn bằng chứng. |
| Trình bày | 2/4 | Trộn kết quả cũ với mới, lẫn mẫu số và các nghĩa khác nhau của “giống hệt”. |
| Ý nghĩa | 3/4 | Replay có thể giảm chi phí nghiên cứu, tốc độ tăng rõ ở chế độ đã đo. |
| Tính mới | 3/4 | Có đóng góp trong cách quy giá trị từng nguồn về lượt Q và kiểm tra cơ chế. Cây, nhiều nguồn và tăng tốc drafter đã có tiền lệ. |

## 1. Phần mình sẽ đặt ngay trang đầu

**Câu hỏi nên là “Với cùng chuỗi greedy cần sinh, mỗi nguồn bộ nhớ giúp Q tiết kiệm bao nhiêu lượt gọi, và khi nào lựa chọn ứng viên làm mất lợi ích ấy?”**

Mở đầu bằng ba kết quả, theo đúng thứ tự lập luận.

1. Dùng log chưa nạp corpus để dự đoán cấu hình có corpus. Replay cho 22.636 lượt, GPU cho 22.640. Sai tổng 0,018%, đúng số lượt ở 178/200 prompt.
2. Giữ nguyên nguồn, thêm ba đối thủ giả ở mỗi lần tra. Lượt Q tăng 25,51%, độ trễ tăng 16,87%, cả 200 output giống arm sạch. Độ trễ tăng 16,87% tương ứng throughput giảm 14,43%.
3. Trên holdout hỗn hợp, hệ thống đầy đủ đạt 2,653× tốc độ target. Cùng hệ thống chưa nạp corpus đạt 2,433×. Phần corpus thêm 1,090×. Nêu ba con số cạnh nhau giúp người đọc tự tách hiệu quả hệ thống và hiệu quả của dữ liệu nạp sẵn.

**Hình 1 nên dùng thí nghiệm 2×2 Qwen, nháp cố định 16, không bật dừng thích ứng hay hedge.** Ghi mỗi ô bằng ms/token và lượt Q/token. Chiều ngang thay nguồn, chiều dọc thay cách xếp ứng viên.

| Kiểu đề xuất bên trong Q | Kho tĩnh | Đủ nguồn | Lợi của nguồn trực tuyến |
|---|---:|---:|---:|
| Chuỗi | 39,45 · 0,905 | 30,88 · 0,648 | 1,278× |
| Cây W32 | 32,87 · 0,673 | 26,03 · 0,473 | 1,263× |
| Lợi của cây | 1,200× | 1,186× | |

Đường chéo 1,515× gồm hai thay đổi. Khi đã dùng cây, thêm nguồn vẫn tăng tốc 1,263× trên Qwen và 1,283× trên Llama. Mình đánh giá đây là so sánh thuyết phục nhất để bảo vệ đóng góp về bộ nhớ. Trên Qwen, thêm dừng và hedge vào ô 26,03 đưa độ trễ về 21,40 ms/token, tăng tốc thêm 1,217×. Ghi rõ ở bước này số vòng P **tăng** từ 4.477 lên 4.809. Điều này hoàn toàn tương thích với tốc độ tăng khi phần tiết kiệm ở Q lớn hơn. So sánh khác, thêm corpus khi đã bật dừng ở `placement`, mới cho số vòng P giảm từ 5.351 xuống 5.205.

Trên Llama còn thiếu ô chuỗi + đủ nguồn. Có thể nói hai họ model cùng xác nhận chênh lệch hai đầu và lợi của nguồn khi đã dùng cây. Muốn nói cả hai cùng xác nhận đầy đủ 2×2 thì cần thêm ô này.

## 2. C1 cần một mệnh đề và một phản ví dụ

**Mệnh đề nên chứng minh.** Cố định prefix, số token tối đa H, EOS, quy tắc phá hòa và trạng thái KV. Mọi hàng trên cây chỉ được nhìn tổ tiên và có cùng argmax với Q tuần tự tại prefix tương ứng. Nếu cây chứa đúng L token liên tiếp đầu tiên của đường greedy, Q đi theo chúng và cho thêm một token khi chưa gặp EOS hoặc hết ngân sách. Quy nạp qua từng gói cho cùng đường greedy. Muốn đếm lại số gói phải dựng lại được chính sách xếp cây và mọi cập nhật trạng thái từ log.

**Phản ví dụ nên chủ động đưa vào phụ lục.** Luật dừng ngay sau gói đầu. Kho trống cho Q sinh một token. Kho có ba token khớp cho Q sinh bốn. Hai đoạn cùng nằm trên đường greedy, độ dài gửi P khác nhau ngay cả khi số học chính xác. Khi dừng theo chi phí, thời điểm kiểm ngưỡng, lịch sử dự đoán sai và nhánh hedge cũng có thể thay đổi.

Mình viết lại bộ đếm độc lập và chạy cả hai chiều trên `full_eval_results_placement.zip`. Bốn lần tự tái tạo từ log của chính arm khớp 19.511/19.511 vòng. Kết quả đổi arm như sau.

| Cấu hình | Replay | GPU | Prompt đúng tuyệt đối | Tổng sai số tuyệt đối |
|---|---:|---:|---:|---:|
| Cố định, thêm corpus | 22.636 | 22.640 | 178/200 | 68 |
| Cố định, bỏ corpus | 25.823 | 25.819 | 175/200 | 70 |
| Có dừng, thêm corpus | 17.840 | 17.447 | 22/200 | 639 |
| Có dừng, bỏ corpus | 20.699 | 19.860 | 14/200 | 1.001 |

Ở chiều cuối, kết quả lệch +4,22% tổng lượt Q. Đây là phép thử reviewer có thể dùng để bác câu “dự đoán GPU sai tối đa 0,1 điểm”. Con số 0,1 điểm chỉ thuộc hai phép phân rã trên Qwen. Khi bật dừng, replay trên đường cũ dự báo giảm 10,17% lượt Q/token so với 11,97% đo thật. Không có chứng minh rằng replay luôn cho cận dưới. Giới hạn này đã được nhận ra ở dòng 317 và 743–755, nhưng vẫn còn phát biểu cũ ở phần phương pháp và phần replay nhiều miền.

## 3. C2 nên giữ gì, hạ gì

### Độ phủ có sức giải thích, khả năng dự báo sớm còn mở

Mình làm một phép kiểm riêng trên Qwen toán, chỉ xét phần lợi tăng thêm từ 3.000 output train ở nháp cố định. Mỗi prompt là một quan sát. Biến đích là 1 − số lượt Q có corpus / số lượt Q chưa nạp corpus. Độ phủ là tỉ lệ gặp đúng token tiếp theo sau bốn token ngữ cảnh trong kho, thêm một đặc trưng yêu cầu token này đứng đầu theo tần suất. Với Q, tính trên mọi lượt nháp của arm chưa nạp corpus, kể cả đoạn bị từ chối. Với output, tính trên chuỗi P đã chốt.

| Đặc trưng | R² ngoài mẫu trung bình |
|---|---:|
| Jaccard cao nhất với prompt trong kho | 0,095 |
| Chỉ biết thuộc MATH hay GSM8K | 0,191 |
| Độ phủ và độ phủ hạng nhất trên output đã chốt | 0,304 |
| Hai độ phủ trên toàn bộ nháp Q | 0,354 |
| Độ phủ Q + miền + Jaccard | 0,433 |
| Hai độ phủ trên 32 vị trí nháp đầu | 0,037 |

Dùng hồi quy tuyến tính có hệ số chặn, 5 fold phân tầng theo bộ dữ liệu, lặp 20 seed. Đây là kiểm tra bổ sung trên một cấu hình. Khác biến đích, kho, số đặc trưng và mô hình ridge trong báo cáo nên không dùng 0,433 để phủ định 0,68–0,83. Kết quả có hai hàm ý cụ thể.

- Reviewer nên được thấy baseline chỉ biết miền. Mức vượt qua baseline này cho biết thêm được bao nhiêu thông tin ngoài việc biết đề thuộc bộ nào.
- Toàn bộ đường Q là thông tin có sau khi sinh. Nếu muốn dùng trong routing, hãy quan sát 32 hoặc 64 token rồi chỉ chấm lợi **phần còn lại**. Nếu bài chỉ giải thích cơ chế, không cần hứa dự báo trước request.

Để bảo vệ 0,68–0,83, công bố bảng đặc trưng, biến đích, cách chia fold và script. Mọi phiên bản cùng một prompt phải nằm chung fold. Tách thêm theo khối thời gian nếu kho tiếp tục học từ request trước. Mình chưa tìm thấy đủ các file kết quả CPU mới như `review2_tests.json`, `batch1_results.json`, `batch2_results.json` và `utility_tree_results.json` trong phần kết quả đã kiểm để xác minh trực tiếp phân tích gốc.

### Đừng gọi 3,5% là trần chọn tài liệu

Ở dòng 266–277, cách chọn tài liệu biết trước output P rồi lấy top-K theo mức trùng 5-gram. Hai tài liệu cùng trùng một đoạn phổ biến có thể đẩy ra ngoài một tài liệu ít trùng nhưng chứa đúng phần Q nháp sai. Ngay cả khi biết trước toàn bộ output P, phép chọn đó vẫn có thể bỏ lỡ tập tối ưu cho số lượt Q. Trong khi đó oracle xếp token biết token Q cần ở từng nút.

**Phép thử CPU đáng làm nhất** là lấy một tập con prompt, tạo 10 tài liệu ứng viên mỗi prompt, chọn 3, duyệt đủ 120 tổ hợp. Giữ các nguồn khác, thứ tự request, W32 và chiều dài nháp cố định. Đặt cạnh nhau lựa chọn ngẫu nhiên, Jaccard, trùng output P, trùng nháp Q và tập giảm lượt Q nhiều nhất. Chấm cùng mục tiêu, cùng baseline. Đây là tối ưu trong tập 10 ứng viên, vẫn không phải trần toàn kho. Nếu không kịp, đổi kết luận thành “xếp hạng token còn dư địa lớn hơn các chiến lược chọn tài liệu đã thử”.

### Giá trị nguồn phải gắn với mẫu số

- Shapley trả lời phần đóng góp trung bình khi thêm nguồn qua các thứ tự khác nhau. Bỏ một nguồn khỏi hệ đầy đủ trả lời thiệt hại khi tất cả nguồn kia còn đó. Hiệu quả trên mỗi token lưu lại trả lời câu hỏi về dung lượng.
- Trên Qwen, output chéo request có thể nhận 8,6% Shapley nhưng bỏ đi chỉ tăng 0,07% lượt gọi vì corpus đã thay được phần lớn giá trị. Đây là minh họa hay cho tính thay thế giữa nguồn.
- Bỏ hậu tố trong cấu hình đã có kho được báo cáo làm tăng 12,8% / 6,4% / 2,7% lượt Q trên Qwen toán, Llama toán và code. Vì thế giữ tuyên bố hậu tố có ích trên mỗi token lưu, bỏ câu hậu tố luôn đứng đầu tổng giá trị. Công bố đủ 16 tổ hợp và quy ước tính token trùng.
- Lượt Q của đối thủ giả trên GPU tăng 25,51% trong khi replay nêu +21,1%. P36 vẫn đạt khoảng dự báo. Nên giải thích độ lệch, đo độ phủ trước khi cắt ứng viên và sau khi cắt, thêm đối chứng chèn cùng số ứng viên với trọng số gần 0 để tách chi phí xử lý.

## 4. C3 cần tách rõ tốc độ và độ khớp

| Phép so sánh | Tăng tốc | Khoảng 95% tính lại |
|---|---:|---:|
| W32 so với vanilla SD, Main | 1,868× | 1,847–1,888 |
| Cây đủ nguồn so với chuỗi tĩnh, Qwen | 1,515× | 1,499–1,532 |
| Cây đủ nguồn so với chuỗi tĩnh, Llama | 1,479× | 1,463–1,496 |
| Đầy đủ so với P, holdout 300 | 2,653× | 2,608–2,698 |
| Phần tăng thêm do nạp corpus, holdout | 1,090× | 1,082–1,099 |
| Đầy đủ so với P, tối đa 512 token | 3,115× | 3,040–3,191 |
| Tỉ số hai hệ số tăng tốc W32 đầy đủ và EAGLE-3 | 1,273× | 1,236–1,313 |

Mình lấy tổng wall time chia tổng token của từng arm, sau đó lấy độ trễ baseline chia độ trễ phương pháp. Khoảng percentile từ 10.000 lần bootstrap ghép cặp theo prompt, phân tầng theo dataset. Các khoảng này có điều kiện trên log và thứ tự đã chạy. Chúng không bao hàm biến thiên giữa các phiên GPU hay giữa các lịch sử bộ nhớ khác nhau.

**Độ khớp.** Đừng viết “output khớp 200/200” mà bỏ tên đối chứng. Hai arm gốc và nhiễu khớp nhau 200/200, nháp khớp 175/200, mỗi arm khớp P 181/200. Trên holdout, hệ đầy đủ khớp P 273/300. Chỉ xét 273 câu này vẫn nhanh 2,667×, nên khác biệt output khó giải thích toàn bộ mức tăng tốc. Đây là kiểm tra độ nhạy sau khi chọn mẫu. Mọi kết luận chính vẫn phải dùng đủ 300 câu.

**Một trường hợp cần mở log** là `mbpp:70`, vị trí 30, top-1 và top-2 của P cách 0,0625. Số này vượt 0,03125 ở phân tích chín suite cũ. Vẫn có thể do làm tròn, cần xem logit gốc để quy ra số bước FP16. Hãy kiểm lại cùng prefix, cùng KV và position, có và không cây, ở độ chính xác cao hơn. Không suy ra lỗi mask chỉ từ chênh lệch này. Cũng đừng dùng audit 2/4.800 vị trí của Q như tỉ lệ sai của P.

**Độ dài.** 235/300 output holdout đầy đủ chạm trần 256. Cả 100 prompt ở thí nghiệm 512 đều có trong Main, 20 câu còn chạm trần. Tên bảng nên dùng “tối đa 512 token”. Nếu muốn claim cải thiện thời gian giải xong bài, hãy đo đến EOS và chấm chất lượng cuối trên một tập nhỏ.

**Baseline.** [Staged SD gốc](https://arxiv.org/pdf/2308.04623) dùng cây và tầng trigram Katz. Gọi arm hiện tại là “static retrieval chain” và mô tả cảm hứng từ Staged SD. [SSSD](https://aclanthology.org/2026.acl-long.1530.pdf) đã đo đóng góp các nguồn và thời gian truy xuất. [Hierarchy Drafting](https://aclanthology.org/2025.naacl-findings.216.pdf) đã phân cấp nguồn theo tính cục bộ thời gian. Đóng góp riêng cần chỉ rõ là lượng hóa lượt Q tiết kiệm trên đường nháp có kiểm soát. Với [Ouroboros](https://arxiv.org/abs/2402.13720), báo mức chênh chi phí Q của hai implementation. Chỉ từ chênh đó chưa cô lập được bao nhiêu ms do riêng lookahead.

**EAGLE-3.** Tỉ số chuẩn hóa là 1,273×, tỉ số độ trễ trực tiếp là 1,304×, hai hệ dùng target riêng. Tách miền cho 1,458× ở MATH nhưng 1,063× ở GSM8K. Log EAGLE-3 có 72/200 lần sinh vượt 256 token. Giữ nguyên thời gian và chỉ đếm token hữu ích tới EOS hoặc 256 cho tỉ số chuẩn hóa 1,280×. Hướng kết luận đứng vững. Cần đồng nhất điểm dừng khi đo lại và chọn ngân sách nút trên dev. Thử thêm nhánh vào verifier chỉ kết luận về nhánh đó.

## 5. Lịch sửa theo giá trị khoa học

| Ưu tiên | Việc cụ thể | Điều kiện để giữ claim |
|---|---|---|
| P0 · Viết và log cũ | Mệnh đề, phản ví dụ, bảng replay hai chiều, ba loại độ khớp. Chốt một phiên bản số liệu. | Người đọc biết chính xác cái gì bất biến và cái gì thay đổi. |
| P0 · CPU | Công bố dữ liệu hồi quy và 16 tổ hợp nguồn. Chạy so sánh chọn tài liệu cùng mục tiêu hoặc hạ tuyên bố về trần. | Tái tính được C2 từ đầu và tránh dùng thông tin tương lai trong một dự báo online. |
| P0 · Kiểm tra đúng đắn | Kiểm lại các prefix lệch ở độ chính xác cao, ưu tiên holdout và các ca hedge, EOS, rollback. | Giữ bảo đảm ở mức thuật toán. Muốn cam kết bitwise cần cơ chế thực thi và chi phí đi kèm. |
| P1 · GPU | Bỏ từng nguồn, đối thủ giả trọng số gần 0, ô Llama còn thiếu. Chạy vài thứ tự request độc lập, reset trạng thái mỗi lần. | Phân biệt hiệu quả thực tế của nguồn với kết quả replay và sai lệch thứ tự. |
| P1 · Runtime | Cùng một cặp model trên runtime tối ưu, batch 1 và thêm một batch lớn hơn. Đo thời gian CPU, chi phí dựng kho và RAM. | Xác định khi nào giảm lượt Q còn chuyển thành giảm wall time. |
| P2 | Ranker tự hiệu chỉnh, W64, thêm miền. | Chỉ đưa vào phương pháp chính khi lợi ròng lặp lại trên dữ liệu mới. |

Nếu chỉ có một phiên GPU, mình ưu tiên kiểm các ca lệch trên cặp chính và chạy bộ arm nhỏ có đối chứng trên runtime tối ưu. Nếu chỉ còn CPU, vẫn có thể cải thiện rất nhiều bằng cách hoàn thành hai hàng P0 đầu tiên. Mình sẽ cân nhắc nâng đánh giá khi C1 có phạm vi rõ, C2 tái lập được và phần so sánh dùng đúng đối chứng. Không cần thêm một kiến trúc mới để xử lý ba vấn đề này.

### Những chỉnh sửa nhỏ nên làm trước khi gửi người ngoài

- Chuẩn hóa speedup = ms/token của baseline chia ms/token của phương pháp. Nạp corpus cho Ouroboros là 0,995×. Hai cụm so với toàn kho trên holdout là 1,003×. Hai kết quả đều gần hòa. Chia ngẫu nhiên tăng 2,8% lượt Q **so với hai cụm**. Không suy ra giảm một nửa RAM thường trú khi cả hai index cùng nằm trong RAM.
- `w32_backoff` sử dụng nhiều nguồn đã có trong pipeline. Đừng ghi 1,87× là tác dụng riêng của lịch sử câu. Trên Main, cộng `q_fill_calls` vào `draft_forwards` mới ra khoảng 1,49 và 0,58 lượt/token.
- Kết quả `eagle_ref` theo tỉ số tổng là khoảng 3,29× có corpus và 3,12× khi chưa nạp. Không gộp 3,12× trên Llama hoặc trên bộ 512 vào một khoảng tốc độ chung của holdout.
- Abstract còn 38/42, đoạn cũ 22/25, [sổ dự đoán](https://github.com/HoangMaizzz/speculative-world-model/blob/claude/memory-scaling/docs/MEMORY_E2E_PREDICTIONS.vi.md) ghi 42/47. P54 đạt theo tiêu chí khoảng tin cậy giao nhau dù ước lượng điểm 0,9795×. Đưa sổ này vào phụ lục, ghi cả dự đoán rút và đang chờ. Ưu tiên sai số và khoảng ước lượng ngay trong thân bài.
- Dùng “không fine-tune drafter” cho chính xác vì có cập nhật hazard online. Hạ tuyên bố tối ưu về mức gần ngưỡng tốt nhất đã quét. Phần mô tả soft backoff cần ghi có trộn cả khóa ngắn hơn khi khóa dài đã khớp, top 8 theo index rồi tối đa 6 con sau gộp theo [mã chính sách](https://github.com/HoangMaizzz/speculative-world-model/blob/aafc8513/scripts/retrieval_tree_policy.py).
- Không đưa log người dùng thật vào kho dùng chung nếu chưa có cơ chế cho phép sử dụng, phân tách, xóa và giới hạn thời gian lưu. Phần này là giới hạn triển khai, không có bằng chứng về vi phạm trong các benchmark đã xem.

## 6. Tài liệu kèm theo

- [Mock review đầy đủ bằng tiếng Anh](Mock_review_EN.md) có 12 mục, câu hỏi có thể thay đổi điểm, gợi ý tiêu đề và abstract.
- [Tổng theo arm](arms.csv), [tỉ số ghép cặp](paired.csv), [độ khớp](agreement.csv), [replay theo prompt](replay.csv) và [độ phủ](coverage.csv).
- Chạy `python review_2026-12-17/audit.py`, `python review_2026-12-17/check_replay.py` và `python review_2026-12-17/coverage.py` từ thư mục dự án. Hai script phân tích thống kê cần NumPy. Các script đọc ZIP tại chỗ, không chạy model và không nạp pickle. Tên ngắn như `placement` tương ứng với `full_eval_results_placement.zip`. Trong `paired.csv` lấy ms/token bên trái chia bên phải. Các cột `draft_forwards` và `q_fill_calls` được để riêng.
- Mình chưa chạy inference mới, xác minh đầy đủ mọi commit đăng ký, mọi chứng minh, mọi nguồn liên quan hoặc toàn bộ mã KV. Các điểm còn thiếu bằng chứng đã được phân biệt với lỗi xác định được.
