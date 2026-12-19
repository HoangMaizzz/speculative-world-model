# Đánh giá hai nhóm Spec-Bench sau lần chạy ngày 19/12

Hai file đầu vào là [checkpoint](../../../specbench_checkpoint.zip) và [bảng tổng hợp Kaggle](../../../summary.json). Chúng là hai lớp dữ liệu của cùng lần chạy. ZIP có 240 lượt đo đủ tám cấu hình, gồm 160 lượt từ 80 hội thoại MT-Bench và 80 lượt tóm tắt. Có đủ 60 lượt GPU kiểm chéo F01. Manifest ghi Qwen2.5-7B/1.5B-Instruct, 2×Tesla T4, FP16, attention backend SDPA và giới hạn 256 token sinh mỗi lượt. Kiểm tra CRC ZIP qua. Audit của runner giữ đủ 3.000 output train toán.

Chạy lại replay CPU từ ZIP với cùng bundle và lịch. F11 khớp số gói GPU ở cả **10.099 vòng**. Bảng tổng hợp tự tính lại trùng kết quả Kaggle đến sai số số học, chênh tuyệt đối lớn nhất khoảng 8,9 × 10⁻¹⁶. Xem [tổng hợp tính lại](summary.json), [CSV 240 lượt](measurements_filled.csv) và [chi tiết replay](replay_detail.json).

## Kết quả xác nhận và dự đoán phụ

| Dự đoán | Kết quả | Đối chiếu mốc đã đặt |
|---|---|---|
| SB1 · Index prompt giúp tóm tắt nhiều hơn MT-Bench | Giảm 25,82% lượt Q trên tóm tắt, 7,74% trên MT. Chênh **18,08 đpt**, KTC 95% **[15,52; 20,51]**. | Qua mốc chính 5 đpt và mốc mạnh 8 đpt. |
| SB2 · Truy xuất lượt trước giúp MT lượt 2 | Giảm **12,20%** lượt Q so với tắt riêng index nội dung lượt 1 [9,19; 15,75]. | Qua mốc 3%. |
| SB3 · Prompt làm giảm lợi biên của kho toán trên tóm tắt | Kho giảm lượt Q **4,71% khi tắt index prompt** và **1,52% khi bật**, chênh 3,19 đpt [2,80; 3,58]. Tương tác theo mẫu số chung 1,98 gói trên 100 token nháp. | Qua mốc 2 đpt, kiểm tra mẫu số chung cùng dấu. |
| SB4 · Index prompt giúp giảm thời gian thực | Giảm ms/token **19,24%** [17,73; 20,88] trên tóm tắt và **8,08%** [6,26; 10,02] trên MT. Chênh **11,16 đpt** [8,72; 13,63]. | Qua mốc 3% trên tóm tắt. |
| SB5 · Thắng AR và baseline training-free trong cả hai nhóm | So với AR đạt **1,79×** MT và **1,72×** tóm tắt. So với baseline mạnh nhất đạt khoảng **1,21×** ở cả hai. | Qua mốc 1,5× và 1,05×. KTC từng so sánh đều nằm trên 1×. |
| SB6 · Độ phủ biên có thêm giá trị giải thích | R² ngoài fold từ **0,597 lên 0,961** trên MT và **0,739 lên 0,899** trên tóm tắt. | Qua mốc tăng 0,15. Tóm tắt tăng 0,161, vừa qua mốc cải thiện đã đặt. |

SB1 là kiểm định xác nhận chính. SB2–SB6 qua các tiêu chí phụ trong kế hoạch, với CI riêng lẻ mang tính mô tả. Việc ghi chính thức vào sổ dự đoán cần căn cứ vào bản đã khóa trước khi mở test. SB6 dùng nháp đã sinh, nên chỉ đo khả năng giải thích hồi cứu.

### Độ bền của kết quả

- Loại 20 hội thoại thuộc hai nhóm toán và code. Trên 60 hội thoại còn lại, index prompt bớt 6,25% gói Q. Chênh với tóm tắt là **19,57 đpt** [17,01; 21,89]. A11 vẫn đạt **1,60×** so với AR và **1,13×** [1,096; 1,166] so với Token Recycling.
- Tắt cả kho toán, giữ seed. Lợi riêng của index prompt là **28,22%** lượt Q trên tóm tắt và **8,77%** trên MT, chênh **19,45 đpt** [16,80; 21,99].
- F01 chạy thật trên 40 lượt MT và 20 lượt tóm tắt. Sai lệch tổng gói Q của replay chéo arm là **−0,261%** và **−0,142%**. Lợi index prompt trên chính nhóm kiểm chéo sai lệch 0,24 và 0,11 đpt so với GPU. Số gói khớp đúng từng lượt là 24/40 và 13/20. Nháp khớp đúng ở 22/40 và 13/20.
- Tác động của index prompt trong MT là **2,53%** lượt Q ở lượt 1 và **13,23%** ở lượt 2. SB2 can thiệp ngay trên lượt 2 bằng cách tắt riêng khả năng truy xuất lượt 1 trong Q trong khi giữ cùng context cho P và Q. Phản hồi tham chiếu lượt 1 trong checkpoint khớp cả 80/80 lượt AR đo thật.
- Kiểm tra độ nhạy hậu nghiệm trong khoảng 192–639 token đầu vào, chỉ dùng MT lượt 2. Lợi E2E từ index prompt là **19,98%** trên 33 tài liệu tóm tắt và **12,96%** trên 74 lượt MT, chênh **7,03 đpt** [2,79; 10,92] theo bootstrap từng ID, 5.000 lần, seed 20. Hạn chế về độ dài giảm bớt trong phép so sánh này. Phân bố độ dài và nội dung vẫn khác giữa hai tập. Kết quả chỉ dùng làm phân tích độ nhạy.

### Phân rã khi bật index prompt trên cùng trace

| Nhóm | Gói Q F01 → F11 | Token đúng thiếu ở tập sơ bộ, ΔU | Token đúng bị cắt ở top-6, ΔK | Phần dư so với oracle cùng top-6, ΔE |
|---|---:|---:|---:|---:|
| MT-Bench | 51.369 → 47.395 | −4.595 | +186 | +435 |
| Summarization | 29.093 → 21.582 | −8.930 | +314 | +1.105 |

R giữ nguyên trong từng cặp. Việc thêm prompt giảm mạnh số vị trí vắng ứng viên đúng, riêng trên tóm tắt. Các mức tăng K và E cho thấy một phần độ phủ thêm vào chưa chuyển thành số gói tiết kiệm. E là phần dư kế toán. Phép tách này chưa quy nguyên nhân riêng cho cạnh tranh nguồn.

## Tốc độ và chi phí

| Cấu hình | MT-Bench ms/token | Summarization ms/token |
|---|---:|---:|
| Target AR | 63,47 | 67,82 |
| Token Recycling | 42,69 | 47,62 |
| Prompt Lookup Decoding | 51,96 | 51,25 |
| SuffixDecoding | 50,29 | 52,65 |
| A01 · W32 adaptive tắt index prompt | 38,50 | 48,77 |
| A10 · W32 adaptive giữ prompt, bỏ kho toán | 36,23 | **39,15** |
| A11 · W32 adaptive đủ nguồn | **35,39** | 39,38 |
| F11 · W32 horizon 16 cố định, không nhánh P phụ | 68,66 | 75,80 |

- So với Token Recycling, A11 đạt 1,21× [1,16; 1,26] trên MT và 1,21× [1,18; 1,24] trên tóm tắt. So với PLD trên tóm tắt, A11 đạt **1,30×** [1,28; 1,33]. A11 nhanh hơn Token Recycling theo ms/token trên 137/160 lượt MT và 79/80 lượt tóm tắt.
- P50/P95 request của A11 là 7,89/12,11 giây trên MT và 7,24/10,99 giây trên tóm tắt. Token Recycling lần lượt là 9,95/12,60 và 9,22/12,92 giây. Lợi ở P95 MT nhỏ hơn mức giảm ms/token chung.
- Trên tập mà A11, TR, PLD và SD đều khớp AR, có 117 lượt MT và 53 lượt tóm tắt. A11 vẫn đạt khoảng 1,26× và 1,22× so với TR. Đây là phân tích độ nhạy hậu kiểm và tập con được chọn theo kết quả khớp.
- Trên tóm tắt, từ A01 sang A11, gói Q/token giảm từ 0,692 xuống 0,484. Thời gian draft giảm khoảng 7,32 ms/token, verify giảm khoảng 2,05 ms/token. Dựng index prompt trung bình khoảng 4 ms mỗi request. Chi phí prefill trên tóm tắt lớn hơn MT, song lợi giảm công việc ở Q và P vẫn thể hiện trong E2E.
- Khi đã index prompt, kho toán chỉ giảm ms/token thêm **2,32%** [1,55; 3,17] trên MT. Trên tóm tắt, chênh là **−0,61%** [−1,50; 0,19], CI cắt 0. A10 đứng đầu theo point estimate trên tóm tắt. Chưa đủ bằng chứng kho làm chậm, cũng chưa thấy lợi độ trễ có thể phân biệt với 0.
- F11 chậm hơn AR ở cả hai workload. F11 dùng horizon cố định và không có nhánh P phụ, còn A11 dừng thích nghi và bật nhánh P. So sánh hai arm chỉ đo gói thay đổi chung. Cần một đối chứng cùng cách verify nếu muốn quy mức tăng tốc giữa F11 và A11 riêng cho luật dừng.
- Tổng thời gian của 240 hàng từ `wall_s` là **5 giờ 43 phút**. Pilot dự toán **7 giờ 35 phút** cho phần này và bản thân pilot mất **45 phút 27 giây**. Log hàng không tính đầy đủ thời gian setup, tải model, kiểm chéo và replay, nên không dùng để khẳng định thời lượng cả notebook.

## Correctness và phạm vi

1. A11 khớp AR **140/160** lượt MT và **67/80** lượt tóm tắt, tổng **207/240**. Có 33 ca lệch. Audit FP16 tại token lệch đầu tiên cho thấy cả 33 ca có chênh logit tuyệt đối giữa hai token ≤0,03125. Trong đó 8 ca có gap top-1/top-2 bằng 0. Đây là dấu hiệu near-tie trong FP16. Chưa có đối chiếu FP32 cho 33 ca mới để quy nguyên nhân hoặc dùng claim khớp bit.
2. AR chạm cap **103/160 (64,4%)** trên MT, vượt mốc 25% đặt trong giao thức. Trên tóm tắt là **19/80 (23,8%)**. Trong phép hậu kiểm trên các lượt không chạm cap của AR, A11 vẫn nhanh hơn TR 1,19× trên MT và 1,20× trên tóm tắt. Chạy cap 512 vẫn cần để biết hành vi của các lượt bị cắt. Báo pilot này với cap 256.
3. Đây là hai nhóm Spec-Bench trên một cặp model, với lịch sử hội thoại cố định và cache liên request được reset. Prompt tóm tắt có độ dài trung vị khoảng 689 token, so với 67 ở MT lượt 1 và 333 ở lượt 2. Cùng một can thiệp cho hiệu ứng khác nhau trên hai tập. Phép đo chưa cô lập thể loại khỏi độ dài, mức từ trùng và dữ liệu nguồn.
4. A11 thắng trên phiên T4 này. Kho ngoài là kho toán cố định. Mức giảm lợi biên không tự suy rộng sang một kho cùng miền tóm tắt hoặc chatbot.
5. Các trường `peak_extra_gpu_bytes` đo phần bộ nhớ tăng thêm trong lúc chạy từng cấu hình trên tiến trình đã nạp cả P và Q. So sánh footprint triển khai cần tính riêng weights của Q, kích thước index và bộ nhớ thường trú của từng baseline.

## Hàm ý cho manuscript và mức 5/6

Ưu tiên đưa **SB1 + SB4** vào phần kết quả chính. Chúng cho phép dùng cùng một ablation để liên kết cơ chế với thời gian thực. Trình bày **SB2 + SB3** làm diễn giải về vai trò nguồn theo tác vụ. Báo SB6 là mối liên hệ hồi cứu và ghi cả R² baseline.

> With a fixed drafting horizon, indexing the input reduced drafter calls by 25.8% on summarization and 7.7% on two-turn dialogue, an 18.1 percentage-point difference. In the deployed adaptive configuration, enabling the input index reduced end-to-end milliseconds per token by 19.2% and 8.1%, respectively. The full method was 1.21× faster than the strongest tested training-free baseline in both workloads on dual T4 GPUs.

Đánh giá hiện tại nghiêng về **4/6 vững và có lập luận cho 5/6**. Kết quả làm mạnh phần cơ chế và phạm vi thực nghiệm của bài. Một phiên T4 và một cặp model vẫn là phần reviewer có thể đặt câu hỏi. Khi còn ngân sách, ưu tiên cap 512 và audit FP32 cho ca lệch, sau đó xác nhận hiệu ứng bật/tắt prompt và đối chiếu baseline mạnh trên GB10 hoặc một cặp model khác. Đo cả xác nhận cơ chế lẫn hiệu quả E2E nếu muốn lập luận hai phần cùng chuyển.
