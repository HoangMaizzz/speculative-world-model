# Review GB10 ngày 21/12 — Bộ nhớ cho drafter W32

W32 đạt 15,26 ms/token trên Qwen toán, nhanh gấp 5,028× AR và 1,645× chuỗi dùng kho tĩnh. Khi giữ nguyên cây và luật dừng, chỉ bật kho ngoài đem lại 1,071×. Kết quả trên GB10 củng cố khả năng chuyển thiết kế sang phần cứng khác. Phát hiện mới đáng nêu là bộ điều khiển thích nghi thay đổi cách phân bổ lượt Q và P khi chi phí tương đối giữa chúng thay đổi.

## 1. Kiểm tra giao thức

Đọc gb10_e2e_results.zip, đối chiếu với gb10_update.zip, tài liệu docs/MEMORY_E2E_PREDICTIONS.vi.md, các phiên T4 đóng gói và 3 tập hiệu chỉnh. Dự báo trong hai gói trùng từng byte, SHA-256 bắt đầu bằng ddb9b74e. Manifest của Qwen và Llama ghi revision 5db5d0c, NVIDIA GB10, FP16, torch 2.9.1+cu130, giới hạn 256 token. Các phiên đủ 200 ID toán. Kiểm tra ID xác nhận 20 câu hiệu chỉnh là 20 câu đầu ở cả ba tập.

Thời gian mỗi token bằng tổng wall_ms chia tổng token của từng cấu hình. Khoảng tin cậy 95% dùng bootstrap ghép cặp theo ID, 10.000 lần, seed 43. Với EAGLE-3, R là tốc độ W32 so với AR riêng chia tốc độ EAGLE-3 so với AR riêng trên cùng ID. Khoảng tin cậy phản ánh biến thiên giữa các câu trong phiên đo. Cần lặp phiên để đo biến thiên giữa các lần chạy.

Monitor ghi nhận tiến trình GPU khác ở 2/628 mẫu Qwen, 0/162 mẫu Llama, 0/170 mẫu EAGLE-3 và 0/208 mẫu tinh chỉnh. Tất cả dưới ngưỡng loại 10%. Log Qwen và Llama ghi nhiều lần khởi chạy, có khoảng trống theo dõi. Số liệu tổng hợp dùng mỗi cặp ID và cấu hình đúng một lần. Các lần khởi chạy lại chưa tạo thành các lần lặp độc lập.

## 2. Chấm tám dự đoán

| Mã | Tiêu chí | Kết quả | Đánh giá |
|---|---|---|---|
| P43 | Mọi cấu hình có drafter lệch tối đa 3% về lượt Q và P/token so với T4 | P/token của fixed2_stop giảm 5,95%, bản đủ nguồn giảm 5,24%, bản rank giảm 5,31% | Trượt |
| P44 | Tỷ trọng thời gian nháp của fixed2_stop dưới 60% | 53,16%, hiệu chỉnh 54,79% | Đạt |
| P45 | Lợi kho ≥ 1,03× và sai tối đa 2 điểm | 180 câu đạt 1,0683× [1,0586 đến 1,0785], dự báo 1,0663×, lệch 0,20 điểm | Đạt |
| P46 | Mọi hệ số so AR sai tối đa 10% | 180 câu, sai số lớn nhất 5,44% ở HF Assisted. W32 dự báo 4,983×, đo 5,015× | Đạt |
| P47 | W32 đầy đủ so với chuỗi tĩnh ≥ 1,30× | 1,645× [1,613 đến 1,678] trên 200 câu | Đạt |
| P55 | EAGLE-3 lệch tối đa 3% về token/vòng, giữ cơ chế gọi head | 5,326 so với 5,316 trên T4, lệch 0,20%. Cả hai có số lượt head bằng số vòng cộng một ở 200/200 câu | Đạt |
| P56 | Sai số từng hệ số và R tối đa 8% | 180 câu, W32 4,290×, EAGLE-3 3,069×, R 1,398. Dự báo 4,173×, 3,036× và 1,374. Sai số lớn nhất 2,74% | Đạt |
| P57 | R trong [1,10 đến 1,40], dự kiến thu hẹp so với T4 | 200 câu, R = 1,3999888 [1,351 đến 1,451], T4 = 1,273 | Sát biên, hướng dự đoán sai |

P57 có hai cách đọc trong tài liệu. Theo điểm ước lượng, R nằm trong khoảng với khoảng cách tới mép trên chỉ 0,0000112. Theo yêu cầu toàn bộ khoảng tin cậy nằm trong khoảng, kết quả vượt mép trên. Khoảng tin cậy vẫn giao với miền dự đoán. Báo cáo 6 đạt rõ, 1 trượt, 1 sát biên. Nếu dùng tiêu chí điểm trong README thì 7/8 đạt, sổ trước đó 65/75 thành 72/83. Nêu riêng kết quả khoảng cách tăng từ 1,273 lên 1,400.

## 3. Bảng Qwen toán

Hai cột cuối dùng 180 câu sau khi loại hiệu chỉnh. Sai số tương đối tính bằng trị tuyệt đối của dự báo chia số đo trừ một.

| Cấu hình | ms/token 200 | So AR 200 | Dự báo | So AR 180 |
|---|---:|---:|---:|---:|
| Target AR | 76,706 | 1,000 | 1,000 | 1,000 |
| REST | 52,429 | 1,463 | 1,448 | 1,465 |
| HF Prompt Lookup | 44,202 | 1,735 | 1,771 | 1,732 |
| SuffixDecoding | 37,601 | 2,040 | 2,028 | 2,045 |
| HF Assisted | 30,647 | 2,503 | 2,630 | 2,494 |
| Token Recycling | 26,297 | 2,917 | 2,908 | 2,917 |
| Chuỗi với kho tĩnh | 25,098 | 3,056 | 3,077 | 3,039 |
| Ouroboros 4 history | 24,945 | 3,075 | 3,116 | 3,066 |
| fixed2_stop | 16,344 | 4,693 | 4,670 | 4,694 |
| **fixed2_stop+mem_all** | **15,255** | **5,028** | **4,983** | **5,015** |
| fixed2_rank+mem_all | 15,088 | 5,084 | 5,053 | 5,084 |

Trên 200 câu, sai số dự báo tối đa 5,08%. W32 chính nhanh gấp 5,028× [4,933 đến 5,122] AR, 1,635× [1,615 đến 1,656] Ouroboros và 1,724× [1,695 đến 1,752] Token Recycling. Biến thể rank nhanh thêm khoảng 1,11% so với cấu hình chính. Dùng fixed2_stop+mem_all cho các giả thuyết đã đăng ký.

### Lợi ích riêng của bộ nhớ

Trên Qwen, bật kho giảm Q/token từ 0,3938 xuống 0,3487 (11,45%). Phần nháp giảm từ 8,688 xuống 7,744 ms/token, chiếm khoảng 87% trong 1,089 ms/token tiết kiệm. Tổng thời gian giảm 6,66%, tương đương 1,071× [1,062 đến 1,082]. Trên Llama, lợi kho là 1,042× [1,033 đến 1,051]. Phép so với chuỗi tĩnh thay đổi đồng thời cấu trúc cây, nguồn, nhánh phụ và luật dừng. Muốn suy ra hiệu ứng riêng của cây trên GB10 cần lưới 2×2 cùng độ dài nháp như T4.

### Vì sao P43 trượt mà P46 vẫn đạt?

Với W32 đủ nguồn, Q/token tăng từ 0,3385 lên 0,3487, P/token giảm từ 0,10125 xuống 0,09594. Mỗi vòng dùng 3,63 lượt Q trên GB10 so với 3,34 trên T4. Ngay trên 186 câu W32 có đầu ra giống hệt giữa hai máy, Q/token tăng 2,83% và P/token giảm 5,47%. Chuỗi tĩnh và Ouroboros 4 lệch dưới 0,5% ở cả hai đại lượng trên 200 câu.

Giữ chi phí GB10 ở mức 22,21 ms/lượt Q và 73,19 ms/lượt P, thay đổi số lượt của W32 làm phần Q tăng khoảng 0,23 ms/token, phần P giảm khoảng 0,39 ms/token. Hai biến động bù nhau một phần. Điều này phù hợp với luật dừng dùng thời gian thực. Cần đóng băng chi phí đầu vào của bộ điều khiển để xác định quan hệ nhân quả.

Tốc độ tương đối tăng từ 2,89× lên 5,03× nhờ cả hai vế. W32 giảm từ 21,88 xuống 15,26 ms/token, còn AR tăng từ 63,20 lên 76,71 ms/token. Hai môi trường khác cả phần cứng, cách đặt mô hình và runtime.

## 4. Llama toán và EAGLE-3

| Mẫu | W32 / AR riêng theo tốc độ | EAGLE-3 / AR riêng | R và khoảng tin cậy 95% |
|---|---:|---:|---:|
| Cây mặc định, 180 câu kiểm tra dự báo | 4,290× | 3,069× | 1,398 [1,346 đến 1,451] |
| Cây mặc định, 200 câu | 4,284× | 3,060× | 1,400 [1,351 đến 1,451] |
| Cây tinh chỉnh, 160 câu giữ lại | 4,282× | 3,193× | 1,341 [1,298 đến 1,386] |
| GSM8K, 80 câu giữ lại | 4,110× | 3,540× | 1,161 [1,135 đến 1,188] |
| MATH-500, 80 câu giữ lại | 4,428× | 2,963× | 1,495 [1,434 đến 1,560] |

Quét 7 cây trên 40 câu chọn T16-D4-K6. Trên 160 câu còn lại, W32 đạt 17,114 ms/token, EAGLE-3 tinh chỉnh 23,292 ms/token. Tỷ số thời gian thô là 1,361×. Hai phiên có AR lần lượt 73,286 và 74,375 ms/token nên ưu tiên báo cáo R. Trên toàn bộ 200 câu, sai số lớn nhất của P56 khoảng 2,59%.

Phát hiện bổ sung cần cập nhật trong bài là EAGLE-3 gắn bộ nhớ đạt 1,018× [1,009 đến 1,028] so với mặc định trên GB10, trong khi T4 đạt 0,980×. Lợi ích nhỏ đổi dấu giữa hai môi trường. Phát biểu về nơi đặt bộ nhớ nên gắn với chi phí triển khai và phần cứng.

## 5. Độ khớp và mức độ kết luận

W32 khớp AR 185/200 câu Qwen và 175/200 câu Llama. Chênh lệch hai logit cao nhất tại điểm lệch đầu tiên tối đa 0,03125. Đây là dấu hiệu gần hòa trong FP16. Kiểm tra FP32 trước đây trên Spec-Bench dùng bộ câu khác. EAGLE-3 mặc định khớp naive 130/200 và cây tinh chỉnh khớp 109/160 trên mẫu kiểm tra.

Kiểm tra độ nhạy sau khi lọc các câu mà cả hai cấu hình đều khớp AR cho lợi kho 1,073× trên Qwen (183 câu), 1,050× trên Llama (166 câu), và lợi W32 so với chuỗi tĩnh 1,648× trên Qwen (178 câu). Lọc theo kết quả có thể gây thiên lệch chọn mẫu nên giữ kết quả toàn bộ làm bảng chính.

**Đánh giá nghiên cứu.** GB10 củng cố C3 và khả năng dự báo tác động của kho bằng chi phí đo trên phần cứng mới. C1 áp dụng ở tiền tố và độ dài nháp cố định. P43 giới hạn khả năng suy rộng số lượt gọi sang adaptive. Bằng chứng trực tiếp cho cơ chế cạnh tranh và độ phủ của C2 vẫn chủ yếu đến từ replay và T4. Hai phép kiểm tiếp theo đáng ưu tiên là cố định luật dừng để kiểm tra P43 và lặp lưới chuỗi/cây × kho tĩnh/đủ nguồn trên GB10.
