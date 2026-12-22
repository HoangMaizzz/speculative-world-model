# Kiểm chứng CPU cho C1 và C2

**Ngày 17/12/2026 · Kết quả bổ sung cho phản biện trước**

## C1 · Điều kiện để tái hiện chính xác số lượt gọi Q

Gọi Q là drafter, P là target. Với cùng prefix, horizon và quy tắc xử lý EOS, gói cây chỉ có thể đi theo các token greedy của Q. Sau đoạn ứng viên liên tiếp mà Q chấp nhận, gói có thể sinh thêm một token từ Q. Quy nạp theo các gói sẽ cho cùng chuỗi greedy nếu mỗi hàng trên cây có đúng tổ tiên, vị trí, trạng thái cache và argmax của phép sinh tuần tự. Khi dựng lại được trạng thái bộ nhớ từ log, số gói trên đường này là một đại lượng xác định. Luật dừng có thể quan sát trạng thái tại các ranh giới gói khác nhau và chọn horizon khác nhau.

- **Attention hai lớp trên CPU.** 512 lần sinh trên mô hình nhỏ NumPy FP64 khớp từng token với giải mã tuần tự. So sánh 21.130 hàng logit cho sai số tuyệt đối lớn nhất 1,78×10⁻¹⁵. Đổi mask hoặc position như hai lỗi có chủ ý đều bị bắt ở 1.161/1.161 gói có ứng viên. Đây là phép kiểm của quy tắc đóng gói ở mô hình nhỏ.
- **Horizon cố định, log GPU thật.** Trên 100 prompt với cặp Qwen 0.5B→1.5B FP32, đổi từ cấu hình chưa nạp corpus sang cấu hình có corpus cho đúng 12.054 lượt ở cả 100 prompt. Cùng cặp FP16 cho 12.036 so với 12.037, khớp 88/100 prompt, tổng sai số tuyệt đối 23. Với Qwen 1.5B→7B FP16, kết quả là 22.636 so với 22.640, khớp 178/200 và sai số tuyệt đối cộng 68. Tái hiện arm Llama có corpus cho 25.023 lượt, khớp cả 4.776 vòng từ log của chính arm đó.
- **Dừng thích ứng, cùng prefix ở vòng đầu.** Thêm corpus đổi độ dài nháp ngay vòng đầu ở 85/200 prompt. Cả 85 cặp đều có đoạn chung giống hệt nhau. Mẫu này trực tiếp phân biệt tính bất biến của token với tính bất biến của độ dài. Số vòng P đổi từ 5.351 xuống 5.205. Replay giữ đường cũ cho 17.840 lượt Q trong khi GPU cho 17.447, đúng 22/200 prompt. Chiều bỏ corpus trong kiểm tra trước cho 20.699 so với 19.860.

**Cách viết claim.** “Given a fixed greedy path and reconstructible retrieval state, we can count drafter forwards exactly without rerunning the drafter. Cross-arm fixed-horizon replay is accurate in the evaluated FP16 runs. Adaptive stopping changes the trajectory.” Phần FP32 và FP16 cần ghi rõ cặp model, số prompt và loại đối chứng.

## C2 · Cùng nháp Q, thay chính sách bộ nhớ

### Chọn tài liệu và xếp hạng

Mỗi thiết lập lấy 8 prompt mỗi dataset bằng seed cố định, tổng cộng 16 prompt. Trên mỗi prompt, lập 10 tài liệu ứng viên bằng cách lấy luân phiên tài liệu đứng đầu theo Jaccard, 5-gram của output P và 5-gram của đường nháp Q, bỏ những tài liệu đã xuất hiện. Duyệt đủ 120 tập con kích thước 3. Mọi cấu hình dùng W32, chính sách top-6 ở mỗi nút, chung prefix, nháp, output trước đó, seed và hậu tố bị từ chối. Phần code dùng đường nháp quan sát được của cấu hình có dừng và hedge. Số lượt trong thí nghiệm này đến từ replay đã cố định đường nháp và dựng lại W32 đơn giản.

Hai cách cho phép biết toàn bộ đường Q gồm chọn tập tài liệu tối thiểu hóa số lượt Q với chính sách xếp cây gốc, và giữ tập tài liệu cố định rồi chọn đường đúng bằng quy hoạch động. Quy hoạch động chỉ dùng cạnh có sẵn trong top-6 và có thể chọn dừng sớm trong mỗi gói. Oracle được phép tối ưu lại trên từng gói, còn tập tài liệu được chọn một lần mỗi prompt. Do đó kết quả so sánh hai quyết định trên cùng miền thử nghiệm. Kết quả không ước lượng trực tiếp chi phí online hoặc lợi ích tối đa khi chọn tập bất kỳ trong toàn kho 3.000 tài liệu.

| Thiết lập | Chọn tập tối ưu so với Jaccard | Chọn tập tối ưu so với overlap P | Chọn tập tối ưu so với overlap Q | Tối ưu xếp cây, giữ tập tối ưu theo W32 |
|---|---:|---:|---:|---:|
| Qwen toán | 6,64% | 2,26% | 1,97% | 24,05% [21,78–26,39] |
| Llama toán | 5,78% | 2,12% | 1,92% | 22,07% [18,54–25,58] |
| Qwen code | 6,51% | 2,64% | 2,00% | 19,02% [16,68–21,26] |

Mỗi cột báo phần trăm giảm số lượt Q so với cấu hình được nêu ở đầu cột. Khoảng 95% từ bootstrap ghép cặp theo prompt, phân tầng theo dataset trên mẫu 16 prompt mỗi thiết lập. Kết quả thu hẹp phản biện trước về mất cân bằng thông tin. Lợi tối ưu xếp cây vẫn lớn sau khi đã chọn tập tài liệu tốt nhất, trong cùng shortlist và với cùng đường nháp Q. Mức 2–3% phụ thuộc baseline biết trước output. So với Jaccard, dư địa chọn tài liệu lớn hơn, khoảng 6%.

Trên 60 prompt Qwen toán bổ sung và toàn corpus, chính sách gốc mất 6.472 lượt Q. Oracle luôn đi hết đoạn khớp dài nhất và oracle có quyền ngắt gói đều mất 4.488 lượt. Phép kiểm này cho thấy lợi 30,66% ở mẫu đó vẫn giữ nếu buộc oracle đi hết đường khớp của mỗi gói.

### Đối thủ giả

Lấy 80 prompt Qwen toán. Mỗi lượt tra có ứng viên sẽ chèn 3 token tổng hợp không xuất hiện trong log nháp. Dùng cùng số ứng viên chèn cho trọng số 0, một nửa và ngang trọng số lớn nhất tại nút. Trọng số 0 xử lý phép chèn nhưng giữ nguyên các cạnh có thể được chọn. Số lượt Q lần lượt là 8.966 ở arm sạch, 8.966 ở placebo, 10.544 ở mức một nửa và 11.073 ở mức ngang. Đây là tăng 17,60% và 23,50% do sửa bảng điểm và ngân sách cạnh. Không có phép đo độ trễ CPU/GPU đối sánh trong thí nghiệm kiểm soát này. Trong log GPU trước, can thiệp tương tự tăng 25,51% lượt Q.

### Độ phủ hồi cứu và dự báo phần còn lại

Cho toàn bộ corpus, replay các cấu hình có và chưa nạp corpus trên cùng log. Đo mức giảm số lượt Q trên từng prompt. Hai đặc trưng độ phủ gồm có đúng token kế tiếp trong mục ngữ cảnh 4 token, và token đó đứng đầu theo tần suất tại mục. Hồi quy tuyến tính kiểm chuẩn theo thời gian chạy. Dùng 40% prompt đầu để dự báo khối 20% tiếp theo, rồi tăng tập huấn luyện trước mỗi khối sau. Dự báo phần còn lại dùng các đặc trưng tính hết vòng đầu tiên vượt mốc 32 vị trí nháp. Biến đích chỉ gồm những vòng sau đó. File kết quả cũng có đối chứng chia ngẫu nhiên phân tầng.

| Trace | R² toàn nháp Q, chia ngẫu nhiên | R² toàn nháp Q, chia theo thứ tự | R² dự báo phần còn lại, chia theo thứ tự |
|---|---:|---:|---:|
| Qwen toán, 200 | 0,373 | 0,040 | −0,166 |
| Llama toán, 200 | 0,405 | 0,185 | −0,086 |
| Llama toán có dừng, 200 | 0,263 | 0,193 | −0,098 |
| Qwen code, 200 | 0,288 | 0,069 | −0,093 |
| Holdout trộn toán và code, 300 | 0,250 | −0,014 | −0,159 |

Hai cột toàn nháp chỉ dùng hai đặc trưng độ phủ. Cột dự báo phần còn lại dùng hai đặc trưng độ phủ sớm cộng dataset và Jaccard. Trong thử nghiệm chia ngẫu nhiên, mô hình biết dataset và Jaccard đạt R² 0,172 trên Qwen toán, 0,183 trên Llama nháp cố định, 0,143 trên Qwen code và 0,044 trên holdout cho lợi toàn prompt. Tín hiệu hậu nghiệm có ích. Khi mô phỏng dự báo cho các request xuất hiện sau, các đặc trưng sớm trong thí nghiệm này còn yếu.

### Bỏ từng nguồn

Chạy toàn bộ 16 tổ hợp của lịch sử hiện tại, corpus nạp trước, hậu tố vừa bị từ chối và output của các request trước. Luôn giữ seed. Mọi nhãn bổ sung vẫn lấy từ quỹ đạo đã log. Các phần trăm bỏ nguồn dùng cấu hình đầy đủ làm mẫu số. Shapley phân bổ chênh lệch số lượt giữa chỉ dùng seed và dùng đủ nguồn qua mọi thứ tự thêm. Kho lưu trước và output giữa request có thể thay thế lẫn nhau, vì vậy Shapley và ảnh hưởng khi bỏ một nguồn không nhất thiết cho cùng thứ tự.

| Trace | Bỏ lịch sử | Bỏ corpus | Bỏ hậu tố | Bỏ output request trước |
|---|---:|---:|---:|---:|
| Qwen toán, nháp cố định | +17,82% | +14,06% | +12,75% | +0,07% |
| Llama toán, nháp cố định | +18,61% | +10,88% | +19,08% | +0,14% |
| Llama toán, dừng thích ứng và hedge | +28,52% | +7,99% | +5,99% | +0,19% |
| Qwen code, dừng thích ứng và hedge | +46,86% | +9,73% | +2,74% | +0,84% |
| Holdout trộn toán và code, dừng thích ứng và hedge | +31,74% | +11,46% | +2,54% | +0,61% |

Như vậy, hai trace Llama cho thứ tự khác nhau giữa corpus và hậu tố. Trace dừng thích ứng gần các số 28,6% / 7,9% / 6,4% được ghi trong báo cáo. Hai trace còn khác ở trạng thái kho, hedge và cách chạy, nên phép kiểm chỉ xác định thứ tự phụ thuộc cấu hình. Khi xét tập đã nạp corpus, việc bỏ output request trước tăng dưới 1% lượt Q trong cả năm trace. Khoảng 95% trong file tổng hợp có điều kiện trên các trace đã chạy. 1.100 hàng là số prompt theo cấu hình. Các suite Llama và Qwen toán có thể dùng chung đề.

Trong kiểm tra độ nhạy bổ sung, dùng cùng 80 prompt Qwen toán, reset kho giữa 6 thứ tự request và giữ path của từng prompt. Corpus giảm 14,78–15,36% lượt Q giữa các thứ tự. Đây là biến thiên của phép replay khi thay lịch sử kho, với một mẫu prompt cố định.

## Nguồn và cách chạy

Chạy bằng Python 3.10+ với NumPy từ thư mục dự án. Script chỉ đọc JSON trong ZIP.

| Kết quả | Lệnh |
|---|---|
| Attention và replay C1 | `python -B review_2026-12-17/cpu_c1.py` |
| Duyệt tập tài liệu | `python -B review_2026-12-17/cpu_c2.py selection qwen_math llama_math qwen_code --per-domain 8` |
| Tổ hợp nguồn và độ phủ | `python -B review_2026-12-17/cpu_c2.py sources qwen_math llama_math qwen_code mixed llama_adaptive` |
| Placebo và đối thủ giả | `python -B review_2026-12-17/cpu_decoys.py` |
| Kiểm tra quyền đổi cuối gói của oracle | `python -B review_2026-12-17/cpu_oracle_check.py` |
| Thay thứ tự request | `python -B review_2026-12-17/cpu_order.py` |
| Gộp kết quả và bootstrap | `python -B review_2026-12-17/summarize_cpu.py` |

Các ca dừng và hedge dùng trace có sẵn. Không có inference GPU mới trong đợt này. Các số liệu hồi quy là thí nghiệm độc lập theo định nghĩa đặc trưng trên, chưa tái lập pipeline ra R² 0,68–0,83 trong báo cáo gốc.

## Đánh giá lại novelty và khả năng nhận

**Originality 3/4.** Đóng góp đáng giữ là cách dùng đường greedy cố định để đo số forward của Q dưới nhiều cấu hình truy xuất, rồi kết hợp kiểm tra đổi arm, ablation nguồn và can thiệp cạnh tranh. Staged SD đã tăng tốc tầng drafter bằng tầng dự đoán rẻ và dùng cấu trúc cây. Ouroboros đã tăng tốc sinh nháp bằng cụm từ. SSSD đã định lượng sự bổ trợ giữa các nguồn. Những công trình này đặt giới hạn cho claim kiến trúc và claim về vai trò của từng nguồn. [Staged SD](https://arxiv.org/abs/2308.04623) · [Ouroboros](https://arxiv.org/abs/2402.13720) · [SSSD](https://aclanthology.org/2026.acl-long.1530.pdf)

Phân tích oracle cũng đã được dùng để định lượng dư địa chọn topology cho cây do P xác minh, với mục tiêu thông lượng toàn vòng. Mục tiêu ở đây là số lượt gọi bên trong Q, cùng một đường nháp và có phép kiểm đối chiếu GPU. Đây là điểm phân biệt tốt hơn một tuyên bố chung về tính mới của oracle xếp cây. [How Far Can Draft Trees Go?](https://arxiv.org/abs/2612.18604)

| Phiên bản nộp | Điểm mock review | Điều quyết định |
|---|---|---|
| Báo cáo và abstract hiện tại | 3/6 · Weak Reject | Bằng chứng mới xác nhận vi phạm phạm vi của C1 khi bật dừng. Claim “trần 3,5%” và routing vẫn rộng hơn thiết kế thực nghiệm. |
| Phạm vi claim đã sửa, bảng CPU và protocol tái lập đưa vào bài | 4/6 · Weak Accept, sát ngưỡng | C1 có phép kiểm dự báo qua arm. C2 có so sánh cùng đường Q, đối chứng trọng số 0 và điều kiện thất bại rõ ràng. Hạn chế runtime và workload vẫn làm giảm mức độ khái quát. |

Mình dùng thang chính thức của ICML 2027. Điểm 4 là đánh giá có điều kiện cho phiên bản sửa, với độ tin cậy 4/5 đối với mức độ bằng chứng hiện có. Hai điểm số diễn tả sức thuyết phục của bản nộp, không chuyển đổi được thành tỷ lệ chấp nhận. [Hướng dẫn reviewer ICML 2027](https://icml.cc/Conferences/2027/ReviewerInstructions)

**Thứ tự sửa.** Viết mệnh đề C1 và đưa đối chứng FP32 cùng ca dừng lệch vào thân bài. Đưa oracle 10 chọn 3 và placebo vào C2. Trình bày hồi quy dự báo phần còn lại như kết quả âm. Sau đó chuẩn hóa tên baseline tĩnh, tỉ số độ trễ và các phép so với P. Một lần đo trên runtime tối ưu vẫn có giá trị nếu bài muốn nói về triển khai serving.

**Đề xuất câu nêu đóng góp.** “Using fixed greedy draft traces, we measure which retrieval sources save drafter forwards, validate those counts across memory configurations, and use matched interventions to isolate candidate competition.”
