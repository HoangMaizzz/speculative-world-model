# Kế hoạch đăng ký trước cho hai nhóm Spec-Bench

Kết quả lần chạy ngày 19/12 và đánh giá sau khi đọc checkpoint được ghi tại [Đánh giá hai nhóm Spec-Bench](Phan_tich_2026-12-19/Danh_gia_SpecBench_VI.md).

Notebook, input ZIP và hướng dẫn resume được dẫn tại [Chạy Kaggle](CHAY_KAGGLE.md).

**Trạng thái dự thảo.** Chưa đăng ký, chưa chạy GPU và chưa quan sát kết quả trên các câu test. Các mã SB1–SB6 chỉ thuộc kế hoạch này. Khi chốt, ánh xạ sang số P còn trống trong sổ dự đoán. Không tính thí nghiệm A1 hậu kiểm vào sổ.

## 1. Quyết định nghiên cứu

Câu hỏi chính là **giá trị của việc cho Q truy xuất prompt tăng bao nhiêu khi chuyển từ hội thoại sang tóm tắt?** Dự đoán rằng tóm tắt có nhiều đoạn tiếp nối có thể lấy lại từ bài gốc. Tác động của việc thêm index prompt lên số gói Q vì thế lớn hơn trong tóm tắt. Ở lượt hai của hội thoại, phần lịch sử phiên có thể là nguồn riêng có ích.

Tách ba kết quả để reviewer kiểm tra độc lập.

1. Đo tác động của cùng một can thiệp lên Q ở hai workload với đường nháp cố định. Đây là kết quả xác nhận chính.
2. Kiểm tra liệu tác động còn xuất hiện khi bật dừng thích nghi và trả đủ chi phí index. Đây là kết quả hệ thống.
3. Đo tốc độ toàn hệ thống so với AR và các baseline chuyên dụng cho sao chép. Chênh với AR không đại diện cho phần lợi riêng của prompt hay corpus.

Theo [hướng dẫn reviewer ICML 2027](https://icml.cc/Conferences/2027/ReviewerInstructions), mức 5 đòi hỏi tác động cao và đánh giá đáng tin cậy. Các mốc thực nghiệm trong tài liệu này là mục tiêu đề xuất của nhóm. Hội nghị không quy định mức speedup hay ngưỡng phần trăm để cho điểm 5.

## 2. Dữ liệu và đơn vị phân tích

Đã đối chiếu [mô tả Spec-Bench](https://sites.google.com/view/spec-bench), [file question.jsonl](https://github.com/hemingkx/Spec-Bench/blob/main/data/spec_bench/question.jsonl) và [script tổng hợp tốc độ](https://github.com/hemingkx/Spec-Bench/blob/main/evaluation/speed.py). Git blob SHA của file câu hỏi đã kiểm tra là `2498d09719b92937c9408f9d7e6efbeaaceb0413`. Lưu thêm commit repo và SHA-256 file thực dùng trước khi chạy.

| Nhóm | ID gốc | Đơn vị độc lập | Số lần sinh mỗi arm |
|---|---|---:|---:|
| MT-Bench | 81–160, hai lượt mỗi hội thoại | 80 hội thoại | 160 |
| Summarization, CNN/Daily Mail | 241–320, một lượt | 80 tài liệu | 80 |
| Tổng | 160 ID khác nhau | 160 cụm | 240 |

- Lọc MT bằng ID và xác nhận đủ 8 category gồm writing, roleplay, reasoning, math, coding, extraction, stem, humanities, mỗi loại 10. Không có nhãn category duy nhất là mt_bench. Báo cả 80 và phân tích độ bền trên 60 hội thoại sau khi loại math cùng coding (111–130). Giữ 80 làm phân tích chính. Không gộp hai nhóm thành điểm toàn Spec-Bench.
- Giữ nguyên văn bản, thứ tự câu trong cùng prompt, không bổ sung chỉ thị rút gọn. Áp dụng cùng system prompt, tokenizer, template và các token đặc biệt cho mọi arm kể cả AR. Lưu hash của input IDs. Kiểm tra tất cả prompt + 256 token vừa cửa sổ ngữ cảnh. Nếu không vừa, xử lý kỹ thuật và cập nhật giao thức trước khi mở test. Không cắt riêng tóm tắt.
- Chuẩn bị trước phản hồi lượt 1 bằng P greedy, không dùng memory. Lưu token và hash. Dùng cùng lịch sử đó cho mọi arm ở lượt 2. Lượt 1 trong bảng đo lại có tính thời gian, không dùng phản hồi riêng từng arm để xây lượt 2. Hai lượt được xếp lịch độc lập vì lịch sử đã cố định. Tính cả chi phí prefill lại ở lượt 2. Gọi đây là đánh giá theo lượt với lịch sử cố định. Nếu muốn đo hội thoại tự sinh hoặc tái sử dụng KV xuyên lượt, tách thành thí nghiệm riêng.
- Reset nguồn cập nhật, KV và feedback giữa các request, gồm hai lượt MT. Lượt hai nhận lịch sử đúng một lần qua prompt. Giữ trạng thái cục bộ trong lượt. Không dùng output của câu test trước để cập nhật kho. Với Token Recycling hoặc SuffixDecoding, giữ trạng thái trong lượt theo cài đặt, khai báo những cache liên request đã tắt. Giới hạn kết luận ở chế độ request độc lập.
- Phát triển trên 8–10 hội thoại và 8–10 tài liệu ngoài test, ví dụ hội thoại tự soạn và bài từ train đã loại trùng. Dùng pilot để kiểm tra đúng sai, thời gian và OOM. Không dùng test chọn baseline, chọn seed hoặc chỉnh ngưỡng. Nếu chỉ có test, khóa giao thức trước khi chạy bất kỳ arm nào và giữ toàn bộ câu trong phân tích.
- Không đưa văn bản test hoặc output tham chiếu của nó vào corpus. Kiểm trùng chính xác sau chuẩn hóa và kiểm tra các cặp có Jaccard 5-gram ≥0,8 với tài liệu kho. Nếu phát hiện trùng, loại tài liệu kho trước khi đo, ghi số lượng và hash mới. Không loại câu test dựa trên tốc độ.

## 3. Cấu hình khóa trước khi chạy

Ưu tiên Qwen2.5-7B-Instruct làm P và Qwen2.5-1.5B-Instruct làm Q trên 2×T4, HF eager, batch 1, FP16, greedy, EOS theo manifest, tối đa 256 token mới mỗi lượt. Dùng cùng layer placement và phiên bản như `FUlleval_qwen.zip` nếu được. Revision cũ là `416cc0cf35c436a2c6f2e145aca43a15e3bdc6c7`. Lưu commit của code đã sửa cho benchmark, model revisions, phiên bản driver, CUDA, torch, transformers, dtype, attention backend và tham số baseline.

- W32, tối đa 6 con, backoff 0,35, horizon tối đa 16. Arm adaptive dùng đúng luật chi phí và cơ chế nhánh P của `fixed2_stop` (ngân sách 8 nút P phụ). Arm fixed dùng `fuse_only`, không có nhánh P phụ. Không dùng chênh lệch giữa hai họ arm để kết luận riêng về stopping.
- Dùng 16 seed cố định ở cả hai mức C nếu tương thích. **C=1** bổ sung kho 3.000 output train toán hiện có. **C=0** chỉ giữ seed. Chọn kho này để kiểm tra chuyển miền với tài nguyên sẵn có, không dùng output từ test. Ghi rõ đây là kho toán cố định, không suy rộng sang kho đúng miền. Nếu thử kho tin tức hoặc chat, tách thí nghiệm phụ và cân bằng số token.
- **I=1** cho phép tra cứu các n-gram có token đích thuộc nội dung prompt. **I=0** tắt riêng các mục này. Giữ nguyên input P/Q, khả năng dùng các token cuối prompt làm khóa cho continuation sinh trong lượt, index phần đã sinh, rejected suffix, seed, backoff và weights. Tránh gọi ablation xóa toàn bộ history. Gắn nhãn theo vị trí token đích khi cập nhật để phân biệt các đoạn qua biên. Dùng cùng quy ước token điều khiển ở tất cả arm, ưu tiên giữ nguyên cách xử lý của production.
- **Fprev** ở lượt 2 loại khỏi index những token đích thuộc user 1 và assistant 1. Giữ system, user 2, token điều khiển, các token đã sinh ở lượt 2 và đầy đủ context P/Q. Lượt 1 và tóm tắt phải bằng F11. Không nối giả hai đoạn bị ngắt khi tạo khóa. Nếu index lưu counts, bỏ theo occurrence thay vì xóa cả key trùng với vị trí khác.
- Phiên bản `mem_all` cũ có cơ chế thêm output qua các request. Cần dùng snapshot chỉ đọc hoặc reset về cùng snapshot trước lượt mới. Đặt tên arm rõ ràng để tránh nhầm với số trong bảng cũ.

## 4. Ma trận đối chứng và lịch chạy

Chữ số thứ nhất là I, chữ số thứ hai là C. F là H cố định, A là adaptive.

| Mã trong lịch | Cấu hình | Dùng để trả lời |
|---|---|---|
| AR | `target_ar` greedy KV cache | Tốc độ gốc, độ khớp output |
| TR | `token_recycling` | Baseline mạnh trên Qwen toán cũ |
| PLD | `hf_pld`, Prompt Lookup Decoding | Truy xuất prompt trực tiếp, đặc biệt quan trọng cho tóm tắt |
| SD | `suffix_decoding`, không phải vanilla speculative decoding | Đối chứng suffix và lặp lại trong hội thoại |
| F11 | `fuse_only` có prompt và kho cố định | Một trace gốc để replay CPU và kiểm chứng C1 |
| A11 | `fixed2_stop` có prompt và kho cố định | Phương pháp chính đo E2E |
| A01 | A11 tắt index prompt | Lợi thực của index prompt |
| A10 | A11 bỏ 3.000 tài liệu | Lợi thực của kho toán |

Giữ cấu hình baseline đã dùng trong bảng Qwen, ghi rõ tham số và hash. Cho phép sửa lỗi tương thích trên dev trước khi khóa. Nếu tuning, cấp ngân sách dev như nhau và khóa trước. Báo từng đối thủ. Dùng đối thủ nhanh nhất trong TR/PLD/SD của từng workload làm mốc mô tả bảo thủ. Không chọn sau khi xem kết quả rồi chỉ báo đối thủ yếu. EAGLE-3 chỉ thêm khi có head tương thích và cùng giao thức. Không đem số Llama cũ so thẳng với Qwen.

**Replay CPU trên đường nháp F11** tạo F00, F01, F10, F11 và Fprev. Với mỗi lượt, đóng băng prompt, từng draft, giới hạn H, trạng thái suffix và token đã phát. Tính lại số gói Q theo nguồn đã bật ở từng vòng. Đối chiếu số gói từng vòng F11 với log GPU. Tổng số gói dùng trường `q_packets`, tách khỏi Q fill, prefill và các forward khác. Nếu sai, sửa replay và chạy lại toàn bộ trước khi kết luận. Không buộc các replay khác khớp tuyệt đối với GPU FP16.

**Kiểm chéo ngoài arm gốc.** Nên chạy thêm F01 thật trên 20 ID mỗi nhóm, gồm hai lượt với MT. Chọn các ID chia 4 dư 1 ngay từ đầu. So tổng số gói, tỷ lệ khớp theo request, chênh draft và dấu hiệu ứng. Đặt cờ nếu sai lệch tổng >1% trong một nhóm hoặc đổi dấu hiệu ứng. Khi đó báo kết quả theo trace cố định, điều tra near-tie và mở rộng F01 thật nếu còn giờ. Không âm thầm đổi baseline. Nếu chỉ đủ một lượt kiểm bổ sung, ưu tiên F01 này trước một model thứ hai.

**Lịch 8 arm.** [schedule.csv](schedule.csv) có 240 hàng, tổng 1.920 lượt đo GPU, chưa gồm chuẩn bị history, pilot và kiểm chéo. Chạy từng hàng theo arm1 đến arm8. Thiết kế Williams sao cho trong mỗi nhóm MT lượt 1, MT lượt 2 và tóm tắt, mỗi arm đứng mỗi vị trí 10 lần và mỗi cặp có thứ tự kề nhau xuất hiện 10 lần. Warm-up đồng đều trước đo. Khóa lịch này. Nếu gián đoạn giữa một hàng, lưu log lỗi rồi chạy lại trọn hàng, không lấy lần nhanh nhất. Nếu buộc giảm arm phải lập lịch mới, không xóa cột rồi coi là còn cân bằng.

## 5. Giả thuyết và quy tắc chấm trước khi mở test

Trong từng nhóm g, Nᵢⱼ là **tổng số gói Q** khi replay Fij trên cùng đường nháp F11. T là tổng số token draft của trace đó. Với MT gộp hai lượt bằng cách cộng tử và mẫu trước khi chia. Các tỷ lệ dưới đây có đơn vị %, chênh hai tỷ lệ có đơn vị điểm phần trăm (đpt). Khi so chéo nhóm, không so tổng số lượt Q thô.

- G(g) = 100 × (1 − N₁₁/N₀₁) là lợi của prompt khi có kho ngoài.
- G₀(g) = 100 × (1 − N₁₀/N₀₀) là lợi prompt khi chỉ có seed.
- C₀(g) = 100 × (1 − N₀₁/N₀₀) và C₁(g) = 100 × (1 − N₁₁/N₁₀) là lợi của kho khi tắt và bật prompt.
- J(g) = C₀(g) − C₁(g). Để tránh tương tác chỉ do mẫu số, kiểm tra thêm J_abs(g) = 100 × (N₀₀ − N₀₁ − N₁₀ + N₁₁)/T theo số gói trên 100 token draft.
- L(a,g) = tổng wall_ms / tổng số token mới hợp lệ. D(g) = 100 × (1 − L(A11,g)/L(A01,g)). S(b,g) = L(b,g)/L(A11,g). Giá trị D dương hoặc S >1 có lợi cho A11.

### SB1 — Chỉ một kiểm định xác nhận chính

**H₀** là G(sum) − G(mt) ≤ 0. **H₁** là G(sum) − G(mt) > 0. Ước lượng Δ bằng hiệu hai tỷ lệ trên và bootstrap trực tiếp Δ. Không suy ra tương tác từ việc một nhóm có ý nghĩa còn nhóm kia không.

- Bằng chứng đúng hướng khi cận dưới CI 95% của Δ > 0. Mốc có ý nghĩa thực tiễn cho dự đoán SB1 là **Δ ≥ 5 đpt**, đồng thời G(sum) > 0. Muốn ghi dự đoán “đạt”, cần cả hai điều kiện thực tiễn và cận dưới > 0. Nếu chỉ cận dưới > 0 nhưng Δ < 5, báo hiệu ứng nhỏ hơn kỳ vọng.
- Mức mạnh hơn để làm kết quả chính là Δ ≥ 8 đpt, CI dưới > 0, G(sum) ≥ 10%, dấu Δ giữ được sau loại math/coding và khi thay G bằng G₀. Không coi 5 hay 8 đpt là số đã dự báo bằng mô hình. Chúng là mốc ra quyết định được đề xuất trước dữ liệu.
- Giới hạn diễn giải là hai tập prompt khác nhau đồng thời về độ dài, nội dung và nhu cầu sao chép. Can thiệp index trong mỗi request có đối chứng. Chênh giữa hai workload chưa tách riêng nguyên nhân do thể loại hay độ dài.

### SB2–SB6 — Dự đoán phụ, không thay thế SB1

| Mã | Dự đoán có thể bác bỏ | Tiêu chí ghi đạt đề xuất | Nếu trượt |
|---|---|---|---|
| SB2 | Phần lịch sử lượt trước có giá trị riêng tại MT lượt 2 | 100 × (1 − N₁₁,t2/N_prev,t2) ≥ 3% và CI dưới > 0 | Báo có thể dư thừa với user 2, suffix hoặc truy xuất ngắn. Không suy ra lịch sử tăng đơn điệu chỉ từ hai lượt. |
| SB3 | Prompt làm giảm lợi biên của kho toán ở tóm tắt | J(sum) ≥ 2 đpt, CI dưới > 0 và J_abs(sum) > 0 | Nếu C₀ gần 0, chưa đủ bằng chứng về thay thế nguồn. Kiểm tra kho lệch miền. Nếu C₀ hoặc C₁ âm, nói rõ tác hại, tránh gọi toàn bộ là thay thế. |
| SB4 | Lợi từ index prompt chuyển sang thời gian thật | D(sum) ≥ 3%, CI dưới > 0 và D(sum) − D(mt) > 0 | Tách chi phí dựng index, Q, P, prefill, số vòng và phần overhead. Hạ claim xuống tiết kiệm Q nếu chỉ SB1 đứng. |
| SB5 | A11 có giá trị ngoài benchmark toán | Trên **cả hai nhóm**, S(AR) ≥ 1,5× và min S(TR,PLD,SD) ≥ 1,05×, từng đối chiếu có CI dưới > 1 | Báo chính xác nhóm và baseline nào thắng. Không trung bình hai nhóm để che thất bại. |
| SB6 | Độ phủ biên dọc nháp giải thích lợi prompt tốt hơn độ giống bề mặt | Theo giao thức phụ bên dưới, R² ngoài fold của mô hình coverage ≥ 0,30 và hơn baseline ≥ 0,15 trên cả hai bộ | Thu hẹp kết luận về khả năng giải thích ngoài toán/code. Không tính là dự báo trước khi decode. |

Chỉ SB1 dùng để kết luận xác nhận. SB2–SB6 là mục tiêu phụ được khóa trước, CI 95% mang tính mô tả riêng lẻ, không dùng để tuyên bố nhiều phát hiện độc lập có ý nghĩa thống kê. Không cộng vào sổ khi chưa đăng ký. Nếu một biến không đo được, ghi thiếu dữ liệu, không đổi định nghĩa để tính là đạt.

### Giao thức phụ cho SB6

Dùng một quan sát mỗi ID, cộng hai lượt MT trước. Biến đích là 100 × (N₀₁ − N₁₁)/N₀₁ theo ID. Trên toàn bộ vị trí draft trừ token cuối mỗi vòng, tính tỷ lệ token thật xuất hiện trong tập ứng viên sơ bộ có prompt nhưng vắng khi bỏ prompt. Báo thêm chiều ngược. Lấy điểm trước top-6 theo đúng giới hạn top-8 mỗi nguồn của implementation. Tránh dùng U/K/E, số gói, điểm dừng, N* hay oracle làm feature. Độ phủ này vẫn phụ thuộc đường nháp nên chỉ là giải thích hồi cứu.

Baseline hồi quy tuyến tính có intercept với log(1 + số token prompt), log(1 + số token draft), Jaccard giữa tập token nội dung prompt và draft. Mô hình thứ hai thêm duy nhất tỷ lệ độ phủ biên. Với hai lượt tính Jaccard từng lượt rồi bình quân theo số token draft, các độ dài dùng tổng. Tách 5 fold cố định theo question_id modulo 5 trong từng nhóm, fit OLS trên bốn fold, ghép toàn bộ dự đoán ngoài fold. R² = 1 − SSE/SST dùng trung bình toàn nhóm cho SST, có thể âm. Nếu SST = 0, ghi không xác định. Đây là kiểm tra giá trị bổ sung của coverage so với độ trùng nội dung. Jaccard này khác biến prompt–corpus của P71. Nếu cần khẳng định chuyển trực tiếp P71, phải chạy lại đúng feature, target và split gốc như phân tích riêng.

## 6. Quy trình đo và phân tích

### Thời gian, bộ nhớ và độ đúng

- Đồng bộ các GPU tham gia trước và sau block đo. Đo wall clock từ input IDs có sẵn đến output IDs cuối cùng, tính prefill, tạo index prompt, build, Q, P, KV commit, đồng bộ, cập nhật nguồn trong request và hậu xử lý bắt buộc. Không tính tải model, warm-up, tải index snapshot dùng chung, tạo lịch sử tham chiếu hay ghi file debug. Báo chi phí tạo kho và bộ nhớ index riêng. Ghi rõ prefill_ms bao gồm phần nào. Nếu các phase chạy chồng lấp thì đo decode độc lập hoặc chỉ gọi wall − prefill là phần ngoài prefill.
- Đếm token mới theo cùng quy tắc, bao gồm EOS đầu tiên nếu sinh, không đếm padding hay token sau EOS/cap. Thời gian của phần đã tính vượt cap vẫn nằm trong wall. Lưu số token vượt giới hạn. Báo tỷ lệ chạm 256 và phân bố độ dài. Nếu bất kỳ nhóm nào có ≥25% lượt AR chạm cap, làm thêm phân tích độ nhạy cap 512 trên toàn nhóm đó với AR, A11, A01 và baseline nhanh nhất nếu đủ tài nguyên. Không thay kết quả chính bằng số cap 512.
- Báo cả E2E ms/token, throughput 1000/L, phần ngoài prefill, p50/p95 latency request, ms prefill, index build/update, peak GPU theo thiết bị, CPU RAM index, số gói Q và vòng P trên token output, số token nháp mỗi vòng. Đo tỷ lệ output khớp AR riêng từng arm, vị trí lệch đầu tiên, gap top-1/top-2 và audit FP32 các ca lệch nếu làm được. Điều tra tất cả ca lệch lạ. Không gọi exact greedy trong thực thi FP16 nếu output khác.
- Tóm tắt có input dài. Bổ sung PLD cùng template và cap là cần thiết để kiểm tra liệu lợi có đến từ việc chép input. Báo tốc độ trên tập khớp output như phân tích độ nhạy và giữ toàn test làm chính.
- [Script gốc Spec-Bench](https://github.com/hemingkx/Spec-Bench/blob/main/evaluation/speed.py) tính trung bình token/s theo mẫu rồi lấy tỷ số, có bước tokenize lại câu trả lời baseline. L ở đây là tỷ lệ tổng để nhất quán với bài hiện tại. Báo metric theo script gốc ở cột phụ nếu xuất được định dạng tương thích. Ghi rõ khác biệt về fixed history, cap và index để tránh so số với leaderboard như cùng giao thức.

### Độ bất định

1. Với mỗi nhóm, lấy mẫu lại 80 ID có hoàn lại 10.000 lần, seed 8127, giữ cả hai lượt và toàn bộ arm của mỗi ID cùng nhau. Hai nhóm lấy mẫu độc lập. Tính lại tổng, tỷ số và chênh lệch từng bootstrap. CI percentile hai phía 2,5–97,5%. Với MT còn 60 ID sau loại math/code, lấy mẫu 60 ID. Không bootstrap từng token hay từng vòng.
2. Đối với SB5, yêu cầu từng đối chiếu với ba baseline đều qua ngưỡng. Cột so với đối thủ tốt nhất chọn lại minimum theo từng bootstrap chỉ để mô tả. Không dùng riêng CI của minimum để kết luận thắng tất cả.
3. Độ nhạy thiết kế trước dữ liệu. Với 80 ID mỗi nhóm và phương sai ảnh hưởng trên từng ID xấp xỉ bằng nhau, MDE cho 80% power, kiểm định hai phía 5% xấp xỉ 2,8 × SD × √(2/80). Nếu SD là 10, 15, 20 đpt thì MDE gần 4,4, 6,6, 8,9 đpt. Đây là minh họa, không phải bảo đảm power cho tỷ lệ tổng. Ước lượng SD bằng jackknife bỏ từng ID trên dev nếu cần. CI rộng bao trùm 0 là kết quả chưa rõ, không chứng minh hiệu ứng bằng 0.
4. CI theo ID phản ánh biến thiên mẫu trong phiên. Với chênh lệch E2E dưới 5%, nên chạy ít nhất hai phiên bổ sung trên cùng tập trước khi khẳng định lợi nhỏ ổn định. Ghi cả ba phiên, đảo lịch cân bằng và báo độ lệch giữa phiên. Không gộp thành 240 ID độc lập. Nếu không chạy lặp, giới hạn claim ở phiên đã đo.

## 7. Cách dùng các file đi kèm

| File | Chức năng |
|---|---|
| [schedule.csv](schedule.csv) | Thứ tự chạy, ID, lượt và tám arm. Không chứa nội dung benchmark. |
| [measurements.csv](measurements.csv) | Mẫu rộng 240 hàng để điền số gốc cho một phiên đầy đủ. Sao chép ra file mới trước khi điền. |
| [analyze.py](analyze.py) | Kiểm tra ID, lịch, invariant tối thiểu và bootstrap các metric chính SB1–SB5. Không chạy mô hình, không tính SB6 và không tự đăng ký kết quả. |

Mỗi dòng ứng với một cặp question_id và turn. `draft_tokens` là tổng độ dài nháp F11, `q_gpu` là tổng q_packets ở F11. Các cột F00, F01, F10, F11, Fprev nhận số gói CPU trên trace F11. Ba cột đuôi wall_ms, tokens và prefill_ms cho mỗi arm lấy từ log đo thực, bao gồm F11. Tất cả thời gian dùng ms. Trường không áp dụng cho Fprev ngoài MT lượt 2 đặt bằng F11. Script từ chối hàng thiếu, độ dài vượt cap hoặc tổng F11 lệch GPU. Cần tự kiểm theo vòng trong replay trước khi xuất CSV. Giữ raw JSON và log lỗi riêng vì CSV không chứa token, chuỗi hash, chi tiết phần cứng hay feature SB6.

Chạy từ thư mục gốc với Python 3 và NumPy. Thay `session01.csv` bằng bản đã điền.

```powershell
Set-Location -LiteralPath 'review_2026-12-17/SpecBench_2_nhom'
python -B analyze.py --test
python -B analyze.py session01.csv | Out-File -FilePath session01_summary.json -Encoding utf8
```

Đọc `prompt_delta_pp` cho SB1, `mt_prev_gain_turn2_pp` cho SB2, `sum_interaction_pp` và `sum_interaction_calls_per_100_draft` cho SB3, `sum_adaptive_prompt_latency_reduction_pp` và `adaptive_delta_pp` cho SB4. SB5 dùng từng trường `sum_A11_vs_..._speedup` và `mt_A11_vs_..._speedup`. Tỷ lệ phần trăm trong JSON đã nhân 100, speedup giữ dạng hệ số. Script không chấm điểm bài.

## 8. Ngân sách, thứ tự và nhánh quyết định

- **Trước test.** Tạo manifest, chạy dev ngoài tập, kiểm tra tắt I giữ nguyên input và khóa biên prompt, Fprev placebo, kiểm tra số gói từng vòng, ghi hash. Khóa file, script, lịch, ngưỡng, seed và cách xử lý lỗi vào một commit có thời gian trước khi thu kết quả. Xác nhận slot GPU, model revisions và cấu hình TR/PLD/SD. Không chỉnh H sau khi đã xem test.
- **Ước lượng thời lượng.** Số giờ trên một máy 2×T4 xấp xỉ tổng trên ba nhóm lượt của 80 × tổng thời gian trung bình của tám arm trên dev tương ứng, chia 3.600 nếu tính giây. Cộng sinh history, kiểm chéo F01, warm-up, lưu checkpoint và dự phòng 20%. GPU-giờ thiết bị bằng hai lần giờ máy khi giữ cả hai GPU. Ví dụ giả định tổng 8 arm là 60 giây mỗi hàng, 240 hàng mất 4 giờ máy trước phần phụ. Không suy thẳng từ thời gian Qwen toán sang tài liệu dài.
- **Chạy chính.** Giữ nguyên snapshot, lưu checkpoint sau mỗi hàng, không đọc kết quả theo giả thuyết để quyết định dừng. Nếu quota ngắt, tiếp tục từ hàng hoàn thành cuối. Ưu tiên đủ 240 hàng thay vì thêm nhóm thứ ba. Chỉ chạy lại do lỗi xác định như OOM, dữ liệu hỏng hoặc mất máy. Công bố mọi hàng thiếu. Không thay câu, loại outlier vì chậm, hoặc hạ cap riêng cho một arm.
- **Nếu thiếu quota ngay từ đầu.** Chốt phiên bản rút gọn trước khi chạy gồm AR, PLD, TR, F11, A11, A01. Tạo lịch Williams sáu arm mới trên dev và sửa script thống kê trước khi đăng ký. Khi đó không có đối chiếu SD và A10, phải thu hẹp SB5. Không dùng lịch hay script tám arm trực tiếp cho phiên bản này.
- **Nếu còn ngân sách.** Ưu tiên F01 thật, lặp phiên cho chênh nhỏ, sau đó xác nhận SB1 trên Llama với F11 và replay hoặc GB10 với A11/A01 cùng baseline mạnh. Giữ nguyên giả thuyết và ngưỡng ngay cả khi kết quả đầu tiên không thuận lợi. Xác nhận ngoài model hoặc phần cứng có giá trị hơn tìm thêm cutoff sau test.

### Bộ kết quả đáng đưa lên trang đầu

| Quan sát | Cách diễn giải có thể bảo vệ |
|---|---|
| SB1 đạt, SB4 đạt, SB5 đạt, dấu SB1 giữ khi đổi model hoặc phần cứng có xác nhận phù hợp | Xây phần chính quanh một dự đoán về nguồn memory được xác nhận ngoài toán/code và có giá trị thực tiễn. Đây là trường hợp mình đánh giá có cơ sở mạnh nhất để tranh luận cho mức 5. |
| SB1 đạt, SB4 trượt | Giải thích cơ chế làm giảm số gói Q. Đo ngưỡng hòa vốn theo chi phí index và prefill. Không viết rằng đã tăng tốc nhờ prompt trên workload đó. |
| SB1 trượt, SB5 đạt | Bằng chứng hệ thống tốt. Chưa xác nhận được cơ chế khác nhau theo workload. Không chọn SB2 hoặc SB3 làm giả thuyết chính hồi tố. |
| PLD thắng trên tóm tắt | Báo chênh lệch trực tiếp, tách chi phí Q khỏi lợi từ sao chép và mô tả miền dùng PLD hiệu quả hơn. Không sửa cấu hình sau khi xem test rồi gộp chung. |
| Cả hai tập có hiệu ứng nhỏ hoặc CI rộng | Báo điều kiện giới hạn và độ bất định. Giữ các đóng góp cũ ở phạm vi đã kiểm chứng. |

**Bố cục kết quả đề xuất.** Một hình forest plot có G(sum), G(mt), G(mt bỏ toán/code), Δ và CI. Hình phụ cho lượt 2 và hiệu ứng J. Một bảng E2E gồm AR/TR/PLD/SD/A11/A01/A10 theo từng workload, tách prefill, decode, ms/token và output match. Một bảng appendix ghi dự đoán, ước lượng, CI, đạt/trượt và sai lệch giao thức. Báo 2/6 nhóm Spec-Bench đã chọn và lý do chọn từ trước.
