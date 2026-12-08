# Benchmark cây retrieval training-free trên 50 MATH-500 và 50 GSM8K

## Điều kiện

Dùng 50 câu đầu mỗi miền trong kế hoạch của benchmark Online Corpus 200, luân phiên MATH-500 và GSM8K, loại câu của corpus và selector đã dùng trước đó. Đây là tập đã có trace cho so sánh trong nghiên cứu hiện tại. Mỗi arm bắt đầu với cùng 16 completion khởi tạo, 8 mỗi miền, và cập nhật corpus riêng bằng output chính nó chốt sau từng câu. Suffix giữ bốn lượt gần nhất trong câu. Thứ tự chạy arm được xáo trộn xác định theo ID câu.

Chạy FP16 với các revision Qwen2.5-1.5B-Instruct và Qwen2.5-7B-Instruct trong `source-lock.json`. Q trên T4 thứ hai; P dùng 18 lớp trên GPU0 và 10 lớp trên GPU1. Q nháp tối đa 16 token mỗi lượt cho đến EOS. P xác minh một chuỗi tuyến tính bằng verifier cũ. Cấu hình sinh tối đa 256 token đầu ra, hoặc dừng ở EOS. Mọi chính sách quyết định ứng viên bằng retrieval và top-1 Q đã có từ forward trước.

## Ma trận live

| Arm | Đối chứng | Đo điều gì |
| --- | --- | --- |
| `w16` | Baseline Online Seed16 | Mốc E2E, lượt Q và P, số nút, zero-hit và KV gather |
| `w24`, `w32` | `w16` | Đổi ngân sách và giữ luật xếp hạng gốc |
| `w16_backoff` | `w16` | Thêm đúng một key ngắn hơn với hệ số 0,35 |
| `w32_backoff` | `w32`, `w16_backoff` | Tác động cộng dồn giữa backoff và budget |
| `w32_backoff_observe` | `w32_backoff` | Lưu top-1 cùng cây và đường đã dùng. Đo cả lưu trace lẫn cập nhật cache quan sát |
| `w32_backoff_rescue_greedy` | `w32_backoff` | Cho cache đã quan sát trên đường greedy đề xuất ứng viên khi đủ điều kiện |
| `w32_backoff_rescue_all` | `w32_backoff_rescue_greedy` | Giá trị tăng thêm của dữ liệu off-path |
| `adaptive_backoff` | `w32_backoff`, các width cố định | Ngân sách 8/16/24/32 theo chi phí đo trên GPU của phiên chạy |

Soft Backoff cho mỗi nguồn dùng cùng thang trọng số với key dài nhất. Thêm 0,35 lần xác suất thực nghiệm của key đúng ngắn hơn một token. Giữ top-8 trên mỗi key và top-6 sau hợp nhất. Nút của cache lưu top-1 dưới đúng đường tổ tiên của nó. Cache giữ tối đa 4.096 key trong một câu. Chấp nhận key 8 đã gặp hoặc key 4 có hai quan sát đồng thuận. Chỉ bổ sung token ra ngoài shortlist hiện tại với điều kiện về phân bố điểm hoặc quan sát lặp lại. Khi Q thực thi cây, token xuất ra vẫn là argmax của Q ở ngữ cảnh hiện tại.

Adaptive dùng median thời gian packet từ calibration riêng Q, với các ngữ cảnh dài 64/160/256 token từ corpus seed và số nút gần các mốc 0/8/16/24/32. Ước lượng số bước đi được bằng một cộng tổng xác suất đường trong cây theo điểm retrieval, sau đó tối đa hóa tỷ lệ trên mili giây. Đây là heuristic chưa hiệu chuẩn xác suất bằng training. Đo riêng dựng cây, đóng gói mask, chạy Q tới khi đọc argmax, duyệt đường và gom/crop KV trong calibration. Calibration đồng bộ mỗi packet và tách khỏi E2E. Lưu kích thước cây thực tế và toàn bộ mẫu đo.

## Post-hoc replay

Trên trace `w16` mới, chạy lại các width, backoff đơn/kết hợp, top-8, root top-12, thang context 2ⁿ, cache greedy, độ sâu tối đa 2/4 và kho suffix mở rộng trong câu. Giữ quỹ đạo greedy đã ghi để phân tích số forward và nút. Đếm riêng các điểm dừng mất ở N-gram, key ngắn bị che, top-8, top-6 hoặc node budget. Đếm thêm lần P có token sửa tại gốc của cây zero-hit, trên đúng tiền tố còn hợp lệ. Arm observe dùng cache của các packet đã chạy trước để đối chiếu số dự đoán đúng tại gốc và cuối đường, với/không thêm off-path. Offline chỉ dùng dữ liệu tương lai để chấm các metric.

## Đọc kết quả

`retrieval_tree_training_free_100.zip` gồm `manifest.json`, `summary.json`, `per_prompt.csv`, `calibration.json`, `preflight.json`, `replay.json` và trace. Kiểm tra `exact_output_prompts`, `exact_draft_trace_prompts` và `same_draft_rounds` trước khi đọc speedup. Preflight đối chiếu Q với nháp tuần tự và P với greedy trực tiếp trên một câu kiểm tra. Benchmark vẫn lưu mọi khác biệt FP16 để phân tích. `paired_same_output` cùng CI 95% chỉ áp dụng cho các cặp có cùng output.

So sánh tại điều kiện latency thực tế. Forward giảm là thước đo chẩn đoán. Chỉ kết luận tăng tốc từ tổng token trên tổng thời gian E2E và các cặp cùng output. Dùng `contrasts` để đọc từng thay đổi, đặc biệt là backoff trên W32 và cache off-path so với cache greedy. Checkpoint xuất trước tại câu đầu, mỗi 5 câu và sau khi xong replay.
