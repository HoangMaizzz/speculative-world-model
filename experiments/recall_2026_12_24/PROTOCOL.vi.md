# ReCALL, phần replay CPU: chốt trước khi chạy (24/12/2026)

Commit file này trước khi chạy bất kỳ cấu hình ReCALL nào trên log. Phương pháp lấy từ "Kịch bản thí nghiệm ReCALL" (Quan La, 24/12/2026).
Chưa có `recall-tham-khao.zip`, nên `recall_replay.cpp` là bản cài lại từ mô tả. Khi có bản mẫu thì đối chiếu số lượt từng câu.

## Chỗ mô tả chưa nói rõ và cách đọc đã chọn

| Chỗ | Cách đọc |
|---|---|
| Điểm của một ứng viên | Tổng trọng số × đặc trưng trên mọi cặp (nguồn, độ dài) mà token nằm trong danh sách lấy ra; cộng đặc trưng "chỉ một nguồn có" |
| Xếp token khi cắt còn 16 hoặc 8 | Số lần nhiều hơn trước; bằng nhau thì token gặp gần đây hơn trước |
| "Chỉ một nguồn có token này" | Xét trong các danh sách đã lấy ra |
| Lựa chọn "không ứng viên nào đúng" | Tổng một trọng số cho mỗi nguồn, theo độ dài khớp dài nhất của nguồn đó (0–8) |
| Độ sâu của cây | Tối đa số token nháp còn lại trừ 1, như bản cũ; không nhân hệ số giảm theo độ sâu |
| Nhãn để học | Mọi token drafter sinh trong lượt, kể cả token cuối (nằm ngoài cây) |
| Nguồn "phần nháp bị loại" | Mọi vòng của câu hiện tại; cắt trước token kết thúc; ngữ cảnh gồm cả token sai đầu tiên |
| Nguồn "mọi bản nháp cũ" | Thêm cả bản nháp ngay sau mỗi vòng |
| Output câu trước | Thêm vào kho sau mỗi câu, không kèm câu hỏi, như bản cũ |
| Hai kho ở test 3 | Output câu trước thêm vào cả hai kho, vì hệ không biết miền |
| Nguồn nhiễu | Bản chép của kho ban đầu, seed 1; không nhận output mới. Với bảng đếm, nguồn nhiễu mang cùng nhãn loại nguồn với kho |
| Kích thước từ vựng | 151.936 (Qwen), 128.256 (Llama) |

## Cấu hình và ngưỡng

- **Kiểm bộ replay:** cố định 32 phải ra 22.640 lượt (có kho) và 25.819 lượt (không kho) trên Qwen toán, 25.023 trên Llama.
- **Test 1, ba bộ:** cố định 32/64, bảng đếm 32, ReCALL 32/64, ReCALL 64 không học, cố định 64 đã chỉnh. Trọng số kho của bản đã chỉnh
  chọn trong {0,1; 0,25; 0,5; 0,75} trên 100 câu dev, số lượt ít nhất, dùng cho cả ba bộ. Thêm để mô tả: ReCALL 64 bỏ nguồn bản nháp cũ.
- **Cổng, chấm trên Qwen toán, đủ ba điều:** ReCALL 64 bớt ≥ 8% lượt so với cố định 32; bớt ≥ 3% so với cố định 64; dựng cây và học tốn thêm
  ≤ 0,3 ms mỗi lượt so với cố định 64 (cùng cài bằng C++, một luồng CPU).
- **Test 2, Qwen toán, W = 32:** 0/1/4 nguồn nhiễu cho cố định, ReCALL, bảng đếm; 1/4 cho cố định chia đều 0,75. Dự đoán: 4 nguồn nhiễu làm cố định
  tăng ≥ 20%, ReCALL tăng ≤ 4%.
- **Test 3, W = 64:** 50 câu đầu mỗi bộ dữ liệu của Qwen toán và Qwen code (100 + 100 câu). 10 thứ tự, seed 1–10; seed lẻ bắt đầu bằng toán, chẵn bằng code.
  Bốn khối 50 câu xen miền. Đạt khi: ở khối 2–4, học liên tục ít lượt hơn bản khóa sau 50 câu với CI 95% không chứa 0
  (trung bình theo câu qua các thứ tự, rồi bootstrap theo câu), và cùng chiều ở ≥ 8/10 thứ tự.
- **Test 5, MT-Bench và tóm tắt:** cố định 32, cố định 64, ReCALL 64. Không có ngưỡng ở phần CPU.
- **Bản có luật dừng** (`*_stop`): ước lượng có điều kiện, chỉ để đoán cỡ lợi trên GPU.
- **Thống kê:** phần trăm lượt bớt = 1 − tổng lượt / tổng lượt; bootstrap ghép cặp theo câu, 10.000 lần, phân tầng theo bộ dữ liệu, seed 20261224.
  Tham số ReCALL giữ đúng như kịch bản, không chỉnh theo kết quả.

## Bổ sung theo bản kịch bản MimirDraft (24/12/2026, commit trước khi chạy phần này)

Bản mới của kịch bản đổi tên ReCALL thành MimirDraft, giữ nguyên phương pháp và tham số, và thêm hai đối thủ cho kịch bản 1:

- cố định 64, trọng số kho 0,25;
- bảng đếm 64 có thêm nguồn "mọi bản nháp cũ" với trọng số 0,25 (biến thể P81: khóa 1–4 token, bản nháp cắt trước token kết thúc, loại nguồn riêng).

Dự đoán của kịch bản, chấm trên ba bộ nháp cố định: MimirDraft 64 cần ít hơn 3–6% lượt drafter so với mỗi đối thủ này.
Báo thêm để mô tả: bảng đếm 64 không có nguồn nháp cũ, và bảng đếm 32 có nguồn nháp cũ (để đối chiếu với số P81 đã công bố trong sổ).
Hạn chế biết trước: MimirDraft đã được chạy trên cùng log này, nên đây không phải tập câu mới.
