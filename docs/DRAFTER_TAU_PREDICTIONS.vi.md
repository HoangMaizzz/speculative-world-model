# Ngưỡng dừng tối ưu: dự đoán đăng ký trước (12/12/2026)

File này được commit **trước** khi chạy suite `drafter-tau`. `scripts/full_eval_report.py` tự chấm năm dự đoán
T1–T5 khi đủ 100 câu; báo cáo checkpoint chỉ hiển thị số liệu tạm.

## Mục đích

Kiểm định trực tiếp Định lý 1. Quy tắc dừng tối ưu là một ngưỡng trên xác suất sống S của phần nháp:

    S >= tau* = lambda* · c / ybar,   c = C_Q + b_P · ybar

Trong đó C_Q là chi phí một lượt Q, b_P là thời gian P duyệt thêm cho mỗi token nháp, ybar là số token mỗi packet,
lambda* là thông lượng (token/ms). Quy tắc `cost` hiện tại bỏ qua b_P. Quy tắc mới `cost_full` cộng thêm phần này,
với b_P ước lượng online bằng hồi quy có trọng số mũ của thời gian duyệt theo số token nháp (prior 1,68 ms).

## Thiết lập

- Cùng 100 câu mới của `configs/drafter_swap_100.json`, cùng ba drafter, cùng cách đặt GPU như suite `drafter`.
- 25 cấu hình: `target_ar` và với mỗi drafter (0.5B, 1.5B, 3B):
  - ngưỡng cố định τ ∈ {0,40; 0,55; 0,70; 0,85} trên khung fuse (`fuse_t40`, `fuse_static`, `fuse_t70`, `fuse_t85`);
  - `fuse_stop` (cost hiện tại) và `fuse_full` (cost_full);
  - `fixed2_stop` và `fixed2_full` (hedge 2 lane).
- Ước tính khoảng 4,7 giờ, theo thời gian đo của suite `drafter` (152 s/câu cho 21 cấu hình).
- Không chỉnh tham số nào trên các câu này. Lưới ngưỡng chọn trước, dựa trên mô phỏng dưới đây.

## Căn cứ cho dự đoán

τ* tính từ dữ liệu thô của suite `drafter` (cùng 100 câu, quy tắc cost hiện tại):

| Drafter | C_Q (ms) | τ* chỉ tính Q | τ* tính đủ | cost / ngưỡng 0,55 đã đo |
|---|---|---|---|---|
| 0.5B | 29,4 | 0,47 | 0,54 | 1,003× |
| 1.5B | 35,4 | 0,58 | 0,63 | 1,005× |
| 3B | 48,3 | 0,65 | 0,70 | 1,027× |

Mô phỏng CPU (trace acceptance của 1.5B, chỉ đổi chi phí lượt Q) cho đỉnh ngưỡng cố định ở 0,6–0,7 (0.5B),
0,7 (1.5B) và ≥ 0,8 (3B), và cost_full nhanh hơn cost 1,3–1,6% khi không hedge, 0,5–1,0% khi có hedge. Mô phỏng
từng ưu ái các cấu hình có dừng 2–3% so với đo thật, nên dự đoán dùng hướng và khoảng.

## Năm dự đoán

- **T1:** cost_full nhanh hơn cost: gộp ba drafter (tổng wall), CI 95% bootstrap theo câu nằm hoàn toàn trên 1.
- **T2:** ngưỡng cố định tốt nhất trong lưới dịch sang phải theo chi phí drafter (0.5B ≤ 1.5B ≤ 3B), và với 3B
  là 0,70 trở lên.
- **T3:** τ* (tính đủ, đo trong chính run này) chỉ đúng đỉnh: ngưỡng lưới gần τ* nhất chậm hơn ngưỡng tốt nhất
  không quá 1%, với cả ba drafter.
- **T4:** cost_full tự thích nghi đạt ít nhất 99% tốc độ của ngưỡng cố định tốt nhất (ngưỡng được chọn sau khi
  biết kết quả), với cả ba drafter.
- **T5:** hedge vẫn cộng thêm trên cost_full: fixed2_full / fuse_full trong [1,03; 1,10], và fixed2_full ≥ 0,995 ×
  fixed2_stop, với cả ba drafter.

## Đọc kết quả

- T2 và T3 đạt: Định lý 1 dự đoán đúng vị trí đỉnh từ chi phí đo được. Đây là kết quả chính cho paper.
- T4 đạt: quy tắc theo chi phí thay được việc chỉnh ngưỡng bằng tay cho từng drafter.
- T1 sai: phần chi phí P theo token không đáng kể trong thực tế, mô hình chi phí biên cần xem lại.
- Kết quả nào cũng báo cáo đúng như đăng ký ở đây, kể cả khi không đạt.
