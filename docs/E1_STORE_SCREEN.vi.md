# E1 bản mới: chọn kho bộ nhớ bằng replay (sàng lọc CPU, 23/12/2026)

E1 gốc của review 23/12 (W16/W32 × kho × hậu tố) có đáp án biết trước: trên cả ba bộ, W32 đủ nguồn cần ít lượt Q nhất, và
"cây rộng hơn không làm tăng lượt Q" là hệ quả chứng minh được (`docs/PACKET_THEORY.vi.md`). Bản mới chọn **kho**.

## Thiết kế (ghi trước khi chạy)
- Workload: Qwen toán (`placement`), Qwen code (`cluster_code`), MT-Bench và tóm tắt (Spec-Bench, trace F11).
- Lựa chọn: không kho; kho toán; kho code; kho trộn; ba kho sau ở trọng số 0,25 / 0,75 / 2,25 (production 0,75). 10 cấu hình.
  16 tài liệu seed, lịch sử câu, hậu tố bị loại, W32 và horizon giữ nguyên.
- Lượt Q: replay trên bản nháp đã ghi. Thời gian: ms ngoài drafter giữ nguyên, ms drafter tỉ lệ với số lượt Q.
- Mặc định để so: **kho trộn, trọng số 0,75** (một kho cho mọi workload, không cần biết miền).

## Cổng (khoá trước)
Đưa lên GPU nếu **ở ít nhất 2 trong 4 workload, mặc định chậm hơn cấu hình tốt nhất ≥ 2% theo thời gian dự báo**. Không đạt
thì không tốn GPU, và viết kết luận: một kho trộn là đủ, việc chọn kho không đáng giá trong phạm vi đã thử.
Qwen code là trace dừng thích nghi nên số của nó là replay có điều kiện.
