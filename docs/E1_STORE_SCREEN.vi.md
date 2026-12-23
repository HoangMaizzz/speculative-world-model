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

## Kết quả (23/12/2026): cổng KHÔNG đạt (1/4), không chạy GPU

Thay đổi số lượt Q so với không kho (%), cùng bản nháp đã ghi:

| Kho @ trọng số | Qwen toán | Qwen code | MT-Bench | Tóm tắt |
|---|---|---|---|---|
| toán @ 0,25 | −15,1 | −0,0 | −6,0 | −3,0 |
| toán @ 0,75 | −12,3 | +1,9 | −5,0 | −1,5 |
| toán @ 2,25 | −7,6 | +6,0 | −2,5 | +2,2 |
| code @ 0,25 | −1,0 | −21,0 | −7,4 | −2,9 |
| code @ 0,75 | +2,2 | −19,8 | −6,4 | −1,6 |
| code @ 2,25 | +7,4 | −14,6 | −3,8 | +1,5 |
| trộn @ 0,25 | −14,5 | −20,2 | −9,2 | −3,5 |
| **trộn @ 0,75 (mặc định)** | −11,5 | −18,4 | −7,9 | −1,9 |
| trộn @ 2,25 | −6,6 | −13,2 | −5,1 | +1,9 |

| Theo thời gian dự báo | Qwen toán | Qwen code | MT-Bench | Tóm tắt |
|---|---|---|---|---|
| Tốt nhất | toán @ 0,25 | code @ 0,25 | trộn @ 0,25 | trộn @ 0,25 |
| Mặc định chậm hơn tốt nhất [CI 95%] | 2,86% [2,63; 3,09] | 1,69% [1,40; 1,99] | 1,01% [0,84; 1,21] | 1,15% [1,01; 1,30] |
| Không kho chậm hơn mặc định | 8,68% | 12,05% | 6,27% | 1,26% |

CI bootstrap theo câu (theo hội thoại với MT-Bench), có điều kiện trên cấu hình tốt nhất đã chọn từ cùng dữ liệu. Replay ở cấu
hình đã chạy khớp đúng tổng số gói GPU ở ba trace horizon cố định; trên code 14.929 so với 14.944.

Kết luận:
1. **Một kho trộn là đủ.** So với kho đúng miền cùng trọng số 0,75, trộn chỉ thua 0,65% (toán) và 0,88% (code) thời gian dự báo.
   Phù hợp với kết quả bộ nhớ tự định tuyến (2 cụm 0,997×).
2. **Kho sai miền ở trọng số production có hại nhẹ:** +2,2% lượt Q (kho code trên toán), +1,9% (kho toán trên code). Hạ trọng số
   về 0,25 thì hết hại. Đây là cạnh tranh ứng viên, thấy trên kho thật chứ không phải ứng viên giả.
3. **Trọng số 0,75 không tối ưu:** 0,25 tốt hơn ở cả bốn workload, dự báo nhanh thêm 1,0–2,3%. Đây là nhận xét hậu nghiệm, 0,25
   là đầu mút của lưới. Không đổi method đã khoá; nếu dùng phải chỉnh trên tập dev và chạy lại.
