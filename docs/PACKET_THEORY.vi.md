# Lý thuyết gói Q: bộ nhớ đổi số lượt gọi drafter như thế nào (23/12/2026)

Trạng thái: chứng minh đầy đủ cho cây W32 thuần (`fuse_only`), horizon cố định. Chưa gồm nút dự phòng (hedge) và luật dừng
thích nghi của method chính. Test: `tests/test_packet_theory.py`. Mã: `scripts/packet_theory.py`.

Tên G0–G3 (gói) để không lẫn với "Định lý 1" (luật dừng) và "Mệnh đề 2" (hedge) cũ, đã bỏ từ 17/12.

## Thiết lập

Xét một vòng. Theo Mệnh đề 1, bản nháp `d_0 … d_{n-1}` là chuỗi greedy của Q và không phụ thuộc bộ nhớ. Bộ nhớ chỉ đổi cách
chia chuỗi này thành các **gói**, mỗi gói là một lượt forward của Q.

Từ vị trí `i`, cây được dựng best-first:
- Nút là một đường token `p = (t_1, …, t_k)`, `k ≤ H − i − 1` (giới hạn độ sâu tính theo vị trí tuyệt đối).
- Điểm `s_i(p) = λ^{k−1} ∏_j w(t_j | c_j)`, `λ > 0`; `c_j` là vài token ngay trước `t_j` trong văn bản ghép `ngữ cảnh + d_{<i} + p`.
  Trọng số chuẩn hoá `w` và tập con tối đa K token chỉ phụ thuộc `c_j` và bộ nhớ, bộ nhớ không đổi trong vòng.
- Mỗi bước lấy nút điểm cao nhất trong hàng đợi, hoà thì theo thứ tự từ điển của đường, tới khi đủ `W` nút.

Gọi `m` là số token đúng liên tiếp có trong cây. Gói kết thúc ở `J(i) = min(n, i + m + 1)`: `m` token được kiểm cùng một token
Q tự sinh. Đặt `V(n) = 0`, `V(i) = 1 + V(J(i))`; `V(0)` là số lượt Q của vòng.

## Bổ đề G0 (đơn điệu). `J(i) ≤ J(i+1)` với mọi `i < n − 1`.

*Chứng minh.* Nếu `m = 0` thì `J(i) = i + 1 < J(i+1)`. Xét `m ≥ 1`, khi đó cây từ `i` chứa nút `d_i`. Với mỗi hậu duệ
`(d_i) + p` của nút này, văn bản ghép trùng với văn bản ghép của `p` khi gốc ở `i + 1`. Do đó `s_i((d_i)+p) = λ w(d_i | ·) · s_{i+1}(p)`,
tức mọi điểm nhân cùng một hằng số dương; tập con, giới hạn độ sâu và thứ tự hoà cũng giữ nguyên. Vì best-first luôn lấy nút
lớn nhất trong hàng đợi, thứ tự lấy các hậu duệ của `d_i` trong cây `i` đúng bằng thứ tự lấy nút của cây `i + 1` (quy nạp theo số
hậu duệ đã lấy: phần hàng đợi nằm dưới `d_i` trùng với hàng đợi của cây `i + 1`). Cây `i` có tối đa `W` nút, kể cả `d_i`, nên chứa tối đa `W − 1`
hậu duệ, và cây `i + 1` chứa tất cả chúng. Trong đó có `m − 1` token đúng tiếp theo. Vậy `J(i+1) ≥ (i+1) + (m−1) + 1 = J(i)`
(sau khi chặn ở `n`). ∎

**Hệ quả.** `V` không tăng theo vị trí, và `V(j) − V(j+1) ∈ {0, 1}`. *(Lặp `J` từ `i ≤ j` giữ thứ tự nên `V(i) ≥ V(j)`; với
`i < j ≤ J(i)` có `V(i) − 1 = V(J(i)) ≤ V(j) ≤ V(i)`.)*

## Định lý G1 (trội từng điểm). Nếu `J_B(i) ≥ J_A(i)` với mọi `i` thì `V_B(0) ≤ V_A(0)`.

*Chứng minh.* Nếu sau k gói `b_k ≥ a_k` thì `b_{k+1} = J_B(b_k) ≥ J_A(b_k) ≥ J_A(a_k) = a_{k+1}`, dùng Bổ đề G0 cho A. ∎

**Hệ quả (bề rộng).** Tăng `W` không bao giờ làm tăng số lượt Q: cây rộng hơn chứa mọi nút của cây hẹp. Bề rộng chỉ có giá
phải trả ở ms mỗi lượt.

## Định lý G2 (giá trị từng gói, và cận của tác hại)

Cho A là bộ nhớ nền, B là bộ nhớ khác. Ở vị trí `i` mà B đi qua, đổi một gói rồi tiếp tục theo A đáng giá
`g(i) = V_A(J_A(i)) − V_A(J_B(i))` lượt Q. Khi đó:

1. `V_A(0) − V_B(0) = Σ_i g(i)`, tổng trên các vị trí B đi qua (triệt tiêu liên tiếp).
2. Gói dài hơn `δ` token đáng giá từ **0 đến δ** lượt.
3. Gói ngắn hơn, dù ngắn bao nhiêu, mất **tối đa 1** lượt: `g(i) ∈ {−1, 0}`.

Suy ra `V_B(0) − V_A(0) ≤ #{gói của B ngắn hơn gói của A}`.

*Chứng minh.* (2) theo hệ quả của Bổ đề G0. (3): `i < J_B(i) < J_A(i)` nên `V_A(J_B(i)) ∈ {V_A(i) − 1, V_A(i)}`, còn
`V_A(J_A(i)) = V_A(i) − 1`. ∎

*Ý nghĩa.* Lợi và hại của bộ nhớ không đối xứng. Ứng viên đúng thêm vào có thể xoá nhiều lượt trong một gói; ứng viên cạnh tranh
đẩy token đúng ra khỏi cây chỉ gây thêm tối đa một lượt ở gói đó. Hại lớn chỉ xảy ra khi nhiều gói cùng bị ngắn đi.

## Định lý G3 (oracle). Trong các chính sách chọn một trong nhiều bộ nhớ ở mỗi gói, luôn chọn gói đi xa nhất là tối ưu.

*Chứng minh.* `F = max_m J_m` không giảm và trội mọi lựa chọn; áp lập luận của Định lý G1. ∎

## Kiểm trên log GPU (hậu nghiệm)

| | Qwen toán | Llama toán | Qwen code* |
|---|---|---|---|
| Vòng; khớp số gói GPU | 4.477 / 4.477 | 4.776 / 4.776 | 5.585 / 5.625 |
| Cặp vị trí liền kề (18 cấu hình) | 1.171.656 | 1.249.578 | 824.994 |
| Vi phạm Bổ đề G0, số thực dấu phẩy động | 0 | 3 | 1 |
| Vi phạm Bổ đề G0, số hữu tỉ chính xác | 0 | 0 | 0 |
| Gói ngắn hơn khi bật kho; mất quá 1 lượt | 2.456; 0 | 2.907; 0 | 1.512; 0 |
| Gói dài hơn khi bật kho; g < 0 | 5.155; 0 | 4.859; 0 | 3.542; 0 |
| Lượt tiết kiệm / mất / ròng | 4.665 / 1.482 / 3.183 | 4.458 / 1.735 / 2.723 | 4.186 / 850 / 3.336 |

\* Trace dừng thích nghi, nên là replay có điều kiện trên độ dài nháp đã ghi.

4 vi phạm đều do làm tròn: tích float đổi thứ tự hai nút có điểm bằng nhau. Dữ liệu: `experiments/packet_2026_12_23/`.

**Gói dài hơn nhưng không tiết kiệm lượt nào:** 29,3% [27,8; 30,8] (Qwen), 27,9% [26,4; 29,4] (Llama), 16,4% [15,2; 17,7]
(code). Tỉ lệ này phụ thuộc bộ nhớ nền: đảo chiều so sánh cho 42,4%, 39,5% và 47,8%. Không dùng làm con số chính.

## Phạm vi và điều chưa có

- Không áp cho nút hedge (ngân sách chung cho hai nhánh) và luật dừng thích nghi (bộ nhớ có thể đổi độ dài nháp).
- Đếm lượt, không phải thời gian. Trên T4 giá mỗi lượt gần như không đổi theo bộ nhớ, tăng nhẹ theo bề rộng.
- Quy hoạch động và lập luận tham lam là công cụ chuẩn. Phần của bài là áp chúng vào chi phí drafter và cận tác hại.
- Chưa tra literature riêng cho Định lý G2; cần làm trước khi viết "first".
