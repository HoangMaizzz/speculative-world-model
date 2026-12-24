# MimirDraft (trước gọi là ReCALL) trên CPU: kết quả (24/12/2026)

Ngưỡng và cách đọc mô tả chốt trước ở `PROTOCOL.vi.md` (commit `9385438`). Chạy lại: `python3 run_all.py THU_MUC_TAM` (khoảng 5 phút, cần g++ và numpy).
Số đầy đủ: `summary.json`; số lượt từng câu: `per_prompt_calls.csv.gz`.

**Kiểm code.** Bản trọng số cố định khớp log GPU tới từng vòng: 22.640 / 25.819 (Qwen toán, có / không kho), 25.023 (Llama), 68.977 (Spec-Bench).
`check_recall.py` là bản ReCALL thứ hai viết độc lập: 1.075 lượt gọi trùng số nút, chỗ dừng và số token thiếu; gradient khớp sai phân số.
Đây vẫn là bản cài lại từ mô tả; chưa đối chiếu với `recall.hpp` của tác giả.

% lượt drafter bớt được, nháp cố định 16 token, 200 câu mỗi bộ, CI 95% bootstrap theo câu:

| | Qwen toán | Qwen code | Llama toán |
|---|---|---|---|
| ReCALL 64 so với cố định 32 | 15,45 [14,93; 15,99] | 18,07 [17,30; 18,93] | 16,60 [16,04; 17,16] |
| ReCALL 64 so với cố định 64 | 9,42 [8,88; 9,98] | 12,27 [11,47; 13,17] | 11,21 [10,67; 11,76] |
| ReCALL 64 so với cố định 64 đã chỉnh (trọng số kho 0,1) | 5,03 [4,47; 5,58] | 8,49 [7,70; 9,40] | 6,15 [5,63; 6,67] |
| ReCALL 64 so với bản không học | 12,62 [12,14; 13,09] | 13,45 [12,96; 13,96] | 13,67 [13,18; 14,16] |
| ReCALL 32 so với cố định 32 | 8,10 [7,57; 8,62] | 11,25 [10,45; 12,15] | 9,29 [8,73; 9,85] |
| ReCALL 32 so với bảng đếm 32 | 4,65 [4,11; 5,18] | 7,23 [6,44; 8,14] | 5,14 [4,59; 5,68] |
| ReCALL 64 so với bản bỏ nguồn nháp cũ | 0,72 [0,41; 1,03] | 2,71 [2,13; 3,44] | 0,85 [0,50; 1,19] |
| **Bản MimirDraft của kịch bản:** so với cố định 64, trọng số kho 0,25 | 5,96 [5,43; 6,49] | 9,21 [8,46; 10,07] | 7,66 [7,14; 8,18] |
| **Bản MimirDraft của kịch bản:** so với bảng đếm 64 + nguồn nháp cũ 0,25 | 4,64 [4,08; 5,19] | 5,71 [5,10; 6,31] | 5,53 [5,01; 6,06] |
| *Thêm sau:* ReCALL 64 so với trọng số học sẵn trên 100 câu toán dev rồi khóa | 0,11 [−0,20; 0,42] | 3,54 [3,01; 4,10] | −0,03 [−0,29; 0,24] |

**Cổng lên GPU: qua.** 15,45% (cần 8), 9,42% (cần 3), tốn thêm 0,10 ms mỗi lượt (trần 0,3).
**Test 2: đạt.** 4 nguồn nhiễu: cố định +25,07%, chia đều +15,34%, bảng đếm +15,39%, ReCALL +1,73% [1,38; 2,08].
**Test 3: đạt.** Khối 2–4, học liên tục bớt 12,55% [11,84; 13,33] so với bản khóa, 10/10 thứ tự cùng chiều. Bản khóa chỉ ngang trọng số cố định (−0,09% [−1,10; 0,83]).
**Test 5 (hai nhóm).** ReCALL 64 so với cố định 64: MT-Bench 11,30% [10,57; 12,00], tóm tắt 10,56% [9,92; 11,20].

**Bổ sung theo bản kịch bản MimirDraft** (hai đối thủ mới, commit `24c9082` trước khi chạy). Kịch bản dự đoán ít hơn 3–6% lượt so với mỗi đối thủ: so với bảng đếm
đúng khoảng ở cả ba bộ; so với cố định 64 (0,25) đúng trên Qwen toán, cao hơn khoảng ở code và Llama. Bảng đếm 32 kèm nguồn nháp cũ ra 21.491 lượt trên Qwen toán,
so với 21.471 ở P81 (log 22.636 lượt). Trọng số kho 0,1 chọn trên dev cần ít lượt hơn 0,25 ở cả ba bộ (0,8–1,6%).

**Giới hạn.** Đếm lượt, chưa đo tốc độ. Bản có luật dừng là ước lượng có điều kiện: độ dài nháp trong log do cây cố định 32 quyết định nên nghiêng về bản đó.
Lưới trọng số kho đăng ký có giá trị tốt nhất ở mép (0,1); thử thêm 0,05 và 0,02 sau đó không tốt hơn (10.968 và 11.087 so với 10.966 lượt).
Arm "trọng số học sẵn trên dev" và hai điểm lưới này được thêm sau khi đã thấy kết quả test 1.
