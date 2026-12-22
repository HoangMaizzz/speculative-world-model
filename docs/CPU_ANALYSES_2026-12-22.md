# Phân tích CPU ngày 22/12/2026

Số liệu trong `experiments/cpu_2026_12_22/`; bảng đăng ký trước trong `docs/PREREGISTRATION_TABLE.md`.

## 1. Bảng đăng ký trước (`scripts/preregistration_table.py`)
Từ lịch sử git của sổ dự đoán: 89 dự đoán có dòng định nghĩa; 83 đã chấm, mọi dự đoán có commit ghi trước commit chấm
(không ca nào chấm trước khi ghi). Còn lại: P48, P49 rút trước khi chạy; P87–P90 chờ M5.

## 2. Chi phí phụ theo arm (`overheads_by_arm.csv`, phiên table_qwen T4 và GB10, 200 câu)
- Method (`fixed2_stop+mem_all`): prefill 134 ms mỗi câu trên T4 (2,6% thời gian), 102 ms trên GB10; bộ nhớ GPU thêm đỉnh
  132 MiB (T4) / 83 MiB (GB10), trung vị 60 / 52 MiB; dựng cây Q 0,33 / 0,13 ms mỗi token; bảo trì bộ nhớ (feedback, cập nhật
  index) 0,21 / 0,06 ms mỗi token, tức khoảng 1% thời gian mỗi token.
- Baseline: Ouroboros đỉnh 176 MiB, HF assisted 155 MiB, target 122 MiB (T4). REST dựng datastore 17,5 s (T4) / 8,2 s (GB10).
- Index bộ nhớ Qwen/toán (3.000 output, 721.451 token, 554.894 khoá): dựng 18,3 s trên CPU, 319 MiB heap Python.

## 3. Trùng gần đúng (`near_duplicates.csv`)
8-gram token của prompt (bỏ 19 n-gram mẫu chat có ở > 20% prompt), mỗi câu đánh giá so với mọi prompt của hai kho bộ nhớ.
Không câu nào trùng ID với kho. Jaccard lớn nhất: table_code `mbpp:431` với `mbpp_validation:530` 0,51 (độ chứa 0,65), các
cặp khác ≤ 0,47 (table_qwen `math500:227` với `math_train:precalculus:286`); holdout_mixed ≤ 0,41. Không cặp nào có độ chứa
≥ 0,8. Bỏ `mbpp:431` khỏi table_code: tốc độ method so với target 2,951× → 2,949×.

## 4. Thang theo nguồn bộ nhớ (`source_ladder.csv`, replay 16 tổ hợp của review 17/12)
Thứ tự: không nguồn (chỉ seed) → + lịch sử câu → + hậu tố bị từ chối → + output các câu trước → + corpus ngoài. Bậc thang
tính trên lượt gói Q; quy ra thời gian theo 1/(1 − r·s) với s = 0,57 (gần đúng).

| Bộ | + lịch sử | + hậu tố | + output trước | + corpus | Tích luỹ |
|---|---|---|---|---|---|
| Qwen toán | −31,3% | −14,4% | −6,4% | −12,3% | −51,7% |
| Qwen code | −38,7% | −4,1% | −15,3% | −8,9% | −54,6% |
| Llama toán | −33,5% | −20,2% | −5,6% | −9,8% | −54,8% |
| Hỗn hợp (holdout) | −34,1% | −3,4% | −10,9% | −10,3% | −49,1% |
| Llama thích nghi | −38,1% | −7,0% | −8,0% | −7,4% | −50,9% |

CI bootstrap của mỗi bậc đều không chứa 0 (xem CSV). Lịch sử câu là bậc lớn nhất ở mọi bộ; hậu tố bị từ chối đáng giá ở toán
(14–20%), ít ở code và hỗn hợp (3–4%); output các câu trước đáng giá ở code (15%).

## 5. Rà code cây (`tests/test_tree_audit.py`)
8 cặp model nhỏ ngẫu nhiên × 3 prompt × 6 arm (fixed2_stop, fixed2_fcost, fuse_only, fuse_stop, chain_store, roots_stop),
ngân sách output 1–40 token, bộ nhớ chứa đáp án, gần đúng đáp án hoặc nhiễu nhiều EOS: 144 lần giải mã đều ra đúng output
greedy của target; tổng token phát ra mỗi vòng khớp; replay không cần P của fixed2_fcost cho lại đúng từng vòng. Các assert
trong decoder kiểm độ dài KV của Q và P sau mỗi vòng.

## 6. File ngoài repo
46 file kết quả ZIP từ thư mục dự án chưa có trong git (do `.gitignore` bỏ `*.zip`) nay ở `experiments/archive/` (53 MiB;
5 file trùng nội dung với bản đã có không chép lại). Thư mục review 17/12 (script CPU, CSV, phân tích Spec-Bench) ở
`experiments/review_2026-12-17/`. Các thư mục `review2_tests`, `batch1/2_results`, `utility_tree_results` không còn trên máy;
số liệu của chúng đã nằm trong sổ dự đoán và các CSV của review.

## 7. Việc trùng với Mở rộng 1
"Replay mô phỏng cả hai nút hedge để khớp 100% số vòng của fixed2_stop": thay bằng replay không cần P của Mở rộng 1, chạy
đúng mã decoder (gồm hedge) với luật dừng chi phí cố định; khớp từng vòng trên CPU, kiểm trên GPU ở M5 (P87).
