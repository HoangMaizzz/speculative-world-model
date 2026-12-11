# Đánh giá đầy đủ 200 câu mới (`scripts/kaggle_full_eval.py`)

Mục tiêu: một lần chạy cho đủ số liệu để đánh giá hướng "hedging trong lượt Q + phân tích call-bound",
cùng toàn bộ baseline đối chứng, trên 100 câu MATH-500 và 100 câu GSM8K chưa từng dùng.

## Bộ câu hỏi

`configs/full_eval_200.json` chứa 100 chỉ số MATH-500 và 100 chỉ số GSM8K (test split), bốc bằng
`random.Random("full-eval-200-v1")` từ các chỉ số còn lại sau khi loại mọi ID `math500:`/`gsm8k:` có trong
repo và trong mọi file kết quả ở `E:\LLM Lab\Speculative World model` (271 MATH, 299 GSM8K đã dùng). Danh
sách đã loại nằm trong trường `historical`. Lúc chạy, script kiểm tra lại không trùng seed corpus và
prompt cũ của dataset `e2e-60`. Ngưỡng dừng và hazard prior được chọn trên bộ trace 100 câu cũ, nên bộ
200 câu này là tập test độc lập.

## 15 cấu hình

| Nhóm | Cấu hình | Vai trò |
|---|---|---|
| Tham chiếu | `target_ar` | P greedy một token mỗi lượt; chuẩn để kiểm tra lossless và tính tăng tốc tuyệt đối |
| Baseline ngoài | `vanilla_sd` | AR–AR thường: Q nháp 16 token, không retrieval |
| | `ouro4_reset`, `ouro4_hist` | Ouroboros γ=4, phrase pool reset mỗi câu / giữ xuyên câu |
| Họ cây retrieval | `w32_backoff`, `fuse_only` | Baseline của bạn và bản gộp KV fill |
| Quy tắc dừng | `fuse_len8` | Draft cố định 8 token |
| | `fuse_static` | Ngưỡng cố định S < 0,55 trên hazard đóng băng (dạng SpecDec++) |
| | `fuse_qconf` | Ngưỡng ∏ p_top1(Q) < 0,5, không dùng nhãn P (dạng confidence/AdaEDL) |
| | `fuse_stop` | Dừng theo chi phí (của mình) |
| Hedging | `fixed2` | Lane trong lượt Q, không dừng |
| | `roots_stop` | Chỉ runner-up do P verify + dừng |
| | `fixed2_stop` | **Method sạch**: lane + dừng, không top-4, không budgeted |
| | `fixed2_qconf` | Lane + ngưỡng confidence |
| | `top4_budgeted_stop` | Bản tốt nhất lần trước, để nối tiếp kết quả |

Thứ tự chạy là một hoán vị cố định xoay vòng theo vị trí câu, nên mỗi cấu hình đứng ở mỗi vị trí số lần
như nhau. Mỗi cấu hình có online corpus riêng (16 tài liệu seed + output của chính nó).

## Đầu ra

- `full_eval_results.zip`: `manifest.json`, `summary.json`, `per_prompt.csv`, `rows/NNN.json` (token, từng
  round, bộ đếm thời gian), `preflight.json`, và trạng thái phrase pool của `ouro4_hist`.
- Mỗi output được so từng token với `target_ar`. Với mỗi cặp lệch, script lưu logit của P tại vị trí lệch
  đầu tiên (top-1, top-2, khoảng cách, hạng của token lệch) để phân biệt near-tie fp16 với lỗi logic.
- `full_eval_analysis.zip` + `full_eval_report.md`: bảng chính (tok/s, tăng tốc so với target-only P và
  W32 kèm CI 95%, khớp output, lượt Q/P mỗi token), bảng quy tắc dừng, bảng hedging, theo domain, mọi cặp
  đối chứng (CI bootstrap phân tầng theo domain và block bootstrap 10 câu), bảng lệch output, hồi quy mô
  hình chi phí, kiểm tra thiên lệch theo thứ tự chạy, và các dòng kết luận tự động. Có thể chạy lại
  offline: `python scripts/full_eval_report.py full_eval_results.zip`.

## Thời gian và chạy tiếp

Ước tính khoảng 2 phút mỗi câu cho cả 15 cấu hình, tức 7–8 giờ. Script tự dừng trước khi bắt đầu một
câu mới nếu đã quá `--hours` (mặc định 11), ghi kết quả và báo cáo tạm. Khi đó lưu output của notebook,
thêm file ZIP làm input và đặt `RESUME` trong cell để chạy tiếp; trạng thái handoff và phrase pool được
khôi phục từ ZIP.
