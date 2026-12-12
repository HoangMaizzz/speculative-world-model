# Phép thử dư địa: tái sử dụng suffix và quản lý bộ nhớ trên chuỗi suy luận dài

Phép thử này quyết định có tiếp tục hướng "tái sử dụng suffix + quản lý bộ nhớ khi học online" hay không. Trên
MATH/GSM8K với output 256 token, hướng này đã cạn: Belady chỉ hơn FIFO khoảng 1%, bộ nhớ sửa lỗi của drafter
khoảng 0,5%, và phần nháp thừa còn lại sau stop chỉ cho tối đa khoảng 7%. Câu hỏi ở đây là: trên quỹ đạo suy luận
dài hàng nghìn token, có bài toán bộ nhớ thật hay không. Không có speculative decoding trong lần chạy GPU, chỉ có
target sinh greedy và drafter teacher-forced. Mọi phép thay thế được phát lại trên CPU.

## Thiết lập (cố định trước khi chạy)

| Mục | Giá trị |
|---|---|
| Target | deepseek-ai/DeepSeek-R1-Distill-Qwen-7B, FP16, chia 14/14 tầng trên hai T4, greedy |
| Drafter | deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B, FP16, teacher-forced trên quỹ đạo của target |
| Revision model | Lấy SHA tại thời điểm chạy và ghi vào manifest; lần resume dùng lại đúng SHA đó |
| Câu hỏi | 40 bài MATH-500 (revision trong source-lock): 14 bài level 5, 13 level 4, 13 level 3, chọn bằng `Random("longcot-reuse-40-v1")`, xen kẽ theo level |
| Prompt | Đề + `\nPlease reason step by step, and put your final answer within \boxed{}.`, chat template của target |
| Độ dài | Tối đa 4096 token output |

Drafter lưu argmax, log-prob top-1, hạng của token target và top-4 ID tại từng vị trí output.

## Phát lại trên CPU

Mỗi bước verify gửi một cây gồm:
- chuỗi Q dài tối đa 8 token: Q nháp greedy từ prefix đúng và dừng đúng tại vị trí đầu tiên argmax của Q khác token target;
- tối đa k tiếp nối suffix dài 8 token.

Bước đó chốt nhánh được chấp nhận dài nhất cộng một token của target. Chỉ số là **số token chốt mỗi bước verify**.

Nguồn suffix là khớp n-gram dài nhất (8, 6, 4, 3, 2), lấy từ hai chỗ:
- lịch sử của chính quỹ đạo: luôn dùng được, kiểu prompt lookup, không tính vào ngân sách;
- kho các quỹ đạo đã xong: tính theo khối 64 token, có ngân sách.

Với mỗi độ dài n-gram, lookup xét tối đa 64 lần xuất hiện gần nhất rồi lọc theo các khối còn trong kho.
Điểm tín dụng suy giảm theo số token thực đã đi qua. Nếu phần khớp đi qua ranh giới khối, mỗi khối nhận
tín dụng cho số token khớp thuộc khối đó.

| Nhóm cấu hình | Biến thể |
|---|---|
| Mốc | Q một mình; suffix một mình (chỉ quỹ đạo, hoặc quỹ đạo + kho); Q + suffix chỉ từ quỹ đạo |
| Chọn ứng viên (kho không giới hạn) | `recent`, `freq` (tiếp nối xuất hiện nhiều nhất), `credit` (điểm tiện ích có suy giảm từ phản hồi đã quan sát), `oracle` (biết trước, giới hạn trên); k = 4 và k = 1 |
| Dung lượng (`recent`, k = 4) | Ngân sách 512 đến 16384 token × xóa theo FIFO, LRU, tiện ích, Belady (biết trước thời điểm dùng lại, lấy từ lần chạy không giới hạn) |

Phát lại trên 4 thứ tự luồng: thứ tự đã lập kế hoạch và 3 hoán vị có seed. Quỹ đạo kết thúc bằng vòng lặp greedy
(đuôi tuần hoàn ≥ 3 lần lặp và ≥ 128 token) được báo riêng và **bị loại khỏi replay và kho suffix dùng để quyết định**.

## Quyết định (đăng ký trước, tính trên trung bình các thứ tự)

- **G1 – tái sử dụng có giá trị:** Q + suffix (kho không giới hạn, `recent`, k = 4) hơn Q một mình ít nhất **15%** token/bước.
- **G2a – dung lượng là bài toán thật:** tồn tại một ngân sách mà cả hai điều sau đều đúng:
  - ngân sách thực sự ràng buộc: không giới hạn hơn FIFO ít nhất 5%;
  - Belady hơn FIFO ít nhất **5%**.
- **G2b – chọn ứng viên là bài toán thật:** oracle hơn heuristic tốt nhất (`recent`, `freq`, `credit`) ít nhất **10%** ở k = 4.

**GO** = G1 và (G2a hoặc G2b). GO nghĩa là có một bài toán quản lý bộ nhớ hoặc chọn bộ nhớ đáng làm phương pháp
(ví dụ học chọn và giữ bộ nhớ từ phản hồi bị cắt của verifier), và khi đó mới tính tới GB10. **NO-GO** thì đóng
hướng suffix/bộ nhớ.

Báo cáo ghi kết quả từng thứ tự. Nếu các thứ tự không cùng kết luận, báo là không chắc chắn, không chọn thứ tự có lợi.
Smoke và checkpoint chưa đủ số câu tạo báo cáo tạm thời. Chỉ lần chạy đầy đủ với bốn thứ tự mới kết luận GO/NO-GO.

## Giới hạn đã biết

- Greedy trên model suy luận dễ lặp; cách dùng khuyến nghị là sampling ở nhiệt độ 0,6. Phép thử này đo cấu trúc
  tái sử dụng trong quỹ đạo greedy, không đo speculative sampling.
- Token/bước chưa tính chi phí: cây k + 1 nhánh tốn thêm node verify, còn lượt gọi Q tiết kiệm được nhờ suffix
  chưa được quy ra thời gian. Đây là phép đo dư địa, không phải speedup.
- Ngân sách tính bằng token, khoảng 10 byte/token. Ngân sách nhỏ chỉ thực tế khi kho nằm trên GPU (ví dụ bộ đệm
  vòng của vLLM) hoặc khi cần giới hạn chi phí tra cứu.

## Chạy

Kaggle: bật Internet, GPU T4 × 2, dán `kaggle/cell_longcot_reuse_40.py` vào một cell.
- Nên chạy `SMOKE = True` trước: 2 câu × 256 token.
- Hết giờ (exit code 3) thì phần đã xong vẫn được phân tích; đặt `RESUME` là `longcot_reuse_traces.zip` để chạy tiếp.

Đầu ra:
- `traces/longcot_reuse_traces.zip`: manifest, `traces.jsonl`, `drafter.jsonl`;
- `analysis/longcot_reuse_analysis.zip`: `longcot_reuse_report.md`, `longcot_reuse_summary.json`, `longcot_reuse_runs.csv`.

Phân tích lại trên máy bất kỳ (chỉ cần Python):

```bash
cd scripts
python longcot_reuse_analysis.py path/to/longcot_reuse_traces.zip --output out --orders 4
```
