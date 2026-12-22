# Chạy MT-Bench và Summarization trên Kaggle

## File cần mở và gắn

| File | Cách dùng |
|---|---|
| [SpecBench_T4x2.ipynb](SpecBench_T4x2.ipynb) | Import vào Kaggle Notebooks. Chọn Accelerator **GPU T4 x2** và bật Internet cho tải model và cài gói. |
| [specbench_kaggle_input.txt](specbench_kaggle_input.txt) | Upload file TXT này vào một Kaggle Dataset riêng, giữ nguyên tên, rồi gắn bằng Add Input. File chứa toàn bộ ZIP dưới dạng Base64. |
| [README.md](README.md) | Xem giao thức SB1–SB6, giả thuyết và cách diễn giải. |

Bundle đã chứa file câu hỏi Spec-Bench của tác giả, 16 seed, kho Qwen 3.000 output toán, lịch 240 request, code ở commit `416cc0cf35c436a2c6f2e145aca43a15e3bdc6c7` và bản vá thí nghiệm. Notebook kiểm tra SHA-256 từng file sau khi đọc ZIP. Qwen2.5-7B-Instruct và Qwen2.5-1.5B-Instruct tải từ Hugging Face theo revision khóa. Corpus hiện hữu chỉ dùng từ train. Notebook kiểm tra chồng lặp đầu vào và lưu danh sách tài liệu kho bị loại nếu có. Chọn cách dùng dataset riêng phù hợp với quyền sử dụng dữ liệu và mã nguồn của nhóm. [Spec-Bench](https://github.com/hemingkx/Spec-Bench)

**Nếu đã gắn dataset ZIP cũ**, có thể giữ dataset đó và import notebook đã sửa. Khi thấy manifest nhưng thiếu `repo/data/memory_corpus_v1.jsonl.gz`, notebook tải lại riêng file corpus từ commit khóa và xác minh SHA-256 trước khi mở. Dùng file TXT nếu muốn gắn lại dữ liệu mà không phụ thuộc vào đường tải corpus. File TXT giải mã ra đúng ZIP cũ và giữ nguyên hash manifest bên trong.

## Chế độ chạy

| MODE | Tác vụ |
|---|---|
| `all` | Pilot, đủ 8 arm trên 240 request, F01 kiểm chéo 60 request, sau đó replay và tạo bảng phân tích. Đây là mặc định. |
| `pilot` | 8 hội thoại hai lượt và 8 tài liệu tự soạn mặc định. In thời gian mỗi request, dùng để dự toán. Chạy trong một version riêng nếu muốn kiểm tra tài nguyên trước tập chính. |
| `gpu` | Chạy GPU và tạo checkpoint. Chuyển replay sang phiên CPU để dành thời gian GPU cho phép đo. |
| `replay` | Gắn bundle và `specbench_checkpoint.zip`. Có thể chọn CPU, dùng NumPy có sẵn của Kaggle. |

Chạy **Save Version** ở chế độ thực thi toàn bộ. Nếu tạm dừng theo ngân sách, gắn output của phiên cũ vào phiên sau. Notebook tự tìm `specbench_checkpoint.zip`. Nếu gắn nhiều phiên, điền `RESUME_PATH` ở ô cấu hình. Giữ cùng dataset đầu vào và cấu hình. Runner kiểm tra manifest trước khi tiếp tục và chỉ chạy những request còn thiếu. File JSON đã ghi sau mỗi request. ZIP được cập nhật mỗi 10 request và khi runner kết thúc. Nếu phiên bị máy chủ dừng đột ngột, phần output sẵn có phụ thuộc cơ chế lưu version của Kaggle. [Kaggle Notebooks](https://www.kaggle.com/docs/notebooks)

## Có vượt 12 giờ không?

**Dự kiến một phiên, cần kiểm tra bằng pilot.** Bảng Qwen toán cũ cho khoảng 0,269 giây trên mỗi token tổng hợp qua tám arm, lấy A11 làm số gần đúng cho F11 và A01 còn thiếu. Nếu trung bình sinh 128, 192 hoặc 256 token, thời gian đo chính cho 240 request lần lượt khoảng 2,3, 3,45 và 4,6 giờ máy 2×T4 theo phép quy đổi đó. Đây là mốc so sánh từ log toán. Tài liệu dài, PLD, audit gap, tải model, kiểm chéo, chỉ số và CPU replay có thể làm tổng thời gian tăng.

- Xem `pilot.json` và dòng thời gian dự kiến trong notebook. Pilot bao gồm đo lại 8 arm và tạo trước lịch sử cho lượt hai. Các tài liệu pilot được tự soạn và có thể dễ sao chép hơn dữ liệu thật.
- Nếu tổng tám arm mất **100 giây/request**, 240 request cần **6 giờ 40 phút**. **150 giây/request** tương ứng **10 giờ** cho phép đo chính, trước tải model và kiểm chéo. Nếu pilot dự báo gần mốc đó, chọn `gpu` và chuẩn bị nối phiên.
- Mặc định runner ngừng nhận request mới trước mốc **10,5 giờ** kể từ ô cấu hình. Notebook dành thời gian cho đóng gói hoặc replay. Có thể tiếp tục kiểm chéo riêng bằng checkpoint ngay cả khi đã đủ 240 hàng chính. Lần chạy mới cài gói và tải model lại nếu cache Kaggle chưa có. Kaggle ghi thời hạn 12 giờ cho phiên Save Version. [Kaggle Notebooks](https://www.kaggle.com/docs/notebooks)

## Pipeline và kết quả

1. Runner dùng cùng input P/Q, cố định phản hồi P ở lượt một của MT-Bench, reset trạng thái liên request và chạy các arm theo lịch Williams. Log chứa input, các token sinh, dấu lệch đầu tiên, số liệu thời gian và trace cố định. Đặt lại bộ luật dừng cho mỗi request để phù hợp thiết kế request độc lập. Ghi attention backend thật của repo vào manifest. Cổng `AUDIT_GAPS` đo lại logits bằng chính P FP16. Audit FP32 riêng theo ca cần phiên khác hoặc thiết lập riêng.
2. Replay dựng lại từng gói F11 và so với log trước khi tính F00/F01/F10/Fprev. F01 chạy GPU trên 60 lượt được chọn trước, không đưa timing của phần này vào bảng E2E. Bộ đo PLD có đồng bộ sau forward đầu để ghi prefill. Đây là instrumentation bổ sung so với bảng PLD cũ. Toàn bộ baseline vẫn sử dụng cùng input, cap và tiêu chí EOS.
3. Phân tích ghi [mẫu bảng theo từng request](measurements.csv), kết quả bootstrap theo ID, độ phủ hồi cứu SB6, so sánh E2E và cờ kiểm chéo. Quy tắc chấm chỉ cho biết có qua ngưỡng nghiên cứu đã đề xuất hay không. Chốt giả thuyết vào sổ dự đoán trước khi chạy tập test.

| Output Kaggle | Nội dung |
|---|---|
| `specbench_gpu/pilot.json` | Thời gian pilot, dự toán giờ máy cho phần chính |
| `specbench_checkpoint.zip` | Manifest, kho sau audit, hàng đã hoàn thành, lịch sử và kết quả F01 |
| `specbench_analysis/measurements_filled.csv` | Dữ liệu 240 lượt cho phân tích theo cặp |
| `specbench_analysis/replay_detail.json` | Q counts, phân rã R/U/K/E và độ phủ theo từng lượt |
| `specbench_analysis/summary.json` | CI, SB1–SB6, so baseline, correctness, latency, kiểm chéo và cờ cảnh báo |

Có thể replay trên máy Windows sau khi tải checkpoint. Giải nén bundle vào một thư mục mới rồi chạy Python có NumPy trong thư mục vừa giải nén.

```powershell
python -B replay_specbench.py --input 'E:/duong-dan/specbench_checkpoint.zip' --output 'E:/duong-dan/specbench_analysis'
```

Mã nguồn ở [run_specbench.py](run_specbench.py), [replay_specbench.py](replay_specbench.py), [specbench_common.py](specbench_common.py) và [analyze.py](analyze.py). [build_bundle.py](build_bundle.py) đóng gói lại runner từ tarball commit, file câu hỏi đã kiểm hash và seed ZIP. Khi cập nhật code cần build và upload phiên bản dataset mới. Cố định dataset cho toàn bộ các phiên resume của cùng đợt đo.

Kiểm chứng tại máy hiện tại đã qua cú pháp notebook, hash bundle, thiết kế lịch, checkpoint, phép tắt theo vị trí token và replay 419 vòng từ 20 request trong log GPU Qwen toán. Pipeline phân tích đã chạy đầy đủ trên 240 request giả lập, gồm 60 phép kiểm chéo. Notebook chưa chạy end-to-end trên 2×T4, nên chưa có số Spec-Bench hay thời gian pilot thật.
