# Hướng dẫn chạy test 4 trên máy GB10

Gói này đo tốc độ sinh chữ của một model lớn (Qwen2.5 **32B**) khi có một model nhỏ (Qwen2.5 1.5B) nháp trước. Bạn chỉ cần chạy vài lệnh, để máy tự chạy vài giờ, rồi gửi lại **một file zip**.

**Không cần** quyền admin (sudo), Docker, hay token Hugging Face. Gói không cài gì ra ngoài thư mục của nó, trừ model tải vào thư mục cache.

## 1. Cần có

| Mục | Yêu cầu | Lệnh kiểm tra |
|---|---|---|
| Máy | NVIDIA GB10 (DGX Spark) | `nvidia-smi` |
| Trình biên dịch | `g++`, `git`, `curl` (thường có sẵn) | `g++ --version` |
| Ổ đĩa trống | 85 GB: model 69 GB, môi trường khoảng 10 GB | `df -h ~` |
| Bộ nhớ trống | **80 GB** trong 128 GB dùng chung | `free -g` (cột available) |
| Mạng | Vào được huggingface.co, pypi.org, download.pytorch.org, github.com, astral.sh | |

## 2. Chạy: bốn lệnh

Chép file zip vào máy GB10, mở terminal ở thư mục chứa nó:

```bash
unzip gb10_test4_package.zip
cd gb10_test4
bash run_test4.sh setup
bash run_test4.sh start
```

- **`setup`** cài Python và PyTorch vào thư mục `env/` của gói, mất 15–30 phút. Nếu thư mục `gb10_package` của lần chạy trước nằm **cạnh** `gb10_test4`, script tự dùng lại môi trường của nó và bỏ qua bước này.
- **`start`** tự kiểm tra máy, tải model, rồi chạy. Nó chạy nền: sau khi thấy dòng `Đã chạy nền`, bạn có thể đóng terminal hoặc ngắt SSH.

Đợi khoảng 1 phút rồi xem thử:

```bash
bash run_test4.sh status
```

Nếu thấy `Đang chạy (PID ...)` là ổn. Nếu thấy `CÓ VẤN ĐỀ`, xem mục 6.

## 3. Mất bao lâu

Ước tính, chưa đo trên model 32B:

| Bước | Thời gian |
|---|---|
| `setup` | 15–30 phút (0 nếu dùng lại môi trường cũ) |
| Tải model (69 GB) | 0,5–3 giờ, tùy mạng |
| Nạp model và chạy thử | 5–20 phút |
| Hiệu chỉnh: 20 câu | khoảng 45 phút |
| Chạy chính: 100 câu | khoảng 4 giờ |

Khi đã chạy được vài câu, `status` in thời gian còn lại tính từ tốc độ thật.

## 4. Trong lúc chạy

| Muốn | Lệnh |
|---|---|
| Xem tiến độ và thời gian còn lại | `bash run_test4.sh status` |
| Xem log trực tiếp (Ctrl-C để thoát, việc chạy không bị dừng) | `bash run_test4.sh log` |
| Tạm dừng | `bash run_test4.sh stop` |
| Chạy tiếp sau khi dừng, mất điện hoặc bị lỗi | `bash run_test4.sh start` |

Chạy tiếp luôn bắt đầu từ câu còn dở, không mất kết quả đã có. Lệnh `stop` chỉ dừng tiến trình của gói này.

**Nếu máy có người khác dùng GPU cùng lúc:** kết quả đo thời gian sẽ bị nhiễu. Tốt nhất là chạy khi GPU rảnh. Muốn script tự đợi đến khi không còn ai dùng GPU, thay lệnh `start` bằng:

```bash
SWM_WAIT_IDLE=1 bash run_test4.sh start
```

Script chỉ đợi trước lúc nạp model. Nếu có người vào dùng giữa chừng, nó vẫn chạy tiếp và ghi lại những lúc đó để người phân tích biết.

## 5. Khi xong

`status` in ra `ĐÃ XONG` và đường dẫn file. Gửi lại đúng một file:

```
gb10_test4/results/gb10_test4_results.zip      (khoảng 5–10 MB)
```

File này chứa câu trả lời của model, thời gian đo, log chạy, và tên các tiến trình khác dùng GPU trong lúc chạy. Không có mật khẩu hay token.

**Chưa cần xóa gì** cho tới khi người nhờ bạn xác nhận file dùng được. Sau đó, để dọn máy, xóa thư mục `gb10_test4` và hai thư mục model:

```
~/.cache/huggingface/hub/models--Qwen--Qwen2.5-32B-Instruct      (65 GB)
~/.cache/huggingface/hub/models--Qwen--Qwen2.5-1.5B-Instruct     (3 GB)
```

Nếu bạn dùng các model này cho việc khác thì đừng xóa.

## 6. Khi có lỗi

| Thấy gì | Làm gì |
|---|---|
| `Bộ nhớ trống ... GB, cần 80 GB` | Có chương trình khác đang chiếm bộ nhớ. Đợi nó xong rồi `start` lại |
| `Ổ đĩa ... chỉ còn ... GB` | Dùng ổ khác: `HF_CACHE=/duong/dan/o/khac bash run_test4.sh start`. Lần nào chạy `start` cũng phải thêm phần `HF_CACHE=...` này |
| `Chưa tải xong ...` | Mạng tới huggingface.co bị ngắt. Chạy lại `start`, phần đã tải được giữ lại |
| `CUDA không dùng được` | Thử `nvidia-smi`. Nếu lệnh đó cũng lỗi thì tài khoản chưa được cấp quyền GPU |
| `Không biên dịch được bộ nhớ C++` | Máy thiếu `g++`. Đây là việc duy nhất có thể phải nhờ quản trị: cài gói `build-essential` |
| `CUDA out of memory` hoặc tiến trình tự biến mất | Hết bộ nhớ dùng chung. Kiểm tra `free -g`, đợi có đủ 80 GB rồi `start` lại |
| `results/ chứa kết quả của phiên bản khác` | Đổi tên thư mục `results` thành `results_cu` rồi `start` lại |
| `setup` lỗi giữa chừng | Chạy lại `setup`, nó chỉ làm phần còn thiếu |
| Lỗi khác | Gửi lại file `results/run.log` và, nếu lỗi ở bước `setup`, `results/setup.log` |

Dòng `Target gives non-finite or constant output in float16` rồi `Target runs in bfloat16` **không phải lỗi**: script tự đổi kiểu số và ghi lại.

## 7. Dành cho người phân tích

- Code ở commit ghi trong `repo/REVISION.txt`. Runner: `repo/scripts/mimir_gb10.py`; chấm: `repo/scripts/mimir_score4.py`.
- Dự báo (`forecast.json`) được tính từ 20 câu hiệu chỉnh và ghi một lần, trước câu chính đầu tiên. Giờ ghi và SHA-256 nằm trong `forecast_lock.json`. Bộ chấm tính lại từ dữ liệu thô và báo lỗi nếu không khớp.
- Dự đoán: P114, P132–P135 trong `docs/MEMORY_E2E_PREDICTIONS.vi.md`.
