# Hướng dẫn chạy phép so chính trên máy GB10

Gói này đo tốc độ sinh chữ của MimirDraft so với các phương pháp công khai mạnh nhất. Bạn chỉ cần chạy vài lệnh, để máy tự chạy khoảng 6 giờ, rồi gửi lại **một file zip**.

**Không cần** quyền admin (sudo) hay Docker. Gói không cài gì ra ngoài thư mục của nó, trừ model tải vào thư mục cache.

| Phần | Model | Số câu | So với |
|---|---|---|---|
| A | Qwen2.5 1.5B → 7B | 300 | SuffixDecoding |
| B | Llama 1B → 8B | 200 | SuffixDecoding, Token Recycling, DFlash |

## 1. Cần có

| Mục | Yêu cầu | Lệnh kiểm tra |
|---|---|---|
| Máy | NVIDIA GB10 (DGX Spark) | `nvidia-smi` |
| Trình biên dịch | `g++`, `git`, `curl` (thường có sẵn) | `g++ --version` |
| Ổ đĩa trống | 55 GB: model 40 GB, môi trường khoảng 10 GB | `df -h ~` |
| Bộ nhớ trống | **45 GB** trong 128 GB dùng chung | `free -g` (cột available) |
| GPU | **Rảnh trong lúc chạy.** Bài này đo tốc độ, chạy chung với việc khác thì số bị sai | `nvidia-smi` |
| Mạng | Vào được huggingface.co, pypi.org, download.pytorch.org, github.com, astral.sh | |

Nếu máy còn thư mục `gb10_package` hoặc `gb10_test4` của các lần trước, hãy giải nén gói này **cạnh** thư mục đó để dùng lại môi trường. Model đã tải trước đây cũng được dùng lại. Nếu test 4 đang chạy, đợi nó xong đã.

## 2. Token Hugging Face (chỉ cho phần B)

Llama là model phải xin quyền. Nếu máy đã tải Llama từ lần chạy trước thì **bỏ qua mục này**.

1. Đăng nhập huggingface.co, mở trang của `meta-llama/Llama-3.1-8B-Instruct` và `meta-llama/Llama-3.2-1B-Instruct`, bấm chấp nhận điều khoản. Đợi trang báo đã được cấp quyền.
2. Vào Settings → Access Tokens, tạo token loại **Read**.
3. Trong terminal sẽ dùng để chạy, gõ lệnh dưới, dán token rồi Enter. Màn hình không hiện gì là đúng.

```bash
read -rs HF_TOKEN && export HF_TOKEN
```

Token chỉ nằm trong terminal đó, không được ghi ra file nào của gói. Đừng gửi token cho ai hay dán vào tin nhắn. Chạy xong thì thu hồi nó trên trang Hugging Face.

Chưa có quyền Llama? Chạy phần A trước (xem mục 3), khi nào có quyền thì chạy tiếp phần B.

## 3. Chạy

Chép file zip vào máy GB10, mở terminal ở thư mục chứa nó:

```bash
unzip gb10_main_package.zip
cd gb10_main
bash run_main.sh setup
bash run_main.sh start
```

- **`setup`** cài Python và PyTorch vào thư mục `env/` của gói, mất 15–30 phút. Nếu tìm thấy môi trường của lần chạy trước, nó dùng lại và xong ngay.
- **`start`** tự kiểm tra máy, tải model, chạy thử 10 câu, rồi chạy đủ, lần lượt phần A và phần B. Nó chạy nền: sau khi thấy dòng `Đã chạy nền`, bạn có thể đóng terminal hoặc ngắt SSH.

Chỉ chạy một phần:

```bash
PARTS=A bash run_main.sh start        # chỉ phần A, không cần token
PARTS=AB bash run_main.sh start       # sau đó chạy tiếp phần B; phần A đã xong được bỏ qua
```

Đợi vài phút rồi xem thử:

```bash
bash run_main.sh status
```

Nếu thấy `Đang chạy (PID ...)` là ổn. Nếu thấy `CÓ VẤN ĐỀ`, xem mục 7.

## 4. Mất bao lâu

Ước tính từ tốc độ đo trên GB10 ở lần chạy 22/12. DFlash chưa từng chạy trên máy này.

| Bước | Thời gian |
|---|---|
| `setup` | 15–30 phút (0 nếu dùng lại môi trường cũ) |
| Tải model (40 GB) | 20 phút – 2 giờ, tùy mạng (0 nếu đã có) |
| Phần A: chạy thử 10 câu, rồi 300 câu | khoảng 3 giờ |
| Phần B: chạy thử 10 câu, rồi 200 câu | khoảng 2,5 giờ |

`status` in thời gian còn lại tính từ tốc độ thật.

## 5. Trong lúc chạy

| Muốn | Lệnh |
|---|---|
| Xem tiến độ và thời gian còn lại | `bash run_main.sh status` |
| Xem log trực tiếp (Ctrl-C để thoát, việc chạy không bị dừng) | `bash run_main.sh log` |
| Tạm dừng | `bash run_main.sh stop` |
| Chạy tiếp sau khi dừng, mất điện hoặc bị lỗi | `bash run_main.sh start` |

Chạy tiếp luôn bắt đầu từ câu còn dở, không mất kết quả đã có. Lệnh `stop` chỉ dừng tiến trình của gói này.

**Nếu máy có người khác dùng GPU:** muốn script tự đợi đến khi GPU rảnh mới bắt đầu, dùng:

```bash
SWM_WAIT_IDLE=1 bash run_main.sh start
```

Nếu có người vào dùng giữa chừng, nó vẫn chạy tiếp và ghi lại những lúc đó. Khi ấy tốt nhất là `stop`, đợi GPU rảnh rồi `start` lại.

## 6. Khi xong

`status` in ra `ĐÃ XONG` và đường dẫn file. Gửi lại đúng một file:

```
gb10_main/results/gb10_main_results.zip      (khoảng 10–20 MB)
```

File này chứa câu trả lời của model, thời gian đo, log chạy, thông tin máy (GPU, CPU, driver) và tên các tiến trình khác dùng GPU trong lúc chạy. Không có mật khẩu hay token.

Xong phần A là đã có file này với kết quả của phần A, nên có thể gửi trước.

**Chưa cần xóa gì** cho tới khi người nhờ bạn xác nhận file dùng được. Sau đó, để dọn máy, xóa thư mục `gb10_main` và, nếu không dùng cho việc khác, các model trong `~/.cache/huggingface/hub/`: `models--Qwen--Qwen2.5-7B-Instruct`, `models--Qwen--Qwen2.5-1.5B-Instruct`, `models--meta-llama--Llama-3.1-8B-Instruct`, `models--meta-llama--Llama-3.2-1B-Instruct`, `models--z-lab--LLaMA3.1-8B-Instruct-DFlash-UltraChat`.

## 7. Khi có lỗi

| Thấy gì | Làm gì |
|---|---|
| `Chưa tải được meta-llama/...` | Token chưa có trong terminal này, hoặc tài khoản chưa được cấp quyền Llama. Làm lại mục 2 rồi `start`, hoặc chạy `PARTS=A` trước |
| `Bộ nhớ trống ... GB, cần 45 GB` | Có chương trình khác đang chiếm bộ nhớ. Đợi nó xong rồi `start` lại |
| `Ổ đĩa ... chỉ còn ... GB` | Dùng ổ khác: `HF_CACHE=/duong/dan/o/khac bash run_main.sh start`. Lần nào chạy `start` cũng phải thêm phần `HF_CACHE=...` này |
| `Chưa tải xong ...` | Mạng tới huggingface.co bị ngắt. Chạy lại `start`, phần đã tải được giữ lại |
| `CUDA không dùng được` | Thử `nvidia-smi`. Nếu lệnh đó cũng lỗi thì tài khoản chưa được cấp quyền GPU |
| `Không biên dịch được mã C++` | Máy thiếu `g++`. Đây là việc duy nhất có thể phải nhờ quản trị: cài gói `build-essential` |
| `CUDA out of memory` hoặc tiến trình tự biến mất | Hết bộ nhớ dùng chung. Kiểm tra `free -g`, đợi có đủ 45 GB rồi `start` lại |
| `Dừng để kiểm lại; hãy gửi lại thư mục results` | Lần chạy thử phát hiện số bất thường. Đừng chạy lại; nén thư mục `results` rồi gửi lại |
| `results/ chứa kết quả của phiên bản khác` | Đổi tên thư mục `results` thành `results_cu` rồi `start` lại |
| `setup` lỗi giữa chừng | Chạy lại `setup`, nó chỉ làm phần còn thiếu |
| Lỗi khác | Gửi lại file `results/run.log` và, nếu lỗi ở bước `setup`, `results/setup.log` |

## 8. Dành cho người phân tích

- Code ở commit ghi trong `repo/REVISION.txt`. Runner: `repo/scripts/mimir_gb10_main.py`; DFlash: `repo/scripts/dflash_baseline.py`; chấm: `repo/scripts/mimir_score6.py`.
- Mỗi phần chạy trong một tiến trình, mọi cấu hình theo thứ tự Williams trong từng câu. Lần chạy thử dùng bộ nhớ riêng rồi bỏ, nên không ảnh hưởng phần chính.
- Dự đoán: P169–P177 trong `docs/MEMORY_E2E_PREDICTIONS.vi.md`.
