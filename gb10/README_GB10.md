# Chạy bộ test GB10 (DGX Spark)

Gói này chạy lượt GB10 của bài: kiểm các dự đoán đã đăng ký trước **P43–P47** (cặp Qwen 1.5B→7B, toán) và **P55–P57**
(Llama 3.2-1B→3.1-8B so với EAGLE-3) trên một NVIDIA GB10, cùng model, FP16, greedy, cùng câu hỏi và cùng arm như trên
Kaggle T4.

**Không cần quyền admin (sudo), không cần Docker.** Mọi thứ cài vào thư mục `env/` bên trong gói: Python 3.12 riêng,
PyTorch 2.9.1 bản chính thức cho CUDA 13 (aarch64, hỗ trợ GB10). Không sửa gì ngoài thư mục gói và cache model.

## 1. Cần chuẩn bị

| Mục | Yêu cầu |
|---|---|
| Máy | NVIDIA DGX Spark hoặc máy GB10 khác (aarch64), DGX OS / Ubuntu 24.04 |
| Tài khoản | Tài khoản thường dùng được GPU (`nvidia-smi` chạy được), có `git`, `curl` và trình biên dịch C++ (`g++`; DGX OS có sẵn) |
| Ổ đĩa trống | ≥ 100 GB ở thư mục gói và ở cache model (môi trường ~10 GB, model ~45 GB, kết quả vài GB) |
| Mạng | Ra được download.pytorch.org, pypi.org, github.com, astral.sh, huggingface.co |
| Hugging Face | Token có quyền đọc `meta-llama/Llama-3.1-8B-Instruct` và `meta-llama/Llama-3.2-1B-Instruct` |

Kiểm nhanh trước: `nvidia-smi` (thấy GB10), `g++ --version`, `df -h ~`.

Thời gian dự kiến (ước tính, chưa đo trên GB10):

| Pha | Việc | Thời gian |
|---|---|---|
| setup | Tải Python, PyTorch, thư viện vào `env/` | 15–30 phút |
| check | Kiểm GPU, torch, biên dịch SuffixDecoding, quyền Llama | 2–3 phút |
| calib | Tải model (~45 GB) và chạy hiệu chỉnh 20 câu × 3 bộ | 1,5–2,5 giờ |
| e2e | table_qwen 200 câu × 11 arm, eagle_ref 200 × 3, EAGLE-3 200 × 3, quét cây EAGLE-3 | 13–18 giờ |
| extra (tuỳ chọn) | table_llama, table_code | 12–16 giờ |

## 2. Các bước

```bash
# 0. Giải nén gói (zip hoặc tar.gz)
unzip gb10_package.zip && cd gb10_package        # hoặc: tar xzf gb10_package.tar.gz && cd gb10_package
chmod +x run_gb10.sh

# 1. Dựng môi trường trong ./env (không cần sudo)
./run_gb10.sh setup

# 2. Mở tmux để chạy lâu không mất khi đứt SSH
tmux new -s gb10

# 3. Token Hugging Face: nhập ẩn (dán rồi Enter, màn hình không hiện gì), không lưu vào lịch sử shell
read -rs HF_TOKEN && export HF_TOKEN

# 4. Kiểm môi trường: dòng cuối phải là "OK"
./run_gb10.sh check

# 5. Pha hiệu chỉnh
./run_gb10.sh calib
```

Khi pha `calib` xong, gửi lại **`results/gb10_forecast.json`** (và `results/gb10_calib_results.zip`). Dự báo được commit vào
git trước khi chạy E2E; đó là phần "đăng ký trước" của P45, P46, P56. Sau khi nhận xác nhận, trong cùng tmux (hoặc tmux
mới thì chạy lại dòng `read -rs HF_TOKEN && export HF_TOKEN` trước):

```bash
./run_gb10.sh e2e        # 13–18 giờ
./run_gb10.sh extra      # tuỳ chọn, sau e2e
./run_gb10.sh status     # xem stage nào xong
```

Gửi lại **`results/gb10_e2e_results.zip`** (và `results/gb10_extra_results.zip` nếu chạy extra).

**Bị ngắt giữa chừng** (mất điện, đứt SSH, Ctrl-C): chạy lại đúng lệnh của pha đó. Mỗi stage tiếp tục từ câu đã xong; stage
đã xong được bỏ qua. `setup` chạy lại cũng chỉ làm phần còn thiếu.

**Server có tiến trình khác chạy song song:** các phép đo thời gian (ms/token) sẽ chậm hơn và nhiễu hơn, nhất là khi
tiến trình đó dùng GPU (GB10 chỉ có một GPU, bộ nhớ dùng chung với CPU). Số lượt Q/verify mỗi token không bị ảnh hưởng.
- `check` liệt kê các tiến trình khác đang dùng GPU và in WARNING.
- Mỗi stage tự ghi `results/<stage>/monitor.csv` (30 giây một mẫu: % GPU, bộ nhớ, load CPU, tiến trình GPU không phải của
  mình); file này có trong zip kết quả để biết đoạn nào bị chen.
- Tốt nhất chạy `calib` và `e2e` khi GPU rảnh. Muốn tự chờ: `SWM_WAIT_IDLE=1 ./run_gb10.sh calib` (đợi đến khi không còn
  tiến trình GPU khác rồi mới chạy từng stage).
- Nếu bắt buộc chạy song song, giữ điều kiện giống nhau cho cả `calib` và `e2e` (cùng tiến trình kia chạy hoặc cùng tắt).

**Dọn sau khi xong:** xoá thư mục gói (gồm `env/`) và nếu muốn, `~/.cache/huggingface/hub/models--Qwen--*`,
`models--meta-llama--*`, `models--yuhuili--*`. Không có gì khác được cài lên máy.

## 3. Gói này có gì

```
gb10_package/
├── README_GB10.md          tài liệu này
├── run_gb10.sh             lệnh chạy (setup, check, calib, e2e, extra, status, shell)
├── env/                    tạo khi setup: Python, PyTorch, thư viện, mã EAGLE
├── repo/                   mã nguồn ở commit ghi trong repo/REVISION.txt
│   ├── gb10/               setup_native.sh, gb10_driver.py (stage), check_env.py, requirements-gb10.txt, Dockerfile
│   ├── scripts/            benchmark_full_eval.py, eagle3_t4.py, eagle3_tune.py, gb10_forecast.py, device_profile.py
│   └── experiments/gb10/t4_reference/   kết quả T4 dùng làm mốc (table_qwen, eagle_ref, eagle3, eagle_tune)
├── inputs/
│   ├── retrieval_alignment_kaggle_input.zip   dữ liệu seed đã ghim (câu hỏi, kho toán)
│   ├── memory_corpus_llama.zip                kho Llama/toán (cho eagle_ref, EAGLE-3, table_llama)
│   └── memory_corpus_code.zip                 kho Qwen/code (chỉ cho table_code)
└── results/                tạo khi chạy: mỗi stage một thư mục, log, các file zip kết quả
```

## 4. Môi trường

- `env/python`: Python 3.12 tải bằng uv (có sẵn header để biên dịch SuffixDecoding). uv được cài vào `env/bin` nếu máy
  chưa có.
- `env/swm`: method và baseline. PyTorch 2.9.1 bản cu130 chính thức (aarch64, chạy được GB10), transformers 4.53.3 và các
  gói ghim như trên Kaggle (`repo/gb10/requirements-gb10.txt`), thêm nanobind/cmake/ninja để biên dịch SuffixDecoding.
- `env/eagle`: EAGLE-3 chính thức (SafeAILab/EAGLE @ `cb7e0841`, ở `env/eagle-src`), cùng PyTorch, transformers 4.53.1.
- Biến môi trường do script đặt: `SWM_DEVICE=gb10` (cả hai model trên `cuda:0`), `SWM_PROMPT_LIMIT=20` chỉ ở pha hiệu chỉnh,
  `OMP_NUM_THREADS=2` như Kaggle, `HF_HOME=~/.cache/huggingface` (đổi bằng `HF_CACHE=...`).
- Khác Kaggle: một GPU thay vì hai, PyTorch 2.9.1 cu130 thay vì 2.9.0 cu126. Thuật toán, model và cài đặt sinh giữ nguyên.
- Máy có Docker và tài khoản có quyền dùng Docker: có thể chạy trong container NGC bằng `SWM_MODE=docker ./run_gb10.sh ...`
  (không bắt buộc).

## 5. Các bài test và dự đoán

| Pha | Stage | Nội dung | Dùng cho |
|---|---|---|---|
| calib | calib_table_qwen | 20 câu đầu của table_qwen, 11 arm | chi phí mỗi lượt Q / verify trên GB10 |
| calib | calib_eagle_ref | 20 câu đầu, Llama: target, fixed2_stop, fixed2_stop+mem_all | P56 |
| calib | calib_eagle3 | 20 câu đầu, EAGLE-3: naive, mặc định, + bộ nhớ | P56 |
| calib | forecast | `gb10_forecast.json`: dự báo P45, P46 (mọi arm), P56 | đăng ký trước |
| e2e | table_qwen | 200 câu MATH-500 + GSM8K, 11 arm | P43, P44, P45, P46, P47 |
| e2e | eagle_ref | 200 câu, Llama, 3 arm | P56, P57 |
| e2e | eagle3 | 200 câu, EAGLE-3 cây mặc định (60 nút) | P55, P56, P57 |
| e2e | eagle_tune | quét 7 cây EAGLE-3 trên 40 câu, rồi chạy cây tốt nhất | chỉ báo cáo |
| extra | table_llama, table_code | bảng chính của hai setting còn lại | chỉ báo cáo |

Dự đoán (chi tiết trong `repo/docs/MEMORY_E2E_PREDICTIONS.vi.md`):

- **P43**: số lượt Q và lượt verify mỗi token trên GB10 bằng T4, lệch ≤ 3% ở mọi arm có drafter.
- **P44**: phần thời gian drafter của `fixed2_stop` trên GB10 < 0,60.
- **P45**: lợi của bộ nhớ bằng 1/(1 − r·s_GB10), sai ≤ 2 điểm, và vẫn ≥ 1,03×.
- **P46**: tốc độ mọi arm so với target bằng dự báo từ số lượt T4 × chi phí GB10, sai ≤ 10%.
- **P47**: method nhanh hơn chuỗi truy xuất tĩnh ≥ 1,30×.
- **P55**: token mỗi vòng của EAGLE-3 bằng T4 (5,32), lệch ≤ 3%.
- **P56**: mô hình chi phí với sáu thời gian GB10 dự báo tăng tốc hai bên và tỉ số R sai ≤ 8%.
- **P57**: R = (tăng tốc method)/(tăng tốc EAGLE-3) trên GB10 nằm trong [1,10; 1,40].

## 6. Xử lý sự cố

| Triệu chứng | Cách xử lý |
|---|---|
| `setup` lỗi khi tải uv từ astral.sh | Script tự thử cài uv qua pip; nếu vẫn lỗi, kiểm mạng tới astral.sh, pypi.org, github.com |
| `check` báo không có kernel cho sm_121 | Gửi `results/check_env.json`; thử `SWM_MODE=docker` nếu tài khoản dùng được Docker |
| `cannot build SuffixDecoding` | Máy thiếu `g++`: nhờ quản trị cài `build-essential` (việc duy nhất có thể cần quyền admin) |
| `no access to the gated Llama models` | Token chưa có quyền Llama, hoặc chưa `export HF_TOKEN` trong shell đang chạy |
| `CUDA not available` | `nvidia-smi` có chạy không; tài khoản có thuộc nhóm được dùng GPU không |
| Stage dừng với lỗi khác | Gửi `results/<stage>/driver.log` và `results/run_<pha>.log`; sửa xong chạy lại cùng pha |
| Muốn thử lệnh trong môi trường | `./run_gb10.sh shell` |

Không cần (và đừng) gửi token, mật khẩu hay khoá nào kèm log. Script không in token ra log.
