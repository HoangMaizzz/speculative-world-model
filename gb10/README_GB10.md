# Chạy bộ test GB10 (DGX Spark)

Gói này chạy lượt GB10 của bài: kiểm các dự đoán đã đăng ký trước **P43–P47** (cặp Qwen 1.5B→7B, toán) và **P55–P57**
(Llama 3.2-1B→3.1-8B so với EAGLE-3) trên một NVIDIA GB10, cùng model, FP16, greedy, cùng câu hỏi và cùng arm như trên
Kaggle T4. Mọi thứ chạy trong một container Docker dựng từ ảnh PyTorch của NVIDIA (NGC) hỗ trợ GB10.

## 1. Cần chuẩn bị

| Mục | Yêu cầu |
|---|---|
| Máy | NVIDIA DGX Spark hoặc máy GB10 khác (aarch64, sm_121), DGX OS / Ubuntu 24.04 |
| Driver, Docker | Driver NVIDIA ≥ 580, Docker và NVIDIA Container Toolkit (DGX OS cài sẵn). Kiểm: `docker run --rm --gpus all nvcr.io/nvidia/pytorch:26.01-py3 nvidia-smi` |
| Ổ đĩa trống | ≥ 150 GB (ảnh Docker ~25 GB, model ~45 GB, kết quả và log vài GB) |
| Mạng | Ra được nvcr.io, huggingface.co, github.com, pypi.org |
| Hugging Face | Tài khoản đã được duyệt dùng `meta-llama/Llama-3.1-8B-Instruct` và `meta-llama/Llama-3.2-1B-Instruct` |
| Quyền | sudo (để thêm mình vào nhóm docker, hoặc chạy docker bằng sudo) |

Thời gian dự kiến (ước tính, chưa đo trên GB10):

| Pha | Việc | Thời gian |
|---|---|---|
| setup | Kéo ảnh NGC, dựng ảnh `swm-gb10:1` | 30–60 phút |
| check | Kiểm GPU, torch, quyền Llama | 2 phút |
| calib | Tải model (~45 GB) và chạy hiệu chỉnh 20 câu × 3 bộ | 1,5–2,5 giờ |
| e2e | table_qwen 200 câu × 11 arm, eagle_ref 200 × 3, EAGLE-3 200 × 3, quét cây EAGLE-3 | 13–18 giờ |
| extra (tuỳ chọn) | table_llama, table_code | 12–16 giờ |

## 2. Các bước

```bash
# 0. Giải nén gói
tar xzf gb10_package.tar.gz && cd gb10_package

# 1. Một lần: cho tài khoản dùng docker không cần sudo (đăng xuất/đăng nhập lại sau lệnh này)
sudo usermod -aG docker "$USER"
#    hoặc không thêm nhóm: mỗi lệnh dưới đây thêm DOCKER="sudo docker" phía trước

# 2. Token Hugging Face: nhập ẩn, không lưu vào lịch sử shell, không in ra
read -rs HF_TOKEN && export HF_TOKEN
#    (hoặc đã đăng nhập sẵn bằng huggingface-cli login với HF_HOME=~/.cache/huggingface)

# 3. Dựng môi trường
./run_gb10.sh setup

# 4. Kiểm môi trường: phải in "OK"
./run_gb10.sh check

# 5. Pha hiệu chỉnh, nên chạy trong tmux để không mất khi đứt SSH
tmux new -s gb10
./run_gb10.sh calib
```

Khi pha `calib` xong, gửi lại **`results/gb10_forecast.json`** (và `results/gb10_calib_results.zip`). Dự báo được commit vào
git trước khi chạy E2E; đó là phần "đăng ký trước" của P45, P46, P56. Sau khi nhận xác nhận:

```bash
./run_gb10.sh e2e        # 13–18 giờ, chạy trong tmux
./run_gb10.sh extra      # tuỳ chọn, sau e2e
./run_gb10.sh status     # xem stage nào xong
```

Gửi lại **`results/gb10_e2e_results.zip`** (và `results/gb10_extra_results.zip` nếu chạy extra).

**Bị ngắt giữa chừng** (mất điện, đứt SSH, Ctrl-C): chạy lại đúng lệnh của pha đó. Mỗi stage tiếp tục từ câu đã xong; stage
đã xong được bỏ qua.

## 3. Gói này có gì

```
gb10_package/
├── README_GB10.md          tài liệu này
├── run_gb10.sh             lệnh chạy trên máy host
├── repo/                   mã nguồn ở commit ghi trong repo/REVISION.txt
│   ├── gb10/               Dockerfile, gb10_driver.py (stage), check_env.py, requirements-gb10.txt
│   ├── scripts/            benchmark_full_eval.py, eagle3_t4.py, eagle3_tune.py, gb10_forecast.py, device_profile.py
│   └── experiments/gb10/t4_reference/   kết quả T4 dùng làm mốc (table_qwen, eagle_ref, eagle3, eagle_tune)
├── inputs/
│   ├── retrieval_alignment_kaggle_input.zip   dữ liệu seed đã ghim (câu hỏi, kho toán)
│   ├── memory_corpus_llama.zip                kho Llama/toán (cho eagle_ref, EAGLE-3, table_llama)
│   └── memory_corpus_code.zip                 kho Qwen/code (chỉ cho table_code)
└── results/                tạo khi chạy: mỗi stage một thư mục, log, các file zip kết quả
```

## 4. Môi trường bên trong container

- Ảnh gốc: `nvcr.io/nvidia/pytorch:26.01-py3` (CUDA 13.1, PyTorch ≥ 2.10 bản NVIDIA, Python 3.12, aarch64). Đổi bằng
  `IMAGE_BASE=... ./run_gb10.sh setup` nếu cần.
- `/opt/swm`: venv cho method và baseline, dùng torch của ảnh, transformers 4.53.3 và các gói ghim như trên Kaggle
  (`repo/gb10/requirements-gb10.txt`), thêm nanobind/cmake/ninja để biên dịch SuffixDecoding.
- `/opt/eagle`: venv cho EAGLE-3 chính thức (SafeAILab/EAGLE @ `cb7e0841`), transformers 4.53.1.
- Biến môi trường do driver đặt: `SWM_DEVICE=gb10` (cả hai model trên `cuda:0`, target không chia GPU),
  `SWM_PROMPT_LIMIT=20` chỉ ở pha hiệu chỉnh, `OMP_NUM_THREADS=2` như Kaggle.
- Cache model ở host: `~/.cache/huggingface` (đổi bằng `HF_CACHE=...`), nên tải lần sau không mất thời gian.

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
| `check` báo không có kernel cho sm_121 | Dựng lại với ảnh mới hơn: `IMAGE_BASE=nvcr.io/nvidia/pytorch:<tag mới hơn>-py3 ./run_gb10.sh setup` |
| `permission denied ... docker.sock` | Chưa vào nhóm docker: đăng xuất/đăng nhập lại, hoặc `DOCKER="sudo docker" ./run_gb10.sh ...` |
| `no access to the gated Llama models` | Chưa có quyền Llama trên Hugging Face, hoặc chưa `export HF_TOKEN` trong shell đang chạy |
| Lỗi khi biên dịch SuffixDecoding | Gửi `results/calib_table_qwen/driver.log` |
| Stage dừng với lỗi khác | Gửi `results/<stage>/driver.log` và `results/run_<pha>.log`; sửa xong chạy lại cùng pha |
| Muốn xem bên trong container | `./run_gb10.sh shell` |

Không cần (và đừng) gửi token, mật khẩu hay khoá nào kèm log. Script không in token ra log.
