# Lượt GB10 bổ sung: pha `m5` (Mở rộng 1, P97–P99)

Pha này chạy một suite trên GB10: **`m5_llama`** (Llama 3.2-1B → 3.1-8B, toán, 200 câu, 5 arm: target, luật dừng thích nghi
và luật dừng chi phí cố định, mỗi luật có và không có bộ nhớ), rồi **replay phiên đó chỉ bằng Q** (không gọi model lớn).
Kết quả được so với cùng suite chạy trên Kaggle T4 để kiểm: với luật chi phí cố định, số lượt gọi không đổi theo phần cứng.

Không cần quyền admin, không cần Docker. Môi trường giống hệt lượt GB10 trước.

## Thời gian dự kiến (ước tính từ lượt trước, chưa đo)

| Việc | Thời gian |
|---|---|
| Tải model Llama (bỏ qua nếu cache còn từ lượt trước) | 0–20 phút |
| `m5_llama`: 200 câu × 5 arm | khoảng 2 giờ |
| `m5_llama_replay`: chỉ dùng Q | khoảng 1 giờ |

Kết quả gửi lại chỉ vài MB.

## Cách A: máy vẫn còn thư mục `gb10_package` của lượt trước (có `env/`)

Gói này có cùng tên thư mục gốc `gb10_package/`, nên giải nén **đè** lên thư mục cũ: chỉ `repo/`, `run_gb10.sh` và các
file README được thay; `env/` (môi trường đã cài) và `results/` (kết quả cũ) giữ nguyên.

```bash
cd <thư mục chứa gb10_package>          # thư mục CHA của gb10_package
unzip -o gb10_m5_package.zip
cd gb10_package && chmod +x run_gb10.sh
cat repo/REVISION.txt                    # phải là mã commit mới (xem cuối file này)
```

## Cách B: máy mới hoặc đã xoá gói cũ

```bash
unzip gb10_m5_package.zip && cd gb10_package
chmod +x run_gb10.sh
./run_gb10.sh setup                      # 15–30 phút, cài vào ./env, không cần sudo
```

## Chạy

```bash
tmux new -s gb10m5                       # để không mất khi đứt SSH
read -rs HF_TOKEN && export HF_TOKEN     # dán token Hugging Face rồi Enter; màn hình không hiện gì
./run_gb10.sh check                      # dòng cuối phải là "OK"
./run_gb10.sh m5
```

Xong thì gửi lại **`results/gb10_m5_results.zip`**.

- Bị ngắt (mất điện, đứt SSH, Ctrl-C): chạy lại `./run_gb10.sh m5`; stage tiếp tục từ câu đã xong.
- `./run_gb10.sh status` cho biết stage nào xong.
- Token: dùng token chỉ có quyền đọc (fine-grained, read-only), gửi riêng, và thu hồi sau khi chạy xong. Token không nằm
  trong gói và không được lưu xuống đĩa.
- Có tiến trình khác dùng GPU: số lượt gọi (thứ cần đo ở đây) không bị ảnh hưởng, chỉ thời gian ms/token bị nhiễu. Mỗi stage
  tự ghi `monitor.csv`. Muốn tự đợi GPU rảnh: `SWM_WAIT_IDLE=1 ./run_gb10.sh m5`.

**Dọn sau khi xong:** xoá thư mục `gb10_package` (gồm `env/`); nếu muốn, xoá `~/.cache/huggingface/hub/models--meta-llama--*`.
