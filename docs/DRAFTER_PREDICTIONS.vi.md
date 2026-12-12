# Đổi drafter: dự đoán đăng ký trước (12/12/2026)

File này được commit **trước** khi chạy suite `drafter`, để kết quả Kaggle là kiểm định ngoài mẫu chứ không phải
khớp sau. `scripts/full_eval_report.py` chấm tự động bốn dự đoán dưới đây (bảng "Dự đoán đăng ký trước").

## Thiết lập

- Target P: Qwen2.5-7B-Instruct, giống run 200 câu. 20 layer đầu trên cuda:0 (run chính dùng 18) để cân bộ nhớ.
- Drafter: Qwen2.5-0.5B-Instruct (`q05`, cuda:0) và Qwen2.5-3B-Instruct (`q3`, cuda:1). Cả hai dùng chung tokenizer
  với 7B; driver kiểm tra điều này và dừng nếu khác. Revision được resolve lúc chạy và ghi vào manifest
  (`baselines.drafters`). Muốn pin trước thì thêm `"drafter_models": {"Qwen/Qwen2.5-0.5B-Instruct": "<sha>", ...}`
  vào `source-lock.json`.
- Câu hỏi: 100 câu đầu của `configs/full_eval_200.json` (xen kẽ, nên 50 MATH-500 + 50 GSM8K), cùng câu với run chính.
- 15 cấu hình: `target_ar` + với mỗi drafter {w32_backoff, fuse_only, fuse_static, fuse_qconf, fuse_stop, fixed2,
  fixed2_stop}. Thứ tự chạy xoay vòng cân bằng như run chính.
- **Không chỉnh gì cho drafter mới**: prior hazard, τ=0,55 của static và τ=0,5 của qconf giữ nguyên như khi chỉnh cho
  1.5B. Quy tắc cost-aware tự đo chi phí gọi Q/P lúc chạy. Mỗi drafter có trạng thái handoff riêng.
- 1.5B không chạy lại trong suite này; mốc 1.5B lấy từ run 200 câu, nối qua `target_ar`.

## Mốc dự đoán từ mô phỏng

Mô phỏng `chain5` với mô hình chi phí mới, chỉ đổi chi phí cố định mỗi lượt Q (0,5B ≈ 29 ms, 1.5B = 33,9 ms,
3B ≈ 48 ms), **giữ nguyên acceptance của 1.5B**. Vì vậy các số này tách riêng tác động của chi phí; acceptance thật
của 0.5B sẽ thấp hơn và của 3B cao hơn.

| Đại lượng (mô phỏng) | 0.5B | 1.5B | 3B | 1.5B đo thật (200 câu) |
|---|---|---|---|---|
| fuse_stop / fuse_only | 1,169 | 1,190 | 1,247 | ≈1,15 |
| fuse_stop / fuse_static | 0,973 | 0,977 | 0,993 | 0,994 |
| fuse_stop / fuse_qconf | 0,968 | 0,968 | 0,979 | 0,996 |
| lanes_stop / fuse_stop (hedge) | 1,067 | 1,067 | 1,066 | 1,057 |
| lanes / fuse (hedge, không dừng) | 1,091 | 1,094 | 1,098 | 1,087 |

Mô phỏng đã biết là ưu ái static/qconf khoảng 2–3% so với đo thật (cột 1.5B), nên dự đoán dưới đây dùng hướng và
khoảng, không dùng giá trị tuyệt đối của mô phỏng.

## Bốn dự đoán

- **P1 (mô hình chi phí chuyển được):** với mỗi drafter, mô hình chi phí fit trên các cấu hình không dừng
  (fuse_only, fixed2) dự đoán tổng wall của bốn cấu hình có dừng (fuse_static, fuse_qconf, fuse_stop, fixed2_stop)
  với sai số tuyệt đối ≤ 3%. Ở run 200 câu với 1.5B, sai số là +0,3% đến +2,9%.
- **P2 (lợi ích của dừng tăng theo chi phí Q):** tỉ số (fuse_stop / fuse_only) của 3B chia cho của 0.5B lớn hơn 1,
  với CI 95% bootstrap theo câu không chứa 1. Mô phỏng: 1,247 / 1,169 ≈ 1,067.
- **P3 (ngưỡng cố định không cần chỉnh lại):** cost-aware và static τ=0,55 chênh nhau không quá ±3% với cả hai
  drafter, và tỉ số cost-aware/static của 3B ≥ của 0.5B. Nếu P3 sai theo hướng static thua rõ ở một drafter, đó là bằng
  chứng ngưỡng chỉnh cho 1.5B không chuyển được và cost-aware có giá trị thật.
- **P4 (hedge gần như không phụ thuộc drafter):** fixed2_stop / fuse_stop nằm trong [1,03; 1,09] với cả hai drafter,
  và hai giá trị khác nhau không quá 3%. Mô phỏng cho rằng lợi ích hedge do acceptance quyết định, không do chi phí Q.

## Đọc kết quả

- P1 đạt: mô hình chi phí call-bound là công cụ dự đoán dùng được cho drafter khác, không chỉ khớp một cặp model.
- P2 đạt: củng cố lập luận call-bound (dừng có giá trị vì mỗi lượt Q đắt). P2 sai thì acceptance của drafter mới đã
  lấn át tác động chi phí; khi đó so lượng token draft/round để giải thích.
- P3 và P4: dù đạt hay không đều có thông tin, nhưng phải báo cáo đúng như đã đăng ký ở đây.
