# Đổi drafter: dự đoán đăng ký trước (12/12/2026)

File này được commit **trước** khi chạy suite `drafter`, để kết quả Kaggle là kiểm định ngoài mẫu chứ không phải
khớp sau. `scripts/full_eval_report.py` chấm tự động năm dự đoán dưới đây (bảng "Dự đoán đăng ký trước").

## Thiết lập

- Target P: Qwen2.5-7B-Instruct, giống run 200 câu. 16 layer đầu trên cuda:0 (run chính dùng 18) để cân bộ nhớ:
  khoảng 12,7 GB trọng số mỗi GPU; bộ nhớ phụ đỉnh ở run chính dưới 0,11 GB.
- Drafter gồm Qwen2.5-0.5B-Instruct và Qwen2.5-1.5B-Instruct trên cuda:0, cùng Qwen2.5-3B-Instruct trên
  cuda:1. Driver kiểm tra vocab với verifier 7B. Revision ghim trong `source-lock.json` và ghi vào manifest.
- Câu hỏi: 100 câu **mới** trong `configs/drafter_swap_100.json`: 50 MATH-500 + 50 GSM8K, không trùng với mọi run
  trước (danh sách historical) và không trùng 200 câu của run chính. Rút bằng `Random('drafter-swap-100-v1')`
  từ 129 câu MATH-500 và 920 câu GSM8K còn lại; xen kẽ MATH, GSM8K, ...
- 21 cấu hình: `target_ar`; với 0.5B và 3B {w32_backoff, fuse_only, fuse_static, fuse_qconf, fuse_stop, fixed2,
  fixed2_stop}; với 1.5B như trên trừ fuse_qconf. Thứ tự chạy xoay vòng cân bằng như run chính.
  Ước tính khoảng 4–4,5 giờ (run chính: khoảng 6 s/câu cho mỗi cấu hình của 1.5B, 15 s/câu cho `target_ar`).
- **Không chỉnh gì cho drafter mới**: prior hazard, τ=0,55 của static và τ=0,5 của qconf giữ nguyên như khi chỉnh cho
  1.5B. Quy tắc cost-aware tự đo chi phí gọi Q/P lúc chạy. Mỗi drafter có trạng thái handoff riêng.
- 1.5B chạy lại trên chính các câu mới, nên mọi so sánh giữa drafter là theo cặp trong cùng một run.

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

## Năm dự đoán

- **P0 (tái lập trên câu mới):** với 1.5B, fixed2_stop so với W32 có CI 95% nằm hoàn toàn trên 1,15
  (run 200 câu: 1,265 [1,243; 1,286]). Đây là kiểm tra tổng quát hóa sang câu chưa từng thấy.
- **P1 (mô hình chi phí chuyển được):** với mỗi drafter (cả ba), mô hình chi phí fit trên các cấu hình không dừng
  (fuse_only, fixed2) dự đoán tổng wall của các cấu hình có dừng (fuse_static, fuse_qconf nếu có, fuse_stop, fixed2_stop)
  với sai số tuyệt đối ≤ 3%. Ở run 200 câu với 1.5B, sai số là +0,3% đến +2,9%.
- **P2 (lợi ích của dừng tăng theo chi phí Q):** fuse_stop / fuse_only tăng dần 0.5B ≤ 1.5B ≤ 3B (giá trị điểm), và
  tỉ số của 3B chia cho của 0.5B có CI 95% bootstrap theo câu không chứa 1. Mô phỏng: 1,247 / 1,169 ≈ 1,067.
- **P3 (ngưỡng cố định không cần chỉnh lại):** cost-aware và static τ=0,55 chênh nhau không quá ±3% với cả hai
  drafter (cả ba), và tỉ số cost-aware/static của 3B ≥ của 0.5B. Nếu P3 sai theo hướng static thua rõ ở một drafter, đó là bằng
  chứng ngưỡng chỉnh cho 1.5B không chuyển được và cost-aware có giá trị thật.
- **P4 (hedge gần như không phụ thuộc drafter):** fixed2_stop / fuse_stop nằm trong [1,03; 1,09] với cả ba drafter,
  và giá trị của 3B và 0.5B khác nhau không quá 3%. Mô phỏng cho rằng lợi ích hedge do acceptance quyết định, không do chi phí Q.

## Đọc kết quả

Báo cáo checkpoint hiển thị tiến độ và số liệu tạm, kể cả ở mốc 0 câu. Các dự đoán chỉ được chấm khi đủ số câu.
Cell `kaggle/cell_drafter_swap_100.py` chạy bộ 100 câu mới. Cell `kaggle/cell_drafter_swap_200.py` chạy cùng
21 cấu hình trên đúng 200 câu và thứ tự của Main, dùng suite `drafter-main`. P0 áp dụng cho bộ 100 câu mới.
Khi chạy tiếp, điền đường dẫn `full_eval_results.zip` của cùng suite, commit và cấu hình vào `RESUME`.

- P0 đạt: kết quả chính không phụ thuộc bộ 200 câu. P0 sai thì phải xem lại trước khi viết paper.
- P1 đạt: mô hình chi phí call-bound là công cụ dự đoán dùng được cho drafter khác, không chỉ khớp một cặp model.
- P2 đạt: củng cố lập luận call-bound (dừng có giá trị vì mỗi lượt Q đắt). P2 sai thì acceptance của drafter mới đã
  lấn át tác động chi phí; khi đó so lượng token draft/round để giải thích.
- P3 và P4: dù đạt hay không đều có thông tin, nhưng phải báo cáo đúng như đã đăng ký ở đây.
