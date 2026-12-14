# Replay ngày 14/12/2026: khớp GPU, lệch miền, mức chọn k, phân cụm

Script chạy replay chính xác (scripts/memory_replay.py) trên log `fixed2_stop` / `+mem_all` / `+mem_sim64` của ba suite
(d32d32a): `related_mem` (Qwen toán), `memory_llama`, `memory_code`. Đường dẫn trong script là đường dẫn của phiên làm việc
(`/home/claude/...`); sửa lại trước khi chạy.

- `replay_rel.py`, `replay_cf.py`: Qwen toán, log của chính arm và dự báo từ log `fixed2_stop`.
- `domain_shift.py`, `ksweep.py`, `cluster_bank.py`: Qwen toán, corpus đúng/khác miền, k = 64…1024, 2–16 cụm k-means
  (TF-IDF trên token prompt, không dùng nhãn).
- `bundle_replay.py <tên> <thư mục log> <memory_corpus.zip>`: cùng các phép trên cho Llama và code, đọc seed và corpus
  từ bundle.

Kết quả chính (% lượt Q bớt đi, dự báo từ log `fixed2_stop`): toán trên Qwen và Llama, corpus khác miền cho gần 0,
`sim512` và 2 cụm bằng hoặc hơn cả kho; code, cả kho tốt nhất. Log của chính arm khớp GPU trong 0,5% ở cả ba suite.
