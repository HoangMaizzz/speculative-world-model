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

## Kiểm tra theo feedback 15/12

- `continuation_relevance.py`: độ giống prompt, độ phủ continuation (4-gram, có/không ở hạng 1), độ mơ hồ và số lượt Q
  tiết kiệm theo từng câu, với bốn kho tĩnh (không, MATH, GSM8K, cả hai) trên Qwen toán.
- `near_duplicates.py`, `near_duplicate_effect.py`: câu đánh giá gần trùng corpus (cosine TF-IDF, 8-gram output) và lợi
  của bộ nhớ khi bỏ chúng.
- `mixed_stream.py`: luồng 400 câu Qwen xen kẽ toán + code, kho 6.000 output; cả kho, định tuyến biết miền, 2/4 cụm.
- `noisy_memory.py`: cùng bộ nhớ đặt trong drafter (W32, replay lượt Q) và thay drafter (mô phỏng chính xác cho greedy,
  đếm lượt P), kho sạch cộng nhiễu (code lạc đề, hỏng 10%/30%, ngẫu nhiên; thêm `majority`: 3 bản hỏng 30% mỗi tài liệu).
  Kết quả: cả hai gần như miễn nhiễm; W32 tốn thêm ≤ 2,8% lượt Q, bản thay drafter mất ≤ 0,7% acceptance.
- `continuation_relevance.py <run> [<bundle.zip> <tag>]` chạy được với bundle: kết quả Llama toán và Qwen code trong
  `continuation_relevance_{llama,code}.json` (R² độ giống prompt 0,29 / 0,05; độ phủ hạng 1 0,47 / 0,41).
