# Dự đoán đăng ký trước: E2E bộ nhớ online (suite `memory`)

Đăng ký ngày 13/12/2026, trước khi chạy, dựa trên replay chính xác G2 (`output/memory_scaling/g2/`).

## Thiết lập

- Cùng 200 câu Main (100 MATH-500 + 100 GSM8K, `configs/full_eval_200.json`), Kaggle T4 × 2, FP16, greedy, tối đa 256 token, cùng cặp Qwen2.5-1.5B → 7B.
- Sáu arm, chạy xen kẽ theo thứ tự xoay vòng trong cùng phiên:
  - `target_ar`: target-only P, làm tham chiếu cho kiểm tra khớp output;
  - `fuse_stop` và `fixed2_stop` (method): corpus như production, gồm 16 tài liệu seed và output của chính arm;
  - `fuse_stop+mem_all` và `fixed2_stop+mem_all`: corpus được nạp sẵn thêm 3.000 output GSM8K/MATH train (`data/memory_corpus_v1.jsonl.gz`);
  - `fixed2_stop+mem_sim128`: trước mỗi câu, corpus được dựng lại từ seed cộng 128 tài liệu có prompt giống nhất, chọn trong memory corpus và output trước đó của arm. Thời gian chọn và dựng lại được tính vào wall time.
- Mỗi arm có trạng thái luật dừng riêng. Ngưỡng và prior không đổi so với Main.

## Dự đoán

| ID | Dự đoán | Cơ sở |
| --- | --- | --- |
| P1 | `fixed2_stop+mem_all` nhanh hơn `fixed2_stop`: CI 95% trên 1,00, điểm ước lượng trong [1,03; 1,10] | Replay: fuse_stop giảm 10,3% lượt Q, quy ra khoảng +6,8% với 36,9 ms mỗi lượt Q đã đo |
| P2 | `fuse_stop+mem_all` giảm 7–13% lượt gọi Q so với `fuse_stop` | Replay dự đoán 10,3% (19.870 → 17.830 lượt) |
| P3 | `fixed2_stop+mem_sim128` nhanh hơn `fixed2_stop` ít nhất 2% và giữ ≥ 60% mức lợi tốc độ của `mem_all` | Replay: 128 tài liệu giống nhất giữ 90–91% giá trị lượt Q; phần chênh dự kiến mất do chi phí chọn và dựng lại |
| P4 | Bộ nhớ không đổi output: số câu khớp target của mỗi arm bộ nhớ lệch không quá 5 so với arm gốc | Cây trong Q chỉ kiểm tra chuỗi greedy của Q; lệch chỉ có thể đến từ các điểm hòa FP16 |

**Quyết định:** P1 đứng thì hướng "bộ nhớ online ở quy mô lớn" có kết quả E2E để viết bài. P1 trượt nhưng P2 đứng nghĩa là lợi về lượt gọi bị chi phí khác ăn mất (dựng cây với corpus lớn): khi đó phân tích chi phí `q_build_ms` trước khi kết luận. P2 trượt nghĩa là replay không chuyển được sang hệ thống thật, cần tìm nguyên nhân trước mọi bước khác.

## Kết quả lần chạy `memory` (943e1bc, 13/12/2026)

P1 đứng (1,086× [1,076; 1,097]), P2 đứng (lượt gọi Q giảm 12,1%), P4 đứng. P3 trượt: `mem_sim128` chỉ được 1,026×. Arm này vẫn giữ khoảng 90% mức giảm lượt gọi Q của `mem_all`, nhưng mất 188 ms mỗi câu cho việc chọn tài liệu và dựng lại index. Bỏ khoản này ra thì đạt 1,062×.

## Dự đoán cho lần chạy lại `memory_sel` (đăng ký trước khi chạy)

Thay đổi duy nhất: `SelectBank` chọn tài liệu qua inverted index, và thay vì dựng lại index thì gộp bảng của từng tài liệu một cách lười (`memory_bank.LazyIndex`): mỗi khóa chỉ được gộp khi decode cần đến nó. Replay xác nhận số packet **giống hệt** cách dựng lại (fuse_stop: 18.165 = 18.165), trong khi chi phí `for_prompt` trên CPU giảm từ 107 ms xuống 2,1 ms. Các arm: `target_ar`, `fixed2_stop`, `fixed2_stop+mem_all`, `fixed2_stop+mem_sim128`, `fixed2_stop+mem_sim64`.

| ID | Dự đoán | Cơ sở |
| --- | --- | --- |
| P5 | `mem_sim128` nhanh hơn `fixed2_stop` ≥ 5% (CI 95% > 1) và giữ ≥ 60% mức lợi của `mem_all` | Lần trước: 1,062× khi bỏ chi phí chọn |
| P6 | `mem_sim64` nhanh hơn `fixed2_stop` ≥ 3% (CI 95% > 1) | Replay: 64 tài liệu giữ khoảng 2/3 mức giảm lượt Q của bộ nhớ đầy đủ (fuse_stop 18.486 so với 17.830) |
| P7 | Chi phí chọn bộ nhớ ≤ 10 ms mỗi câu | 2,1 ms trên CPU ở đây; Kaggle chậm hơn khoảng 1,7 lần |
| P8 | `mem_all` lặp lại kết quả: CI 95% > 1,00 | Lần trước 1,086× |
