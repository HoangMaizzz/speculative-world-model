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

## Kết quả lần chạy `memory_sel` (ee97a4c, 13/12/2026)

P5–P8 đều đứng: `mem_sim128` 1,057× [1,046; 1,067], `mem_sim64` 1,063× [1,053; 1,074], chi phí chọn 2,7 và 3,2 ms mỗi câu, `mem_all` 1,084× [1,074; 1,094]. Mức giảm lượt Q so với `mem_all`: 92% (`sim128`) và 81% (`sim64`), khớp replay (90% và 81–83%). Phần chênh còn lại so với `mem_all` chủ yếu đến từ việc gộp lười trong lúc dựng cây Q (2,05 ms mỗi lượt Q với `sim128`, 1,50 với `sim64`, 0,94 với `mem_all`). Vì thế `sim64` nhanh hơn `sim128` một chút dù tốn nhiều lượt Q hơn.

## Dự đoán cho các kiểm tra tính tổng quát (đăng ký 14/12/2026, trước khi chạy)

Ba suite mới. Mỗi suite giữ nguyên ngưỡng, prior và cài đặt của method; chỉ thay đúng một trục.

- `memory_llama`: Llama 3.2-1B-Instruct → Llama 3.1-8B-Instruct trên đúng 200 câu toán. Corpus là output của Llama 8B trên đúng 3.000 prompt GSM8K/MATH train như corpus Qwen. 16 seed là các bài seed cũ, do Llama 8B trả lời lại. Các arm: `target_ar`, `fixed2_stop`, `+mem_all`, `+mem_sim64`.
- `memory_code`: cặp Qwen trên 100 HumanEval + 100 MBPP test (`configs/full_eval_code_200.json`). Corpus gồm 3.000 output của Qwen 7B: 474 câu MBPP ngoài test cộng 2.526 bài Self-OSS-Instruct. Seed là 8 HumanEval và 8 MBPP test khác với tập eval. Các arm giống `memory_llama`.
- `related_mem`: cặp Qwen trên 200 câu toán. SuffixDecoding và REST được cấp **cùng** corpus 3.000 output như method. SuffixDecoding nạp corpus vào cây toàn cục; REST thêm vào datastore dưới dạng lượt prompt + output. Các arm: `target_ar`, `fixed2_stop`, `+mem_all`, `+mem_sim64`, `suffix_decoding`, `suffix_decoding+mem_all`, `rest`, `rest+mem_all`.

| ID | Dự đoán | Cơ sở |
| --- | --- | --- |
| P9 | Llama: `mem_all` nhanh hơn `fixed2_stop`, CI 95% > 1 và điểm ước lượng ≥ 1,02 | Drafter 1B rẻ hơn so với target 8B, nên phần thời gian của Q nhỏ hơn với Qwen; lợi wall time dự kiến chỉ bằng khoảng một nửa của Qwen |
| P10 | Llama: `mem_sim64` nhanh hơn `fixed2_stop` (CI 95% > 1) và giữ ≥ 50% mức lợi của `mem_all` | Qwen giữ 75% |
| P11 | Llama: `mem_all` giảm lượt gọi Q ≥ 7% | Qwen 11,6%. Giá trị bộ nhớ là lượt Q được thay bằng tra cứu, nên không phụ thuộc họ model |
| P12 | Llama: `fixed2_stop` nhanh hơn target-only P ≥ 1,8× | Qwen 2,7×. Luật dừng đo chi phí trực tuyến, không chỉnh lại |
| P13 | Code: `mem_all` nhanh hơn `fixed2_stop`, CI 95% > 1 và điểm ước lượng ≥ 1,03 | Code có nhiều đoạn lặp, nhưng corpus đa dạng hơn toán |
| P14 | Code: `mem_sim64` nhanh hơn `fixed2_stop` (CI 95% > 1) và giữ ≥ 50% mức lợi của `mem_all` | Chọn theo độ liên quan |
| P15 | Code: lợi của `mem_all` trên MBPP lớn hơn trên HumanEval | Corpus có MBPP ngoài test, cùng dạng đề với MBPP test |
| P16 | `suffix_decoding+mem_all` nhanh hơn `suffix_decoding` (CI 95% > 1) | Corpus là bộ nhớ có ích cho cả phương pháp chỉ truy xuất. Đây là kiểm tra rằng so sánh công bằng |
| P17 | `fixed2_stop+mem_sim64` (64 tài liệu) nhanh hơn cả `suffix_decoding+mem_all` và `rest+mem_all` (toàn corpus), CI 95% > 1 | Lần related trước: method nhanh hơn SuffixDecoding 1,56× và REST 2,52× khi không có corpus |
| P18 | `fixed2_stop+mem_all` lặp lại: CI 95% > 1 và điểm ước lượng trong [1,06; 1,11] | Hai lần trước: 1,086× và 1,084× |

**Quyết định:** P9–P11 và P13–P14 đứng thì luận điểm "bộ nhớ phục vụ drafter, quản lý theo độ liên quan" có bằng chứng E2E trên hai họ model và hai workload. P11 đứng nhưng P9 trượt nghĩa là lợi về lượt gọi vẫn còn nhưng tỉ trọng của Q quá nhỏ: báo cáo kết quả theo lượt Q, kèm mô hình chi phí. P16 trượt nghĩa là corpus này không giúp phương pháp chỉ truy xuất; cần nói rõ điều đó khi so sánh. P17 là phép so sánh chính với các bài liên quan.

Sau khi có log, chạy replay chính xác trên `fixed2_stop` của mỗi suite để kiểm tra replay có khớp E2E như với Qwen toán không (không đăng ký trước).

## Kết quả P9–P18 (d32d32a, 14/12/2026)

16/18 dự đoán về bộ nhớ đứng (P3 và P10 trượt, cùng nguyên nhân: chi phí dựng bộ nhớ có giới hạn).

| ID | Quan sát | Đứng |
| --- | --- | --- |
| P9 | Llama `mem_all` 1,044× [1,034; 1,054] | có |
| P10 | Llama `sim64` 1,016× [1,006; 1,026], giữ 37% mức lợi | **không** |
| P11 | Llama `mem_all` giảm 8,8% lượt Q | có |
| P12 | Llama `fixed2_stop` 3,147× [3,083; 3,213] so với target-only P | có |
| P13 | Code `mem_all` 1,075× [1,063; 1,087] | có |
| P14 | Code `sim64` 1,038× [1,029; 1,046], giữ 51% | có (sát ngưỡng) |
| P15 | MBPP 1,103× so với HumanEval 1,044× | có |
| P16 | SuffixDecoding + corpus 1,141× [1,124; 1,157] | có |
| P17 | `sim64` nhanh hơn SuffixDecoding + corpus 1,575× và REST + corpus 2,179× | có |
| P18 | `mem_all` 1,096× [1,086; 1,106] | có |

**Hạch toán theo lượt gọi** (ms tiết kiệm mỗi token khi thêm corpus; dự báo = Δlượt Q × ms/lượt Q + Δlượt P × ms/lượt P
của cấu hình không bộ nhớ): method `mem_all` Qwen toán 2,00 đo / 1,91 dự báo, Qwen code 1,59 / 1,84, Llama 0,84 / 1,12;
SuffixDecoding 4,82 / 5,08; REST 13,10 / 12,96. Với method, 86% phần tiết kiệm đến từ lượt Q và số token chấp nhận
mỗi lượt P gần như không đổi (8,64 → 8,96); với SuffixDecoding và REST, toàn bộ đến từ lượt P và số token chấp nhận
mỗi lượt P tăng (0,78 → 1,05; 0,48 → 0,97). Các dòng `sim64` hụt 0,12–0,51 ms/token so với dự báo: chi phí gộp lười
trong lượt Q (1,44–1,56 ms mỗi lượt Q so với 0,74–0,96 ms), nặng nhất với Llama vì một lượt Q chỉ 23,1 ms.

**Thử gộp nhanh (không giữ):** chỉ mục ngược khóa → tài liệu và cache gộp giữa các câu cho đúng số packet (18.504)
nhưng replay không nhanh hơn (14,6–17,6 s so với 14,7–15,7 s); đã hoàn tác.

**Replay trên `related_mem`:** log của chính arm cho 18.346 lượt Q so với 18.411 đo được (replay chưa mô phỏng node hedge);
mức giảm 12,1% / 12,0% (`mem_all`) và 9,6% / 9,5% (`sim64`). Dự báo từ log `fixed2_stop` cho 10,4% và 7,4%: thấp hơn
GPU 15–20% vì luật dừng nháp dài hơn khi có bộ nhớ, nên replay phản thực tế là cận dưới.
