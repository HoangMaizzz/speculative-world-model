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

## Dự đoán cho bộ nhớ phân cụm (đăng ký 14/12/2026, trước khi chạy)

**Câu hỏi.** P10 hỏng vì bộ nhớ chọn theo câu (`mem_sim64`) phải gộp index cho từng câu, trên Llama tốn 1,44 ms mỗi lượt Q.
Replay 14/12 lại cho thấy trên toán, phần corpus khác miền chỉ làm loãng. Bộ nhớ phân cụm thử lấy lợi của độ liên quan mà
không trả chi phí gộp: chia corpus một lần thành 2 cụm theo prompt, mỗi cụm một index dựng sẵn, mỗi câu dùng index của
cụm gần nhất.

**Cách làm (`memory_bank.ClusterBank`, arm `fixed2_stop+mem_cluster2`).**
- TF-IDF trên token id của prompt, chỉ fit trên prompt của corpus, không dùng nhãn: token có trong ≥ 2 prompt, tf tuyến tính
  hóa 1 + log(tf), idf làm trơn, chuẩn hóa độ dài 1. Khớp `TfidfVectorizer` của scikit-learn tới 1e-16.
- k-means với k-means++, seed numpy 0, lấy lần tốt nhất trong 5 lần theo inertia. Viết bằng numpy để Kaggle (sklearn 1.6.1)
  và replay ra cùng một cách chia; nhãn trùng 99,8% với `KMeans` của sklearn.
- Mỗi cụm: index gồm 16 seed rồi các output của cụm, theo thứ tự corpus, làm nóng như `mem_all`. Output mới của một câu vào
  cụm của câu đó. Định tuyến (một hàng TF-IDF và 2 khoảng cách, ~0,06 ms) tính trong wall time.
- Suite `cluster_qwen`, `cluster_llama`, `cluster_code`: 5 arm (target_ar, fixed2_stop, +mem_all, +mem_sim64,
  +mem_cluster2), 200 câu như các lần trước, cùng bundle của P9–P15. Manifest ghi kích thước cụm và sha256 của nhãn.

**Replay với đúng code trên** (`experiments/replay_2026_12_14/replay_cluster_bank.py`, dự báo từ log `fixed2_stop`; % lượt Q bớt đi):

| Thiết lập | mem_all | mem_sim64 | mem_cluster2 | Cụm (kích thước; thành phần) |
|---|---|---|---|---|
| Qwen toán | 10,38 | 7,39 | 10,55 | 1.097 (toàn MATH); 1.903 (1.500 GSM8K + 403 MATH) |
| Llama toán | 7,40 | 5,01 | 7,76 | 1.090 (toàn MATH); 1.910 (1.500 GSM8K + 410 MATH) |
| Qwen code | 9,08 | 4,91 | 8,34 | 760 (401 MBPP + 359 Self-OSS); 2.240 (2.167 Self-OSS + 73 MBPP) |

Theo từng miền: Qwen MATH-500 14,18 so với 14,64 của cả kho, GSM8K 7,51 so với 6,78; Llama MATH-500 10,14 so với 9,98, GSM8K
6,61 so với 5,92; code HumanEval 6,84 so với 7,99, MBPP 14,88 so với 15,33. Với 3 hay 4 cụm, kết quả không tốt hơn 2 cụm ở
thiết lập nào, nên chỉ chạy k = 2.

**Quy đổi sang GPU.** Replay từ log không bộ nhớ là cận dưới: GPU giảm lượt Q nhiều hơn 1,16× (Qwen), 1,18× (Llama), 1,28×
(code). Mỗi % lượt Q bớt đi cho khoảng 0,80 / 0,51 / 0,65 % tốc độ. Vậy dự kiến 2 cụm nhanh hơn `fixed2_stop` khoảng 1,098×
(Qwen), 1,047× (Llama), 1,070× (code), sát `mem_all` trong cùng lần chạy.

| ID | Dự đoán | Tiêu chí |
|---|---|---|
| P19 | Qwen toán: 2 cụm nhanh hơn gốc | CI 95% > 1, điểm ước lượng trong [1,06; 1,12], giảm lượt Q ≥ 10% |
| P20 | Qwen toán: 2 cụm không kém cả kho | 2 cụm so với mem_all: điểm ước lượng ≥ 0,99; lượt Q ≤ 1,01 lần mem_all |
| P21 | Qwen toán: 2 cụm hơn chọn 64 tài liệu | 2 cụm so với mem_sim64: CI 95% > 1 |
| P22 | Llama: 2 cụm vá P10 | CI 95% > 1, điểm ước lượng ≥ 1,03, giữ ≥ 80% mức lợi của mem_all (mem_sim64: 37%) |
| P23 | Llama: 2 cụm ít nhất bằng cả kho về lượt Q, hơn chọn 64 tài liệu | lượt Q ≤ mem_all; so với mem_sim64 CI 95% > 1 |
| P24 | Code: 2 cụm vẫn có lợi nhưng kém cả kho (dự đoán âm) | CI 95% > 1, giữ 60–100% mức lợi của mem_all, lượt Q > mem_all |
| P25 | Mỗi suite: định tuyến rẻ và không đổi output | ≤ 1 ms mỗi câu; số câu khớp target của mỗi arm bộ nhớ lệch ≤ 5 so với fixed2_stop |

Nếu P19–P23 đứng, claim về bộ nhớ đổi từ "nhỏ mà đủ" (đã hỏng ở P10) thành "chia đúng thì đủ": một phép chia không nhãn,
làm một lần, cho mức lợi của cả kho hoặc hơn trên toán, ở cả hai họ model, mà không có chi phí theo câu. P24 giới hạn claim:
khi các miền dùng chung nhiều nội dung (code Python), không nên chia.

## Kết quả P19–P25: Qwen toán và Qwen code (6ffc8ef, 14/12/2026)

Hai suite `cluster_qwen` và `cluster_code` chạy đủ 200/200 câu; `cluster_llama` chưa có kết quả. Nhãn cụm trên GPU trùng
sha256 với replay (7096c98… và 6b0ca7a…).

| Cặp (tốc độ, CI 95%) | Qwen toán | Qwen code |
|---|---|---|
| fixed2_stop so với target_ar | 2,684× [2,640; 2,730] | 2,712× [2,652; 2,776] |
| mem_all so với fixed2_stop | 1,079× [1,067; 1,089] | 1,081× [1,071; 1,093] |
| mem_sim64 so với fixed2_stop | 1,051× [1,041; 1,062] | 1,040× [1,032; 1,050] |
| mem_cluster2 so với fixed2_stop | 1,088× [1,078; 1,098] | 1,072× [1,062; 1,083] |
| mem_cluster2 so với mem_all | 1,009× [1,004; 1,014] | 0,991× [0,986; 0,997] |
| mem_cluster2 so với mem_sim64 | 1,035× [1,026; 1,042] | 1,030× [1,022; 1,039] |

Theo miền, 2 cụm so với cả kho: MATH-500 1,002× [0,994; 1,010], GSM8K 1,016× [1,008; 1,023]; HumanEval 0,986×
[0,980; 0,993], MBPP 0,996× [0,988; 1,004]. Cùng chiều với replay (GSM8K 7,51% so với 6,78%; HumanEval 6,84% so với 7,99%).
Lượt Q bớt đi trên GPU: Qwen toán 12,0% (2 cụm) so với 11,4% (cả kho), dự kiến từ replay ~12,2%.

| ID | Kết quả | Đứng |
|---|---|---|
| P19 | 1,088× [1,078; 1,098], giảm lượt Q 12,0% | có |
| P20 | 1,009× [1,004; 1,014] so với cả kho; lượt Q 16.120 so với 16.227 | có (CI cũng > 1) |
| P21 | 1,035× [1,026; 1,042] so với mem_sim64 | có |
| P24 | 1,072× [1,062; 1,083]; giữ 88% mức lợi của cả kho; lượt Q 15.053 so với 14.944 | có (dự đoán âm đúng) |
| P25 | Định tuyến 0,6–0,7 ms/câu. Code: khớp target 186/187/187/185, đứng. Qwen toán: fixed2_stop 181, mem_sim64 187, lệch 6 > 5 | không (Qwen toán) |

P25 hỏng theo đúng tiêu chí đã ghi, nhưng lệch nằm ở arm `mem_sim64` (khớp nhiều hơn gốc), không ở arm 2 cụm (lệch 2). Tất
cả 120 câu không khớp target ở hai suite đều rẽ ở một token mà hai lựa chọn đầu cách nhau ≤ 0,031 logit (FP16), nên đây là
hòa số học, bộ nhớ không đổi phân phối của P. Ngưỡng ±5 câu đặt quá chặt cho 200 câu.

## Kết quả P22–P23, P25: Llama toán (6ffc8ef, 14/12/2026, tối)

`cluster_llama` chạy đủ 200/200 câu; nhãn cụm trùng sha256 với replay (3898dda…, cụm 1.910 và 1.090).

| Cặp | Tất cả | MATH-500 | GSM8K |
|---|---|---|---|
| fixed2_stop so với target_ar | 3,112× [3,052; 3,175] | 3,186× | 3,025× |
| mem_all so với fixed2_stop | 1,056× [1,046; 1,066] | 1,069× | 1,041× |
| mem_sim64 so với fixed2_stop | 1,032× [1,022; 1,042] | 1,040× | 1,024× |
| mem_cluster2 so với fixed2_stop | 1,064× [1,054; 1,075] | 1,072× | 1,056× |
| mem_cluster2 so với mem_all | 1,008× [1,002; 1,013] | 1,003× [0,995; 1,009] | 1,014× [1,007; 1,021] |
| mem_cluster2 so với mem_sim64 | 1,031× [1,023; 1,039] | 1,030× | 1,031× |

Lượt Q bớt đi: 9,25% (2 cụm) so với 8,94% (cả kho); replay dự kiến ~9,2%.

| ID | Kết quả | Đứng |
|---|---|---|
| P22 | 1,064× [1,054; 1,075]; giữ 115% mức lợi của cả kho (mem_sim64 ở run trước: 37%) | có |
| P23 | lượt Q 15.757 so với 15.797 của cả kho; so với mem_sim64 1,031× [1,023; 1,039] | có |
| P25 | định tuyến 0,6 ms/câu; khớp target 177/177/178/176 | có |

**Tổng kết P19–P25:** 6/7 đứng; P25 hỏng ở Qwen toán vì `mem_sim64` lệch 6 câu khớp target (hòa FP16). Trên toán, ở cả hai họ
model, 2 cụm nhanh hơn cả kho có ý nghĩa thống kê (1,009× và 1,008×, cùng nhờ GSM8K; MATH-500 hòa) và nhanh hơn chọn 64
tài liệu khoảng 3%. P10 được vá: cách khai thác độ liên quan không có chi phí theo câu giữ đủ, thậm chí hơn, mức lợi của cả
kho. Trên code, 2 cụm kém cả kho 0,9% đúng như dự đoán âm. Ba suite có 212 câu không khớp target, tất cả rẽ ở token có hai
lựa chọn đầu cách nhau ≤ 0,031 logit.

## Dự đoán cho suite `placement` (đăng ký 15/12/2026, trước khi chạy)

Mục đích: lấy số của cùng một phiên GPU cho Hình 1 (ba chỗ đặt bộ nhớ) và phép phân rã so với Ouroboros, chốt claim bề
rộng 32 gần tối ưu, và đo ô thứ tư của bảng 2×2 bộ nhớ × luật dừng. Qwen2.5-1.5B → 7B, 200 câu Main
(`configs/full_eval_200.json`, cùng bộ câu với lần Main 15 cấu hình), T4×2, FP16, greedy, corpus ghim
`data/memory_corpus_v1.jsonl.gz`.

Chín arm, thứ tự xoay vòng theo câu như mọi suite: `target_ar`, `ouro4_hist`, `ouro16_hist` (Ouroboros γ=4 và γ=16, mỗi
arm một pool cụm từ riêng giữ qua các câu), `fuse_only`, `fuse_only+mem_all`, `fuse_stop`, `fuse_stop+mem_all`,
`fixed2_stop`, `fixed2_stop_w64` (method với 64 node mỗi lượt Q).

Log thêm để replay được quyết định dừng: mỗi vòng của arm có luật dừng ghi đặc trưng hazard của từng token nháp
(`hazard_x`); mỗi câu ghi top-8 id và log-prob của Q dọc output của target (`annotation.q_top8`, một forward Q sau các
arm đã đo giờ, không tính vào thời gian).

Số nền dùng để đặt dự đoán: lần Main (63350cc) có `fuse_only` 0,539 lượt Q và 0,094 lượt P mỗi token, 36,2 ms mỗi lượt
Q; `ouro4_hist` 0,378 lượt Q, 0,178 lượt P, 51,6 ms mỗi lượt Q; `fixed2_stop` nhanh hơn `ouro4_hist` 1,51×. Lần
Ouroboros 100 câu cũ: γ=16 0,590 lượt Q mỗi token, 52,5 ms mỗi lượt Q, so với cây W16 0,607 và 36,6 ms. Mô hình chi phí
(0,043 ms mỗi node, mức bớt lượt Q từ replay) dự báo tối ưu bề rộng ở W48–W64, chỉ hơn W32 1,1–1,3%. Replay 2×2 dự báo
`fuse_only+mem_all` khoảng 26,2 ms/token so với 28,4.

| ID | Dự đoán | Tiêu chí đứng |
|---|---|---|
| P26 | Cùng độ dài nháp 16, mỗi lượt Q của Ouroboros đắt hơn | ms mỗi lượt Q của `ouro16_hist` ≥ 1,25 lần `fuse_only` |
| P27 | Chênh lệch nằm ở chi phí mỗi lượt, không ở số lượt | lượt Q mỗi token của `ouro16_hist` bằng 0,90–1,25 lần `fuse_only` |
| P28 | Nháp ngắn làm tốn lượt P | lượt P mỗi token của `ouro4_hist` ≥ 1,6 lần `fuse_only` |
| P29 | Method nhanh hơn cả hai cấu hình Ouroboros | `fixed2_stop` so với từng arm Ouroboros: điểm ước lượng ≥ 1,40 và CI 95% > 1,30 |
| P30 | W64 không đáng kể so với W32 | `fixed2_stop_w64` so với `fixed2_stop`: điểm ước lượng trong [0,985; 1,013] |
| P31 | Cơ chế của P30 | W64 giảm lượt Q mỗi token 1–8% và làm mỗi lượt Q đắt thêm 0,5–3,0 ms |
| P32 | Bộ nhớ khi không có luật dừng | `fuse_only+mem_all` so với `fuse_only`: CI 95% > 1, điểm ước lượng trong [1,05; 1,11]; lượt Q mỗi token giảm 10–15%; lượt P mỗi token lệch ≤ 1% |
| P33 | Bộ nhớ × luật dừng là phân bổ lại, không cộng hưởng | lợi của bộ nhớ khi có dừng chia cho lợi khi không dừng trong [0,96; 1,04]; có dừng thì bộ nhớ bớt 0,5–5% lượt P mỗi token; `+mem_all` và W64 lệch ≤ 5 câu khớp target so với arm gốc |

Report (`scripts/memory_e2e_report.py`) chấm tự động P26–P33 và in bảng phân rã ms drafter / ms target mỗi token cho
từng arm. Thời gian dự kiến: khoảng 2 giờ cho 9 arm × 200 câu (ước từ tok/s của lần Main), cộng 15–20 phút tải model và
dựng index, tức khoảng 2,5 giờ một phiên.

## Kết quả P26–P33: suite `placement` (aafc851, 16/12/2026)

200/200 câu, một phiên T4×2. Phiên này chậm hơn lần Main khoảng 2% ở mọi arm (`fixed2_stop` 42,17 so với 42,9 tok/s;
`fuse_only` 34,38 so với 35,3), tỉ lệ giữa các arm giữ nguyên. Khớp target 181–185/200 ở mọi arm có drafter.

| Cấu hình | ms/token | ms drafter | ms target | Lượt Q/token | ms/lượt Q | Lượt P/token |
|---|---|---|---|---|---|---|
| target_ar | 62,84 | 0 | 62,37 | 0 | — | 1,0 |
| ouro4_hist | 36,22 | 20,16 | 16,03 | 0,378 | 53,3 | 0,178 |
| ouro16_hist | 37,23 | 28,66 | 8,52 | 0,516 | 55,5 | 0,089 |
| fuse_only | 29,08 | 20,15 | 8,30 | 0,539 | 37,4 | 0,094 |
| fuse_only+mem_all | 26,83 | 17,92 | 8,29 | 0,473 | 37,9 | 0,094 |
| fuse_stop | 25,23 | 15,81 | 8,81 | 0,415 | 38,1 | 0,112 |
| fuse_stop+mem_all | 23,36 | 14,17 | 8,59 | 0,365 | 38,8 | 0,109 |
| fixed2_stop | 23,71 | 14,29 | 8,65 | 0,381 | 37,5 | 0,105 |
| fixed2_stop_w64 | 23,07 | 13,90 | 8,43 | 0,361 | 38,5 | 0,104 |

| ID | Quan sát | Đứng |
|---|---|---|
| P26 | 55,5 so với 37,4 ms mỗi lượt Q (1,49×) | có |
| P27 | 0,516 so với 0,539 lượt Q mỗi token (0,96×) | có |
| P28 | 0,178 so với 0,094 lượt P mỗi token (1,90×) | có |
| P29 | 1,525× [1,507; 1,542] so với ouro4_hist; 1,567× [1,536; 1,599] so với ouro16_hist | có |
| P30 | 1,028× [1,024; 1,032], vượt cận trên 1,013 | không |
| P31 | lượt Q giảm 5,3%; mỗi lượt Q đắt thêm 0,99 ms | có |
| P32 | 1,084× [1,075; 1,092]; lượt Q giảm 12,3% (đúng bằng replay); lượt P −0,11% | có |
| P33 | tỉ số lợi 0,998 (1,082× / 1,084×); bộ nhớ bớt 2,5% lượt P khi có dừng; khớp target lệch ≤ 3 | có |

**P30 hỏng theo đúng tiêu chí.** Phần drafter của W64 khớp cơ chế (P31): lượt Q giảm 5,3%, mỗi lượt đắt thêm 2,6%, nên ms
drafter mỗi token giảm 0,39 ms (khoảng 1,7% thời gian, mô hình dự báo 1,1–1,3%). Phần còn lại của 2,8% đến từ phía target:
mỗi lượt P của W64 rẻ hơn 2,2% (80,9 so với 82,7 ms) dù độ dài nháp (9,65 so với 9,56) và số nhánh (7,95 so với 7,94)
gần như bằng nhau. Chênh này gắn với thứ tự chạy: thứ tự xoay vòng giữ nguyên thứ tự tương đối giữa các arm, nên W64 luôn
chạy ngay sau `target_ar` và chạy trước W32 ở 178/200 câu. Ở 178 câu đó, tỉ số ms mỗi lượt P (W64/W32) là 0,974; ở 22 câu
còn lại là 1,000, và lợi tốc độ là 1,017×. Ước lượng theo cơ chế: W64 nhanh hơn W32 khoảng 1,7%; con số 2,8% có phần là
hiệu ứng thứ tự. Kết luận cho bài: bề rộng tối ưu nằm quanh W48–W64 và lợi so với W32 nhỏ (1,7–2,8%); mô hình chi phí đánh
giá thấp khoảng 0,5 điểm phần trăm. Các kết quả chính giữ W32.

Lưu ý phương pháp cho mọi suite: thứ tự xoay vòng cân bằng vị trí tuyệt đối (mỗi vị trí lệch ±0,3% ở ms mỗi lượt P) nhưng
không cân bằng arm đứng trước. Các so sánh lệch dưới khoảng 2% giữa hai arm cạnh nhau cần một lần chạy có thứ tự cân bằng
theo cặp (Latin square có cân bằng arm đứng trước) trước khi claim.

**Tổng kết P1–P33:** 29/33 đứng; bốn chỗ hỏng là P3, P10, P25 và P30.

## Phản biện vòng 2: P34–P42 (ghi trước khi chạy, 17/12/2026)

Hai notebook chạy song song (`kaggle_pipeline.py`, nhóm R1 và R2). Mọi suite mới dùng thứ tự Williams: mỗi arm đứng ở mỗi vị
trí và đứng ngay sau mỗi arm khác số lần như nhau, để tránh lỗi thứ tự đã làm hỏng P30. Số dự báo lấy từ replay offline
(review2_tests.json, batch1/2) và từ phiên placement. "Lượt Q/token" và "ms/token" là tổng trên các câu, khoảng tin cậy
bootstrap 95% theo câu.

**R1 — suite `staged` (Qwen toán, 200 câu Main).** Kiểu Staged SD là `chain_store+mem_frozen`: Q kiểm một chuỗi lấy từ kho
tĩnh (seed + 3.000 output corpus, không cập nhật, không lịch sử yêu cầu, không hậu tố bị từ chối).

| ID | Dự đoán | Cơ sở |
|---|---|---|
| P34 | Lượt Q/token của `chain_store+mem_frozen` ≥ 1,6× `fuse_only+mem_all`; `fuse_only+mem_all` nhanh hơn ≥ 1,25× (ms/token) | replay −47,7% lượt Q (1,91×); mô hình chi phí 31,2 ms + 0,22 ms/nút |
| P35 | Hai thành phần đều có lợi riêng: ở kho tĩnh, cây giảm ≥ 20% lượt Q so với chuỗi; ở chuỗi, đủ nguồn giảm ≥ 22% so với kho tĩnh | replay 25,6% và 28,5% |
| P36 | Đối thủ giả (3 ứng viên sai mỗi lần tra) tăng lượt Q/token 1,10–1,35× và ms/token ≥ 1,05× so với `fuse_only+mem_all`; output trùng nhau ở ≥ 190/200 câu | replay +21% lượt Q; nháp bất biến trừ near-tie FP16 |
| P37 | Ouroboros được cấp cùng corpus nhanh hơn Ouroboros không corpus tối đa 1,10×; method đầy đủ vẫn nhanh hơn `ouro4_hist+mem_all` ≥ 1,35× | placement: 1,525× so với ouro4_hist; pool của Ouroboros khoá theo 1 token, thô hơn cây |

**R1 — suite `long` (50 + 50 câu Main đầu tiên, tối đa 512 token).**

| ID | Dự đoán | Cơ sở |
|---|---|---|
| P38 | `fixed2_stop+mem_all` nhanh hơn `target_ar` ≥ 2,5× và nhanh hơn `fixed2_stop` ≥ 1,04×; tỉ lệ output chạm trần ≤ 40% | placement 2,65× ở 256 token; output dài thì lịch sử yêu cầu dày hơn |

**R1 — audit logit (`fp16_audit.py`, 100 câu × 48 vị trí, drafter 1,5B).**

| ID | Dự đoán | Cơ sở |
|---|---|---|
| P41 | FP16: argmax của gói cây khác tuần tự ở ≤ 0,5% vị trí, mọi chỗ khác có biên top-1 − top-2 < 0,1; FP32: không quá 1 vị trí | 27 nháp lệch, đều có biên < 0,05 (trung vị 0,015) |

**R2 — suite `holdout_mixed` (300 câu mới, toán và code xen kẽ, bộ nhớ = cả hai corpus).**

| ID | Dự đoán | Cơ sở |
|---|---|---|
| P39 | (a) `+mem_all` nhanh hơn `fixed2_stop` ≥ 1,04× ở riêng nửa toán và riêng nửa code; (b) 2 cụm so với cả kho trong [0,98; 1,02]×; (c) phân hoạch ngẫu nhiên cùng cỡ tốn ≥ 1% lượt Q/token hơn 2 cụm | replay luồng trộn −0,7 đến −0,8%; random +1,5 đến +4,4% |

**R2 — suite `fp32_small` (Qwen2.5-0.5B → 1.5B, 50 + 50 câu Main, FP32 và FP16).**

| ID | Dự đoán | Cơ sở |
|---|---|---|
| P40 | FP32: `fuse_only` và `fuse_only+mem_all` cho cùng output ở ≥ 99/100 câu và cùng nháp ở ≥ 99/100 câu; khớp `target_ar` ≥ 98/100. Bộ nhớ giảm ≥ 5% lượt Q/token ở cả hai độ chính xác | bất biến đúng khi số học đủ chính xác; FP16 là nguồn duy nhất của lệch |

**R2 — suite `staged_llama` (Llama 1B → 8B, 200 câu Main).**

| ID | Dự đoán | Cơ sở |
|---|---|---|
| P42 | Lượt Q/token của `chain_store+mem_frozen` ≥ 1,6× `fuse_only+mem_all`; nhanh hơn ≥ 1,2× | replay Llama −46,0% lượt Q |

Tiêu chí hỏng: một dự đoán hỏng khi khoảng tin cậy 95% nằm hẳn ngoài ngưỡng đã ghi. Kết quả nào cũng được báo cáo.

### Kết quả P34–P42 (17/12/2026)

Hai notebook chạy song song ở commit `52e045b`, mọi suite xong trọn vẹn, thứ tự Williams cân bằng đúng (mỗi cặp arm
trước–sau xuất hiện như nhau, lệch tối đa 1 lần). Tỉ số là tỉ số tổng theo token, khoảng tin cậy 95% là bootstrap ghép cặp
theo câu (4.000 lần lấy mẫu, seed 0). File kết quả: `full_eval_results_staged.zip`, `full_eval_results_long.zip`,
`audit_results.json`, `full_eval_results_holdout.zip`, `full_eval_results_200.zip` (fp32_small),
`full_eval_results_llama_staged.zip`.

**Suite `staged` (Qwen toán, 200 câu Main).**

| Cấu hình | ms/token | Lượt Q/token | ms/lượt Q | Nút/lượt Q | Khớp target |
|---|---|---|---|---|---|
| target_ar | 62,70 | 0 | — | — | 200 |
| chain_store+mem_frozen (kiểu Staged SD) | 39,45 | 0,905 | 33,8 | 7,5 | 181 |
| chain+mem_all | 30,88 | 0,648 | 34,0 | 8,1 | 181 |
| fuse_store+mem_frozen | 32,87 | 0,673 | 35,7 | 26,9 | 181 |
| fuse_only+mem_all | 26,03 | 0,473 | 36,4 | 28,2 | 181 |
| fixed2_stop+mem_all | 21,40 | 0,340 | 36,1 | 29,9 | 183 |
| fuse_fake+mem_all | 30,43 | 0,594 | 36,3 | 27,9 | 181 |
| ouro4_hist | 38,50 | 0,378 | 59,5 | — | 183 |
| ouro4_hist+mem_all | 38,70 | 0,365 | 61,9 | — | 184 |

Năm arm cây/chuỗi cho output giống hệt nhau ở 200/200 câu; 19 câu lệch target là cùng một tập ở cả năm arm. Nháp từng vòng
giống hệt `fuse_only+mem_all` ở 169–175/200 câu (near-tie FP16, xem P41).

**Suite `long` (100 câu, tối đa 512 token):** target_ar 62,83 ms/token; `fixed2_stop` 21,90 (0,377 lượt Q/token);
`fixed2_stop+mem_all` 20,17 (0,333). Khớp target 93 và 94/100; 20/100 câu chạm trần.

**Audit (100 câu × 48 vị trí, drafter 1,5B):** FP16 gói cây lật argmax ở 2/4.800 vị trí (biên 0 và 0,016), đoạn tuần tự
không mặt nạ cây lật đúng 2 vị trí đó; |Δlogit| trung vị 0,031, max 0,082. FP32: 0/4.800, |Δlogit| max 0,0001.

**Suite `holdout_mixed` (300 câu mới):** target_ar 64,07 ms/token; `fixed2_stop` 26,33; `+mem_all` 24,15; `+mem_cluster2`
24,09; `+mem_rand2` 24,55. K-means tách gần đúng theo miền (một cụm 2.502 self_oss + 474 MBPP, cụm kia toán + 24 self_oss).

**Suite `fp32_small` (0.5B → 1.5B, 100 câu):** FP32 `fuse_only` và `fuse_only+mem_all`: output 100/100 và nháp 100/100 giống
hệt, khớp target 100/100; FP16: output 100/100, nháp 85/100, khớp target FP32 87/100; riêng target FP16 khớp target FP32
91/100.

**Suite `staged_llama` (200 câu Main):** target_ar 67,67 ms/token; kiểu Staged SD 41,63 (1,268 lượt Q/token);
`fuse_store+mem_frozen` 36,11 (0,978); `fuse_only+mem_all` 28,14 (0,635); `fixed2_stop+mem_all` 21,66 (0,398). Output giống
hệt giữa các arm cây/chuỗi ở 200/200 câu.

| ID | Quan sát | Đứng |
|---|---|---|
| P34 | Lượt Q 1,914× [1,886; 1,943]; thời gian 1,515× [1,499; 1,532] (MATH-500 1,49×, GSM8K 1,54×) | có |
| P35 | Cây giảm 25,6% [24,9; 26,4] ở kho tĩnh; đủ nguồn giảm 28,4% [27,1; 29,7] ở chuỗi (replay: 25,6% và 28,5%) | có |
| P36 | Lượt Q 1,255× [1,248; 1,263]; thời gian 1,169× [1,164; 1,173]; output giống hệt 200/200 | có |
| P37 | Ouroboros + corpus so với không corpus 1,005× [0,998; 1,012] (lượt Q −3,6%, mỗi lượt đắt hơn 4%); method nhanh hơn 1,808× [1,787; 1,831] | có |
| P38 | So với target 3,115× [3,034; 3,197]; so với không bộ nhớ 1,086× [1,074; 1,099]; chạm trần 20/100 | có |
| P39 | (a) toán 1,080× [1,068; 1,093], code 1,100× [1,086; 1,113]; (b) 2 cụm/cả kho 0,997× [0,994; 1,001]; (c) ngẫu nhiên/2 cụm lượt Q 1,028× [1,022; 1,034] | có |
| P40 | FP32 output 100/100, nháp 100/100, khớp target 100/100; lượt Q giảm 1,156× [1,137; 1,177] (FP32) và 1,157× (FP16) | có |
| P41 | FP16 lật 2/4.800 (0,04%), biên 0 và 0,016; FP32 lật 0 | có |
| P42 | Lượt Q 1,996× [1,962; 2,030]; thời gian 1,479× [1,462; 1,496] | có |

**Tổng kết P34–P42: 9/9 đứng.** Ba điểm cho bài: (1) khoảng cách với kiểu Staged SD đo bằng thời gian thật là 1,5× ở cả hai
họ model, và tách thành hai phần đều có lợi riêng (cây ở bước kiểm của drafter; nguồn trực tuyến), gần như nhân với nhau;
(2) hai can thiệp nhân quả trên GPU: đối thủ giả làm chậm 17% mà không đổi output, còn cùng corpus đặt vào Ouroboros không
giúp gì; (3) bất biến đúng tuyệt đối ở FP32; lệch ở FP16 là near-tie của phép tính nhiều token, có cả khi không có cây.
Phân cụm bộ nhớ không đem lại lợi so với dùng cả kho, nhưng phân hoạch sai thì thiệt: bộ nhớ tự định tuyến.

## GB10 và EAGLE-3: P43–P49 (ghi trước khi chạy, 17/12/2026)

**Khung dự đoán.** Thời gian mỗi token tách thành phần drafter và phần target: T = N_Q·C_Q + N_P·C_P + overhead. Bộ nhớ bớt
một tỉ lệ r lượt drafter; nếu s là phần thời gian drafter của cấu hình không bộ nhớ, thì lợi về thời gian là 1/(1 − r·s).
Số lượt (N_Q, N_P mỗi token) chỉ phụ thuộc model, bộ nhớ và câu hỏi, không phụ thuộc phần cứng (greedy, bất biến). Chi phí
mỗi lượt (C_Q, C_P) và do đó s phụ thuộc phần cứng và runtime. Vì vậy lượt GB10 kiểm hai thứ: số lượt có giữ nguyên
không, và thời gian có theo đúng chi phí mỗi lượt đo được ở GB10 không.

Kiểm lại quy tắc trên dữ liệu T4 đã có (sai số = dự báo − đo, theo điểm phần trăm):

| Lần chạy | r (lượt Q bớt) | s (phần drafter) | Dự báo | Đo được | Sai số |
|---|---|---|---|---|---|
| long, fixed2_stop | 11,78% | 0,601 | 1,076× | 1,086× | −1,0 |
| holdout_mixed, fixed2_stop | 12,47% | 0,595 | 1,080× | 1,090× | −1,0 |
| fp32_small, fuse_only (FP32) | 13,52% | 0,758 | 1,114× | 1,104× | +1,0 |
| fp32_small, fuse_only (FP16) | 13,55% | 0,826 | 1,126× | 1,107× | +1,9 |

Tham số T4 làm mốc (staged, Qwen, 200 câu Main): `fixed2_stop+mem_all` 0,340 lượt Q và 0,100 lượt P mỗi token, s = 0,57,
36,1 ms/lượt Q, 83,1 ms/lượt P; `fuse_only+mem_all` 0,473 và 0,094; kiểu Staged SD 0,905 và 0,094. GB10 (DGX Spark) có
băng thông bộ nhớ 273 GB/s dùng chung CPU và GPU, nên ở batch 1 cả Q lẫn P bị giới hạn băng thông; tỉ lệ khối lượng trọng
số Q/P (1,5B/7B ≈ 0,21) thấp hơn tỉ lệ chi phí mỗi lượt đo ở T4 (36,1/83,1 ≈ 0,43). Do đó s trên GB10 dự kiến thấp hơn T4
và lợi của bộ nhớ nhỏ hơn.

Quy trình: trước bất kỳ lượt E2E nào trên GB10, chạy microbenchmark C_Q (theo số nút) và C_P (theo số nút và độ sâu) của
cặp Qwen, ghi vào repo, rồi tính dự báo số cho P45–P46 theo công thức ở trên và commit trước khi chạy E2E.

| ID | Dự đoán | Tiêu chí hỏng |
|---|---|---|
| P43 | Số lượt Q và lượt P mỗi token trên GB10 (cùng model, FP16, greedy, 200 câu Main) bằng số trên T4 của cùng arm, sai lệch ≤ 3% với mọi arm có drafter | Một arm lệch > 3% |
| P44 | s (phần thời gian drafter) của `fixed2_stop` trên GB10 thấp hơn T4 (0,60) | s_GB10 ≥ 0,60 |
| P45 | Lợi của bộ nhớ (`fixed2_stop+mem_all` so với `fixed2_stop`) trên GB10 bằng 1/(1 − r·s_GB10) với r lấy từ T4, sai số ≤ 2 điểm; và vẫn ≥ 1,03× | Sai số > 2 điểm hoặc CI 95% nằm dưới 1,03× |
| P46 | Tốc độ mọi arm so với target trên GB10 bằng dự báo từ số lượt T4 nhân chi phí mỗi lượt đo bằng microbenchmark GB10, sai số ≤ 10% tương đối | Một arm sai > 10% |
| P47 | Cây + đủ nguồn vẫn nhanh hơn kiểu Staged SD ≥ 1,30× trên GB10 (T4: 1,52×; tỉ số lượt Q 1,91× không đổi theo phần cứng) | CI 95% nằm dưới 1,30× |

**EAGLE-3 (Llama-3.1-8B, head EAGLE-3 chính thức).** Bộ nhớ được tích hợp theo cùng nguyên tắc: ứng viên từ bộ nhớ được
kiểm trong forward của head, và cây nháp của EAGLE-3 giữ nguyên (mọi nút mà EAGLE-3 sẽ mở vẫn được mở, logit của nó lấy từ
forward có chứa nút đó). Dự đoán áp dụng cho cách tích hợp này; nếu phải đổi cây nháp thì ghi dự đoán mới trước khi chạy.

| ID | Dự đoán | Tiêu chí hỏng |
|---|---|---|
| P48 | Bất biến: ở FP32, output của EAGLE-3 + bộ nhớ giống hệt EAGLE-3 ở ≥ 99/100 câu; ở FP16, mọi chỗ lệch có biên top-1 − top-2 < 0,1 | Dưới 99/100 ở FP32, hoặc một chỗ lệch FP16 có biên ≥ 0,1 |
| P49 | Bộ nhớ bớt ≥ 8% lượt forward của head; lợi về thời gian bằng 1/(1 − r_E·s_E) sai số ≤ 2 điểm, với s_E là phần thời gian của head trong EAGLE-3 không bộ nhớ. Vì head rẻ (s_E nhỏ), lợi dự kiến nhỏ, khoảng 1,01–1,06× | r_E < 8%, hoặc sai số > 2 điểm |

Ý nghĩa cho bài: P43 và P48 kiểm tính bất biến ở phần cứng và drafter mới; P45, P46 và P49 kiểm khung hạch toán dự báo được
cả trường hợp bộ nhớ ít giúp. Lợi nhỏ trên EAGLE-3 không làm hỏng claim nếu P49 đứng: claim là bộ nhớ đáng giá đúng bằng
phần thời gian drafter mà nó bớt được.

### Sửa P48–P49 và thêm P50–P54: EAGLE-3 trên T4 (ghi trước khi chạy, 17/12/2026)

**Rút P48–P49 trước mọi lần chạy.** Đọc mã EAGLE-3 chính thức (SafeAILab/EAGLE `cb7e0841`, `cnets.Model.topK_genrate`)
cho thấy ở mỗi độ sâu, đầu vào của head là hidden state do chính nó sinh ra ở bước trước
(`input_hidden = out_hidden[:, out_ids]`). Một token lấy từ bộ nhớ ở hai bước phía trước chưa có đầu vào cho tới khi bước
trước nó chạy xong, nên không thể kiểm nhiều token bộ nhớ trong một forward của head như drafter của method. Head luôn chạy
depth + 1 forward mỗi vòng, bất kể bộ nhớ. Vậy "bộ nhớ trong bước kiểm của drafter" chỉ áp dụng cho drafter là mô hình ngôn
ngữ chỉ nhận token; đây là ranh giới phạm vi của claim, sẽ ghi trong bài. Với EAGLE-3, chỗ đặt chính xác duy nhất còn lại
là phía verifier: một continuation lấy từ bộ nhớ được thêm vào cây của EAGLE-3 thành một nhánh từ gốc
(`scripts/eagle_memory.py`), target kiểm trong cùng forward, output vẫn là greedy của target. Đó là chỗ đặt khác (kiểu REST)
và được báo cáo như vậy.

**Thiết kế (nhóm E, một notebook).** `eagle_ours`: suite `eagle_ref` (target_ar, fixed2_stop, fixed2_stop+mem_all) trên cặp
Llama, 200 câu Main. `eagle3`: cùng 200 câu (đọc từ ZIP của `eagle_ours`), ba arm theo thứ tự Williams trong mã EAGLE
chính thức: `naive` (target một mình, cùng mã KV với EAGLE-3), `eagle3` (head chính thức `yuhuili/EAGLE3-LLaMA3.1-Instruct-8B`,
total_token 60, depth 7, top_k 10, greedy), `eagle3_mem` (thêm nhánh bộ nhớ ≤ 10 token: lịch sử request 1,0, corpus Llama
0,75, output trước của arm 0,75, khóa 2–4 token). Đo thời gian head, verify, truy xuất; số vòng; token mỗi vòng; nhánh nào
thắng. Kiểm trên CPU bằng mã EAGLE chính thức với target và head ngẫu nhiên (`tests/test_eagle3_t4.py`).

| ID | Dự đoán | Tiêu chí hỏng |
|---|---|---|
| P50 | `eagle3` khớp `naive` ≥ 180/200 câu; `eagle3_mem` khớp `eagle3` ≥ 190/200 | Dưới ngưỡng |
| P51 | Phần thời gian head trong `eagle3` (head_ms / wall) ≤ 0,35 | > 0,35 |
| P52 | `eagle3` nhanh hơn `naive` 1,8–3,5× | CI 95% nằm ngoài khoảng |
| P53 | Tỉ số (tốc độ method so với target_ar của `eagle_ref`) / (tốc độ `eagle3` so với `naive`) nằm trong [0,9; 1,6]: trên T4, method không thua EAGLE-3 quá 10% về hệ số tăng tốc (ước lượng: method khoảng 3,1×, EAGLE-3 khoảng 2,5× vì verify cây 60 nút đắt trên T4) | Ngoài khoảng |
| P54 | Nhánh bộ nhớ được chọn ở ≥ 3% số vòng; `eagle3_mem` so với `eagle3` trong [0,98; 1,10]× | Dưới 3% vòng, hoặc CI 95% nằm ngoài khoảng |

P43–P47 (GB10) giữ nguyên. Kết quả P53 so hai khung code khác nhau (HF eager của method, mã KV riêng của EAGLE), nên so hệ
số tăng tốc so với target của chính khung đó, không so ms/token tuyệt đối.

### Kết quả P50–P54: EAGLE-3 trên T4 (3ec2b88, chạy 17/12/2026)

Cả hai notebook chạy đủ 200/200 câu Main (100 MATH-500 + 100 GSM8K), Llama-3.1-8B-Instruct ở revision của manifest, T4×2,
FP16, greedy. EAGLE ghim `cb7e0841`, head `yuhuili/EAGLE3-LLaMA3.1-Instruct-8B`. CI là bootstrap cặp theo câu (4000 mẫu)
trên tỉ số tổng thời gian / tổng token.

| Arm | ms/token | Tăng tốc so với target cùng khung | Ghi chú |
|---|---|---|---|
| target_ar (khung của method, HF eager) | 66,65 | — | |
| fixed2_stop | 21,33 | 3,11× [3,05; 3,17] | 0,439 lượt Q/token, 0,123 lượt P/token |
| fixed2_stop+mem_all | 20,25 | 3,28× [3,21; 3,35] | bộ nhớ 1,055× [1,046; 1,065] trên cùng phiên |
| naive (khung EAGLE) | 68,27 | — | |
| eagle3 | 26,40 | 2,59× [2,50; 2,67] | head 7,14 + verify 18,27 ms/token; 5,32 token/vòng |
| eagle3_mem | 26,96 | 2,53× | nhánh bộ nhớ thắng 447/7198 vòng (6,2%); 5,52 token/vòng |

| ID | Kết quả | Đứng? |
|---|---|---|
| P50 | `eagle3` khớp `naive` 184/200 (đứng); `eagle3_mem` khớp `eagle3` 179/200 (< 190) | **Hỏng một nửa** |
| P51 | Phần thời gian head 0,271 | Đứng |
| P52 | 2,59× [2,50; 2,67] | Đứng |
| P53 | (3,29 / 2,59) = 1,27× [1,23; 1,32]; không bộ nhớ 1,21× [1,17; 1,25] | Đứng |
| P54 | Nhánh bộ nhớ thắng 6,2% số vòng (đứng); `eagle3`/`eagle3_mem` = 0,980× [0,970; 0,989]: CI chạm khoảng dự đoán nên đứng theo tiêu chí, nhưng ước lượng điểm dưới 0,98 | Đứng theo chữ; thực tế bộ nhớ làm EAGLE-3 chậm khoảng 2% |

Tổng: 42/47 dự đoán ghi trước đứng (P48–P49 rút trước khi chạy; P43–P47 chờ GB10). Cập nhật 17/12 sau P69–P71: 44/50 (P71 hỏng); sau P73–P75: 45/53 (P74, P75 hỏng).

Đọc kết quả:
- **P50.** Cây verify lớn hơn (60 + 10 nút) đổi cách làm tròn FP16, nên near-tie lật ở câu khác: `eagle3` lệch `naive` ở 16 câu,
  `eagle3_mem` ở 19 câu, hai tập không trùng nên hai arm chỉ khớp nhau 179/200. Cùng mức nhiễu này thấy giữa hai khung: `naive`
  khớp target_ar của method 178/200. Ngưỡng 190 đặt quá chặt so với nhiễu FP16 giữa các cách cài đặt.
- **P53.** So ms/token tuyệt đối cũng cho 1,30× [1,26; 1,35] vì hai target chỉ chênh 2,4%. Theo bộ: MATH-500 method 3,42× so với
  EAGLE-3 2,35×; GSM8K 3,15× so với 2,96×. Verify cây 60 nút chiếm 69% thời gian của EAGLE-3 trên T4; head chính thức huấn luyện
  trên dữ liệu chat, không phải toán. Cả hai điểm cần ghi rõ trong bài.
- **P54.** Nhánh bộ nhớ tăng token/vòng 3,8% nhưng phần thêm (truy xuất 0,13 ms/token, head thêm 0,4 ms/token, verify cây lớn hơn)
  ăn hết. GSM8K: 0,957×; MATH-500: 0,995×. Cùng corpus: trong bước kiểm của drafter 1,055×, trong Ouroboros 1,005×, phía verifier
  của EAGLE-3 0,980×. Chỗ đặt quyết định giá trị của bộ nhớ.

## Khoảng cách method–EAGLE-3 trên GB10: P55–P57 (ghi trước khi chạy, 17/12/2026)

**Mô hình** (`scripts/eagle_gap_model.py`). Thời gian mỗi token của mỗi bên, tính theo đơn vị một bước tự hồi quy của target
trong khung code của chính bên đó:

- method: t_m = q·a + p·(1 + d_m) + o_m
- EAGLE-3: t_E = r·(b + 1 + d_E) + o_E
- Tăng tốc = 1/t; khoảng cách R = t_E / t_m.

Số lượt không phụ thuộc phần cứng (greedy): q = 0,400 lượt Q/token, p = 0,1195 lượt verify/token (khoảng 97 nút mỗi lượt),
r = 0,1881 vòng EAGLE-3/token (60 nút). Tỉ số chi phí đo trên T4: a = 0,357 (một forward Q so với một bước AR), d_m = 0,272,
b = 0,556 (8 forward của head mỗi vòng), d_E = 0,422, o_m = 0,011, o_E = 0,015. Mô hình tái tạo T4: method 3,27× (đo 3,29×),
EAGLE-3 2,59× (đo 2,59×), R = 1,263 (đo 1,273).

Hai hệ quả của mô hình, dùng để đọc kết quả GB10:
- Verify rẻ đi (d nhỏ lại) làm R giảm: EAGLE-3 verify nhiều lần hơn mỗi token (0,188 so với 0,120) và mỗi lần đắt hơn.
- Drafter rẻ đi so với bước AR làm R tăng: method trả cho drafter 0,143 bước AR mỗi token, EAGLE-3 trả cho head 0,105.
- Nếu verify và drafter đều miễn phí, R → r/p = 1,57: phần lõi của khoảng cách là method nhận khoảng 8,4 token mỗi lượt
  verify, EAGLE-3 nhận 5,3 token mỗi vòng.

**Tiên nghiệm cho GB10.** Cân bằng tính toán/băng thông của GB10 khoảng gấp 4 lần T4 (đo được khoảng 100 TFLOPS BF16 và
khoảng 205 GB/s), nên phần chi phí thêm của một lượt verify rộng (d) còn 0,2–0,8 lần T4. Forward của drafter và head là băng
thông cộng overhead, trong khi bước AR 8B chậm đi vì băng thông thấp hơn, nên a, b, o còn 0,5–1,1 lần T4 (head và Q lệch nhau
tối đa 0,15). Lưới 1027 điểm: R từ 1,08 đến 1,47; phân vị 5/50/95% là 1,135 / 1,248 / 1,387. Kịch bản trung tâm (d × 0,45,
drafter × 0,85): method 3,77×, EAGLE-3 3,08×, R = 1,23.

**Thiết kế GB10.** Cùng 200 câu Main, cùng model, FP16, greedy, HF eager cho method; EAGLE-3 chính thức `cb7e0841` với
total_token 60, depth 7, top_k 10 như trên T4. Thêm một arm phụ: EAGLE-3 với total_token chọn trên 20 câu dev tách riêng
(trong {32, 48, 60, 80}), báo cáo bên cạnh, không tính vào P55–P57. Trước lượt E2E chạy microbenchmark đo sáu thời gian:
bước AR và lượt verify khoảng 97 nút trong khung của method, một forward Q, bước AR, một vòng head và lượt verify 60 nút trong
khung EAGLE; đưa vào `eagle_gap_model.py --microbench` và commit dự báo số trước khi chạy E2E.

| ID | Dự đoán | Tiêu chí hỏng |
|---|---|---|
| P55 | Token mỗi vòng của EAGLE-3 trên GB10 bằng T4 (5,32) sai lệch ≤ 3%; số forward head mỗi vòng không đổi | Lệch > 3% |
| P56 | Đưa sáu thời gian microbenchmark GB10 vào mô hình (số lượt lấy từ T4): dự báo tăng tốc của mỗi bên và R sai ≤ 8% tương đối so với E2E | Một trong ba sai > 8% |
| P57 | R trên GB10 nằm trong [1,10; 1,40], ước lượng điểm 1,23: method vẫn hơn EAGLE-3, khoảng cách thu hẹp nhẹ so với T4 (1,27) | CI 95% của R ra ngoài [1,10; 1,40] |

Nếu P57 hỏng ở phía dưới (R < 1,10) mà P56 đứng, mô hình vẫn giải thích được vì sao: microbenchmark sẽ cho thấy d hoặc b
khác tiên nghiệm. Nếu P56 hỏng, khung hạch toán không chuyển được sang EAGLE-3 trên phần cứng mới và bài phải nói vậy.

## Vòng 3: bảng chính một phiên, xếp hạng tự hiệu chỉnh, bỏ từng nguồn bộ nhớ: P58–P64 (ghi trước khi chạy, 17/12/2026)

**Xếp hạng tự hiệu chỉnh** (`scripts/rank_calibration.py`, arm `fixed2_rank+mem_all`). Cây của method xếp ứng viên
theo ước lượng xác suất drafter chọn token đó, đọc từ một bảng đếm theo ô: hạng tại node, khoảng tỉ trọng, độ sâu, số nguồn
có token, độ dài ngữ cảnh khớp, loại nguồn. Mỗi tầng ô làm mượt về tầng thô hơn, tầng thô nhất về tỉ trọng của production.
Nhãn miễn phí: sau mỗi lượt Q, token greedy của Q cho biết ứng viên nào đúng ở từng node trên đường của nó. Học trực
tuyến, giữ qua các câu, lưu cùng trạng thái chạy để resume. Output không đổi: cây chỉ quyết định Q kiểm đường nào.

Replay trên log GPU cũ (200 câu Main, so với cây production cùng bề rộng 32, có kho lưu sẵn): lượt Q −3,71% [−4,13; −3,31]
(Qwen toán), −2,71% [−3,20; −2,24] (Llama toán), −3,31% [−3,91; −2,75] (Qwen code); CPU thêm 0,18–0,21 ms mỗi lượt Q
(bộ logistic 20 đặc trưng cũ: khoảng +1 ms, gần như ăn hết lợi). Module trong repo cho kết quả trùng replay.

**Bỏ từng nguồn bộ nhớ trên GPU** (suite `loo_qwen`, Qwen toán): `fixed2_noH+mem_all` (không lịch sử request),
`fixed2_stop` (không output trong kho, chỉ 16 seed), `fixed2_stop+mem_frozen` (kho không học output của chính arm),
`fixed2_noR+mem_all` (không hậu tố bị loại), so với `fixed2_stop+mem_all`. Replay trước đó (arm `fuse_only`): bỏ lịch sử
+17,8% lượt Q, bỏ kho +14,1%, bỏ hậu tố bị loại +12,7%, bỏ output request trước +0,1% khi đã có kho.

**Bảng chính một phiên** (suite `table_qwen`, `table_llama`, `table_code`; 200 câu Main; thứ tự Williams): target, HF
assisted, PLD, REST, SuffixDecoding, Token Recycling, Ouroboros γ=4, kiểu Staged SD (`chain_store+mem_frozen`),
`fixed2_stop`, `fixed2_stop+mem_all`, `fixed2_rank+mem_all`. Llama bỏ Ouroboros (adapter viết cho Qwen); code bỏ REST
(datastore là GSM8K + MATH train).

| ID | Dự đoán | Tiêu chí hỏng |
|---|---|---|
| P58 | `fixed2_rank+mem_all` bớt lượt Q mỗi token so với `fixed2_stop+mem_all` ở cả 3 setting, mỗi setting ≥ 1,5% và CI 95% không chứa 0 | Một setting < 1,5% hoặc CI chứa 0 |
| P59 | Lợi thời gian của ranking trong [1,000; 1,030]×, CI dưới ≥ 0,995 (không chậm hơn), và bằng quy tắc 1/(1 − r·s) trừ overhead CPU sai ≤ 1,5 điểm; overhead (q_build_ms + rank_learn_ms thêm) ≤ 0,4 ms mỗi lượt Q | Một setting CI dưới < 0,995, sai quy tắc > 1,5 điểm, hoặc overhead > 0,4 ms |
| P60 | Output của `fixed2_rank+mem_all` khớp target ở số câu lệch không quá 5 so với `fixed2_stop+mem_all` (chỉ near-tie FP16) | Lệch > 5 câu, hoặc một chỗ lệch có biên top-1 − top-2 ≥ 0,1 |
| P61 | Trên GPU, thứ tự đóng góp lượt Q là lịch sử > kho > hậu tố bị loại > output request trước; bỏ lịch sử và bỏ kho mỗi cái tăng ≥ 8% lượt Q, bỏ hậu tố tăng ≥ 4%, bỏ output request trước thay đổi trong ±2% | Sai thứ tự hoặc sai một ngưỡng |
| P62 | Với mỗi arm bỏ nguồn, tỉ số thời gian so với `fixed2_stop+mem_all` bằng quy tắc 1/(1 − r·s) (r từ lượt Q, s đo trong cùng phiên) sai ≤ 2 điểm | Một arm sai > 2 điểm |
| P63 | `fixed2_stop+mem_all` hoặc `fixed2_rank+mem_all` nhanh nhất ở cả 3 setting, CI 95% của tỉ số so với baseline nhanh nhất > 1; tốc độ so với target: Qwen toán [2,6; 3,4]×, Llama toán [2,8; 3,6]×, Qwen code [2,2; 3,4]× | Một baseline không chậm hơn rõ, hoặc ngoài khoảng |
| P64 | Kiểu Staged SD chậm hơn `fixed2_stop+mem_all` ≥ 1,35× ở cả 3 setting (T4 trước: 1,52× Qwen, 1,48× Llama); Ouroboros chậm hơn ≥ 1,5× trên Qwen toán (trước: 1,81×) | CI 95% dưới ngưỡng |

## Theo phản biện 17/12: P65–P68 (ghi trước khi chạy, 17/12/2026)

Phản biện độc lập 17/12 (`review_2026-12-17` trong thư mục dự án) đề xuất bốn kiểm tra GPU; chạy sau vòng 3 trong hai
notebook M3 (Qwen, chỉ cần seed data) và M4 (Llama, cần bundle Llama và HF_TOKEN). Ghi trước khi chạy.

- `decoy_qwen`: `fuse_only+mem_all` sạch, cùng ba ứng viên giả mỗi lần tra ở trọng số 0 (placebo: tra cứu và chèn,
  cây không đổi; ứng viên trọng số 0 không bao giờ vào cây), nửa trọng số và ngang trọng số lớn nhất. 200 câu Main.
- `grid_llama`: đủ 2×2 trên Llama trong một phiên (chuỗi/cây × kho tĩnh/đủ nguồn), bù ô chuỗi + đủ nguồn còn thiếu.
- `order_s1..s3`: `fixed2_stop` và `fixed2_stop+mem_all` trên cùng 200 câu Main, ba thứ tự request xáo độc lập, mỗi lần kho
  và trạng thái reset.
- `eos_qwen`: target và `fixed2_stop+mem_all` tới 1.024 token mới trên 50 + 50 câu Main (để đo gần tới EOS).

| ID | Dự đoán | Tiêu chí hỏng |
|---|---|---|
| P65 | Placebo trọng số 0: lượt Q và số nút cây bằng arm sạch (lệch tổng ≤ 0,5%), thời gian trong [0,98; 1,02]×. Nửa trọng số: lượt Q tăng 12–24%; ngang trọng số: tăng 20–31% (lần GPU trước 25,5%). Output mỗi arm giả khớp arm sạch ≥ 190/200 câu | Một ngưỡng sai |
| P66 | Trên Llama: cây hơn chuỗi ở kho tĩnh ≥ 1,12×, nguồn trực tuyến hơn kho tĩnh ở chuỗi ≥ 1,15× và ở cây ≥ 1,15×; đường chéo ≥ 1,38× (trước 1,48×); lợi của cây và lợi của nguồn đều dương ở cả hai hàng/cột | CI 95% dưới một ngưỡng |
| P67 | Ở cả ba thứ tự, `fixed2_stop+mem_all` bớt 8–16% lượt Q mỗi token so với `fixed2_stop`; chênh giữa thứ tự lớn nhất và nhỏ nhất ≤ 3 điểm; lợi thời gian 1,03–1,11× ở mỗi thứ tự | Ra ngoài khoảng ở một thứ tự, hoặc chênh > 3 điểm |
| P68 | Tới 1.024 token: ≤ 10% output của target chạm trần; tốc độ method + bộ nhớ so với target trong [2,6; 3,6]×, và lệch không quá 10% so với 3,12× ở trần 512 | Ngoài khoảng |

## Làm lại ba bước cốt lõi của đợt 1 theo hai mock review 17/12: P69–P71 (ghi trước khi chạy, 17/12/2026 tối)

Replay CPU trên log GPU sẵn có (Qwen toán `placement`/`fuse_only`, nháp cố định; Llama toán và Qwen code `fixed2_stop`,
có điều kiện trên trace). Không chạy GPU.

- **Bước 2, cùng thông tin.** Mỗi bộ 30 câu (15 + 15 theo miền, seed cố định). Pool 30 tài liệu mỗi câu: hợp của top-10
  theo Jaccard prompt, top-10 theo 5-gram output P, top-10 theo 5-gram nháp Q. Chọn tham lam K = 3 và 10 tài liệu để tối
  thiểu số lượt Q *biết trước đường nháp Q* (cùng thông tin với oracle xếp hạng). So với: không corpus, cả kho, top-K theo
  từng heuristic, oracle xếp hạng (xếp đúng trong top-6 mỗi nút) trên cả kho và trên tập đã chọn. Kiểm thêm: tham lam so
  với duyệt hết 120 tập 3-trong-10 trên 30 câu Qwen.
- **Bước 3, độ phủ ba tầng.** Với mỗi gói Q, phân loại vì sao gói dừng: token kế của Q không có trong nguồn nào (thiếu
  phủ thô), có nhưng bị cắt khỏi top-k của nút (cắt tỉa), có trong top-k nhưng không vào cây 32 nút (xếp hạng/ngân sách),
  hoặc hết horizon/EOS. So arm sạch, đối thủ giả trọng số 0 / nửa / đủ, và tiêm độ phủ.
- **Bước 5, dự báo.** Một hàng mỗi câu. Đặc trưng độ phủ dọc nháp Q như pipeline gốc (`jobB`). So: chia ngẫu nhiên 10 fold
  (tái lập số gốc), chia theo thời gian (huấn luyện trên khối trước, dự báo khối sau), baseline chỉ-miền và Jaccard, dự báo
  phần lợi còn lại sau 32 token đầu từ đặc trưng của 32 token đầu.

| ID | Dự đoán | Tiêu chí hỏng |
|---|---|---|
| P69 | Cùng thông tin: dư địa của oracle xếp hạng trên cả kho ≥ 2 lần dư địa của tập 10 tài liệu chọn tối ưu (đều so với cả kho, production) ở cả 3 bộ; tham lam lệch duyệt hết ≤ 1 điểm ở K = 3 | Tỉ lệ < 2 ở một bộ, hoặc tham lam lệch > 1 điểm |
| P70 | Đối thủ giả đủ trọng số giữ tỉ lệ thiếu phủ thô (lệch ≤ 0,5 điểm) nhưng tăng tỉ lệ gói dừng do cắt tỉa + xếp hạng ≥ 5 điểm; trọng số 0 cho số lượt Q và phân loại giống hệt arm sạch; tiêm độ phủ giảm tỉ lệ dừng do thiếu phủ thô | Một điều kiện sai |
| P71 | R² chia ngẫu nhiên của đặc trưng độ phủ ≥ 0,6 ở cả 3 bộ (tái lập); chia theo thời gian thấp hơn ≥ 0,2; dự báo phần còn lại từ 32 token đầu R² ≤ 0,2 (kết quả âm, ghi như vậy) | Một ngưỡng sai |

### Kết quả P69–P71 (17/12/2026, replay CPU; file `.cache/redo_step{2,3,5}_*.json` của phiên phân tích)

**P69 — đứng.** 30 câu mỗi bộ (15 + 15 theo miền, seed 0). Lượt Q tổng, so với cả kho (production):

| Bộ | Không corpus | Cả kho | Chọn tối ưu 3 | Chọn tối ưu 10 | Oracle xếp hạng, cả kho | Oracle xếp hạng, 10 đã chọn | Tỉ lệ dư địa xếp hạng / chọn [KTC 95% bootstrap theo câu] |
|---|---|---|---|---|---|---|---|
| Qwen toán | 4.109 | 3.663 | 3.770 (+2,9%) | 3.636 (−0,7%) | 2.640 (−27,9%) | 2.887 (−21,2%) | 37,9 [≥ 15,2] |
| Llama toán | 2.665 | 2.511 | 2.481 (−1,2%) | 2.430 (−3,2%) | 1.990 (−20,7%) | 2.017 (−19,7%) | 6,4 [4,2; 17,4] |
| Qwen code | 2.558 | 2.356 | 2.326 (−1,3%) | 2.276 (−3,4%) | 1.816 (−22,9%) | 1.884 (−20,0%) | 6,8 [4,4; 14,6] |

Top-K theo heuristic đều không hơn cả kho: top-10 theo Jaccard prompt +4,0 đến +8,7% lượt Q; theo 5-gram output P −0,7 đến +4,2%;
theo 5-gram nháp Q −0,0 đến +3,2%. Tham lam so với duyệt hết 120 tập 3-trong-10 (30 câu Qwen): tham lam 3.770 lượt Q, duyệt hết 3.767 (lệch 0,07 điểm so với lượt Q không corpus; tham lam kém hơn ở 3/30 câu, mỗi câu 1 lượt). Đứng cả hai vế.

**P70 — đứng với mẫu số token, có ghi chú.** Lý do dừng gói Q, trên 100 token commit (trên toàn bộ 200 câu mỗi bộ):

| Bộ, điều kiện | Lượt Q | Thiếu phủ thô | Cắt top-k | Xếp hạng/ngân sách cây | Hết horizon/EOS |
|---|---|---|---|---|---|
| Qwen toán sạch | 22.636 | 17,89 | 5,63 | 14,41 | 9,36 |
| đối thủ giả trọng số 0 | 22.636 | giống hệt | | | |
| đối thủ giả nửa / đủ | 26.307 / 27.409 | 17,89 / 17,89 | 14,10 / 14,80 | 13,62 / 15,22 | 9,36 |
| tiêm độ phủ nửa / đủ | 20.812 / 19.250 | 9,03 / 0 | 2,84 / 0 | 22,26 / 30,86 | 9,36 |
| Llama toán sạch → giả đủ | 16.061 → 18.800 | 14,02 → 14,02 | 5,30 → 11,78 | 9,16 → 9,61 | 12,19 |
| Llama tiêm đủ | 13.844 | 0 | 0 | 22,87 | 12,19 |
| Qwen code sạch → giả đủ | 15.326 → 18.404 | 9,63 → 9,63 | 2,39 → 6,11 | 7,34 → 9,91 | 11,98 |
| Qwen code tiêm đủ | 13.347 | 0 | 0 | 15,31 | 11,98 |

Đối thủ giả đủ trọng số: thiếu phủ thô không đổi (cùng số đếm), cắt tỉa + xếp hạng tăng 6,3–10,0 / 100 token (9,4–11,5 điểm
tỉ phần gói). Trọng số 0: lượt Q và phân loại giống hệt arm sạch ở cả 3 bộ. Tiêm độ phủ đưa thiếu phủ thô về 0.
Ghi chú: đăng ký trước không ghi mẫu số. Tính theo tỉ phần gói thì vế "giữ thiếu phủ thô ≤ 0,5 điểm" hỏng (−5,0 đến −6,6 điểm)
chỉ vì số gói tăng; số đếm thiếu phủ thô thì giống hệt. Ghi là đứng theo mẫu số token, kèm ghi chú này.
**Phát hiện chính:** độ phủ hoàn hảo tại mọi nút chỉ giảm lượt Q 13–15% (Qwen toán 22.636 → 19.250; Llama 16.061 → 13.844;
code 15.326 → 13.347), vì các gói đó chuyển sang dừng do xếp hạng/ngân sách cây. Độ phủ cần nhưng không đủ; điểm nghẽn tiếp theo
là xếp hạng trong cây 32 nút, khớp P69.

**P71 — hỏng (vế 2).** RidgeCV trên 6 đặc trưng độ phủ dọc nháp Q (như `jobB`), 200 câu mỗi bộ, R² / Spearman:

| Bộ | Độ phủ, chia ngẫu nhiên | Độ phủ, chia theo thời gian | Chỉ miền (thời gian) | Jaccard (thời gian) | 32 token đầu → phần còn lại (ngẫu nhiên / thời gian) |
|---|---|---|---|---|---|
| Qwen toán | 0,799 / 0,90 | 0,813 / 0,88 | 0,134 | 0,117 | 0,095 / 0,222 |
| Llama toán | 0,800 / 0,86 | 0,815 / 0,84 | −0,001 | 0,087 | 0,040 / 0,034 |
| Qwen code | 0,894 / 0,93 | 0,878 / 0,91 | 0,237 | 0,159 | 0,081 / 0,135 |

Vế 1 đứng (≥ 0,6 cả 3 bộ). Vế 2 hỏng theo chiều ngược: chia theo thời gian (khối mở rộng, huấn luyện trên 50% đầu rồi dự báo
5 khối kế, baseline là trung bình tập huấn luyện) không thấp hơn chia ngẫu nhiên, nên quan hệ độ phủ → tiết kiệm không do rò rỉ
thứ tự. Vế 3 đứng với chia ngẫu nhiên (0,04–0,10) nhưng Qwen toán chia theo thời gian 0,222 > 0,2. Cách đọc: độ phủ dọc đường
nháp thật là *giải thích cơ chế* ổn định, không phải *dự báo trước khi giải mã*; 32 token đầu chỉ giải thích ≤ 0,26 phần lợi
còn lại. Không viết "dự báo được lợi ích" trong bài. Lệch với review độc lập (R² ≈ 0 theo thời gian) cần đối chiếu đặc trưng.

## Việc 6, 7 và T4 của kế hoạch offline: P73–P75 (ghi trước khi chạy, 17/12/2026 22:10)

Replay CPU trên log GPU sẵn có (`experiments/redo_p69_p71/redo_lib6.py`). Kiểm tra harness trước: production W32 phải ra
đúng 22.636 lượt Q (Qwen toán) và bộ chấm bucket W32 đúng 21.796 như task 3.

- **Việc 6, phân phối của Q.** Chỉ log `placement` (Qwen toán) có `q_top8`. (a) Ô tin cậy *trễ*, không tốn thêm lượt Q:
  biên top-1 − top-2 của Q ở token nháp ngay trước nút gốc (3 mức, thêm 1 mức "không biết" khi lệch khỏi output P),
  đưa vào bảng đếm của bộ chấm bucket. (b) Ô tin cậy *dẫn trước* ở chính vị trí được đoán: cần lượt Q, chỉ là trần.
  (c) Trần "Q xếp hạng gốc": ứng viên ở gốc (vẫn từ truy xuất) xếp theo xác suất thật của Q; nút sâu hơn như production.
- **Việc 7, W64.** Bộ chấm bucket với cây 64 nút, so production W64, cả 3 bộ.
- **T4, hình dạng kiểu Staged SD.** Cùng 32 nút, số con theo độ sâu (gốc, 1, 2, 3+) = (6, 3, 2, 1), so production (6, 6, …).

| ID | Dự đoán | Tiêu chí hỏng |
|---|---|---|
| P73 | (a) bớt thêm < 1,0 điểm % lượt Q so với bucket W32 (kết quả âm dự kiến, ghi như vậy); (c) bớt 4–8% so với production W32, không vượt "sửa xếp hạng ở tầng gốc" của đợt 1 (−7,5%) | (a) ≥ 1,0 điểm, hoặc (c) ngoài 4–8% |
| P74 | Bucket W64 bớt ≥ 1,5 điểm % lượt Q so với production W64 ở cả 3 bộ, overhead dựng cây + học ≤ 0,3 ms mỗi lượt Q so với production W64 (Python, cùng máy) | Một bộ < 1,5 điểm, hoặc overhead > 0,3 ms |
| P75 | Hình Staged (6, 3, 2, 1) tốn thêm ≥ 2% lượt Q so với production W32 ở cả 3 bộ | Một bộ < 2% |

Đối chiếu với review độc lập (R² theo thời gian) đã làm trước phần này và là phân tích hồi cứu, không phải dự đoán; ghi ở mục kết quả.

### Đối chiếu R² theo thời gian với review độc lập (17/12, hồi cứu)

Review độc lập ra R² chia theo thời gian ≈ 0 (Qwen toán 0,040; code 0,069); P71 của mình ra 0,81–0,88. Tái lập đúng số của họ
bằng cách cài lại hàm `r2()` của họ (OLS, 40% đầu rồi 3 khối 20%) trên chính CSV của họ, rồi hoán đổi đặc trưng và biến đích.
Replay khớp nhau: tổng lượt Q của arm đầy đủ bằng nhau từng câu ở Qwen toán và code (200/200); Llama của họ là trace khác.

| Bộ | Đặc trưng | Đích của họ (1 − q15/q13): ngẫu nhiên / thời gian | Đích của mình (lượt Q bớt mỗi token): ngẫu nhiên / thời gian |
|---|---|---|---|
| Qwen toán | Của họ: độ phủ 4-gram *chỉ của corpus* (2) | 0,373 / 0,040 | 0,187 / −0,145 |
| Qwen toán | Của mình: *phần độ phủ corpus thêm vào* trên mọi nguồn (6) | 0,862 / 0,804 | 0,820 / 0,786 |
| Qwen code | Của họ | 0,288 / 0,069 | 0,256 / −0,050 |
| Qwen code | Của mình | 0,810 / 0,776 | 0,891 / 0,849 |
| Llama (trace khác nhau) | Của họ / của mình | 0,405 / 0,185 — 0,588 / 0,502 | 0,221 / 0,093 — 0,807 / 0,785 |

Khác biệt nằm ở đặc trưng, không ở cách chia hay biến đích. Độ phủ tuyệt đối của corpus trôi theo thời gian vì lịch sử,
hậu tố và output tích lũy dần cũng phủ những chỗ đó; phần độ phủ *biên* mà corpus thêm vào thì giữ quan hệ ổn định.
Cả hai đều đo trên đường nháp thật nên vẫn là giải thích cơ chế, không phải dự báo trước. Kết luận P71 không đổi.

### Kết quả P73–P75 (17/12/2026 22:20)

Harness khớp trước khi chạy: production W32 22.636 và bucket W32 21.796 lượt Q (Qwen toán), như task 3. Trên 181/200 câu
có `q_top8` khớp output, top-1 của Q trùng y[k] ở 94,8% vị trí (trùng y[k+1] chỉ 1,1%), nên chỉ mục đúng.
Phần trăm là lượt Q, KTC 95% bootstrap ghép cặp theo câu.

| So sánh | Qwen toán | Llama toán | Qwen code |
|---|---|---|---|
| (6a) bucket + ô tin cậy trễ của Q, so bucket W32 | +0,92% [+0,65; +1,20] | — | — |
| (6b) bucket + ô tin cậy dẫn trước (trần), so bucket W32 | +0,77% [+0,52; +1,02] | — | — |
| (6c) Q xếp hạng gốc (trần), so production W32 | −6,15% [−6,59; −5,70] | — | — |
| Bucket W32 so production W32 (nhắc lại) | −3,71% | −2,71% | −3,31% |
| Production W64 so production W32 | −6,67% | −5,67% | −6,43% |
| (7) Bucket W64 so production W64 | −3,85% [−4,26; −3,46] | −2,33% [−2,79; −1,89] | −2,89% [−3,45; −2,39] |
| Bucket W64 so production W32 | −10,27% | −7,86% | −9,14% |
| (T4) Staged (6, 3, 2, 1) so production W32 | +2,42% [+2,05; +2,79] | +1,73% [+1,39; +2,08] | +1,39% [+1,02; +1,78] |

Overhead dựng cây + học (ms mỗi lượt Q, bucket W64 trừ production W64): lần chấm (2 replay chia 2 lõi) 0,22 / 0,39 / 0,50;
đo lại từng replay một, 2 lần: Llama 0,29, code 0,37.

- **P73 đứng.** (a) Ô tin cậy của Q còn làm bucket tệ đi 0,9% (thêm ô làm loãng bảng đếm); cả trần dẫn trước cũng tệ đi.
  Biên tin cậy của Q không phải tín hiệu xếp hạng hữu ích ở dạng ô đếm. (c) Biết phân phối thật của Q ở gốc chỉ gỡ 6,2%,
  dưới mức sửa xếp hạng gốc bằng oracle (−7,5%) vì ứng viên vẫn phải có trong top-6 truy xuất. Một đầu dự báo kiểu Medusa
  ở gốc là trần ~6% và cần thêm tính toán của Q, nên không đưa vào method.
- **P74 hỏng (vế overhead).** Lượt Q đạt ở cả 3 bộ (−2,3 đến −3,9 điểm), nhưng overhead Python 0,29–0,50 ms > 0,3 ở code
  (cả hai lần đo) và ở Llama trong lần chấm. Với lượt Q ~23,6 ms (ước lượng task 3) lợi ròng drafter vẫn dương khoảng 1–3%.
  Bucket W64 so production W32 bớt 7,9–10,3% lượt Q, nhưng mỗi node W64 tốn thêm thời gian Q; cần GB10/T4 để quyết.
- **P75 hỏng.** Hình Staged tệ hơn production ở cả 3 bộ, nhưng chỉ 1,4–2,4%, dưới ngưỡng 2% ở Llama và code. Kết luận:
  cây rộng đều theo trọng số truy xuất tốt hơn hình kiểu Staged SD với cùng 32 node, mức chênh nhỏ.

Tổng sổ sau P73–P75: 45/53 đứng.

### Kết quả vòng 3, phần Qwen toán (`table_qwen`, 17/12/2026 22:20)

Một phiên T4×2, 200 câu Main, 11 arm, revision `416cc0c`. Tốc độ = tỉ số tổng ms/token, KTC 95% bootstrap ghép cặp theo câu.
Số liệu: `experiments/round3/table_qwen_*`.

| Arm | ms/token | So với target | `fixed2_stop+mem_all` nhanh hơn arm này | Khớp target |
|---|---|---|---|---|
| `fixed2_rank+mem_all` | 21,68 | 2,915× [2,859; 2,969] | 0,991× [0,986; 0,997] | 182/200 |
| `fixed2_stop+mem_all` | 21,88 | 2,889× [2,838; 2,940] | — | 179/200 |
| `fixed2_stop` (không kho) | 23,69 | 2,668× | 1,083× [1,072; 1,093] | 183/200 |
| Token Recycling | 33,07 | 1,911× | 1,512× [1,489; 1,535] | 188/200 |
| Ouroboros γ=4 | 36,27 | 1,742× | 1,658× [1,637; 1,680] | 183/200 |
| SuffixDecoding | 39,37 | 1,605× | 1,800× [1,772; 1,829] | 185/200 |
| Kiểu Staged SD (chuỗi + kho tĩnh) | 40,79 | 1,550× | 1,864× [1,823; 1,907] | 181/200 |
| HF PLD | 44,23 | 1,429× | 2,022× [1,989; 2,055] | 186/200 |
| HF assisted | 46,90 | 1,348× | 2,144× [2,118; 2,170] | 184/200 |
| REST | 61,05 | 1,035× | 2,791× [2,739; 2,841] | 186/200 |
| target | 63,20 | 1 | 2,889× | 200/200 |

- **P58 (Qwen): đứng.** Xếp hạng tự hiệu chỉnh bớt 3,14% [2,58; 3,70] lượt Q mỗi token (replay dự báo 3,71%).
- **P59 (Qwen): hỏng ở vế overhead.** Nhanh hơn 1,0089× [1,0030; 1,0145] (trong [1,000; 1,030], CI dưới ≥ 0,995); quy tắc
  1/(1 − r·s) trừ overhead CPU dự báo 1,0115, sai 0,26 điểm. Nhưng overhead dựng cây + học thêm 0,464 ms mỗi lượt Q
  (q_build 1,354 + learn 0,071 so với 0,961), vượt ngưỡng 0,4. Lượt Q ≈ 36,7 ms.
- **P60 (Qwen): đứng.** Khớp target 182 so với 179 câu (lệch 3 ≤ 5); mọi chỗ lệch có biên top-1 − top-2 ≤ 0,031.
- **P63 (Qwen): đứng.** Method nhanh nhất; 2,89–2,92× so với target, trong [2,6; 3,4]; nhanh hơn baseline mạnh nhất
  (Token Recycling) 1,51×, CI dưới 1,49.
- **P64 (Qwen): đứng.** Kiểu Staged SD chậm hơn 1,86× (≥ 1,35; T4 trước 1,52×), Ouroboros chậm hơn 1,66× (≥ 1,5; trước 1,81×).

P58–P60, P63–P64 còn chờ Llama và code (M2); P61–P62 chờ `loo_qwen`.

Ghi chú vận hành (17/12 22:30): `loo_qwen` của M1 dừng sau câu 1 vì so khớp output luôn lấy `target_ar` làm mốc, mà suite
này (và `decoy_qwen`, `order_s*`, `grid_llama`) không chạy target. Sửa ở `d40314c`: thiếu target thì lấy arm đầu của suite
(arm sạch) làm mốc; có test hồi quy. Chưa có dữ liệu nào của `loo_qwen` được dùng; dự đoán P61–P62 giữ nguyên. Chạy lại
`loo_qwen` cùng M3 trong `kaggle/cell_m1b_m3.py`; M4 dùng revision đã sửa.

### Kết quả vòng 3, bảng chính đủ 3 setting (`table_llama`, `table_code`, 18/12/2026 08:10)

Cùng revision `416cc0c`, mỗi setting một phiên T4×2, 200 câu. `experiments/round3/round3_tables.json`.

| | Qwen toán | Llama toán | Qwen code |
|---|---|---|---|
| Method (`fixed2_stop+mem_all`) so với target | 2,889× [2,838; 2,940] | 3,287× [3,222; 3,352] | 2,951× [2,877; 3,024] |
| Baseline nhanh nhất | Token Recycling 1,911× | Token Recycling 1,973× | SuffixDecoding 1,945× |
| Method nhanh hơn baseline nhanh nhất | 1,512× [1,489; 1,535] | 1,667× [1,637; 1,696] | 1,518× [1,478; 1,557] |
| Method nhanh hơn chuỗi tĩnh (kiểu Staged SD) | 1,864× [1,823; 1,907] | 1,912× [1,865; 1,959] | 2,112× [2,067; 2,155] |
| Kho lưu sẵn (`fixed2_stop` → `+mem_all`) | 1,083× [1,072; 1,093] | 1,042× [1,033; 1,051] | 1,082× [1,070; 1,095] |
| Xếp hạng tự hiệu chỉnh: lượt Q bớt | 3,14% [2,58; 3,70] | 2,94% [2,27; 3,62] | 3,36% [2,71; 4,00] |
| Xếp hạng: tốc độ; quy tắc chi phí; sai | 1,0089× [1,0030; 1,0145]; 1,0114; −0,26 điểm | 1,0073× [1,0018; 1,0131]; 1,0049; +0,24 | 1,0096× [1,0039; 1,0151]; 1,0116; −0,19 |
| Overhead xếp hạng (ms mỗi lượt Q) | +0,464 | +0,456 | +0,453 |
| Khớp target: xếp hạng / method | 182 / 179 | 175 / 172 | 184 / 188 |

Baseline khác (so với target): Llama — kiểu Staged SD 1,720×, HF assisted 1,716×, SuffixDecoding 1,551×, HF PLD 1,417×,
REST 1,139×; code — Token Recycling 1,780×, Ouroboros 1,681×, HF PLD 1,483×, kiểu Staged SD 1,397×, HF assisted 1,248×.

- **P58 đứng** (3/3 setting ≥ 1,5%, CI không chứa 0).
- **P59 hỏng** ở vế overhead (0,45–0,46 ms > 0,4 ở cả 3); tốc độ, CI dưới và quy tắc chi phí (sai ≤ 0,26 điểm) đều đạt.
- **P60 đứng** (lệch 3 / 3 / 4 câu ≤ 5; biên ≤ 0,031).
- **P63 đứng** (method nhanh nhất ở cả 3, CI so với baseline nhanh nhất > 1,47; tốc độ so với target trong khoảng ở cả 3).
- **P64 đứng** (chuỗi tĩnh chậm hơn 1,86–2,11×; Ouroboros chậm hơn 1,66× trên Qwen toán).

Tổng sổ: 49/58 đứng. P61–P62 chờ `loo_qwen`; P65–P68 chờ M3/M4.

### Kết quả `loo_qwen` và M3 (18/12/2026 09:00)

Revision `d40314c`, Qwen toán, 200 câu (eos: 100 câu, 50 MATH-500 + 50 GSM8K, trần 1.024 token).
Số liệu `experiments/round3/{loo,decoy,order1-3,eos}_*`, `m3_results.json`.

**Bỏ từng nguồn (so với `fixed2_stop+mem_all`):**

| Nguồn bỏ đi | Lượt Q mỗi token | Bản đủ nhanh hơn | Quy tắc 1/(1 − r·s) | Sai |
|---|---|---|---|---|
| Lịch sử của request | +22,85% [+21,05; +24,83] | 1,1437× [1,1320; 1,1563] | 1,1303 | +1,35 điểm |
| Kho lưu sẵn (corpus) | +12,85% [+11,22; +14,54] | 1,0825× [1,0711; 1,0941] | 1,0734 | +0,91 |
| Hậu tố bị loại | +2,97% [+2,52; +3,43] | 1,0177× [1,0137; 1,0217] | 1,0171 | +0,06 |
| Output request trước | +0,15% [−0,10; +0,44] | 1,0000× [0,9971; 1,0031] | 1,0009 | −0,09 |

- **P61 hỏng** (một ngưỡng): đúng thứ tự lịch sử > kho > hậu tố > output trước, lịch sử và kho ≥ 8%, output trước trong ±2%,
  nhưng bỏ hậu tố chỉ +2,97% (ngưỡng ≥ 4%). Replay trên chính trace này kẹp đúng con số GPU: thêm hậu tố vào log không-hậu-tố
  −2,57%, bỏ hậu tố khỏi log đủ +3,76% (GPU 2,97%). Con số +12,8% của đợt 1 lấy từ trace khác (placement) và không dùng cho bài.
- **P62 đứng**: quy tắc chi phí sai ≤ 1,35 điểm ở cả 4 arm.

**Đối thủ giả (so với arm sạch `fuse_only+mem_all`):**

| Arm | Lượt Q | Nút cây | Thời gian | Output giống arm sạch |
|---|---|---|---|---|
| Trọng số 0 (placebo) | 0,00% (200/200 câu bằng nhau) | +0,00% | 1,0080× [1,0063; 1,0096] | 200/200 |
| Nửa trọng số | +18,73% [+18,20; +19,26] | +17,61% | 1,1242× | 200/200 |
| Đủ trọng số | +25,51% [+24,81; +26,21] | +24,22% | 1,1685× | 200/200 |

- **P65 đứng**: placebo không đổi lượt Q hay nút cây, thời gian +0,8% (trong ±2%, chi phí CPU của bước tra ứng viên giả);
  liều–đáp ứng đúng; trọng số đủ lặp lại gần như chính xác lần GPU trước (25,5% lượt Q, 1,169× thời gian).

**Ba thứ tự request reset:** bộ nhớ bớt 11,30% / 11,31% / 11,28% lượt Q mỗi token, nhanh hơn 1,081× / 1,080× / 1,076×
(CI dưới ≥ 1,065). **P67 đứng** (trong 8–16%, chênh 0,03 điểm ≤ 3, thời gian trong 1,03–1,11×).

**Output tới 1.024 token:** target chạm trần 3/100 câu (độ dài trung vị 338); method nhanh hơn target 3,041× [2,957; 3,126],
lệch −2,5% so với 3,12× ở trần 512; khớp target 92/100. **P68 đứng.**

Tổng sổ: 53/63 đứng. Còn P66 (M4), P43–P47 và P55–P57 (GB10).

### Tính lại FP32 mọi chỗ lệch đầu tiên so với target (W2, 18/12/2026 09:20, phân tích, không phải dự đoán)

173 ca duy nhất (121 Qwen, 52 Llama) từ 9 suite, P chạy FP32 trên đúng prefix đã khớp (`experiments/divergence/divergence_fp32.jsonl`).
- Ở cả 173 ca, hai token top-1 và top-2 của P ở FP32 chính là token của target và token của arm (không ca nào là token thứ ba).
- Chênh logit giữa hai token ở FP32: trung vị 0,012, 99% ≤ 0,038, lớn nhất 0,053; 168/173 ≤ 0,031, cả 173 ≤ 0,0625.
- FP32 chọn token của target ở 110 ca, của arm ở 63 ca (Qwen 82/39, Llama 28/24): FP16 tuần tự cũng không phải "đúng" ở
  hơn một phần ba số ca. Chỗ lệch là hòa thật của P, không phải lỗi của cây hay của bộ nhớ.
- Ca `mbpp:70` (biên FP16 0,0625): FP32 cho chênh 0,028, chọn token của target.

### Kết quả M4, lưới 2×2 trên Llama (`grid_llama`, 18/12/2026 11:20)

Revision `d40314c`, Llama 3.2-1B / 3.1-8B, toán, 200 câu, một phiên. `experiments/round3/llama_grid_*`, `m4_grid.json`.

| | Kho tĩnh | Đủ nguồn (lịch sử, hậu tố, kho, output) |
|---|---|---|
| Chuỗi | 39,31 ms/token, 1,268 lượt Q/token | 30,31 ms/token, 0,846 |
| Cây 32 nút | 34,19 ms/token, 0,978 | 26,79 ms/token, 0,636 |

- Cây hơn chuỗi: 1,150× [1,143; 1,157] ở kho tĩnh (ngưỡng 1,12), 1,131× [1,127; 1,136] ở đủ nguồn.
- Nguồn trực tuyến hơn kho tĩnh: 1,297× [1,282; 1,313] ở chuỗi, 1,276× [1,261; 1,292] ở cây (ngưỡng 1,15).
- Đường chéo: 1,467× [1,451; 1,484] (ngưỡng 1,38; lần trước 1,48×).
- Output của cả 4 arm giống nhau 200/200 câu (horizon cố định).

**P66 đứng** (mọi CI dưới đều trên ngưỡng, cả bốn hiệu ứng dương). Lưới 2×2 giờ đủ trên hai họ model.

Tổng sổ: 54/64 đứng. Còn P43–P47 và P55–P57 (GB10).

### Đăng ký trước P76–P80: EAGLE-3 với cây tinh chỉnh cho T4 (W5(iii), 18/12/2026, trước khi chạy)

Lý do: lần so sánh 17/12 dùng cây mặc định của EAGLE-3 (60 nút, sâu 7, top-k 10). Trên T4 bước kiểm tra cây 60 nút chiếm
69% thời gian của EAGLE-3, nên reviewer có thể nói ta so với một EAGLE-3 chưa được chỉnh cho GPU này.

Thiết kế (`scripts/eagle3_tune.py`, stage `eagle_tune`):
- Quét 7 cây (T, D, K) = (60,7,10), (48,6,10), (40,6,8), (32,6,8), (24,5,8), (16,4,6), (32,8,6) trên 40 câu
  (mỗi câu thứ 5 trong 200 câu của `eagle_ref`, đủ hai bộ dữ liệu), thứ tự xoay vòng. Luật chọn, cố định từ trước:
  ms/token tổng thấp nhất trên 40 câu này, hòa thì lấy cây nhỏ hơn.
- Chạy chính: cả 200 câu, ba arm naive / EAGLE-3 mặc định / EAGLE-3 tinh chỉnh, thứ tự Williams, một phiên.
  Số chính tính trên **160 câu không dùng để quét**. Tốc độ của method lấy từ kết quả `eagle_ref` trên đúng các câu đó
  (fixed2_stop+mem_all so với target_ar, cùng một phiên), tỉ số method/EAGLE dùng bootstrap ghép cặp chung qua câu, 4.000 lần.

Dự đoán (trên 160 câu giữ lại):
- **P76**: EAGLE-3 tinh chỉnh nhanh hơn EAGLE-3 mặc định 3–12% (tỉ số tốc độ trong [1,03; 1,12]), CI dưới > 1,00.
- **P77**: cây được chọn có tổng số nút T ≤ 40.
- **P78**: tốc độ method / tốc độ EAGLE-3 tinh chỉnh nằm trong [1,10; 1,25] (lần trước với cây mặc định: 1,27×).
- **P79**: riêng GSM8K, tỉ số đó nằm trong [0,95; 1,08] (lần trước 1,06×).
- **P80**: riêng MATH-500, tỉ số đó ≥ 1,30 (lần trước 1,46×).

Kiểm tra phụ, không tính vào sổ: EAGLE-3 mặc định trong phiên này lặp lại 2,59× so với naive trong ±5%; output của cả hai
cây EAGLE-3 khớp naive ở phần lớn câu (lệch chỉ do hòa FP16 như W2).

Hệ quả cho bài: nếu P78 đứng, câu "nhanh hơn EAGLE-3" giữ nguyên nhưng con số trong bài đổi sang tỉ số với cây tinh chỉnh.
Nếu tỉ số xuống dưới 1,05, bài chỉ nói method ngang EAGLE-3 trên T4 mà không cần huấn luyện, và nhấn mạnh MATH-500.

### Đăng ký trước P81 và ngưỡng cổng cho bộ xếp hạng mới (18/12/2026, trước khi thử biến thể nào)

Mục tiêu (W5(v)/5-trên-6): lấy ít nhất 1/3 dư địa giữa xếp hạng production và oracle xếp hạng (−21 đến −28% lượt Q, P69).
Replay CPU trên log GPU sẵn có (`redo_lib6.replay`, cây 32 nút, 3 bộ: Qwen toán `placement/fuse_only`, Llama toán và
Qwen code `fixed2_stop`). Kiểm harness trước: production Qwen toán phải ra đúng 22.636 lượt Q, bộ chấm bucket 21.796.

- **Chia dev / giữ lại:** câu 0–99 (theo thứ tự chạy) là dev, câu 100–199 là giữ lại. Mọi biến thể được thử và chọn chỉ
  trên dev. Bộ xếp hạng học trực tuyến từ câu 0 như production, nhưng số lượt Q so sánh chỉ đếm trên câu 100–199.
  Biến thể tốt nhất trên dev (tổng tiết kiệm trên 3 bộ) chạy **một lần** trên phần giữ lại.
- **Cổng lên GPU (G):** trên phần giữ lại, biến thể chọn giảm lượt Q so với production ≥ 7,0% ở cả 3 bộ, hơn bộ chấm bucket
  ≥ 3 điểm ở cả 3 bộ, và chi phí CPU trong replay ≤ 1,0 ms mỗi lượt Q. Không qua cổng thì không chạy GPU; ghi kết quả âm.
- **P81 (dự đoán):** tiết kiệm của biến thể chọn trên phần giữ lại nằm trong [4%; 8%] ở cả 3 bộ (tức là cổng nhiều khả năng
  không qua hoặc qua sát ngưỡng). Hỏng nếu một bộ ra ngoài khoảng.

### Kết quả P81 và cổng bộ xếp hạng (18/12/2026, replay CPU, `experiments/ranker2/`)

Harness lặp lại đúng: production Qwen toán 22.636 lượt Q, bucket 21.796. Đã thử trên dev (câu 0–99, so với production):

| Biến thể | Qwen toán | Llama toán | Qwen code |
|---|---|---|---|
| Bucket (production calibrated) | −2,94% | −1,99% | −2,50% |
| Bucket, làm trơn 4 / 16 | −2,70 / −3,11% | −1,66 / −2,09% | −2,46 / −2,64% |
| Bucket + ô token | −3,03% | −2,09% | −3,26% |
| Nguồn nháp Q (production, prior 1) | +0,09% | −0,43% | −1,24% |
| Bucket + nguồn nháp Q, prior 2 / 1 / 0,5 / **0,25** | −1,79 / −2,78 / −3,70 / **−4,07%** | −1,33 / −2,02 / −2,62 / **−3,17%** | −3,58 / −4,14 / −4,43 / **−5,14%** |
| Chỉ phần nháp Q bị P loại, prior 1 | −2,79% | −1,42% | −3,08% |

Nguồn nháp Q: chỉ mục mọi token Q đã nháp ở các vòng trước (cả phần P loại), giữ qua các câu, có bit nguồn riêng trong ô
bucket. Không đổi output (Mệnh đề 1: chỉ đổi số lượt Q). Chọn trên dev: bucket + nguồn nháp Q, prior 0,25.

**Phần giữ lại (câu 100–199), đọc một lần:**

| Bộ | Production (lượt Q) | Bucket | Biến thể chọn | Hơn bucket | ms/lượt Q (production) |
|---|---|---|---|---|---|
| Qwen toán | 11.258 | −4,49% | −6,24% | 1,75 điểm | 0,818 (0,452) |
| Llama toán | 8.109 | −3,43% | −4,88% | 1,46 điểm | 0,942 (0,492) |
| Qwen code | 7.833 | −4,10% | −6,78% | 2,68 điểm | 0,961 (0,527) |

- **Cổng G không qua:** cần ≥ 7% ở cả 3 bộ và hơn bucket ≥ 3 điểm; đạt 4,9–6,8% và 1,5–2,7 điểm (chi phí CPU ≤ 1,0 ms thì qua).
  Không chạy GPU. Ước theo quy tắc chi phí, phần thêm so với bucket chỉ khoảng 1% tốc độ sau khi trừ chi phí CPU.
- **P81 đứng** (cả 3 bộ trong [4%; 8%]).
- Ghi chú trung thực: (1) lần chạy dev đầu tiên in luôn tổng phần giữ lại của 5 biến thể prior 1 trước khi sửa script; việc
  chọn chỉ dùng số dev. (2) Prior tốt nhất nằm ở mép lưới (0,25); prior nhỏ hơn có thể nhỉnh hơn một chút, nhưng xu hướng
  từ 0,5 xuống 0,25 chỉ thêm 0,5–0,7 điểm, không đủ khoảng cách tới cổng.
- Cách đọc cho bài: dư địa 21–28% của oracle là trần thông tin hoàn hảo về đường đi của Q; các tín hiệu rẻ từ truy xuất và từ
  chính nháp cũ của Q chỉ lấy được khoảng 1/4 dư địa. Bài giữ bộ xếp hạng bucket như hiện tại và nêu đây là giới hạn đã đo.

Tổng sổ: 55/70 đứng. Còn P76–P80 (EAGLE-3 tinh chỉnh, đang chạy), P43–P47 và P55–P57 (GB10).

### Kết quả P76–P80: EAGLE-3 với cây tinh chỉnh cho T4 (18/12/2026, Kaggle T4 ×2, commit 75b9398, 200/200 câu)

Quét 7 cây trên 40 câu (ms/token): T16-D4-K6 25,28; T48-D6-K10 25,77; T40-D6-K8 25,79; T32-D6-K8 25,92; T60-D7-K10 (mặc
định) 26,23; T24-D5-K8 26,31; T32-D8-K6 26,82. Cây được chọn: **16 nút, sâu 4, top-k 6**.

Trên 160 câu giữ lại (CI 95%, bootstrap ghép cặp):

| | EAGLE-3 mặc định | EAGLE-3 tinh chỉnh |
|---|---|---|
| Tốc độ so với naive | 2,609× [2,511; 2,704] | 2,687× [2,611; 2,763] |
| Token mỗi vòng | 5,31 | 4,11 |
| Tỉ phần thời gian verify | 70,1% | 76,6% |
| Method / EAGLE-3, chung | 1,260× [1,210; 1,315] | **1,223× [1,183; 1,267]** |
| Method / EAGLE-3, GSM8K (80 câu) | 1,046× | **1,047× [1,025; 1,068]** |
| Method / EAGLE-3, MATH-500 (80 câu) | 1,447× | **1,377× [1,318; 1,438]** |
| Output khớp naive | 102/160 | 110/160 |

Tinh chỉnh / mặc định: 1,030× [1,018; 1,042] (GSM8K 0,999×, MATH-500 1,051×).

- **P76 đứng** (1,030×, trong [1,03; 1,12], CI dưới > 1). Sát mép dưới: cây tinh chỉnh chỉ nhanh hơn 3%.
- **P77 đứng** (T = 16 ≤ 40).
- **P78 đứng** (1,223× trong [1,10; 1,25]).
- **P79 đứng** (GSM8K 1,047× trong [0,95; 1,08]).
- **P80 đứng** (MATH-500 1,377× ≥ 1,30).
- Kiểm tra phụ: EAGLE-3 mặc định 2,609× so với 2,59× lần trước (lệch 0,7%, trong ±5%). Output EAGLE-3 khớp naive chỉ
  102–110/160 câu, thấp hơn các arm của mình (172–188/200); chưa phân tích nguyên nhân, không tính vào sổ.

Cách đọc cho bài: W5(iii) đã sửa. Trên T4, method nhanh hơn EAGLE-3 với cây tốt nhất của nó 1,22× chung; trên GSM8K hai
bên gần ngang (1,05×), trên MATH-500 method hơn rõ (1,38×). Câu trong bài: "1,22× so với EAGLE-3 đã tinh chỉnh cây cho
cùng GPU, không cần huấn luyện head".

Tổng sổ: 60/70 đứng. Còn P43–P47 và P55–P57 (GB10).

### Đăng ký trước P82–P86: Spec-Bench MT-Bench ở cap 512 và audit FP32 (19/12/2026, trước khi chạy)

Lý do: lần chạy Spec-Bench 19/12 (cap 256) có AR chạm cap ở 103/160 lượt MT, vượt mốc 25% của giao thức; 33 ca lệch
output của A11 (101 ca duy nhất trên mọi arm) mới chỉ có audit FP16. Kết quả lần cap 256: A11/AR 1,79×, A11/TR 1,21×,
index prompt −8,1% ms/token trên MT.

Thiết kế (`specbench/`, stage riêng trong `kaggle/cell_specbench_cap512.py`):
- MT-Bench 80 hội thoại × 2 lượt, cùng bundle và cùng cặp Qwen 1.5B→7B như 19/12, **cap 512**. Phản hồi lượt 1 dùng cho
  lượt 2 được sinh lại bằng AR ở cap 512 (lịch sử đầy đủ hơn), cố định cho mọi arm.
- 6 arm: AR, TR, PLD, SD, A11, A01 (bỏ F11, A10). Lịch Williams 6 arm (`schedule_cap512.csv`), mỗi arm đứng mỗi vị trí
  13–14 lần mỗi lượt. Không pilot, không kiểm chéo F01. Tóm tắt không chạy lại (23,8% chạm cap, dưới mốc 25%).
- CI 95%: bootstrap theo hội thoại (giữ hai lượt cùng nhau), 10.000 lần, seed 8127.
- Audit FP32: tính lại P ở FP32 tại 101 chỗ lệch đầu tiên duy nhất của lần cap 256 (`experiments/specbench/fp32_cases.json`),
  bằng `scripts/divergence_fp32.py`.

Dự đoán:
- **P82**: A11 so với AR ở cap 512 nằm trong [1,55; 1,95], CI dưới > 1,40.
- **P83**: A11 so với Token Recycling ≥ 1,10×, CI dưới > 1,00.
- **P84**: bật index prompt (A11 so với A01) giảm ms/token trong [4%; 12%].
- **P85**: AR chạm cap 512 ở ≤ 35% lượt MT (56/160).
- **P86**: ở ≥ 95% trong 101 ca, argmax FP32 là token của AR hoặc của arm và |chênh logit FP32| ≤ 0,06; FP32 chọn token
  của AR ở 50–75% số ca.

Kiểm tra phụ, không tính vào sổ: AR lượt 1 ở cap 512 trùng 256 token đầu với lần cap 256 ở ≥ 75/80 câu.

Tổng sổ trước lần chạy này: 60/70 đứng; P82–P86 đang chờ.

### Kết quả P82–P85 (19/12/2026, Kaggle T4×2, `experiments/specbench/cap512/`)

Phần 6 arm chạy đủ 160/160 hàng MT (protocol `specbench-two-v1-cap512`). Bước audit FP32 bị hết bộ nhớ GPU 0 (lm_head
offload 2 GiB chuyển lên GPU 0 khi đã đầy, cộng logits cả chuỗi tới 1.552 token); đã sửa ở `75f898e` (chỉ logits vị trí
cuối, GPU 0 tối đa 10 GiB) và chạy lại riêng bằng `kaggle/cell_specbench_fp32.py`. P86 còn chờ.

| | Kết quả cap 512 | Dự đoán | |
|---|---|---|---|
| P82: A11/AR | 1,932× [1,827; 2,045] | [1,55; 1,95], CI dưới > 1,40 | đứng (sát mép trên) |
| P83: A11/TR | 1,277× [1,235; 1,322] | ≥ 1,10×, CI dưới > 1,00 | đứng |
| P84: index prompt, ms/token | −7,91% [−6,02; −9,97] | 4–12% | đứng |
| P85: AR chạm cap | 56/160 (35,0%) | ≤ 56/160 | đứng (đúng bằng mốc) |

Thêm (không tính vào sổ): A11/PLD 1,530×, A11/SD 1,486×, A11/A01 1,086×; index prompt giảm lượt Q 12,4% [9,4; 15,6].
ms/token: AR 63,97, TR 42,29, PLD 50,68, SD 49,21, A01 35,97, A11 33,12. Output trùng AR: A11 123/160 (cap 256: 140/160),
TR 118, PLD 123, SD 125, A01 124. Kiểm tra phụ: AR lượt 1 trùng 256 token đầu với lần cap 256 ở 80/80 câu.

Tổng sổ: 64/74 đứng; P86 và P43–P47, P55–P57 (GB10) đang chờ.

### Kết quả P86 (20/12/2026, Kaggle T4×2, `experiments/specbench/cap512/specbench_fp32*.json*`)

Audit FP32 chạy lại sau khi sửa OOM (`75f898e`), đủ 101/101 ca.

| | Kết quả | Dự đoán | |
|---|---|---|---|
| P86a: argmax FP32 là token của AR hoặc của arm và \|chênh\| ≤ 0,06 | 100/101 (99,0%) | ≥ 95% | đứng |
| P86b: FP32 chọn token của AR | 62/101 (61,4%) | 50–75% | đứng |

\|chênh logit FP32\| giữa hai token: trung vị 0,010, lớn nhất 0,029 (cả 101 ca ≤ 0,06). Ca duy nhất không đạt: `specbench:255_1`
vị trí 204 (gặp ở A01 và SD), argmax FP32 là một token thứ ba, chênh giữa hai token chỉ −0,008 (ba token gần hoà). Riêng 33
ca của A11: 19 chọn token AR, 14 chọn token A11, \|chênh\| lớn nhất 0,029. Kết luận: mọi chỗ lệch output trên Spec-Bench là
near-tie của số học FP16, không phải lỗi thuật toán; FP32 không đứng hẳn về phía AR.

Tổng sổ: 65/75 đứng; còn P43–P47, P55–P57 (GB10).

### Dự báo GB10 đã khoá trước E2E (20/12/2026)

Pha hiệu chỉnh chạy trên NVIDIA GB10 (máy của người chạy, chế độ không Docker; torch 2.9.1+cu130, Python 3.12.16, code
`c514940`), 20 câu đầu mỗi bộ, cả bốn stage xong. Dự báo `experiments/gb10/calib/gb10_forecast.json`, sha256
`ddb9b74ef5c144555be80381aee9a577a01dd7e4da38b996c8574f349e6ff6dc`, commit này có trước mọi lượt E2E.

- P45: s_GB10 hiệu chỉnh 0,548, r_T4 0,114, dự báo lợi bộ nhớ 1,066×.
- P46 (tốc độ so với target, dự báo cho câu 21–200): fixed2_rank+mem_all 5,05×, fixed2_stop+mem_all 4,98×, fixed2_stop
  4,67×, ouro4_hist 3,12×, chain_store+mem_frozen 3,08×, token_recycling 2,91×, hf_assisted 2,63×, suffix_decoding 2,03×,
  hf_pld 1,77×, rest 1,45×. Target AR trên GB10 77,1 ms/token (T4: 63,2).
- P56: method 4,17×, EAGLE-3 3,04×, R 1,374 (khoảng của P57: [1,10; 1,40]).
- Ghi chú: lượt hiệu chỉnh chạy bằng gói chưa có `monitor.csv` nên không biết máy có bị chia GPU hay không; pha E2E chạy
  bằng gói có monitor. Tải model nhiều lần bị timeout/SSL ở CDN của Hugging Face, chỉ làm chậm, không ảnh hưởng đo.

### Kết quả GB10 P43–P47, P55–P57 (22/12/2026, `experiments/gb10/`, chấm bằng `scripts/gb10_score.py`)

E2E chạy bằng code `5db5d0c` trên cùng máy GB10, đủ 200 câu mỗi stage (table_qwen tiếp tục sau 4 lần bị ngắt; mỗi lần tiếp
tục từ câu đã xong). Máy dùng chung: tiến trình GPU khác xuất hiện ở 2/628 mẫu (0,3%) của table_qwen, 0% ở eagle_ref, eagle3,
eagle_tune, dưới ngưỡng 10% nên các dự đoán thời gian đều chấm được. P45, P46, P56 chấm trên câu 21–200 so với dự báo đã
khoá (`ddb9b74e`); khoảng tin cậy bootstrap ghép cặp theo câu.

| ID | Kết quả GB10 | Dự đoán | |
|---|---|---|---|
| P43: lượt Q, lượt verify mỗi token như T4 (≤ 3%) | chain_store+mem_frozen −0,10% / +0,03%, ouro4_hist +0,44% / +0,10%; nhưng ba arm có luật dừng theo chi phí: fixed2_stop +3,11% / −5,95%, fixed2_stop+mem_all +3,00% / −5,24%, fixed2_rank+mem_all +3,33% / −5,31% | mọi arm có drafter ≤ 3% | **hỏng** |
| P44: s của fixed2_stop | 0,529 (T4 0,603) | < 0,60 | đứng |
| P45: lợi bộ nhớ | 1,068× [1,059; 1,079]; dự báo 1,066×, sai −0,2 điểm | sai ≤ 2 điểm, ≥ 1,03× | đứng |
| P46: tốc độ mọi arm so với target | sai lớn nhất +5,4% (hf_assisted); method 5,02× so với dự báo 4,98× (−0,6%) | ≤ 10% | đứng |
| P47: method so với chain_store+mem_frozen | 1,650× [1,613; 1,684] | CI dưới ≥ 1,30× | đứng |
| P55: token mỗi vòng EAGLE-3 | 5,326 (T4 5,316, +0,2%); forward head mỗi vòng 1,0269 (T4 1,0268) | ≤ 3% | đứng |
| P56: dự báo so với E2E | method 4,29× (dự báo 4,17×, −2,7%), EAGLE-3 3,07× (3,04×, −1,1%), R 1,398 (1,374, −1,7%) | mỗi cái ≤ 8% | đứng |
| P57: R = method/EAGLE-3 | 1,398 [1,346; 1,456] | CI trong [1,10; 1,40] | **hỏng** (phía trên) |

Đọc kết quả:
- P43 hỏng vì giả định sai, không phải lỗi chạy: luật dừng `stop="cost"` (`frontier_e2e_core.Handoff`) so sánh lợi của thêm
  một gói Q với chi phí đo trực tuyến (ms mỗi gói Q, token mỗi ms). Trên GB10 gói Q rẻ hơn so với cả vòng, nên luật cho nháp
  dài hơn: nhiều lượt Q hơn khoảng 3%, ít lượt verify hơn 5–6%. Các arm không đo thời gian (chuỗi, ouro4, REST, SuffixDecoding,
  Token Recycling) giữ số lượt trong 0,6%. Khi ghi P43 đã bỏ sót rằng luật dừng của method thích nghi theo phần cứng. Cùng
  hướng lệch thấy ở table_llama và table_code. Dự báo P46 vẫn đứng cho các arm này (sai ≤ 0,6%) vì luật dừng chỉ đổi số lượt
  theo hướng giữ thời gian tối ưu.
- P57 hỏng ở phía trên: khoảng cách với EAGLE-3 trên GB10 lớn hơn dự đoán (R 1,40 so với ước lượng điểm 1,23 và T4 1,27).
  P56 đứng nên mô hình chi phí giải thích được: lượt drafter rẻ đi so với bước AR làm R tăng, đúng hệ quả thứ hai đã ghi.
  Vẫn tính là hỏng trong sổ (tiêu chí hai phía). Tách ra để đọc: phần một chiều "method vẫn hơn EAGLE-3" (R > 1,10) đứng,
  CI dưới 1,346; phần độ lớn (R ≤ 1,40) hỏng.
- Phụ (không tính sổ): EAGLE-3 + nhánh bộ nhớ đổi dấu giữa hai máy: 1,018× [1,009; 1,029] trên GB10 so với 0,980× trên
  T4 (review 21/12 nêu); nơi đặt bộ nhớ nên gắn với chi phí phần cứng. EAGLE-3 cây tinh chỉnh T16-D4-K6 nhanh hơn mặc định 1,038× [1,028; 1,049]; method so với EAGLE-3 tinh
  chỉnh 1,338× [1,297; 1,378] trên 200 câu (T4: 1,223×). EAGLE-3 + nhánh bộ nhớ: 1,018× [1,009; 1,029] so với EAGLE-3.
- Phụ (extra, chỉ báo cáo): table_llama method 4,27× so với target (T4 3,29×), Token Recycling 2,34×; table_code method
  4,93× (T4 2,95×), Token Recycling 2,68×. Monitor: tiến trình GPU khác ở 0,2% mẫu.
- Output trùng target GB10: 185–193/200 ở các arm; target GB10 trùng target T4 ở 184/200 câu (khác phần cứng, FP16).

Tổng sổ: 71/83 đứng. Hết các dự đoán đang chờ.

### Quy trình GB10 cụ thể hoá trước khi chạy (19/12/2026; dự đoán P43–P47, P55–P57 giữ nguyên)

Mã: `gb10/` (Docker trên NGC PyTorch, driver theo stage, kiểm môi trường), `scripts/device_profile.py` (SWM_DEVICE=gb10:
một GPU, hai model cùng cuda:0, target không chia), `scripts/gb10_forecast.py`. Cùng model, FP16, eager, greedy, cùng câu
và cùng arm như T4. Khác T4: một GPU thay vì hai (không chuyển dữ liệu giữa GPU), torch của ảnh NGC (≥ 2.10) thay vì
2.9.0/2.6.0, accelerate 1.10.1 trong venv EAGLE. Chính sai khác phần cứng/runtime này là thứ P43 và P55 kiểm.

1. **"Microbenchmark" = lượt hiệu chỉnh**, chạy trước mọi lượt E2E: 20 câu đầu của đúng kế hoạch câu, đúng đường code,
   cho `table_qwen` (11 arm), `eagle_ref` (3 arm) và EAGLE-3 (naive / mặc định / + bộ nhớ). Từ đó lấy chi phí mỗi lượt trên
   GB10 (ms mỗi forward Q, ms mỗi lượt verify, ms khác mỗi token; với REST, SuffixDecoding, Token Recycling phần tra cứu
   tính theo vòng verify), và sáu thời gian cho P56. Số lượt mỗi token lấy từ phiên T4 tương ứng
   (`experiments/gb10/t4_reference/`). Kiểm cách dự báo trên chính dữ liệu T4 (hiệu chỉnh 20 câu, dự báo 180 câu còn lại):
   sai số tốc độ −3,3% đến +4,5% ở 11 arm, P45 1,076× so với 1,080× đo, P56 R = 1,30 so với 1,27 đo.
2. Dự báo (`gb10_forecast.json`) được commit vào repo **trước** lượt E2E. Chấm P45, P46, P56 trên 180 câu không dùng hiệu
   chỉnh (câu 21–200); báo cáo thêm trên đủ 200 câu.
3. Phiên T4 so sánh: P43, P44, P46, P47 dùng `table_qwen` T4 (s của `fixed2_stop` T4 = 0,62 trong phiên này; ngưỡng P44 vẫn
   0,60); P47 so `fixed2_stop+mem_all` với `chain_store+mem_frozen` (T4: 1,86× trong phiên này; ngưỡng vẫn 1,30×). P55, P57
   dùng `eagle_ref` + `eagle3` T4 (5,32 token mỗi vòng; R = 1,27).
4. Arm phụ EAGLE-3 cây tinh chỉnh: chạy lại `eagle3_tune.py` (quét 7 cây trên 40 câu) trên GB10, chỉ báo cáo, không tính vào
   P55–P57 (thay cho cách chọn total_token trên 20 câu dev ghi trước đây).
5. Tuỳ chọn sau cùng: `table_llama`, `table_code` trên GB10 (chỉ báo cáo, không có dự đoán).

- Máy dùng chung (bổ sung 19/12, trước khi chạy): mỗi stage ghi `monitor.csv` 30 giây một mẫu. Nếu có tiến trình GPU
  khác trong > 10% số mẫu của một stage, các dự đoán dựa trên thời gian của stage đó (P44–P47, P56, P57) được ghi là
  không kiểm được và stage chạy lại khi GPU rảnh; P43 và P55 (số lượt mỗi token) vẫn chấm bình thường.

## Mở rộng 1: luật dừng chi phí cố định và replay không cần P: P87–P90 (ghi trước khi chạy, 22/12/2026)

**Động cơ.** P43 hỏng vì luật dừng `stop="cost"` dùng chi phí đo trực tuyến (ms mỗi gói Q, token mỗi ms), nên số lượt phụ
thuộc phần cứng, và Mệnh đề 1 (replay chính xác) chỉ áp dụng với horizon cố định. Arm mới `fixed2_fcost`: cùng luật, cùng
cây, nhưng hai số hạng chi phí giữ cố định ở giá trị tiên nghiệm T4 (`COST_PRIOR`: 33,3 ms mỗi gói Q, 0,0368 token mỗi ms);
trọng số hazard vẫn học từ phán quyết của P; ybar vẫn cập nhật theo số token mỗi gói. Không có thời gian thực nào đi vào
quyết định, nên cả quá trình giải mã là hàm của Q, bộ nhớ và văn bản output. Hệ quả: chạy lại cả phiên chỉ cần Q, mọi phép
verify được trả lời từ văn bản output (`frontier_e2e_core.oracle_verify`, `benchmark_full_eval.py --replay-of`). Kiểm trên
CPU với model nhỏ: replay khớp đúng số lượt Q, lượt P và bản nháp ở mọi câu, kể cả khi hazard và bộ nhớ mang qua các câu
(`tests/test_extension1.py`).

**Thiết kế (nhóm M5, một phiên Kaggle T4×2, Qwen 1.5B→7B, 200 câu Main, thứ tự Williams).** Suite `m5_qwen`: target_ar,
fixed2_stop, fixed2_stop+mem_all, fixed2_fcost, fixed2_fcost+mem_all. Sau đó stage `m5_replay` chạy lại phiên đó không cần
P cho bốn arm cây, với hai loại văn bản: `self` (output của chính arm trong phiên) và `target` (output của target_ar trong
phiên, tức điều người dùng có khi chỉ có output tự hồi quy). Mỗi arm bắt đầu với trạng thái dừng mới, như sau warm-up của
phiên; ngân hàng bộ nhớ học văn bản được replay.

| ID | Dự đoán | Tiêu chí hỏng |
|---|---|---|
| P87 | Replay `self` của fixed2_fcost và fixed2_fcost+mem_all: số lượt Q và lượt P bằng đúng phiên thật ở ≥ 198/200 câu mỗi arm; tổng lượt Q sai ≤ 0,1% | Dưới 198/200 ở một arm, hoặc tổng sai > 0,1% |
| P88 | Replay `target` của hai arm fixed2_fcost: tổng lượt Q và tổng lượt P mỗi arm sai ≤ 1% so với phiên thật; tỉ lệ bớt lượt Q nhờ bộ nhớ (r) tính từ replay sai ≤ 0,5 điểm so với r của phiên thật | Một tổng sai > 1%, hoặc r sai > 0,5 điểm |
| P89 | Đối chứng: replay `self` của hai arm thích nghi (fixed2_stop, fixed2_stop+mem_all) khớp đúng số lượt ở ≤ 20% số câu, vì thời gian đo khi không có P khác phiên thật | Khớp đúng > 20% số câu ở một arm |
| P90 | Trên T4, fixed2_fcost so với fixed2_stop: tỉ số tốc độ trong [0,97; 1,03]; lợi bộ nhớ của fixed2_fcost ≥ 1,03× (CI dưới > 1,00) và bằng 1/(1 − r·s) (r, s đo trong cùng phiên) sai ≤ 2 điểm | Tỉ số ngoài [0,97; 1,03], hoặc CI dưới ≤ 1,00, hoặc sai > 2 điểm |

Ghi chú: P87 không phải hiển nhiên trên GPU: nó cần Q cho đúng cùng giá trị số ở hai tiến trình khác nhau (phiên thật có P
trên cùng GPU, replay thì không) và cần mọi trạng thái mang qua câu (hazard, ybar, bộ nhớ) được tái tạo từ văn bản. Ngưỡng
198/200 chừa chỗ cho tối đa hai câu lệch do số học. P88 đo được mức sai khi chỉ có output của target: các câu mà output của
arm khác target (near-tie FP16, khoảng 3–8% số câu) làm hazard và bộ nhớ lệch dần ở các câu sau.

### Kết quả P90 (22/12/2026, Kaggle T4×2, `experiments/m5/full_eval_results_M5.zip`, code `bac5a1f`)

Phiên m5_qwen đủ 200 câu. Tốc độ, số lượt (mỗi token) và phần thời gian drafter s:

| Arm | ms/token | Q/token | verify/token | s | Trùng output target |
|---|---|---|---|---|---|
| target_ar | 62,53 | 0 | 1,000 | – | 200 |
| fixed2_stop | 22,94 | 0,384 | 0,104 | 0,596 | 183 |
| fixed2_stop+mem_all | 21,18 | 0,340 | 0,100 | 0,575 | 182 |
| fixed2_fcost | 23,06 | 0,400 | 0,096 | 0,617 | 182 |
| fixed2_fcost+mem_all | 21,43 | 0,359 | 0,092 | 0,600 | 181 |

- **P90 đứng.** fixed2_fcost so với fixed2_stop: 0,995 [0,990; 1,000] (chậm hơn 0,5%, trong [0,97; 1,03]). Lợi bộ nhớ của
  fixed2_fcost 1,076× [1,065; 1,087]; r = 0,103, s = 0,617 trong cùng phiên cho 1/(1 − r·s) = 1,068, sai −0,8 điểm.
- Giá tiên nghiệm T4 cho nháp dài hơn luật thích nghi (+4% lượt Q, −8% lượt verify), cùng hướng với GB10; thời gian gần như
  không đổi vì luật dừng nằm gần điểm tối ưu phẳng.


### Kết quả P87–P89 (22/12/2026, stage m5_replay, `experiments/m5/replay.json`)

Replay cả phiên m5 trên cùng loại GPU, không gọi P lần nào, mỗi arm bắt đầu với trạng thái dừng mới.

| Arm, văn bản | Câu khớp đúng số lượt | Tổng lượt Q (replay / thật) | Tổng lượt verify |
|---|---|---|---|
| fixed2_fcost, self | 200/200 | 19.148 / 19.148 | 4.580 / 4.580 |
| fixed2_fcost+mem_all, self | 200/200 | 17.172 / 17.172 | 4.412 / 4.412 |
| fixed2_fcost, target | 98/200 | 19.127 / 19.148 (−0,11%) | 4.584 / 4.580 (+0,09%) |
| fixed2_fcost+mem_all, target | 140/200 | 17.119 / 17.172 (−0,31%) | 4.419 / 4.412 (+0,16%) |
| fixed2_stop, self | 0/200 | 13.087 / 18.379 (−28,8%) | 13.031 / 4.987 (+161%) |
| fixed2_stop+mem_all, self | 0/200 | 11.859 / 16.265 (−27,1%) | 11.827 / 4.806 (+146%) |

- **P87 đứng:** replay từ output của chính arm khớp đúng số lượt Q và lượt P ở 200/200 câu cho cả hai arm chi phí cố định,
  tổng khớp tuyệt đối. Cả quá trình giải mã, kể cả hazard học qua câu và bộ nhớ, là hàm của Q và văn bản output.
- **P88 đứng:** replay từ output của target (điều người dùng có khi chỉ có output tự hồi quy): tổng lượt Q sai −0,11% và
  −0,31%, tổng lượt verify sai +0,09% và +0,16%; tỉ lệ bớt lượt Q nhờ bộ nhớ r = 10,50% so với 10,31% của phiên thật
  (+0,19 điểm). Khớp từng câu chỉ đến câu thứ 8 (câu đầu tiên arm lệch target vì near-tie), sau đó lệch nhỏ.
- **P89 đứng:** replay của hai arm thích nghi khớp 0/200 câu. Khi không có P, mỗi vòng xong rất nhanh nên tốc độ token mỗi
  ms đo được tăng vọt, luật dừng cắt nháp sớm: lượt Q giảm 27–29%, lượt verify tăng 146–161%. Thời gian thực chi phối số
  lượt của luật thích nghi; đóng băng chi phí là điều kiện để replay chính xác.

Tổng sổ: 75/87 đứng. Hết dự đoán đang chờ.

### Sửa phép so sánh bản nháp và một phân tích hậu nghiệm (23/12/2026, không phải dự đoán)

- **Lỗi đo `same_drafts`.** Trong `replay.json` của M5, cột `same_drafts` là False ở cả 1.600 bản ghi. Nguyên nhân là phép so
  sánh: bản nháp của replay là tuple trong bộ nhớ, bản nháp của phiên thật là list sau khi qua JSON, nên phép so luôn sai.
  Test CPU có bản nháp chắc chắn giống hệt cũng cho False. Sửa ở commit `c933c3c`: so dạng list, thêm `same_trees` (bản nháp,
  các nhánh và số gói Q của từng vòng), test kiểm cả hai. P87 vẫn đứng vì nó chấm số lượt Q và lượt P, không chấm cột này;
  claim "tái tạo đúng từng bản nháp" chờ lần replay lại (P92).
- **Phân tích hậu nghiệm trên M5 Qwen** (đề xuất trong review ngoài 22/12, tính lại bằng `scripts/m5_score.py`): replay từ
  output của target đoán đúng chiều thay đổi số lượt Q do bộ nhớ (fixed2_fcost+mem_all trừ fixed2_fcost) ở 192/200 câu
  (GSM8K 96/100, MATH-500 96/100); baseline luôn đoán "có lợi" đúng 177/200; bắt được 14/16 câu bộ nhớ làm hại; Pearson giữa
  thay đổi thật và thay đổi replay 0,979, sai tuyệt đối trung bình 1,06 lượt Q mỗi câu. Đây là phân tích sau khi đã thấy dữ
  liệu, chỉ ghi để đối chiếu; P94 đăng ký phép thử này trước trên hai thiết lập mới.
- Chi phí của luật chi phí cố định: chậm hơn luật thích nghi 0,5% khi không có kho (0,995 [0,990; 1,000]) và 1,2% khi có kho
  (0,988 [0,983; 0,993]).

## Mở rộng 1, tổng quát hoá: P91–P99 (ghi trước khi chạy, 23/12/2026)

**Thiết kế T4 (nhóm M6, Kaggle T4×2, 200 câu mỗi suite, thứ tự Williams như M5).**
- `m5_rereplay`: replay lại phiên M5 Qwen toán (`experiments/m5/full_eval_results_M5.zip`) bằng code đã sửa phép so sánh.
- `m5_code` + `m5_code_replay`: năm arm của M5 trên Qwen 1.5B→7B, code (HumanEval/MBPP như `table_code`), kho từ bundle
  `memory_corpus_code.zip`; rồi replay không cần P.
- `m5_llama` + `m5_llama_replay`: năm arm trên Llama 3.2-1B→3.1-8B, toán, kho từ bundle `memory_corpus_llama.zip`; rồi replay.

Luật chi phí cố định dùng **cùng** giá trị tiên nghiệm `COST_PRIOR` cho mọi cặp model, không chỉnh theo cặp. Trên T4, luật
thích nghi học được tích rate × q_ms ≈ 1,15 (Llama) và ≈ 1,49 (code) so với 1,22 của giá trị tiên nghiệm (từ `table_llama`,
`table_code`); như trên Qwen, chênh này đổi chỗ dừng nhưng điểm tối ưu phẳng.

**Thiết kế GB10 (pha `m5` của gói GB10).** Suite `m5_llama` trên GB10 (cùng câu, cùng arm, cùng bundle), rồi replay không cần
P trên chính GB10. So với phiên `m5_llama` trên T4 bằng `scripts/m5_score.py --hardware`.

Chấm bằng `scripts/m5_score.py` (mọi tỉ số là tổng ms chia tổng token, CI bootstrap theo câu, 10.000 lần, seed 0; lần chạy
lại trên dữ liệu M5 Qwen cho đúng các số đã báo ở P87–P90).

| ID | Dự đoán | Tiêu chí hỏng |
|---|---|---|
| P91 | Trên `m5_llama` và `m5_code` (T4), replay `self` của fixed2_fcost và fixed2_fcost+mem_all khớp đúng số lượt Q và lượt P ở ≥ 198/200 câu mỗi arm; tổng lượt Q sai ≤ 0,1% | Dưới 198/200 ở một arm của một thiết lập, hoặc tổng sai > 0,1% |
| P92 | Trên cả ba phiên T4 (Qwen toán replay lại, Llama, code), replay `self` của hai arm chi phí cố định cho bản nháp, các nhánh và số gói Q giống hệt phiên thật ở từng vòng (`same_trees`) ở ≥ 198/200 câu mỗi arm | Dưới 198/200 ở một arm của một phiên |
| P93 | Trên Llama và code, replay `target` của hai arm chi phí cố định: tổng lượt Q và tổng lượt P mỗi arm sai ≤ 1%; tỉ lệ bớt lượt Q nhờ bộ nhớ r từ replay sai ≤ 1 điểm so với r thật | Một tổng sai > 1%, hoặc r sai > 1 điểm, ở một thiết lập |
| P94 | Trên Llama và code, dấu của (lượt Q của fixed2_fcost+mem_all trừ lượt Q của fixed2_fcost) từng câu, tính từ replay `target`, trùng dấu thật ở ≥ 90% số câu, và cao hơn baseline luôn đoán lớp phổ biến nhất | Dưới 90%, hoặc không cao hơn baseline, ở một thiết lập |
| P95 | Đối chứng: trên Llama và code, replay `self` của hai arm thích nghi khớp đúng số lượt ở ≤ 20% số câu mỗi arm | Khớp > 20% ở một arm |
| P96 | Trên T4, ở cả Llama và code: tốc độ fixed2_fcost so với fixed2_stop và fixed2_fcost+mem_all so với fixed2_stop+mem_all đều trong [0,97; 1,03]; lợi bộ nhớ của fixed2_fcost ≥ 1,03× với cận dưới CI > 1,00 | Một tỉ số ngoài [0,97; 1,03], hoặc lợi < 1,03×, hoặc cận dưới ≤ 1,00 |
| P97 | `m5_llama` trên GB10 so với T4: với hai arm chi phí cố định, lượt Q mỗi token và lượt verify mỗi token đổi ≤ 1,0%; với fixed2_stop (thích nghi), lượt verify mỗi token đổi ≥ 2% | Arm chi phí cố định đổi > 1,0% ở một đại lượng, hoặc fixed2_stop đổi < 2% |
| P98 | Trên GB10, replay `self` của hai arm chi phí cố định khớp đúng số lượt và `same_trees` ở ≥ 198/200 câu mỗi arm | Dưới 198/200 ở một arm |
| P99 | Trên GB10: tốc độ fixed2_fcost so với fixed2_stop và fixed2_fcost+mem_all so với fixed2_stop+mem_all đều ≥ 0,95 (giá trị tiên nghiệm T4 không chỉnh cho GB10); lợi bộ nhớ của fixed2_fcost ≥ 1,02× với cận dưới CI > 1,00 | Một tỉ số < 0,95, hoặc lợi < 1,02×, hoặc cận dưới ≤ 1,00 |

Ghi chú. P97 là phép kiểm trực tiếp cho lời giải của P43: luật thích nghi đổi chỗ dừng theo phần cứng, luật chi phí cố định
thì không; phần còn lại của khác biệt giữa hai GPU chỉ là near-tie số học (các arm không dùng thời gian lệch ≤ 0,6% ở P43).
P99 nới hơn P96 vì giá trị tiên nghiệm được đặt trên T4 và chưa từng gặp chi phí của GB10.

### Kết quả P91–P96 (23/12/2026, Kaggle T4×2, code `1d547d6`, `experiments/m6/`)

Nhóm M6 chạy xong cả năm stage, mỗi suite 200/200 câu. Chấm bằng `scripts/m5_score.py` như đã đăng ký.

| | Qwen code | Llama toán | Qwen toán (replay lại M5) | |
|---|---|---|---|---|
| P91: replay `self`, khớp đúng số lượt (không kho / có kho) | 200 / 200 | 200 / 200 | 200 / 200 | đứng |
| P92: `same_trees`, giống từng bản nháp, nhánh, số gói Q | 200 / 200 | 200 / 200 | 200 / 200 | đứng |
| P93: replay `target`, sai tổng lượt Q | −0,01% / +0,31% | −0,79% / −0,51% | −0,11% / −0,31% | đứng |
| P93: sai tổng lượt P | +0,13% / +0,47% | −0,76% / −0,27% | +0,09% / +0,16% | |
| P93: r thật; r từ replay | 10,65%; 10,37% | 7,52%; 7,41% | 10,31%; 10,50% | |
| P94: đoán đúng chiều từng câu (baseline) | 187/200 = 93,5% (164) | **176/200 = 88,0%** (162) | 192 (177), hậu nghiệm | **hỏng ở Llama** |
| P95: arm thích nghi khớp đúng số lượt | 0 / 0 | 0 / 0 | 0 / 0 | đứng |
| P96: tốc độ chi phí cố định / thích nghi, không kho | 0,989 [0,984; 0,993] | 0,994 [0,987; 1,001] | 0,995 | đứng |
| P96: như trên, có kho | 0,986 [0,981; 0,992] | 0,999 [0,994; 1,005] | 0,988 | |
| P96: lợi bộ nhớ của fixed2_fcost | 1,076× [1,064; 1,087] | 1,053× [1,044; 1,063] | 1,076× | |

Kết quả: P91, P92, P93, P95, P96 đứng; P94 hỏng (Llama dưới ngưỡng 90%, code qua). Cột Qwen toán của P91, P93, P95, P96 chỉ để
đối chiếu, đã chấm ở M5.

**Vì sao P94 hỏng (hậu nghiệm, `experiments/m6/direction_posthoc.json`).** 14/24 câu đoán sai trên Llama có thay đổi thật chỉ 0 hoặc
1 lượt Q; số còn lại sai tới 15 lượt. Replay `self` khớp tuyệt đối, nên mọi sai số của replay `target` đến từ khác biệt văn bản: trên
Llama chỉ 164/200 câu có cả hai arm trùng output target (Qwen 176, code 180). Ngay ở 164 câu này tỉ lệ đúng là 147/164 = 89,6%,
vì trạng thái học qua câu (bộ nhớ, luật dừng) đã lệch từ các câu trước. Vẫn hơn baseline (McNemar p = 0,016; code p = 0,0001).

**Đoán từng câu không có giá trị sử dụng đáng kể (hậu nghiệm).** Bật/tắt kho theo dự đoán replay chỉ bớt 0,27% / 0,51% / 0,12% lượt Q
so với luôn bật (Qwen toán / code / Llama); biết trước đáp án cũng chỉ bớt 0,34% / 0,59% / 0,60%. Luôn bật kho là đủ.

**Khoảng tin cậy của P94 (hậu nghiệm, Wilson 95%).** Llama 176/200 = 88,0% [82,8; 91,8]; code 187/200 = 93,5% [89,2; 96,2]; Qwen toán
192/200 = 96,0% [92,3; 98,0]. Khoảng của Llama chứa 90%, nên chưa thể nói tỉ lệ thật dưới 90%; P94 vẫn chấm hỏng vì ngưỡng đã đăng ký
tính trên tỉ lệ quan sát.

Tổng sổ: 80/93 đứng. Còn P97–P99 (GB10).

## E3, cùng một nguồn đặt trong Q hay đưa cho P: P100–P105 (ghi trước khi chạy, 23/12/2026)

**Câu hỏi.** Khi P đã được dùng chính nguồn truy xuất đó, đặt nguồn trong Q có còn đáng không? Ý tưởng từ hai review ngoài 23/12.

**Thiết kế** (`scripts/e3_core.py`, `scripts/e3_placement.py`, chấm bằng `scripts/e3_score.py`, cell `kaggle/cell_e3.py`). Qwen2.5-1.5B → 7B,
T4×2, FP16, greedy, trần 256 token. Mọi arm nháp bằng cây W32 đủ nguồn nền và luật dừng theo chi phí, không có nút hedge, và gửi P
nháp chính cộng tối đa B nút phụ lấy từ truy xuất. Chỉ bật/tắt **nguồn đang xét**; kho nền, lịch sử, hậu tố bị loại luôn bật ở cả hai phía.

| Arm | Nguồn đang xét trong Q | Nguồn đang xét ở P | Ghi chú |
|---|---|---|---|
| AR | – | – | P một mình |
| 00 / 10 / 01 / 11 | không / có / không / có | không / không / có / có | |
| S01 / S11 | không / có | có | được bỏ qua Q: khi đoạn vừa viết khớp một đoạn cũ và token kỳ vọng mỗi ms của việc chép ≥ κ × tốc độ của vòng có Q thì gửi thẳng đoạn chép cho P. Kiểu DraftBridge, tự cài, không phải code của tác giả |
| M | có | không | method hiện tại `fixed2_stop` (có hai nút hedge) |

- **Hai bộ.** Toán: nguồn đang xét là kho 3.000 output, 100 câu (câu 21–120 của tập Main). Tóm tắt: nguồn đang xét là index của prompt,
  60 câu Spec-Bench. Đây là can thiệp mới trên các câu đã dùng ở thí nghiệm trước, không phải tập câu mới.
- **Chọn tham số trên 20 câu dev riêng mỗi bộ**, theo ms/token thấp nhất và nghiêng về phía baseline: B ∈ {4, 8, 16} chọn trên arm 01, κ ∈ {0,7; 1; 1,4}
  chọn trên arm S01; mọi arm khác dùng cùng B và κ. B = 0 chỉ chạy trên dev để báo cáo.
- Kho đóng băng, không học output câu trước. Luật dừng và thống kê chép của mỗi arm giữ qua câu, đặt lại trước tập đánh giá. Thứ tự arm Williams.
- Tỉ số là ms/token (tổng thời gian chia tổng token, gồm prefill). Bootstrap ghép cặp theo câu, 10.000 lần; hai phép chính (P100, P103) dùng CI 97,5%
  mỗi bộ vì có hai bộ, còn lại 95%.

| # | Dự đoán (cả hai bộ, trừ khi ghi khác) | Hỏng nếu |
|---|---|---|
| P100 | **Chính.** Khi P đã có nguồn, thêm nguồn vào Q vẫn nhanh hơn: T(01)/T(11) ≥ 1,03 và cận dưới CI 97,5% > 1,00 | Một bộ < 1,03 hoặc cận dưới ≤ 1,00 |
| P101 | Phần lợi ở Q giữ được ít nhất một nửa khi P có nguồn: T(01)/T(11) − 1 ≥ 0,5 × (T(00)/T(10) − 1) | Dưới một nửa ở một bộ |
| P102 | Đặt nguồn trong Q lợi hơn đưa cho P: T(01)/T(10) có cận dưới CI 95% > 1,00 | Cận dưới ≤ 1,00 ở một bộ |
| P103 | **Chính.** Kể cả khi được bỏ qua Q, nguồn trong Q vẫn đáng: T(S01)/T(S11) ≥ 1,03 và cận dưới CI 97,5% > 1,00 | Một bộ < 1,03 hoặc cận dưới ≤ 1,00 |
| P104 | Method hiện tại nhanh hơn baseline mạnh S01: T(S01)/T(M) > 1,00 ở cả hai bộ, và cận dưới CI 95% > 1,00 trên toán | Tỉ số ≤ 1,00 ở một bộ, hoặc cận dưới ≤ 1,00 trên toán |
| P105 | Output giữ greedy tới near-tie: mỗi arm lệch AR ở ≤ 25% số câu, và mọi chỗ lệch đầu tiên có chênh logit ≤ 0,125 | Vượt một ngưỡng |

**Căn cứ (chỉ từ câu dev).** Trên tóm tắt, một đoạn chép khớp 3–8 token với prompt hoặc output trước đó được P nhận trung bình 1,7–2,2 token, một lượt P
khoảng 78 ms, nên chép cho khoảng 24–29 ms/token so với 41–50 ms/token của cả arm có Q: bỏ qua Q có thể có lợi ở khoảng 28% số vị trí. Trên toán chỉ khớp dài (≥ 9 token) mới lợi.
Vì vậy P104 trên tóm tắt là dự đoán ít chắc nhất; nếu hỏng, claim phải thu hẹp thành “đặt trong Q đáng khi Q vẫn chạy”.

**Đọc kết quả.** P100 và P103 đứng: đặt nguồn trong Q có giá trị cộng thêm trên cả baseline P mạnh. P100 đứng, P103 hỏng: giá trị ở Q bị cơ chế bỏ qua
Q thay thế. P100 hỏng: nêu thành giới hạn chính của bài. T(11)/T(S11) và T(S01)/T(11) báo kèm, không đặt ngưỡng.

### Kết quả E3 (Kaggle T4×2, code `20eb4f8`, chấm 23/12/2026)

Phiên chạy trọn: 100/100 câu toán, 60/60 câu tóm tắt. Chọn trên dev: B = 8 ở cả hai bộ; κ = 1,4 (toán) và 0,7 (tóm tắt), hai đầu mút của lưới
nhưng ba giá trị chỉ chênh nhau ≤ 1,2%.

| ms/token | AR | 00 | 10 | 01 | 11 | S01 | S11 | M |
|---|---|---|---|---|---|---|---|---|
| Toán | 62,44 | 23,79 | 21,26 | 23,02 | 20,83 | 22,85 | 20,76 | 20,73 |
| Tóm tắt | 66,98 | 53,39 | 44,48 | 49,74 | 43,39 | 48,91 | 43,10 | 37,60 |

| Dự đoán | Toán | Tóm tắt | Kết luận |
|---|---|---|---|
| P100: T(01)/T(11), CI 97,5% | 1,105 [1,086; 1,125] | 1,146 [1,123; 1,173] | đứng |
| P101: phần lợi ở Q còn giữ khi P có nguồn (ngưỡng 50%) | 88% | 73% | đứng |
| P102: T(01)/T(10), CI 95% | 1,083 [1,069; 1,098] | 1,118 [1,098; 1,141] | đứng |
| P103: T(S01)/T(S11), CI 97,5% | 1,100 [1,083; 1,118] | 1,135 [1,116; 1,155] | đứng |
| P104: T(S01)/T(M), CI 95% | 1,102 [1,086; 1,120] | 1,301 [1,281; 1,322] | đứng |
| P105: arm lệch AR nhiều nhất; chênh logit lớn nhất | 11/100; 0,031 | 12/60; 0,031 | đứng |

**Kiểm hậu nghiệm** (`scripts/e3_posthoc.py`, `experiments/e3/e3_posthoc.json`).
- *Baseline bỏ qua Q có yếu không?* S01 chỉ lấy 2,0% (toán) và 6,5% (tóm tắt) số token từ vòng bỏ qua Q. Ước lượng trên log: hạ ngưỡng để bỏ qua nhiều hơn làm
  chậm đi trên toán (−0,9% tới −17%) và không đổi trên tóm tắt (≤ 0,1%). Biết trước P nhận bao nhiêu token cũng chỉ thêm 0,2% trên tóm tắt, vì ở
  đầu vòng chỉ 9% số vòng có gì để chép; trên toán thêm tối đa 10%, bằng cỡ lợi của việc đặt nguồn trong Q nhưng không luật nào đạt được.
- *P104 lẫn hai nút hedge.* M có hedge, các arm khác không. Trên tóm tắt 1,301 = 1,127 (S01/11, vị trí đặt nguồn) × 1,154 (11/M, phần còn lại, chủ yếu là
  hedge). Không dùng 1,30× làm lợi của vị trí đặt bộ nhớ. Trên toán 11/M = 1,005 [0,993; 1,018].
- Trên các câu mà mọi arm cùng output với AR (86 câu toán, 37 câu tóm tắt): T(01)/T(11) = 1,113 và 1,157.
- 11 nhanh hơn 01 ở 93/100 và 60/60 câu.

**Giới hạn.** Một cặp model, một loại máy, các câu đã dùng trước đó; S01 là bản tự cài kiểu DraftBridge; chưa có arm S01 kèm hedge.

Tổng sổ: 86/99 đứng. Còn P97–P99 (GB10).

## MimirDraft, phiên 1: tốc độ và nguồn nhiễu (P106–P110, P115, P116; ghi trước khi chạy, 24/12/2026)

MimirDraft (trước gọi là ReCALL) thay cách chọn cây truy xuất trong mỗi lượt Q: một softmax trên bốn nguồn nhớ (yêu cầu hiện tại; kho + output cũ; phần nháp bị loại;
mọi bản nháp cũ), khóa 1–8 token, học một bước AdaGrad sau mỗi lượt từ chính token greedy của Q. Phương pháp theo "Kịch bản thí nghiệm MimirDraft" (Quan La, 24/12/2026);
bản cài ở `scripts/mimir_tree.hpp`, chỗ mô tả chưa rõ ghi ở `experiments/recall_2026_12_24/PROTOCOL.vi.md`. Các ID P111–P114 dành cho phiên sau, ghi vào sổ trước khi chạy phiên đó.

**Thiết lập** (`scripts/mimir_session.py`). Qwen2.5 1.5B → 7B, FP16, greedy, batch 1, tối đa 256 token, 200 câu toán của tập Main (100 MATH-500, 100 GSM8K), Kaggle T4×2, kho 3.016 văn bản.

- **Test 1, 10 arm, có luật dừng và hedge:** target; cố định 32; cố định 64 (trọng số kho 0,75; 0,25; 0,1); bảng đếm 64 kèm nguồn nháp cũ trọng số 0,25; MimirDraft 32; 64;
  64 không học; 64 học sẵn trên 100 câu dev rồi khóa (`configs/mimir_dev_weights.json`).
- **Test 2, 8 arm, W32, nháp luôn đủ 16 token, không hedge:** cố định và MimirDraft với 0/1/4 nguồn nhiễu; cố định chia đều 0,75 cho kho và 4 nguồn nhiễu; bảng đếm với 4 nguồn nhiễu.
- **Mọi arm cây chạy cùng một engine C++**, kể cả trọng số cố định. Nếu để arm cố định chạy bản Python cũ (khoảng 0,45 ms mỗi lượt) thì MimirDraft được cộng khoảng 1% chỉ nhờ ngôn ngữ.
  Engine này dựng đúng cây của bản Python (`tests/test_mimir.py`) và cho đúng số lượt của replay trên cả 200 câu. Vì vậy ms của arm cố định thấp hơn các phiên cũ một chút.
- Thứ tự arm Williams. Đo giờ gồm prefill, dựng cây, học, cập nhật bộ nhớ và thêm output vào kho.
- Tỉ số là ms/token (tổng thời gian chia tổng token); bootstrap ghép cặp theo câu, phân tầng theo bộ dữ liệu, 10.000 lần, CI 95% (`scripts/mimir_score.py`).

| # | Dự đoán | Hỏng nếu |
|---|---|---|
| P106 | **Chính.** MimirDraft 64 nhanh hơn cố định 32 (method hiện tại): cận dưới CI 95% > 1,02 | Cận dưới ≤ 1,02 |
| P107 | **Chính.** MimirDraft 64 nhanh hơn cố định 64: cận dưới CI 95% > 1,00 | Cận dưới ≤ 1,00 |
| P108 | MimirDraft 64 nhanh hơn bản không học: cận dưới CI 95% > 1,00 | Cận dưới ≤ 1,00 |
| P109 | Với 4 nguồn nhiễu, cố định tốn thêm ≥ 20% lượt Q mỗi token, MimirDraft tốn thêm ≤ 4% | Một trong hai không đạt |
| P110 | Mọi chỗ lệch đầu tiên (output so với target ở cả hai test, bản nháp so với cố định 0 nhiễu ở test 2) có chênh logit ≤ 0,125 | Một chỗ lớn hơn |
| P115 | MimirDraft 64 nhanh hơn cố định 64 với trọng số kho 0,25: cận dưới CI 95% > 1,00 | Cận dưới ≤ 1,00 |
| P116 | MimirDraft 64 nhanh hơn bảng đếm 64 kèm nguồn nháp cũ: cận dưới CI 95% > 1,00 | Cận dưới ≤ 1,00 |

**Dự báo điểm từ replay CPU** (có điều kiện, độ dài nháp lấy từ log cũ): so với cố định 32: 1,06×; cố định 64: 1,04×; cố định 64 (0,25), cố định 64 (0,1) và bảng đếm 64: 1,02×;
bản không học: 1,08×. Bản học sẵn rồi khóa: ngang nhau (replay chênh 0,1–0,6% số lượt). P115 và P116 là hai dự đoán ít chắc nhất, vì lợi dự báo gần bằng độ rộng CI.

**Đọc kết quả.** P106 hỏng: không đưa MimirDraft vào method. Chỉ P106 đứng: lợi chủ yếu do cây rộng hơn, bàn lại trước phiên 2. P106 và P107 đứng: chạy phiên 2. P116 hỏng: không claim
MimirDraft nhanh hơn một cách học đơn giản trên một miền; lý do dùng nó khi đó là chịu nguồn nhiễu và đổi miền. P110 hỏng: kiểm code trước khi dùng số liệu.

### Kết quả MimirDraft phiên 1 (24/12/2026, Kaggle T4×2, code `3c9abc4`, `experiments/mimir_session1/`)

Chạy trọn 200 + 200 câu trong 6,2 giờ, không dừng giữa chừng. Chấm lại từ dữ liệu thô ra đúng các số của bản chấm trên Kaggle.

| # | Đo được | Đứng? |
|---|---|---|
| P106 | MimirDraft 64 so với cố định 32: 1,080× [1,074; 1,087] | đứng |
| P107 | So với cố định 64: 1,049× [1,043; 1,054] | đứng |
| P108 | So với bản không học: 1,077× [1,069; 1,083] | đứng |
| P109 | 4 nguồn nhiễu: cố định +25,2% [24,4; 26,1] lượt Q, MimirDraft +1,7% [1,4; 2,1] | đứng |
| P110 | 160 chỗ lệch output (test 1), 152 lệch output và 182 lệch nháp (test 2): chênh logit lớn nhất 0,031 | đứng |
| P115 | So với cố định 64, trọng số kho 0,25: 1,029× [1,024; 1,034] | đứng |
| P116 | So với bảng đếm 64 kèm nguồn nháp cũ: 1,028× [1,022; 1,034] | đứng |

- So với target 3,213× [3,154; 3,271]; method hiện tại (cố định 32) cùng phiên là 21,12 ms/token, MimirDraft 64 là 19,55 ms/token.
- Trong 1,080×, nới cây 32 → 64 với trọng số cũ đã cho 1,030×. So với baseline mạnh nhất chọn được trên dev (cố định 64, trọng số kho 0,1) còn 1,026× [1,019; 1,032].
- So với trọng số học sẵn trên dev rồi khóa: 1,007× [1,003; 1,011]. Trên một miền, học trực tuyến gần như không thêm gì.
- Dự báo CPU thấp hơn số đo ở năm cặp với cây cố định và bảng đếm (1,06; 1,04; ba cặp 1,02×), và đúng ở cặp với bản không học (1,08×). Khả năng do độ dài nháp trong log cũ do cây cố định 32 quyết định.
- Ổn định: hai bộ dữ liệu, hai nửa phiên, và chỉ các câu cùng output đều cho cùng chiều ở mọi cặp trên. Riêng cặp với bản học sẵn, CI chạm 1 ở GSM8K và ở nửa đầu phiên. Ở test 2, chạy lại engine trên nháp của GPU ra đúng số lượt ở 200/200 câu của cả 8 arm. Ở test 1 cách kiểm này chỉ khớp 128–184/200 câu mỗi arm vì nút hedge chiếm 1–2 chỗ cuối của cây: kiểm lại ba arm (cố định 32, bảng đếm 64, MimirDraft 64), mọi lượt lệch (255, 78 và 91 lượt) đều có nhánh bị cắt ở 1–2 vị trí cuối, không lượt nào lệch vì lý do khác.
- 200 câu toán này đã dùng cho nhiều thí nghiệm trước. Cần tập câu mới (test 6) trước khi claim cho bài.

Tổng sổ: 93/106 đứng. Còn P97–P99 (GB10).

## MimirDraft phiên 2: code, Llama và đổi miền (P111, P117–P125, ghi 24/12/2026 trước khi chạy)

Phiên 1 đạt (P106, P107), nên chạy phiên 2 đúng theo kế hoạch. Phương pháp, tham số, trọng số dev và cách chấm giữ nguyên phiên 1. Các ID P112–P114 vẫn dành cho test 5, 6 và 4.

**Thiết lập** (`scripts/mimir_session2.py`, chấm bằng `scripts/mimir_score2.py`), FP16, greedy, batch 1, tối đa 256 token, Kaggle T4×2:

- **Test 1 trên code:** Qwen2.5 1.5B → 7B, 100 HumanEval + 100 MBPP, kho code 3.016 văn bản, 10 arm như phiên 1.
- **Test 1 trên Llama:** Llama 3.2 1B → 3.1 8B, 200 câu toán, kho toán của Llama 3.016 văn bản, 10 arm như phiên 1. Trọng số "học sẵn" và trọng số kho 0,1 vẫn là giá trị chọn trên 100 câu dev của Qwen toán.
- **Test 3, đổi miền:** Qwen, W64, nháp luôn đủ 16 token, không hedge. Thứ tự 1 của replay CPU: 50 toán, 50 code, 50 toán, 50 code. Kho toán và kho code là hai nguồn riêng, có từ đầu; output mới vào cả hai kho.
  Ba arm: cố định (0,75 mỗi kho), MimirDraft khóa trọng số sau 50 câu, MimirDraft học liên tục. Chấm trên câu 51–200.

| # | Dự đoán | Hỏng nếu |
|---|---|---|
| P117 | **Chính.** Code: MimirDraft 64 nhanh hơn cố định 32, cận dưới CI 95% > 1,02 | Cận dưới ≤ 1,02 |
| P118 | **Chính.** Code: MimirDraft 64 nhanh hơn cố định 64, cận dưới > 1,00 | Cận dưới ≤ 1,00 |
| P119 | **Chính.** Llama: MimirDraft 64 nhanh hơn cố định 32, cận dưới > 1,02 | Cận dưới ≤ 1,02 |
| P120 | **Chính.** Llama: MimirDraft 64 nhanh hơn cố định 64, cận dưới > 1,00 | Cận dưới ≤ 1,00 |
| P121 | Code: MimirDraft 64 nhanh hơn từng bản trong ba baseline mạnh (cố định 64 với trọng số kho 0,25 và 0,1; bảng đếm 64 kèm nguồn nháp cũ), cả ba cận dưới > 1,00 | Một cận dưới ≤ 1,00 |
| P122 | Llama: như P121 | Một cận dưới ≤ 1,00 |
| P123 | Code: học trực tuyến nhanh hơn trọng số học sẵn trên toán rồi khóa, cận dưới > 1,00 | Cận dưới ≤ 1,00 |
| P111 | Đổi miền: học liên tục cần ít lượt Q hơn bản khóa sau 50 câu, CI 95% không chứa 0 | CI chứa 0 hoặc ngược chiều |
| P125 | Đổi miền: học liên tục nhanh hơn bản khóa, cận dưới của tỉ số tốc độ > 1,00 | Cận dưới ≤ 1,00 |
| P124 | Mọi chỗ lệch đầu tiên (output so với target ở cả ba test, bản nháp giữa các arm ở test 3) có chênh logit ≤ 0,125 | Một chỗ lớn hơn |

**P111 không phải bằng chứng độc lập.** Replay CPU đã chạy đúng các câu và thứ tự này (bớt 12,84% lượt; điều kiện 8/10 thứ tự đã đạt 10/10). Trên GPU, P111 chỉ xác nhận bộ đếm; điều mới là tốc độ (P125).

**Dự báo điểm từ replay CPU** (test 1 là ước lượng có điều kiện; ở phiên 1 số đo cao hơn dự báo 0,5–2 điểm):

| MimirDraft 64 so với | Code | Llama |
|---|---|---|
| Cố định 32 | 1,06× | 1,05× |
| Cố định 64 | 1,05× | 1,04× |
| Cố định 64, trọng số kho 0,25 | 1,04× | 1,03× |
| Cố định 64, trọng số kho 0,1 | 1,04× | 1,02× |
| Bảng đếm 64 kèm nguồn nháp cũ | 1,03× | 1,03× |
| Không học | 1,08× | 1,07× |
| Học sẵn trên toán rồi khóa | 1,02× | 1,00× |

Đổi miền: học liên tục nhanh hơn bản khóa khoảng 1,09× (12,84% lượt, giá mỗi lượt lấy từ test 2 của phiên 1). Trên Llama không dự đoán học trực tuyến hơn học sẵn.

**Đọc kết quả.** P117–P120 đứng: lợi của phiên 1 không riêng cho một cặp model hay một miền. P118 hoặc P120 hỏng: ghi rõ thiết lập đó, không nói "ở mọi thiết lập". P121 hoặc P122 hỏng: không claim hơn cách học đơn giản
ở thiết lập đó. P123 và P125 cùng đứng: có lý do đo được cho học trực tuyến (miền khác với nơi học trọng số). P123 hỏng và P125 đứng: lý do chỉ còn là đổi miền trong lúc chạy. P125 hỏng: bỏ lập luận cần học trực tuyến.
P124 hỏng: kiểm code trước khi dùng số liệu.

### Kết quả MimirDraft phiên 2 (25/12/2026, Kaggle T4×2, code `3dfdc40`, `experiments/mimir_session2/`)

Chạy trọn 200 câu cho cả ba test trong 7,1 giờ. Chấm lại từ dữ liệu thô ra đúng `scores.json` của Kaggle.

| # | Đo được | Đứng? |
|---|---|---|
| P117 | Code, so với cố định 32: 1,092× [1,085; 1,099] | đứng |
| P118 | Code, so với cố định 64: 1,061× [1,054; 1,068] | đứng |
| P119 | Llama, so với cố định 32: 1,046× [1,039; 1,054] | đứng |
| P120 | Llama, so với cố định 64: 1,042× [1,034; 1,049] | đứng |
| P121 | Code, so với kho 0,25; kho 0,1; bảng đếm 64: 1,049× [1,043; 1,055]; 1,044× [1,038; 1,050]; 1,035× [1,030; 1,041] | đứng |
| P122 | Llama, cùng thứ tự: 1,024× [1,017; 1,031]; 1,024× [1,017; 1,031]; 1,023× [1,015; 1,030] | đứng |
| P123 | Code, so với trọng số học sẵn trên toán: 1,026× [1,020; 1,031] | đứng |
| P111 | Đổi miền, câu 51–200: học liên tục bớt 13,1% lượt Q [11,7; 14,6] so với bản khóa | đứng |
| P125 | Đổi miền, câu 51–200: học liên tục nhanh hơn bản khóa 1,091× [1,081; 1,103] | đứng |
| P124 | 123 + 242 + 36 chỗ lệch output và 64 chỗ lệch nháp: chênh logit lớn nhất 0,047 | đứng |

- So với target: code 3,342× [3,257; 3,430], Llama 3,582× [3,504; 3,659].
- Llama: nới cây 32 → 64 với trọng số cố định bớt 5,8% lượt Q nhưng chỉ nhanh hơn 1,005× [1,000; 1,009], vì mỗi lượt đắt hơn 5,6% (21,68 → 22,90 ms). MimirDraft 32 đã đạt 1,034× [1,027; 1,041].
- Llama: học trực tuyến không hơn trọng số học sẵn trên Qwen toán (1,002× [0,996; 1,009]), đúng như đã nói trước.
- Hậu nghiệm, đổi miền: ở hai khối code, bản khóa sau 50 câu toán chậm hơn cả trọng số cố định (0,943× [0,924; 0,961] và 0,971× [0,952; 0,988]). Học liên tục hơn trọng số cố định ở cả bốn khối (1,079–1,090×).
- Giới hạn: "học sẵn" và "khóa" ở đây chỉ học từ toán. Chưa so với trọng số học sẵn trên hỗn hợp toán và code, nên chưa kết luận học trực tuyến là bắt buộc. 400 câu này đã dùng cho nhiều thí nghiệm trước.

Tổng sổ: 103/116 đứng. Còn P97–P99 (GB10).

## Học sẵn trên cả toán và code rồi khóa (P126, replay CPU, 25/12/2026)

P126 và cách đọc được chốt ở commit `02739ba` (`experiments/mimir_mixfrozen_2026_12_25/PROTOCOL.vi.md`) trước khi chạy.
Log nháp cố định 16 token, W64, luồng đổi miền 200 câu, 10 thứ tự. Tập học 100 câu toán dev + 100 câu code không nằm trong luồng.

| # | Đo được | Đứng? |
|---|---|---|
| P126 | Một kho gộp: học liên tục bớt 0,01% [−0,26; 0,36] lượt Q so với học sẵn hỗn hợp, trong ngưỡng ±3% | đứng |

| Học liên tục bớt lượt Q so với | Một kho gộp | Hai kho riêng (như test 3) |
|---|---|---|
| Cố định 64 | 11,18% [10,53; 11,85] | 12,53% [11,89; 13,17] |
| Khóa sau 50 câu | 2,33% [2,08; 2,61] | 9,75% [9,22; 10,32] |
| Học sẵn trên toán rồi khóa | 1,64% [1,36; 1,94] | 8,35% [7,68; 9,09] |
| **Học sẵn hỗn hợp rồi khóa** | **0,01% [−0,26; 0,36]** | **2,60% [2,20; 3,08]** |

- **Khi biết trước các miền và gộp chung kho, học sẵn là đủ.** Theo cách đọc đã chốt: lý do của học trực tuyến là không cần biết trước miền và không cần tập học, không phải nhanh hơn mọi trọng số khóa.
- **Phần lớn lợi 13,1% ở test 3 (P111) đến từ việc tách hai kho.** Gộp kho thì khóa sau 50 câu chỉ kém 2,3%. Hai kho riêng cũng không cho ít lượt hơn một kho gộp (40,31 so với 40,05 lượt trên 100 token, học liên tục).
- Với hai kho riêng, học liên tục vẫn hơn học sẵn hỗn hợp 2,6%, cùng chiều 10/10 thứ tự: một bộ trọng số khóa không đổi được độ tin vào từng kho theo miền.

Tổng sổ: 104/117 đứng. Còn P97–P99 (GB10).

## MimirDraft phiên 3: câu mới và Spec-Bench (P112, P113, P127–P131, ghi 25/12/2026 trước khi chạy)

Phương pháp, tham số và cách đo giữ nguyên phiên 1 và 2. MimirDraft chưa từng chạy trên bộ holdout trong repo này, kể cả bằng replay. Bộ này đã dùng một lần cho method cố định 32 (P39).

**Thiết lập** (`scripts/mimir_session3.py`, chấm bằng `scripts/mimir_score3.py`). Qwen2.5 1.5B → 7B, FP16, SDPA, greedy, batch 1, tối đa 256 token, có luật dừng và hedge, Kaggle T4×2.

- **Test 6, câu mới:** 300 câu của `configs/holdout_mixed_300.json` (75 MATH-500, 75 GSM8K, 50 HumanEval, 100 MBPP), xen kẽ. Một kho gộp toán và code (6.032 văn bản). 7 arm: target; cố định 32; cố định 64; cố định 64 với trọng số kho 0,1;
  bảng đếm 64 kèm nguồn nháp cũ; MimirDraft 64; MimirDraft 64 học sẵn hỗn hợp rồi khóa (`configs/mimir_mix_weights.json`). Chỉ chạy một lần.
- **Test 5, Spec-Bench:** sáu nhóm × 40 câu, 280 yêu cầu, chỉ kho toán, nên kho sai miền ở phần lớn các nhóm. MT-Bench lấy 5 câu đầu của mỗi thể loại (40 câu đầu theo ID thiếu hẳn bốn thể loại: code, trích xuất, STEM, nhân văn), hai lượt,
  câu trả lời lượt 1 cố định theo target ở lần chạy 19/12. Các nhóm khác lấy 40 câu đầu. Yêu cầu trộn một lần bằng seed 1. 6 arm: target; Token Recycling; cố định 32; cố định 64; bảng đếm 64 kèm nguồn nháp cũ; MimirDraft 64.
  Mọi arm giữ trạng thái qua các yêu cầu, kể cả ma trận của Token Recycling (đúng cách dùng trong bài gốc; lần chạy 19/12 đặt lại sau mỗi yêu cầu). Bootstrap theo câu hỏi, hai lượt của một hội thoại đi cùng nhau.

| # | Dự đoán | Hỏng nếu |
|---|---|---|
| P113 | **Chính.** Câu mới: MimirDraft 64 so với cố định 32 có cận dưới CI 95% > 1,02 và so với cố định 64 có cận dưới > 1,00 | Một trong hai không đạt |
| P127 | Câu mới: nhanh hơn cả hai baseline mạnh (cố định 64 với trọng số kho 0,1; bảng đếm 64), cả hai cận dưới > 1,00 | Một cận dưới ≤ 1,00 |
| P128 | Câu mới: học trực tuyến ngang học sẵn hỗn hợp, cả CI của tỉ số tốc độ nằm trong (0,98; 1,02) | CI ra ngoài khoảng |
| P112 | **Chính.** Spec-Bench, cả 240 câu: nhanh hơn Token Recycling và nhanh hơn cố định 64, cả hai cận dưới > 1,00 | Một cận dưới ≤ 1,00 |
| P129 | Spec-Bench, cả 240 câu: nhanh hơn bảng đếm 64, cận dưới > 1,00 | Cận dưới ≤ 1,00 |
| P130 | Spec-Bench: không nhóm nào trong sáu nhóm chậm hơn cố định 64 (CI không nằm hẳn dưới 1,00) | Có một nhóm |
| P131 | Mọi chỗ lệch output đầu tiên so với target ở cả hai test có chênh logit ≤ 0,125 | Một chỗ lớn hơn |

**Dự báo điểm.** Câu mới (suy từ hai phiên trước và replay với kho gộp): 1,08× so với cố định 32; 1,05× so với cố định 64; 1,03× so với hai baseline mạnh; 1,00× so với học sẵn hỗn hợp.
Spec-Bench: 1,25× so với Token Recycling; 1,05× so với cố định 64; 1,02× so với bảng đếm 64. Replay trên MT-Bench và tóm tắt bớt 11,3% và 10,6% lượt Q so với cố định 64, 4,3% và 3,5% so với bảng đếm 64.
Bốn nhóm còn lại chưa có log nào.

**Đọc kết quả.** P113 hỏng: không đưa số của phiên 1 và 2 vào bài như kết quả chính. P127 hỏng: nói rõ một cách học đơn giản hoặc trọng số chỉnh trên dev là đủ trên câu mới. P128 đứng: viết đúng như cách đọc của P126. P112 hỏng ở phần cố định 64:
lợi chỉ có khi kho đúng miền. P130 hỏng: báo cáo nhóm bị chậm. P131 hỏng: kiểm code trước khi dùng số liệu.

### Kết quả MimirDraft phiên 3 (25/12/2026, Kaggle T4×2, code `158bd54`, `experiments/mimir_session3/`)

Chạy trọn 300 + 280 yêu cầu trong 7,0 giờ. Chấm lại từ dữ liệu thô ra đúng `scores.json` của Kaggle.

| # | Đo được | Đứng? |
|---|---|---|
| P113 | Câu mới: so với cố định 32 là 1,081× [1,075; 1,087]; so với cố định 64 là 1,051× [1,046; 1,057] | đứng |
| P127 | Câu mới: so với cố định 64, trọng số kho 0,1 là 1,030× [1,026; 1,035]; so với bảng đếm 64 là 1,025× [1,020; 1,029] | đứng |
| P128 | Câu mới: so với học sẵn hỗn hợp rồi khóa là 1,000× [0,996; 1,003] | đứng |
| P112 | Spec-Bench: so với Token Recycling là 1,260× [1,231; 1,293]; so với cố định 64 là 1,028× [1,024; 1,032] | đứng |
| P129 | Spec-Bench: so với bảng đếm 64 là 1,020× [1,015; 1,025] | đứng |
| P130 | Không nhóm nào chậm hơn cố định 64. Thấp nhất: tóm tắt 1,006× [0,998; 1,014] | đứng |
| P131 | 156 + 173 chỗ lệch output: chênh logit lớn nhất 0,0625 | đứng |

- So với target: câu mới 3,184× [3,124; 3,246]; Spec-Bench 1,963× [1,898; 2,036], từ 1,45× (dịch) đến 3,20× (toán).
- Spec-Bench so với method cố định 32: 1,030× [1,025; 1,036]. Dự báo 1,05× so với cố định 64 cao hơn số đo (1,028×): ở các nhóm sai miền, kho giúp ít nên xếp hạng cũng ít tác dụng.
- Spec-Bench: nới cây 32 → 64 với trọng số cố định không nhanh hơn, 1,003× [0,999; 1,006].
- Hỏi đáp và dịch là hai nhóm yếu nhất: chỉ hơn Token Recycling 1,065× [1,037; 1,097] và 1,109× [1,038; 1,181].
- Ổn định: mọi cặp ở P112, P113, P127, P129 giữ cận dưới > 1 ở từng nửa phiên và khi chỉ tính các câu cùng output. Đếm lại lượt Q của 6 arm cây trên câu mới: mọi chỗ lệch đều do nút hedge chiếm 1–2 chỗ cuối của cây.
- Chưa xác nhận: tác giả của MimirDraft đã từng thử method trên bộ 300 câu này ngoài repo hay chưa.

Tổng sổ: 111/124 đứng. Còn P97–P99 (GB10).

## MimirDraft test 4: target 32B trên GB10 (P114, P132–P135, ghi 25/12/2026 trước khi chạy)

Test cuối của kế hoạch. Nó đo lợi co lại thế nào khi target đắt hơn nhiều so với drafter, và mô hình chi phí có báo trước được mức co đó không. Không có ngưỡng đạt về tốc độ.

**Thiết lập** (`scripts/mimir_gb10.py`, chấm bằng `scripts/mimir_score4.py`, gói gửi người chạy: `gb10/build_test4_package.py`).

- Qwen2.5 1.5B → Qwen2.5-32B-Instruct (revision `5ede1c97`), một GB10, SDPA, greedy, batch 1, tối đa 256 token, không lượng tử hóa. FP16; nếu target 32B tràn số ở FP16 thì target chạy BF16 (định dạng gốc) và ngưỡng near-tie đổi thành 1,0,
  cùng tám bước số so với 0,125 của FP16 ở logit 16–32. Manifest ghi rõ kiểu số đã dùng.
- 100 câu: 50 câu đầu mỗi bộ của test 1 (Qwen toán). Kho 3.016 văn bản vẫn là output của target 7B.
- Sáu arm, thứ tự Williams: target; cố định 32; cố định 64; bảng đếm 64 kèm nguồn nháp cũ; MimirDraft 32; MimirDraft 64. Kế hoạch có bốn; thêm cố định 64 và bảng đếm 64 vì phiên 1–3 cho thấy đó là hai mốc cần so.
- Hai pha trong một lần chạy: 20 câu dev (10 mỗi bộ, không trùng câu chính) → `forecast.json` → 100 câu chính. **Khác kế hoạch:** dự báo không chờ commit giữa hai pha. Công thức nằm trong commit này; file dự báo được ghi một lần trước câu chính đầu tiên,
  kèm giờ và SHA-256, và bộ chấm tính lại từ dữ liệu thô.
- Có tiến trình GPU khác trong > 10% số mẫu của pha chính: không chấm P114, P132, P134 (quy tắc của các lượt GB10 trước).

**Dự báo.** Tốc độ và tỉ trọng drafter của từng arm ở pha chính bằng đúng số đo ở pha hiệu chỉnh. Lợi của MimirDraft 64 so với cố định 32 = 1/(1 − 0,14·s), với s là tỉ trọng drafter của cố định 32 ở pha hiệu chỉnh và 14,0% là phần lượt Q bớt được
trên chính 100 câu này ở phiên 1 (target 7B, T4). Thử quy tắc này trên dữ liệu phiên 1 (20 câu bất kỳ ngoài 100 câu chính, 2.000 lần): cả năm arm sai ≤ 10% ở 99,8% số lần.

| # | Dự đoán | Hỏng nếu |
|---|---|---|
| P114 | Với cả năm arm có drafter: tốc độ so với target sai ≤ 10% so với dự báo, và tỉ trọng drafter sai ≤ 5 điểm phần trăm | Một arm vượt một trong hai ngưỡng |
| P132 | Tỉ trọng drafter của cố định 32 < 0,30 (target 7B: 0,57 trên T4) | ≥ 0,30 |
| P133 | MimirDraft 64 vẫn bớt lượt Q so với cố định 32, cận dưới CI 95% > 8% | Cận dưới ≤ 8% |
| P134 | Lợi tốc độ của MimirDraft 64 so với cố định 32 lệch ≤ 2 điểm so với 1/(1 − 0,14·s) | Lệch > 2 điểm |
| P135 | Mọi chỗ lệch output đầu tiên có chênh logit ≤ 0,125 (FP16) hoặc ≤ 1,0 (BF16) | Một chỗ lớn hơn |

**Dự báo điểm** (từ chi phí GB10 đã đo: 22,2 ms mỗi lượt Q; lượt target 7B 76 ms, nhân 4,3 theo cỡ model): s khoảng 0,20; lợi của MimirDraft 64 so với cố định 32 khoảng 1,03×. Với 100 câu, CI của lợi này rộng khoảng ±1 điểm, nên không dự đoán gì về việc CI có nằm trên 1 hay không.

**Đọc kết quả.** P133 và P134 cùng đứng: MimirDraft bớt lượt drafter như cũ, và mô hình chi phí báo đúng lợi tốc độ co lại khi target đắt. P133 hỏng: phần lượt bớt được phụ thuộc target. P134 hỏng mà P133 đứng: mô hình chi phí thiếu một thành phần khi target lớn.

## MimirDraft phiên 4: nửa còn lại của Spec-Bench (P136–P140, ghi 26/12/2026 trước khi chạy)

Phiên 3 chạy 240 câu (40 mỗi nhóm). Bộ chuẩn có 480 câu, 80 mỗi nhóm. Phiên này chạy 240 câu còn lại để bài báo dùng đúng bộ chuẩn và để số theo từng nhóm chắc hơn.

**Thiết lập** (`scripts/mimir_session3.py --part 2`, chấm bằng `scripts/mimir_score_spec.py`).

- Câu: MT-Bench 5 câu cuối mỗi loại; năm nhóm khác lấy câu 41–80. Tổng 280 yêu cầu (MT-Bench có hai lượt), xáo với seed 2. Không câu nào trùng phiên 3.
- Lượt 2 của MT-Bench dùng câu trả lời lượt 1 của target 7B đã lưu ngày 19/12, như phiên 3. Cả 80 hội thoại đều có sẵn.
- Cùng cặp model (Qwen 1.5B → 7B, FP16, T4 ×2), cùng sáu arm, cùng kho toán, cùng trọng số khởi đầu, tối đa 256 token.
- Mọi arm bắt đầu lại từ kho toán: không mang bộ nhớ, trọng số hay ma trận Token Recycling của phiên 3 sang. Hai nửa là hai luồng riêng, mỗi luồng 280 yêu cầu. Kết quả gộp vì vậy không phải là một luồng 560 yêu cầu.
- Không đổi tham số nào của method sau khi xem phiên 3.

**Cách đọc.** Quyết định chạy thêm được đưa ra sau khi đã thấy phiên 3, nên phép kiểm độc lập là nửa mới đứng một mình (P136–P138). Số gộp 480 câu là số để báo cáo; bootstrap lấy mẫu theo câu, phân tầng theo nhóm.

| # | Dự đoán | Hỏng nếu |
|---|---|---|
| P136 | Nửa mới: MimirDraft 64 nhanh hơn Token Recycling, cố định 32 và cố định 64, cận dưới CI 95% > 1 với cả ba | Một cận dưới ≤ 1 |
| P137 | Nửa mới: MimirDraft 64 nhanh hơn bảng đếm 64 kèm nguồn nháp cũ, cận dưới > 1 | Cận dưới ≤ 1 |
| P138 | Lợi so với cố định 32 ở nửa mới lệch ≤ 0,015 so với nửa đầu (1,030×) | Lệch > 0,015 |
| P139 | Gộp 480 câu: không nhóm nào chậm hơn cố định 64 (cận trên CI ≥ 1 ở cả sáu nhóm) | Một nhóm có cận trên < 1 |
| P140 | Mọi chỗ lệch output đầu tiên của nửa mới có chênh logit ≤ 0,125 | Một chỗ lớn hơn |

**Dự báo điểm.** Nửa mới: 1,96× so với target; 1,26× so với Token Recycling; 1,03× so với cố định 32 và 64; 1,02× so với bảng đếm 64. Tóm tắt vẫn là nhóm lợi ít nhất so với cố định 64, khoảng 1,01×.

### Kết quả P136–P140 (chấm 26/12/2026; Kaggle T4 ×2, commit `730800f`, 280/280 yêu cầu trong 3,4 giờ; chấm lại từ dữ liệu thô trùng bản Kaggle)

| # | Số đo | Kết quả |
|---|---|---|
| P136 | Nửa mới: 1,275× [1,246; 1,305] so với Token Recycling, 1,027× [1,021; 1,033] so với cố định 32, 1,026× [1,021; 1,031] so với cố định 64 | đứng |
| P137 | Nửa mới: 1,018× [1,013; 1,022] so với bảng đếm 64 | đứng |
| P138 | So với cố định 32: 1,027× và 1,030×, lệch 0,003 | đứng |
| P139 | Gộp 480 câu: thấp nhất là tóm tắt, 1,011× [1,002; 1,019] so với cố định 64 | đứng |
| P140 | 206 chỗ lệch output: chênh logit lớn nhất 0,0312 | đứng |

- Gộp 480 câu: 1,939× [1,891; 1,988] so với target; 1,268× [1,247; 1,289] so với Token Recycling; 1,028× [1,024; 1,033] và 1,027× [1,023; 1,030] so với cố định 32 và 64; 1,019× [1,015; 1,022] so với bảng đếm 64.
- Gộp 480 câu, cả sáu nhóm có cận dưới > 1 với cả năm đối thủ. Riêng nửa mới, RAG và tóm tắt có CI chứa 1 khi so với cố định 32 và bảng đếm 64.
- Ổn định: cả bốn cặp của P136 và P137 giữ cận dưới > 1 ở từng nửa phiên và ở 208 câu cùng output.

Tổng sổ: 116/129 đứng. Còn P97–P99, P114, P132–P135 (GB10).

## MimirDraft phiên 5–7: bản cuối so với các baseline công khai (P141–P146, ghi 26/12/2026 trước khi chạy)

Bảng chính của bài (17–18/12) so method cũ, cố định 32 bản Python, với các baseline công khai. MimirDraft 64 mới chỉ so trực tiếp với Token Recycling, trên Spec-Bench. Ba phiên này đo MimirDraft 64 cạnh mọi baseline, mỗi thiết lập trọn trong một phiên.

**Thiết lập** (`scripts/mimir_session5.py`, chấm bằng `scripts/mimir_score5.py`). FP16, greedy, batch 1, tối đa 256 token, Kaggle T4 ×2, thứ tự Williams. Câu, kho 3.016 văn bản, model và tham số MimirDraft giữ nguyên như phiên 1 và 2.

| Phiên | Cặp model | Câu | Số arm |
|---|---|---|---|
| 5 | Qwen2.5 1.5B → 7B | 200 câu toán | 10 |
| 6 | Qwen2.5 1.5B → 7B | 200 câu code | 10 |
| 7 | Llama 1B → 8B | 200 câu toán | 9, rồi EAGLE-3 trên cùng câu |

- **Của ta:** cố định 32 (bản C++, để nối với các phiên trước) và MimirDraft 64.
- **Baseline:** HF prompt lookup, HF assisted (cùng drafter), Token Recycling (giữ ma trận qua các câu), SuffixDecoding (lõi C++ chính thức, khởi đầu từ 16 văn bản mồi), SuffixDecoding + cùng kho, REST + cùng kho, Ouroboros (giữ phrase pool qua các câu; chỉ có bản cho Qwen).
- **Cùng kho:** baseline nào dùng được kho thì có thêm bản được cấp đúng 3.016 văn bản của MimirDraft. REST dùng chính kho này làm datastore, không dùng lời giải của tập train như bảng cũ; ở `related_mem`, thêm kho làm REST nhanh hơn (60,6 → 47,5 ms/token). Ouroboros + kho không chạy lại, vì đã đo bằng 0,995× bản không kho.
- **EAGLE-3:** head Llama chính thức, chạy trong môi trường riêng với code target của nó, gồm target của nó, cây mặc định và cây T16-D4-K6. Cây này đã chọn ngày 18/12 bằng 40 câu trong tập; số báo cáo lấy trên 160 câu còn lại. So bằng tỉ số của hai mức tăng tốc, mỗi bên so với target trong code của mình.
- Không chạy lại static chain (kiểu Staged SD), vì đó là arm của ta chứ không phải baseline công khai.
- Bảng có thêm cột “nếu lập nháp không tốn gì”: chỉ tính thời gian target của baseline. Cột này loại nghi vấn rằng lợi đến từ việc MimirDraft viết bằng C++.

| # | Dự đoán | Hỏng nếu |
|---|---|---|
| P141 | Ở cả ba thiết lập, MimirDraft 64 nhanh hơn mọi baseline công khai trong phiên, cận dưới CI 95% > 1,3 | Một cận dưới ≤ 1,3 |
| P142 | So với cố định 32, tỉ số lệch ≤ 0,015 so với phiên 1 và 2 (1,080 toán, 1,092 code, 1,046 Llama) | Một thiết lập lệch > 0,015 |
| P143 | Được cấp cùng kho, SuffixDecoding nhanh hơn bản không kho ở cả ba thiết lập, cận dưới > 1 | Một cận dưới ≤ 1 |
| P144 | Baseline mạnh nhất là Token Recycling trên toán (Qwen và Llama), SuffixDecoding (có hoặc không kho) trên code | Một thiết lập khác đi |
| P145 | Mức tăng tốc của MimirDraft 64 chia mức của EAGLE-3 cây tinh chỉnh, 160 câu: cận dưới > 1,15 | Cận dưới ≤ 1,15 |
| P146 | Mọi chỗ lệch output đầu tiên so với target, kể cả của baseline, có chênh logit ≤ 0,125 | Một chỗ lớn hơn |

**Dự báo điểm** (từ bảng cũ, nhân lợi của MimirDraft và phần C++ nhanh hơn Python 3–4%). So với baseline mạnh nhất: khoảng 1,68× trên toán, 1,50× trên code, 1,82× trên Llama. So với EAGLE-3 cây tinh chỉnh: khoảng 1,33×. So với target: 3,2×, 3,3× và 3,6×.

**Đọc kết quả.** P141 đứng thì ba phiên này thay bảng chính của bài, và mọi số trong bảng là của MimirDraft 64. P141 hỏng ở một thiết lập thì báo cáo đúng số đo ở đó và không viết “nhanh hơn mọi baseline từ 1,3×”. P142 hỏng thì tìm nguyên nhân trước khi trộn số giữa các phiên. P144 hỏng chỉ đổi tên đối thủ mạnh nhất trong bài.

## MimirDraft phiên 8 thay phiên 5 và 6 (P147–P151, ghi 27/12/2026 trước khi chạy)

Kịch bản bản 27/12 cho biết hai điều. Tốc độ học 0,2 và độ dài khóa 8 đã được chọn trên ba bộ 200 câu, nên kết quả trên các bộ đó chỉ là bổ trợ. Bộ 300 câu holdout đã được tác giả phát lại một lần trên CPU ngày 23/12, đếm lượt drafter với kho toán, sau khi đã chọn tham số; không tham số nào đổi sau đó. Vì vậy phần Qwen của bảng so với baseline công khai chuyển sang 300 câu này.

- Phiên 5 (Qwen toán) và phiên 6 (Qwen code) bỏ, chưa có kết quả nào. P141–P144 và P146 rút trước khi chạy, vì chúng được phát biểu trên ba thiết lập. P145 (EAGLE-3) giữ nguyên.
- **Phiên 8** (`scripts/mimir_session5.py --setting holdout`): Qwen2.5 1.5B → 7B, 300 câu của `configs/holdout_mixed_300.json`, một kho gộp toán và code (6.032 văn bản), cùng 10 arm như phiên 5. SuffixDecoding bản không kho khởi đầu từ 32 văn bản mồi. SuffixDecoding + cùng kho và REST + cùng kho được cấp đủ 6.032 văn bản.
- **Phiên 7** (Llama toán, 200 câu, rồi EAGLE-3) giữ nguyên code, câu và arm.
- So với kịch bản 6: thêm HF prompt lookup, HF assisted, REST + cùng kho và SuffixDecoding + cùng kho.

| # | Dự đoán, cho cả phiên 8 và phiên 7 | Hỏng nếu |
|---|---|---|
| P147 | MimirDraft 64 nhanh hơn mọi baseline công khai trong phiên, cận dưới CI 95% > 1,3 | Một cận dưới ≤ 1,3 |
| P148 | So với cố định 32, tỉ số lệch ≤ 0,015 so với phiên trước (1,081 holdout, 1,046 Llama) | Một thiết lập lệch > 0,015 |
| P149 | Được cấp cùng kho, SuffixDecoding nhanh hơn bản không kho, cận dưới > 1 | Một cận dưới ≤ 1 |
| P150 | Baseline mạnh nhất là SuffixDecoding + cùng kho trên holdout và Token Recycling trên Llama | Một thiết lập khác đi |
| P151 | Mọi chỗ lệch output đầu tiên so với target, kể cả của baseline, có chênh logit ≤ 0,125 | Một chỗ lớn hơn |

**Dự báo điểm.** So với baseline mạnh nhất: khoảng 1,60× trên holdout và 1,82× trên Llama. So với target: 3,2× và 3,6×. Kịch bản dự đoán 1,5–1,7× trên holdout và đặt ngưỡng đạt là cận dưới > 1; bảng kết quả báo cả hai ngưỡng.

**Đọc kết quả.** P147 đứng thì phiên 8 và phiên 7 là bảng chính của bài. P147 hỏng mà cận dưới vẫn > 1 thì đạt ngưỡng của kịch bản, và bài ghi đúng số đo được. Bài viết "300 câu không dùng để chọn tham số", không viết "phương pháp chưa từng chạy trên 300 câu này".

## Hai phép kiểm CPU theo kịch bản 27/12 (`experiments/mimir_check_2026_12_27`, không phải dự đoán)

- **Token bằng số lần xuất hiện.** Mã gốc xếp token đạt số lần đó trước lên trước; bản cài của ta, bản đã chạy trên GPU, xếp token mới nhất lên trước. Phát lại hai thứ tự ở W = 64, mã gốc lệch −0,08% lượt drafter trên Qwen toán, −0,15% trên Qwen code, +0,07% trên Llama; cả ba CI 95% chứa 0. Bài mô tả bản đã chạy trên GPU. Số ứng viên (16 và 8) và thứ tự nhánh khi bằng xác suất khớp mã gốc.
- **Bất đẳng thức N ≤ R + ΣL/b.** 0 câu vi phạm trên 3 bộ × 200 câu, W = 32 và 64. Vế phải cao hơn N 39–44%.

## Kịch bản 6 bản 27/12 tối: phiên 9 (holdout) và phiên 10 (Llama) (P152–P158, ghi 27/12/2026 trước khi chạy)

Kịch bản mới thêm một baseline cố định tinh chỉnh, một biến thể MimirDraft và một luật dừng mới. Phiên 9 thay phiên 8; phiên 10 là bản Llama của cùng thiết kế và thay phiên 7. P145 và P147–P151 chỉ được chấm nếu phiên 7 và 8 bản cũ đã chạy.

**Sáu cấu hình của ta** (`mimir_engine.SCENARIO6`, W = 64): `fixed64`, `tuned64`, `bucket64_drafts`, `mimir64`, `mimirx64` với luật dừng mới, và `mimir64_cost` với luật dừng và hedge của các phiên trước.

- **Cố định tinh chỉnh.** Số lấy từ bảng của kịch bản. Bảng không nói lùi về bao nhiêu độ dài khóa ngắn hơn; mã tham chiếu chưa có. Lùi một bước thì khớp con số của kịch bản (nhiều hơn MimirDraft 64 từ 1,4 đến 1,7% trên năm bộ, 2,9% trên code). Lùi qua mọi độ dài (×0,6 mỗi bước) cần ít lượt hơn nữa trên cả sáu bộ, nên phiên này chạy bản đó, tức baseline khó thắng hơn. Bốn đoạn bị loại gần nhất có trọng số 1,5·0,75^tuổi như bản cố định cũ.
- **MimirDraft thêm điểm cố định.** Thêm đặc trưng log(trọng số chuẩn hóa của bản tinh chỉnh + 0,001), khởi tạo 0, học như các trọng số khác. Số 0,001 là lựa chọn của ta vì ứng viên có thể nằm ngoài danh sách của bản tinh chỉnh.
- **Luật dừng theo token.** Bản nháp kết thúc ở token đầu tiên có S < 0,6 (giữ token đó), S tính từ xác suất của drafter trên chuỗi greedy với trọng số hazard đóng băng. Nhánh hedge là tối đa 8 token thay thế đọc từ chính chuỗi đó, không chiếm chỗ trong cây. Ngưỡng 0,6 chọn bằng mô phỏng trên 200 câu toán (`experiments/mimir_scenario6`).

**Baseline công khai.** Phiên 9: HF prompt lookup, REST + cùng kho, Token Recycling, SuffixDecoding, SuffixDecoding + cùng kho, Ouroboros. Phiên 10: Token Recycling, SuffixDecoding có và không kho, rồi EAGLE-3 cây tinh chỉnh. DFlash chưa có trong phiên 10.

| # | Dự đoán (phiên 9, 300 câu) | Hỏng nếu |
|---|---|---|
| P152 | Cả `mimir64` và `mimirx64` nhanh hơn mọi baseline công khai, cận dưới CI 95% > 1,3 (ngưỡng đạt của kịch bản: > 1) | Một cận dưới ≤ 1,3 |
| P153 | `mimir64` và `tuned64` nhanh như nhau: CI của tỉ số nằm trong (0,985; 1,015) | CI vượt ra ngoài |
| P154 | `mimirx64` cần ít lượt drafter hơn `tuned64` từ 0,5 đến 3,5%, cận dưới > 0 | Ngoài khoảng, hoặc CI chứa 0 |
| P155 | Luật dừng cũ nhanh hơn luật mới 1,01–1,08 lần (`mimir64_cost` so với `mimir64`) | Ngoài khoảng |
| P156 | Sau cùng văn bản, ít nhất 98% số vòng của mỗi cấu hình có bản nháp giống `fixed64`; chỗ khác token có chênh logit ≤ 0,125 | Một cấu hình dưới 98%, hoặc một chênh lớn hơn |
| P157 | `mimir64` nhanh hơn `fixed64` và `bucket64_drafts`, cận dưới > 1 | Một cận dưới ≤ 1 |
| P158 | Mọi chỗ lệch output đầu tiên so với target có chênh logit ≤ 0,125 | Một chỗ lớn hơn |

**Dự báo điểm:** so với baseline công khai mạnh nhất (SuffixDecoding + cùng kho) khoảng 1,55×; `mimirx64` so với `tuned64` khoảng 1,01×.

**Đọc kết quả.** P153 đứng thì bài không được viết rằng học trực tuyến nhanh hơn trọng số cố định nói chung; lợi khi đó là không phải tinh chỉnh và chịu được nguồn nhiễu. P155 đứng thì điều kiện của định lý có giá đo được, và bài phải nói rõ con số tốc độ nào dùng luật dừng nào.

### Kết quả phiên 8 (Kaggle T4 ×2, 27/12/2026, commit `e3eb5de`, 300/300 câu)

P147–P151 đạt ở phần holdout; mỗi mục cần cả phiên 7 (Llama) mới có kết luận, nên chưa tính vào sổ. MimirDraft 64 nhanh hơn target 3,185 [3,125; 3,246] và hơn baseline công khai mạnh nhất, SuffixDecoding + cùng kho, 1,625 [1,606; 1,644]. So với Token Recycling 1,764, SuffixDecoding 1,878, Ouroboros 2,091, REST + cùng kho 2,192, HF prompt lookup 2,283, HF assisted 2,432. So với cố định 32: 1,079 [1,073; 1,085] (phiên 3: 1,081). Cùng kho làm SuffixDecoding nhanh hơn 1,156 lần. Chênh logit lớn nhất ở chỗ lệch output là 0,0625. File: `experiments/mimir_session8`.

### Kết quả phiên 9 (Kaggle T4 ×2, 27–28/12/2026, commit `7082c63`, 300/300 câu): 7/7 đứng

| # | Kết quả đo | |
|---|---|---|
| P152 | Cận dưới nhỏ nhất so với baseline công khai: 1,519 (`mimir64` so với SuffixDecoding + cùng kho, 1,539 [1,519; 1,558]); `mimirx64` 1,550 [1,530; 1,569] | đứng |
| P153 | `mimir64` / `tuned64` 1,002 [0,999; 1,004] | đứng |
| P154 | `mimirx64` bớt 1,7% [1,4; 2,1] lượt drafter so với `tuned64`; tốc độ 1,009 [1,006; 1,011] | đứng |
| P155 | Luật dừng cũ nhanh hơn luật mới 1,068 [1,062; 1,074] | đứng |
| P156 | 98,4–98,5% số vòng có bản nháp giống `fixed64`; chênh logit lớn nhất 0,031 | đứng |
| P157 | So với `fixed64` 1,046 [1,042; 1,050], `bucket64_drafts` 1,025 [1,022; 1,028] | đứng |
| P158 | Chênh logit lớn nhất ở chỗ lệch output 0,031 | đứng |

Ngưỡng của kịch bản 6 (cận dưới > 1 so với mọi baseline công khai) đạt. Phân tích thêm, không đăng ký trước:

- `mimir64_cost` (luật dừng cũ) so với SuffixDecoding + cùng kho: 1,643 [1,624; 1,663]; phiên 8 đo 1,625. `tuned64` chưa được đo với luật dừng cũ, nên không so chéo hai luật.
- Bất đẳng thức N ≤ R + ΣL/b trên bản nháp GPU với luật dừng mới: 0 câu vi phạm trong 300, ở cả `mimir64` (N 21.705, vế phải 28.538) và `mimirx64`.
- Khoảng 80% số vòng lệch bản nháp là cắt ở token khác (S sát 0,6), phần còn lại khác token. 126/300 câu có bản nháp giống hệt ở cả năm cấu hình.
- So với phiên 8, thời gian mỗi token của các arm chung lệch dưới 2,5%, trừ Ouroboros nhanh hơn 10% (41,3 → 37,2 ms) với số lượt gọi y hệt.

Tổng sổ: 123/136 đứng. Còn P97–P99, P114, P132–P135 (GB10), P145 và P147–P151 (cần phiên 7).

## Phiên 10 mở rộng (Llama) và phiên 11 (holdout, luật dừng cũ) (P159–P168, ghi 28/12/2026 trước khi chạy)

**Lý do.** Luật dừng cũ (xét chi phí ở cuối mỗi lượt) nhanh hơn luật mới 1,068 lần nên là ứng viên cho bảng tốc độ chính, nhưng `tuned64` chưa từng chạy với luật đó. Cả hai phiên thêm `fixed64_cost`, `tuned64_cost`, `mimirx64_cost` cạnh `mimir64_cost`. Các bản này chỉ khác bản tương ứng của kịch bản 6 ở luật dừng và cách lấy nhánh hedge. Chỉ so các chính sách trong cùng một luật dừng.

- **Phiên 10** (Llama 3.2 1B → 3.1 8B, 200 câu toán, 17 cấu hình, rồi EAGLE-3): sáu cấu hình của kịch bản 6, ba bản luật cũ ở trên, `fixed32`, target và sáu baseline công khai (HF prompt lookup, HF assisted, REST + cùng kho, Token Recycling, SuffixDecoding có và không kho). Chưa có kết quả nào từ thiết kế cũ của phiên 10.
- **Phiên 11** (300 câu holdout, 6 cấu hình): target, SuffixDecoding + cùng kho và bốn bản luật cũ.

**Sửa cách chấm P145 và P147–P151.** Bản trước ghi các mục này chỉ được chấm nếu phiên 7 đã chạy. Phiên 10 giờ chứa mọi cấu hình của phiên 7, cùng câu và cùng kho; `mimir64` của phiên 7 là `mimir64_cost` ở đây. Vì vậy phiên 10 cho nửa Llama của các mục đó, và phần đầu P145 dùng `mimir64_cost`. Ngưỡng giữ nguyên. Phần holdout đã đạt ở phiên 8.

| # | Dự đoán | Hỏng nếu |
|---|---|---|
| P159 | Llama, luật mới: `mimir64` và `mimirx64` nhanh hơn mọi baseline công khai, cận dưới CI 95% > 1,3 | Một cận dưới ≤ 1,3 |
| P160 | Llama, luật mới: CI của `mimir64` so với `tuned64` nằm trong (0,985; 1,015) | CI vượt ra ngoài |
| P161 | Llama, luật cũ: CI của `mimir64_cost` so với `tuned64_cost` nằm trong (0,985; 1,015) | CI vượt ra ngoài |
| P162 | Llama, luật cũ: `mimirx64_cost` nhanh hơn `tuned64_cost` 1,000–1,025 lần (ước lượng điểm) | Ngoài khoảng |
| P163 | Llama: luật cũ nhanh hơn luật mới 1,01–1,10 lần (`mimir64_cost` so với `mimir64`) | Ngoài khoảng |
| P164 | Llama, luật mới: ít nhất 98% số vòng của mỗi cấu hình có bản nháp giống `fixed64`; chỗ khác token có chênh logit ≤ 0,125 | Một cấu hình dưới 98%, hoặc một chênh lớn hơn |
| P165 | Holdout, luật cũ: CI của `mimir64_cost` so với `tuned64_cost` nằm trong (0,985; 1,015) | CI vượt ra ngoài |
| P166 | Holdout, luật cũ: `mimirx64_cost` nhanh hơn `tuned64_cost` 1,000–1,025 lần (ước lượng điểm) | Ngoài khoảng |
| P167 | Holdout: `mimir64_cost` nhanh hơn SuffixDecoding + cùng kho 1,60–1,69 lần (phiên 8: 1,625; phiên 9: 1,643) | Ngoài khoảng |
| P168 | Holdout: mọi chỗ lệch output đầu tiên so với target có chênh logit ≤ 0,125 | Một chỗ lớn hơn |

**Đọc kết quả.** P161 và P165 đứng thì bảng chính dùng luật cũ, và bài viết rằng MimirDraft 64 đạt mức của bản cố định tinh chỉnh mà không cần tinh chỉnh. Cận dưới của một trong hai lớn hơn 1,015 thì học trực tuyến có lợi riêng khi bản nháp thích ứng theo bộ nhớ, và cần tách nguyên nhân trước khi viết. Bản tinh chỉnh nhanh hơn thì báo cáo nguyên như vậy.

Tổng sổ: đăng ký 167 mục (P1–P168, không có P72).

## GB10: phép so chính trên GPU đời mới (P169–P177, ghi 28/12/2026 trước khi chạy)

**Lý do.** Kịch bản cập nhật 28/12 (mục 2) đặt ngưỡng nộp bài: trên GPU đời mới, MimirDraft 64 nhanh hơn phương pháp công khai mạnh nhất ít nhất 5%, tính theo cận dưới CI 95%; bản cố định tinh chỉnh được đo nhưng không dùng để tính ngưỡng. Kịch bản ghi bản chính thức chạy trên H100. Nhóm chọn chạy trên GB10, nên việc GB10 có được tính cho ngưỡng hay không do người đặt ngưỡng quyết định.

- **Phần A:** Qwen 1.5B → 7B, 300 câu holdout: target, SuffixDecoding + cùng kho, `tuned64_cost`, `mimir64_cost`.
- **Phần B:** Llama 1B → 8B, 200 câu toán của phiên 10: bốn cấu hình như trên, Token Recycling và DFlash (`z-lab/LLaMA3.1-8B-Instruct-DFlash-UltraChat`, khối 10 token).
- **DFlash** chạy trong cùng tiến trình, cùng target FP16 và cùng cách đo giờ. Bản cài (`scripts/dflash_baseline.py`) theo mã chính thức và khớp từng token với mã đó trên model nhỏ (`tests/test_dflash.py`). Drafter chạy BF16 như bản công bố.

| # | Dự đoán | Hỏng nếu |
|---|---|---|
| P169 | A: `mimir64_cost` nhanh hơn SuffixDecoding + cùng kho, cận dưới ≥ 1,05 (ngưỡng của kịch bản) | Cận dưới < 1,05 |
| P170 | A: tỉ số đó nằm trong 1,9–2,5 (ước lượng điểm; T4 đo 1,643) | Ngoài khoảng |
| P171 | A: CI của `mimir64_cost` so với `tuned64_cost` nằm trong (0,985; 1,015) | CI vượt ra ngoài |
| P172 | B: như P171 | CI vượt ra ngoài |
| P173 | B: nhanh hơn SuffixDecoding + cùng kho và Token Recycling, cận dưới > 1,5 | Một cận dưới ≤ 1,5 |
| P174 | B: so với DFlash, tỉ số nằm trong 1,05–1,45 (ước lượng điểm) | Ngoài khoảng |
| P175 | B: so với DFlash, cận dưới ≥ 1,05 | Cận dưới < 1,05 |
| P176 | Cả hai phần: mọi chỗ lệch output đầu tiên so với target có chênh logit ≤ 0,125 | Một chỗ lớn hơn |
| P177 | B: DFlash sinh 3,4–5,4 token mỗi lượt target trên GSM8K (bài gốc 4,32) | Ngoài khoảng: DFlash có thể chưa chạy đúng, chưa dùng số của nó |

**Cơ sở của dự báo.** P170: 1,643 (T4) nhân mức tăng của tỉ số so với SuffixDecoding từ T4 sang GB10 ở lần chạy 22/12 (1,37 toán, 1,33 code) cho khoảng 2,2. P174: trên GB10 method cũ nhanh hơn target 4,27× và MimirDraft hơn nó khoảng 4–5% trên Llama; DFlash với 4,3 token mỗi lượt và drafter 5 lớp được ước lượng khoảng 3,5×, nên tỉ số khoảng 1,25. Đây là dự báo kém chắc nhất trong bảng. Số công bố của DFlash (2,4× trên GSM8K) đo bằng SGLang trên B200, không so thẳng được.

**Đọc kết quả.** Báo cáo nguyên kết quả kể cả khi DFlash nhanh hơn. DFlash cần huấn luyện một drafter cho từng target; bài phải ghi khác biệt đó cạnh con số, không dùng nó để loại DFlash khỏi so sánh.

Tổng sổ: đăng ký 176 mục (P1–P177, không có P72).

## Kịch bản 9: selection và reference rule, phiên Kaggle 12 (P178–P189, ghi 28/12/2026 trước khi chạy)

**Phương pháp chính đổi.** Theo kịch bản tối 28/12, MimirDraft là bộ giải mã chọn giữa nhiều chính sách xếp hạng bằng cách phát lại bản nháp; chính sách học trực tuyến trước đây gọi là MimirDraft 64 nay là MimirDraft-L. Phiên này thay phiên 11; P165–P168 chỉ được chấm nếu phiên 11 vẫn chạy.

**Thiết lập.** Qwen 1.5B → 7B, 300 câu holdout, W = 64, T4 ×2, 10 cấu hình trong một phiên: cột kho thường (target, SuffixDecoding + cùng kho, cùng drafter không bộ nhớ, π0 = cố định tinh chỉnh một mình, MimirDraft-L một mình, selection) và cột thêm 4 nguồn vô ích (SuffixDecoding, π0, MimirDraft-L, selection).

**Cách cài** (`scripts/mimir_selection.py`, `mimir_select.hpp`, `mimir_scenario9.py`):

- *Selection.* 5 chính sách: cố định 64 viết tay, bảng đếm, cố định tinh chỉnh, MimirDraft-L, MimirDraft-L + điểm cố định; 10 khi có nguồn vô ích. Rút theo exp(−γC), γ = 2√(ln K/((H−1)²+D)), H = 16, công thức ghi ở kịch bản 7. Người viết kịch bản xác nhận kịch bản 7 và 9 dùng cùng thuật toán, chỉ khác thiết lập. Tổng đặt lại ở đầu phiên, không đặt lại giữa các câu.
- *Reference rule.* π0 luôn là bản cố định tinh chỉnh không dùng nguồn vô ích. Luật chi phí chỉ xét ở chỗ một lượt của π0 kết thúc trong bản phát lại; token phía sau bị bỏ trước khi vào bất kỳ bộ nhớ nào.
- *Chi phí đóng băng.* π0 với luật chi phí cũ giải mã 20 câu ngoài holdout (5 câu mỗi bộ); 4 câu đầu bỏ, 16 câu sau cho ms mỗi lượt drafter và token mỗi ms. Mọi cấu hình của ta dùng chung hai số này.
- *Hedge.* Đọc từ logits của drafter trên bản nháp, tối đa 8 token, không chiếm chỗ trong cây.
- *Phát lại* chạy trên một luồng CPU trong lúc target kiểm tra; thời gian chờ tính vào thời gian của selection.
- *Chỗ lệch so với kịch bản.* SuffixDecoding nhận một phần tư số cặp (ngữ cảnh ≤ 8 token, token sai) của 4 nguồn vô ích, vì nhận đủ cần trên 20 GB RAM. Việc này có lợi cho baseline.

**Cận dùng để kiểm.** Ta chưa có phát biểu định lý trong bài. Cận dùng ở đây tự suy ra cho công thức trên: Σ⟨p, V⟩ − min ΣV ≤ √(ln K·((H−1)²+D)), đúng với mọi dãy. Cần đối chiếu với định lý của bài trước khi viết.

**Phát lại trên CPU** với bản nháp của phiên 9 (`experiments/mimir_scenario9`, 300 câu): selection hơn chính sách tốt nhất 0,09% số lượt (cận 0,47%); thêm 4 nguồn vô ích, selection tăng 0,08%, cố định tinh chỉnh tăng 16,8%, MimirDraft-L tăng 1,3%. Phát lại tốn trung bình 1,4 ms mỗi vòng (6,4 ms với 10 chính sách), so với khoảng 78 ms một lượt target trên T4.

| # | Dự đoán (300 câu) | Hỏng nếu |
|---|---|---|
| P178 | Kho thường: selection so với π0 một mình, tỉ số tốc độ 0,97–1,01 (ước lượng điểm) | Ngoài khoảng |
| P179 | Cả hai cột: trung bình theo phép rút nằm trong cận, và số lượt thật hơn chính sách tốt nhất ≤ 1% | Một cột vi phạm |
| P180 | Sau cùng văn bản, ít nhất 98% số vòng của selection (cả hai cột) có bản nháp giống π0; chỗ khác token có chênh logit ≤ 0,125 | Dưới 98%, hoặc một chênh lớn hơn |
| P181 | 4 nguồn vô ích: lượt drafter mỗi token của selection tăng ≤ 1,5%, của π0 tăng ≥ 6% | Một vế sai |
| P182 | Có 4 nguồn vô ích: selection nhanh hơn cố định tinh chỉnh, cận dưới CI 95% > 1,03 | Cận dưới ≤ 1,03 |
| P183 | Kho thường: selection nhanh hơn SuffixDecoding + cùng kho, cận dưới > 1,45 | Cận dưới ≤ 1,45 |
| P184 | Selection nhanh hơn cùng drafter không bộ nhớ 1,5–2,2 lần (ước lượng điểm) | Ngoài khoảng |
| P185 | MimirDraft-L so với π0, mỗi bản tự dừng, tỉ số tốc độ 0,98–1,03 | Ngoài khoảng |
| P186 | Mọi chỗ lệch output đầu tiên so với target có chênh logit ≤ 0,125 | Một chỗ lớn hơn |
| P187 | 4 nguồn vô ích: lượt drafter mỗi token của MimirDraft-L tăng ≤ 4% | Tăng hơn 4% |
| P188 | Phát lại π0 trong selection cho số lượt lệch < 0,5% so với π0 chạy một mình | Lệch ≥ 0,5% |
| P189 | Kho thường: target phải chờ phát lại trung bình < 1 ms mỗi vòng | ≥ 1 ms |

**Đọc kết quả.** P178 đứng thì selection không tốn thêm đáng kể so với bản tốt nhất đã tinh chỉnh; cùng P181 và P182, đó là lý do dùng nó. Bài không được viết rằng selection nhanh hơn bản tinh chỉnh ở kho thường. P178 hỏng ở phía chậm thì xem thời gian chờ và chi phí phát lại π0 lúc nháp trước. Kết quả nào cũng báo.

Tổng sổ: đăng ký 188 mục (P1–P189, không có P72).

## Kết quả phiên 10 (Llama toán, 200 câu, T4 ×2, commit `8e9a65c`, chấm 28/12/2026)

Dữ liệu và bảng đầy đủ: `experiments/mimir_session10/`. Chấm lại từ dữ liệu thô cho cùng kết quả với Kaggle. **10/12 đứng.**

| # | Kết quả | Số đo |
|---|---|---|
| P145 | đứng | Mức tăng tốc của `mimir64_cost` gấp EAGLE-3 đã tinh chỉnh 1,303 lần [1,259; 1,349] (160 câu) |
| P147 | đứng | Cận dưới nhỏ nhất so với baseline công khai: 1,768 (Token Recycling, điểm 1,801). Phần holdout đạt ở phiên 8 |
| P148 | **hỏng** | So với `fixed32`: 1,024 [1,016; 1,031], phiên 2 đo 1,046 [1,039; 1,054]; cho phép lệch 0,015 |
| P149 | đứng | Cùng kho làm SuffixDecoding nhanh hơn 1,102 [1,088; 1,118] |
| P150 | đứng | Baseline công khai mạnh nhất trên Llama là Token Recycling |
| P151 | đứng | Chênh logit lớn nhất 0,031 |
| P159 | đứng | Luật mới: cận dưới nhỏ nhất của hai bản MimirDraft so với baseline công khai là 1,589 (`mimir64` so với Token Recycling, điểm 1,621) |
| P160 | đứng | Luật mới, so với `tuned64`: 1,001 [0,999; 1,004] |
| P161 | đứng | Luật cũ, so với `tuned64_cost`: 0,996 [0,991; 1,002] |
| P162 | đứng | Luật cũ, bản + điểm cố định so với `tuned64_cost`: 1,004 [0,999; 1,010] |
| P163 | **hỏng** | Luật cũ nhanh hơn luật mới 1,111 [1,100; 1,122], dự đoán tối đa 1,10 |
| P164 | đứng | Bản nháp giống nhau 98,7–98,9% số vòng; chênh logit lớn nhất 0,031 |

**Vì sao P148 hỏng.** Số lượt gọi lặp lại: MimirDraft-L bớt 14,5% lượt drafter so với `fixed32` (phiên 2: 14,3%). Thời gian mỗi lượt drafter thì không: cây 64 nút mất 24,2 ms (phiên 2: 23,1), cây 32 nút vẫn 21,65 ms (21,68). Chênh này đều suốt phiên và không phụ thuộc cấu hình chạy ngay trước. Phần dựng cây và học vẫn khoảng 0,45 ms mỗi lượt, nên phần tăng nằm ở lượt chạy GPU. Phiên bản torch, transformers và loại GPU ghi trong log giống nhau; nguyên nhân chưa rõ. Trên Qwen, cùng phép so cho 1,081 (phiên 3) và 1,079 (phiên 8).

**Hệ quả.** Lợi của cây 64 nút so với 32 nút trên Llama phải viết là 1,02–1,05 lần tùy phiên, không viết một số. Luật dừng theo token có giá cao hơn trên Llama (11%) so với Qwen (7%).

Tổng sổ: đăng ký 188 mục, đã chấm 148, 133 đứng.

## Kết quả phiên 12, kịch bản 9 (Qwen, 300 câu holdout, T4 ×2, commit `1c5269f`, chấm 29/12/2026)

Dữ liệu và bảng đầy đủ: `experiments/mimir_session12/`. Chấm lại từ dữ liệu thô cho cùng kết quả với Kaggle. **10/12 đứng.**

| # | Kết quả | Số đo |
|---|---|---|
| P178 | đứng | Kho thường, selection so với π0 một mình: 0,997 [0,996; 0,998] |
| P179 | đứng | Hơn chính sách tốt nhất 0,05% (5 chính sách, cận 0,53%) và 0,18% (10 chính sách, cận 1,16%); trung bình theo phép rút 0,08% và 0,15% |
| P180 | **hỏng** | Bản nháp giống π0: 99,06% số vòng ở kho thường, 97,84% khi có nguồn vô ích (ngưỡng 98%). Chênh logit lớn nhất 0,031 |
| P181 | đứng | 4 nguồn vô ích: lượt drafter của selection +0,1% [−0,1; 0,3], của π0 +13,0% [12,0; 14,0] |
| P182 | đứng | Có nguồn vô ích, selection so với cố định tinh chỉnh: 1,104 [1,098; 1,111] |
| P183 | đứng | Kho thường, so với SuffixDecoding + cùng kho: 1,591 [1,572; 1,610] |
| P184 | **hỏng** | So với cùng drafter không bộ nhớ: 2,656 [2,610; 2,705], dự đoán 1,5–2,2 |
| P185 | đứng | MimirDraft-L so với π0: 1,002 [0,998; 1,006] |
| P186 | đứng | Chênh logit lớn nhất ở chỗ lệch output: 0,063 (222 chỗ) |
| P187 | đứng | 4 nguồn vô ích: lượt drafter của MimirDraft-L +1,2% [0,8; 1,7] |
| P188 | đứng | Phát lại π0: 20.594 lượt, chạy một mình 20.595 (−0,005%) |
| P189 | đứng | Target chờ phát lại 0,007 ms mỗi vòng, lâu nhất 0,05 ms |

**Vì sao P180 hỏng.** 178 vòng lệch ở cột nhiễu: 164 vòng cùng token nhưng cắt ở chỗ khác, 14 vòng khác token. Mọi chênh logit đo được không quá 0,031. Không vòng nào vi phạm phép rút hay cận. Tỉ lệ lệch gần như không phụ thuộc chính sách được rút (20/832 vòng khi rút chính sách khác π0, 158/7.402 khi rút π0). Kiểu lệch là số học FP16 ở sát ngưỡng dừng; ngưỡng 98% đặt hơi chặt cho cột này.

**Vì sao P184 hỏng: mốc “không bộ nhớ” chưa công bằng.** Luật chi phí dùng hằng số đo từ π0: một lượt drafter đáng giá 2,07 token. Không có bộ nhớ thì mỗi lượt chỉ cho 1 token, nên luật luôn dừng sau đúng một token (36.852 lượt trong 36.843 vòng). Cấu hình này chỉ nhanh hơn target 1,18 lần, kém HF assisted ở phiên 8 (cùng drafter, không bộ nhớ: 1,31 lần). **Không được viết 2,66 là phần lợi của bộ nhớ.** Cần đo lại với hằng số đo từ chính cấu hình đó. Theo số đo trong phiên, một lượt của nó chỉ đáng giá 0,66 token, nên với hằng số riêng nó sẽ nháp dài hơn. Kịch bản ghi cấu hình này dùng “chi phí, đóng băng” nhưng không nói đo từ đâu.

### Phân tích thêm, không đăng ký trước

**Reference rule thiên vị chính sách tham chiếu** (`reference_bias.py`, phát lại CPU trên bản nháp của phiên này). Bản nháp luôn kết thúc đúng chỗ một lượt của chính sách đặt luật dừng, nên chính sách đó không phí phần nào của lượt cuối.

| Ai quyết định chỗ dừng | cố định tinh chỉnh | MimirDraft-L | MimirDraft-L + điểm cố định |
|---|---|---|---|
| Cố định tinh chỉnh | **20.595** | 21.286 | 20.761 |
| MimirDraft-L | 21.350 | **20.527** | 20.632 |
| Cố định tinh chỉnh có 4 nguồn vô ích (cả ba cột: bản không dùng nguồn đó) | 20.574 | 20.727 | **20.345** |

- Đổi người đặt luật dừng thì thứ hạng đảo: MimirDraft-L hơn π0 3,4% [2,9; 3,8] lượt trên bản nháp của π0, π0 hơn MimirDraft-L 4,0% [3,6; 4,5] trên bản nháp của MimirDraft-L. Chạy riêng thì hai bản ngang nhau (27,90 và 27,98 lượt trên 100 token).
- Trên bản nháp không do ai trong ba bản quyết định (hàng ba, và phiên 9 với luật theo token), bản có điểm cố định cần ít lượt nhất, ít hơn cố định tinh chỉnh 1,1–1,7%. Trong phiên này selection rút π0 ở 97% số vòng. Vậy “selection chọn π0” không chứng minh π0 là chính sách tốt nhất.
- Định lý không sai: cận đúng với mọi dãy bản nháp. Nhưng “chính sách tốt nhất” trong định lý là tốt nhất trên bản nháp do π0 cắt, và bài phải ghi rõ điều này.
- Phát lại selection trên bản nháp do π0 *dính nhiễu* cắt: 20.383 lượt, so với 23.276 của chính π0 đó, và xác suất cuối dồn 99% vào bản có điểm cố định không dùng nguồn vô ích. Vậy selection vẫn tránh được nguồn vô ích khi tham chiếu xấu. Bản nháp thì vẫn do tham chiếu xấu cắt nên số lượt target không đỡ; chưa đo tốc độ.

**Trong cột nhiễu, selection được biết trước một bản sạch.** Tập mười chính sách có sẵn bản không dùng nguồn vô ích, còn hai cấu hình chạy một mình thì không. Lợi 1,104 là lợi của việc *có cả hai bản và tự chọn được*. So với MimirDraft-L một mình, lợi chỉ là 1,013 [1,009; 1,018].

**Giá của chi phí đóng băng.** So với SuffixDecoding + cùng kho, luật chi phí cũ cho 1,625 (phiên 8) và 1,643 (phiên 9), phiên này 1,591: chậm hơn khoảng 2–3%, so khác phiên. MimirDraft-L với chi phí đóng băng cũng chậm như vậy (1,599), nên giá đến từ việc đóng băng, không từ selection. Lượt target tăng từ 10,8 lên 11,4 trên 100 token. 16 câu đo hằng số chạy nhanh hơn tập holdout: 55,3 token mỗi giây so với 51,5 đo trong phiên, nên luật dừng sớm hơn mức cần. Đo trên nhiều câu hơn có thể lấy lại một phần.

Tổng sổ: đăng ký 188 mục, đã chấm 160, 143 đứng.

## Phiên Kaggle 13: phần còn lại của kịch bản 9 (P190–P197 và P165–P168, ghi 29/12/2026 trước khi chạy)

**Lý do.** Phiên 12 để lại ba việc: mốc “không bộ nhớ” chưa công bằng; chưa chạy selection với kho đã bỏ 7 văn bản trùng (kịch bản 9 ghi là chạy nếu đủ giờ); giá của reference rule so với luật chi phí mới chỉ so được giữa hai phiên khác nhau.

**Thiết lập.** Như phiên 12: Qwen 1.5B → 7B, 300 câu holdout, W = 64, T4 ×2. Chín cấu hình trong một phiên:

- target và SuffixDecoding + cùng kho, để nối với các phiên trước;
- `nomem_own`: cùng drafter, không bộ nhớ, hằng số chi phí đo từ chính nó (20 câu ngoài holdout, bỏ 4 câu đầu);
- `select64`: đúng cấu hình phiên 12, hằng số đo lại trên cùng 20 câu;
- `select64_cal80`: hằng số đo trên 80 câu ngoài holdout (20 câu trên và 60 câu nữa). Ở phiên 12, 20 câu cho 55,3 token mỗi giây, còn holdout chạy 51,5;
- `select64_dedup`: kho bỏ 7 văn bản có đề giống đề holdout, Jaccard 8-gram token trên 0,2 sau khi bỏ mẫu chat (`experiments/cpu_2026_12_22/near_duplicates.csv`, đúng 7 văn bản);
- `tuned64_cost`, `mimir64_cost`, `mimirx64_cost`: luật chi phí cũ.

**P165–P168** thuộc phiên 11, phiên đã được phiên 12 thay. Phiên 13 có đủ các cấu hình mà bốn mục đó cần (chỉ thiếu `fixed64_cost`, không mục nào dùng), cùng câu và cùng kho, nên chấm ở đây. Ngưỡng giữ nguyên.

**Phát lại trên CPU** với bản nháp của `select64` ở phiên 12: bỏ 7 văn bản làm selection cần thêm 0,21% số lượt (20.609 → 20.653).

| # | Dự đoán (300 câu) | Hỏng nếu |
|---|---|---|
| P190 | `nomem_own` nhanh hơn target 1,20–1,50 lần (ước lượng điểm; phiên 12 với hằng số sai: 1,18; HF assisted ở phiên 8: 1,31) | Ngoài khoảng |
| P191 | Selection nhanh hơn `nomem_own` 2,0–2,6 lần (ước lượng điểm). Đây là số được dùng cho phần lợi của bộ nhớ | Ngoài khoảng |
| P192 | Bỏ 7 văn bản trùng: lượt drafter mỗi token của selection đổi không quá 1% | Đổi hơn 1% |
| P193 | Selection so với `tuned64_cost`, tỉ số tốc độ 0,955–1,000 (ước lượng điểm). Kịch bản dự kiến chậm hơn 0–2,4%, tức 0,976–1,000 | Ngoài khoảng |
| P194 | `select64_cal80` so với `select64`: 0,995–1,025 (ước lượng điểm) | Ngoài khoảng |
| P195 | Selection so với SuffixDecoding + cùng kho lặp lại phiên 12 (1,591): 1,56–1,62 (ước lượng điểm) | Ngoài khoảng |
| P196 | `select64_dedup` so với `select64`: 0,99–1,01 (ước lượng điểm) | Ngoài khoảng |
| P197 | Cả ba bản selection: trung bình theo phép rút nằm trong cận, và số lượt thật hơn chính sách tốt nhất ≤ 1% | Một bản vi phạm |

**Đọc kết quả.** P191 cho số “phần lợi của bộ nhớ” của bài, dù đứng hay hỏng. P193 cho giá thật của reference rule; nếu nằm dưới 0,976 thì ghi là vượt mức kịch bản dự kiến. P194 đứng ở phía trên 1 thì các lần chạy sau nên đo hằng số trên 80 câu.

Tổng sổ: đăng ký 196 mục (P1–P197, không có P72).

## Kết quả GB10, phép so chính (commit `eeedb17`, chạy 28/12, chấm 29/12/2026)

Dữ liệu: `experiments/gb10_main/` (trong `monitor.csv`, đường dẫn chương trình của người dùng khác trên máy đã được che). Chấm lại từ dữ liệu thô cho cùng kết quả với bản chấm trên máy. **9/9 đứng.**

| # | Kết quả | Số đo |
|---|---|---|
| P169 | đứng | A: so với SuffixDecoding + cùng kho 2,073 [2,045; 2,101] |
| P170 | đứng | như trên, trong 1,9–2,5 |
| P171 | đứng | A: so với cố định tinh chỉnh 1,004 [1,000; 1,007] |
| P172 | đứng | B: so với cố định tinh chỉnh 1,004 [0,999; 1,009] |
| P173 | đứng | B: SuffixDecoding + cùng kho 2,384 [2,333; 2,434]; Token Recycling 1,885 [1,849; 1,921] |
| P174 | đứng | B: DFlash 1,429 [1,400; 1,457] |
| P175 | đứng | cận dưới so với DFlash 1,400 |
| P176 | đứng | Chênh logit lớn nhất 0,031 (83 chỗ lệch ở A, 94 ở B) |
| P177 | đứng | DFlash 4,22 token mỗi lượt target trên GSM8K (bài gốc 4,32); MATH-500 3,70 |

**Ngưỡng nộp bài 28/12** (cận dưới ≥ 1,05 so với phương pháp công khai mạnh nhất, trên GPU đời mới): đạt ở cả hai phần, 2,045 và 1,400, với MimirDraft-L (tên cũ MimirDraft 64) và luật chi phí cũ. Chưa đo MimirDraft có selection. Kịch bản ghi chạy chính thức trên H100; GB10 có được tính hay không do người đặt ngưỡng quyết định.

**Vì sao tỉ số lớn hơn T4.** Cùng câu, số lượt gọi gần như cũ (A: 29,2 lượt drafter và 10,3 lượt target trên 100 token; T4 là 28,2 và 10,8). Một lượt drafter nhanh hơn 1,5 lần (35,6 → 23,4 ms), còn một lượt target gần như không đổi (80,0 → 75,8 ms). SuffixDecoding chỉ gọi target nên không được lợi (31,9 → 31,4 ms mỗi token).

**Độ sạch của phép đo.** Phần A bị dừng ba lần rồi chạy tiếp (sau câu 111, 124 và 129; lần cuối cách 5,6 giờ) vì có người khác dùng GPU. Hai lần máy ghi nhận chương trình lạ đều nằm trong lúc đã dừng, không trùng câu nào được tính. Thời gian mỗi token của target theo từng khối 50 câu lệch dưới 1% suốt phiên. Phần B chạy liền, không có chương trình lạ.

**Lưu ý khi dùng số.**

- *So với target (A: 5,19 lần):* trên GB10, một lượt target chỉ có một token mất 78,4 ms, trong khi lượt của SuffixDecoding, nhiều token hơn, chỉ mất 68,1 ms. Trên T4 thì ngược lại (62,1 và 69,2). Nhiều khả năng đường chạy một token của FP16 trên máy này chậm bất thường; chưa kiểm. Nếu tính lượt một token bằng 67–68 ms thì tỉ số còn khoảng 4,5. Phần B không có chênh này (73,7 và 73,6). Tỉ số so với các baseline không bị ảnh hưởng.
- *So với DFlash:* MimirDraft có kho văn bản toán, DFlash không có cách dùng kho. Ở method cũ trên GB10, kho đáng giá khoảng 7%, nên lợi thế không đến chủ yếu từ kho; chưa đo riêng ở phép so này. DFlash cần một drafter huấn luyện riêng cho từng target.
- *So với cố định tinh chỉnh:* ngang nhau, như trên T4.

Tổng sổ: đăng ký 196 mục, đã chấm 169, 152 đứng.

## Kết quả phiên 13 (Qwen, 300 câu holdout, T4 ×2, commit `4587c0b`, chấm 29/12/2026)

Dữ liệu và bảng đầy đủ: `experiments/mimir_session13/`. Chấm lại từ dữ liệu thô cho cùng kết quả với Kaggle. **10/12 đứng.**

| # | Kết quả | Số đo |
|---|---|---|
| P165 | đứng | `mimir64_cost` so với `tuned64_cost`: 1,002 [0,998; 1,006] |
| P166 | đứng | `mimirx64_cost` so với `tuned64_cost`: 1,008 [1,005; 1,012] |
| P167 | đứng | `mimir64_cost` so với SuffixDecoding + cùng kho: 1,649 [1,629; 1,668] |
| P168 | đứng | Chênh logit lớn nhất ở chỗ lệch output: 0,063 (193 chỗ) |
| P190 | **hỏng** | `nomem_own` so với target: 1,578 [1,569; 1,588], dự đoán 1,20–1,50 |
| P191 | **hỏng** | Selection so với `nomem_own`: 1,990 [1,961; 2,019], dự đoán 2,0–2,6 |
| P192 | đứng | Bỏ 7 văn bản trùng: lượt drafter mỗi token −0,06% [−0,29; 0,18] |
| P193 | đứng | Selection so với `tuned64_cost`: 0,971 [0,966; 0,975] |
| P194 | đứng | Hằng số đo trên 80 câu so với 20 câu: 0,999 [0,996; 1,002] |
| P195 | đứng | Selection so với SuffixDecoding + cùng kho: 1,597 [1,578; 1,616] (phiên 12: 1,591) |
| P196 | đứng | Bỏ 7 văn bản trùng, tốc độ: 1,000 [0,998; 1,002] |
| P197 | đứng | Cả ba bản selection nằm trong cận; hơn chính sách tốt nhất 0,02–0,09% |

**P190 và P191 hỏng cùng một lý do:** bộ giải mã không bộ nhớ, khi dừng đúng lúc, mạnh hơn tôi nghĩ. Nó nháp trung bình 6,0 token, và nút hedge cứu được 97% số vòng có token sai. **Phần lợi của bộ nhớ để dùng trong bài là 1,99 lần [1,96; 2,02]**, thay cho 2,66 của phiên 12. Bộ nhớ bớt 68% số lượt drafter (89,4 → 28,2 trên 100 token) và 24% số lượt target (14,8 → 11,3).

**Giá của reference rule là 2,9% [2,5; 3,4],** vượt mức 0–2,4% mà kịch bản dự kiến. P194 bác giả thuyết ghi ở phiên 12 rằng nguyên nhân là hằng số đo trên quá ít câu: đo trên 80 câu làm bản nháp dài hơn (9,49 → 9,72 token) nhưng không nhanh hơn.

**Phân tích thêm, không đăng ký trước.** Selection và `tuned64_cost` cần số lượt drafter gần bằng nhau (28,2 và 28,4 trên 100 token). Phần chậm nằm ở lượt target: mỗi vòng chỉ được 8,82 token, luật cũ được 9,32.

- 0,32 token đến từ bản nháp ngắn hơn (9,49 so với 10,03 token).
- 0,19 token đến từ nút hedge yếu hơn. Hedge đọc từ logits chỉ thêm được 0,45 token mỗi vòng; hedge nuôi trong các lượt drafter của luật cũ thêm được 0,64.

Hedge kiểu cũ dùng chỗ trong lượt của drafter nên phụ thuộc chính sách được rút, vì thế không dùng được với reference rule. Phần này là giá phải trả để bản nháp độc lập với chính sách.

**Điểm cố định có ích:** `mimirx64_cost` nhanh hơn bản cố định tinh chỉnh 0,8%, CI không chứa 1. Đây là cấu hình nhanh nhất của phiên (52,0 token mỗi giây). Mức lợi lặp lại phiên 9 (1,009 [1,006; 1,011], luật dừng theo token). Lợi nhỏ, và trên Llama (phiên 10) là 1,004 [0,999; 1,010].

Tổng sổ: đăng ký 196 mục, đã chấm 181, 162 đứng.

## Phiên Kaggle 14 và 15: kịch bản 11 và phần B của kịch bản 10 (P198–P230, ghi 29/12/2026 trước khi chạy)

Theo kịch bản bản 7 (29/12/2026). Chương trình `scripts/mimir_packs.py`, chấm `scripts/mimir_score11.py`. Tỉ số tốc độ là tổng ms mỗi token, CI 95% bootstrap ghép cặp theo câu; "khoảng" là khoảng của ước lượng điểm. Chỉ so các cấu hình trong cùng một gói.

- **Phiên 14, gói A** (Qwen 1.5B → 7B, 300 câu holdout, reference rule): thêm bộ nhớ vào bộ giải mã đang thiếu nó, A1–A10.
- **Phiên 14, gói L** (kịch bản 10 phần B trên T4; Llama 1B → 8B, 200 câu toán): 9 cấu hình. Không có DFlash, phần đó chỉ chạy trên GB10.
- **Phiên 15, gói B** (300 câu holdout): giá của reference rule, B1–B9, cộng B10 và B11 là MimirDraft dùng luật của B6 và B7.
- **Phiên 15, gói C** (300 câu holdout): bộ nhớ có hại, C1–C8, cộng C0 làm mốc (tinh chỉnh tay với kho thường).

**Lựa chọn khi cài đặt, để đọc kết quả cho đúng:**

- *A2 và A7 là cùng một cấu hình* (bộ nhớ đủ, chạy một mình, hằng số đo trên chính nó). Giữ cả hai: chênh giữa chúng cho biết nhiễu của phép đo.
- *"4 nguồn vô ích"* trong A4 và A5 thay cho mọi bộ nhớ khác, kể cả output các câu trước. Các nguồn này giữ đúng ngữ cảnh nhưng token kế tiếp lấy ngẫu nhiên trong cùng văn bản, nên thỉnh thoảng vẫn đúng.
- *Hằng số:* A1, A3, A5 dùng bộ `nomem` của phiên 13. A6, A8, A10 dùng chung bộ đo trên A6. Các bản khác đo trên chính nó, 20 câu ngoài holdout, bỏ 4 câu đầu. Llama không còn câu nào ngoài tập đo, nên dùng 20 câu hỏi của kho và bỏ lời giải của chúng khỏi kho khi đo.
- *Target không chạy lại* trong các gói Qwen. Output của target ở phiên 12 và 13 giống nhau trên cả 300 câu và được dùng làm chuẩn để kiểm lossless.
- *Số nút thêm ở target* chọn giữa 8, 16, 32 trên 60 câu ngoài holdout, trước khi holdout chạy. Giữ 16 trừ khi mức khác nhanh hơn ít nhất 0,5%.
- *Ba nguồn có thật* (`configs/mimir_sources.json.gz`, 3.000 văn bản mỗi nguồn, dựng bằng `scripts/mimir_sources.py`, không gọi model): lời giải của Llama-3.1-8B cho các câu toán của kho; mã của kho với tên hàm đổi và cú pháp Python 2; lời giải toán của kho viết lại thành văn bản thường, không LaTeX, không Markdown.

| # | Dự đoán | Hỏng khi |
|---|---|---|
| P198 | A3 nhanh hơn A1 1,65–1,82 lần (phát lại trên bản nháp phiên 13: 1,75), cận dưới > 1 | Ngoài khoảng |
| P199 | A5 so với A1: 1,04–1,13 (phát lại: 1,09), cận dưới > 0,99 | Ngoài khoảng |
| P200 | A2 nhanh hơn A1 1,90–2,08 lần, và nhanh hơn A3 hơn 5% (cận dưới). A3 giữ bản nháp của bộ không có bộ nhớ, nên không dài thêm được khi có bộ nhớ | Ngoài khoảng |
| P201 | A4 so với A1: 0,98–1,10 | Ngoài khoảng |
| P202 | A7 so với A6: 1,06–1,18, cận dưới > 1 | Ngoài khoảng |
| P203 | A8 so với A6: 1,06–1,18, cận dưới > 1 | Ngoài khoảng |
| P204 | A9 so với A6: 0,90–1,00 | Ngoài khoảng |
| P205 | A10 so với A6: 0,985–1,05, cận dưới > 0,99 | Ngoài khoảng |
| P206 | Số lượt target mỗi token của A3, A5 so với A1 và của A8, A10 so với A6 lệch không quá 0,5%; ít nhất 97% số vòng có bản nháp giống hệt | Một cặp lệch hơn |
| P207 | A7 so với A2: 0,99–1,01 | Ngoài khoảng |
| P208 | Bốn bản selection của gói A: phép rút đúng công thức, nằm trong cận, chi phí thật hơn chính sách tốt nhất ≤ 1,5% | Một bản vi phạm |
| P209 | Gói A: mọi chỗ lệch output và bản nháp là hòa điểm (chênh logit ≤ 0,125) | Một chỗ vượt |
| P210 | Llama: selection nhanh hơn Token Recycling 1,62–1,88 lần, và cận dưới so với cả hai baseline công khai ≥ 1,05 | Ngoài khoảng |
| P211 | Llama: selection nhanh hơn cùng drafter không bộ nhớ 1,40–1,80 lần | Ngoài khoảng |
| P212 | Llama, bỏ kho và output các câu trước: vẫn nhanh hơn Token Recycling 1,42–1,78 lần, cận dưới ≥ 1,05 | Ngoài khoảng |
| P213 | Llama: selection so với bản cố định dùng luật chi phí 0,95–1,00 | Ngoài khoảng |
| P214 | Llama, thêm 4 nguồn vô ích: selection nhanh hơn bản cố định, cận dưới > 1,03 | Cận dưới ≤ 1,03 |
| P215 | Gói L: lossless tới hòa điểm, phép rút đúng công thức và nằm trong cận | Vi phạm |
| P216 | B5 so với B1: 0,955–0,985 (phiên 12 và 13: selection 0,971) | Ngoài khoảng |
| P217 | B3 so với B1: 0,965–1,000, và B4 so với B1: 0,965–1,005 | Một tỉ số ngoài khoảng |
| P218 | B6 so với B5 (κ theo văn bản): 0,99–1,01 | Ngoài khoảng |
| P219 | B7 so với B6 (thêm bộ nhớ ở target): 1,005–1,040 | Ngoài khoảng |
| P220 | B2 so với B1: 1,000–1,035 | Ngoài khoảng |
| P221 | B10 so với B6 và B11 so với B7: 0,985–1,01; bản nháp giống hệt ở ít nhất 97% số vòng | Một điều sai |
| P222 | B8 so với B1: 0,95–1,005 | Ngoài khoảng |
| P223 | B9 so với B5 (điểm cố định, luật mới): 1,00–1,02 | Ngoài khoảng |
| P224 | Gói B: lossless tới hòa điểm, phép rút đúng công thức và nằm trong cận | Vi phạm |
| P225 | C1 so với C0: 0,87–0,93 (phiên 12: 0,90) | Ngoài khoảng |
| P226 | C2 nhanh hơn C1 1,04–1,12 lần, dù C1 chính là tham chiếu của nó | Ngoài khoảng |
| P227 | C6, C7, C8 so với C0: đều ≥ 0,985 | Một bản thấp hơn |
| P228 | C3, C4, C5 so với C0: 0,970–1,000. Phát lại trên bản nháp phiên 13: mỗi nguồn có thật chỉ thêm 2,2–2,7% lượt drafter cho bản cố định, trong khi 4 nguồn vô ích thêm khoảng 12% | Một bản ngoài khoảng |
| P229 | Gói C: phép rút đúng công thức và nằm trong cận; cùng tham chiếu thì ít nhất 97% số vòng có bản nháp giống hệt | Vi phạm |
| P230 | Gói C: lossless tới hòa điểm | Một chỗ vượt |

**Ngưỡng của kịch bản, đọc riêng với dự đoán:** cận dưới của A3/A1 và A8/A6 > 1; A5 không chậm hơn A1 quá 1% và A10 không chậm hơn A6 quá 1%; Llama: selection so với baseline công khai mạnh nhất có cận dưới ≥ 1,05; bản khắc phục của gói B chỉ được nhận nếu nhanh hơn B5 ít nhất 1%. Báo cả mười cấu hình của gói A dù kết quả thế nào.

**Bộ nhớ máy chủ, đo trước trên CPU:** một bộ MimirDraft với kho giữ 0,57 GiB; thêm 4 nguồn vô ích là 3,1 GiB (kịch bản ước 0,7 và 3,1). Phiên 14 đo lại trên Kaggle và ghi vào `memory.json`.

Tổng sổ: đăng ký 229 mục (P1–P230, không có P72).

## Phiên Kaggle 16: gói A2, gói D và phần "nếu còn giờ" (P231–P248, ghi 30/12/2026 trước khi chạy)

Theo kịch bản bản 9 (30/12/2026). Cùng chương trình `scripts/mimir_packs.py` và bộ chấm `scripts/mimir_score11.py` với phiên 14 và 15. Qwen 1.5B → 7B, T4 ×2, 300 câu holdout, thứ tự chạy M → D → R để nếu hết giờ thì chỉ mất phần không bắt buộc.

- **Gói M** (A2 của kịch bản, M1–M8): kho tốt đến cùng nguồn xấu.
- **Gói D**: target và MimirDraft của phiên 12, tối đa 1.024 token; chấm đúng/sai; tính lại logit bằng FP32 ở chỗ output lệch.
- **Gói R** (100 câu holdout đầu): 200 vòng của M5, mỗi chính sách nháp thật từ cùng một trạng thái; rồi M5 với 3 thứ tự câu × 3 seed của phép rút.

**Lựa chọn khi cài đặt:**

- *4 nguồn nhiễu* sinh lại bằng noise = 4, seed = 1 trên kho 6.032 văn bản, như phiên 12. *4 nguồn thật không liên quan* lấy từ `mimirdraft-noise-sources.zip`, đúng thứ tự: câu trả lời hội thoại, bản tóm tắt, bài báo, câu hỏi hội thoại (`configs/mimir_unrelated.json.gz`; 160, 80, 80, 160 văn bản). Ba nguồn đầu trùng nguyên văn với dữ liệu Spec-Bench trong repo.
- *Hằng số:* M1 đo riêng và dùng chung cho M3, M5–M8; M2 và M4 đo riêng trên chính nó.
- *M8 có sáu chính sách như kịch bản ghi, nhưng chỉ năm bản khác nhau:* khi không có nguồn mới, bản tinh chỉnh tay trong năm chính sách trùng với M1.
- *Chấm câu trả lời* (`scripts/mimir_quality.py`): toán lấy `\boxed{}` cuối; không có thì lấy công thức cuối (MATH-500) hoặc số trong câu cuối, ưu tiên số không có trong đề. Code lấy khối mã đầu tiên có hàm cần viết, chỉ giữ import, định nghĩa và phép gán, rồi chạy test gốc. Đáp án lấy từ kho gốc của từng bộ và khớp với đề của cả 300 câu. Trên output 256 token đã có, bộ chấm cho target đúng 115/300, bằng số trong kịch bản.
- *FP32:* nạp từng lớp từ checkpoint, nên chạy được trên T4. Logit FP16 tính lại trên cùng đoạn đầu.

**Phát lại trước trên bản nháp phiên 13** (tham chiếu ở đó có kho, nên không phải bản nháp của M1), lượt drafter so với bản tinh chỉnh không kho: dùng hết nguồn nhiễu −3,8%; bật/tắt −3,7%; learned weights + điểm cố định −20,8%; MimirDraft −20,6%; với nguồn thật không liên quan, bật/tắt −18,6% và MimirDraft −21,8%; không nguồn mới −0,6%.

| # | Dự đoán | Hỏng khi |
|---|---|---|
| P231 | M2 so với M1: 0,95–1,06 | Ngoài khoảng |
| P232 | M3 so với M1: 0,98–1,04 | Ngoài khoảng |
| P233 | M4 so với M1: 1,07–1,18 | Ngoài khoảng |
| P234 | M5 so với M1: 1,07–1,16, cận dưới > 1 | Ngoài khoảng |
| P235 | M5 nhanh hơn M2 và M3: hai cận dưới > 1 | Một cận ≤ 1 |
| P236 | M5 so với M4: 0,97–1,02. Đây là điều kiện khó nhất của kịch bản (≥ 0,99) | Ngoài khoảng |
| P237 | M6 so với M1: 1,05–1,15; M7 so với M1: 1,06–1,17 | Một tỉ số ngoài khoảng |
| P238 | M7 so với M6: 0,995–1,04 | Ngoài khoảng |
| P239 | M8 so với M1: 0,985–1,01 | Ngoài khoảng |
| P240 | Năm bản selection: phép rút đúng công thức và nằm trong cận; lượt target mỗi token lệch M1 ≤ 0,5%; ≥ 97% số vòng có bản nháp giống hệt M1 | Một điều sai |
| P241 | Gói M lossless tới hòa điểm (chênh logit ≤ 0,125) | Một chỗ vượt |
| P242 | Gói D: target sinh trung bình 330–600 token mỗi câu và bị cắt ≤ 30/300 câu | Ngoài khoảng |
| P243 | Số câu đúng của target và MimirDraft chênh nhau ≤ 6 | Chênh hơn |
| P244 | MimirDraft nhanh hơn target 3,0–3,9 lần ở độ dài này (256 token: 3,12) | Ngoài khoảng |
| P245 | Gói D lossless tới hòa điểm, phép rút đúng công thức và nằm trong cận | Vi phạm |
| P246 | Ở chỗ lệch, FP32 chọn một trong hai token đang tranh nhau ≥ 95% số lần, và chọn token của target 30–70% số lần | Một điều sai |
| P247 | Số lượt phát lại bằng số lượt nháp thật ở ≥ 97% số cặp (vòng, chính sách) | Dưới 97% |
| P248 | Chín lần chạy M5: lượt drafter trên 100 token chênh nhau ≤ 2,5% | Chênh hơn |

**Ngưỡng của kịch bản, đọc riêng với dự đoán:** cận dưới của M5/M2 và M5/M3 > 1, và M5 không chậm hơn M4 quá 1%. Báo đủ tám cấu hình dù kết quả thế nào. Gói D và R không có ngưỡng.

**Đo trước trên CPU, một luồng:** lập chỉ mục kho mất khoảng 2,7 giây, 4 nguồn vô ích 24,5 giây, 4 nguồn thật 0,13 giây. Bộ nhớ một bộ MimirDraft: 0,57 GiB (kho), 3,1 GiB (thêm 4 nguồn vô ích), 0,76 GiB (thêm 4 nguồn thật).

Tổng sổ: đăng ký 247 mục (P1–P248, không có P72).

## Kết quả phiên 14 và 15 (T4 ×2, commit `fc56d60`, chấm 30/12/2026)

Dữ liệu và bảng đầy đủ: `experiments/mimir_session14/`, `experiments/mimir_session15/`. Cả hai phiên chạy đủ câu trong một lần. Chấm lại từ dữ liệu thô cho cùng kết quả với Kaggle. **29/33 đứng; hỏng P205, P206, P219, P220.**

| # | Kết quả | Số đo |
|---|---|---|
| P198 | đứng | A3 so với A1: 1,797 [1,770; 1,824] |
| P199 | đứng | A5 so với A1: 1,115 [1,109; 1,120] |
| P200 | đứng | A2 so với A1: 2,004 [1,976; 2,032]; so với A3: 1,115 [1,107; 1,123] |
| P201 | đứng | A4 so với A1: 1,093 [1,087; 1,098] |
| P202 | đứng | A7 so với A6: 1,126 [1,117; 1,136] |
| P203 | đứng | A8 so với A6: 1,092 [1,084; 1,100] |
| P204 | đứng | A9 so với A6: 0,905 [0,900; 0,911] |
| P205 | **hỏng** | A10 so với A6: 0,983 [0,980; 0,987], dự đoán 0,985–1,05. **Cũng là ngưỡng của kịch bản (không chậm quá 1%): không đạt** |
| P206 | **hỏng** | Lượt target lệch ≤ 0,13% ở cả bốn cặp (đứng), nhưng bản nháp giống hệt chỉ 94,7–94,9% ở A8 và A10 (dự đoán ≥ 97%); mọi chỗ lệch là hòa điểm, chênh logit ≤ 0,031 |
| P207 | đứng | A7 so với A2 (cùng cấu hình): 1,001 [1,000; 1,003] |
| P208 | đứng | Hơn chính sách tốt nhất 0,05–0,69%, đều trong cận |
| P209 | đứng | 235 chỗ lệch output, chênh logit lớn nhất 0,063 |
| P210 | đứng | Llama, selection so với Token Recycling 1,760 [1,726; 1,793]; so với SuffixDecoding + kho 2,028 [1,988; 2,067] |
| P211 | đứng | So với drafter không bộ nhớ: 1,671 [1,646; 1,695] |
| P212 | đứng | Bỏ kho, so với Token Recycling: 1,639 [1,609; 1,669] |
| P213 | đứng | So với cố định tinh chỉnh, luật chi phí: 0,971 [0,965; 0,979] |
| P214 | đứng | Thêm 4 nguồn vô ích, so với cố định: 1,066 [1,059; 1,074] |
| P215 | đứng | Lossless tới hòa điểm; phép rút đúng và trong cận |
| P216 | đứng | B5 so với B1: 0,978 [0,973; 0,983] |
| P217 | đứng | B3 so với B1: 0,981 [0,977; 0,985]; B4 so với B1: 1,000 [0,996; 1,004] |
| P218 | đứng | B6 so với B5: 1,001 [0,997; 1,005] |
| P219 | **hỏng** | B7 so với B6: 1,113 [1,106; 1,121], dự đoán 1,005–1,040 |
| P220 | **hỏng** | B2 so với B1: 1,104 [1,096; 1,112], dự đoán 1,000–1,035 |
| P221 | đứng | B10 so với B6 0,994; B11 so với B7 0,995; bản nháp giống hệt 98,4% và 98,0% |
| P222 | đứng | B8 so với B1: 0,987 [0,983; 0,992] |
| P223 | đứng | B9 so với B5: 1,010 [1,006; 1,014] |
| P224 | đứng | 306 chỗ lệch output, chênh logit lớn nhất 0,063 |
| P225 | đứng | C1 so với C0: 0,902 [0,896; 0,907] |
| P226 | đứng | C2 so với C1: 1,074 [1,069; 1,080] |
| P227 | đứng | C6, C7, C8 so với C0: 0,995; 0,996; 0,997 |
| P228 | đứng | C3, C4, C5 so với C0: 0,997; 0,996; 0,994 |
| P229, P230 | đứng | Trong cận; bản nháp giống hệt ≥ 97,9%; 202 chỗ lệch output, chênh logit lớn nhất 0,063 |

**Bộ nhớ ở target (P219, P220) lợi gấp nhiều lần dự đoán.** Số nút được chọn trên câu ngoài holdout là 32 (18,66; 18,43; 17,99 ms mỗi token với 8, 16, 32 nút), tức mức lớn nhất đã thử, nên mức tốt nhất có thể còn cao hơn. Với luật của B7, một lượt target đắt thêm 9 ms (81,4 → 90,4) nhưng mỗi vòng được 10,38 token thay cho 9,10. Thời gian dựng cây (0,93 ms mỗi vòng) đã tính vào. MimirDraft đủ hai phần (B11) đạt 54,3 token/giây: nhanh hơn B5 1,108 [1,100; 1,117], nhanh hơn B1 1,084 [1,076; 1,091]. Đối thủ công bằng của nó là B2, cũng có bộ nhớ ở target nhưng không có bảo đảm: 0,982 [0,978; 0,986]. Phần lợi 11% vì vậy không phải của selection.

**Giá của bảo đảm nằm ở hedge, không ở hằng số.** Đổi sang hằng số: 1,000. Đọc hedge từ chuỗi: 0,981. Cả hai: 0,978. κ theo văn bản không lấy lại được phần này (1,001) nhưng bỏ được bước đo κ.

**Vì sao A10 chậm hơn A6 (phân tích thêm, không đăng ký trước).** Số lượt gần như bằng nhau (drafter 35,28 và 35,11 trên 100 token; target bằng nhau). Chậm vì mỗi lượt drafter đắt hơn: 37,67 so với 36,86 ms. Dựng cây có nguồn vô ích lâu hơn (0,72 so với 0,33 ms mỗi lượt), và ít lượt không có cây hơn (4,9% so với 9,2%; lượt không cây rẻ hơn khoảng 6 ms). Phép rút theo số lượt không thấy phần này; rút theo thời gian c·V như A3 và A5 thì thấy một phần.

**Bốn nguồn "vô ích" vẫn có ích khi chưa có gì:** A4 nhanh hơn A1 9%.

**Ba nguồn thật ở gói C gần như vô hại** (chậm 0,3–0,6%), nên chúng không cho thấy khác biệt giữa bản cố định và MimirDraft.

Tổng sổ: đăng ký 247 mục, đã chấm 214, 191 đứng.

## Kết quả phiên 16 (Qwen, T4 ×2, commit `0cd37f2`, chấm 30/12/2026)

Dữ liệu và bảng đầy đủ: `experiments/mimir_session16/` (có `quality.csv` và `divergence.csv`). Chạy đủ cả ba gói trong một lần; chấm lại từ dữ liệu thô cho cùng kết quả với Kaggle. **16/18 đứng; hỏng P236 và P240.**

| # | Kết quả | Số đo |
|---|---|---|
| P231 | đứng | M2 so với M1: 1,015 [1,008; 1,022] |
| P232 | đứng | M3 so với M1: 0,980 [0,974; 0,987], sát mép dưới 0,98 |
| P233 | đứng | M4 so với M1: 1,110 [1,101; 1,119] |
| P234 | đứng | M5 so với M1: 1,072 [1,065; 1,080] |
| P235 | đứng | M5 so với M2: 1,056 [1,049; 1,064]; so với M3: 1,094 [1,087; 1,100] |
| P236 | **hỏng** | M5 so với M4: 0,966 [0,961; 0,971], dự đoán 0,97–1,02. **Cũng là ngưỡng của kịch bản (không chậm quá 1%): không đạt** |
| P237 | đứng | M6 so với M1: 1,071 [1,063; 1,079]; M7 so với M1: 1,084 [1,076; 1,092] |
| P238 | đứng | M7 so với M6: 1,012 [1,009; 1,016] |
| P239 | đứng | M8 so với M1: 0,996 [0,994; 0,998] |
| P240 | **hỏng** | Lượt target lệch M1 ≤ 0,19%, phép rút đúng và trong cận (đứng), nhưng bản nháp giống hệt chỉ 95,2–97,5% (dự đoán ≥ 97%); mọi chỗ lệch là hòa điểm, chênh logit ≤ 0,031 |
| P241 | đứng | 171 chỗ lệch output, chênh logit lớn nhất 0,031 |
| P242 | đứng | Target sinh trung bình 393 token, bị cắt 7/300 câu |
| P243 | đứng | Đúng 223/300 (target) và 224/300 (MimirDraft); khác nhau ở 3 câu |
| P244 | đứng | Nhanh hơn target 3,183 lần [3,132; 3,235] |
| P245 | đứng | 34 chỗ lệch output, chênh logit lớn nhất 0,047 |
| P246 | đứng | FP32 chọn token của target 19 lần, của MimirDraft 15 lần, không lần nào chọn token khác |
| P247 | đứng | 9/1.200 cặp (vòng, chính sách) lệch, mỗi lần lệch một lượt |
| P248 | đứng | Lượt drafter trên 100 token chênh 0,8% giữa chín lần chạy; tốc độ chênh 1,1% |

**Vì sao M5 thua M4 (phân tích thêm, không đăng ký trước).** Hai bên dùng gần như cùng một chính sách (M5 rút `mimirx` ở 92% số vòng), và số lượt target gần bằng nhau. Khác ở chỗ dừng: M4 dừng khi lượt của chính nó kết thúc, còn M5 phải dừng ở chỗ lượt của M1 kết thúc, nên lượt drafter cuối thường bị bỏ dở. Mỗi lượt drafter của M5 được 3,62 token, của M4 được 3,86. Phát lại không thấy phần này vì nó chấm cả hai trên cùng một bản nháp. Đây cũng là lý do A2 nhanh hơn A3 và A7 nhanh hơn A8.

**Bật/tắt chậm hơn M1 2%** dù số lượt drafter bằng nhau: công tắc chọn bản có nguồn nhiễu, bản này dựng cây lâu hơn (0,79 so với 0,32 ms mỗi lượt) và ít lượt không cây hơn (3,1% so với 9,3%). Cùng nguyên nhân với A10 ở phiên 14.

**Follow-the-Leader** (tính từ `V`, không chạy GPU): 25.888, 21.705, 22.249, 21.444 và 25.931 lượt cho M3, M5, M6, M7, M8; phép rút: 25.870, 21.734, 22.250, 21.473 và 25.940. Hai cách ngang nhau trên dữ liệu này; chỉ phép rút có cận trong định lý.

**Chất lượng output:** GSM8K 68/75 cả hai; MATH-500 51 và 52/75; HumanEval 44/50 cả hai; MBPP 60/100 cả hai. Bảy câu bị cắt ở 1.024 token đều thuộc MATH-500.

**Lập chỉ mục trên Kaggle, một luồng CPU:** kho 3,4 giây; 4 nguồn vô ích 20,5 giây; 4 nguồn thật không liên quan 0,17 giây.

Tổng sổ: đăng ký 247 mục, đã chấm 232, 207 đứng.

## Phiên Kaggle 17: kịch bản 12, tham chiếu thay đổi và bộ nhớ ở target (P249–P262, ghi 31/12/2026 trước khi chạy)

Theo kịch bản bản 10 (31/12/2026). Gói N của `scripts/mimir_packs.py`, chấm bằng `scripts/mimir_score11.py`. Qwen 1.5B → 7B, T4 ×2, 300 câu holdout, mười cấu hình xen kẽ trong một phiên.

**Đã cài:**

- *Chọn tham chiếu:* đầu mỗi vòng, chính sách có tổng V nhỏ nhất tới lúc đó; bằng nhau thì lấy chính sách đứng trước. Vòng đầu dùng chính sách đầu danh sách.
- *ȳ riêng cho từng chính sách:* khi một bản nháp s token được chốt, ȳ_k cập nhật V_k lần với s/V_k. Trong lúc nháp, luật dừng bắt đầu từ ȳ của tham chiếu và cập nhật tạm; giá trị tạm bỏ đi khi hết vòng.
- *κ theo văn bản* với số lượt của tham chiếu trong vòng. *32 nút ở target* mọc từ bộ nhớ của tham chiếu trong vòng.
- N2 đến N10 dùng chung hằng số `scored_noisy`. N1 là M1 của phiên 16, κ cố định.

**Thêm ngoài kịch bản:** N10 là N1 có 32 nút ở target, cùng hằng số và luật với N6 nên phải ra đúng bản nháp của N6. Nó tách phần lợi của bộ nhớ ở target khỏi phần lợi của selection.

**Kiểm trước khi tính giờ:** N7 với ba seed của phép rút trên 20 câu ngoài holdout, rồi dựng lại trạng thái chỉ từ log (mọi V và tham chiếu phải trùng). Trên model nhỏ chạy CPU, ba seed cho bản nháp, output, V, ȳ và dãy tham chiếu giống hệt nhau, và ép tham chiếu luôn là M1 thì N4, N7 trùng N3, N6 (`tests/test_mimir12.py`). Trên GPU, FP16 có thể làm lệch ở chỗ hòa điểm, như phiên 16.

**Tính trước trên log của phiên 15 và 16** (bản nháp sinh với tham chiếu cố định, nên chỉ là ước lượng): với kho và 4 nguồn nhiễu (M5), luật mới đổi tham chiếu 8 lần, lần cuối ở vòng 266/8.447, rồi giữ learned weights có điểm cố định. Với chỉ kho (B11), tham chiếu là bản tinh chỉnh ở 99,8% số vòng. Lý do: bản nháp dừng đúng chỗ lượt của tham chiếu kết thúc, nên chỉ tham chiếu không có lượt bị bỏ dở. Learned weights có điểm cố định cần ít hơn bản tinh chỉnh 1,9% lượt khi chạy một mình (B9 so với B5), nhưng nhiều hơn 0,5–0,8% khi phát lại trên bản nháp của bản tinh chỉnh (B10, B11). Vì vậy tôi không đồng ý với dự đoán N9 nhanh hơn N8 1%.

| # | Dự đoán | Hỏng khi |
|---|---|---|
| P249 | N2 so với N1: 1,08–1,14 | Ngoài khoảng |
| P250 | N3 so với N1: 1,05–1,09 | Ngoài khoảng |
| P251 | N4 so với N3: 1,01–1,06, cận dưới > 1 | Ngoài khoảng |
| P252 | N4 so với N2: 0,97–1,01 | Ngoài khoảng |
| P253 | N5 so với N2: 1,07–1,13 | Ngoài khoảng |
| P254 | N7 so với N6: 1,01–1,13, cận dưới > 1 | Ngoài khoảng |
| P255 | N7 so với N5: 0,97–1,01 (kịch bản đòi ≥ 0,99) | Ngoài khoảng |
| P256 | N9 so với N8: 0,99–1,007 (kịch bản dự đoán khoảng 1,01) | Ngoài khoảng |
| P257 | N10 so với N1: 1,03–1,12 | Ngoài khoảng |
| P258 | N7 so với N10: 1,06–1,18, cận dưới > 1,04 | Ngoài khoảng |
| P259 | N4 và N7: đổi tham chiếu ≤ 60 lần, learned weights (hai bản) làm tham chiếu ≥ 90% số vòng; N9: bản tinh chỉnh làm tham chiếu ≥ 90% số vòng | Một điều sai |
| P260 | Phép rút và dãy tham chiếu đúng công thức, số lượt kỳ vọng trong cận; N6 so với N10: bản nháp giống hệt ≥ 94% số vòng, lượt target lệch ≤ 0,5% | Một điều sai |
| P261 | Lossless tới hòa điểm (chênh logit ≤ 0,125) | Một chỗ vượt |
| P262 | N7 với ba seed: ≥ 85% số vòng giống hệt nhau, và chỗ lệch đầu tiên là hòa điểm nếu là chỗ khác token | Một điều sai |

Điều kiện “đạt khi” của kịch bản được chấm riêng trong `report.md`.

### Kết quả phiên 17 (31/12/2026): 13/14 đứng, hỏng P262

Dữ liệu: `experiments/mimir_session17/`, code `05767fe`, 300/300 câu. Chấm lại từ dữ liệu thô khớp hoàn toàn với bản chấm trên Kaggle. Bốn điều kiện “đạt khi” của kịch bản đều đạt.

| | token/giây | lượt drafter /100 | lượt target /100 | so với N1 |
|---|---|---|---|---|
| N1 | 44,46 | 35,26 | 11,45 | – |
| N2 | 49,33 | 28,47 | 10,98 | 1,109 [1,100; 1,119] |
| N3 | 47,74 | 29,17 | 11,62 | 1,074 [1,066; 1,083] |
| N4 | 49,32 | 28,46 | 10,99 | 1,109 [1,100; 1,119] |
| N5 | 54,06 | 23,39 | 9,68 | 1,216 [1,203; 1,229] |
| N6 | 50,65 | 25,09 | 10,70 | 1,139 [1,130; 1,149] |
| N7 | 53,89 | 23,45 | 9,68 | 1,212 [1,200; 1,226] |
| N8 | 55,44 | 23,56 | 9,64 | 1,247 [1,234; 1,260] |
| N9 | 55,49 | 23,52 | 9,64 | 1,248 [1,236; 1,262] |
| N10 | 47,30 | 30,30 | 10,70 | 1,064 [1,057; 1,071] |

- **Tham chiếu thay đổi xóa khoảng cách của phiên 16.** N4 so với N3: 1,033 [1,028; 1,038]; N4 so với N2: 1,000 [0,998; 1,002]; N7 so với N5: 0,997 [0,994; 1,000]; N7 so với N6: 1,064 [1,057; 1,072].
- **N9 ngang N8** (1,001 [0,999; 1,003]), như P256; kịch bản dự đoán khoảng 1,01. Bản tinh chỉnh làm tham chiếu 7.090/7.092 vòng.
- **Tham chiếu ổn định rất sớm.** N4 đổi 3 lần, lần cuối ở vòng 4; N7 đổi 3 lần, lần cuối ở vòng 7; sau đó luôn là learned weights có điểm cố định.
- **Bộ nhớ ở target:** N5 so với N2 1,096; N7 so với N4 1,093; N10 so với N1 1,064 (bộ nhớ của N1 không có kho). Trừ phần này, N7 vẫn hơn N10 1,139 [1,127; 1,153].
- **4 nguồn nhiễu còn làm mất thời gian CPU, không làm tăng số lượt:** N7 cần 23,45 lượt, N9 23,52, nhưng một lượt drafter mất 39,5 ms thay cho 37,3 (dựng cây ở target 3,60 ms mỗi vòng so với 0,94).
- **P262 hỏng:** chỉ 264/426 và 259/426 vòng giống hệt seed đầu (dự đoán ít nhất 85%). Chỗ lệch đầu tiên là hòa điểm (chênh logit 0,031) ở câu đầu tiên. Tham chiếu là chính sách có học, nên một token khác làm trọng số khác đi đôi chút và ảnh hưởng các vòng sau; ngưỡng 85% lấy từ tham chiếu không học. Trên model nhỏ chạy CPU các seed trùng tuyệt đối. Dựng lại từ log cho đúng mọi V và tham chiếu.
- Lossless tới hòa điểm: 262 chỗ lệch output, chênh logit lớn nhất 0,0625. Câu đúng 116–117/300 ở cả mười cấu hình (output cắt ở 256 token).

Tổng sổ sau phiên 17: đăng ký 277 mục (P1–P278, không có P72), đã chấm 246, 220 đứng.

## GB10: kịch bản 10 và kịch bản 12 (P263–P278, ghi 31/12/2026 trước khi chạy)

Chạy bằng `scripts/mimir_gb10_select.py`: phần A (gói G, Qwen, 300 câu holdout), phần B (gói H, Llama, 200 câu toán, có DFlash), phần C (gói N như phiên 17, so output với target của phần A).

**So với kịch bản 10, gói G và H thêm ba cấu hình:** cấu hình N9 của kịch bản 12 (tham chiếu thay đổi, 32 nút ở target), bản đó bỏ kho và output các câu trước, và bản cố định tinh chỉnh theo luật chi phí có 32 nút ở target. Nhờ vậy, nếu kịch bản 12 thành cấu hình chính thì không phải chạy lại GB10. Hai cấu hình thêm 4 nguồn vô ích chạy cả ở Llama.

| # | Phần | Dự đoán | Hỏng khi |
|---|---|---|---|
| P263 | A | MimirDraft (selection) nhanh hơn phương pháp công khai mạnh nhất 1,8–2,2 lần, cận dưới ≥ 1,05 | Ngoài khoảng |
| P264 | A | So với cố định tinh chỉnh theo luật chi phí: 0,95–1,00 | Ngoài khoảng |
| P265 | A | Thêm 4 nguồn vô ích, nhanh hơn cố định tinh chỉnh: cận dưới > 1,03 | Cận dưới ≤ 1,03 |
| P266 | A | 32 nút ở target cho bản cố định tinh chỉnh: 1,05–1,17 | Ngoài khoảng |
| P267 | A | Cấu hình N9 so với MimirDraft (selection): 1,05–1,17 | Ngoài khoảng |
| P268 | A | Lossless tới hòa điểm; phép rút và tham chiếu đúng công thức | Vi phạm |
| P269 | B | MimirDraft (selection) so với DFlash 1,28–1,48, cận dưới so với phương pháp mạnh nhất ≥ 1,05 | Ngoài khoảng |
| P270 | B | Bỏ kho, so với DFlash: 1,12–1,42, cận dưới > 1 | Ngoài khoảng |
| P271 | B | Như P265 | Cận dưới ≤ 1,03 |
| P272 | B | Như P266 | Ngoài khoảng |
| P273 | B | Như P267 | Ngoài khoảng |
| P274 | B | Như P268 | Vi phạm |
| P275 | C | N4 so với N3 và N7 so với N6: hai cận dưới > 1 | Một cận ≤ 1 |
| P276 | C | N7 so với N5: 0,97–1,01 | Ngoài khoảng |
| P277 | C | N10 so với N1: 1,03–1,15; N7 so với N10: cận dưới > 1,03 | Một điều sai |
| P278 | C | Như P268 | Vi phạm |

Câu trả lời của model không chấm trên máy GB10, vì chấm code nghĩa là chạy chương trình model viết trên máy của người khác. File kết quả giữ nguyên văn để chấm sau.

Tổng sổ: đăng ký 277 mục (P1–P278, không có P72), đã chấm 232, 207 đứng.

### Kết quả GB10 (chạy 31/12/2026, nhận 1/1/2027): 16/16 đứng

Dữ liệu: `experiments/gb10_select/`, code `ed1f1f2`, đủ 300 + 200 + 300 câu, khoảng 14 giờ. Chấm lại từ dữ liệu thô khớp hoàn toàn với bản chấm trên máy GB10. Mười điều kiện “đạt khi” của kịch bản 10 và 12 đều đạt.

| token/giây | Qwen 1.5B → 7B, 300 câu | Llama 1B → 8B, 200 câu toán |
|---|---|---|
| Target một mình | 12,73 | 13,58 |
| SuffixDecoding + cùng kho | 32,00 | 25,74 |
| Token Recycling | 35,58 | 32,44 |
| DFlash | – | 42,85 |
| Cùng drafter, không bộ nhớ | 34,23 | 36,02 |
| MimirDraft (kịch bản 10) | 64,62 | 59,09 |
| như trên, bỏ kho và output các câu trước | 58,51 | 55,52 |
| MimirDraft (kịch bản 12: tham chiếu thay đổi, 32 nút ở target) | 73,00 | 64,64 |
| như trên, bỏ kho và output các câu trước | 63,75 | 59,48 |
| Cố định tinh chỉnh, luật chi phí | 66,00 | 60,71 |
| Cố định tinh chỉnh, 32 nút ở target | 73,78 | 65,73 |

| Tỉ số, CI 95% | Qwen | Llama |
|---|---|---|
| Kịch bản 10 / phương pháp công khai mạnh nhất (Qwen: Token Recycling, Llama: DFlash) | 1,816 [1,787; 1,847] | 1,379 [1,350; 1,406] |
| Kịch bản 12 / phương pháp công khai mạnh nhất | 2,052 [2,013; 2,092] | 1,509 [1,476; 1,540] |
| Kịch bản 12 bỏ kho / phương pháp công khai mạnh nhất | 1,792 [1,758; 1,826] | 1,388 [1,359; 1,417] |
| Kịch bản 12 / kịch bản 10 | 1,130 [1,122; 1,138] | 1,094 [1,084; 1,104] |
| Kịch bản 12 / cố định tinh chỉnh có 32 nút | 0,990 [0,986; 0,993] | 0,984 [0,977; 0,990] |
| Thêm 4 nguồn vô ích: MimirDraft / cố định tinh chỉnh | 1,085 [1,079; 1,091] | 1,058 [1,050; 1,066] |

**Phần C (kịch bản 12), token/giây:** N1 58,66; N2 64,40; N3 62,88; N4 64,31; N5 72,04; N6 67,89; N7 71,74; N8 73,03; N9 73,03; N10 63,45. N4/N3 1,023 [1,018; 1,027]; N7/N6 1,057 [1,050; 1,063]; N7/N5 0,996 [0,992; 0,999]; N9/N8 1,000 [0,998; 1,001]; N7/N1 1,223 [1,212; 1,235]; N7/N10 1,131 [1,120; 1,142].

- **Lợi trên T4 lặp lại trên GB10:** N7 so với N1 là 1,223 (T4: 1,212), N9 so với N1 là 1,245 (T4: 1,248).
- **Vẫn kém bản cố định tinh chỉnh khi kho tốt:** 1,0% (Qwen) và 1,7% (Llama), cả hai cận trên dưới 1.
- **Hằng số của phần A lệch:** `full`, `bare` và `nomem` đo lúc hiệu chỉnh cao hơn lúc chạy khoảng 22% ở cả hai model (28,8 so với 23,4 ms mỗi lượt drafter; 92,9 so với 75,3 ms mỗi lượt target). Luật dừng chỉ dùng tích tốc độ × ms mỗi lượt, nên một độ chậm chung triệt tiêu: 1,71 token cho `full`, 1,69 cho `scored_noisy` đo đúng. Hằng số của Llama khớp.
- **Ba seed của phép rút:** 272/406 và 223/406 vòng giống hệt seed đầu, như phiên 17 (P262); chỗ lệch đầu tiên có chênh logit 0. Không đăng ký dự đoán cho phần này.
- Lossless tới hòa điểm: 303, 218 và 287 chỗ lệch output, chênh logit lớn nhất 0,0312. Câu đúng của phần A 114–116/300 ở mọi cấu hình, target 115 (output cắt ở 256 token).
- Không có tiến trình GPU lạ trong lúc đo giờ; ms mỗi lượt drafter lệch dưới 1,1% giữa các phần tư của mỗi lần chạy.

Tổng sổ: đăng ký 277 mục (P1–P278, không có P72), đã chấm 262, 236 đứng. Còn chờ GB10: P97–P99, P114 và P132–P135.

## Phiên Kaggle 18: kịch bản 13, gói A và gói B (P279–P301, ghi 1/1/2027 trước khi chạy)

Theo kịch bản bản 12. Gói P (gói A của kịch bản: 32 tập con nguồn) và gói U (gói B: các ô còn thiếu của bảng “thêm nguồn”) trong `scripts/mimir_packs.py`, chấm bằng `scripts/mimir_score11.py`. Qwen 1.5B → 7B, T4 ×2, 300 câu holdout, mười cấu hình mỗi gói, xen kẽ trong một phiên.

**Đã cài:**

- *32 chính sách:* bản tinh chỉnh tay không nguồn mới, và learned weights có điểm cố định trên mỗi tập con khác rỗng của {kho, bốn nguồn kia}. Năm nguồn đầu (câu hỏi, output, bản nháp cũ, token bị loại) luôn có.
- *Rút theo thời gian:* mất mát một vòng là c_k·V_k, c_k là ms mỗi lượt drafter của chính sách k, tầm c̄ = 16·max c − min c (Hệ quả A.18). c_k đo trên 20 câu ngoài holdout (bỏ 4 câu đầu), mỗi số nguồn một chính sách chạy một mình, rồi khớp c = a + b·[có kho] + g·(số nguồn khác), g ≥ 0. P3 vẫn rút theo số lượt như N3.
- *Phát lại 32 chính sách* bằng hai luồng CPU trong lúc target kiểm tra; đo riêng bằng một và hai luồng sau khi chạy xong.
- Tham chiếu thay đổi (P5, P9) là chính sách có tổng c·V nhỏ nhất.
- P2, P3, P6, P7 là N2, N3, N10, N5 của phiên 17; U0, U3 là M1, M7 của phiên 16.

**Thêm ngoài kịch bản:** P10 là learned weights có điểm cố định chỉ với kho, chạy một mình. Nếu phép rút học đúng thì P5 phải gần bằng P10.

**Tính trước bằng CPU trên log cũ** (bản nháp đã ghi, nên chỉ là ước lượng; V của tham chiếu và của bản đủ nguồn trùng log ở mọi vòng). Trên bản nháp của N3, 8.550 vòng: P4/P3 khoảng 1,03; thời gian kỳ vọng hơn tập con tốt nhất 0,26%; cận 1,25% thời gian draft; 88% số vòng chỉ tra kho. Trên bản nháp của N2: bỏ bốn nguồn nhiễu không giảm số lượt (20.970 so với 20.960), chỉ giảm ms mỗi lượt, nên P5/P2 chỉ khoảng 1,02. Trên bản nháp của M7: U5/U3 khoảng 1,018; vượt 0,34%, cận 1,19%; tập con tốt nhất cũng là chỉ kho. Phát lại hai luồng khoảng 18–21 ms mỗi vòng, target kiểm tra khoảng 80 ms.

**Kiểm trên CPU** (`tests/test_mimir13.py`, `tests/test_mimir11.py`): 1, 2 và 5 luồng cho cùng V và cùng trọng số; mỗi tập con chỉ đọc nguồn của nó; bản nháp không phụ thuộc chính sách được rút; dựng lại trạng thái từ log trùng hoàn toàn; 12 câu thật của phiên 17 ra đúng V đã ghi; chạy, dừng, chạy tiếp và chấm cả hai gói trên model nhỏ.

| # | Gói | Dự đoán | Hỏng khi |
|---|---|---|---|
| P279 | A | P2 so với P1: 1,08–1,14; P3 so với P1: 1,05–1,095 | Một tỉ số ngoài khoảng |
| P280 | A | P4 so với P3: 1,01–1,04, cận dưới > 1 | Một điều sai |
| P281 | A | **P5 so với P2: 1,005–1,03, cận dưới > 1** | Một điều sai |
| P282 | A | P10 so với P2: 1,01–1,04; P5 so với P10: 0,985–1,003 | Một tỉ số ngoài khoảng |
| P283 | A | P7 so với P2: 1,07–1,13; P6 so với P1: 1,03–1,10 | Một tỉ số ngoài khoảng |
| P284 | A | P8 so với P6: 1,07–1,14 | Ngoài khoảng |
| P285 | A | P9 so với P7: 1,005–1,04, cận dưới > 1 | Một điều sai |
| P286 | A | P4, P5, P8, P9: cận ≤ 2% thời gian draft của tập con tốt nhất, thời gian kỳ vọng vượt tập con đó ≤ 0,8% | Một cấu hình vượt |
| P287 | A | Số vòng rút đúng bản chỉ tra kho: P4 ≥ 70%; P5, P8, P9 ≥ 50% | Một cấu hình thấp hơn |
| P288 | A | P4, P5, P8, P9: phát lại trung bình ≤ 25 ms mỗi vòng, target chờ trung bình ≤ 0,5 ms mỗi vòng | Một cấu hình vượt |
| P289 | A | Phép rút và dãy tham chiếu đúng công thức, tổng kỳ vọng trong cận; P3, P4 so với P1 và P8 so với P6: lượt target lệch ≤ 0,5%, bản nháp giống hệt ≥ 93% số vòng | Một điều sai |
| P290 | A | Lossless tới hòa điểm (chênh logit ≤ 0,125) | Một chỗ vượt |
| P291 | B | U1 so với U0: 1,03–1,11 | Ngoài khoảng |
| P292 | B | U2 so với U0: 1,09–1,15 | Ngoài khoảng |
| P293 | B | U3 so với U0: 1,065–1,105 (phiên 16: 1,084) | Ngoài khoảng |
| P294 | B | U4 so với U2: 0,98–1,01; U4 so với U3: cận dưới > 1 | Một điều sai |
| P295 | B | U5 so với U3: 1,005–1,035, cận dưới > 1 | Một điều sai |
| P296 | B | U6 so với U0: 1,10–1,17 | Ngoài khoảng |
| P297 | B | U7 so với U0: 1,07–1,12 | Ngoài khoảng |
| P298 | B | U8 so với U0: 0,955–1,00 | Ngoài khoảng |
| P299 | B | U9 so với U0: 0,985–1,003 | Ngoài khoảng |
| P300 | B | Như P289, cho U3, U5, U7, U9 so với U0 | Một điều sai |
| P301 | B | Như P290 | Một chỗ vượt |

Ba điều kiện “đạt khi” của gói A được chấm riêng trong `report.md`: cận dưới của P5/P2 > 1, lượt target của P4 lệch P1 dưới 0,5%, thời gian kỳ vọng nằm trong cận.

Tổng sổ: đăng ký 300 mục (P1–P301, không có P72), đã chấm 262, 236 đứng.

### Kết quả phiên 18 (chấm 2/1/2027): 22/23 đứng, hỏng P288

Dữ liệu: `experiments/mimir_session18/` (hai file, gói P và gói U; bỏ `per_round.jsonl` vì script chấm sinh lại được), code `c4452da`, 300/300 câu mỗi gói. Chấm lại từ dữ liệu thô khớp hoàn toàn với bản chấm trên Kaggle. Ba điều kiện “đạt khi” của gói A đều đạt.

| | token/giây | lượt drafter /100 | lượt target /100 | so với P1 |
|---|---|---|---|---|
| P1 | 43,64 | 34,68 | 11,70 | – |
| P2 | 48,49 | 28,31 | 11,03 | 1,111 [1,101; 1,121] |
| P3 | 46,85 | 29,08 | 11,69 | 1,074 [1,066; 1,082] |
| P4 | 47,69 | 28,56 | 11,68 | 1,093 [1,085; 1,101] |
| P5 | 49,15 | 28,01 | 10,98 | 1,126 [1,116; 1,137] |
| P6 | 46,49 | 30,09 | 10,78 | 1,065 [1,059; 1,072] |
| P7 | 53,23 | 23,22 | 9,73 | 1,220 [1,207; 1,233] |
| P8 | 50,47 | 24,56 | 10,80 | 1,157 [1,147; 1,166] |
| P9 | 54,93 | 22,80 | 9,63 | 1,259 [1,245; 1,273] |
| P10 | 49,54 | 27,97 | 10,99 | 1,135 [1,125; 1,146] |

| | token/giây | lượt drafter /100 | lượt target /100 | so với U0 |
|---|---|---|---|---|
| U0 | 42,95 | 35,04 | 11,58 | – |
| U1 | 47,66 | 28,30 | 11,60 | 1,110 [1,100; 1,120] |
| U2 | 48,58 | 27,31 | 11,44 | 1,131 [1,121; 1,141] |
| U3 | 46,58 | 29,10 | 11,57 | 1,085 [1,077; 1,093] |
| U4 | 48,26 | 28,03 | 11,02 | 1,124 [1,114; 1,134] |
| U5 | 46,90 | 28,90 | 11,57 | 1,092 [1,084; 1,101] |
| U6 | 49,01 | 27,29 | 11,38 | 1,141 [1,131; 1,151] |
| U7 | 46,77 | 29,31 | 11,59 | 1,089 [1,081; 1,097] |
| U8 | 42,47 | 34,44 | 11,59 | 0,989 [0,985; 0,993] |
| U9 | 42,77 | 35,08 | 11,60 | 0,996 [0,993; 0,998] |

- **32 tập con thắng learned weights chạy một mình khi kho đến cùng 4 nguồn nhiễu:** P5 so với P2 1,014 [1,010; 1,018]; với 32 nút ở target, P9 so với P7 1,032 [1,027; 1,036]. Bản sáu chính sách ở phiên 17 chỉ hòa. P5 rút đúng bản chỉ tra kho ở 88% số vòng, P9 ở 90%.
- **Gần bằng khi biết trước nguồn nào tốt:** P5 so với P10 0,992 [0,989; 0,995].
- **Tham chiếu cố định chậm hơn rõ khi kho là nguồn mới:** P9 so với P8 1,088 [1,080; 1,097]; P5 so với P4 1,030 [1,025; 1,036].
- **Một phần lợi của P9 là thời gian dựng cây ở target:** P7 mất 3,58 ms mỗi vòng vì đọc đủ 5 nguồn, P9 mất 1,28. Bỏ phần này, P9 so với P7 còn khoảng 1,020.
- **Với 4 nguồn thật không liên quan, selection không thắng:** U4 so với U2 0,994 [0,989; 0,998]; U3 so với U1 0,977 [0,972; 0,983]. 32 tập con hơn sáu chính sách 1,007 [1,004; 1,009].
- **Chỉ có nguồn nhiễu:** learned weights chậm đi (U8 so với U0 0,989 [0,985; 0,993]), selection gần như giữ nguyên (U9 0,996 [0,993; 0,998]).
- **P288 hỏng:** phát lại 32 chính sách mất trung bình 27,1–31,2 ms mỗi vòng, dự đoán ≤ 25. Target chỉ chờ tối đa 0,05 ms mỗi vòng nên tốc độ gần như không đổi.
- Lossless tới hòa điểm: chênh logit lớn nhất 0,0312 (gói P) và 0,0625 (gói U).

Tổng sổ sau phiên 18: đăng ký 342 mục, đã chấm 285, 258 đứng.

## Phiên Kaggle 19, 20, 21: phần còn lại của kịch bản 13 (P302–P343, ghi 2/1/2027 trước khi chạy)

Theo kịch bản bản 13. Code: `scripts/mimir_packs.py`, chấm: `scripts/mimir_score11.py`. T4 ×2. Lúc ghi, kết quả phiên 18 đã có và được dùng để đặt các khoảng dưới đây; phiên 18 chưa chấm vào sổ.

| Phiên | Gói | Nội dung | Giờ GPU ước tính |
|---|---|---|---|
| 19 | V | Gói A bổ sung: P1, P3, P4 chạy lại cùng P10, P11, 300 câu holdout | 2,2 |
| 19 | Q | Gói A bổ sung: Q1–Q5, 300 câu | 2,1 |
| 19 | O | P1, P3, P10, P11 lặp lại trên 100 câu, ba lần (O1–O3) | 1,8 |
| 19 | E | Gói E: 2.000 vòng, M5 rồi N4 | 1,7 |
| 20 | T | Gói D: Spec-Bench, 480 câu (560 yêu cầu), target, Token Recycling, T1–T5 | 7 |
| 21 | I | Gói C: bảng chính Qwen, 300 câu | 6 |
| 21 | J | Gói C: bảng chính Llama, 200 câu toán | 3,3 |

**Các quyết định khi cài:**

- **Tên P10:** P10 và P11 ở đây là của kịch bản. P10 của gói P (phiên 18) là cấu hình khác, learned weights chỉ đọc kho, do nhóm thêm.
- **P10, Q2:** không rút. Learned weights có điểm cố định viết mọi bản nháp, tham chiếu (P1 hoặc Q1) quyết định chỗ dừng. Vì vậy chúng khác P3, P11, Q3 đúng ở một điểm là có phép rút hay không. Cận của định lý không áp dụng cho hai cấu hình này.
- **P11, Q3** rút theo số lượt, như P3. **P4, Q4** rút theo thời gian. Trong Q4, tập rỗng là decoder có sẵn, như P4; ms mỗi lượt của nó đo riêng.
- **Hằng số:** gói V, Q và O dùng chung một bộ hằng số và một bảng ms mỗi lượt, đo một lần ở đầu phiên trên 20 câu ngoài holdout.
- **Lặp lại:** lần k dùng thứ tự câu k và seed k (k = 1, 2, 3), tức ba lần chạy chứ không phải chín. Khoảng tin cậy gộp lấy câu làm đơn vị.
- **Gói E** dùng lại hằng số đã ghi của phiên 16 (M5) và 17 (N4), để decoder giống lần đã báo cáo. Vòng được chọn mà lần chạy này không có thì bỏ, không thay.
- **Spec-Bench** là một dòng 560 yêu cầu: nửa của phiên 3 rồi nửa của phiên 4, kho toán. Token của mọi yêu cầu phải trùng hai phiên đó, nếu không chương trình dừng. “MimirDraft” ở gói D và C là bản sáu (hoặc năm) chính sách như phiên 17.
- **Thêm ngoài kịch bản:** T5, `moving` và `moving_noisy` (tham chiếu thay đổi). Ở phiên 18, tham chiếu cố định với 32 nút thua learned weights chạy một mình 5,2%, còn tham chiếu thay đổi thắng 3,2%, nên bảng chính cần có cả hai để chọn bản mặc định.

**Tính trước bằng CPU** (V của log cũ, nên chỉ là ước lượng). Trên 8.607 vòng của P3 phiên 18: luôn dùng chính sách đủ nguồn 21.355 lượt, chọn giữa hai 21.364, chọn giữa sáu 21.394. Trên 8.597 vòng của P4: luôn dùng chính sách đủ nguồn tốn thời gian nháp hơn 32 tập con 3,9%, tức khoảng 2% tổng thời gian. Trên 7.090 vòng của N8 phiên 17: Q1 17.304 lượt, Q2 17.820 (+3,0%), Q3 17.311 (+0,04%), cận 0,2%; Q4 hơn Q1 0,09% thời gian nháp, cận 0,49%. Khớp với các số kịch bản nêu cho P10, P11, Q2, Q3.

| # | Gói | Dự đoán | Hỏng khi |
|---|---|---|---|
| P302 | V | P10 và P11 so với P1: 1,055–1,10 | Một tỉ số ngoài khoảng |
| P303 | V | P3 và P11 so với P10: 0,99–1,01 (hòa) | Một tỉ số ngoài khoảng |
| P304 | V | **P4 so với P10: 1,005–1,035, cận dưới > 1** | Một điều sai |
| P305 | V | Lượt drafter của P3, P10, P11 chênh nhau ≤ 1% | Vượt |
| P306 | V | Phép rút và tham chiếu đúng công thức, tổng kỳ vọng trong cận; lượt target lệch P1 ≤ 0,5%, bản nháp giống hệt ≥ 93% số vòng | Một điều sai |
| P307 | V | Lossless tới hòa điểm (chênh logit ≤ 0,125) | Một chỗ vượt |
| P308 | Q | Q2 so với Q1: 0,955–0,99, cận trên < 1 | Một điều sai |
| P309 | Q | Q3 so với Q1: 0,985–1,003; Q4 so với Q1: 0,98–1,003 | Một tỉ số ngoài khoảng |
| P310 | Q | **Q3 so với Q2: 1,01–1,045, cận dưới > 1** | Một điều sai |
| P311 | Q | Q5 so với Q1: 0,95–0,995 | Ngoài khoảng |
| P312 | Q | Q3: cận ≤ 0,6%; Q4: cận ≤ 1,2% thời gian draft; cả hai vượt chính sách tốt nhất ≤ 0,5% kỳ vọng | Một điều sai |
| P313 | Q | Như P306, so với Q1 | Một điều sai |
| P314 | Q | Như P307 | Một chỗ vượt |
| P315 | O | Gộp ba lần: P10 so với P1 1,045–1,11; P3 so với P10 0,99–1,01; độ lệch chuẩn giữa các lần ≤ 0,015 ở mọi tỉ số | Một điều sai |
| P316 | O | Cả ba lần: lossless, phép rút đúng công thức, lượt target lệch P1 ≤ 0,8% | Một điều sai |
| P317 | E | M5: ≤ 3% số phép đếm lệch, tổng độ lệch ≤ 1% ở mỗi chính sách, chính sách được rút luôn trùng khi cùng bản nháp, chạy được ≥ 90% số vòng | Một điều sai |
| P318 | E | N4: như P317 | Một điều sai |
| P319 | T | T4 so với target một mình: 1,85–2,3 | Ngoài khoảng |
| P320 | T | T4 so với Token Recycling: 1,2–1,5, cận dưới > 1,15 | Một điều sai |
| P321 | T | T2 so với T1: 0,99–1,08 | Ngoài khoảng |
| P322 | T | T4 so với T1: 0,985–1,06, cận dưới > 0,98 | Một điều sai |
| P323 | T | T5 so với T3: 0,975–1,01 | Ngoài khoảng |
| P324 | T | T4 nhanh hơn Token Recycling ở cả sáu task | Một task chậm hơn |
| P325 | T | Như P306, T4 so với T1, bản nháp giống hệt ≥ 90% số vòng | Một điều sai |
| P326 | T | Như P307 | Một chỗ vượt |
| P327 | I | `select` so với target: 3,3–3,8 | Ngoài khoảng |
| P328 | I | `select` so với phương pháp công khai mạnh nhất: 1,65–2,0, cận dưới ≥ 1,05 | Một điều sai |
| P329 | I | `select` so với `tuned`: 0,965–1,005 | Ngoài khoảng |
| P330 | I | `moving` so với `select`: 0,99–1,015 | Ngoài khoảng |
| P331 | I | `select_noisy` so với `tuned_noisy`: 1,03–1,11; cận dưới của nó và của `moving_noisy` > 1 | Một điều sai |
| P332 | I | `select_noisy` so với `select`: 0,965–1,005 | Ngoài khoảng |
| P333 | I | `tuned`/`tuned_cost` và `learned`/`learned_cost`: 0,96–1,01 | Một tỉ số ngoài khoảng |
| P334 | I | Như P325, `select` và `select_noisy` so với `tuned` | Một điều sai |
| P335 | I | Như P307 | Một chỗ vượt |
| P336 | J | `select` so với target: 3,5–4,1 | Ngoài khoảng |
| P337 | J | `select` so với phương pháp công khai mạnh nhất: 1,75–2,05, cận dưới ≥ 1,05 | Một điều sai |
| P338 | J | `select` so với `tuned`: 0,96–1,005 | Ngoài khoảng |
| P339 | J | `moving` so với `select`: 0,985–1,015 | Ngoài khoảng |
| P340 | J | `select_noisy` so với `tuned_noisy`: 1,03–1,10; cận dưới của nó và của `moving_noisy` > 1 | Một điều sai |
| P341 | J | `select_noisy` so với `select`: 0,975–1,005 | Ngoài khoảng |
| P342 | J | Như P334 | Một điều sai |
| P343 | J | Như P307 | Một chỗ vượt |

**Kiểm trên CPU** (`tests/test_mimir14.py`, `tests/test_mimir11.py`): cùng tham chiếu thì cùng bản nháp, kể cả khi một chính sách khác viết mọi bản nháp; P10 và P11 có cùng V và cùng trọng số ở mọi vòng; dựng lại trạng thái từ log trùng hoàn toàn; phép thử của gói E không đổi lần chạy và đúng cả khi tham chiếu đổi; mỗi gói chạy, dừng, chạy tiếp và chấm trên model nhỏ.

Tổng sổ: đăng ký 342 mục (P1–P343, không có P72), đã chấm 262, 236 đứng; phiên 18 (23 mục) có kết quả nhưng chưa chấm vào sổ.

### Kết quả phiên 19, 20, 21 (chấm 2/1/2027): 41/42 đứng, hỏng P331

Dữ liệu: `experiments/mimir_session19/`, `mimir_session20/`, `mimir_session21/`, code `79c78db`, đủ mọi câu. Chấm lại từ dữ liệu thô khớp hoàn toàn với bản chấm trên Kaggle.

**Gói V, cùng tham chiếu P1:**

| | token/giây | lượt drafter /100 | lượt target /100 | so với P1 |
|---|---|---|---|---|
| P1 | 44,10 | 34,76 | 11,68 | – |
| P3 | 47,12 | 29,15 | 11,67 | 1,068 [1,061; 1,076] |
| P4 | 48,08 | 28,63 | 11,66 | 1,090 [1,082; 1,099] |
| P10 | 47,34 | 29,08 | 11,68 | 1,073 [1,066; 1,082] |
| P11 | 47,26 | 29,13 | 11,68 | 1,072 [1,064; 1,080] |

**Gói Q, decoder đã có kho, chỉ thêm 4 nguồn nhiễu:**

| | token/giây | lượt drafter /100 | lượt target /100 | so với Q1 |
|---|---|---|---|---|
| Q1 | 49,51 | 28,53 | 10,99 | – |
| Q2 | 47,94 | 29,21 | 10,97 | 0,969 [0,966; 0,971] |
| Q3 | 49,40 | 28,54 | 10,99 | 0,998 [0,996; 1,000] |
| Q4 | 49,33 | 28,56 | 10,99 | 0,997 [0,995; 0,998] |
| Q5 | 48,99 | 28,35 | 11,01 | 0,990 [0,986; 0,994] |

- **Khi có thêm kho tốt, chọn giữa sáu chính sách không hơn luôn dùng learned weights:** P3 so với P10 0,995 [0,992; 0,998]. **32 tập con thì hơn:** P4 so với P10 1,016 [1,012; 1,019], P4 so với P3 1,020 [1,018; 1,023].
- **Khi chỉ thêm nguồn nhiễu, luôn dùng learned weights chậm đi, selection thì không:** Q2 so với Q1 0,969 [0,966; 0,971]; Q3 so với Q1 0,998 [0,996; 1,000]; Q3 so với Q2 1,030 [1,027; 1,033]; Q4 so với Q2 1,029 [1,026; 1,032].
- **Ba lần lặp, 100 câu** (gộp): P3 so với P1 1,106, P10 so với P1 1,109, P3 so với P10 0,998 [0,996; 1,001]; độ lệch chuẩn giữa các lần ≤ 0,006.
- **Gói E:** nháp thật từ cùng trạng thái, 2.000 vòng × 6 chính sách. Tham chiếu cố định (M5): 11.964/12.000 phép đếm khớp. Tham chiếu thay đổi (N4): 11.956/12.000, lệch lớn nhất 4 lượt. Tổng độ lệch của mỗi chính sách ≤ 0,23%.

**Gói T, Spec-Bench, 480 câu (560 yêu cầu):**

| | token/giây | lượt drafter /100 | lượt target /100 | so với target |
|---|---|---|---|---|
| target_ar | 15,55 | – | 100,00 | – |
| token_recycling | 23,92 | – | 39,36 | 1,538 [1,521; 1,556] |
| T1 | 29,04 | 42,56 | 19,29 | 1,868 [1,819; 1,918] |
| T2 | 29,98 | 39,92 | 18,86 | 1,928 [1,874; 1,984] |
| T3 | 30,08 | 39,34 | 18,74 | 1,935 [1,881; 1,990] |
| T4 | 29,25 | 40,82 | 19,36 | 1,881 [1,829; 1,935] |
| T5 | 29,91 | 39,94 | 18,85 | 1,923 [1,870; 1,979] |

| so với Token Recycling | math_reasoning | mt | summarization | rag | translation | qa |
|---|---|---|---|---|---|---|
| T4, tham chiếu cố định | 1,708 [1,664; 1,755] | 1,194 [1,141; 1,255] | 1,209 [1,179; 1,242] | 1,199 [1,160; 1,241] | 1,031 [0,982; 1,083] | 1,030 [1,007; 1,054] |
| T5, tham chiếu thay đổi | 1,785 [1,741; 1,830] | 1,220 [1,164; 1,283] | 1,233 [1,202; 1,266] | 1,221 [1,179; 1,269] | 1,052 [1,003; 1,102] | 1,046 [1,023; 1,071] |

- So với Token Recycling: T4 1,223 [1,199; 1,247], T5 1,250 [1,226; 1,275]. T5 so với T4 1,023 [1,019; 1,026]; T5 so với T3 0,994 [0,991; 0,998].

**Gói I, bảng chính Qwen (300 câu):**

| | token/giây | lượt drafter /100 | lượt target /100 | so với target |
|---|---|---|---|---|
| target_ar | 15,89 | – | 100,00 | – |
| token_recycling | 28,90 | – | 33,70 | 1,819 [1,804; 1,833] |
| suffix_decoding+mem_all | 31,20 | – | 45,32 | 1,964 [1,925; 2,004] |
| select | 54,29 | 23,40 | 9,71 | 3,417 [3,344; 3,492] |
| select_noisy | 54,24 | 23,35 | 9,72 | 3,413 [3,342; 3,488] |
| moving | 54,32 | 23,41 | 9,69 | 3,418 [3,346; 3,493] |
| moving_noisy | 54,29 | 23,42 | 9,70 | 3,417 [3,344; 3,491] |
| tuned | 54,53 | 23,39 | 9,70 | 3,432 [3,360; 3,507] |
| tuned_noisy | 47,31 | 28,38 | 10,39 | 2,977 [2,925; 3,030] |
| tuned_cost | 55,23 | 23,75 | 9,43 | 3,476 [3,401; 3,552] |
| learned_cost | 55,80 | 23,22 | 9,38 | 3,512 [3,435; 3,591] |
| learned | 55,09 | 22,79 | 9,65 | 3,467 [3,392; 3,545] |

**Gói J, bảng chính Llama (200 câu):**

| | token/giây | lượt drafter /100 | lượt target /100 | so với target |
|---|---|---|---|---|
| target_ar | 15,04 | – | 100,00 | – |
| token_recycling | 29,42 | – | 32,75 | 1,957 [1,938; 1,975] |
| suffix_decoding+mem_all | 25,77 | – | 52,43 | 1,714 [1,681; 1,749] |
| select | 54,61 | 30,08 | 10,73 | 3,631 [3,544; 3,717] |
| select_noisy | 54,37 | 30,19 | 10,74 | 3,615 [3,529; 3,702] |
| moving | 54,39 | 30,08 | 10,73 | 3,617 [3,531; 3,702] |
| moving_noisy | 54,39 | 30,10 | 10,75 | 3,617 [3,530; 3,704] |
| tuned | 54,50 | 30,07 | 10,73 | 3,624 [3,537; 3,710] |
| tuned_noisy | 49,86 | 34,02 | 11,25 | 3,316 [3,244; 3,387] |
| tuned_cost | 55,36 | 30,13 | 10,41 | 3,682 [3,598; 3,764] |
| learned_cost | 55,88 | 29,59 | 10,31 | 3,716 [3,633; 3,798] |
| learned | 54,71 | 29,59 | 10,73 | 3,638 [3,553; 3,723] |

- **So với phương pháp công khai mạnh nhất:** Qwen (SuffixDecoding) 1,740 [1,719; 1,761] với tham chiếu cố định, 1,741 [1,720; 1,761] với tham chiếu thay đổi; Llama (Token Recycling) 1,856 [1,817; 1,895] và 1,849 [1,810; 1,888].
- **Hai loại tham chiếu gần như bằng nhau khi decoder đã có kho:** 1,000 [0,998; 1,003] (Qwen), 0,996 [0,993; 0,999] (Llama).
- **P331 hỏng theo hướng có lợi:** `select_noisy` so với `tuned_noisy` 1,147 [1,138; 1,155], dự đoán tối đa 1,11. Bản tinh chỉnh chậm đi nhiều hơn dự đoán khi có nguồn nhiễu: 0,868 [0,861; 0,874] (Qwen), 0,915 [0,907; 0,923] (Llama). MimirDraft: `moving_noisy` so với `moving` 1,000 [0,997; 1,002] và 1,000 [0,996; 1,003].
- **Khi mọi nguồn đều tốt, MimirDraft không nhanh nhất.** So với bản tinh chỉnh cùng luật: 0,996 [0,994; 0,998] và 0,998 [0,996; 1,000]. So với learned weights dùng luật chi phí đo: 0,973 [0,969; 0,978] và 0,973 [0,967; 0,980]. Riêng luật dừng (`tuned` so với `tuned_cost`) đã chiếm 0,987 [0,983; 0,992] và 0,984 [0,979; 0,990].
- Lossless tới hòa điểm ở mọi gói: chênh logit lớn nhất 0,0625.

**Quyết định (2/1/2027):** bản mặc định của bài là MimirDraft với **tham chiếu thay đổi** và 32 nút ở target. Nó ngang bản cố định khi decoder đã có kho, và nhanh hơn khi kho là nguồn mới (T5 so với T4, P9 so với P8). Bản cố định giữ làm lựa chọn khi cần giữ nguyên số lượt target của decoder có sẵn.

Tổng sổ: đăng ký 342 mục (P1–P343, không có P72), đã chấm 327, 299 đứng. Còn chờ GB10: P97–P99, P114 và P132–P135.
