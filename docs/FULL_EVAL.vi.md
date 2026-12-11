# Đánh giá đầy đủ 200 câu mới (`scripts/kaggle_full_eval.py`)

Mục tiêu: một lần chạy cho đủ số liệu để đánh giá hướng "hedging trong lượt Q + phân tích call-bound",
cùng toàn bộ baseline đối chứng, trên 100 câu MATH-500 và 100 câu GSM8K chưa từng dùng.

## Bộ câu hỏi

`configs/full_eval_200.json` chứa 100 chỉ số MATH-500 và 100 chỉ số GSM8K (test split), bốc bằng
`random.Random("full-eval-200-v1")` từ các chỉ số còn lại sau khi loại mọi ID `math500:`/`gsm8k:` có trong
repo và trong mọi file kết quả ở `E:\LLM Lab\Speculative World model` (271 MATH, 299 GSM8K đã dùng). Danh
sách đã loại nằm trong trường `historical`. Lúc chạy, script kiểm tra lại không trùng seed corpus và
prompt cũ của dataset `e2e-60`. Ngưỡng dừng và hazard prior được chọn trên bộ trace 100 câu cũ, nên bộ
200 câu này là tập test độc lập.

## 15 cấu hình

| Nhóm | Cấu hình | Vai trò |
|---|---|---|
| Tham chiếu | `target_ar` | P greedy một token mỗi lượt; chuẩn để kiểm tra lossless và tính tăng tốc tuyệt đối |
| Baseline ngoài | `vanilla_sd` | AR–AR thường: Q nháp 16 token, không retrieval |
| | `ouro4_reset`, `ouro4_hist` | Ouroboros γ=4, phrase pool reset mỗi câu / giữ xuyên câu |
| Họ cây retrieval | `w32_backoff`, `fuse_only` | Baseline của bạn và bản gộp KV fill |
| Quy tắc dừng | `fuse_len8` | Draft cố định 8 token |
| | `fuse_static` | Ngưỡng cố định S < 0,55 trên hazard đóng băng (dạng SpecDec++) |
| | `fuse_qconf` | Ngưỡng ∏ p_top1(Q) < 0,5, không dùng nhãn P (dạng confidence/AdaEDL) |
| | `fuse_stop` | Dừng theo chi phí (của mình) |
| Hedging | `fixed2` | Lane trong lượt Q, không dừng |
| | `roots_stop` | Chỉ runner-up do P verify + dừng |
| | `fixed2_stop` | **Method sạch**: lane + dừng, không top-4, không budgeted |
| | `fixed2_qconf` | Lane + ngưỡng confidence |
| | `top4_budgeted_stop` | Bản tốt nhất lần trước, để nối tiếp kết quả |

Thứ tự chạy là một hoán vị cố định xoay vòng theo vị trí câu, nên mỗi cấu hình đứng ở mỗi vị trí số lần
như nhau. Mỗi cấu hình có online corpus riêng (16 tài liệu seed + output của chính nó).

## Đầu ra

- `full_eval_results.zip`: `manifest.json`, `summary.json`, `per_prompt.csv`, `rows/NNN.json` (token, từng
  round, bộ đếm thời gian), `preflight.json`, và trạng thái phrase pool của `ouro4_hist`.
- Mỗi output được so từng token với `target_ar`. Với mỗi cặp lệch, script lưu logit của P tại vị trí lệch
  đầu tiên (top-1, top-2, khoảng cách, hạng của token lệch) để phân biệt near-tie fp16 với lỗi logic.
- `full_eval_analysis.zip` + `full_eval_report.md`: bảng chính (tok/s, tăng tốc so với target-only P và
  W32 kèm CI 95%, khớp output, lượt Q/P mỗi token), bảng quy tắc dừng, bảng hedging, theo domain, mọi cặp
  đối chứng (CI bootstrap phân tầng theo domain và block bootstrap 10 câu), bảng lệch output, hồi quy mô
  hình chi phí, kiểm tra thiên lệch theo thứ tự chạy, và các dòng kết luận tự động. Có thể chạy lại
  offline: `python scripts/full_eval_report.py full_eval_results.zip`.

## Thời gian và chạy tiếp

Ước tính khoảng 2 phút mỗi câu cho cả 15 cấu hình. Ngân sách `--hours` (mặc định 11) tính cả khâu
cài môi trường. Benchmark kiểm tra ngân sách trước mỗi câu, sau đó ghi ZIP và báo cáo tạm khi dừng.
Để chạy tiếp, gắn file `full_eval_results.zip` do chính phiên chạy của bạn tạo làm input rồi điền
`RESUME` trong cell tương ứng. Dùng cùng bộ test và commit để khôi phục trạng thái các phương pháp.

## Bộ bài liên quan (`--suite related`, cell `kaggle/cell_full_eval_related_200.py`)

Chạy riêng một phiên Kaggle trên đúng 200 câu đó, vì gộp vào bộ chính sẽ vượt 12 giờ. Bốn cấu hình neo
(`target_ar`, `w32_backoff`, `fuse_stop`, `fixed2_stop`) có mặt ở cả hai lần chạy để so chéo; mọi tăng tốc
trong báo cáo đều tính trong cùng một lần chạy.

| Cấu hình | Bài | Code dùng |
|---|---|---|
| `hf_assisted` | Speculative decoding chuẩn qua HF assisted generation (Q làm assistant) | Code chính thức của transformers 4.53.3, cấu hình mặc định: 20 token, ngưỡng confidence 0,4 |
| `hf_pld` | Prompt Lookup Decoding (Saxena 2023) | Code chính thức trong transformers: 10 token, n-gram 2 |
| `suffix_decoding` | SuffixDecoding (Oliaro et al., NeurIPS 2025) | Lõi suffix tree chính thức của ArcticInference 0.3.0 (vendored trong `third_party/`), tree speculation, tham số mặc định của bản vLLM; cây toàn cục giữ xuyên câu, seed bằng 16 tài liệu như phương pháp của mình |
| `token_recycling` | Token Recycling (Luo et al., ACL 2025) | Port từ code chính thức (Luowaterbi/TokenRecycling @1b4c05c, chỉ hỗ trợ Llama): ma trận kề vocab × 8 giữ cả lần chạy, template 2.2.2 |
| `rest` | REST (He et al., NAACL 2024) | Port từ code chính thức (FasterDecoding/REST @154d0f0): span 16→2, 5000 match, nối tiếp 10 token, top-64, `cut_to_choices`; DraftRetriever (Rust) thay bằng suffix array numpy cho cùng kết quả; datastore = lời giải GSM8K train + MATH train |
| `fuse_adaedl` | AdaEDL (Agrawal et al., 2024) | Theo công thức trong bài: dừng khi 1 − √(0,2·H) < λ, λ cập nhật theo Algorithm 1 (β1 0,5; β2 0,9; ε 0,01; α 0,9). Bài không cho λ ban đầu, mình đặt 0,5; H là entropy trên top-8 |

Datastore REST dùng các revision train ghim trong `source-lock.json`. Manifest lưu hash của chuỗi
token, revision và cấu hình retrieval. File `rest_setup.json` ghi thời gian dựng datastore của phiên
hiện tại để thời gian dựng khác nhau giữa các phiên vẫn chạy tiếp được từ checkpoint.

Các phương pháp chỉ dùng P (SuffixDecoding, Token Recycling, REST) dùng chung bộ verify cây và cách giữ KV
với phương pháp của mình, nên khác biệt chỉ nằm ở cách đề xuất draft. Không chạy được bằng code chính thức
trên Qwen2.5: Lookahead Decoding (chỉ Llama, cần bản flash-attn riêng cho torch 2.1; ý tưởng n-gram pool đã
có trong Ouroboros), EAGLE/Medusa/SpecDec++/DISCO (cần train thêm head hoặc classifier).
