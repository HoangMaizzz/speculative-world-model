# Đo E2E trên 30 MATH-500 và 30 GSM8K

Benchmark tải Qwen2.5-1.5B-Instruct làm Q và Qwen2.5-7B-Instruct làm P, dùng các revision trong source-lock.json. Cấu hình GPU T4×2 giữ cách đặt model của bài đo W32 cũ. Mỗi lời giải tối đa 256 token. Q nháp tối đa 16 token mỗi lượt. Kho online bắt đầu từ 16 lời giải seed và được cập nhật riêng cho từng cấu hình sau mỗi câu. Câu hỏi dùng cùng danh sách và thứ tự giữa các cấu hình. Thứ tự chạy các cấu hình được xáo trộn theo ID câu. Danh sách 60 câu là 30 câu đầu của mỗi bộ trong kế hoạch cố định dùng cho benchmark cũ và có giao với dữ liệu replay.

| Cấu hình | Thay đổi |
|---|---|
| w32_backoff | W32 + Soft Backoff 0,35 qua nguyên đường chạy baseline |
| q_history | Lưu token greedy của Q từ các lượt trước trong cùng câu |
| p_history | Lưu token đã commit của P vào một nguồn riêng, bên cạnh lịch sử chung của baseline |
| q_p_correction | Kết hợp lịch sử Q và token P sửa |
| q_top4 | Lưu Top‑4 của Q từ các lượt trước trong cùng câu, tính trọng số từ xác suất Q |
| p_correction | Lưu token P đã dùng để sửa bản nháp vào chỉ mục trong cùng câu |
| fuse_only | Gộp cập nhật KV của Q vào lượt dựng nháp đầu |
| roots | Thêm các token thay thế từ Q vào cây của P |
| reuse | Mở rộng token thay thế với hàng Q đã tính, có thể đề xuất token từ nhánh chính với trọng số giảm khi thiếu hàng Q |
| fixed2 | Dành tối đa hai node trong mỗi lượt Q để mở rộng nhánh dự phòng |
| budgeted | Dành tối đa hai node, ưu tiên các nhánh còn khả năng lọt vào shortlist 8 node của P |
| top4_budgeted | Kết hợp q_top4 và budgeted |

Mặc định chạy cả 12 cấu hình. Dùng --arms để chạy một tập nhỏ hơn, gồm w32_backoff. Mọi bản có nhánh đều giới hạn tối đa 8 node bổ sung khi P duyệt. Các bản mở rộng nhánh giữ KV theo đúng chuỗi tổ tiên và chỉ giữ nhánh P chọn. Một số chiến lược có thể đổi kết quả greedy FP16 vì thay đổi kích thước đầu vào của mô hình.

ZIP đầu ra chứa manifest, preflight so với P greedy tuần tự, CSV từng cấu hình trên từng câu, đầu ra token IDs và báo cáo bootstrap theo câu. Cột first_difference dùng chỉ số bắt đầu từ 0. Chỉ số exact_only dùng các câu có toàn bộ đầu ra trùng. Thời gian E2E tính từ prefill đến kết thúc cập nhật kho online. Thời gian tải weights, cài thư viện và warmup được tách khỏi kết quả benchmark. Bộ nhớ GPU báo đỉnh allocated tăng thêm so với trước câu.

Đối chứng fuse_only giúp tách phần cải thiện từ cập nhật KV khỏi việc gửi thêm nhánh. So sánh budgeted với fixed2 để đánh giá riêng thuật toán phân bổ, sau đó so sánh top4_budgeted với budgeted và q_top4 để tách hiệu quả kết hợp.

## Benchmark riêng cho phân bổ theo ngân sách P

Chạy launcher với `--preset verifier-budget --per-domain 30 --max-new 256`. Preset dùng bảy cấu hình `w32_backoff`, `fuse_only`, `roots`, `fixed2`, `budgeted`, `q_top4` và `top4_budgeted`. Mỗi tập lấy 30 câu ở vị trí 51–80 trong danh sách cố định. Các câu này nằm ngoài trace W32 100 câu dùng cho replay và pilot local. Tất cả cấu hình dùng cùng danh sách và cùng 16 tài liệu seed. Thứ tự cấu hình xoay vòng để từng cấu hình xuất hiện số lần gần bằng nhau tại mỗi vị trí chạy.

So sánh chính là `budgeted` với `fixed2` ở mục `primary_comparison` trong `summary.json`. Dùng `exact_only` để đo tốc độ trên các cặp có chuỗi đầu ra giống nhau và đọc `exact_count` cùng kết quả trên toàn bộ mẫu. Báo cáo ghi số node dự phòng, chênh lệch số chỗ lấn vào cây chính, tổng node ứng viên Q xử lý, số node bổ sung gửi P, số token commit thêm khi P chọn nhánh và số lượt Q/P. Hai bản đều xét tối đa 32 node ứng viên trong một lượt Q và tối đa 8 node bổ sung trong một lượt P. Tốc độ được tính theo tỷ số tổng thời gian của các cặp và bootstrap 95% phân tầng theo dataset. `p_branch_extra_committed` bỏ token sửa lỗi đầu tiên mà P có thể phát ra ngay cả khi chỉ duyệt bản nháp tuyến tính.

## Hướng A: lập lịch theo số lượt gọi (`--preset call-bound`)

Trên T4×2 với HF eager, chi phí tính theo số lượt gọi model nhiều hơn theo số node: một lượt Q tốn khoảng 33 ms, mỗi node chỉ thêm 0,05 ms; một lượt P tốn khoảng 89 ms. Hướng A dùng thêm hai cơ chế trên khung `top4_budgeted`:

| Cấu hình | Thay đổi |
|---|---|
| fuse_stop | `fuse_only` + dừng nháp theo chi phí |
| top4_budgeted_stop | `top4_budgeted` + dừng nháp theo chi phí |
| top4_budgeted_rlane | `top4_budgeted` + cây retrieval 8 node treo dưới mỗi nhánh dự phòng |
| call_bound | `top4_budgeted` + cả hai cơ chế |

Dừng nháp theo chi phí (`Handoff`): sau mỗi packet Q, ước lượng hazard của từng token nháp từ top‑8 logprob của Q (logprob token nháp, khoảng cách top1−top2, entropy) bằng hồi quy logistic, lấy S = ∏(1−h). Q tiếp tục nháp khi S·ȳ ≥ λ·C_Q. Trong đó ȳ là số token mỗi packet Q, C_Q là thời gian một packet và λ là thông lượng token/ms của cả hệ. Cả bốn đại lượng được đo online. Hệ số hazard khởi tạo từ hồi quy trên 100 câu trace (`HAZARD_PRIOR`, không giao với 60 câu đo) và được cập nhật một bước SGD sau mỗi lượt P. Trạng thái được giữ qua các câu và lưu vào từng row checkpoint nên `--resume` chạy tiếp đúng trạng thái.

Cây retrieval trên nhánh dự phòng: mỗi nhánh dự phòng mở rộng trong packet Q có thêm một cây con W8 từ cùng các nguồn retrieval, nên một packet có thể đẩy nhánh dự phòng đi nhiều token. Các nhánh dự phòng vẫn dùng chung ngân sách 8 node bổ sung khi P duyệt.

Preset dùng cùng 60 câu với `verifier-budget` (vị trí 51–80 mỗi bộ) và cùng cách xoay vòng thứ tự. `primary_comparison` so `call_bound` với `top4_budgeted` và ghi chênh lệch số lượt Q/P, số token nháp, số lần dừng sớm (`handoff_early`), số node cây con và số token khớp trong cây con (`lane_tree_nodes`, `lane_tree_hits`). Các cặp ablation nằm trong `comparisons`. Mô phỏng local đã hiệu chỉnh dự báo khoảng 1,28× so với W32 và khoảng 1,10× so với `top4_budgeted`.

## Hướng B: bộ nhớ lookahead theo trạng thái ẩn của Q

`scripts/kaggle_q_states.py` chạy `fuse_only` trên 100 câu trace (50 MATH-500 + 50 GSM8K, vị trí 1–50) và lưu trạng thái ẩn cuối của Q cho mỗi token nháp (fp16, khoảng 110 MB). Sau đó nó chạy `scripts/q_state_knn_replay.py` trên CPU. Replay dựng lại đúng cây W32 + Soft Backoff của từng packet. Vì Q greedy, số packet Q mỗi lượt được xác định hoàn toàn từ việc cây có chứa các token nháp hay không. Bộ nhớ dùng khóa là trạng thái ẩn đã chiếu ngẫu nhiên xuống 128 chiều. Trước packet bắt đầu ở vị trí j > 0, khóa truy vấn là hàng đã sinh token gốc d[j−1]. Các láng giềng sinh cùng token đó đề xuất phần tiếp theo đã commit làm node bổ sung. Một khóa chỉ được thêm vào bộ nhớ khi đã có đủ L = 8 token commit sau nó. Báo cáo ghi số packet Q, thay đổi so với cây gốc và tốc độ theo mô hình chi phí, quét k, ngưỡng cosine và số node bổ sung. Nếu replay giảm số packet Q đáng kể, bước tiếp theo là đưa bộ nhớ vào đường E2E.
