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
