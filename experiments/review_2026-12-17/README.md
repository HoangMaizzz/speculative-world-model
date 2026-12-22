# Feedback và kiểm chứng bài về bộ nhớ cho speculative drafter

## Đọc theo thứ tự

**Thí nghiệm tiếp theo** — [Kế hoạch đăng ký trước cho MT-Bench và Summarization](SpecBench_2_nhom/README.md), kèm lịch đo 8 arm và script phân tích.

**Cập nhật 18/12** — [Đề xuất nâng lên 5/6 và pilot trên 400 câu](Ke_hoach_5_tren_6_VI.md) gồm công thức, kết quả mới, các đối chứng và thứ tự chạy. Các mục bên dưới ghi lại đánh giá ngày 17/12.

1. [Cập nhật sau thí nghiệm CPU](CPU_followup_VI.md) ghi kết quả kiểm chứng C1 và C2, đánh giá novelty và mức sẵn sàng nộp bài mới nhất.
2. [Feedback chi tiết bằng tiếng Việt](Gop_y_VI.md) phân tích các claim, số liệu, baseline và kế hoạch sửa bài.
3. [Mock review ICML bằng tiếng Anh](Mock_review_EN.md) có điểm từng tiêu chí, câu hỏi cho tác giả và bản abstract đề xuất.

## Dữ liệu kiểm chứng

| Nội dung | Tệp |
|---|---|
| C1 · Replay chéo arm và kiểm tra attention | [Replay theo prompt](c1_new_replay.csv), [kiểm tra attention](c1_attention.json), [replay ban đầu](replay.csv) |
| C2 · Chọn tài liệu và xếp hạng | [Bảng tổng hợp](c2_selection_summary.csv), [Qwen toán](c2_selection_qwen_math.csv), [Llama toán](c2_selection_llama_math.csv), [Qwen code](c2_selection_qwen_code.csv) |
| C2 · Đóng góp từng nguồn | [Bảng tổng hợp](c2_source_summary.csv), [Qwen toán](c2_sources_qwen_math.csv), [Llama toán](c2_sources_llama_math.csv), [Llama có dừng](c2_sources_llama_adaptive.csv), [Qwen code](c2_sources_qwen_code.csv), [holdout hỗn hợp](c2_sources_mixed.csv) |
| C2 · Độ phủ và các đối chứng | [Hồi quy độ phủ](c2_coverage_summary.csv), [đối thủ giả](c2_decoys.csv), [ranh giới gói](c2_oracle_packet_check.csv), [thay đổi thứ tự request](c2_stream_order.csv), [độ phủ trong review đầu](coverage.csv) |
| Kiểm tra kết quả GPU có sẵn | [Tốc độ và khoảng tin cậy](paired.csv), [số liệu từng arm](arms.csv), [độ khớp output](agreement.csv) |

## Tái lập

Lệnh chạy có trong [báo cáo CPU](CPU_followup_VI.md) và [feedback ban đầu](Gop_y_VI.md). Các script trong thư mục này đọc log ZIP từ thư mục dự án.
