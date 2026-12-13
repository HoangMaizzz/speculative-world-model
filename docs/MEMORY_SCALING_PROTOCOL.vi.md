# Giao thức: bộ nhớ online của drafter ở quy mô lớn (G1, G1b, G2)

## Câu hỏi

Giá trị của bộ nhớ giữa các request (corpus online) đối với cây retrieval bên trong drafter tăng thế nào khi luồng dài ra? Khi bộ nhớ có giới hạn, nên giữ tài liệu nào?

## Kết quả CPU đã có (dẫn tới phép thử này)

Replay chính xác trên 200 câu Main. Số liệu là mức giảm lượt gọi Q so với khi không có bộ nhớ giữa request.

- Khoảng 100 tài liệu trong luồng (hiện tại): 6,4% (không stop), 8,3% (có stop).
- Thêm 300 output của cùng target (khoảng 400 tài liệu): 12,1% ở cả hai cấu hình. Đường cong gần tuyến tính theo log kích thước, chưa bão hòa.
- 32 tài liệu có prompt giống nhất giữ 72% giá trị của toàn bộ khoảng 500 tài liệu. 32 tài liệu ngẫu nhiên chỉ giữ 35%.
- Eviction theo thời gian hoặc tần suất (FIFO, LRU, LFU, Belady) chênh nhau không quá 0,6% lượt gọi.

## G1 và G1b (GPU, Kaggle T4 × 2)

Script `scripts/memory_corpus.py`, chạy qua cell `kaggle/cell_memory_corpus.py`.

- **Target:** Qwen2.5-7B-Instruct (revision trong `source-lock.json`), FP16, greedy (`repetition_penalty = 1.0`), tối đa 256 token, cùng chat template với Main (lượt user chỉ chứa đề bài).
- **G1:** 1.500 đề GSM8K train và 1.500 đề MATH train (`EleutherAI/hendrycks_math`, đủ 7 môn), lấy mẫu cố định theo seed `memory-scaling-corpus-v1` và xen kẽ hai miền. Không trùng với MATH-500, GSM8K test hay corpus seed.
- **G1b:** toàn bộ MBPP train, validation và prompt (khoảng 474 bài). Tập test của MBPP được giữ nguyên, chưa dùng. Revision của MBPP được ghi vào manifest.
- **Không chạy speculative decoding.** Bản nháp của Main đã cố định, nên G2 chỉ cần các output này làm bộ nhớ.
- Sinh theo batch có left padding (mặc định 24, tự giảm một nửa khi hết bộ nhớ). Output batched có thể lệch output unbatched ở các điểm hòa FP16; điều này không ảnh hưởng tới vai trò làm bộ nhớ và được ghi trong manifest.
- Tiến độ lưu sau mỗi batch vào `memory_corpus.zip`. Mã thoát 3 nghĩa là hết thời gian: đặt `RESUME` bằng file ZIP đó rồi chạy lại cell.
- Ước tính: 1–3 giờ. Nên chạy `SMOKE = True` trước để kiểm tra môi trường (khoảng 10 phút).

## G2 (CPU)

```
PYTHONPATH=src python scripts/memory_scaling_analysis.py \
  --main main_200_run_a_results.zip \
  --seed-corpus output/retrieval_alignment_kaggle_input.zip \
  --corpus memory_corpus.zip --output output/memory_scaling
```

1. **Kiểm định:** replay với bộ nhớ production phải khớp chính xác số lượt gọi Q đã log (fuse_only 25.819, fuse_stop 19.870). Không khớp thì dừng.
2. **Scaling:** corpus được nạp thêm 0, 250, 500, 1.000, 2.000 và toàn bộ output GSM8K/MATH.
3. **Khác miền:** thêm toàn bộ MBPP vào corpus.
4. **Chọn lọc:** mỗi request chỉ giữ k ∈ {16, 32, 64, 128} tài liệu, chọn theo một trong ba cách: prompt giống nhất (Jaccard trên token, bỏ token template), ngẫu nhiên, hoặc gần nhất. Thêm một biến thể "giống nhất" với pool có MBPP.

## Tiêu chí đăng ký trước (arm chính: fuse_only)

| Tiêu chí | Đạt | Dừng |
| --- | --- | --- |
| C1, scaling | Mức tiết kiệm của toàn bộ corpus cao hơn mức của 500 tài liệu ít nhất 3,0 điểm phần trăm | Cao hơn dưới 1,5 điểm |
| C2, chọn lọc | Ở pool đầy đủ, 64 tài liệu giống nhất giữ ≥ 80% giá trị, còn 64 tài liệu ngẫu nhiên giữ ≤ 40% | Không đạt |

**GO** khi cả C1 và C2 đạt. Khi đó bước tiếp theo là E2E trên T4 với cấu hình bộ nhớ tốt nhất, mục tiêu ≥ +5% so với method hiện tại. Q chiếm khoảng 60% thời gian, nên 12% lượt gọi Q tương đương khoảng 7% thời gian.

## Giới hạn đã biết

- Mọi tài liệu GSM8K/MATH cùng phân phối với Main, nên đây là kịch bản thuận lợi cho bộ nhớ. G1b là một kiểm tra một phần cho tình huống khác miền.
- Độ giống được tính thô bằng prompt. Cách chọn tốt hơn có thể giữ được nhiều giá trị hơn.
- Phép thử chỉ đo số lượt gọi Q. Chi phí dựng cây với corpus lớn hơn và tốc độ thật cần E2E để xác nhận.
