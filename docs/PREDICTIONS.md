# Registered memory predictions

Generated from [memory.yaml](../configs/predictions/memory.yaml). The registration commits retain the original protocol.

| ID | Registered condition | Registration commit |
| --- | --- | --- |
| P1 | fixed2_stop+mem_all nhanh hơn fixed2_stop: CI 95% > 1,00 và điểm ước lượng trong [1,03; 1,10] | `943e1bc` |
| P2 | fuse_stop+mem_all giảm lượt gọi Q 7–13% so với fuse_stop (replay dự đoán 10,3%) | `943e1bc` |
| P3 | fixed2_stop+mem_sim128 nhanh hơn fixed2_stop ít nhất 2% và giữ ≥ 60% mức lợi của mem_all | `943e1bc` |
| P4 | Bộ nhớ không đổi output: số câu khớp target của mỗi arm bộ nhớ lệch ≤ 5 so với arm gốc | `943e1bc` |
| P5 | fixed2_stop+mem_sim128 nhanh hơn fixed2_stop ≥ 5% (CI 95% > 1) và giữ ≥ 60% mức lợi của mem_all | `ee97a4c` |
| P6 | fixed2_stop+mem_sim64 nhanh hơn fixed2_stop ≥ 3% (CI 95% > 1) | `ee97a4c` |
| P7 | Chọn bộ nhớ tốn ≤ 10 ms mỗi câu | `ee97a4c` |
| P8 | fixed2_stop+mem_all lặp lại kết quả lần trước (1,086×): CI 95% > 1,00 | `ee97a4c` |
| P9 | Llama: fixed2_stop+mem_all nhanh hơn fixed2_stop, CI 95% > 1,00 và điểm ước lượng ≥ 1,02 | `23ea13e` |
| P10 | Llama: fixed2_stop+mem_sim64 nhanh hơn fixed2_stop (CI 95% > 1) và giữ ≥ 50% mức lợi của mem_all | `23ea13e` |
| P11 | Llama: mem_all giảm lượt gọi Q ≥ 7% so với fixed2_stop (Qwen: 11,6%) | `23ea13e` |
| P12 | Llama: fixed2_stop nhanh hơn target-only P ≥ 1,8× (phương pháp gốc tổng quát sang họ khác) | `23ea13e` |
| P13 | Code: fixed2_stop+mem_all nhanh hơn fixed2_stop, CI 95% > 1,00 và điểm ước lượng ≥ 1,03 | `23ea13e` |
| P14 | Code: fixed2_stop+mem_sim64 nhanh hơn fixed2_stop (CI 95% > 1) và giữ ≥ 50% mức lợi của mem_all | `23ea13e` |
| P15 | Code: lợi của mem_all trên MBPP lớn hơn trên HumanEval (corpus có MBPP ngoài test, cùng dạng đề) | `23ea13e` |
| P16 | SuffixDecoding cũng được lợi từ cùng corpus: suffix_decoding+mem_all nhanh hơn suffix_decoding (CI 95% > 1) | `23ea13e` |
| P17 | fixed2_stop+mem_sim64 (64 tài liệu) nhanh hơn cả suffix_decoding+mem_all và rest+mem_all (toàn corpus), CI 95% > 1 | `23ea13e` |
| P18 | fixed2_stop+mem_all lặp lại (1,084–1,086×): CI 95% > 1 và điểm ước lượng trong [1,06; 1,11] | `23ea13e` |
| P19 | Qwen toán: mem_cluster2 nhanh hơn fixed2_stop, CI 95% > 1, điểm ước lượng trong [1,06; 1,12] và giảm lượt Q ≥ 10% (replay 10,55%, GPU dự kiến ~12%) | `7266940` |
| P20 | Qwen toán: 2 cụm không kém cả kho: mem_cluster2 so với mem_all có điểm ước lượng ≥ 0,99 và số lượt Q không quá 1,01 lần của mem_all | `7266940` |
| P21 | Qwen toán: mem_cluster2 nhanh hơn mem_sim64, CI 95% > 1 | `7266940` |
| P22 | Llama: mem_cluster2 nhanh hơn fixed2_stop (CI 95% > 1, điểm ước lượng ≥ 1,03) và giữ ≥ 80% mức lợi của mem_all (P10 hỏng vì mem_sim64 chỉ giữ 37%) | `7266940` |
| P23 | Llama: mem_cluster2 dùng không nhiều lượt Q hơn mem_all và nhanh hơn mem_sim64 (CI 95% > 1) | `7266940` |
| P24 | Code: mem_cluster2 nhanh hơn fixed2_stop (CI 95% > 1) và giữ 60–100% mức lợi của mem_all, nhưng dùng nhiều lượt Q hơn mem_all (dự đoán âm: trên code cả kho tốt nhất, replay 8,34% so với 9,08%) | `7266940` |
| P25 | Định tuyến cụm ≤ 1 ms mỗi câu và bộ nhớ không đổi output: số câu khớp target của mỗi arm bộ nhớ lệch ≤ 5 so với fixed2_stop | `7266940` |
