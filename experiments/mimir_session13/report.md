# Phiên 13: phần còn lại của kịch bản 9

Không đạt: P190, P191.

Qwen 1.5B → 7B, 300/300 câu holdout, W = 64.

| Hằng số đóng băng | ms mỗi lượt drafter | token mỗi giây | một lượt đáng giá (token) | số câu |
|---|---|---|---|---|
| guide20 | 36.30 | 55.92 | 2.03 | 16 |
| guide80 | 36.76 | 52.51 | 1.93 | 76 |
| nomem | 31.23 | 25.34 | 0.79 | 16 |

| Cấu hình | token/giây | lượt drafter /100 | lượt target /100 | token mỗi bản nháp | tỉ trọng drafter | khớp target |
|---|---|---|---|---|---|---|
| Target một mình | 15.94 | – | 100.0 | – | – | 300 |
| Cùng drafter, không bộ nhớ, chi phí riêng | 25.15 | 89.42 | 14.82 | 6.032 | 0.692 | 275 |
| SuffixDecoding + cùng kho | 31.33 | – | 45.32 | – | – | 278 |
| **MimirDraft (selection)** | 50.04 | 28.21 | 11.34 | 9.488 | 0.512 | 276 |
| Selection, chi phí đo trên 80 câu | 49.97 | 28.48 | 11.18 | 9.723 | 0.516 | 277 |
| Selection, bỏ 7 văn bản trùng | 50.03 | 28.19 | 11.36 | 9.452 | 0.511 | 276 |
| Cố định tinh chỉnh, luật chi phí cũ | 51.56 | 28.38 | 10.73 | 10.03 | 0.513 | 275 |
| MimirDraft-L, luật chi phí cũ | 51.67 | 28.25 | 10.75 | 9.998 | 0.511 | 275 |
| MimirDraft-L + điểm cố định, luật chi phí cũ | 52.0 | 27.83 | 10.72 | 10.072 | 0.51 | 275 |

Tỉ số tốc độ, CI 95%:

| A nhanh hơn B | all | math500 | mbpp | gsm8k | humaneval |
|---|---|---|---|---|---|
| **MimirDraft (selection)** / Target một mình | 3,140 [3,082; 3,198] | 3,159 [3,037; 3,284] | 3,072 [2,970; 3,181] | 3,066 [2,972; 3,160] | 3,367 [3,219; 3,524] |
| **MimirDraft (selection)** / SuffixDecoding + cùng kho | 1,597 [1,578; 1,616] | 1,747 [1,705; 1,789] | 1,472 [1,440; 1,503] | 1,759 [1,721; 1,797] | 1,393 [1,334; 1,453] |
| **MimirDraft (selection)** / Cùng drafter, không bộ nhớ, chi phí riêng | 1,990 [1,961; 2,019] | 1,959 [1,903; 2,018] | 1,990 [1,936; 2,046] | 1,931 [1,887; 1,975] | 2,123 [2,046; 2,205] |
| Cùng drafter, không bộ nhớ, chi phí riêng / Target một mình | 1,578 [1,569; 1,588] | 1,612 [1,591; 1,633] | 1,544 [1,528; 1,560] | 1,588 [1,568; 1,608] | 1,586 [1,564; 1,607] |
| **MimirDraft (selection)** / Cố định tinh chỉnh, luật chi phí cũ | 0,971 [0,966; 0,975] | 0,965 [0,955; 0,975] | 0,969 [0,961; 0,977] | 0,978 [0,970; 0,986] | 0,973 [0,964; 0,982] |
| **MimirDraft (selection)** / MimirDraft-L, luật chi phí cũ | 0,969 [0,963; 0,974] | 0,956 [0,944; 0,967] | 0,964 [0,955; 0,973] | 0,987 [0,977; 0,996] | 0,971 [0,961; 0,981] |
| **MimirDraft (selection)** / MimirDraft-L + điểm cố định, luật chi phí cũ | 0,963 [0,958; 0,967] | 0,956 [0,944; 0,967] | 0,957 [0,950; 0,964] | 0,974 [0,966; 0,982] | 0,968 [0,956; 0,980] |
| Selection, chi phí đo trên 80 câu / **MimirDraft (selection)** | 0,999 [0,996; 1,002] | 1,001 [0,994; 1,008] | 1,002 [0,997; 1,007] | 0,992 [0,987; 0,997] | 0,997 [0,993; 1,001] |
| Selection, bỏ 7 văn bản trùng / **MimirDraft (selection)** | 1,000 [0,998; 1,002] | 1,000 [0,996; 1,004] | 1,002 [0,997; 1,006] | 0,995 [0,991; 0,999] | 1,002 [0,997; 1,008] |
| Selection, chi phí đo trên 80 câu / Cố định tinh chỉnh, luật chi phí cũ | 0,969 [0,965; 0,974] | 0,965 [0,955; 0,976] | 0,971 [0,964; 0,979] | 0,970 [0,961; 0,980] | 0,970 [0,961; 0,979] |
| MimirDraft-L, luật chi phí cũ / Cố định tinh chỉnh, luật chi phí cũ | 1,002 [0,998; 1,006] | 1,009 [1,001; 1,017] | 1,005 [0,997; 1,013] | 0,991 [0,984; 0,999] | 1,002 [0,993; 1,011] |
| MimirDraft-L + điểm cố định, luật chi phí cũ / Cố định tinh chỉnh, luật chi phí cũ | 1,008 [1,005; 1,012] | 1,010 [1,004; 1,016] | 1,013 [1,006; 1,019] | 1,004 [0,997; 1,011] | 1,005 [0,997; 1,014] |
| MimirDraft-L, luật chi phí cũ / SuffixDecoding + cùng kho | 1,649 [1,629; 1,668] | 1,827 [1,786; 1,868] | 1,526 [1,494; 1,559] | 1,783 [1,740; 1,823] | 1,435 [1,376; 1,494] |

Bỏ 7 văn bản trùng: lượt drafter mỗi token đổi -0,06 [-0,29; 0,18]%.

| Selection | chính sách tốt nhất | hơn tốt nhất (%) | cận (%) | rút π0 | chờ phát lại (ms/vòng) |
|---|---|---|---|---|---|
| **MimirDraft (selection)** | tuned | 0.087 | 0.524 | 0.9575 | 0.0056 |
| Selection, chi phí đo trên 80 câu | tuned | 0.019 | 0.517 | 0.943 | 0.0056 |
| Selection, bỏ 7 văn bản trùng | tuned | 0.043 | 0.523 | 0.9669 | 0.0055 |

Lệch output so với target: 193 chỗ, chênh logit lớn nhất 0.0625.

| Dự đoán | Kết quả |
|---|---|
| P165 | đứng |
| P166 | đứng |
| P167 | đứng |
| P168 | đứng |
| P190 | hỏng |
| P191 | hỏng |
| P192 | đứng |
| P193 | đứng |
| P194 | đứng |
| P195 | đứng |
| P196 | đứng |
| P197 | đứng |
