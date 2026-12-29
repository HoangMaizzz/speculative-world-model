# Kịch bản 9: selection và reference rule trên GPU

Không đạt: P180, P184.

Qwen 1.5B → 7B, 300/300 câu holdout, W = 64.

Chi phí đóng băng: 37.37 ms mỗi lượt drafter, 55.34 token mỗi giây.

## Kho thường

| Cấu hình | token/giây | so với target | lượt drafter /100 | lượt target /100 | tỉ trọng drafter | khớp target | MimirDraft nhanh hơn, CI 95% |
|---|---|---|---|---|---|---|---|
| Target một mình | 15.94 | 1 | – | 100.0 | – | 300 | 3,123 [3,068; 3,181] |
| SuffixDecoding + cùng kho | 31.3 | 1,96 [1,92; 2,00] | – | 45.32 | – | 278 | 1,591 [1,572; 1,610] |
| Cùng drafter, không bộ nhớ | 18.75 | 1,18 [1,17; 1,18] | 50.06 | 50.05 | 0.327 | 274 | 2,656 [2,610; 2,705] |
| Cố định tinh chỉnh (π0) | 49.95 | 3,13 [3,08; 3,19] | 27.98 | 11.4 | 0.517 | 275 | 0,997 [0,996; 0,998] |
| MimirDraft-L | 50.05 | 3,14 [3,08; 3,20] | 27.9 | 11.39 | 0.517 | 275 | 0,995 [0,991; 0,999] |
| **MimirDraft (selection)** | 49.8 | 3,12 [3,07; 3,18] | 27.99 | 11.4 | 0.516 | 275 | – |

| Nhóm | Target một mình | SuffixDecoding + cùng kho | Cùng drafter, không bộ nhớ | Cố định tinh chỉnh (π0) | MimirDraft-L |
|---|---|---|---|---|---|
| all | 3,123 [3,068; 3,181] | 1,591 [1,572; 1,610] | 2,656 [2,610; 2,705] | 0,997 [0,996; 0,998] | 0,995 [0,991; 0,999] |
| math500 | 3,147 [3,029; 3,270] | 1,744 [1,702; 1,785] | 2,675 [2,575; 2,779] | 0,998 [0,995; 1,001] | 0,992 [0,984; 1,000] |
| mbpp | 3,067 [2,969; 3,173] | 1,471 [1,439; 1,503] | 2,610 [2,526; 2,701] | 0,996 [0,994; 0,998] | 0,993 [0,984; 1,002] |
| gsm8k | 3,033 [2,937; 3,129] | 1,743 [1,704; 1,780] | 2,576 [2,496; 2,656] | 0,998 [0,995; 1,001] | 1,006 [0,999; 1,012] |
| humaneval | 3,343 [3,195; 3,500] | 1,385 [1,325; 1,445] | 2,849 [2,722; 2,982] | 0,997 [0,994; 0,999] | 0,988 [0,979; 0,998] |

## Thêm 4 nguồn vô ích

| Cấu hình | token/giây | so với target | lượt drafter /100 | lượt target /100 | tỉ trọng drafter | khớp target | MimirDraft nhanh hơn, CI 95% |
|---|---|---|---|---|---|---|---|
| SuffixDecoding + cùng kho, thêm 4 nguồn vô ích | 31.07 | 1,95 [1,91; 1,99] | – | 45.66 | – | 275 | 1,602 [1,583; 1,621] |
| Cố định tinh chỉnh (π0), thêm 4 nguồn vô ích | 45.06 | 2,83 [2,78; 2,87] | 31.62 | 12.55 | 0.532 | 276 | 1,104 [1,098; 1,111] |
| MimirDraft-L, thêm 4 nguồn vô ích | 49.11 | 3,08 [3,02; 3,14] | 28.24 | 11.48 | 0.522 | 274 | 1,013 [1,009; 1,018] |
| **MimirDraft (selection)**, thêm 4 nguồn vô ích | 49.77 | 3,12 [3,07; 3,18] | 28.02 | 11.4 | 0.517 | 276 | – |

| Nhóm | SuffixDecoding + cùng kho, thêm 4 nguồn vô ích | Cố định tinh chỉnh (π0), thêm 4 nguồn vô ích | MimirDraft-L, thêm 4 nguồn vô ích |
|---|---|---|---|
| all | 1,602 [1,583; 1,621] | 1,104 [1,098; 1,111] | 1,013 [1,009; 1,018] |
| math500 | 1,746 [1,706; 1,787] | 1,110 [1,095; 1,126] | 1,010 [1,000; 1,020] |
| mbpp | 1,490 [1,457; 1,523] | 1,116 [1,107; 1,126] | 1,010 [1,002; 1,019] |
| gsm8k | 1,752 [1,714; 1,789] | 1,092 [1,081; 1,103] | 1,022 [1,014; 1,030] |
| humaneval | 1,390 [1,330; 1,450] | 1,088 [1,074; 1,104] | 1,011 [1,001; 1,020] |

## Bốn nguồn vô ích làm mỗi cấu hình

| Cấu hình | chậm đi (lần) | thêm lượt drafter (%) |
|---|---|---|
| SuffixDecoding + cùng kho | 1,007 [1,004; 1,011] | – |
| Cố định tinh chỉnh (π0) | 1,109 [1,102; 1,115] | 13,0 [12,0; 14,0] |
| MimirDraft-L | 1,019 [1,015; 1,023] | 1,2 [0,8; 1,7] |
| **MimirDraft (selection)** | 1,001 [0,999; 1,002] | 0,1 [-0,1; 0,3] |

## Selection

**MimirDraft (selection)**: 5 chính sách, 8388 vòng. Tốt nhất: tuned (20594 lượt). Đã dùng 20604 lượt, hơn chính sách tốt nhất 0.049%; trung bình theo phép rút hơn 0.075%, cận 0.529% (đúng). Phát lại 2.288 ms mỗi vòng, target phải chờ 0.0065 ms (lâu nhất 0.05 ms).

| Chính sách | lượt drafter nếu dùng một mình | tỉ lệ được rút |
|---|---|---|
| cố định viết tay | 23758 | 0.0013 |
| bảng đếm | 22521 | 0.0014 |
| cố định tinh chỉnh | 20594 | 0.9694 |
| MimirDraft-L | 21275 | 0.0036 |
| MimirDraft-L + điểm cố định | 20756 | 0.0243 |

**MimirDraft (selection)**, thêm 4 nguồn vô ích: 10 chính sách, 8391 vòng. Tốt nhất: tuned (20594 lượt). Đã dùng 20631 lượt, hơn chính sách tốt nhất 0.18%; trung bình theo phép rút hơn 0.152%, cận 1.155% (đúng). Phát lại 9.707 ms mỗi vòng, target phải chờ 0.0066 ms (lâu nhất 0.04 ms).

| Chính sách | lượt drafter nếu dùng một mình | tỉ lệ được rút |
|---|---|---|
| cố định viết tay, có nguồn vô ích | 29996 | 0.0 |
| bảng đếm, có nguồn vô ích | 26026 | 0.0002 |
| cố định tinh chỉnh, có nguồn vô ích | 25682 | 0.0002 |
| MimirDraft-L, có nguồn vô ích | 21665 | 0.0013 |
| MimirDraft-L + điểm cố định, có nguồn vô ích | 21153 | 0.0018 |
| cố định viết tay | 23771 | 0.001 |
| bảng đếm | 22533 | 0.0007 |
| cố định tinh chỉnh | 20594 | 0.8987 |
| MimirDraft-L | 21278 | 0.0043 |
| MimirDraft-L + điểm cố định | 20742 | 0.0918 |

## Kiểm tra

- Bản nháp giống π0 chạy một mình, **MimirDraft (selection)**: 8248/8326 vòng (99.06%).
- Bản nháp giống π0 chạy một mình, **MimirDraft (selection)**, thêm 4 nguồn vô ích: 8056/8234 vòng (97.84%).
- Phát lại π0 cho 20594 lượt, π0 chạy một mình dùng 20595 (lệch -0.005%).
- Lệch output so với target: 222 chỗ, chênh logit lớn nhất 0.0625. Lệch bản nháp: chênh logit lớn nhất 0.0312.

| Dự đoán | Kết quả |
|---|---|
| P178 | đứng |
| P179 | đứng |
| P180 | hỏng |
| P181 | đứng |
| P182 | đứng |
| P183 | đứng |
| P184 | hỏng |
| P185 | đứng |
| P186 | đứng |
| P187 | đứng |
| P188 | đứng |
| P189 | đứng |
