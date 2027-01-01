# Kịch bản 12: tham chiếu thay đổi và bộ nhớ ở target

Mọi dự đoán đều đứng.

300/300 câu, W = 64.

| Hằng số | ms mỗi lượt drafter | ms mỗi lượt target | token mỗi giây | một lượt đáng giá (token) |
|---|---|---|---|---|
| bare | 28.04 | 91.6 | 47.95 | 1.34 |
| scored_noisy | 23.67 | 75.9 | 71.55 | 1.69 |

| Cấu hình | token/giây | lượt drafter /100 | lượt target /100 | token mỗi bản nháp | tỉ trọng drafter | khớp target |
|---|---|---|---|---|---|---|
| N1. Tinh chỉnh tay, bỏ kho | 58.66 | 36.32 | 10.99 | 10.084 | 0.49 | 274 |
| N2. + kho và 4 nguồn nhiễu, learned weights + điểm cố định | 64.4 | 29.77 | 10.57 | 10.833 | 0.456 | 270 |
| N3. + kho và 4 nguồn nhiễu, **MimirDraft**, tham chiếu N1 | 62.88 | 30.09 | 11.01 | 9.961 | 0.452 | 274 |
| N4. + kho và 4 nguồn nhiễu, **MimirDraft**, tham chiếu thay đổi | 64.31 | 29.81 | 10.56 | 10.827 | 0.457 | 271 |
| N5. như N2, 32 nút ở target | 72.04 | 24.9 | 9.19 | 9.785 | 0.437 | 273 |
| N6. như N3, 32 nút ở target | 67.89 | 26.21 | 10.01 | 8.932 | 0.426 | 267 |
| N7. như N4, 32 nút ở target | 71.74 | 24.92 | 9.22 | 9.774 | 0.437 | 271 |
| N8. chỉ kho, **MimirDraft**, tham chiếu tinh chỉnh tay, 32 nút | 73.03 | 25.02 | 9.19 | 9.793 | 0.429 | 277 |
| N9. chỉ kho, **MimirDraft**, tham chiếu thay đổi, 32 nút | 73.03 | 25.02 | 9.19 | 9.782 | 0.429 | 268 |
| N10. N1 với 32 nút ở target (thêm ngoài kịch bản) | 63.45 | 31.76 | 10.01 | 8.947 | 0.464 | 268 |

Trung vị và phân vị 95%:

| Cấu hình | ms mỗi token, theo câu | phát lại, ms/vòng | target chờ, ms/vòng |
|---|---|---|---|
| N1. Tinh chỉnh tay, bỏ kho | 16.644; 22.626 | 0.0; 0.0 | 0.0; 0.001 |
| N2. + kho và 4 nguồn nhiễu, learned weights + điểm cố định | 15.325; 20.398 | 0.0; 0.0 | 0.0; 0.001 |
| N3. + kho và 4 nguồn nhiễu, **MimirDraft**, tham chiếu N1 | 15.533; 20.961 | 6.408; 13.477 | 0.004; 0.005 |
| N4. + kho và 4 nguồn nhiễu, **MimirDraft**, tham chiếu thay đổi | 15.274; 20.378 | 6.459; 13.417 | 0.003; 0.005 |
| N5. như N2, 32 nút ở target | 13.674; 19.331 | 0.0; 0.0 | 0.001; 0.001 |
| N6. như N3, 32 nút ở target | 14.536; 20.742 | 5.928; 13.093 | 0.004; 0.005 |
| N7. như N4, 32 nút ở target | 13.705; 19.472 | 6.429; 13.615 | 0.004; 0.005 |
| N8. chỉ kho, **MimirDraft**, tham chiếu tinh chỉnh tay, 32 nút | 13.583; 19.15 | 1.927; 4.296 | 0.004; 0.005 |
| N9. chỉ kho, **MimirDraft**, tham chiếu thay đổi, 32 nút | 13.454; 19.218 | 1.387; 3.22 | 0.003; 0.004 |
| N10. N1 với 32 nút ở target (thêm ngoài kịch bản) | 15.619; 21.479 | 0.0; 0.0 | 0.0; 0.001 |

Tỉ số tốc độ, CI 95%:

| A nhanh hơn B | all | math500 | mbpp | gsm8k | humaneval |
|---|---|---|---|---|---|
| N2 / N1 | 1,098 [1,090; 1,106] | 1,107 [1,091; 1,124] | 1,116 [1,101; 1,133] | 1,061 [1,049; 1,074] | 1,098 [1,078; 1,121] |
| N3 / N1 | 1,072 [1,065; 1,079] | 1,085 [1,070; 1,100] | 1,087 [1,074; 1,100] | 1,037 [1,025; 1,049] | 1,073 [1,056; 1,091] |
| N4 / N1 | 1,096 [1,088; 1,105] | 1,105 [1,089; 1,122] | 1,116 [1,101; 1,132] | 1,058 [1,045; 1,070] | 1,098 [1,078; 1,120] |
| N5 / N1 | 1,228 [1,216; 1,241] | 1,211 [1,186; 1,236] | 1,262 [1,237; 1,288] | 1,160 [1,143; 1,178] | 1,288 [1,255; 1,323] |
| N6 / N1 | 1,157 [1,148; 1,167] | 1,152 [1,134; 1,171] | 1,171 [1,152; 1,192] | 1,116 [1,101; 1,130] | 1,197 [1,174; 1,222] |
| N7 / N1 | 1,223 [1,212; 1,235] | 1,212 [1,191; 1,235] | 1,254 [1,230; 1,280] | 1,155 [1,139; 1,171] | 1,278 [1,246; 1,314] |
| N8 / N1 | 1,245 [1,234; 1,257] | 1,243 [1,219; 1,268] | 1,270 [1,246; 1,294] | 1,177 [1,161; 1,194] | 1,300 [1,270; 1,333] |
| N9 / N1 | 1,245 [1,234; 1,257] | 1,245 [1,221; 1,270] | 1,271 [1,248; 1,296] | 1,177 [1,160; 1,193] | 1,293 [1,263; 1,327] |
| N10 / N1 | 1,082 [1,074; 1,089] | 1,062 [1,047; 1,078] | 1,087 [1,074; 1,101] | 1,076 [1,063; 1,089] | 1,109 [1,087; 1,133] |
| N4 / N3 | 1,023 [1,018; 1,027] | 1,019 [1,011; 1,028] | 1,027 [1,019; 1,035] | 1,020 [1,012; 1,029] | 1,023 [1,014; 1,033] |
| N4 / N2 | 0,999 [0,997; 1,000] | 0,998 [0,996; 1,001] | 1,000 [0,997; 1,002] | 0,997 [0,994; 0,999] | 1,000 [0,997; 1,002] |
| N7 / N6 | 1,057 [1,050; 1,063] | 1,052 [1,040; 1,063] | 1,071 [1,058; 1,084] | 1,035 [1,025; 1,046] | 1,067 [1,051; 1,086] |
| N7 / N5 | 0,996 [0,992; 0,999] | 1,001 [0,995; 1,008] | 0,994 [0,989; 0,999] | 0,995 [0,988; 1,001] | 0,992 [0,983; 1,000] |
| N9 / N8 | 1,000 [0,998; 1,001] | 1,002 [0,999; 1,005] | 1,001 [0,999; 1,004] | 1,000 [0,998; 1,002] | 0,995 [0,989; 0,999] |
| N5 / N2 | 1,119 [1,110; 1,127] | 1,094 [1,077; 1,111] | 1,130 [1,116; 1,146] | 1,093 [1,078; 1,109] | 1,172 [1,149; 1,197] |
| N6 / N3 | 1,080 [1,072; 1,087] | 1,062 [1,050; 1,075] | 1,078 [1,064; 1,093] | 1,076 [1,062; 1,089] | 1,116 [1,096; 1,137] |
| N7 / N4 | 1,115 [1,107; 1,124] | 1,097 [1,082; 1,112] | 1,124 [1,109; 1,141] | 1,092 [1,080; 1,105] | 1,164 [1,141; 1,188] |
| N6 / N10 | 1,070 [1,063; 1,077] | 1,085 [1,069; 1,102] | 1,078 [1,065; 1,091] | 1,037 [1,027; 1,048] | 1,080 [1,060; 1,101] |
| N7 / N10 | 1,131 [1,120; 1,142] | 1,141 [1,119; 1,164] | 1,154 [1,133; 1,177] | 1,073 [1,057; 1,090] | 1,152 [1,122; 1,188] |

| Cùng tham chiếu | vòng có bản nháp giống hệt | lượt target mỗi token (%) |
|---|---|---|
| N6 / N10 | 6161/6610 (93.21%) | 0,01 [-0,32; 0,34] |

| Selection | chính sách tốt nhất | hơn tốt nhất (%) | cận (%) | rút nhiều nhất | phát lại, chờ (ms/vòng) |
|---|---|---|---|---|---|
| N3. + kho và 4 nguồn nhiễu, **MimirDraft**, tham chiếu N1 | mimirx:hsrdn | 0.181 | 1.069 | mimirx:hsrdn (0.9323) | 6.996, 0.0034 |
| N4. + kho và 4 nguồn nhiễu, **MimirDraft**, tham chiếu thay đổi | mimirx:hsrdn | 0.146 | 1.168 | mimirx:hsrdn (0.9645) | 6.956, 0.0033 |
| N6. như N3, 32 nút ở target | mimirx:hsrdn | 0.26 | 1.14 | mimirx:hsrdn (0.9237) | 6.621, 0.0034 |
| N7. như N4, 32 nút ở target | mimirx:hsrdn | 0.142 | 1.266 | mimirx:hsrdn (0.9766) | 7.014, 0.0034 |
| N8. chỉ kho, **MimirDraft**, tham chiếu tinh chỉnh tay, 32 nút | tuned:hsrd | 0.005 | 0.55 | tuned:hsrd (0.9098) | 2.139, 0.0033 |
| N9. chỉ kho, **MimirDraft**, tham chiếu thay đổi, 32 nút | tuned:hsrd | 0.054 | 0.548 | tuned:hsrd (0.9106) | 1.543, 0.0033 |

| Tham chiếu | số lần đổi | lần đổi cuối (vòng) | số vòng mỗi chính sách làm tham chiếu | khác với dãy tính lại từ V |
|---|---|---|---|---|
| N3. + kho và 4 nguồn nhiễu, **MimirDraft**, tham chiếu N1 | 0 | 0 | tuned:hrd 8109 | 0 |
| N4. + kho và 4 nguồn nhiễu, **MimirDraft**, tham chiếu thay đổi | 5 | 63 | tuned:hrd 1; tuned:hsrdn 8; mimir:hsrdn 23; mimirx:hsrdn 7748 | 0 |
| N6. như N3, 32 nút ở target | 0 | 0 | tuned:hrd 7368 | 0 |
| N7. như N4, 32 nút ở target | 3 | 7 | tuned:hrd 1; bucket:hsrdn 1; tuned:hsrdn 5; mimirx:hsrdn 6778 | 0 |
| N8. chỉ kho, **MimirDraft**, tham chiếu tinh chỉnh tay, 32 nút | 0 | 0 | tuned:hsrd 6765 | 0 |
| N9. chỉ kho, **MimirDraft**, tham chiếu thay đổi, 32 nút | 5 | 14 | fixed:hsrd 6; tuned:hsrd 6757; mimirx:hsrd 3 | 0 |

| Selection | số lượt kỳ vọng | chính sách tốt nhất | cận trên của định lý |
|---|---|---|---|
| N3. + kho và 4 nguồn nhiễu, **MimirDraft**, tham chiếu N1 | 22151.2 | 22115.0 | 22351.4 |
| N4. + kho và 4 nguồn nhiễu, **MimirDraft**, tham chiếu thay đổi | 21949.2 | 21917.0 | 22172.9 |
| N6. như N3, 32 nút ở target | 19275.1 | 19239.0 | 19458.3 |
| N7. như N4, 32 nút ở target | 18352.5 | 18324.0 | 18556.0 |
| N8. chỉ kho, **MimirDraft**, tham chiếu tinh chỉnh tay, 32 nút | 18425.2 | 18407.0 | 18508.2 |
| N9. chỉ kho, **MimirDraft**, tham chiếu thay đổi, 32 nút | 18422.8 | 18405.0 | 18505.9 |

| Nút thêm ở target | nút mỗi vòng | token nhận từ các nút đó, trên 100 token |
|---|---|---|
| N5. như N2, 32 nút ở target | 31.93 | 21.9 |
| N6. như N3, 32 nút ở target | 31.9 | 19.35 |
| N7. như N4, 32 nút ở target | 31.94 | 21.93 |
| N8. chỉ kho, **MimirDraft**, tham chiếu tinh chỉnh tay, 32 nút | 31.92 | 21.7 |
| N9. chỉ kho, **MimirDraft**, tham chiếu thay đổi, 32 nút | 31.92 | 21.66 |
| N10. N1 với 32 nút ở target (thêm ngoài kịch bản) | 31.9 | 19.29 |

Tỉ số tốc độ, trung bình ± độ lệch chuẩn bootstrap: N2 / N1 1.0979 ± 0.0042; N3 / N1 1.0721 ± 0.0036; N4 / N1 1.0964 ± 0.0042; N5 / N1 1.2283 ± 0.0064; N6 / N1 1.1573 ± 0.0049; N7 / N1 1.2231 ± 0.0061; N8 / N1 1.2452 ± 0.0061; N9 / N1 1.2451 ± 0.0061; N10 / N1 1.0816 ± 0.0039; N4 / N3 1.0227 ± 0.0022; N4 / N2 0.9986 ± 0.0006; N7 / N6 1.0568 ± 0.0034; N7 / N5 0.9958 ± 0.0017; N9 / N8 0.9999 ± 0.0008; N5 / N2 1.1187 ± 0.0044; N6 / N3 1.0795 ± 0.0039; N7 / N4 1.1156 ± 0.0042; N6 / N10 1.0700 ± 0.0038; N7 / N10 1.1308 ± 0.0058.

| Câu trả lời đúng (output tối đa 256 token) | đúng | chạm giới hạn |
|---|---|---|
| N1. Tinh chỉnh tay, bỏ kho | 116/300 | 235 |
| N10. N1 với 32 nút ở target (thêm ngoài kịch bản) | 114/300 | 236 |
| N2. + kho và 4 nguồn nhiễu, learned weights + điểm cố định | 115/300 | 236 |
| N3. + kho và 4 nguồn nhiễu, **MimirDraft**, tham chiếu N1 | 115/300 | 236 |
| N4. + kho và 4 nguồn nhiễu, **MimirDraft**, tham chiếu thay đổi | 115/300 | 236 |
| N5. như N2, 32 nút ở target | 115/300 | 236 |
| N6. như N3, 32 nút ở target | 115/300 | 235 |
| N7. như N4, 32 nút ở target | 115/300 | 237 |
| N8. chỉ kho, **MimirDraft**, tham chiếu tinh chỉnh tay, 32 nút | 115/300 | 236 |
| N9. chỉ kho, **MimirDraft**, tham chiếu thay đổi, 32 nút | 114/300 | 236 |

Dựng cây ở target, ms mỗi vòng (đã tính vào thời gian): {'N5': 1.631, 'N6': 0.211, 'N7': 1.71, 'N8': 0.424, 'N9': 0.432, 'N10': 0.213}.

Lệch output so với target: 287 chỗ, chênh logit lớn nhất 0.0312. Lệch bản nháp: chênh logit lớn nhất 0.0156.

| Điều kiện của kịch bản | Kết quả |
|---|---|
| cận dưới 95% của N4/N3 và N7/N6 đều > 1 | đạt |
| N7 không chậm hơn N5 quá 1% | đạt |
| cận dưới 95% của N9/N8 ≥ 0,995 | đạt |
| số drafter call kỳ vọng không vượt cận trên của định lý | đạt |

| Dự đoán | Kết quả |
|---|---|
| P275 | đứng |
| P276 | đứng |
| P277 | đứng |
| P278 | đứng |

# Kịch bản 10 trên GB10, phần A: Qwen, 300 câu holdout

Mọi dự đoán đều đứng.

300/300 câu, W = 64.

| Hằng số | ms mỗi lượt drafter | ms mỗi lượt target | token mỗi giây | một lượt đáng giá (token) |
|---|---|---|---|---|
| bare | 28.04 | 91.6 | 47.95 | 1.34 |
| full | 28.81 | 92.9 | 59.24 | 1.71 |
| noisy | 23.24 | 75.1 | 65.47 | 1.52 |
| nomem | 25.20 | 88.2 | 28.89 | 0.73 |
| scored_noisy | 23.67 | 75.9 | 71.55 | 1.69 |

| Cấu hình | token/giây | lượt drafter /100 | lượt target /100 | token mỗi bản nháp | tỉ trọng drafter | khớp target |
|---|---|---|---|---|---|---|
| Target một mình | 12.73 | – | 100.0 | – | – | 300 |
| SuffixDecoding + cùng kho | 32.0 | – | 45.6 | – | – | 272 |
| Token Recycling | 35.58 | – | 33.68 | – | – | 274 |
| Cùng drafter, không bộ nhớ | 34.23 | 92.13 | 13.85 | 6.651 | 0.645 | 275 |
| Cố định tinh chỉnh, luật chi phí | 66.0 | 29.37 | 10.34 | 10.743 | 0.451 | 269 |
| **MimirDraft** | 64.62 | 29.3 | 10.85 | 10.281 | 0.443 | 273 |
| **MimirDraft**, bỏ kho và output các câu trước | 58.51 | 36.31 | 11.01 | 10.064 | 0.49 | 272 |
| Cố định tinh chỉnh, thêm 4 nguồn vô ích | 59.47 | 34.14 | 11.15 | 9.657 | 0.477 | 271 |
| **MimirDraft**, thêm 4 nguồn vô ích | 64.51 | 29.31 | 10.86 | 10.268 | 0.443 | 273 |
| Cố định tinh chỉnh, luật chi phí, 32 nút ở target | 73.78 | 24.9 | 9.03 | 9.891 | 0.43 | 276 |
| **MimirDraft**, tham chiếu thay đổi, 32 nút ở target (N9) | 73.0 | 25.02 | 9.19 | 9.782 | 0.429 | 268 |
| như trên, bỏ kho và output các câu trước | 63.75 | 31.43 | 9.95 | 8.994 | 0.463 | 274 |

Trung vị và phân vị 95%:

| Cấu hình | ms mỗi token, theo câu | phát lại, ms/vòng | target chờ, ms/vòng |
|---|---|---|---|
| Target một mình | 78.521; 78.95 | – | – |
| SuffixDecoding + cùng kho | 32.43; 40.213 | – | – |
| Token Recycling | 28.013; 32.167 | – | – |
| Cùng drafter, không bộ nhớ | 28.972; 33.363 | 0.0; 0.0 | 0.0; 0.001 |
| Cố định tinh chỉnh, luật chi phí | 14.899; 20.27 | – | – |
| **MimirDraft** | 15.131; 20.493 | 1.696; 3.877 | 0.003; 0.004 |
| **MimirDraft**, bỏ kho và output các câu trước | 16.635; 22.724 | 0.644; 1.727 | 0.003; 0.004 |
| Cố định tinh chỉnh, thêm 4 nguồn vô ích | 16.38; 21.776 | 0.0; 0.0 | 0.0; 0.001 |
| **MimirDraft**, thêm 4 nguồn vô ích | 15.155; 20.559 | 9.616; 20.007 | 0.003; 0.004 |
| Cố định tinh chỉnh, luật chi phí, 32 nút ở target | 13.412; 18.688 | – | – |
| **MimirDraft**, tham chiếu thay đổi, 32 nút ở target (N9) | 13.447; 19.25 | 1.929; 4.495 | 0.003; 0.004 |
| như trên, bỏ kho và output các câu trước | 15.583; 21.52 | 0.588; 1.464 | 0.003; 0.005 |

Tỉ số tốc độ, CI 95%:

| A nhanh hơn B | all | math500 | mbpp | gsm8k | humaneval |
|---|---|---|---|---|---|
| select / target_ar | 5,077 [4,977; 5,178] | 5,218 [4,996; 5,448] | 4,911 [4,741; 5,092] | 4,976 [4,801; 5,153] | 5,370 [5,129; 5,621] |
| select / suffix_decoding+mem_all | 2,019 [1,991; 2,047] | 2,256 [2,188; 2,325] | 1,843 [1,798; 1,889] | 2,236 [2,179; 2,293] | 1,725 [1,642; 1,807] |
| select / token_recycling | 1,816 [1,787; 1,847] | 1,816 [1,756; 1,880] | 1,824 [1,768; 1,882] | 1,718 [1,664; 1,772] | 1,943 [1,876; 2,015] |
| select / nomem | 1,888 [1,862; 1,915] | 1,880 [1,826; 1,938] | 1,879 [1,833; 1,928] | 1,846 [1,801; 1,892] | 1,980 [1,915; 2,049] |
| select / tuned_cost | 0,979 [0,975; 0,984] | 0,976 [0,966; 0,986] | 0,978 [0,970; 0,986] | 0,981 [0,973; 0,989] | 0,983 [0,972; 0,993] |
| select / select_bare | 1,105 [1,096; 1,113] | 1,113 [1,097; 1,131] | 1,117 [1,101; 1,134] | 1,074 [1,062; 1,087] | 1,110 [1,089; 1,132] |
| select_bare / suffix_decoding+mem_all | 1,828 [1,799; 1,857] | 2,026 [1,964; 2,090] | 1,651 [1,603; 1,700] | 2,083 [2,025; 2,141] | 1,554 [1,471; 1,638] |
| select_bare / token_recycling | 1,644 [1,618; 1,672] | 1,631 [1,581; 1,683] | 1,633 [1,587; 1,683] | 1,599 [1,547; 1,653] | 1,751 [1,687; 1,820] |
| select_noisy / tuned_noisy | 1,085 [1,079; 1,091] | 1,100 [1,086; 1,115] | 1,090 [1,079; 1,100] | 1,071 [1,061; 1,081] | 1,071 [1,058; 1,086] |
| select_noisy / select | 0,998 [0,997; 1,000] | 1,000 [0,998; 1,002] | 0,998 [0,995; 1,000] | 0,997 [0,995; 0,999] | 0,999 [0,997; 1,002] |
| nomem / target_ar | 2,689 [2,668; 2,710] | 2,775 [2,731; 2,819] | 2,614 [2,578; 2,650] | 2,695 [2,655; 2,736] | 2,712 [2,666; 2,759] |
| tuned_cost32 / tuned_cost | 1,118 [1,110; 1,126] | 1,095 [1,079; 1,110] | 1,129 [1,115; 1,143] | 1,099 [1,086; 1,112] | 1,160 [1,141; 1,181] |
| moving32 / target_ar | 5,736 [5,604; 5,870] | 5,847 [5,579; 6,126] | 5,592 [5,365; 5,844] | 5,484 [5,278; 5,693] | 6,268 [5,908; 6,650] |
| moving32 / suffix_decoding+mem_all | 2,281 [2,251; 2,312] | 2,528 [2,452; 2,607] | 2,099 [2,054; 2,144] | 2,465 [2,400; 2,530] | 2,014 [1,939; 2,091] |
| moving32 / token_recycling | 2,052 [2,013; 2,092] | 2,035 [1,960; 2,114] | 2,076 [2,003; 2,157] | 1,893 [1,833; 1,955] | 2,268 [2,164; 2,382] |
| moving32 / select | 1,130 [1,122; 1,138] | 1,121 [1,106; 1,135] | 1,139 [1,125; 1,154] | 1,102 [1,088; 1,117] | 1,167 [1,145; 1,192] |
| moving32 / tuned_cost32 | 0,990 [0,986; 0,993] | 0,999 [0,992; 1,007] | 0,987 [0,981; 0,993] | 0,984 [0,977; 0,990] | 0,989 [0,981; 0,996] |
| moving32_bare / suffix_decoding+mem_all | 1,992 [1,959; 2,025] | 2,162 [2,095; 2,233] | 1,815 [1,759; 1,871] | 2,244 [2,175; 2,315] | 1,743 [1,648; 1,837] |
| moving32_bare / token_recycling | 1,792 [1,758; 1,826] | 1,741 [1,686; 1,798] | 1,796 [1,736; 1,860] | 1,724 [1,659; 1,789] | 1,964 [1,865; 2,071] |
| moving32_bare / select_bare | 1,090 [1,082; 1,097] | 1,067 [1,055; 1,080] | 1,099 [1,087; 1,112] | 1,078 [1,063; 1,093] | 1,121 [1,100; 1,145] |

| Selection | chính sách tốt nhất | hơn tốt nhất (%) | cận (%) | rút nhiều nhất | phát lại, chờ (ms/vòng) |
|---|---|---|---|---|---|
| **MimirDraft** | tuned:hsrd | 0.144 | 0.514 | tuned:hsrd (0.8948) | 1.901, 0.003 |
| **MimirDraft**, bỏ kho và output các câu trước | mimirx:hrd | 0.109 | 1.365 | mimirx:hrd (0.5009) | 0.756, 0.0031 |
| **MimirDraft**, thêm 4 nguồn vô ích | tuned:hsrd | 0.121 | 1.133 | tuned:hsrd (0.7712) | 10.408, 0.0032 |
| **MimirDraft**, tham chiếu thay đổi, 32 nút ở target (N9) | tuned:hsrd | 0.054 | 0.548 | tuned:hsrd (0.9106) | 2.159, 0.0032 |
| như trên, bỏ kho và output các câu trước | mimirx:hrd | 0.29 | 1.444 | mimirx:hrd (0.8649) | 0.673, 0.0031 |

| Tham chiếu | số lần đổi | lần đổi cuối (vòng) | số vòng mỗi chính sách làm tham chiếu | khác với dãy tính lại từ V |
|---|---|---|---|---|
| **MimirDraft**, tham chiếu thay đổi, 32 nút ở target (N9) | 5 | 14 | fixed:hsrd 6; tuned:hsrd 6757; mimirx:hsrd 3 | 0 |
| như trên, bỏ kho và output các câu trước | 7 | 380 | fixed:hrd 10; bucket:hrd 1; tuned:hrd 84; mimir:hrd 94; mimirx:hrd 7144 | 0 |

| Selection | số lượt kỳ vọng | chính sách tốt nhất | cận trên của định lý |
|---|---|---|---|
| **MimirDraft** | 21564.3 | 21544.0 | 21654.7 |
| **MimirDraft**, bỏ kho và output các câu trước | 26750.2 | 26708.0 | 27072.4 |
| **MimirDraft**, thêm 4 nguồn vô ích | 21585.4 | 21553.0 | 21797.2 |
| **MimirDraft**, tham chiếu thay đổi, 32 nút ở target (N9) | 18422.8 | 18405.0 | 18505.9 |
| như trên, bỏ kho và output các câu trước | 23145.8 | 23089.0 | 23422.5 |

| Nút thêm ở target | nút mỗi vòng | token nhận từ các nút đó, trên 100 token |
|---|---|---|
| Cố định tinh chỉnh, luật chi phí, 32 nút ở target | 31.93 | 22.76 |
| **MimirDraft**, tham chiếu thay đổi, 32 nút ở target (N9) | 31.92 | 21.66 |
| như trên, bỏ kho và output các câu trước | 31.92 | 19.6 |

Tỉ số tốc độ, trung bình ± độ lệch chuẩn bootstrap: select / target_ar 5.0781 ± 0.0516; select / suffix_decoding+mem_all 2.0194 ± 0.0143; select / token_recycling 1.8163 ± 0.0153; select / nomem 1.8882 ± 0.0136; select / tuned_cost 0.9791 ± 0.0023; select / select_bare 1.1046 ± 0.0044; select_bare / suffix_decoding+mem_all 1.8283 ± 0.0148; select_bare / token_recycling 1.6444 ± 0.0138; select_noisy / tuned_noisy 1.0847 ± 0.0031; select_noisy / select 0.9983 ± 0.0006; nomem / target_ar 2.6893 ± 0.0105; tuned_cost32 / tuned_cost 1.1180 ± 0.0040; moving32 / target_ar 5.7372 ± 0.0675; moving32 / suffix_decoding+mem_all 2.2815 ± 0.0154; moving32 / token_recycling 2.0520 ± 0.0202; moving32 / select 1.1298 ± 0.0041; moving32 / tuned_cost32 0.9895 ± 0.0018; moving32_bare / suffix_decoding+mem_all 1.9921 ± 0.0172; moving32_bare / token_recycling 1.7918 ± 0.0174; moving32_bare / select_bare 1.0896 ± 0.0037.

| Câu trả lời đúng (output tối đa 256 token) | đúng | chạm giới hạn |
|---|---|---|
| **MimirDraft**, tham chiếu thay đổi, 32 nút ở target (N9) | 114/300 | 236 |
| như trên, bỏ kho và output các câu trước | 116/300 | 236 |
| Cùng drafter, không bộ nhớ | 116/300 | 234 |
| **MimirDraft** | 114/300 | 236 |
| **MimirDraft**, bỏ kho và output các câu trước | 115/300 | 236 |
| **MimirDraft**, thêm 4 nguồn vô ích | 114/300 | 236 |
| SuffixDecoding + cùng kho | 115/300 | 236 |
| Target một mình | 115/300 | 236 |
| Token Recycling | 116/300 | 236 |
| Cố định tinh chỉnh, luật chi phí | 116/300 | 237 |
| Cố định tinh chỉnh, luật chi phí, 32 nút ở target | 116/300 | 236 |
| Cố định tinh chỉnh, thêm 4 nguồn vô ích | 116/300 | 236 |

Dựng cây ở target, ms mỗi vòng (đã tính vào thời gian): {'tuned_cost32': 0.419, 'moving32': 0.426, 'moving32_bare': 0.314}.

Lệch output so với target: 303 chỗ, chênh logit lớn nhất 0.0312. Lệch bản nháp: chênh logit lớn nhất 0.0.

| Điều kiện của kịch bản | Kết quả |
|---|---|
| cận dưới 95% của MimirDraft so với phương pháp công khai mạnh nhất ≥ 1,05 | đạt |
| cận dưới 95% của MimirDraft (kịch bản 12) so với phương pháp công khai mạnh nhất ≥ 1,05 | đạt |

| Dự đoán | Kết quả |
|---|---|
| P263 | đứng |
| P264 | đứng |
| P265 | đứng |
| P266 | đứng |
| P267 | đứng |
| P268 | đứng |

# Kịch bản 10 trên GB10, phần B: Llama, 200 câu toán

Mọi dự đoán đều đứng.

200/200 câu, W = 64.

| Hằng số | ms mỗi lượt drafter | ms mỗi lượt target | token mỗi giây | một lượt đáng giá (token) |
|---|---|---|---|---|
| bare | 17.34 | 82.5 | 59.67 | 1.03 |
| full | 17.67 | 83.6 | 64.62 | 1.14 |
| noisy | 17.87 | 83.1 | 61.41 | 1.10 |
| nomem | 15.62 | 79.0 | 37.58 | 0.59 |
| scored_noisy | 18.16 | 83.8 | 63.78 | 1.16 |

| Cấu hình | token/giây | lượt drafter /100 | lượt target /100 | token mỗi bản nháp | tỉ trọng drafter | khớp target |
|---|---|---|---|---|---|---|
| Target một mình | 13.58 | – | 100.0 | – | – | 200 |
| SuffixDecoding + cùng kho | 25.74 | – | 52.44 | – | – | 182 |
| Token Recycling | 32.44 | – | 32.66 | – | – | 179 |
| Cùng drafter, không bộ nhớ | 36.02 | 99.78 | 14.69 | 6.79 | 0.565 | 183 |
| Cố định tinh chỉnh, luật chi phí | 60.71 | 35.81 | 11.39 | 10.829 | 0.387 | 184 |
| **MimirDraft** | 59.09 | 36.52 | 11.8 | 10.869 | 0.385 | 178 |
| **MimirDraft**, bỏ kho và output các câu trước | 55.52 | 42.27 | 12.06 | 10.385 | 0.413 | 182 |
| Cố định tinh chỉnh, thêm 4 nguồn vô ích | 55.89 | 40.46 | 12.15 | 10.141 | 0.407 | 181 |
| **MimirDraft**, thêm 4 nguồn vô ích | 59.11 | 36.47 | 11.77 | 10.904 | 0.385 | 182 |
| DFlash | 42.85 | 25.56 | 25.56 | – | 0.169 | 180 |
| Cố định tinh chỉnh, luật chi phí, 32 nút ở target | 65.73 | 31.56 | 10.13 | 10.375 | 0.373 | 183 |
| **MimirDraft**, tham chiếu thay đổi, 32 nút ở target (N9) | 64.64 | 32.02 | 10.35 | 10.417 | 0.372 | 184 |
| như trên, bỏ kho và output các câu trước | 59.48 | 37.74 | 10.85 | 9.797 | 0.397 | 184 |

Trung vị và phân vị 95%:

| Cấu hình | ms mỗi token, theo câu | phát lại, ms/vòng | target chờ, ms/vòng |
|---|---|---|---|
| Target một mình | 73.593; 73.916 | – | – |
| SuffixDecoding + cùng kho | 40.185; 46.264 | – | – |
| Token Recycling | 31.0; 35.502 | – | – |
| Cùng drafter, không bộ nhớ | 27.4; 31.769 | 0.0; 0.0 | 0.0; 0.001 |
| Cố định tinh chỉnh, luật chi phí | 16.39; 20.473 | – | – |
| **MimirDraft** | 16.9; 21.108 | 2.192; 4.495 | 0.003; 0.004 |
| **MimirDraft**, bỏ kho và output các câu trước | 17.823; 21.901 | 0.789; 1.899 | 0.003; 0.005 |
| Cố định tinh chỉnh, thêm 4 nguồn vô ích | 17.812; 21.907 | 0.0; 0.0 | 0.0; 0.001 |
| **MimirDraft**, thêm 4 nguồn vô ích | 16.881; 21.163 | 11.315; 20.967 | 0.003; 0.004 |
| DFlash | 23.019; 29.82 | – | – |
| Cố định tinh chỉnh, luật chi phí, 32 nút ở target | 15.124; 19.381 | – | – |
| **MimirDraft**, tham chiếu thay đổi, 32 nút ở target (N9) | 15.49; 20.315 | 2.218; 4.43 | 0.003; 0.004 |
| như trên, bỏ kho và output các câu trước | 16.901; 21.306 | 0.803; 1.897 | 0.004; 0.004 |

Tỉ số tốc độ, CI 95%:

| A nhanh hơn B | all | math500 | gsm8k |
|---|---|---|---|
| select / target_ar | 4,352 [4,258; 4,445] | 4,499 [4,348; 4,649] | 4,182 [4,080; 4,286] |
| select / suffix_decoding+mem_all | 2,295 [2,246; 2,344] | 2,234 [2,159; 2,311] | 2,367 [2,311; 2,424] |
| select / token_recycling | 1,822 [1,786; 1,857] | 1,873 [1,819; 1,930] | 1,762 [1,721; 1,804] |
| select / nomem | 1,641 [1,617; 1,664] | 1,688 [1,649; 1,727] | 1,586 [1,560; 1,611] |
| select / tuned_cost | 0,973 [0,967; 0,980] | 0,974 [0,964; 0,984] | 0,973 [0,964; 0,982] |
| select / select_bare | 1,064 [1,056; 1,073] | 1,080 [1,067; 1,094] | 1,046 [1,037; 1,054] |
| select_bare / suffix_decoding+mem_all | 2,157 [2,111; 2,204] | 2,068 [1,999; 2,140] | 2,263 [2,208; 2,321] |
| select_bare / token_recycling | 1,712 [1,679; 1,746] | 1,734 [1,685; 1,788] | 1,685 [1,646; 1,724] |
| select_noisy / tuned_noisy | 1,058 [1,050; 1,066] | 1,072 [1,059; 1,085] | 1,041 [1,033; 1,050] |
| select_noisy / select | 1,000 [0,997; 1,004] | 1,002 [0,996; 1,009] | 0,999 [0,997; 1,001] |
| nomem / target_ar | 2,653 [2,620; 2,686] | 2,666 [2,617; 2,715] | 2,637 [2,596; 2,679] |
| tuned_cost32 / tuned_cost | 1,083 [1,073; 1,093] | 1,092 [1,079; 1,106] | 1,072 [1,058; 1,086] |
| moving32 / target_ar | 4,761 [4,643; 4,875] | 4,969 [4,776; 5,163] | 4,525 [4,412; 4,644] |
| moving32 / suffix_decoding+mem_all | 2,511 [2,460; 2,562] | 2,467 [2,387; 2,548] | 2,561 [2,504; 2,620] |
| moving32 / token_recycling | 1,993 [1,950; 2,035] | 2,069 [2,000; 2,140] | 1,906 [1,860; 1,954] |
| moving32 / select | 1,094 [1,084; 1,104] | 1,105 [1,089; 1,121] | 1,082 [1,070; 1,095] |
| moving32 / tuned_cost32 | 0,984 [0,977; 0,990] | 0,985 [0,976; 0,995] | 0,982 [0,973; 0,991] |
| moving32_bare / suffix_decoding+mem_all | 2,311 [2,261; 2,360] | 2,219 [2,145; 2,294] | 2,420 [2,362; 2,482] |
| moving32_bare / token_recycling | 1,834 [1,796; 1,873] | 1,861 [1,802; 1,925] | 1,801 [1,759; 1,844] |
| moving32_bare / select_bare | 1,071 [1,061; 1,082] | 1,073 [1,057; 1,090] | 1,069 [1,058; 1,082] |
| select / dflash | 1,379 [1,350; 1,406] | 1,505 [1,458; 1,553] | 1,233 [1,209; 1,258] |
| select_bare / dflash | 1,296 [1,270; 1,321] | 1,394 [1,351; 1,437] | 1,179 [1,157; 1,201] |
| moving32 / dflash | 1,508 [1,476; 1,540] | 1,663 [1,606; 1,721] | 1,334 [1,307; 1,362] |
| moving32_bare / dflash | 1,388 [1,359; 1,417] | 1,495 [1,446; 1,547] | 1,261 [1,238; 1,284] |

| Selection | chính sách tốt nhất | hơn tốt nhất (%) | cận (%) | rút nhiều nhất | phát lại, chờ (ms/vòng) |
|---|---|---|---|---|---|
| **MimirDraft** | tuned:hsrd | 0.035 | 0.657 | tuned:hsrd (0.8055) | 2.353, 0.0032 |
| **MimirDraft**, bỏ kho và output các câu trước | tuned:hrd | 0.139 | 1.253 | tuned:hrd (0.6357) | 0.893, 0.0033 |
| **MimirDraft**, thêm 4 nguồn vô ích | tuned:hsrd | 0.223 | 1.396 | tuned:hsrd (0.7023) | 11.805, 0.0033 |
| **MimirDraft**, tham chiếu thay đổi, 32 nút ở target (N9) | tuned:hsrd | 0.048 | 0.695 | tuned:hsrd (0.8932) | 2.388, 0.0033 |
| như trên, bỏ kho và output các câu trước | mimirx:hrd | 0.481 | 1.326 | mimirx:hrd (0.5496) | 0.906, 0.0034 |

| Tham chiếu | số lần đổi | lần đổi cuối (vòng) | số vòng mỗi chính sách làm tham chiếu | khác với dãy tính lại từ V |
|---|---|---|---|---|
| **MimirDraft**, tham chiếu thay đổi, 32 nút ở target (N9) | 1 | 18 | fixed:hsrd 18; tuned:hsrd 4047 | 0 |
| như trên, bỏ kho và output các câu trước | 3 | 2385 | fixed:hrd 14; bucket:hrd 5; tuned:hrd 2366; mimirx:hrd 1882 | 0 |

| Selection | số lượt kỳ vọng | chính sách tốt nhất | cận trên của định lý |
|---|---|---|---|
| **MimirDraft** | 14395.9 | 14379.0 | 14473.5 |
| **MimirDraft**, bỏ kho và output các câu trước | 16598.2 | 16559.0 | 16766.5 |
| **MimirDraft**, thêm 4 nguồn vô ích | 14357.1 | 14333.0 | 14533.1 |
| **MimirDraft**, tham chiếu thay đổi, 32 nút ở target (N9) | 12585.2 | 12568.0 | 12655.4 |
| như trên, bỏ kho và output các câu trước | 14827.8 | 14775.0 | 14970.9 |

| Nút thêm ở target | nút mỗi vòng | token nhận từ các nút đó, trên 100 token |
|---|---|---|
| Cố định tinh chỉnh, luật chi phí, 32 nút ở target | 31.96 | 21.79 |
| **MimirDraft**, tham chiếu thay đổi, 32 nút ở target (N9) | 31.96 | 19.0 |
| như trên, bỏ kho và output các câu trước | 31.95 | 17.8 |

Tỉ số tốc độ, trung bình ± độ lệch chuẩn bootstrap: select / target_ar 4.3515 ± 0.0474; select / suffix_decoding+mem_all 2.2953 ± 0.0249; select / token_recycling 1.8216 ± 0.0181; select / nomem 1.6405 ± 0.0121; select / tuned_cost 0.9733 ± 0.0034; select / select_bare 1.0641 ± 0.0043; select_bare / suffix_decoding+mem_all 2.1570 ± 0.0237; select_bare / token_recycling 1.7118 ± 0.0169; select_noisy / tuned_noisy 1.0575 ± 0.0040; select_noisy / select 1.0003 ± 0.0019; nomem / target_ar 2.6524 ± 0.0169; tuned_cost32 / tuned_cost 1.0826 ± 0.0049; moving32 / target_ar 4.7602 ± 0.0587; moving32 / suffix_decoding+mem_all 2.5109 ± 0.0258; moving32 / token_recycling 1.9926 ± 0.0218; moving32 / select 1.0939 ± 0.0052; moving32 / tuned_cost32 0.9835 ± 0.0034; moving32_bare / suffix_decoding+mem_all 2.3108 ± 0.0251; moving32_bare / token_recycling 1.8338 ± 0.0197; moving32_bare / select_bare 1.0713 ± 0.0054; select / dflash 1.3790 ± 0.0143; select_bare / dflash 1.2959 ± 0.0129; moving32 / dflash 1.5085 ± 0.0166; moving32_bare / dflash 1.3883 ± 0.0148.

Dựng cây ở target, ms mỗi vòng (đã tính vào thời gian): {'tuned_cost32': 0.514, 'moving32': 0.52, 'moving32_bare': 0.325}.

Lệch output so với target: 218 chỗ, chênh logit lớn nhất 0.0312. Lệch bản nháp: chênh logit lớn nhất 0.0.

| Điều kiện của kịch bản | Kết quả |
|---|---|
| cận dưới 95% của MimirDraft so với phương pháp công khai mạnh nhất ≥ 1,05 | đạt |
| cận dưới 95% của MimirDraft (kịch bản 12) so với phương pháp công khai mạnh nhất ≥ 1,05 | đạt |
| cận dưới 95% của MimirDraft, không có kho, so với DFlash > 1 | đạt |
| cận dưới 95% của MimirDraft (kịch bản 12), không có kho, so với DFlash > 1 | đạt |

| Dự đoán | Kết quả |
|---|---|
| P269 | đứng |
| P270 | đứng |
| P271 | đứng |
| P272 | đứng |
| P273 | đứng |
| P274 | đứng |

# N7 với ba seed của phép rút

20 câu ngoài holdout, không tính giờ. Dựng lại từ log cho đúng mọi V và tham chiếu (kiểm lúc chạy).

- Seed 2: 272/406 vòng giống hệt seed đầu (bản nháp, output, V, tham chiếu); 16 câu có chỗ lệch; chỗ lệch đầu tiên: {'at': [79, 4], 'prompt': 'math500:342', 'logit_gap': 0.0}.
- Seed 3: 223/406 vòng giống hệt seed đầu (bản nháp, output, V, tham chiếu); 19 câu có chỗ lệch; chỗ lệch đầu tiên: {'at': [79, 4], 'prompt': 'math500:342', 'logit_gap': 0.0}.

