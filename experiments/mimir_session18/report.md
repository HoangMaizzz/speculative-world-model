# Kịch bản 13, gói A: 32 tập con nguồn

Không đạt: P288.

300/300 câu, W = 64.

| Hằng số | ms mỗi lượt drafter | ms mỗi lượt target | token mỗi giây | một lượt đáng giá (token) |
|---|---|---|---|---|
| scored_noisy | 38.97 | 82.1 | 53.16 | 2.07 |

| Nguồn mới của chính sách | -1 | -2 | -3 | -4 | none | s0 | s1 | s2 | s3 | s4 |
|---|---|---|---|---|---|---|---|---|---|---|
| ms mỗi lượt drafter, đo | 38.10 | 38.35 | 39.57 | 39.10 | 37.34 | 39.07 | 39.44 | 40.72 | 39.41 | 39.71 |
| ms mỗi lượt drafter, dùng trong phép rút | 38.44 | 38.67 | 38.89 | 39.11 | 37.34 | 39.22 | 39.44 | 39.67 | 39.89 | 40.11 |

`s`: có kho, `-`: không có kho, số: bao nhiêu nguồn khác. Đo lại bản không nguồn mới ở cuối: 36.79 ms.

| Cấu hình | token/giây | lượt drafter /100 | lượt target /100 | token mỗi bản nháp | tỉ trọng drafter | khớp target |
|---|---|---|---|---|---|---|
| P1. Tinh chỉnh tay, không nguồn mới | 43.64 | 34.68 | 11.7 | 8.978 | 0.564 | 272 |
| P2. + kho và 4 nguồn nhiễu, learned weights + điểm cố định | 48.49 | 28.31 | 11.03 | 9.877 | 0.537 | 274 |
| P3. + kho và 4 nguồn nhiễu, **MimirDraft**, sáu chính sách, tham chiếu P1 | 46.85 | 29.08 | 11.69 | 8.975 | 0.532 | 271 |
| P4. + kho và 4 nguồn nhiễu, **MimirDraft**, 32 tập con, tham chiếu P1 | 47.69 | 28.56 | 11.68 | 8.992 | 0.523 | 271 |
| P5. + kho và 4 nguồn nhiễu, **MimirDraft**, 32 tập con, tham chiếu thay đổi | 49.15 | 28.01 | 10.98 | 9.945 | 0.528 | 274 |
| P6. như P1, 32 nút ở target | 46.49 | 30.09 | 10.78 | 7.819 | 0.522 | 275 |
| P7. như P2, 32 nút ở target | 53.23 | 23.22 | 9.73 | 8.649 | 0.502 | 280 |
| P8. như P4, 32 nút ở target | 50.47 | 24.56 | 10.8 | 7.814 | 0.479 | 279 |
| P9. như P5, 32 nút ở target | 54.93 | 22.8 | 9.63 | 8.708 | 0.488 | 278 |
| P10. + chỉ kho, learned weights + điểm cố định (thêm ngoài kịch bản) | 49.54 | 27.97 | 10.99 | 9.95 | 0.529 | 275 |

Trung vị và phân vị 95%:

| Cấu hình | ms mỗi token, theo câu | phát lại, ms/vòng | target chờ, ms/vòng |
|---|---|---|---|
| P1. Tinh chỉnh tay, không nguồn mới | 22.655; 30.022 | 0.0; 0.0 | 0.001; 0.002 |
| P2. + kho và 4 nguồn nhiễu, learned weights + điểm cố định | 20.39; 26.742 | 0.0; 0.0 | 0.001; 0.002 |
| P3. + kho và 4 nguồn nhiễu, **MimirDraft**, sáu chính sách, tham chiếu P1 | 21.184; 27.75 | 3.412; 7.537 | 0.006; 0.011 |
| P4. + kho và 4 nguồn nhiễu, **MimirDraft**, 32 tập con, tham chiếu P1 | 20.837; 27.132 | 24.787; 61.221 | 0.006; 0.011 |
| P5. + kho và 4 nguồn nhiễu, **MimirDraft**, 32 tập con, tham chiếu thay đổi | 20.115; 26.334 | 27.512; 63.402 | 0.007; 0.011 |
| P6. như P1, 32 nút ở target | 21.301; 28.839 | 0.0; 0.0 | 0.001; 0.002 |
| P7. như P2, 32 nút ở target | 18.425; 26.076 | 0.0; 0.0 | 0.001; 0.002 |
| P8. như P4, 32 nút ở target | 19.556; 26.575 | 23.222; 59.388 | 0.007; 0.011 |
| P9. như P5, 32 nút ở target | 18.073; 25.03 | 25.75; 62.832 | 0.007; 0.011 |
| P10. + chỉ kho, learned weights + điểm cố định (thêm ngoài kịch bản) | 19.951; 26.562 | 0.0; 0.0 | 0.001; 0.002 |

Tỉ số tốc độ, CI 95%:

| A nhanh hơn B | all | math500 | mbpp | gsm8k | humaneval |
|---|---|---|---|---|---|
| P2 / P1 | 1,111 [1,101; 1,121] | 1,123 [1,100; 1,148] | 1,134 [1,117; 1,152] | 1,064 [1,050; 1,078] | 1,115 [1,090; 1,143] |
| P3 / P1 | 1,074 [1,066; 1,082] | 1,091 [1,072; 1,112] | 1,083 [1,069; 1,097] | 1,040 [1,028; 1,053] | 1,077 [1,057; 1,099] |
| P4 / P1 | 1,093 [1,085; 1,101] | 1,113 [1,095; 1,134] | 1,103 [1,091; 1,117] | 1,057 [1,046; 1,070] | 1,092 [1,072; 1,114] |
| P5 / P1 | 1,126 [1,116; 1,137] | 1,140 [1,116; 1,166] | 1,147 [1,129; 1,165] | 1,077 [1,063; 1,091] | 1,137 [1,111; 1,165] |
| P6 / P1 | 1,065 [1,059; 1,072] | 1,050 [1,038; 1,061] | 1,065 [1,054; 1,077] | 1,072 [1,058; 1,085] | 1,082 [1,062; 1,105] |
| P7 / P1 | 1,220 [1,207; 1,233] | 1,212 [1,185; 1,242] | 1,254 [1,229; 1,281] | 1,149 [1,132; 1,167] | 1,269 [1,235; 1,310] |
| P8 / P1 | 1,157 [1,147; 1,166] | 1,156 [1,136; 1,177] | 1,166 [1,151; 1,182] | 1,127 [1,111; 1,145] | 1,181 [1,158; 1,207] |
| P9 / P1 | 1,259 [1,245; 1,273] | 1,256 [1,228; 1,287] | 1,292 [1,268; 1,318] | 1,188 [1,169; 1,207] | 1,301 [1,264; 1,343] |
| P10 / P1 | 1,135 [1,125; 1,146] | 1,150 [1,126; 1,176] | 1,158 [1,140; 1,177] | 1,083 [1,069; 1,097] | 1,142 [1,116; 1,171] |
| P4 / P3 | 1,018 [1,015; 1,021] | 1,021 [1,014; 1,027] | 1,019 [1,014; 1,025] | 1,016 [1,011; 1,021] | 1,014 [1,009; 1,019] |
| P5 / P2 | 1,014 [1,010; 1,018] | 1,015 [1,005; 1,024] | 1,011 [1,005; 1,018] | 1,012 [1,004; 1,020] | 1,019 [1,010; 1,030] |
| P5 / P4 | 1,030 [1,025; 1,036] | 1,024 [1,013; 1,035] | 1,039 [1,029; 1,049] | 1,018 [1,010; 1,027] | 1,041 [1,029; 1,053] |
| P10 / P2 | 1,022 [1,017; 1,026] | 1,025 [1,014; 1,035] | 1,021 [1,014; 1,028] | 1,018 [1,011; 1,024] | 1,024 [1,013; 1,036] |
| P5 / P10 | 0,992 [0,989; 0,995] | 0,991 [0,984; 0,997] | 0,990 [0,986; 0,994] | 0,994 [0,989; 1,000] | 0,996 [0,989; 1,003] |
| P8 / P6 | 1,086 [1,078; 1,094] | 1,101 [1,085; 1,119] | 1,095 [1,082; 1,109] | 1,052 [1,040; 1,065] | 1,092 [1,072; 1,112] |
| P9 / P7 | 1,032 [1,027; 1,036] | 1,036 [1,026; 1,047] | 1,030 [1,023; 1,038] | 1,033 [1,025; 1,042] | 1,025 [1,015; 1,035] |
| P9 / P8 | 1,088 [1,080; 1,097] | 1,087 [1,070; 1,104] | 1,108 [1,095; 1,122] | 1,053 [1,039; 1,069] | 1,101 [1,079; 1,126] |
| P7 / P2 | 1,098 [1,089; 1,106] | 1,079 [1,063; 1,096] | 1,106 [1,091; 1,122] | 1,080 [1,066; 1,095] | 1,139 [1,118; 1,161] |
| P8 / P4 | 1,058 [1,051; 1,066] | 1,038 [1,024; 1,052] | 1,057 [1,046; 1,068] | 1,067 [1,050; 1,083] | 1,082 [1,059; 1,107] |
| P9 / P5 | 1,118 [1,109; 1,126] | 1,102 [1,088; 1,116] | 1,127 [1,112; 1,143] | 1,103 [1,089; 1,117] | 1,145 [1,121; 1,170] |

| Cùng tham chiếu | vòng có bản nháp giống hệt | lượt target mỗi token (%) |
|---|---|---|
| P3 / P1 | 8057/8336 (96.65%) | -0,08 [-0,26; 0,08] |
| P4 / P1 | 8041/8312 (96.74%) | -0,20 [-0,40; -0,02] |
| P8 / P6 | 6810/7206 (94.50%) | 0,13 [-0,17; 0,43] |

| Selection | chính sách tốt nhất | hơn tốt nhất (%) | cận (%) | rút nhiều nhất | phát lại, chờ (ms/vòng) |
|---|---|---|---|---|---|
| P3. + kho và 4 nguồn nhiễu, **MimirDraft**, sáu chính sách, tham chiếu P1 | mimirx:hsrdn | 0.229 | 1.067 | mimirx:hsrdn (0.9033) | 3.835, 0.007 |
| P4. + kho và 4 nguồn nhiễu, **MimirDraft**, 32 tập con, tham chiếu P1 | mimirx:hsrd | 0.32 | 1.184 | mimirx:hsrd (0.7767) | 28.931, 0.0506 |
| P5. + kho và 4 nguồn nhiễu, **MimirDraft**, 32 tập con, tham chiếu thay đổi | mimirx:hsrd | 0.308 | 1.381 | mimirx:hsrd (0.8783) | 31.161, 0.0515 |
| P8. như P4, 32 nút ở target | mimirx:hsrd | 0.343 | 1.295 | mimirx:hsrd (0.6604) | 27.128, 0.0233 |
| P9. như P5, 32 nút ở target | mimirx:hsrd | 0.28 | 1.576 | mimirx:hsrd (0.9029) | 29.786, 0.0453 |

| Tham chiếu | số lần đổi | lần đổi cuối (vòng) | số vòng mỗi chính sách làm tham chiếu | khác với dãy tính lại từ V |
|---|---|---|---|---|
| P3. + kho và 4 nguồn nhiễu, **MimirDraft**, sáu chính sách, tham chiếu P1 | 0 | 0 | tuned:hrd 8607 | 0 |
| P4. + kho và 4 nguồn nhiễu, **MimirDraft**, 32 tập con, tham chiếu P1 | 0 | 0 | tuned:hrd 8597 | 0 |
| P5. + kho và 4 nguồn nhiễu, **MimirDraft**, 32 tập con, tham chiếu thay đổi | 2 | 2 | tuned:hrd 1; mimirx:hsrd 8082; mimirx:hrdy 1 | 0 |
| P8. như P4, 32 nút ở target | 0 | 0 | tuned:hrd 7944 | 0 |
| P9. như P5, 32 nút ở target | 2 | 2 | tuned:hrd 1; mimirx:hsrd 7086; mimirx:hrdy 1 | 0 |

| Selection | số lượt kỳ vọng | chính sách tốt nhất | cận trên của định lý |
|---|---|---|---|
| P3. + kho và 4 nguồn nhiễu, **MimirDraft**, sáu chính sách, tham chiếu P1 | 21394.1 | 21355.0 | 21582.8 |
| P4. + kho và 4 nguồn nhiễu, **MimirDraft**, 32 tập con, tham chiếu P1 | 825587.4 | 823220.1 | 832964.3 (ms) |
| P5. + kho và 4 nguồn nhiễu, **MimirDraft**, 32 tập con, tham chiếu thay đổi | 809155.1 | 806707.8 | 817852.1 (ms) |
| P8. như P4, 32 nút ở target | 710368.1 | 707948.1 | 717112.8 (ms) |
| P9. như P5, 32 nút ở target | 658959.6 | 656842.5 | 667193.9 (ms) |

| Rút theo thời gian | c̄ (ms) | cận, % thời gian draft | vượt tập con tốt nhất, kỳ vọng (%) | tập con tốt nhất | vòng chỉ tra kho | vòng có tra từng nguồn |
|---|---|---|---|---|---|---|
| P4. + kho và 4 nguồn nhiễu, **MimirDraft**, 32 tập con, tham chiếu P1 | 604.5 | 1.184 | 0.288 | mimirx:hsrd | 0.7767 | s 0.9995; w 0.0573; x 0.0728; y 0.0578; z 0.0753 |
| P5. + kho và 4 nguồn nhiễu, **MimirDraft**, 32 tập con, tham chiếu thay đổi | 604.5 | 1.381 | 0.303 | mimirx:hsrd | 0.8783 | s 0.9996; w 0.0369; x 0.0365; y 0.0359; z 0.0422 |
| P8. như P4, 32 nút ở target | 604.5 | 1.295 | 0.342 | mimirx:hsrd | 0.6604 | s 0.9994; w 0.0827; x 0.0998; y 0.101; z 0.1153 |
| P9. như P5, 32 nút ở target | 604.5 | 1.576 | 0.322 | mimirx:hsrd | 0.9029 | s 0.9994; w 0.0302; x 0.031; y 0.0295; z 0.0319 |

| Nút thêm ở target | nút mỗi vòng | token nhận từ các nút đó, trên 100 token |
|---|---|---|
| P6. như P1, 32 nút ở target | 31.91 | 19.89 |
| P7. như P2, 32 nút ở target | 31.95 | 22.98 |
| P8. như P4, 32 nút ở target | 31.92 | 19.92 |
| P9. như P5, 32 nút ở target | 31.93 | 23.21 |

Tỉ số tốc độ, trung bình ± độ lệch chuẩn bootstrap: P2 / P1 1.1111 ± 0.0051; P3 / P1 1.0737 ± 0.0042; P4 / P1 1.0929 ± 0.0041; P5 / P1 1.1262 ± 0.0052; P6 / P1 1.0653 ± 0.0035; P7 / P1 1.2199 ± 0.0068; P8 / P1 1.1567 ± 0.0048; P9 / P1 1.2587 ± 0.0070; P10 / P1 1.1352 ± 0.0053; P4 / P3 1.0180 ± 0.0015; P5 / P2 1.0136 ± 0.0021; P5 / P4 1.0305 ± 0.0026; P10 / P2 1.0217 ± 0.0022; P5 / P10 0.9921 ± 0.0015; P8 / P6 1.0858 ± 0.0039; P9 / P7 1.0319 ± 0.0023; P9 / P8 1.0882 ± 0.0042; P7 / P2 1.0979 ± 0.0043; P8 / P4 1.0583 ± 0.0039; P9 / P5 1.1176 ± 0.0042.

| Câu trả lời đúng (output tối đa 256 token) | đúng | chạm giới hạn |
|---|---|---|
| P1. Tinh chỉnh tay, không nguồn mới | 117/300 | 236 |
| P10. + chỉ kho, learned weights + điểm cố định (thêm ngoài kịch bản) | 117/300 | 235 |
| P2. + kho và 4 nguồn nhiễu, learned weights + điểm cố định | 117/300 | 235 |
| P3. + kho và 4 nguồn nhiễu, **MimirDraft**, sáu chính sách, tham chiếu P1 | 117/300 | 236 |
| P4. + kho và 4 nguồn nhiễu, **MimirDraft**, 32 tập con, tham chiếu P1 | 117/300 | 236 |
| P5. + kho và 4 nguồn nhiễu, **MimirDraft**, 32 tập con, tham chiếu thay đổi | 117/300 | 235 |
| P6. như P1, 32 nút ở target | 116/300 | 235 |
| P7. như P2, 32 nút ở target | 116/300 | 236 |
| P8. như P4, 32 nút ở target | 116/300 | 235 |
| P9. như P5, 32 nút ở target | 116/300 | 236 |

Dựng cây ở target, ms mỗi vòng (đã tính vào thời gian): {'P6': 0.488, 'P7': 3.583, 'P8': 0.462, 'P9': 1.276}.

Lệch output so với target: 251 chỗ, chênh logit lớn nhất 0.0312. Lệch bản nháp: chênh logit lớn nhất 0.0312.

| Điều kiện của kịch bản | Kết quả |
|---|---|
| cận dưới 95% của P5/P2 > 1 | đạt |
| số lượt target của P4 lệch P1 dưới 0,5% | đạt |
| thời gian draft kỳ vọng nằm trong cận của định lý | đạt |

| Dự đoán | Kết quả |
|---|---|
| P279 | đứng |
| P280 | đứng |
| P281 | đứng |
| P282 | đứng |
| P283 | đứng |
| P284 | đứng |
| P285 | đứng |
| P286 | đứng |
| P287 | đứng |
| P288 | hỏng |
| P289 | đứng |
| P290 | đứng |

# Kịch bản 13, gói B: các ô còn thiếu của bảng thêm nguồn

Mọi dự đoán đều đứng.

300/300 câu, W = 64.

| Hằng số | ms mỗi lượt drafter | ms mỗi lượt target | token mỗi giây | một lượt đáng giá (token) |
|---|---|---|---|---|
| bare | 37.10 | 81.8 | 42.48 | 1.58 |
| real_all | 39.02 | 81.9 | 54.03 | 2.11 |
| scored_real | 39.71 | 82.3 | 54.42 | 2.16 |
| scored_store | 39.44 | 82.5 | 54.49 | 2.15 |
| scored_useless | 39.32 | 81.1 | 41.39 | 1.63 |

| Nguồn mới của chính sách | -1 | -2 | -3 | -4 | none | s0 | s1 | s2 | s3 | s4 |
|---|---|---|---|---|---|---|---|---|---|---|
| ms mỗi lượt drafter, đo | 37.92 | 38.19 | 38.35 | 38.36 | 37.14 | 39.19 | 39.04 | 39.06 | 39.40 | 39.28 |
| ms mỗi lượt drafter, dùng trong phép rút | 38.08 | 38.16 | 38.25 | 38.33 | 37.14 | 39.02 | 39.11 | 39.19 | 39.28 | 39.37 |

`s`: có kho, `-`: không có kho, số: bao nhiêu nguồn khác. Đo lại bản không nguồn mới ở cuối: 37.12 ms.

| Cấu hình | token/giây | lượt drafter /100 | lượt target /100 | token mỗi bản nháp | tỉ trọng drafter | khớp target |
|---|---|---|---|---|---|---|
| U0. Tinh chỉnh tay, không nguồn mới | 42.95 | 35.04 | 11.58 | 9.204 | 0.57 | 274 |
| U1. + kho và 4 nguồn thật không liên quan, tinh chỉnh tay dùng hết | 47.66 | 28.3 | 11.6 | 9.063 | 0.526 | 279 |
| U2. + kho và 4 nguồn thật không liên quan, learned weights + điểm cố định | 48.58 | 27.31 | 11.44 | 9.334 | 0.522 | 267 |
| U3. + kho và 4 nguồn thật không liên quan, **MimirDraft** (như M7) | 46.58 | 29.1 | 11.57 | 9.217 | 0.533 | 272 |
| U4. + kho và 4 nguồn thật không liên quan, **MimirDraft**, tham chiếu thay đổi | 48.26 | 28.03 | 11.02 | 9.891 | 0.533 | 272 |
| U5. + kho và 4 nguồn thật không liên quan, **MimirDraft**, 32 tập con | 46.9 | 28.9 | 11.57 | 9.22 | 0.53 | 276 |
| U6. + chỉ kho, learned weights + điểm cố định | 49.01 | 27.29 | 11.38 | 9.409 | 0.52 | 269 |
| U7. + chỉ kho, tất cả hoặc không | 46.77 | 29.31 | 11.59 | 9.198 | 0.533 | 272 |
| U8. + chỉ 4 nguồn nhiễu, learned weights + điểm cố định | 42.47 | 34.44 | 11.59 | 9.175 | 0.575 | 274 |
| U9. + chỉ 4 nguồn nhiễu, tất cả hoặc không | 42.77 | 35.08 | 11.6 | 9.199 | 0.569 | 272 |

Trung vị và phân vị 95%:

| Cấu hình | ms mỗi token, theo câu | phát lại, ms/vòng | target chờ, ms/vòng |
|---|---|---|---|
| U0. Tinh chỉnh tay, không nguồn mới | 22.921; 30.031 | 0.0; 0.0 | 0.001; 0.002 |
| U1. + kho và 4 nguồn thật không liên quan, tinh chỉnh tay dùng hết | 20.719; 27.387 | 0.0; 0.0 | 0.001; 0.002 |
| U2. + kho và 4 nguồn thật không liên quan, learned weights + điểm cố định | 20.389; 26.795 | 0.0; 0.0 | 0.001; 0.002 |
| U3. + kho và 4 nguồn thật không liên quan, **MimirDraft** (như M7) | 20.985; 28.306 | 2.34; 5.015 | 0.008; 0.011 |
| U4. + kho và 4 nguồn thật không liên quan, **MimirDraft**, tham chiếu thay đổi | 20.603; 26.787 | 2.55; 5.376 | 0.008; 0.011 |
| U5. + kho và 4 nguồn thật không liên quan, **MimirDraft**, 32 tập con | 20.88; 28.021 | 17.777; 42.501 | 0.008; 0.011 |
| U6. + chỉ kho, learned weights + điểm cố định | 20.132; 26.524 | 0.0; 0.0 | 0.001; 0.002 |
| U7. + chỉ kho, tất cả hoặc không | 20.896; 27.657 | 0.002; 0.002 | 0.009; 0.012 |
| U8. + chỉ 4 nguồn nhiễu, learned weights + điểm cố định | 23.25; 30.277 | 0.0; 0.0 | 0.001; 0.002 |
| U9. + chỉ 4 nguồn nhiễu, tất cả hoặc không | 22.983; 30.167 | 1.587; 3.76 | 0.008; 0.011 |

Tỉ số tốc độ, CI 95%:

| A nhanh hơn B | all | math500 | mbpp | gsm8k | humaneval |
|---|---|---|---|---|---|
| U1 / U0 | 1,110 [1,100; 1,120] | 1,129 [1,110; 1,149] | 1,118 [1,100; 1,136] | 1,074 [1,060; 1,089] | 1,117 [1,092; 1,146] |
| U2 / U0 | 1,131 [1,121; 1,141] | 1,143 [1,123; 1,165] | 1,149 [1,131; 1,169] | 1,089 [1,075; 1,103] | 1,138 [1,111; 1,169] |
| U3 / U0 | 1,085 [1,077; 1,093] | 1,107 [1,089; 1,127] | 1,093 [1,079; 1,107] | 1,047 [1,035; 1,060] | 1,089 [1,069; 1,112] |
| U4 / U0 | 1,124 [1,114; 1,134] | 1,139 [1,117; 1,163] | 1,143 [1,127; 1,161] | 1,075 [1,061; 1,090] | 1,133 [1,108; 1,160] |
| U5 / U0 | 1,092 [1,084; 1,101] | 1,109 [1,091; 1,129] | 1,099 [1,086; 1,113] | 1,058 [1,044; 1,072] | 1,101 [1,080; 1,125] |
| U6 / U0 | 1,141 [1,131; 1,151] | 1,153 [1,133; 1,175] | 1,161 [1,143; 1,180] | 1,097 [1,082; 1,112] | 1,148 [1,121; 1,179] |
| U7 / U0 | 1,089 [1,081; 1,097] | 1,105 [1,088; 1,125] | 1,093 [1,080; 1,107] | 1,061 [1,048; 1,075] | 1,095 [1,075; 1,119] |
| U8 / U0 | 0,989 [0,985; 0,993] | 0,987 [0,979; 0,996] | 0,994 [0,988; 0,999] | 0,979 [0,971; 0,987] | 0,996 [0,986; 1,007] |
| U9 / U0 | 0,996 [0,993; 0,998] | 1,000 [0,996; 1,003] | 0,994 [0,989; 0,997] | 0,993 [0,987; 0,999] | 0,999 [0,994; 1,004] |
| U3 / U1 | 0,977 [0,972; 0,983] | 0,981 [0,969; 0,991] | 0,978 [0,966; 0,989] | 0,975 [0,966; 0,984] | 0,974 [0,963; 0,987] |
| U3 / U2 | 0,959 [0,953; 0,964] | 0,968 [0,958; 0,978] | 0,951 [0,940; 0,961] | 0,962 [0,952; 0,971] | 0,957 [0,945; 0,968] |
| U4 / U2 | 0,994 [0,989; 0,998] | 0,997 [0,988; 1,006] | 0,995 [0,989; 1,001] | 0,987 [0,977; 0,997] | 0,996 [0,983; 1,008] |
| U4 / U3 | 1,036 [1,030; 1,042] | 1,029 [1,016; 1,043] | 1,046 [1,036; 1,057] | 1,026 [1,016; 1,036] | 1,041 [1,026; 1,055] |
| U5 / U3 | 1,007 [1,004; 1,009] | 1,002 [0,998; 1,006] | 1,006 [1,001; 1,010] | 1,010 [1,004; 1,017] | 1,011 [1,006; 1,016] |
| U5 / U2 | 0,965 [0,960; 0,971] | 0,970 [0,960; 0,981] | 0,957 [0,945; 0,967] | 0,972 [0,962; 0,981] | 0,967 [0,955; 0,978] |
| U7 / U6 | 0,954 [0,949; 0,959] | 0,959 [0,949; 0,968] | 0,942 [0,931; 0,952] | 0,968 [0,959; 0,977] | 0,954 [0,941; 0,967] |
| U9 / U8 | 1,007 [1,003; 1,011] | 1,013 [1,004; 1,020] | 1,000 [0,995; 1,006] | 1,014 [1,007; 1,022] | 1,003 [0,993; 1,012] |

| Cùng tham chiếu | vòng có bản nháp giống hệt | lượt target mỗi token (%) |
|---|---|---|
| U3 / U0 | 7784/8147 (95.54%) | -0,05 [-0,38; 0,25] |
| U5 / U0 | 7677/8099 (94.79%) | -0,07 [-0,37; 0,21] |
| U7 / U0 | 7767/8126 (95.58%) | 0,10 [-0,15; 0,37] |
| U9 / U0 | 8107/8329 (97.33%) | 0,17 [-0,05; 0,41] |

| Selection | chính sách tốt nhất | hơn tốt nhất (%) | cận (%) | rút nhiều nhất | phát lại, chờ (ms/vòng) |
|---|---|---|---|---|---|
| U3. + kho và 4 nguồn thật không liên quan, **MimirDraft** (như M7) | mimirx:hsrd0123 | 0.239 | 0.901 | mimirx:hsrd0123 (0.9293) | 2.608, 0.0082 |
| U4. + kho và 4 nguồn thật không liên quan, **MimirDraft**, tham chiếu thay đổi | mimirx:hsrd0123 | 0.18 | 1.047 | mimirx:hsrd0123 (0.9433) | 2.819, 0.0082 |
| U5. + kho và 4 nguồn thật không liên quan, **MimirDraft**, 32 tập con | mimirx:hsrd | 0.247 | 1.106 | mimirx:hsrd (0.2503) | 20.365, 0.0081 |
| U7. + chỉ kho, tất cả hoặc không | tuned:hsrd | 0.023 | 0.44 | tuned:hsrd (0.9988) | 0.002, 0.0091 |
| U9. + chỉ 4 nguồn nhiễu, tất cả hoặc không | tuned:hrd | 0.023 | 0.323 | tuned:hrd (0.9864) | 1.791, 0.0084 |

| Tham chiếu | số lần đổi | lần đổi cuối (vòng) | số vòng mỗi chính sách làm tham chiếu | khác với dãy tính lại từ V |
|---|---|---|---|---|
| U4. + kho và 4 nguồn thật không liên quan, **MimirDraft**, tham chiếu thay đổi | 3 | 474 | tuned:hrd 1; fixed:hsrd0123 26; tuned:hsrd0123 447; mimirx:hsrd0123 7636 | 0 |

| Selection | số lượt kỳ vọng | chính sách tốt nhất | cận trên của định lý |
|---|---|---|---|
| U3. + kho và 4 nguồn thật không liên quan, **MimirDraft** (như M7) | 21403.3 | 21370.0 | 21562.5 |
| U4. + kho và 4 nguồn thật không liên quan, **MimirDraft**, tham chiếu thay đổi | 20630.6 | 20594.0 | 20809.5 |
| U5. + kho và 4 nguồn thật không liên quan, **MimirDraft**, 32 tập con | 832856.0 | 830275.3 | 839457.4 (ms) |
| U7. + chỉ kho, tất cả hoặc không | 21575.6 | 21567.0 | 21661.9 |
| U9. + chỉ 4 nguồn nhiễu, tất cả hoặc không | 25822.8 | 25814.0 | 25897.4 |

| Rút theo thời gian | c̄ (ms) | cận, % thời gian draft | vượt tập con tốt nhất, kỳ vọng (%) | tập con tốt nhất | vòng chỉ tra kho | vòng có tra từng nguồn |
|---|---|---|---|---|---|---|
| U5. + kho và 4 nguồn thật không liên quan, **MimirDraft**, 32 tập con | 592.7 | 1.106 | 0.311 | mimirx:hsrd | 0.2503 | s 0.9946; 0 0.2679; 1 0.3178; 2 0.297; 3 0.295 |

Tỉ số tốc độ, trung bình ± độ lệch chuẩn bootstrap: U1 / U0 1.1098 ± 0.0049; U2 / U0 1.1311 ± 0.0052; U3 / U0 1.0846 ± 0.0042; U4 / U0 1.1238 ± 0.0050; U5 / U0 1.0919 ± 0.0043; U6 / U0 1.1412 ± 0.0052; U7 / U0 1.0889 ± 0.0041; U8 / U0 0.9889 ± 0.0019; U9 / U0 0.9958 ± 0.0012; U3 / U1 0.9773 ± 0.0028; U3 / U2 0.9589 ± 0.0027; U4 / U2 0.9935 ± 0.0022; U4 / U3 1.0361 ± 0.0030; U5 / U3 1.0067 ± 0.0013; U5 / U2 0.9653 ± 0.0028; U7 / U6 0.9542 ± 0.0026; U9 / U8 1.0070 ± 0.0019.

| Câu trả lời đúng (output tối đa 256 token) | đúng | chạm giới hạn |
|---|---|---|
| U0. Tinh chỉnh tay, không nguồn mới | 117/300 | 236 |
| U1. + kho và 4 nguồn thật không liên quan, tinh chỉnh tay dùng hết | 116/300 | 235 |
| U2. + kho và 4 nguồn thật không liên quan, learned weights + điểm cố định | 117/300 | 235 |
| U3. + kho và 4 nguồn thật không liên quan, **MimirDraft** (như M7) | 116/300 | 236 |
| U4. + kho và 4 nguồn thật không liên quan, **MimirDraft**, tham chiếu thay đổi | 117/300 | 235 |
| U5. + kho và 4 nguồn thật không liên quan, **MimirDraft**, 32 tập con | 117/300 | 236 |
| U6. + chỉ kho, learned weights + điểm cố định | 117/300 | 236 |
| U7. + chỉ kho, tất cả hoặc không | 116/300 | 236 |
| U8. + chỉ 4 nguồn nhiễu, learned weights + điểm cố định | 115/300 | 235 |
| U9. + chỉ 4 nguồn nhiễu, tất cả hoặc không | 117/300 | 236 |

Lệch output so với target: 273 chỗ, chênh logit lớn nhất 0.0625. Lệch bản nháp: chênh logit lớn nhất 0.0312.

| Dự đoán | Kết quả |
|---|---|
| P291 | đứng |
| P292 | đứng |
| P293 | đứng |
| P294 | đứng |
| P295 | đứng |
| P296 | đứng |
| P297 | đứng |
| P298 | đứng |
| P299 | đứng |
| P300 | đứng |
| P301 | đứng |

# Phát lại 32 chính sách với một và hai luồng CPU

2858 vòng đầu của P4, đo riêng khi GPU rảnh.

| Luồng | trung bình, ms/vòng | phân vị 95% | lớn nhất |
|---|---|---|---|
| 1 | 41.47 | 88.04 | 164.451 |
| 2 | 21.49 | 45.42 | 82.306 |
