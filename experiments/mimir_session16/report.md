# Gói A2: kho tốt đến cùng nguồn xấu

Không đạt: P236, P240.

300/300 câu, W = 64.

| Hằng số | ms mỗi lượt drafter | ms mỗi lượt target | token mỗi giây | một lượt đáng giá (token) |
|---|---|---|---|---|
| bare | 34.98 | 81.1 | 44.07 | 1.54 |
| noisy | 36.79 | 81.6 | 49.18 | 1.81 |
| scored_noisy | 38.00 | 81.3 | 53.85 | 2.05 |

| Cấu hình | token/giây | lượt drafter /100 | lượt target /100 | token mỗi bản nháp | tỉ trọng drafter | khớp target |
|---|---|---|---|---|---|---|
| M1. Tinh chỉnh tay, bỏ kho | 44.33 | 35.21 | 11.47 | 9.343 | 0.561 | 278 |
| M2. + kho và 4 nguồn nhiễu, tinh chỉnh tay dùng hết | 44.98 | 32.83 | 11.78 | 8.762 | 0.548 | 278 |
| M3. + kho và 4 nguồn nhiễu, bật/tắt | 43.46 | 35.15 | 11.45 | 9.372 | 0.567 | 276 |
| M4. + kho và 4 nguồn nhiễu, learned weights + điểm cố định | 49.2 | 27.93 | 11.34 | 9.49 | 0.519 | 277 |
| M5. + kho và 4 nguồn nhiễu, **MimirDraft** | 47.53 | 29.53 | 11.48 | 9.323 | 0.53 | 279 |
| M6. + kho và 4 nguồn thật không liên quan, bật/tắt | 47.47 | 30.22 | 11.46 | 9.353 | 0.531 | 278 |
| M7. + kho và 4 nguồn thật không liên quan, **MimirDraft** | 48.05 | 29.17 | 11.48 | 9.332 | 0.524 | 282 |
| M8. không nguồn mới, **MimirDraft** | 44.15 | 35.24 | 11.48 | 9.325 | 0.561 | 281 |

Trung vị và phân vị 95%:

| Cấu hình | ms mỗi token, theo câu | phát lại, ms/vòng | target chờ, ms/vòng |
|---|---|---|---|
| M1. Tinh chỉnh tay, bỏ kho | 22.179; 28.86 | 0.0; 0.0 | 0.001; 0.002 |
| M2. + kho và 4 nguồn nhiễu, tinh chỉnh tay dùng hết | 21.953; 27.748 | 0.0; 0.0 | 0.001; 0.002 |
| M3. + kho và 4 nguồn nhiễu, bật/tắt | 22.854; 29.408 | 0.001; 0.002 | 0.007; 0.012 |
| M4. + kho và 4 nguồn nhiễu, learned weights + điểm cố định | 20.093; 26.664 | 0.0; 0.0 | 0.001; 0.002 |
| M5. + kho và 4 nguồn nhiễu, **MimirDraft** | 20.716; 27.396 | 5.216; 11.657 | 0.007; 0.012 |
| M6. + kho và 4 nguồn thật không liên quan, bật/tắt | 20.734; 27.319 | 0.001; 0.002 | 0.007; 0.012 |
| M7. + kho và 4 nguồn thật không liên quan, **MimirDraft** | 20.359; 27.021 | 3.355; 7.905 | 0.007; 0.012 |
| M8. không nguồn mới, **MimirDraft** | 22.184; 29.144 | 1.16; 3.052 | 0.007; 0.012 |

Tỉ số tốc độ, CI 95%:

| A nhanh hơn B | all | math500 | mbpp | gsm8k | humaneval |
|---|---|---|---|---|---|
| M2 / M1 | 1,015 [1,008; 1,022] | 1,018 [1,005; 1,032] | 1,015 [1,002; 1,029] | 0,995 [0,982; 1,008] | 1,039 [1,020; 1,059] |
| M3 / M1 | 0,980 [0,974; 0,987] | 0,990 [0,978; 1,002] | 0,974 [0,964; 0,985] | 0,969 [0,958; 0,981] | 0,996 [0,979; 1,014] |
| M4 / M1 | 1,110 [1,101; 1,119] | 1,121 [1,104; 1,141] | 1,126 [1,107; 1,145] | 1,069 [1,058; 1,082] | 1,119 [1,095; 1,148] |
| M5 / M1 | 1,072 [1,065; 1,080] | 1,089 [1,073; 1,107] | 1,080 [1,065; 1,095] | 1,041 [1,030; 1,052] | 1,077 [1,057; 1,100] |
| M6 / M1 | 1,071 [1,063; 1,079] | 1,096 [1,079; 1,113] | 1,072 [1,058; 1,087] | 1,037 [1,025; 1,050] | 1,081 [1,061; 1,105] |
| M7 / M1 | 1,084 [1,076; 1,092] | 1,102 [1,086; 1,121] | 1,089 [1,075; 1,105] | 1,053 [1,041; 1,066] | 1,090 [1,068; 1,115] |
| M8 / M1 | 0,996 [0,994; 0,998] | 0,998 [0,994; 1,001] | 0,996 [0,990; 1,000] | 0,995 [0,991; 0,999] | 0,996 [0,992; 1,001] |
| M5 / M2 | 1,056 [1,049; 1,064] | 1,069 [1,052; 1,086] | 1,064 [1,051; 1,076] | 1,046 [1,034; 1,058] | 1,037 [1,019; 1,055] |
| M5 / M3 | 1,094 [1,087; 1,100] | 1,100 [1,086; 1,115] | 1,108 [1,096; 1,120] | 1,074 [1,064; 1,085] | 1,081 [1,066; 1,097] |
| M5 / M4 | 0,966 [0,961; 0,971] | 0,971 [0,960; 0,981] | 0,959 [0,950; 0,968] | 0,973 [0,965; 0,981] | 0,962 [0,951; 0,972] |
| M7 / M6 | 1,012 [1,009; 1,016] | 1,006 [0,999; 1,013] | 1,016 [1,012; 1,021] | 1,016 [1,009; 1,022] | 1,008 [0,999; 1,017] |
| M7 / M5 | 1,011 [1,009; 1,013] | 1,012 [1,008; 1,017] | 1,009 [1,005; 1,013] | 1,012 [1,007; 1,016] | 1,012 [1,007; 1,018] |

| Cùng tham chiếu | vòng có bản nháp giống hệt | lượt target mỗi token (%) |
|---|---|---|
| M3 / M1 | 7693/8038 (95.71%) | -0,19 [-0,48; 0,06] |
| M5 / M1 | 7626/8011 (95.19%) | 0,02 [-0,21; 0,26] |
| M6 / M1 | 7672/8014 (95.73%) | -0,13 [-0,48; 0,17] |
| M7 / M1 | 7754/8086 (95.89%) | 0,06 [-0,15; 0,28] |
| M8 / M1 | 8023/8227 (97.52%) | 0,06 [-0,08; 0,21] |

| Selection | chính sách tốt nhất | hơn tốt nhất (%) | cận (%) | rút nhiều nhất | phát lại, chờ (ms/vòng) |
|---|---|---|---|---|---|
| M3. + kho và 4 nguồn nhiễu, bật/tắt | tuned:hsrdn | -0.066 | 0.301 | tuned:hsrdn (0.9839) | 0.034, 0.008 |
| M5. + kho và 4 nguồn nhiễu, **MimirDraft** | mimirx:hsrdn | 0.166 | 1.062 | mimirx:hsrdn (0.9234) | 5.803, 0.0076 |
| M6. + kho và 4 nguồn thật không liên quan, bật/tắt | tuned:hsrd0123 | 0.009 | 0.424 | tuned:hsrd0123 (0.9991) | 0.002, 0.008 |
| M7. + kho và 4 nguồn thật không liên quan, **MimirDraft** | mimirx:hsrd0123 | 0.154 | 0.9 | mimirx:hsrd0123 (0.9301) | 3.822, 0.0076 |
| M8. không nguồn mới, **MimirDraft** | tuned:hrd | 0.035 | 1.455 | tuned:hrd (0.3657) | 1.367, 0.0076 |

Lệch output so với target: 171 chỗ, chênh logit lớn nhất 0.0312. Lệch bản nháp: chênh logit lớn nhất 0.0312.

| Dự đoán | Kết quả |
|---|---|
| P231 | đứng |
| P232 | đứng |
| P233 | đứng |
| P234 | đứng |
| P235 | đứng |
| P236 | hỏng |
| P237 | đứng |
| P238 | đứng |
| P239 | đứng |
| P240 | hỏng |
| P241 | đứng |

# Gói D: output tới 1.024 token

Mọi dự đoán đều đứng.

300/300 câu, W = 64.

| Hằng số | ms mỗi lượt drafter | ms mỗi lượt target | token mỗi giây | một lượt đáng giá (token) |
|---|---|---|---|---|
| full | 37.15 | 81.8 | 55.45 | 2.06 |

| Cấu hình | token/giây | lượt drafter /100 | lượt target /100 | token mỗi bản nháp | tỉ trọng drafter | khớp target |
|---|---|---|---|---|---|---|
| Target một mình | 15.76 | – | 100.0 | – | – | 300 |
| **MimirDraft** (cấu hình phiên 12) | 50.18 | 28.06 | 11.09 | 9.511 | 0.524 | 266 |

Trung vị và phân vị 95%:

| Cấu hình | ms mỗi token, theo câu | phát lại, ms/vòng | target chờ, ms/vòng |
|---|---|---|---|
| Target một mình | 63.244; 64.218 | – | – |
| **MimirDraft** (cấu hình phiên 12) | 19.851; 25.792 | 2.105; 4.946 | 0.006; 0.012 |

Tỉ số tốc độ, CI 95%:

| A nhanh hơn B | all | math500 | mbpp | gsm8k | humaneval |
|---|---|---|---|---|---|
| select / target_ar | 3,183 [3,132; 3,235] | 3,359 [3,263; 3,459] | 3,048 [2,959; 3,147] | 3,102 [3,004; 3,200] | 3,175 [3,067; 3,289] |

| Selection | chính sách tốt nhất | hơn tốt nhất (%) | cận (%) | rút nhiều nhất | phát lại, chờ (ms/vòng) |
|---|---|---|---|---|---|
| **MimirDraft** (cấu hình phiên 12) | tuned:hsrd | 0.051 | 0.413 | tuned:hsrd (0.9845) | 2.424, 0.0075 |

Lệch output so với target: 34 chỗ, chênh logit lớn nhất 0.0469. Lệch bản nháp: chênh logit lớn nhất 0.0.

| Bộ | số câu | target đúng | MimirDraft đúng | chỉ target đúng | chỉ MimirDraft đúng | bị cắt (target, MimirDraft) | token mỗi output |
|---|---|---|---|---|---|---|---|
| math500 | 75 | 51 | 52 | 0 | 1 | 7, 7 | 545.5 |
| mbpp | 100 | 60 | 60 | 1 | 1 | 0, 0 | 346.2 |
| gsm8k | 75 | 68 | 68 | 0 | 0 | 0, 0 | 278.0 |
| humaneval | 50 | 44 | 44 | 0 | 0 | 0, 0 | 430.2 |
| all | 300 | 223 | 224 | 1 | 2 | 7, 7 | 393.0 |

FP32 ở 34 chỗ output lệch target: chọn token của target 19 lần, của MimirDraft 15 lần, token khác 0 lần. Chênh logit (trung vị; phân vị 95%): FP16 [0.016, 0.031], FP32 [0.014, 0.024].

| Dự đoán | Kết quả |
|---|---|
| P244 | đứng |
| P245 | đứng |
| P242 | đứng |
| P243 | đứng |
| P246 | đứng |

# M5 lặp lại, thứ tự câu 1

Gói chưa đủ câu, chưa chấm dự đoán.

100/100 câu, W = 64.

| Hằng số | ms mỗi lượt drafter | ms mỗi lượt target | token mỗi giây | một lượt đáng giá (token) |
|---|---|---|---|---|
| bare | 34.98 | 81.1 | 44.07 | 1.54 |

| Cấu hình | token/giây | lượt drafter /100 | lượt target /100 | token mỗi bản nháp | tỉ trọng drafter | khớp target |
|---|---|---|---|---|---|---|
| S1. M5, seed 1 | 46.34 | 30.02 | 12.06 | 8.568 | 0.527 | 96 |
| S2. M5, seed 2 | 46.34 | 30.01 | 12.03 | 8.603 | 0.527 | 96 |
| S3. M5, seed 3 | 46.13 | 30.18 | 12.08 | 8.56 | 0.527 | 95 |

Trung vị và phân vị 95%:

| Cấu hình | ms mỗi token, theo câu | phát lại, ms/vòng | target chờ, ms/vòng |
|---|---|---|---|
| S1. M5, seed 1 | 21.241; 28.8 | 4.737; 11.14 | 0.006; 0.007 |
| S2. M5, seed 2 | 21.34; 27.964 | 4.906; 11.655 | 0.006; 0.007 |
| S3. M5, seed 3 | 21.272; 28.529 | 4.742; 11.24 | 0.006; 0.007 |

Tỉ số tốc độ, CI 95%:

| A nhanh hơn B | all | math500 | mbpp | gsm8k | humaneval |
|---|---|---|---|---|---|
| S2 / S1 | 1,000 [0,996; 1,005] | 1,000 [0,993; 1,006] | 1,006 [0,996; 1,020] | 0,996 [0,989; 1,004] | 0,996 [0,990; 1,002] |
| S3 / S1 | 0,995 [0,991; 0,999] | 0,992 [0,984; 1,000] | 1,000 [0,995; 1,006] | 0,993 [0,983; 1,002] | 0,996 [0,986; 1,006] |

| Cùng tham chiếu | vòng có bản nháp giống hệt | lượt target mỗi token (%) |
|---|---|---|
| S2 / S1 | 2658/2753 (96.55%) | -0,24 [-0,68; 0,17] |
| S3 / S1 | 2683/2785 (96.34%) | 0,13 [-0,21; 0,49] |

| Selection | chính sách tốt nhất | hơn tốt nhất (%) | cận (%) | rút nhiều nhất | phát lại, chờ (ms/vòng) |
|---|---|---|---|---|---|
| S1. M5, seed 1 | mimirx:hsrdn | 0.419 | 1.98 | mimirx:hsrdn (0.8032) | 5.361, 0.0059 |
| S2. M5, seed 2 | mimirx:hsrdn | 0.349 | 1.977 | mimirx:hsrdn (0.8031) | 5.619, 0.0059 |
| S3. M5, seed 3 | mimirx:hsrdn | 0.613 | 1.968 | mimirx:hsrdn (0.8049) | 5.454, 0.0059 |

Lệch output so với target: 13 chỗ, chênh logit lớn nhất 0.0312. Lệch bản nháp: chênh logit lớn nhất 0.0312.


# M5 lặp lại, thứ tự câu 2

Gói chưa đủ câu, chưa chấm dự đoán.

100/100 câu, W = 64.

| Hằng số | ms mỗi lượt drafter | ms mỗi lượt target | token mỗi giây | một lượt đáng giá (token) |
|---|---|---|---|---|
| bare | 34.98 | 81.1 | 44.07 | 1.54 |

| Cấu hình | token/giây | lượt drafter /100 | lượt target /100 | token mỗi bản nháp | tỉ trọng drafter | khớp target |
|---|---|---|---|---|---|---|
| S1. M5, seed 1 | 45.89 | 30.1 | 12.08 | 8.549 | 0.528 | 93 |
| S2. M5, seed 2 | 46.06 | 30.09 | 12.08 | 8.535 | 0.529 | 93 |
| S3. M5, seed 3 | 45.89 | 30.1 | 12.11 | 8.526 | 0.528 | 94 |

Trung vị và phân vị 95%:

| Cấu hình | ms mỗi token, theo câu | phát lại, ms/vòng | target chờ, ms/vòng |
|---|---|---|---|
| S1. M5, seed 1 | 21.451; 28.708 | 4.977; 11.856 | 0.006; 0.011 |
| S2. M5, seed 2 | 21.432; 28.148 | 4.943; 11.917 | 0.006; 0.01 |
| S3. M5, seed 3 | 21.419; 28.239 | 4.773; 11.293 | 0.006; 0.011 |

Tỉ số tốc độ, CI 95%:

| A nhanh hơn B | all | gsm8k | humaneval | mbpp | math500 |
|---|---|---|---|---|---|
| S2 / S1 | 1,004 [0,999; 1,009] | 1,005 [0,995; 1,014] | 0,999 [0,990; 1,010] | 1,007 [0,999; 1,014] | 1,003 [0,992; 1,012] |
| S3 / S1 | 1,000 [0,996; 1,004] | 1,001 [0,993; 1,008] | 0,999 [0,988; 1,007] | 1,000 [0,992; 1,006] | 1,001 [0,993; 1,010] |

| Cùng tham chiếu | vòng có bản nháp giống hệt | lượt target mỗi token (%) |
|---|---|---|
| S2 / S1 | 2679/2794 (95.88%) | -0,02 [-0,45; 0,40] |
| S3 / S1 | 2706/2806 (96.44%) | 0,22 [-0,10; 0,57] |

| Selection | chính sách tốt nhất | hơn tốt nhất (%) | cận (%) | rút nhiều nhất | phát lại, chờ (ms/vòng) |
|---|---|---|---|---|---|
| S1. M5, seed 1 | mimirx:hsrdn | 0.376 | 1.94 | mimirx:hsrdn (0.757) | 5.648, 0.0065 |
| S2. M5, seed 2 | mimirx:hsrdn | 0.432 | 1.95 | mimirx:hsrdn (0.7226) | 5.664, 0.0065 |
| S3. M5, seed 3 | mimirx:hsrdn | 0.404 | 1.942 | mimirx:hsrdn (0.775) | 5.432, 0.0065 |

Lệch output so với target: 20 chỗ, chênh logit lớn nhất 0.0312. Lệch bản nháp: chênh logit lớn nhất 0.0156.


# M5 lặp lại, thứ tự câu 3

Gói chưa đủ câu, chưa chấm dự đoán.

100/100 câu, W = 64.

| Hằng số | ms mỗi lượt drafter | ms mỗi lượt target | token mỗi giây | một lượt đáng giá (token) |
|---|---|---|---|---|
| bare | 34.98 | 81.1 | 44.07 | 1.54 |

| Cấu hình | token/giây | lượt drafter /100 | lượt target /100 | token mỗi bản nháp | tỉ trọng drafter | khớp target |
|---|---|---|---|---|---|---|
| S1. M5, seed 1 | 46.38 | 29.94 | 12.18 | 8.491 | 0.523 | 93 |
| S2. M5, seed 2 | 46.3 | 29.99 | 12.2 | 8.48 | 0.523 | 96 |
| S3. M5, seed 3 | 46.25 | 29.99 | 12.2 | 8.491 | 0.523 | 96 |

Trung vị và phân vị 95%:

| Cấu hình | ms mỗi token, theo câu | phát lại, ms/vòng | target chờ, ms/vòng |
|---|---|---|---|
| S1. M5, seed 1 | 21.556; 28.93 | 4.565; 11.134 | 0.005; 0.007 |
| S2. M5, seed 2 | 21.441; 29.307 | 4.503; 11.142 | 0.005; 0.007 |
| S3. M5, seed 3 | 21.472; 29.093 | 4.617; 11.033 | 0.005; 0.007 |

Tỉ số tốc độ, CI 95%:

| A nhanh hơn B | all | math500 | mbpp | gsm8k | humaneval |
|---|---|---|---|---|---|
| S2 / S1 | 0,998 [0,995; 1,002] | 0,999 [0,994; 1,005] | 0,999 [0,993; 1,005] | 0,994 [0,987; 1,002] | 1,002 [0,996; 1,008] |
| S3 / S1 | 0,997 [0,994; 1,000] | 0,996 [0,990; 1,003] | 1,000 [0,994; 1,005] | 0,995 [0,989; 1,001] | 0,999 [0,992; 1,006] |

| Cùng tham chiếu | vòng có bản nháp giống hệt | lượt target mỗi token (%) |
|---|---|---|
| S2 / S1 | 2729/2813 (97.01%) | 0,15 [-0,08; 0,41] |
| S3 / S1 | 2752/2828 (97.31%) | 0,11 [-0,16; 0,41] |

| Selection | chính sách tốt nhất | hơn tốt nhất (%) | cận (%) | rút nhiều nhất | phát lại, chờ (ms/vòng) |
|---|---|---|---|---|---|
| S1. M5, seed 1 | mimirx:hsrdn | 0.364 | 1.978 | mimirx:hsrdn (0.8084) | 5.256, 0.0057 |
| S2. M5, seed 2 | mimirx:hsrdn | 0.321 | 1.976 | mimirx:hsrdn (0.8658) | 5.202, 0.0058 |
| S3. M5, seed 3 | mimirx:hsrdn | 0.378 | 1.977 | mimirx:hsrdn (0.8421) | 5.24, 0.0059 |

Lệch output so với target: 15 chỗ, chênh logit lớn nhất 0.0312. Lệch bản nháp: chênh logit lớn nhất 0.0312.


# Sai số của phát lại

200 vòng rút ngẫu nhiên; mỗi chính sách nháp thật từ cùng một trạng thái.

| Chính sách | lượt thật | lượt phát lại | số vòng lệch | lệch lớn nhất | tổng độ lệch (%) | bản nháp giống hệt |
|---|---|---|---|---|---|---|
| tuned:hrd | 628 | 628 | 2 | 1 | 0.318 | 198 |
| fixed:hsrdn | 659 | 659 | 2 | 1 | 0.303 | 198 |
| bucket:hsrdn | 588 | 588 | 2 | 1 | 0.34 | 198 |
| tuned:hsrdn | 573 | 572 | 1 | 1 | 0.175 | 198 |
| mimir:hsrdn | 503 | 503 | 2 | 1 | 0.398 | 198 |
| mimirx:hsrdn | 484 | 484 | 0 | 0 | 0.0 | 200 |

P247: đứng

# M5 lặp lại: 3 thứ tự câu × 3 seed

Lượt drafter /100: [30.02, 30.01, 30.18, 30.1, 30.09, 30.1, 29.94, 29.99, 29.99], chênh 0.8%. Token/giây: [46.34, 46.34, 46.13, 45.89, 46.06, 45.89, 46.38, 46.3, 46.25], chênh 1.07%. P248: đứng
