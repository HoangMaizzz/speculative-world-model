# Kịch bản 13, gói A bổ sung: cùng tham chiếu P1

Mọi dự đoán đều đứng.

300/300 câu, W = 64.

| Hằng số | ms mỗi lượt drafter | ms mỗi lượt target | token mỗi giây | một lượt đáng giá (token) |
|---|---|---|---|---|
| scored_noisy | 38.00 | 81.2 | 54.21 | 2.06 |

| Nguồn mới của chính sách | -1 | -2 | -3 | -4 | full | none | s0 | s1 | s2 | s3 | s4 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ms mỗi lượt drafter, đo | 36.18 | 36.39 | 36.89 | 36.91 | 36.88 | 35.45 | 36.84 | 37.00 | 37.07 | 37.14 | 37.54 |
| ms mỗi lượt drafter, dùng trong phép rút | 36.31 | 36.50 | 36.69 | 36.88 | 36.88 | 35.45 | 36.74 | 36.93 | 37.12 | 37.31 | 37.50 |

`s`: có kho, `-`: không có kho, số: bao nhiêu nguồn khác. Đo lại bản không nguồn mới ở cuối: 34.96 ms.

| Cấu hình | token/giây | lượt drafter /100 | lượt target /100 | token mỗi bản nháp | tỉ trọng drafter | khớp target |
|---|---|---|---|---|---|---|
| P1. Tinh chỉnh tay, không nguồn mới | 44.1 | 34.76 | 11.68 | 9.008 | 0.56 | 271 |
| P3. + kho và 4 nguồn nhiễu, **MimirDraft**, sáu chính sách, tham chiếu P1 | 47.12 | 29.15 | 11.67 | 9.013 | 0.528 | 276 |
| P4. + kho và 4 nguồn nhiễu, **MimirDraft**, 32 tập con, tham chiếu P1 | 48.08 | 28.63 | 11.66 | 9.018 | 0.519 | 272 |
| P10. + kho và 4 nguồn nhiễu, luôn dùng learned weights + điểm cố định, tham chiếu P1 | 47.34 | 29.08 | 11.68 | 9.008 | 0.528 | 270 |
| P11. + kho và 4 nguồn nhiễu, **MimirDraft**, chọn giữa P1 và chính sách của P10, tham chiếu P1 | 47.26 | 29.13 | 11.68 | 9.008 | 0.529 | 273 |

Trung vị và phân vị 95%:

| Cấu hình | ms mỗi token, theo câu | phát lại, ms/vòng | target chờ, ms/vòng |
|---|---|---|---|
| P1. Tinh chỉnh tay, không nguồn mới | 22.443; 29.243 | 0.0; 0.0 | 0.001; 0.002 |
| P3. + kho và 4 nguồn nhiễu, **MimirDraft**, sáu chính sách, tham chiếu P1 | 21.079; 27.937 | 3.397; 7.54 | 0.007; 0.01 |
| P4. + kho và 4 nguồn nhiễu, **MimirDraft**, 32 tập con, tham chiếu P1 | 20.6; 26.78 | 24.308; 60.595 | 0.007; 0.01 |
| P10. + kho và 4 nguồn nhiễu, luôn dùng learned weights + điểm cố định, tham chiếu P1 | 20.91; 27.353 | 0.002; 0.002 | 0.007; 0.01 |
| P11. + kho và 4 nguồn nhiễu, **MimirDraft**, chọn giữa P1 và chính sách của P10, tham chiếu P1 | 20.945; 27.681 | 0.002; 0.002 | 0.007; 0.011 |

Tỉ số tốc độ, CI 95%:

| A nhanh hơn B | all | math500 | mbpp | gsm8k | humaneval |
|---|---|---|---|---|---|
| P3 / P1 | 1,068 [1,061; 1,076] | 1,084 [1,068; 1,102] | 1,076 [1,064; 1,090] | 1,039 [1,029; 1,049] | 1,071 [1,051; 1,094] |
| P4 / P1 | 1,090 [1,082; 1,099] | 1,108 [1,091; 1,127] | 1,098 [1,084; 1,113] | 1,058 [1,046; 1,070] | 1,095 [1,074; 1,119] |
| P10 / P1 | 1,073 [1,066; 1,082] | 1,090 [1,073; 1,109] | 1,082 [1,068; 1,097] | 1,041 [1,030; 1,053] | 1,078 [1,058; 1,101] |
| P11 / P1 | 1,072 [1,064; 1,080] | 1,088 [1,071; 1,106] | 1,078 [1,065; 1,092] | 1,044 [1,032; 1,056] | 1,076 [1,056; 1,098] |
| P3 / P10 | 0,995 [0,992; 0,998] | 0,994 [0,985; 1,002] | 0,995 [0,990; 0,999] | 0,998 [0,993; 1,002] | 0,994 [0,989; 0,998] |
| P4 / P10 | 1,016 [1,012; 1,019] | 1,016 [1,007; 1,025] | 1,015 [1,009; 1,021] | 1,016 [1,009; 1,021] | 1,016 [1,011; 1,021] |
| P11 / P10 | 0,998 [0,996; 1,001] | 0,998 [0,990; 1,004] | 0,996 [0,992; 1,000] | 1,002 [0,998; 1,006] | 0,998 [0,995; 1,002] |
| P4 / P3 | 1,020 [1,018; 1,023] | 1,022 [1,018; 1,026] | 1,020 [1,015; 1,026] | 1,018 [1,012; 1,024] | 1,022 [1,017; 1,027] |
| P3 / P11 | 0,997 [0,995; 0,999] | 0,997 [0,992; 1,001] | 0,999 [0,995; 1,002] | 0,996 [0,991; 1,000] | 0,996 [0,991; 1,000] |
| P4 / P11 | 1,017 [1,014; 1,020] | 1,019 [1,013; 1,024] | 1,018 [1,013; 1,024] | 1,014 [1,007; 1,019] | 1,018 [1,012; 1,023] |

| Cùng tham chiếu | vòng có bản nháp giống hệt | lượt target mỗi token (%) |
|---|---|---|
| P3 / P1 | 8001/8285 (96.57%) | -0,07 [-0,22; 0,09] |
| P4 / P1 | 7857/8180 (96.05%) | -0,19 [-0,41; 0,02] |
| P10 / P1 | 7874/8193 (96.11%) | -0,04 [-0,24; 0,16] |
| P11 / P1 | 7993/8281 (96.52%) | -0,01 [-0,17; 0,15] |

| Selection | chính sách tốt nhất | hơn tốt nhất (%) | cận (%) | rút nhiều nhất | phát lại, chờ (ms/vòng) |
|---|---|---|---|---|---|
| P3. + kho và 4 nguồn nhiễu, **MimirDraft**, sáu chính sách, tham chiếu P1 | mimirx:hsrdn | 0.182 | 1.062 | mimirx:hsrdn (0.9232) | 3.805, 0.0073 |
| P4. + kho và 4 nguồn nhiễu, **MimirDraft**, 32 tập con, tham chiếu P1 | mimirx:hsrd | 0.319 | 1.196 | mimirx:hsrd (0.7279) | 28.485, 0.0403 |
| P10. + kho và 4 nguồn nhiễu, luôn dùng learned weights + điểm cố định, tham chiếu P1 | mimirx:hsrdn | 0.0 | không rút | mimirx:hsrdn (1.0) | 0.002, 0.0077 |
| P11. + kho và 4 nguồn nhiễu, **MimirDraft**, chọn giữa P1 và chính sách của P10, tham chiếu P1 | mimirx:hsrdn | 0.009 | 0.451 | mimirx:hsrdn (0.9997) | 0.002, 0.0079 |

| Tham chiếu | số lần đổi | lần đổi cuối (vòng) | số vòng mỗi chính sách làm tham chiếu | khác với dãy tính lại từ V |
|---|---|---|---|---|
| P3. + kho và 4 nguồn nhiễu, **MimirDraft**, sáu chính sách, tham chiếu P1 | 0 | 0 | tuned:hrd 8592 | 0 |
| P4. + kho và 4 nguồn nhiễu, **MimirDraft**, 32 tập con, tham chiếu P1 | 0 | 0 | tuned:hrd 8584 | 0 |
| P10. + kho và 4 nguồn nhiễu, luôn dùng learned weights + điểm cố định, tham chiếu P1 | 0 | 0 | tuned:hrd 8596 | 0 |
| P11. + kho và 4 nguồn nhiễu, **MimirDraft**, chọn giữa P1 và chính sách của P10, tham chiếu P1 | 0 | 0 | tuned:hrd 8596 | 0 |

| Selection | số lượt kỳ vọng | chính sách tốt nhất | cận trên của định lý |
|---|---|---|---|
| P3. + kho và 4 nguồn nhiễu, **MimirDraft**, sáu chính sách, tham chiếu P1 | 21451.9 | 21416.0 | 21643.4 |
| P4. + kho và 4 nguồn nhiễu, **MimirDraft**, 32 tập con, tham chiếu P1 | 775411.5 | 773059.8 | 782304.7 (ms) |
| P10. + kho và 4 nguồn nhiễu, luôn dùng learned weights + điểm cố định, tham chiếu P1 | 21405.0 | 21405.0 | – |
| P11. + kho và 4 nguồn nhiễu, **MimirDraft**, chọn giữa P1 và chính sách của P10, tham chiếu P1 | 21441.7 | 21433.0 | 21529.8 |

| Rút theo thời gian | c̄ (ms) | cận, % thời gian draft | vượt tập con tốt nhất, kỳ vọng (%) | tập con tốt nhất | vòng chỉ tra kho | vòng có tra từng nguồn |
|---|---|---|---|---|---|---|
| P4. + kho và 4 nguồn nhiễu, **MimirDraft**, 32 tập con, tham chiếu P1 | 564.6 | 1.196 | 0.304 | mimirx:hsrd | 0.7279 | s 0.9992; w 0.0691; x 0.0841; y 0.0694; z 0.0945 |

Tỉ số tốc độ, trung bình ± độ lệch chuẩn bootstrap: P3 / P1 1.0685 ± 0.0038; P4 / P1 1.0902 ± 0.0041; P10 / P1 1.0736 ± 0.0041; P11 / P1 1.0718 ± 0.0039; P3 / P10 0.9952 ± 0.0015; P4 / P10 1.0155 ± 0.0018; P11 / P10 0.9983 ± 0.0013; P4 / P3 1.0204 ± 0.0014; P3 / P11 0.9969 ± 0.0011; P4 / P11 1.0172 ± 0.0015.

| Câu trả lời đúng (output tối đa 256 token) | đúng | chạm giới hạn |
|---|---|---|
| P1. Tinh chỉnh tay, không nguồn mới | 117/300 | 236 |
| P10. + kho và 4 nguồn nhiễu, luôn dùng learned weights + điểm cố định, tham chiếu P1 | 117/300 | 236 |
| P11. + kho và 4 nguồn nhiễu, **MimirDraft**, chọn giữa P1 và chính sách của P10, tham chiếu P1 | 117/300 | 235 |
| P3. + kho và 4 nguồn nhiễu, **MimirDraft**, sáu chính sách, tham chiếu P1 | 117/300 | 235 |
| P4. + kho và 4 nguồn nhiễu, **MimirDraft**, 32 tập con, tham chiếu P1 | 117/300 | 235 |

Lệch output so với target: 138 chỗ, chênh logit lớn nhất 0.0625. Lệch bản nháp: chênh logit lớn nhất 0.0312.

| Điều kiện của kịch bản | Kết quả |
|---|---|
| số lượt target của mọi cấu hình cùng tham chiếu lệch mốc dưới 0,5% | đạt |
| số lượt (hoặc thời gian) kỳ vọng nằm trong cận của định lý | đạt |

| Dự đoán | Kết quả |
|---|---|
| P302 | đứng |
| P303 | đứng |
| P304 | đứng |
| P305 | đứng |
| P306 | đứng |
| P307 | đứng |

# Kịch bản 13, gói A bổ sung: decoder đã có kho, chỉ thêm 4 nguồn nhiễu

Mọi dự đoán đều đứng.

300/300 câu, W = 64.

| Hằng số | ms mỗi lượt drafter | ms mỗi lượt target | token mỗi giây | một lượt đáng giá (token) |
|---|---|---|---|---|
| scored_noisy | 38.00 | 81.2 | 54.21 | 2.06 |

| Nguồn mới của chính sách | -1 | -2 | -3 | -4 | full | none | s0 | s1 | s2 | s3 | s4 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ms mỗi lượt drafter, đo | 36.18 | 36.39 | 36.89 | 36.91 | 36.88 | 35.45 | 36.84 | 37.00 | 37.07 | 37.14 | 37.54 |
| ms mỗi lượt drafter, dùng trong phép rút | 36.31 | 36.50 | 36.69 | 36.88 | 36.88 | 35.45 | 36.74 | 36.93 | 37.12 | 37.31 | 37.50 |

`s`: có kho, `-`: không có kho, số: bao nhiêu nguồn khác. Đo lại bản không nguồn mới ở cuối: 34.96 ms.

| Cấu hình | token/giây | lượt drafter /100 | lượt target /100 | token mỗi bản nháp | tỉ trọng drafter | khớp target |
|---|---|---|---|---|---|---|
| Q1. Tinh chỉnh tay, có kho | 49.51 | 28.53 | 10.99 | 9.922 | 0.529 | 273 |
| Q2. + 4 nguồn nhiễu, luôn dùng learned weights + điểm cố định, tham chiếu Q1 | 47.94 | 29.21 | 10.97 | 9.93 | 0.542 | 270 |
| Q3. + 4 nguồn nhiễu, **MimirDraft**, chọn giữa Q1 và chính sách của Q2 | 49.4 | 28.54 | 10.99 | 9.921 | 0.528 | 271 |
| Q4. + 4 nguồn nhiễu, **MimirDraft**, 16 tập con, tham chiếu Q1 | 49.33 | 28.56 | 10.99 | 9.922 | 0.528 | 273 |
| Q5. như Q2, chạy một mình | 48.99 | 28.35 | 11.01 | 9.911 | 0.533 | 274 |

Trung vị và phân vị 95%:

| Cấu hình | ms mỗi token, theo câu | phát lại, ms/vòng | target chờ, ms/vòng |
|---|---|---|---|
| Q1. Tinh chỉnh tay, có kho | 20.07; 25.922 | 0.0; 0.0 | 0.001; 0.001 |
| Q2. + 4 nguồn nhiễu, luôn dùng learned weights + điểm cố định, tham chiếu Q1 | 20.761; 26.806 | 0.001; 0.002 | 0.006; 0.01 |
| Q3. + 4 nguồn nhiễu, **MimirDraft**, chọn giữa Q1 và chính sách của Q2 | 20.066; 26.055 | 2.732; 6.382 | 0.006; 0.009 |
| Q4. + 4 nguồn nhiễu, **MimirDraft**, 16 tập con, tham chiếu Q1 | 20.091; 26.047 | 13.399; 32.412 | 0.006; 0.009 |
| Q5. như Q2, chạy một mình | 20.243; 26.508 | 0.0; 0.0 | 0.001; 0.001 |

Tỉ số tốc độ, CI 95%:

| A nhanh hơn B | all | math500 | mbpp | gsm8k | humaneval |
|---|---|---|---|---|---|
| Q2 / Q1 | 0,969 [0,966; 0,971] | 0,969 [0,964; 0,974] | 0,971 [0,966; 0,976] | 0,965 [0,960; 0,971] | 0,968 [0,963; 0,973] |
| Q3 / Q1 | 0,998 [0,996; 1,000] | 0,996 [0,992; 1,000] | 0,998 [0,995; 1,001] | 0,999 [0,995; 1,002] | 0,999 [0,996; 1,002] |
| Q4 / Q1 | 0,997 [0,995; 0,998] | 0,994 [0,990; 0,998] | 0,997 [0,995; 1,000] | 0,998 [0,995; 1,001] | 0,997 [0,994; 1,001] |
| Q5 / Q1 | 0,990 [0,986; 0,994] | 0,991 [0,983; 0,999] | 0,994 [0,987; 1,001] | 0,983 [0,975; 0,991] | 0,988 [0,980; 0,996] |
| Q3 / Q2 | 1,030 [1,027; 1,033] | 1,028 [1,023; 1,034] | 1,028 [1,023; 1,033] | 1,034 [1,028; 1,040] | 1,032 [1,027; 1,038] |
| Q4 / Q2 | 1,029 [1,026; 1,032] | 1,026 [1,020; 1,032] | 1,027 [1,022; 1,032] | 1,034 [1,027; 1,040] | 1,030 [1,025; 1,035] |
| Q4 / Q3 | 0,999 [0,997; 1,000] | 0,998 [0,995; 1,001] | 0,999 [0,996; 1,002] | 1,000 [0,996; 1,004] | 0,998 [0,995; 1,001] |
| Q3 / Q5 | 1,008 [1,005; 1,012] | 1,005 [0,998; 1,012] | 1,004 [0,997; 1,011] | 1,016 [1,008; 1,024] | 1,012 [1,004; 1,019] |
| Q4 / Q5 | 1,007 [1,003; 1,011] | 1,003 [0,996; 1,010] | 1,003 [0,996; 1,011] | 1,015 [1,008; 1,023] | 1,009 [1,001; 1,018] |
| Q5 / Q2 | 1,022 [1,018; 1,026] | 1,023 [1,017; 1,030] | 1,024 [1,016; 1,032] | 1,018 [1,011; 1,026] | 1,020 [1,012; 1,028] |

| Cùng tham chiếu | vòng có bản nháp giống hệt | lượt target mỗi token (%) |
|---|---|---|
| Q2 / Q1 | 7704/7905 (97.46%) | -0,21 [-0,35; -0,09] |
| Q3 / Q1 | 7954/8022 (99.15%) | 0,00 [-0,10; 0,10] |
| Q4 / Q1 | 8085/8089 (99.95%) | 0,00 [0,00; 0,00] |

| Selection | chính sách tốt nhất | hơn tốt nhất (%) | cận (%) | rút nhiều nhất | phát lại, chờ (ms/vòng) |
|---|---|---|---|---|---|
| Q2. + 4 nguồn nhiễu, luôn dùng learned weights + điểm cố định, tham chiếu Q1 | tuned:hsrd | 2.474 | không rút | mimirx:hsrdn (1.0) | 0.001, 0.0069 |
| Q3. + 4 nguồn nhiễu, **MimirDraft**, chọn giữa Q1 và chính sách của Q2 | tuned:hsrd | 0.038 | 0.18 | tuned:hsrd (0.9957) | 3.119, 0.0063 |
| Q4. + 4 nguồn nhiễu, **MimirDraft**, 16 tập con, tham chiếu Q1 | tuned:hsrd | 0.094 | 0.43 | tuned:hsrd (0.9785) | 15.503, 0.0063 |

| Tham chiếu | số lần đổi | lần đổi cuối (vòng) | số vòng mỗi chính sách làm tham chiếu | khác với dãy tính lại từ V |
|---|---|---|---|---|
| Q2. + 4 nguồn nhiễu, luôn dùng learned weights + điểm cố định, tham chiếu Q1 | 0 | 0 | tuned:hsrd 8074 | 0 |
| Q3. + 4 nguồn nhiễu, **MimirDraft**, chọn giữa Q1 và chính sách của Q2 | 0 | 0 | tuned:hsrd 8090 | 0 |
| Q4. + 4 nguồn nhiễu, **MimirDraft**, 16 tập con, tham chiếu Q1 | 0 | 0 | tuned:hsrd 8090 | 0 |

| Selection | số lượt kỳ vọng | chính sách tốt nhất | cận trên của định lý |
|---|---|---|---|
| Q2. + 4 nguồn nhiễu, luôn dùng learned weights + điểm cố định, tham chiếu Q1 | 21501.0 | 20982.0 | – |
| Q3. + 4 nguồn nhiễu, **MimirDraft**, chọn giữa Q1 và chính sách của Q2 | 21003.3 | 20996.0 | 21033.9 |
| Q4. + 4 nguồn nhiễu, **MimirDraft**, 16 tập con, tham chiếu Q1 | 775185.7 | 774543.0 | 777872.3 (ms) |

| Rút theo thời gian | c̄ (ms) | cận, % thời gian draft | vượt tập con tốt nhất, kỳ vọng (%) | tập con tốt nhất | vòng chỉ tra kho | vòng có tra từng nguồn |
|---|---|---|---|---|---|---|
| Q4. + 4 nguồn nhiễu, **MimirDraft**, 16 tập con, tham chiếu Q1 | 563.2 | 0.43 | 0.083 | tuned:hsrd | 0.9785 | s 1.0; w 0.0073; x 0.0075; y 0.0098; z 0.0068 |

Tỉ số tốc độ, trung bình ± độ lệch chuẩn bootstrap: Q2 / Q1 0.9685 ± 0.0014; Q3 / Q1 0.9978 ± 0.0009; Q4 / Q1 0.9966 ± 0.0008; Q5 / Q1 0.9897 ± 0.0020; Q3 / Q2 1.0303 ± 0.0015; Q4 / Q2 1.0290 ± 0.0015; Q4 / Q3 0.9987 ± 0.0008; Q3 / Q5 1.0083 ± 0.0019; Q4 / Q5 1.0070 ± 0.0020; Q5 / Q2 1.0218 ± 0.0020.

| Câu trả lời đúng (output tối đa 256 token) | đúng | chạm giới hạn |
|---|---|---|
| Q1. Tinh chỉnh tay, có kho | 117/300 | 235 |
| Q2. + 4 nguồn nhiễu, luôn dùng learned weights + điểm cố định, tham chiếu Q1 | 117/300 | 236 |
| Q3. + 4 nguồn nhiễu, **MimirDraft**, chọn giữa Q1 và chính sách của Q2 | 117/300 | 235 |
| Q4. + 4 nguồn nhiễu, **MimirDraft**, 16 tập con, tham chiếu Q1 | 117/300 | 235 |
| Q5. như Q2, chạy một mình | 117/300 | 235 |

Lệch output so với target: 139 chỗ, chênh logit lớn nhất 0.0312. Lệch bản nháp: chênh logit lớn nhất 0.0312.

| Điều kiện của kịch bản | Kết quả |
|---|---|
| số lượt target của mọi cấu hình cùng tham chiếu lệch mốc dưới 0,5% | đạt |
| số lượt (hoặc thời gian) kỳ vọng nằm trong cận của định lý | đạt |

| Dự đoán | Kết quả |
|---|---|
| P308 | đứng |
| P309 | đứng |
| P310 | đứng |
| P311 | đứng |
| P312 | đứng |
| P313 | đứng |
| P314 | đứng |

# P1, P3, P10, P11 lặp lại, thứ tự câu 1 và seed 1, 100 câu

Gói chưa đủ câu, chưa chấm dự đoán.

100/100 câu, W = 64.

| Hằng số | ms mỗi lượt drafter | ms mỗi lượt target | token mỗi giây | một lượt đáng giá (token) |
|---|---|---|---|---|
| scored_noisy | 38.00 | 81.2 | 54.21 | 2.06 |

| Cấu hình | token/giây | lượt drafter /100 | lượt target /100 | token mỗi bản nháp | tỉ trọng drafter | khớp target |
|---|---|---|---|---|---|---|
| P1. Tinh chỉnh tay, không nguồn mới | 41.4 | 37.96 | 11.87 | 8.686 | 0.578 | 94 |
| P3. + kho và 4 nguồn nhiễu, **MimirDraft**, sáu chính sách, tham chiếu P1 | 45.8 | 30.03 | 11.87 | 8.688 | 0.534 | 94 |
| P10. + kho và 4 nguồn nhiễu, luôn dùng learned weights + điểm cố định, tham chiếu P1 | 46.0 | 29.77 | 11.86 | 8.686 | 0.534 | 93 |
| P11. + kho và 4 nguồn nhiễu, **MimirDraft**, chọn giữa P1 và chính sách của P10, tham chiếu P1 | 45.99 | 29.8 | 11.86 | 8.686 | 0.534 | 93 |

Trung vị và phân vị 95%:

| Cấu hình | ms mỗi token, theo câu | phát lại, ms/vòng | target chờ, ms/vòng |
|---|---|---|---|
| P1. Tinh chỉnh tay, không nguồn mới | 23.804; 31.634 | 0.0; 0.0 | 0.001; 0.002 |
| P3. + kho và 4 nguồn nhiễu, **MimirDraft**, sáu chính sách, tham chiếu P1 | 21.945; 29.19 | 3.371; 7.682 | 0.007; 0.011 |
| P10. + kho và 4 nguồn nhiễu, luôn dùng learned weights + điểm cố định, tham chiếu P1 | 21.846; 28.923 | 0.001; 0.002 | 0.008; 0.012 |
| P11. + kho và 4 nguồn nhiễu, **MimirDraft**, chọn giữa P1 và chính sách của P10, tham chiếu P1 | 21.591; 28.453 | 0.001; 0.002 | 0.008; 0.012 |

Tỉ số tốc độ, CI 95%:

| A nhanh hơn B | all | gsm8k | humaneval | mbpp | math500 |
|---|---|---|---|---|---|
| P3 / P1 | 1,106 [1,092; 1,121] | 1,062 [1,040; 1,084] | 1,128 [1,086; 1,175] | 1,124 [1,098; 1,151] | 1,118 [1,090; 1,148] |
| P10 / P1 | 1,111 [1,097; 1,126] | 1,066 [1,044; 1,089] | 1,123 [1,081; 1,165] | 1,133 [1,109; 1,160] | 1,124 [1,095; 1,156] |
| P11 / P1 | 1,111 [1,097; 1,126] | 1,062 [1,042; 1,083] | 1,129 [1,085; 1,176] | 1,132 [1,109; 1,157] | 1,124 [1,094; 1,157] |
| P3 / P10 | 0,996 [0,991; 1,000] | 0,996 [0,990; 1,002] | 1,005 [0,998; 1,014] | 0,991 [0,977; 1,003] | 0,995 [0,989; 1,001] |
| P11 / P10 | 1,000 [0,997; 1,003] | 0,997 [0,990; 1,003] | 1,006 [1,001; 1,011] | 0,999 [0,993; 1,005] | 1,000 [0,996; 1,004] |

| Cùng tham chiếu | vòng có bản nháp giống hệt | lượt target mỗi token (%) |
|---|---|---|
| P3 / P1 | 2672/2762 (96.74%) | -0,04 [-0,26; 0,18] |
| P10 / P1 | 2654/2750 (96.51%) | -0,11 [-0,43; 0,19] |
| P11 / P1 | 2655/2750 (96.55%) | -0,11 [-0,43; 0,19] |

| Selection | chính sách tốt nhất | hơn tốt nhất (%) | cận (%) | rút nhiều nhất | phát lại, chờ (ms/vòng) |
|---|---|---|---|---|---|
| P3. + kho và 4 nguồn nhiễu, **MimirDraft**, sáu chính sách, tham chiếu P1 | mimirx:hsrdn | 0.433 | 1.975 | mimirx:hsrdn (0.7745) | 3.843, 0.0075 |
| P10. + kho và 4 nguồn nhiễu, luôn dùng learned weights + điểm cố định, tham chiếu P1 | mimirx:hsrdn | 0.0 | không rút | mimirx:hsrdn (1.0) | 0.002, 0.0083 |
| P11. + kho và 4 nguồn nhiễu, **MimirDraft**, chọn giữa P1 và chính sách của P10, tham chiếu P1 | mimirx:hsrdn | 0.084 | 0.945 | mimirx:hsrdn (0.9986) | 0.005, 0.0082 |

| Tham chiếu | số lần đổi | lần đổi cuối (vòng) | số vòng mỗi chính sách làm tham chiếu | khác với dãy tính lại từ V |
|---|---|---|---|---|
| P3. + kho và 4 nguồn nhiễu, **MimirDraft**, sáu chính sách, tham chiếu P1 | 0 | 0 | tuned:hrd 2842 | 0 |
| P10. + kho và 4 nguồn nhiễu, luôn dùng learned weights + điểm cố định, tham chiếu P1 | 0 | 0 | tuned:hrd 2840 | 0 |
| P11. + kho và 4 nguồn nhiễu, **MimirDraft**, chọn giữa P1 và chính sách của P10, tham chiếu P1 | 0 | 0 | tuned:hrd 2840 | 0 |

| Selection | số lượt kỳ vọng | chính sách tốt nhất | cận trên của định lý |
|---|---|---|---|
| P3. + kho và 4 nguồn nhiễu, **MimirDraft**, sáu chính sách, tham chiếu P1 | 7191.5 | 7160.0 | 7301.4 |
| P10. + kho và 4 nguồn nhiễu, luôn dùng learned weights + điểm cố định, tham chiếu P1 | 7129.0 | 7129.0 | – |
| P11. + kho và 4 nguồn nhiễu, **MimirDraft**, chọn giữa P1 và chính sách của P10, tham chiếu P1 | 7137.7 | 7129.0 | 7196.4 |

Tỉ số tốc độ, trung bình ± độ lệch chuẩn bootstrap: P3 / P1 1.1064 ± 0.0075; P10 / P1 1.1112 ± 0.0074; P11 / P1 1.1109 ± 0.0074; P3 / P10 0.9957 ± 0.0024; P11 / P10 0.9997 ± 0.0015.

Lệch output so với target: 26 chỗ, chênh logit lớn nhất 0.0312. Lệch bản nháp: chênh logit lớn nhất 0.0312.

| Điều kiện của kịch bản | Kết quả |
|---|---|
| số lượt target của mọi cấu hình cùng tham chiếu lệch mốc dưới 0,5% | đạt |
| số lượt (hoặc thời gian) kỳ vọng nằm trong cận của định lý | đạt |


# P1, P3, P10, P11 lặp lại, thứ tự câu 2 và seed 2, 100 câu

Gói chưa đủ câu, chưa chấm dự đoán.

100/100 câu, W = 64.

| Hằng số | ms mỗi lượt drafter | ms mỗi lượt target | token mỗi giây | một lượt đáng giá (token) |
|---|---|---|---|---|
| scored_noisy | 38.00 | 81.2 | 54.21 | 2.06 |

| Cấu hình | token/giây | lượt drafter /100 | lượt target /100 | token mỗi bản nháp | tỉ trọng drafter | khớp target |
|---|---|---|---|---|---|---|
| P1. Tinh chỉnh tay, không nguồn mới | 41.64 | 38.01 | 11.94 | 8.645 | 0.575 | 94 |
| P3. + kho và 4 nguồn nhiễu, **MimirDraft**, sáu chính sách, tham chiếu P1 | 46.25 | 29.89 | 11.91 | 8.67 | 0.53 | 92 |
| P10. + kho và 4 nguồn nhiễu, luôn dùng learned weights + điểm cố định, tham chiếu P1 | 46.34 | 29.82 | 11.91 | 8.68 | 0.53 | 94 |
| P11. + kho và 4 nguồn nhiễu, **MimirDraft**, chọn giữa P1 và chính sách của P10, tham chiếu P1 | 46.28 | 29.88 | 11.91 | 8.68 | 0.531 | 94 |

Trung vị và phân vị 95%:

| Cấu hình | ms mỗi token, theo câu | phát lại, ms/vòng | target chờ, ms/vòng |
|---|---|---|---|
| P1. Tinh chỉnh tay, không nguồn mới | 24.016; 30.702 | 0.0; 0.0 | 0.001; 0.002 |
| P3. + kho và 4 nguồn nhiễu, **MimirDraft**, sáu chính sách, tham chiếu P1 | 21.478; 28.65 | 3.342; 7.493 | 0.006; 0.009 |
| P10. + kho và 4 nguồn nhiễu, luôn dùng learned weights + điểm cố định, tham chiếu P1 | 21.418; 28.595 | 0.001; 0.002 | 0.007; 0.01 |
| P11. + kho và 4 nguồn nhiễu, **MimirDraft**, chọn giữa P1 và chính sách của P10, tham chiếu P1 | 21.414; 28.756 | 0.001; 0.002 | 0.007; 0.01 |

Tỉ số tốc độ, CI 95%:

| A nhanh hơn B | all | math500 | mbpp | gsm8k | humaneval |
|---|---|---|---|---|---|
| P3 / P1 | 1,111 [1,097; 1,125] | 1,126 [1,095; 1,162] | 1,142 [1,114; 1,173] | 1,068 [1,050; 1,087] | 1,095 [1,070; 1,122] |
| P10 / P1 | 1,113 [1,098; 1,128] | 1,129 [1,095; 1,167] | 1,141 [1,110; 1,175] | 1,068 [1,050; 1,088] | 1,104 [1,078; 1,132] |
| P11 / P1 | 1,111 [1,097; 1,126] | 1,126 [1,095; 1,163] | 1,139 [1,110; 1,171] | 1,066 [1,048; 1,087] | 1,106 [1,080; 1,134] |
| P3 / P10 | 0,998 [0,994; 1,004] | 0,997 [0,993; 1,003] | 1,001 [0,990; 1,017] | 1,000 [0,993; 1,007] | 0,991 [0,981; 1,001] |
| P11 / P10 | 0,999 [0,996; 1,002] | 0,998 [0,992; 1,004] | 0,998 [0,994; 1,003] | 0,998 [0,991; 1,004] | 1,002 [0,998; 1,006] |

| Cùng tham chiếu | vòng có bản nháp giống hệt | lượt target mỗi token (%) |
|---|---|---|
| P3 / P1 | 2676/2768 (96.68%) | -0,24 [-0,49; 0,00] |
| P10 / P1 | 2674/2772 (96.46%) | -0,24 [-0,49; 0,00] |
| P11 / P1 | 2674/2772 (96.46%) | -0,24 [-0,49; 0,00] |

| Selection | chính sách tốt nhất | hơn tốt nhất (%) | cận (%) | rút nhiều nhất | phát lại, chờ (ms/vòng) |
|---|---|---|---|---|---|
| P3. + kho và 4 nguồn nhiễu, **MimirDraft**, sáu chính sách, tham chiếu P1 | mimirx:hsrdn | 0.393 | 1.998 | mimirx:hsrdn (0.8141) | 3.734, 0.0066 |
| P10. + kho và 4 nguồn nhiễu, luôn dùng learned weights + điểm cố định, tham chiếu P1 | mimirx:hsrdn | 0.0 | không rút | mimirx:hsrdn (1.0) | 0.001, 0.0074 |
| P11. + kho và 4 nguồn nhiễu, **MimirDraft**, chọn giữa P1 và chính sách của P10, tham chiếu P1 | mimirx:hsrdn | 0.182 | 0.959 | mimirx:hsrdn (0.9986) | 0.005, 0.0073 |

| Tham chiếu | số lần đổi | lần đổi cuối (vòng) | số vòng mỗi chính sách làm tham chiếu | khác với dãy tính lại từ V |
|---|---|---|---|---|
| P3. + kho và 4 nguồn nhiễu, **MimirDraft**, sáu chính sách, tham chiếu P1 | 0 | 0 | tuned:hrd 2851 | 0 |
| P10. + kho và 4 nguồn nhiễu, luôn dùng learned weights + điểm cố định, tham chiếu P1 | 0 | 0 | tuned:hrd 2851 | 0 |
| P11. + kho và 4 nguồn nhiễu, **MimirDraft**, chọn giữa P1 và chính sách của P10, tham chiếu P1 | 0 | 0 | tuned:hrd 2851 | 0 |

| Selection | số lượt kỳ vọng | chính sách tốt nhất | cận trên của định lý |
|---|---|---|---|
| P3. + kho và 4 nguồn nhiễu, **MimirDraft**, sáu chính sách, tham chiếu P1 | 7156.2 | 7125.0 | 7267.4 |
| P10. + kho và 4 nguồn nhiễu, luôn dùng learned weights + điểm cố định, tham chiếu P1 | 7138.0 | 7138.0 | – |
| P11. + kho và 4 nguồn nhiễu, **MimirDraft**, chọn giữa P1 và chính sách của P10, tham chiếu P1 | 7146.6 | 7138.0 | 7206.5 |

Tỉ số tốc độ, trung bình ± độ lệch chuẩn bootstrap: P3 / P1 1.1107 ± 0.0073; P10 / P1 1.1127 ± 0.0078; P11 / P1 1.1113 ± 0.0075; P3 / P10 0.9982 ± 0.0026; P11 / P10 0.9988 ± 0.0014.

Lệch output so với target: 26 chỗ, chênh logit lớn nhất 0.0312. Lệch bản nháp: chênh logit lớn nhất 0.0312.

| Điều kiện của kịch bản | Kết quả |
|---|---|
| số lượt target của mọi cấu hình cùng tham chiếu lệch mốc dưới 0,5% | đạt |
| số lượt (hoặc thời gian) kỳ vọng nằm trong cận của định lý | đạt |


# P1, P3, P10, P11 lặp lại, thứ tự câu 3 và seed 3, 100 câu

Gói chưa đủ câu, chưa chấm dự đoán.

100/100 câu, W = 64.

| Hằng số | ms mỗi lượt drafter | ms mỗi lượt target | token mỗi giây | một lượt đáng giá (token) |
|---|---|---|---|---|
| scored_noisy | 38.00 | 81.2 | 54.21 | 2.06 |

| Cấu hình | token/giây | lượt drafter /100 | lượt target /100 | token mỗi bản nháp | tỉ trọng drafter | khớp target |
|---|---|---|---|---|---|---|
| P1. Tinh chỉnh tay, không nguồn mới | 41.94 | 37.71 | 11.95 | 8.649 | 0.572 | 90 |
| P3. + kho và 4 nguồn nhiễu, **MimirDraft**, sáu chính sách, tham chiếu P1 | 46.23 | 30.0 | 11.93 | 8.66 | 0.529 | 90 |
| P10. + kho và 4 nguồn nhiễu, luôn dùng learned weights + điểm cố định, tham chiếu P1 | 46.21 | 29.94 | 11.91 | 8.704 | 0.529 | 91 |
| P11. + kho và 4 nguồn nhiễu, **MimirDraft**, chọn giữa P1 và chính sách của P10, tham chiếu P1 | 46.23 | 29.94 | 11.91 | 8.704 | 0.529 | 91 |

Trung vị và phân vị 95%:

| Cấu hình | ms mỗi token, theo câu | phát lại, ms/vòng | target chờ, ms/vòng |
|---|---|---|---|
| P1. Tinh chỉnh tay, không nguồn mới | 23.735; 30.804 | 0.0; 0.0 | 0.001; 0.001 |
| P3. + kho và 4 nguồn nhiễu, **MimirDraft**, sáu chính sách, tham chiếu P1 | 21.442; 28.666 | 3.285; 7.449 | 0.006; 0.009 |
| P10. + kho và 4 nguồn nhiễu, luôn dùng learned weights + điểm cố định, tham chiếu P1 | 21.416; 28.557 | 0.001; 0.002 | 0.007; 0.009 |
| P11. + kho và 4 nguồn nhiễu, **MimirDraft**, chọn giữa P1 và chính sách của P10, tham chiếu P1 | 21.588; 28.426 | 0.001; 0.002 | 0.007; 0.009 |

Tỉ số tốc độ, CI 95%:

| A nhanh hơn B | all | math500 | humaneval | gsm8k | mbpp |
|---|---|---|---|---|---|
| P3 / P1 | 1,102 [1,087; 1,117] | 1,116 [1,091; 1,144] | 1,093 [1,050; 1,143] | 1,054 [1,038; 1,072] | 1,135 [1,104; 1,169] |
| P10 / P1 | 1,102 [1,085; 1,118] | 1,112 [1,088; 1,139] | 1,104 [1,060; 1,155] | 1,059 [1,044; 1,075] | 1,128 [1,086; 1,168] |
| P11 / P1 | 1,102 [1,086; 1,118] | 1,113 [1,089; 1,139] | 1,105 [1,062; 1,154] | 1,060 [1,044; 1,077] | 1,127 [1,087; 1,167] |
| P3 / P10 | 1,000 [0,995; 1,006] | 1,004 [0,999; 1,009] | 0,991 [0,984; 0,998] | 0,995 [0,986; 1,005] | 1,007 [0,995; 1,026] |
| P11 / P10 | 1,000 [0,998; 1,003] | 1,001 [0,995; 1,006] | 1,001 [0,997; 1,005] | 1,001 [0,997; 1,005] | 1,000 [0,993; 1,006] |

| Cùng tham chiếu | vòng có bản nháp giống hệt | lượt target mỗi token (%) |
|---|---|---|
| P3 / P1 | 2737/2806 (97.54%) | -0,17 [-0,35; 0,00] |
| P10 / P1 | 2600/2721 (95.55%) | -0,35 [-0,69; -0,04] |
| P11 / P1 | 2600/2721 (95.55%) | -0,35 [-0,69; -0,04] |

| Selection | chính sách tốt nhất | hơn tốt nhất (%) | cận (%) | rút nhiều nhất | phát lại, chờ (ms/vòng) |
|---|---|---|---|---|---|
| P3. + kho và 4 nguồn nhiễu, **MimirDraft**, sáu chính sách, tham chiếu P1 | mimirx:hsrdn | 0.504 | 2.009 | mimirx:hsrdn (0.7539) | 3.715, 0.0066 |
| P10. + kho và 4 nguồn nhiễu, luôn dùng learned weights + điểm cố định, tham chiếu P1 | mimirx:hsrdn | 0.0 | không rút | mimirx:hsrdn (1.0) | 0.001, 0.007 |
| P11. + kho và 4 nguồn nhiễu, **MimirDraft**, chọn giữa P1 và chính sách của P10, tham chiếu P1 | mimirx:hsrdn | 0.0 | 0.964 | mimirx:hsrdn (0.9996) | 0.002, 0.0071 |

| Tham chiếu | số lần đổi | lần đổi cuối (vòng) | số vòng mỗi chính sách làm tham chiếu | khác với dãy tính lại từ V |
|---|---|---|---|---|
| P3. + kho và 4 nguồn nhiễu, **MimirDraft**, sáu chính sách, tham chiếu P1 | 0 | 0 | tuned:hrd 2853 | 0 |
| P10. + kho và 4 nguồn nhiễu, luôn dùng learned weights + điểm cố định, tham chiếu P1 | 0 | 0 | tuned:hrd 2848 | 0 |
| P11. + kho và 4 nguồn nhiễu, **MimirDraft**, chọn giữa P1 và chính sách của P10, tham chiếu P1 | 0 | 0 | tuned:hrd 2848 | 0 |

| Selection | số lượt kỳ vọng | chính sách tốt nhất | cận trên của định lý |
|---|---|---|---|
| P3. + kho và 4 nguồn nhiễu, **MimirDraft**, sáu chính sách, tham chiếu P1 | 7172.4 | 7139.0 | 7282.4 |
| P10. + kho và 4 nguồn nhiễu, luôn dùng learned weights + điểm cố định, tham chiếu P1 | 7161.0 | 7161.0 | – |
| P11. + kho và 4 nguồn nhiễu, **MimirDraft**, chọn giữa P1 và chính sách của P10, tham chiếu P1 | 7169.6 | 7161.0 | 7230.0 |

Tỉ số tốc độ, trung bình ± độ lệch chuẩn bootstrap: P3 / P1 1.1021 ± 0.0077; P10 / P1 1.1017 ± 0.0084; P11 / P1 1.1021 ± 0.0083; P3 / P10 1.0004 ± 0.0029; P11 / P10 1.0004 ± 0.0014.

Lệch output so với target: 38 chỗ, chênh logit lớn nhất 0.0312. Lệch bản nháp: chênh logit lớn nhất 0.0312.

| Điều kiện của kịch bản | Kết quả |
|---|---|
| số lượt target của mọi cấu hình cùng tham chiếu lệch mốc dưới 0,5% | đạt |
| số lượt (hoặc thời gian) kỳ vọng nằm trong cận của định lý | đạt |


# Kịch bản 13, gói E: sai số của phát lại, M5 (tham chiếu cố định)

2000 vòng rút ngẫu nhiên; mỗi chính sách nháp thật từ cùng một trạng thái.

| Chính sách | lượt thật | lượt phát lại | số vòng lệch | lệch lớn nhất | tổng độ lệch (%) | bản nháp giống hệt |
|---|---|---|---|---|---|---|
| tuned:hrd | 6116 | 6116 | 8 | 1 | 0.131 | 1991 |
| fixed:hsrdn | 7178 | 7177 | 5 | 1 | 0.07 | 1991 |
| bucket:hsrdn | 6226 | 6225 | 9 | 1 | 0.145 | 1986 |
| tuned:hsrdn | 6111 | 6110 | 7 | 1 | 0.115 | 1990 |
| mimir:hsrdn | 5250 | 5250 | 6 | 1 | 0.114 | 1991 |
| mimirx:hsrdn | 5127 | 5129 | 1 | 2 | 0.039 | 1999 |

# Kịch bản 13, gói E: sai số của phát lại, N4 (tham chiếu thay đổi)

2000 vòng rút ngẫu nhiên; mỗi chính sách nháp thật từ cùng một trạng thái.

| Chính sách | lượt thật | lượt phát lại | số vòng lệch | lệch lớn nhất | tổng độ lệch (%) | bản nháp giống hệt |
|---|---|---|---|---|---|---|
| tuned:hrd | 6782 | 6786 | 9 | 2 | 0.177 | 1989 |
| fixed:hsrdn | 7599 | 7599 | 10 | 2 | 0.158 | 1986 |
| bucket:hsrdn | 6605 | 6602 | 11 | 4 | 0.227 | 1986 |
| tuned:hsrdn | 6432 | 6434 | 9 | 2 | 0.155 | 1988 |
| mimir:hsrdn | 5417 | 5416 | 5 | 1 | 0.092 | 1993 |
| mimirx:hsrdn | 5214 | 5214 | 0 | 0 | 0.0 | 2000 |

| Dự đoán | Kết quả |
|---|---|
| P317 | đứng |
| P318 | đứng |

# Ba lần lặp: thứ tự câu và seed 1, 2, 3, mỗi lần 100 câu

| A nhanh hơn B | lần 1 | lần 2 | lần 3 | trung bình ± độ lệch chuẩn giữa các lần | gộp, CI 95% | bớt lượt drafter, gộp (%) |
|---|---|---|---|---|---|---|
| P3 / P1 | 1,106 [1,092; 1,121] | 1,111 [1,097; 1,125] | 1,102 [1,087; 1,117] | 1.1064 ± 0.0044 | 1,106 [1,094; 1,119] | 20,89 [19,28; 22,55] |
| P10 / P1 | 1,111 [1,097; 1,126] | 1,113 [1,098; 1,128] | 1,102 [1,085; 1,118] | 1.1085 ± 0.006 | 1,109 [1,096; 1,122] | 21,23 [19,60; 22,91] |
| P11 / P1 | 1,111 [1,097; 1,126] | 1,111 [1,097; 1,126] | 1,102 [1,086; 1,118] | 1.1081 ± 0.0052 | 1,108 [1,096; 1,121] | 21,16 [19,54; 22,83] |
| P3 / P10 | 0,996 [0,991; 1,000] | 0,998 [0,994; 1,004] | 1,000 [0,995; 1,006] | 0.9981 ± 0.0024 | 0,998 [0,996; 1,001] | -0,42 [-0,74; -0,06] |
| P11 / P10 | 1,000 [0,997; 1,003] | 0,999 [0,996; 1,002] | 1,000 [0,998; 1,003] | 0.9996 ± 0.0008 | 1,000 [0,998; 1,001] | -0,09 [-0,20; 0,00] |

| Dự đoán | Kết quả |
|---|---|
| P315 | đứng |
| P316 | đứng |
