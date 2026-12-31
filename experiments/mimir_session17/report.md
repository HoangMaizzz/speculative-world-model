# Kịch bản 12: tham chiếu thay đổi và bộ nhớ ở target

Mọi dự đoán đều đứng.

300/300 câu, W = 64.

| Hằng số | ms mỗi lượt drafter | ms mỗi lượt target | token mỗi giây | một lượt đáng giá (token) |
|---|---|---|---|---|
| bare | 34.34 | 81.1 | 44.58 | 1.53 |
| scored_noisy | 36.94 | 81.3 | 55.33 | 2.04 |

| Cấu hình | token/giây | lượt drafter /100 | lượt target /100 | token mỗi bản nháp | tỉ trọng drafter | khớp target |
|---|---|---|---|---|---|---|
| N1. Tinh chỉnh tay, bỏ kho | 44.46 | 35.26 | 11.45 | 9.367 | 0.565 | 272 |
| N2. + kho và 4 nguồn nhiễu, learned weights + điểm cố định | 49.33 | 28.47 | 10.98 | 9.964 | 0.533 | 277 |
| N3. + kho và 4 nguồn nhiễu, **MimirDraft**, tham chiếu N1 | 47.74 | 29.17 | 11.62 | 9.1 | 0.528 | 272 |
| N4. + kho và 4 nguồn nhiễu, **MimirDraft**, tham chiếu thay đổi | 49.32 | 28.46 | 10.99 | 9.965 | 0.532 | 275 |
| N5. như N2, 32 nút ở target | 54.06 | 23.39 | 9.68 | 8.728 | 0.499 | 274 |
| N6. như N3, 32 nút ở target | 50.65 | 25.09 | 10.7 | 7.927 | 0.486 | 273 |
| N7. như N4, 32 nút ở target | 53.89 | 23.45 | 9.68 | 8.75 | 0.499 | 271 |
| N8. chỉ kho, **MimirDraft**, tham chiếu tinh chỉnh tay, 32 nút | 55.44 | 23.56 | 9.64 | 8.813 | 0.487 | 274 |
| N9. chỉ kho, **MimirDraft**, tham chiếu thay đổi, 32 nút | 55.49 | 23.52 | 9.64 | 8.807 | 0.487 | 273 |
| N10. N1 với 32 nút ở target (thêm ngoài kịch bản) | 47.3 | 30.3 | 10.7 | 7.927 | 0.519 | 277 |

Trung vị và phân vị 95%:

| Cấu hình | ms mỗi token, theo câu | phát lại, ms/vòng | target chờ, ms/vòng |
|---|---|---|---|
| N1. Tinh chỉnh tay, bỏ kho | 22.211; 28.742 | 0.0; 0.0 | 0.001; 0.002 |
| N2. + kho và 4 nguồn nhiễu, learned weights + điểm cố định | 20.032; 26.499 | 0.0; 0.0 | 0.001; 0.002 |
| N3. + kho và 4 nguồn nhiễu, **MimirDraft**, tham chiếu N1 | 20.671; 27.109 | 5.114; 11.339 | 0.008; 0.011 |
| N4. + kho và 4 nguồn nhiễu, **MimirDraft**, tham chiếu thay đổi | 20.025; 26.378 | 5.641; 11.954 | 0.008; 0.011 |
| N5. như N2, 32 nút ở target | 18.372; 25.693 | 0.0; 0.0 | 0.001; 0.002 |
| N6. như N3, 32 nút ở target | 19.477; 26.942 | 4.769; 11.299 | 0.009; 0.011 |
| N7. như N4, 32 nút ở target | 18.406; 25.4 | 5.144; 11.605 | 0.009; 0.011 |
| N8. chỉ kho, **MimirDraft**, tham chiếu tinh chỉnh tay, 32 nút | 17.937; 24.624 | 1.929; 4.798 | 0.009; 0.011 |
| N9. chỉ kho, **MimirDraft**, tham chiếu thay đổi, 32 nút | 17.941; 24.424 | 1.938; 4.84 | 0.009; 0.011 |
| N10. N1 với 32 nút ở target (thêm ngoài kịch bản) | 20.764; 28.54 | 0.0; 0.0 | 0.001; 0.002 |

Tỉ số tốc độ, CI 95%:

| A nhanh hơn B | all | math500 | mbpp | gsm8k | humaneval |
|---|---|---|---|---|---|
| N2 / N1 | 1,109 [1,100; 1,119] | 1,121 [1,101; 1,143] | 1,128 [1,110; 1,146] | 1,065 [1,054; 1,077] | 1,119 [1,095; 1,146] |
| N3 / N1 | 1,074 [1,066; 1,083] | 1,090 [1,072; 1,110] | 1,078 [1,064; 1,094] | 1,044 [1,032; 1,057] | 1,082 [1,062; 1,104] |
| N4 / N1 | 1,109 [1,100; 1,119] | 1,122 [1,102; 1,143] | 1,128 [1,111; 1,146] | 1,064 [1,053; 1,076] | 1,118 [1,095; 1,144] |
| N5 / N1 | 1,216 [1,203; 1,229] | 1,208 [1,182; 1,235] | 1,243 [1,217; 1,271] | 1,154 [1,138; 1,171] | 1,268 [1,233; 1,306] |
| N6 / N1 | 1,139 [1,130; 1,149] | 1,134 [1,116; 1,154] | 1,143 [1,126; 1,161] | 1,115 [1,100; 1,131] | 1,175 [1,153; 1,200] |
| N7 / N1 | 1,212 [1,200; 1,226] | 1,206 [1,182; 1,233] | 1,240 [1,214; 1,267] | 1,146 [1,131; 1,163] | 1,267 [1,234; 1,304] |
| N8 / N1 | 1,247 [1,234; 1,260] | 1,247 [1,221; 1,276] | 1,269 [1,244; 1,295] | 1,187 [1,169; 1,205] | 1,293 [1,260; 1,328] |
| N9 / N1 | 1,248 [1,236; 1,262] | 1,246 [1,220; 1,274] | 1,271 [1,246; 1,297] | 1,188 [1,170; 1,206] | 1,295 [1,263; 1,331] |
| N10 / N1 | 1,064 [1,057; 1,071] | 1,046 [1,032; 1,061] | 1,058 [1,047; 1,069] | 1,073 [1,060; 1,086] | 1,092 [1,071; 1,115] |
| N4 / N3 | 1,033 [1,028; 1,038] | 1,029 [1,019; 1,039] | 1,046 [1,037; 1,056] | 1,019 [1,011; 1,027] | 1,034 [1,022; 1,044] |
| N4 / N2 | 1,000 [0,998; 1,002] | 1,000 [0,997; 1,004] | 1,000 [0,997; 1,004] | 0,999 [0,995; 1,003] | 0,999 [0,992; 1,006] |
| N7 / N6 | 1,064 [1,057; 1,072] | 1,063 [1,049; 1,079] | 1,084 [1,071; 1,098] | 1,028 [1,016; 1,040] | 1,078 [1,058; 1,101] |
| N7 / N5 | 0,997 [0,994; 1,000] | 0,999 [0,993; 1,005] | 0,997 [0,992; 1,002] | 0,994 [0,989; 0,998] | 0,999 [0,991; 1,007] |
| N9 / N8 | 1,001 [0,999; 1,003] | 1,000 [0,996; 1,003] | 1,002 [0,999; 1,004] | 1,001 [0,996; 1,005] | 1,002 [0,998; 1,006] |
| N5 / N2 | 1,096 [1,087; 1,104] | 1,077 [1,059; 1,094] | 1,102 [1,087; 1,119] | 1,083 [1,071; 1,096] | 1,133 [1,111; 1,155] |
| N6 / N3 | 1,061 [1,054; 1,068] | 1,040 [1,028; 1,053] | 1,060 [1,047; 1,072] | 1,068 [1,052; 1,084] | 1,085 [1,064; 1,110] |
| N7 / N4 | 1,093 [1,085; 1,101] | 1,075 [1,060; 1,091] | 1,099 [1,084; 1,114] | 1,077 [1,065; 1,091] | 1,133 [1,113; 1,154] |
| N6 / N10 | 1,071 [1,064; 1,079] | 1,084 [1,069; 1,101] | 1,080 [1,068; 1,094] | 1,040 [1,028; 1,053] | 1,075 [1,057; 1,096] |
| N7 / N10 | 1,139 [1,127; 1,153] | 1,153 [1,127; 1,181] | 1,172 [1,148; 1,197] | 1,068 [1,053; 1,085] | 1,160 [1,123; 1,202] |

| Cùng tham chiếu | vòng có bản nháp giống hệt | lượt target mỗi token (%) |
|---|---|---|
| N6 / N10 | 6954/7300 (95.26%) | -0,05 [-0,29; 0,19] |

| Selection | chính sách tốt nhất | hơn tốt nhất (%) | cận (%) | rút nhiều nhất | phát lại, chờ (ms/vòng) |
|---|---|---|---|---|---|
| N3. + kho và 4 nguồn nhiễu, **MimirDraft**, tham chiếu N1 | mimirx:hsrdn | 0.14 | 1.067 | mimirx:hsrdn (0.9311) | 5.701, 0.0082 |
| N4. + kho và 4 nguồn nhiễu, **MimirDraft**, tham chiếu thay đổi | mimirx:hsrdn | 0.096 | 1.2 | mimirx:hsrdn (0.9778) | 6.222, 0.0082 |
| N6. như N3, 32 nút ở target | mimirx:hsrdn | 0.201 | 1.139 | mimirx:hsrdn (0.9003) | 5.46, 0.0083 |
| N7. như N4, 32 nút ở target | mimirx:hsrdn | 0.168 | 1.313 | mimirx:hsrdn (0.9766) | 5.782, 0.0085 |
| N8. chỉ kho, **MimirDraft**, tham chiếu tinh chỉnh tay, 32 nút | tuned:hsrd | 0.185 | 0.571 | tuned:hsrd (0.9597) | 2.266, 0.0083 |
| N9. chỉ kho, **MimirDraft**, tham chiếu thay đổi, 32 nút | tuned:hsrd | 0.098 | 0.573 | tuned:hsrd (0.9693) | 2.274, 0.0084 |

| Tham chiếu | số lần đổi | lần đổi cuối (vòng) | số vòng mỗi chính sách làm tham chiếu | khác với dãy tính lại từ V |
|---|---|---|---|---|
| N3. + kho và 4 nguồn nhiễu, **MimirDraft**, tham chiếu N1 | 0 | 0 | tuned:hrd 8550 | 0 |
| N4. + kho và 4 nguồn nhiễu, **MimirDraft**, tham chiếu thay đổi | 3 | 4 | tuned:hrd 1; fixed:hsrdn 1; tuned:hsrdn 2; mimirx:hsrdn 8086 | 0 |
| N6. như N3, 32 nút ở target | 0 | 0 | tuned:hrd 7875 | 0 |
| N7. như N4, 32 nút ở target | 3 | 7 | tuned:hrd 1; fixed:hsrdn 1; tuned:hsrdn 5; mimirx:hsrdn 7120 | 0 |
| N8. chỉ kho, **MimirDraft**, tham chiếu tinh chỉnh tay, 32 nút | 0 | 0 | tuned:hsrd 7090 | 0 |
| N9. chỉ kho, **MimirDraft**, tham chiếu thay đổi, 32 nút | 1 | 2 | fixed:hsrd 2; tuned:hsrd 7090 | 0 |

| Selection | số lượt kỳ vọng | chính sách tốt nhất | cận trên của định lý |
|---|---|---|---|
| N3. + kho và 4 nguồn nhiễu, **MimirDraft**, tham chiếu N1 | 21468.0 | 21433.0 | 21661.7 |
| N4. + kho và 4 nguồn nhiễu, **MimirDraft**, tham chiếu thay đổi | 20965.2 | 20936.0 | 21187.3 |
| N6. như N3, 32 nút ở target | 18463.9 | 18427.0 | 18636.9 |
| N7. như N4, 32 nút ở target | 17260.3 | 17231.0 | 17457.2 |
| N8. chỉ kho, **MimirDraft**, tham chiếu tinh chỉnh tay, 32 nút | 17320.7 | 17304.0 | 17402.8 |
| N9. chỉ kho, **MimirDraft**, tham chiếu thay đổi, 32 nút | 17306.8 | 17291.0 | 17390.1 |

| Nút thêm ở target | nút mỗi vòng | token nhận từ các nút đó, trên 100 token |
|---|---|---|
| N5. như N2, 32 nút ở target | 31.94 | 22.98 |
| N6. như N3, 32 nút ở target | 31.91 | 19.92 |
| N7. như N4, 32 nút ở target | 31.94 | 22.93 |
| N8. chỉ kho, **MimirDraft**, tham chiếu tinh chỉnh tay, 32 nút | 31.94 | 22.45 |
| N9. chỉ kho, **MimirDraft**, tham chiếu thay đổi, 32 nút | 31.93 | 22.52 |
| N10. N1 với 32 nút ở target (thêm ngoài kịch bản) | 31.91 | 19.89 |

Tỉ số tốc độ, trung bình ± độ lệch chuẩn bootstrap: N2 / N1 1.1095 ± 0.0048; N3 / N1 1.0739 ± 0.0043; N4 / N1 1.1093 ± 0.0047; N5 / N1 1.2159 ± 0.0067; N6 / N1 1.1393 ± 0.0047; N7 / N1 1.2123 ± 0.0065; N8 / N1 1.2471 ± 0.0066; N9 / N1 1.2482 ± 0.0066; N10 / N1 1.0639 ± 0.0036; N4 / N3 1.0331 ± 0.0024; N4 / N2 0.9998 ± 0.0011; N7 / N6 1.0641 ± 0.0038; N7 / N5 0.9970 ± 0.0015; N9 / N8 1.0009 ± 0.0009; N5 / N2 1.0959 ± 0.0043; N6 / N3 1.0609 ± 0.0038; N7 / N4 1.0928 ± 0.0040; N6 / N10 1.0709 ± 0.0038; N7 / N10 1.1395 ± 0.0066.

| Câu trả lời đúng (output tối đa 256 token) | đúng | chạm giới hạn |
|---|---|---|
| N1. Tinh chỉnh tay, bỏ kho | 116/300 | 236 |
| N10. N1 với 32 nút ở target (thêm ngoài kịch bản) | 116/300 | 235 |
| N2. + kho và 4 nguồn nhiễu, learned weights + điểm cố định | 117/300 | 235 |
| N3. + kho và 4 nguồn nhiễu, **MimirDraft**, tham chiếu N1 | 117/300 | 235 |
| N4. + kho và 4 nguồn nhiễu, **MimirDraft**, tham chiếu thay đổi | 117/300 | 236 |
| N5. như N2, 32 nút ở target | 116/300 | 236 |
| N6. như N3, 32 nút ở target | 117/300 | 235 |
| N7. như N4, 32 nút ở target | 117/300 | 235 |
| N8. chỉ kho, **MimirDraft**, tham chiếu tinh chỉnh tay, 32 nút | 116/300 | 236 |
| N9. chỉ kho, **MimirDraft**, tham chiếu thay đổi, 32 nút | 116/300 | 236 |

Dựng cây ở target, ms mỗi vòng (đã tính vào thời gian): {'N5': 3.567, 'N6': 0.466, 'N7': 3.601, 'N8': 0.957, 'N9': 0.941, 'N10': 0.491}.

Lệch output so với target: 262 chỗ, chênh logit lớn nhất 0.0625. Lệch bản nháp: chênh logit lớn nhất 0.0312.

| Điều kiện của kịch bản | Kết quả |
|---|---|
| cận dưới 95% của N4/N3 và N7/N6 đều > 1 | đạt |
| N7 không chậm hơn N5 quá 1% | đạt |
| cận dưới 95% của N9/N8 ≥ 0,995 | đạt |
| số drafter call kỳ vọng không vượt cận trên của định lý | đạt |

| Dự đoán | Kết quả |
|---|---|
| P249 | đứng |
| P250 | đứng |
| P251 | đứng |
| P252 | đứng |
| P253 | đứng |
| P254 | đứng |
| P255 | đứng |
| P256 | đứng |
| P257 | đứng |
| P258 | đứng |
| P259 | đứng |
| P260 | đứng |
| P261 | đứng |

# N7 với ba seed của phép rút

20 câu ngoài holdout, không tính giờ. Dựng lại từ log cho đúng mọi V và tham chiếu (kiểm lúc chạy).

- Seed 2: 264/426 vòng giống hệt seed đầu (bản nháp, output, V, tham chiếu); 19 câu có chỗ lệch; chỗ lệch đầu tiên: {'at': [80, 3], 'prompt': 'math500:342', 'logit_gap': 0.03125}.
- Seed 3: 259/426 vòng giống hệt seed đầu (bản nháp, output, V, tham chiếu); 18 câu có chỗ lệch; chỗ lệch đầu tiên: {'at': [80, 3], 'prompt': 'math500:342', 'logit_gap': 0.03125}.

P262: hỏng
