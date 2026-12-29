# Kịch bản 6: MimirDraft 64 so với baseline công khai và bản cố định tinh chỉnh

Mọi dự đoán đều đứng.

## GB10, phần A: Qwen 1.5B → 7B, 300 câu holdout (300/300 câu)

| Cấu hình | token/giây | so với target | lượt drafter /100 | lượt target /100 | tỉ trọng drafter | ms/lượt drafter | ms/lượt target | dựng cây, ms/lượt | học, ms/lượt | khớp target |
|---|---|---|---|---|---|---|---|---|---|---|
| Target một mình | 12.7 | 1 | – | 100.0 | – | – | 78.4 | – | – | 300 |
| SuffixDecoding + cùng kho | 31.81 | 2,50 [2,45; 2,56] | – | 45.6 | – | – | 68.13 | – | – | 272 |
| Cố định 64 tinh chỉnh, luật dừng cũ | 65.7 | 5,17 [5,08; 5,27] | 29.38 | 10.35 | 0.452 | 23.39 | 75.85 | 0.206 | 0.008 | 268 |
| **MimirDraft 64**, luật dừng cũ | 65.94 | 5,19 [5,09; 5,30] | 29.18 | 10.34 | 0.45 | 23.39 | 75.82 | 0.203 | 0.017 | 277 |

**MimirDraft 64**, luật dừng cũ nhanh hơn (lần), CI 95%:

| Nhóm | Target một mình | SuffixDecoding + cùng kho | Cố định 64 tinh chỉnh, luật dừng cũ |
|---|---|---|---|
| all | 5,193 [5,090; 5,296] | 2,073 [2,045; 2,101] | 1,004 [1,000; 1,007] |
| math500 | 5,364 [5,146; 5,588] | 2,327 [2,263; 2,394] | 1,006 [0,999; 1,013] |
| mbpp | 5,033 [4,855; 5,225] | 1,896 [1,850; 1,942] | 1,005 [0,999; 1,011] |
| gsm8k | 5,062 [4,888; 5,241] | 2,284 [2,225; 2,341] | 0,999 [0,994; 1,005] |
| humaneval | 5,470 [5,223; 5,730] | 1,764 [1,681; 1,847] | 1,004 [0,997; 1,010] |
| toán | 5,215 [5,076; 5,357] | 2,306 [2,262; 2,349] | 1,002 [0,998; 1,007] |
| code | 5,172 [5,027; 5,324] | 1,854 [1,814; 1,894] | 1,005 [1,000; 1,009] |

Lượt drafter bớt được (%): Cố định 64 tinh chỉnh, luật dừng cũ 0,7 [0,2; 1,2].

Baseline công khai mạnh nhất: SuffixDecoding + cùng kho.

Ngưỡng 28/12 (cận dưới so với phương pháp công khai mạnh nhất ≥ 1,05): đạt, cận dưới 2.0447.

Lệch output so với target: 83 chỗ, chênh logit lớn nhất 0.0312. Lệch bản nháp: chênh logit lớn nhất 0.0.

## GB10, phần B: Llama 1B → 8B, 200 câu toán (200/200 câu)

| Cấu hình | token/giây | so với target | lượt drafter /100 | lượt target /100 | tỉ trọng drafter | ms/lượt drafter | ms/lượt target | dựng cây, ms/lượt | học, ms/lượt | khớp target |
|---|---|---|---|---|---|---|---|---|---|---|
| Target một mình | 13.48 | 1 | – | 100.0 | – | – | 73.7 | – | – | 200 |
| Token Recycling | 32.37 | 2,40 [2,38; 2,43] | – | 32.66 | – | – | 93.06 | – | – | 179 |
| SuffixDecoding + cùng kho | 25.59 | 1,90 [1,86; 1,94] | – | 52.44 | – | – | 73.57 | – | – | 182 |
| DFlash | 42.69 | 3,17 [3,10; 3,24] | 25.56 | 25.56 | 0.167 | 15.3 | 74.5 | 0.0 | 0.0 | 180 |
| Cố định 64 tinh chỉnh, luật dừng cũ | 60.78 | 4,51 [4,41; 4,60] | 35.8 | 11.38 | 0.386 | 17.75 | 83.58 | 0.166 | 0.005 | 182 |
| **MimirDraft 64**, luật dừng cũ | 61.02 | 4,53 [4,43; 4,62] | 35.7 | 11.31 | 0.387 | 17.76 | 83.71 | 0.164 | 0.01 | 183 |

**MimirDraft 64**, luật dừng cũ nhanh hơn (lần), CI 95%:

| Nhóm | Target một mình | Token Recycling | SuffixDecoding + cùng kho | DFlash | Cố định 64 tinh chỉnh, luật dừng cũ |
|---|---|---|---|---|---|
| all | 4,526 [4,426; 4,623] | 1,885 [1,849; 1,921] | 2,384 [2,333; 2,434] | 1,429 [1,400; 1,457] | 1,004 [0,999; 1,009] |
| math500 | 4,681 [4,527; 4,840] | 1,939 [1,884; 1,998] | 2,322 [2,246; 2,399] | 1,562 [1,514; 1,609] | 1,006 [0,999; 1,013] |
| gsm8k | 4,347 [4,241; 4,457] | 1,822 [1,780; 1,866] | 2,456 [2,394; 2,521] | 1,277 [1,252; 1,304] | 1,002 [0,996; 1,008] |

Lượt drafter bớt được (%): DFlash -39,7 [-43,3; -36,3]; Cố định 64 tinh chỉnh, luật dừng cũ 0,3 [-0,4; 1,0].

Baseline công khai mạnh nhất: DFlash.

DFlash, số token mỗi lượt target: all 3.912; math500 3.695; gsm8k 4.218.

Ngưỡng 28/12 (cận dưới so với phương pháp công khai mạnh nhất ≥ 1,05): đạt, cận dưới 1.4003.

Lệch output so với target: 94 chỗ, chênh logit lớn nhất 0.0312. Lệch bản nháp: chênh logit lớn nhất 0.0.

| Dự đoán | Kết quả |
|---|---|
| P169 | đứng |
| P170 | đứng |
| P171 | đứng |
| P172 | đứng |
| P173 | đứng |
| P174 | đứng |
| P175 | đứng |
| P177 | đứng |
| P176 | đứng |
