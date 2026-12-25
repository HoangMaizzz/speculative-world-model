# MimirDraft, phiên 2

Số câu: 200 (code), 200 (Llama), 200 (đổi miền). Mọi dự đoán đã chấm đều đứng.

## Test 1, Qwen code

| Cấu hình | token/giây | lượt drafter /100 | lượt target /100 | tỉ trọng drafter | dựng cây, ms/lượt | học, ms/lượt | khớp target |
|---|---|---|---|---|---|---|---|
| target_ar | 15.84 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 | 200 |
| fixed32 | 48.49 | 30.75 | 11.38 | 0.514 | 0.185 | 0.017 | 185 |
| fixed64 | 49.89 | 28.85 | 11.21 | 0.506 | 0.301 | 0.017 | 188 |
| fixed64_store.25 | 50.47 | 28.06 | 11.26 | 0.498 | 0.306 | 0.017 | 186 |
| fixed64_store.1 | 50.71 | 27.88 | 11.22 | 0.497 | 0.309 | 0.017 | 190 |
| bucket64_drafts | 51.13 | 27.36 | 11.16 | 0.494 | 0.411 | 0.037 | 185 |
| mimir32 | 51.44 | 27.52 | 11.2 | 0.491 | 0.261 | 0.036 | 182 |
| mimir64 | 52.93 | 25.68 | 11.06 | 0.48 | 0.442 | 0.037 | 189 |
| mimir64_nolearn | 49.31 | 29.18 | 11.29 | 0.508 | 0.427 | 0.033 | 185 |
| mimir64_devfrozen | 51.61 | 27.02 | 11.08 | 0.492 | 0.441 | 0.035 | 187 |

| Cặp | Nhanh hơn (lần), CI 95% | Lượt drafter bớt (%) |
|---|---|---|
| mimir32 vs fixed32 | 1,061 [1,054; 1,068] | 10,5 [9,5; 11,5] |
| mimir64 vs fixed32 | 1,092 [1,085; 1,099] | 16,5 [15,5; 17,5] |
| mimir64 vs fixed64_store.25 | 1,049 [1,043; 1,055] | 8,5 [7,6; 9,4] |
| mimir64 vs bucket64_drafts | 1,035 [1,030; 1,041] | 6,1 [5,4; 6,9] |
| mimir64 vs target_ar | 3,342 [3,257; 3,430] | – |
| mimir64 vs fixed64 | 1,061 [1,054; 1,068] | 11,0 [10,1; 11,9] |
| mimir64 vs fixed64_store.1 | 1,044 [1,038; 1,050] | 7,9 [7,0; 8,7] |
| mimir64 vs mimir64_nolearn | 1,073 [1,067; 1,080] | 12,0 [11,2; 12,8] |
| mimir64 vs mimir64_devfrozen | 1,026 [1,020; 1,031] | 4,9 [4,1; 5,8] |
| fixed64 vs fixed32 | 1,029 [1,024; 1,033] | 6,2 [5,6; 6,7] |

Lệch output so với target: 123 chỗ, chênh logit lớn nhất 0.0312.

## Test 1, Llama toán

| Cấu hình | token/giây | lượt drafter /100 | lượt target /100 | tỉ trọng drafter | dựng cây, ms/lượt | học, ms/lượt | khớp target |
|---|---|---|---|---|---|---|---|
| target_ar | 14.88 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 | 200 |
| fixed32 | 50.92 | 40.56 | 11.81 | 0.448 | 0.187 | 0.016 | 173 |
| fixed64 | 51.16 | 38.2 | 11.75 | 0.448 | 0.297 | 0.016 | 172 |
| fixed64_store.25 | 52.03 | 36.99 | 11.71 | 0.441 | 0.304 | 0.016 | 175 |
| fixed64_store.1 | 52.03 | 36.8 | 11.67 | 0.439 | 0.311 | 0.016 | 174 |
| bucket64_drafts | 52.1 | 36.7 | 11.66 | 0.44 | 0.402 | 0.033 | 176 |
| mimir32 | 52.65 | 37.68 | 11.7 | 0.432 | 0.269 | 0.033 | 168 |
| mimir64 | 53.29 | 34.77 | 11.63 | 0.428 | 0.443 | 0.034 | 172 |
| mimir64_nolearn | 49.94 | 39.22 | 11.92 | 0.453 | 0.431 | 0.03 | 175 |
| mimir64_devfrozen | 53.16 | 34.99 | 11.65 | 0.429 | 0.446 | 0.033 | 173 |

| Cặp | Nhanh hơn (lần), CI 95% | Lượt drafter bớt (%) |
|---|---|---|
| mimir32 vs fixed32 | 1,034 [1,027; 1,041] | 7,1 [6,3; 7,9] |
| mimir64 vs fixed32 | 1,046 [1,039; 1,054] | 14,3 [13,5; 15,1] |
| mimir64 vs fixed64_store.25 | 1,024 [1,017; 1,031] | 6,0 [5,2; 6,8] |
| mimir64 vs bucket64_drafts | 1,023 [1,015; 1,030] | 5,3 [4,4; 6,1] |
| mimir64 vs target_ar | 3,582 [3,504; 3,659] | – |
| mimir64 vs fixed64 | 1,042 [1,034; 1,049] | 9,0 [8,2; 9,8] |
| mimir64 vs fixed64_store.1 | 1,024 [1,017; 1,031] | 5,5 [4,8; 6,3] |
| mimir64 vs mimir64_nolearn | 1,067 [1,059; 1,075] | 11,3 [10,6; 12,1] |
| mimir64 vs mimir64_devfrozen | 1,002 [0,996; 1,009] | 0,6 [-0,0; 1,3] |
| fixed64 vs fixed32 | 1,005 [1,000; 1,009] | 5,8 [5,3; 6,3] |

Lệch output so với target: 242 chỗ, chênh logit lớn nhất 0.0312.

## Test 3: đổi miền

| Cấu hình | token/giây | lượt drafter /100 | lượt target /100 | tỉ trọng drafter | dựng cây, ms/lượt | học, ms/lượt | khớp target |
|---|---|---|---|---|---|---|---|
| fixed64 | 38.75 | 46.03 | 9.94 | 0.632 | 0.303 | 0.019 | 188 |
| mimir64_frozen50 | 39.28 | 44.79 | 9.94 | 0.629 | 0.468 | 0.041 | 188 |
| mimir64_continual | 42.04 | 40.2 | 9.94 | 0.605 | 0.466 | 0.046 | 188 |

| Lượt drafter /100, từng khối 50 câu | toán | code | toán | code |
|---|---|---|---|---|
| fixed64 | 44.93 | 47.01 | 46.24 | 45.96 |
| mimir64_continual | 39.27 | 41.08 | 40.61 | 39.86 |
| mimir64_frozen50 | 39.27 | 51.33 | 40.35 | 48.19 |

| Cặp, câu 51–200 | Nhanh hơn (lần), CI 95% | Lượt drafter bớt (%) |
|---|---|---|
| mimir64_continual vs mimir64_frozen50 | 1,091 [1,081; 1,103] | 13,1 [11,7; 14,6] |
| mimir64_continual vs fixed64 | 1,084 [1,077; 1,092] | 12,7 [11,7; 13,7] |
| mimir64_frozen50 vs fixed64 | 0,994 [0,982; 1,004] | -0,4 [-2,3; 1,2] |

Lệch output so với target: 36 chỗ, chênh logit lớn nhất 0.0312.

Lệch bản nháp giữa các cấu hình: 64 chỗ, chênh logit lớn nhất 0.0469.

| Dự đoán | Kết quả |
|---|---|
| P111 | đứng |
| P117 | đứng |
| P118 | đứng |
| P119 | đứng |
| P120 | đứng |
| P121 | đứng |
| P122 | đứng |
| P123 | đứng |
| P124 | đứng |
| P125 | đứng |
