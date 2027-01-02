# Kịch bản 13, gói C: bảng chính, Qwen, 300 câu holdout

Không đạt: P331.

300/300 câu, W = 64.

| Hằng số | ms mỗi lượt drafter | ms mỗi lượt target | token mỗi giây | một lượt đáng giá (token) |
|---|---|---|---|---|
| scored_noisy | 39.11 | 81.6 | 53.09 | 2.08 |

| Cấu hình | token/giây | lượt drafter /100 | lượt target /100 | token mỗi bản nháp | tỉ trọng drafter | khớp target |
|---|---|---|---|---|---|---|
| Target một mình | 15.89 | – | 100.0 | – | – | 300 |
| Token Recycling | 28.9 | – | 33.7 | – | – | 270 |
| SuffixDecoding + cùng kho | 31.2 | – | 45.32 | – | – | 278 |
| **MimirDraft**, tham chiếu cố định | 54.29 | 23.4 | 9.71 | 8.71 | 0.492 | 278 |
| **MimirDraft**, tham chiếu cố định, thêm 4 nguồn nhiễu | 54.24 | 23.35 | 9.72 | 8.696 | 0.492 | 277 |
| **MimirDraft**, tham chiếu thay đổi (thêm ngoài kịch bản) | 54.32 | 23.41 | 9.69 | 8.723 | 0.492 | 275 |
| **MimirDraft**, tham chiếu thay đổi, thêm 4 nguồn nhiễu (thêm ngoài kịch bản) | 54.29 | 23.42 | 9.7 | 8.725 | 0.494 | 275 |
| Tinh chỉnh tay, cùng luật với MimirDraft | 54.53 | 23.39 | 9.7 | 8.717 | 0.493 | 278 |
| Tinh chỉnh tay, cùng luật, thêm 4 nguồn nhiễu | 47.31 | 28.38 | 10.39 | 8.264 | 0.529 | 273 |
| Tinh chỉnh tay, luật chi phí đo | 55.23 | 23.75 | 9.43 | 9.032 | 0.49 | 275 |
| Learned weights + điểm cố định, luật chi phí đo | 55.8 | 23.22 | 9.38 | 9.059 | 0.489 | 276 |
| Learned weights + điểm cố định, cùng luật với MimirDraft | 55.09 | 22.79 | 9.65 | 8.698 | 0.49 | 281 |

Trung vị và phân vị 95%:

| Cấu hình | ms mỗi token, theo câu | phát lại, ms/vòng | target chờ, ms/vòng |
|---|---|---|---|
| Target một mình | 62.749; 63.76 | – | – |
| Token Recycling | 34.349; 39.075 | – | – |
| SuffixDecoding + cùng kho | 33.133; 41.316 | – | – |
| **MimirDraft**, tham chiếu cố định | 18.34; 25.019 | 1.898; 4.808 | 0.007; 0.014 |
| **MimirDraft**, tham chiếu cố định, thêm 4 nguồn nhiễu | 18.252; 24.97 | 8.56; 20.888 | 0.007; 0.014 |
| **MimirDraft**, tham chiếu thay đổi (thêm ngoài kịch bản) | 18.167; 24.897 | 1.89; 4.832 | 0.007; 0.014 |
| **MimirDraft**, tham chiếu thay đổi, thêm 4 nguồn nhiễu (thêm ngoài kịch bản) | 18.286; 24.994 | 8.548; 20.542 | 0.007; 0.014 |
| Tinh chỉnh tay, cùng luật với MimirDraft | 18.26; 24.862 | 0.0; 0.0 | 0.001; 0.002 |
| Tinh chỉnh tay, cùng luật, thêm 4 nguồn nhiễu | 21.077; 27.149 | 0.0; 0.0 | 0.001; 0.002 |
| Tinh chỉnh tay, luật chi phí đo | 17.986; 24.795 | – | – |
| Learned weights + điểm cố định, luật chi phí đo | 17.649; 24.929 | – | – |
| Learned weights + điểm cố định, cùng luật với MimirDraft | 17.919; 25.151 | 0.0; 0.0 | 0.001; 0.002 |

Tỉ số tốc độ, CI 95%:

| A nhanh hơn B | all | math500 | mbpp | gsm8k | humaneval |
|---|---|---|---|---|---|
| select / target_ar | 3,417 [3,344; 3,492] | 3,398 [3,262; 3,545] | 3,373 [3,237; 3,521] | 3,256 [3,142; 3,372] | 3,797 [3,582; 4,032] |
| select / suffix_decoding+mem_all | 1,740 [1,719; 1,761] | 1,883 [1,835; 1,931] | 1,617 [1,582; 1,651] | 1,871 [1,829; 1,913] | 1,574 [1,520; 1,627] |
| select / token_recycling | 1,879 [1,844; 1,916] | 1,811 [1,750; 1,877] | 1,929 [1,857; 2,006] | 1,729 [1,679; 1,780] | 2,113 [2,007; 2,225] |
| moving / target_ar | 3,418 [3,346; 3,493] | 3,394 [3,257; 3,539] | 3,383 [3,248; 3,531] | 3,254 [3,141; 3,368] | 3,797 [3,582; 4,032] |
| moving / suffix_decoding+mem_all | 1,741 [1,720; 1,761] | 1,880 [1,833; 1,927] | 1,621 [1,587; 1,656] | 1,869 [1,829; 1,910] | 1,574 [1,519; 1,628] |
| moving / token_recycling | 1,879 [1,845; 1,917] | 1,809 [1,749; 1,874] | 1,935 [1,863; 2,011] | 1,728 [1,679; 1,779] | 2,113 [2,007; 2,226] |
| tuned / target_ar | 3,432 [3,360; 3,507] | 3,419 [3,284; 3,565] | 3,388 [3,251; 3,537] | 3,269 [3,156; 3,383] | 3,807 [3,594; 4,040] |
| tuned / suffix_decoding+mem_all | 1,748 [1,727; 1,768] | 1,895 [1,847; 1,941] | 1,624 [1,589; 1,659] | 1,878 [1,837; 1,920] | 1,578 [1,522; 1,633] |
| tuned / token_recycling | 1,887 [1,852; 1,924] | 1,822 [1,762; 1,887] | 1,938 [1,865; 2,015] | 1,736 [1,687; 1,787] | 2,118 [2,014; 2,229] |
| learned / target_ar | 3,467 [3,392; 3,545] | 3,454 [3,312; 3,603] | 3,430 [3,290; 3,584] | 3,283 [3,166; 3,404] | 3,861 [3,639; 4,106] |
| learned / suffix_decoding+mem_all | 1,766 [1,744; 1,786] | 1,914 [1,864; 1,963] | 1,644 [1,609; 1,679] | 1,886 [1,843; 1,929] | 1,600 [1,546; 1,655] |
| learned / token_recycling | 1,906 [1,870; 1,944] | 1,841 [1,779; 1,908] | 1,962 [1,887; 2,043] | 1,744 [1,692; 1,798] | 2,148 [2,041; 2,263] |
| select / tuned | 0,996 [0,993; 0,998] | 0,994 [0,990; 0,998] | 0,996 [0,992; 0,999] | 0,996 [0,991; 1,001] | 0,997 [0,993; 1,002] |
| moving / tuned | 0,996 [0,994; 0,998] | 0,993 [0,988; 0,997] | 0,999 [0,995; 1,002] | 0,995 [0,991; 1,000] | 0,998 [0,991; 1,006] |
| select / learned | 0,986 [0,981; 0,990] | 0,984 [0,974; 0,994] | 0,983 [0,976; 0,991] | 0,992 [0,982; 1,002] | 0,984 [0,976; 0,991] |
| moving / learned | 0,986 [0,982; 0,991] | 0,983 [0,972; 0,993] | 0,986 [0,979; 0,993] | 0,991 [0,982; 1,001] | 0,984 [0,974; 0,994] |
| moving / select | 1,000 [0,998; 1,003] | 0,999 [0,995; 1,002] | 1,003 [0,998; 1,008] | 0,999 [0,995; 1,004] | 1,000 [0,994; 1,009] |
| select_noisy / tuned_noisy | 1,147 [1,138; 1,155] | 1,157 [1,138; 1,177] | 1,160 [1,145; 1,177] | 1,126 [1,112; 1,141] | 1,131 [1,113; 1,151] |
| moving_noisy / tuned_noisy | 1,148 [1,139; 1,157] | 1,156 [1,136; 1,178] | 1,163 [1,148; 1,181] | 1,126 [1,112; 1,141] | 1,133 [1,116; 1,151] |
| select_noisy / select | 0,999 [0,996; 1,002] | 1,000 [0,996; 1,003] | 1,000 [0,994; 1,005] | 0,999 [0,994; 1,004] | 0,997 [0,992; 1,003] |
| moving_noisy / moving | 1,000 [0,997; 1,002] | 1,000 [0,996; 1,005] | 0,999 [0,996; 1,003] | 1,000 [0,995; 1,004] | 0,998 [0,990; 1,005] |
| tuned_noisy / tuned | 0,868 [0,861; 0,874] | 0,859 [0,844; 0,873] | 0,858 [0,846; 0,869] | 0,884 [0,873; 0,894] | 0,879 [0,864; 0,894] |
| moving_noisy / select_noisy | 1,001 [0,999; 1,003] | 0,999 [0,995; 1,004] | 1,003 [0,998; 1,007] | 1,000 [0,995; 1,006] | 1,001 [0,996; 1,006] |
| tuned / tuned_cost | 0,987 [0,983; 0,992] | 0,978 [0,969; 0,987] | 0,989 [0,983; 0,996] | 0,993 [0,984; 1,003] | 0,989 [0,978; 0,998] |
| learned / learned_cost | 0,987 [0,983; 0,992] | 0,994 [0,986; 1,003] | 0,985 [0,978; 0,993] | 0,984 [0,976; 0,991] | 0,986 [0,976; 0,995] |
| select / tuned_cost | 0,983 [0,979; 0,987] | 0,972 [0,963; 0,981] | 0,985 [0,978; 0,992] | 0,989 [0,981; 0,998] | 0,986 [0,976; 0,996] |
| moving / tuned_cost | 0,984 [0,979; 0,988] | 0,971 [0,962; 0,980] | 0,988 [0,981; 0,995] | 0,988 [0,980; 0,998] | 0,986 [0,978; 0,994] |
| select / learned_cost | 0,973 [0,968; 0,978] | 0,978 [0,969; 0,988] | 0,969 [0,960; 0,978] | 0,976 [0,967; 0,984] | 0,969 [0,958; 0,981] |
| moving / learned_cost | 0,973 [0,969; 0,978] | 0,977 [0,968; 0,987] | 0,972 [0,963; 0,980] | 0,975 [0,966; 0,984] | 0,969 [0,956; 0,982] |
| learned / tuned | 1,010 [1,006; 1,015] | 1,010 [1,000; 1,021] | 1,012 [1,005; 1,020] | 1,004 [0,993; 1,015] | 1,014 [1,006; 1,022] |

| Cùng tham chiếu | vòng có bản nháp giống hệt | lượt target mỗi token (%) |
|---|---|---|
| select / tuned | 6831/6929 (98.59%) | 0,07 [-0,08; 0,24] |
| select_noisy / tuned | 6606/6812 (96.98%) | 0,18 [-0,05; 0,42] |

| Selection | chính sách tốt nhất | hơn tốt nhất (%) | cận (%) | rút nhiều nhất | phát lại, chờ (ms/vòng) |
|---|---|---|---|---|---|
| **MimirDraft**, tham chiếu cố định | tuned:hsrd | 0.087 | 0.576 | tuned:hsrd (0.9574) | 2.235, 0.0085 |
| **MimirDraft**, tham chiếu cố định, thêm 4 nguồn nhiễu | tuned:hsrd | -0.035 | 1.24 | tuned:hsrd (0.9076) | 9.962, 0.0086 |
| **MimirDraft**, tham chiếu thay đổi (thêm ngoài kịch bản) | tuned:hsrd | 0.081 | 0.577 | tuned:hsrd (0.9519) | 2.235, 0.0085 |
| **MimirDraft**, tham chiếu thay đổi, thêm 4 nguồn nhiễu (thêm ngoài kịch bản) | tuned:hsrd | 0.11 | 1.239 | tuned:hsrd (0.9053) | 9.87, 0.0086 |

| Tham chiếu | số lần đổi | lần đổi cuối (vòng) | số vòng mỗi chính sách làm tham chiếu | khác với dãy tính lại từ V |
|---|---|---|---|---|
| **MimirDraft**, tham chiếu cố định | 0 | 0 | tuned:hsrd 7141 | 0 |
| **MimirDraft**, tham chiếu cố định, thêm 4 nguồn nhiễu | 0 | 0 | tuned:hsrd 7151 | 0 |
| **MimirDraft**, tham chiếu thay đổi (thêm ngoài kịch bản) | 1 | 2 | fixed:hsrd 2; tuned:hsrd 7132 | 0 |
| **MimirDraft**, tham chiếu thay đổi, thêm 4 nguồn nhiễu (thêm ngoài kịch bản) | 2 | 4 | fixed:hsrdn 2; tuned:hsrdn 2; tuned:hsrd 7136 | 0 |

| Selection | số lượt kỳ vọng | chính sách tốt nhất | cận trên của định lý |
|---|---|---|---|
| **MimirDraft**, tham chiếu cố định | 17215.7 | 17199.0 | 17298.0 |
| **MimirDraft**, tham chiếu cố định, thêm 4 nguồn nhiễu | 17223.1 | 17194.0 | 17407.2 |
| **MimirDraft**, tham chiếu thay đổi (thêm ngoài kịch bản) | 17233.2 | 17216.0 | 17315.3 |
| **MimirDraft**, tham chiếu thay đổi, thêm 4 nguồn nhiễu (thêm ngoài kịch bản) | 17248.2 | 17219.0 | 17432.3 |

| Nút thêm ở target | nút mỗi vòng | token nhận từ các nút đó, trên 100 token |
|---|---|---|
| **MimirDraft**, tham chiếu cố định | 31.93 | 22.54 |
| **MimirDraft**, tham chiếu cố định, thêm 4 nguồn nhiễu | 31.93 | 22.59 |
| **MimirDraft**, tham chiếu thay đổi (thêm ngoài kịch bản) | 31.92 | 22.53 |
| **MimirDraft**, tham chiếu thay đổi, thêm 4 nguồn nhiễu (thêm ngoài kịch bản) | 31.93 | 22.51 |
| Tinh chỉnh tay, cùng luật với MimirDraft | 31.92 | 22.49 |
| Tinh chỉnh tay, cùng luật, thêm 4 nguồn nhiễu | 31.93 | 19.26 |
| Tinh chỉnh tay, luật chi phí đo | 31.95 | 23.09 |
| Learned weights + điểm cố định, luật chi phí đo | 31.93 | 23.74 |
| Learned weights + điểm cố định, cùng luật với MimirDraft | 31.93 | 23.31 |

Tỉ số tốc độ, trung bình ± độ lệch chuẩn bootstrap: select / target_ar 3.4176 ± 0.0383; select / suffix_decoding+mem_all 1.7402 ± 0.0105; select / token_recycling 1.8790 ± 0.0184; moving / target_ar 3.4192 ± 0.0381; moving / suffix_decoding+mem_all 1.7410 ± 0.0104; moving / token_recycling 1.8799 ± 0.0184; tuned / target_ar 3.4329 ± 0.0382; tuned / suffix_decoding+mem_all 1.7480 ± 0.0105; tuned / token_recycling 1.8874 ± 0.0184; learned / target_ar 3.4677 ± 0.0395; learned / suffix_decoding+mem_all 1.7657 ± 0.0108; learned / token_recycling 1.9066 ± 0.0191; select / tuned 0.9956 ± 0.0011; moving / tuned 0.9960 ± 0.0012; select / learned 0.9856 ± 0.0024; moving / learned 0.9860 ± 0.0023; moving / select 1.0005 ± 0.0013; select_noisy / tuned_noisy 1.1466 ± 0.0044; moving_noisy / tuned_noisy 1.1477 ± 0.0045; select_noisy / select 0.9991 ± 0.0013; moving_noisy / moving 0.9995 ± 0.0012; tuned_noisy / tuned 0.8675 ± 0.0033; moving_noisy / select_noisy 1.0009 ± 0.0012; tuned / tuned_cost 0.9874 ± 0.0022; learned / learned_cost 0.9872 ± 0.0021; select / tuned_cost 0.9830 ± 0.0021; moving / tuned_cost 0.9835 ± 0.0021; select / learned_cost 0.9730 ± 0.0024; moving / learned_cost 0.9734 ± 0.0024; learned / tuned 1.0101 ± 0.0024.

| Câu trả lời đúng (output tối đa 256 token) | đúng | chạm giới hạn |
|---|---|---|
| Learned weights + điểm cố định, cùng luật với MimirDraft | 116/300 | 236 |
| Learned weights + điểm cố định, luật chi phí đo | 116/300 | 236 |
| **MimirDraft**, tham chiếu thay đổi (thêm ngoài kịch bản) | 116/300 | 236 |
| **MimirDraft**, tham chiếu thay đổi, thêm 4 nguồn nhiễu (thêm ngoài kịch bản) | 116/300 | 236 |
| **MimirDraft**, tham chiếu cố định | 116/300 | 236 |
| **MimirDraft**, tham chiếu cố định, thêm 4 nguồn nhiễu | 116/300 | 236 |
| SuffixDecoding + cùng kho | 117/300 | 235 |
| Target một mình | 115/300 | 235 |
| Token Recycling | 116/300 | 236 |
| Tinh chỉnh tay, cùng luật với MimirDraft | 116/300 | 236 |
| Tinh chỉnh tay, luật chi phí đo | 116/300 | 236 |
| Tinh chỉnh tay, cùng luật, thêm 4 nguồn nhiễu | 116/300 | 233 |

Dựng cây ở target, ms mỗi vòng (đã tính vào thời gian): {'select': 0.92, 'select_noisy': 0.93, 'moving': 0.913, 'moving_noisy': 0.92, 'tuned': 0.915, 'tuned_noisy': 2.124, 'tuned_cost': 0.908, 'learned_cost': 1.278, 'learned': 1.262}.

Lệch output so với target: 264 chỗ, chênh logit lớn nhất 0.0312. Lệch bản nháp: chênh logit lớn nhất 0.0156.

| Dự đoán | Kết quả |
|---|---|
| P327 | đứng |
| P328 | đứng |
| P329 | đứng |
| P330 | đứng |
| P331 | hỏng |
| P332 | đứng |
| P333 | đứng |
| P334 | đứng |
| P335 | đứng |

# Kịch bản 13, gói C: bảng chính, Llama, 200 câu toán

Mọi dự đoán đều đứng.

200/200 câu, W = 64.

| Hằng số | ms mỗi lượt drafter | ms mỗi lượt target | token mỗi giây | một lượt đáng giá (token) |
|---|---|---|---|---|
| scored_noisy | 25.68 | 84.8 | 54.44 | 1.40 |

| Cấu hình | token/giây | lượt drafter /100 | lượt target /100 | token mỗi bản nháp | tỉ trọng drafter | khớp target |
|---|---|---|---|---|---|---|
| Target một mình | 15.04 | – | 100.0 | – | – | 200 |
| Token Recycling | 29.42 | – | 32.75 | – | – | 178 |
| SuffixDecoding + cùng kho | 25.77 | – | 52.43 | – | – | 175 |
| **MimirDraft**, tham chiếu cố định | 54.61 | 30.08 | 10.73 | 9.379 | 0.422 | 177 |
| **MimirDraft**, tham chiếu cố định, thêm 4 nguồn nhiễu | 54.37 | 30.19 | 10.74 | 9.374 | 0.424 | 173 |
| **MimirDraft**, tham chiếu thay đổi (thêm ngoài kịch bản) | 54.39 | 30.08 | 10.73 | 9.37 | 0.423 | 178 |
| **MimirDraft**, tham chiếu thay đổi, thêm 4 nguồn nhiễu (thêm ngoài kịch bản) | 54.39 | 30.1 | 10.75 | 9.358 | 0.423 | 179 |
| Tinh chỉnh tay, cùng luật với MimirDraft | 54.5 | 30.07 | 10.73 | 9.369 | 0.423 | 177 |
| Tinh chỉnh tay, cùng luật, thêm 4 nguồn nhiễu | 49.86 | 34.02 | 11.25 | 8.828 | 0.448 | 175 |
| Tinh chỉnh tay, luật chi phí đo | 55.36 | 30.13 | 10.41 | 9.611 | 0.425 | 179 |
| Learned weights + điểm cố định, luật chi phí đo | 55.88 | 29.59 | 10.31 | 9.74 | 0.427 | 173 |
| Learned weights + điểm cố định, cùng luật với MimirDraft | 54.71 | 29.59 | 10.73 | 9.445 | 0.422 | 178 |

Trung vị và phân vị 95%:

| Cấu hình | ms mỗi token, theo câu | phát lại, ms/vòng | target chờ, ms/vòng |
|---|---|---|---|
| Target một mình | 66.462; 66.745 | – | – |
| Token Recycling | 34.153; 38.787 | – | – |
| SuffixDecoding + cùng kho | 40.24; 46.138 | – | – |
| **MimirDraft**, tham chiếu cố định | 18.542; 23.625 | 1.982; 4.408 | 0.005; 0.007 |
| **MimirDraft**, tham chiếu cố định, thêm 4 nguồn nhiễu | 18.511; 23.606 | 8.932; 18.681 | 0.006; 0.007 |
| **MimirDraft**, tham chiếu thay đổi (thêm ngoài kịch bản) | 18.475; 23.738 | 2.037; 4.518 | 0.005; 0.007 |
| **MimirDraft**, tham chiếu thay đổi, thêm 4 nguồn nhiễu (thêm ngoài kịch bản) | 18.469; 23.91 | 8.959; 18.775 | 0.006; 0.007 |
| Tinh chỉnh tay, cùng luật với MimirDraft | 18.588; 23.535 | 0.0; 0.0 | 0.001; 0.001 |
| Tinh chỉnh tay, cùng luật, thêm 4 nguồn nhiễu | 20.148; 24.878 | 0.0; 0.0 | 0.001; 0.001 |
| Tinh chỉnh tay, luật chi phí đo | 18.226; 22.681 | – | – |
| Learned weights + điểm cố định, luật chi phí đo | 18.075; 22.903 | – | – |
| Learned weights + điểm cố định, cùng luật với MimirDraft | 18.335; 23.445 | 0.0; 0.0 | 0.001; 0.001 |

Tỉ số tốc độ, CI 95%:

| A nhanh hơn B | all | math500 | gsm8k |
|---|---|---|---|
| select / target_ar | 3,631 [3,544; 3,717] | 3,807 [3,661; 3,957] | 3,434 [3,354; 3,516] |
| select / suffix_decoding+mem_all | 2,119 [2,081; 2,157] | 2,096 [2,036; 2,159] | 2,143 [2,101; 2,187] |
| select / token_recycling | 1,856 [1,817; 1,895] | 1,931 [1,866; 2,001] | 1,771 [1,734; 1,808] |
| moving / target_ar | 3,617 [3,531; 3,702] | 3,787 [3,641; 3,936] | 3,425 [3,346; 3,507] |
| moving / suffix_decoding+mem_all | 2,110 [2,073; 2,148] | 2,086 [2,025; 2,147] | 2,137 [2,096; 2,180] |
| moving / token_recycling | 1,849 [1,810; 1,888] | 1,921 [1,856; 1,991] | 1,766 [1,729; 1,804] |
| tuned / target_ar | 3,624 [3,537; 3,710] | 3,797 [3,652; 3,946] | 3,430 [3,351; 3,511] |
| tuned / suffix_decoding+mem_all | 2,114 [2,077; 2,152] | 2,091 [2,031; 2,153] | 2,140 [2,099; 2,183] |
| tuned / token_recycling | 1,852 [1,813; 1,892] | 1,926 [1,861; 1,996] | 1,769 [1,732; 1,806] |
| learned / target_ar | 3,638 [3,553; 3,723] | 3,792 [3,651; 3,939] | 3,464 [3,385; 3,545] |
| learned / suffix_decoding+mem_all | 2,123 [2,086; 2,160] | 2,088 [2,029; 2,149] | 2,161 [2,122; 2,204] |
| learned / token_recycling | 1,859 [1,821; 1,898] | 1,924 [1,859; 1,992] | 1,786 [1,750; 1,824] |
| select / tuned | 1,002 [0,999; 1,005] | 1,003 [0,999; 1,008] | 1,001 [0,998; 1,005] |
| moving / tuned | 0,998 [0,996; 1,000] | 0,997 [0,994; 1,000] | 0,999 [0,995; 1,002] |
| select / learned | 0,998 [0,992; 1,004] | 1,004 [0,994; 1,014] | 0,991 [0,985; 0,998] |
| moving / learned | 0,994 [0,989; 1,000] | 0,999 [0,990; 1,008] | 0,989 [0,982; 0,995] |
| moving / select | 0,996 [0,993; 0,999] | 0,995 [0,990; 0,998] | 0,997 [0,994; 1,001] |
| select_noisy / tuned_noisy | 1,090 [1,081; 1,100] | 1,106 [1,090; 1,123] | 1,072 [1,063; 1,081] |
| moving_noisy / tuned_noisy | 1,091 [1,081; 1,101] | 1,105 [1,089; 1,122] | 1,074 [1,065; 1,084] |
| select_noisy / select | 0,996 [0,992; 0,999] | 0,993 [0,987; 0,999] | 0,998 [0,995; 1,002] |
| moving_noisy / moving | 1,000 [0,996; 1,003] | 0,998 [0,991; 1,002] | 1,003 [0,999; 1,007] |
| tuned_noisy / tuned | 0,915 [0,907; 0,923] | 0,900 [0,887; 0,913] | 0,932 [0,924; 0,940] |
| moving_noisy / select_noisy | 1,000 [0,998; 1,003] | 0,999 [0,995; 1,003] | 1,002 [0,998; 1,006] |
| tuned / tuned_cost | 0,984 [0,979; 0,990] | 0,989 [0,980; 0,998] | 0,980 [0,972; 0,987] |
| learned / learned_cost | 0,979 [0,972; 0,986] | 0,979 [0,968; 0,990] | 0,979 [0,971; 0,987] |
| select / tuned_cost | 0,986 [0,981; 0,992] | 0,991 [0,982; 1,001] | 0,981 [0,974; 0,988] |
| moving / tuned_cost | 0,982 [0,977; 0,988] | 0,986 [0,977; 0,995] | 0,979 [0,971; 0,986] |
| select / learned_cost | 0,977 [0,970; 0,984] | 0,983 [0,972; 0,994] | 0,971 [0,963; 0,979] |
| moving / learned_cost | 0,973 [0,967; 0,980] | 0,978 [0,967; 0,988] | 0,968 [0,960; 0,976] |
| learned / tuned | 1,004 [0,998; 1,010] | 0,999 [0,990; 1,008] | 1,010 [1,003; 1,017] |

| Cùng tham chiếu | vòng có bản nháp giống hệt | lượt target mỗi token (%) |
|---|---|---|
| select / tuned | 4036/4111 (98.18%) | -0,06 [-0,25; 0,12] |
| select_noisy / tuned | 3974/4078 (97.45%) | 0,02 [-0,26; 0,35] |

| Selection | chính sách tốt nhất | hơn tốt nhất (%) | cận (%) | rút nhiều nhất | phát lại, chờ (ms/vòng) |
|---|---|---|---|---|---|
| **MimirDraft**, tham chiếu cố định | tuned:hsrd | 0.152 | 0.712 | tuned:hsrd (0.9477) | 2.184, 0.0058 |
| **MimirDraft**, tham chiếu cố định, thêm 4 nguồn nhiễu | tuned:hsrd | 0.194 | 1.491 | tuned:hsrd (0.8837) | 9.741, 0.006 |
| **MimirDraft**, tham chiếu thay đổi (thêm ngoài kịch bản) | tuned:hsrd | 0.093 | 0.716 | tuned:hsrd (0.9508) | 2.251, 0.0058 |
| **MimirDraft**, tham chiếu thay đổi, thêm 4 nguồn nhiễu (thêm ngoài kịch bản) | tuned:hsrd | 0.186 | 1.488 | tuned:hsrd (0.9202) | 9.821, 0.0059 |

| Tham chiếu | số lần đổi | lần đổi cuối (vòng) | số vòng mỗi chính sách làm tham chiếu | khác với dãy tính lại từ V |
|---|---|---|---|---|
| **MimirDraft**, tham chiếu cố định | 0 | 0 | tuned:hsrd 4224 | 0 |
| **MimirDraft**, tham chiếu cố định, thêm 4 nguồn nhiễu | 0 | 0 | tuned:hsrd 4230 | 0 |
| **MimirDraft**, tham chiếu thay đổi (thêm ngoài kịch bản) | 1 | 27 | fixed:hsrd 27; tuned:hsrd 4199 | 0 |
| **MimirDraft**, tham chiếu thay đổi, thêm 4 nguồn nhiễu (thêm ngoài kịch bản) | 3 | 19 | fixed:hsrdn 1; mimirx:hsrdn 1; fixed:hsrd 17; tuned:hsrd 4214 | 0 |

| Selection | số lượt kỳ vọng | chính sách tốt nhất | cận trên của định lý |
|---|---|---|---|
| **MimirDraft**, tham chiếu cố định | 11839.4 | 11824.0 | 11908.2 |
| **MimirDraft**, tham chiếu cố định, thêm 4 nguồn nhiễu | 11896.5 | 11872.0 | 12049.0 |
| **MimirDraft**, tham chiếu thay đổi (thêm ngoài kịch bản) | 11847.5 | 11832.0 | 11916.7 |
| **MimirDraft**, tham chiếu thay đổi, thêm 4 nguồn nhiễu (thêm ngoài kịch bản) | 11853.0 | 11829.0 | 12005.0 |

| Nút thêm ở target | nút mỗi vòng | token nhận từ các nút đó, trên 100 token |
|---|---|---|
| **MimirDraft**, tham chiếu cố định | 31.97 | 19.61 |
| **MimirDraft**, tham chiếu cố định, thêm 4 nguồn nhiễu | 31.97 | 19.75 |
| **MimirDraft**, tham chiếu thay đổi (thêm ngoài kịch bản) | 31.98 | 19.64 |
| **MimirDraft**, tham chiếu thay đổi, thêm 4 nguồn nhiễu (thêm ngoài kịch bản) | 31.98 | 19.69 |
| Tinh chỉnh tay, cùng luật với MimirDraft | 31.98 | 19.7 |
| Tinh chỉnh tay, cùng luật, thêm 4 nguồn nhiễu | 31.97 | 17.93 |
| Tinh chỉnh tay, luật chi phí đo | 31.97 | 21.69 |
| Learned weights + điểm cố định, luật chi phí đo | 31.96 | 21.71 |
| Learned weights + điểm cố định, cùng luật với MimirDraft | 31.97 | 19.97 |

Tỉ số tốc độ, trung bình ± độ lệch chuẩn bootstrap: select / target_ar 3.6310 ± 0.0438; select / suffix_decoding+mem_all 2.1187 ± 0.0195; select / token_recycling 1.8559 ± 0.0199; moving / target_ar 3.6163 ± 0.0432; moving / suffix_decoding+mem_all 2.1101 ± 0.0194; moving / token_recycling 1.8484 ± 0.0198; tuned / target_ar 3.6236 ± 0.0433; tuned / suffix_decoding+mem_all 2.1144 ± 0.0192; tuned / token_recycling 1.8521 ± 0.0199; learned / target_ar 3.6378 ± 0.0430; learned / suffix_decoding+mem_all 2.1226 ± 0.0190; learned / token_recycling 1.8594 ± 0.0198; select / tuned 1.0020 ± 0.0015; moving / tuned 0.9980 ± 0.0012; select / learned 0.9981 ± 0.0031; moving / learned 0.9941 ± 0.0028; moving / select 0.9960 ± 0.0015; select_noisy / tuned_noisy 1.0903 ± 0.0050; moving_noisy / tuned_noisy 1.0908 ± 0.0049; select_noisy / select 0.9955 ± 0.0018; moving_noisy / moving 1.0001 ± 0.0018; tuned_noisy / tuned 0.9150 ± 0.0041; moving_noisy / select_noisy 1.0005 ± 0.0014; tuned / tuned_cost 0.9844 ± 0.0030; learned / learned_cost 0.9790 ± 0.0035; select / tuned_cost 0.9864 ± 0.0030; moving / tuned_cost 0.9824 ± 0.0030; select / learned_cost 0.9772 ± 0.0035; moving / learned_cost 0.9732 ± 0.0034; learned / tuned 1.0039 ± 0.0029.

Dựng cây ở target, ms mỗi vòng (đã tính vào thời gian): {'select': 0.967, 'select_noisy': 0.974, 'moving': 0.967, 'moving_noisy': 0.978, 'tuned': 0.993, 'tuned_noisy': 2.466, 'tuned_cost': 0.983, 'learned_cost': 1.466, 'learned': 1.48}.

Lệch output so với target: 258 chỗ, chênh logit lớn nhất 0.0312. Lệch bản nháp: chênh logit lớn nhất 0.0312.

| Dự đoán | Kết quả |
|---|---|
| P336 | đứng |
| P337 | đứng |
| P338 | đứng |
| P339 | đứng |
| P340 | đứng |
| P341 | đứng |
| P342 | đứng |
| P343 | đứng |
