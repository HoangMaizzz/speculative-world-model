# Canonical numbers for the paper (single source, 17/12/2026)

Answers W7 of the 17/12 mock review. Every number in the paper, abstract and report comes from this table. When a
run is redone, update the row here first.

## Conventions

- Speed ratio = (ms per output token of the baseline) / (ms per output token of the arm), from totals over prompts.
- 95% intervals: paired bootstrap over prompts (4,000 resamples).
- "Q calls" = drafter forwards.
- Three agreement columns, never merged: **same drafts** (two arms produce identical drafts round by round), **same
  output** (two arms produce identical outputs), **matches P** (output equals sequential greedy P).
- No "Theorem 1" and no "Proposition 2" (old names). The packet results of 23/12 are G0-G3 in `docs/PACKET_THEORY.vi.md`. The cost-based stopping rule and the two-node hedge are design rules with
  measured effects. The closed-form τ* failed its pre-registered test (T3) and is not claimed.
- "Staged-SD-style" means our own arm `chain_store+mem_frozen`: a static retrieval chain inside the drafter over a
  frozen store. It is inspired by Staged SD, not a reimplementation of it. Paper name: **"static retrieval chain
  (Staged-SD-inspired)"**.

## Numbers

| Claim | Value | Source |
|---|---|---|
| Pre-registered predictions scored so far | 86 of 99 hold (23/12, after E3; 80 of 93 after M6); P97-P99 (GB10) pending. P94 fails (per-prompt direction 88.0% on Llama, below 90%). Withdrawn before running: P48–P49. GB10: 6 of 8 hold (P43 fails: the cost stop rule adapts to hardware; P57 fails high: R 1.40 [1.35; 1.46] above the band [1.10; 1.40]). M5 (fixed-cost stop rule, P-free replay): P87–P90 hold; replay matches the GPU session's Q and P counts on 200/200 prompts | `docs/MEMORY_E2E_PREDICTIONS.vi.md` |
| Fixed horizon: cross-arm replay error | −0.02% / +0.02% total Q calls; 178 / 175 of 200 prompts exact; self-replay 200/200 | `docs/C1_FIXED_HORIZON.md`, `experiments/c1/` |
| Adaptive stopping: conditional replay | Forward +1.1 to +2.6%; backward +4.2 to +8.2%. The two directions bracket the measured corpus saving in 5/5 trace pairs | same |
| Shorter first-round draft is a prefix of the longer one | 384/384 cases | same |
| Same drafts / same output at fixed horizon (`fuse_only` vs `+mem_all`, FP16) | 173/200 / 200/200 | `experiments/divergence/agreement_pairs.csv` |
| Same output across memory, adaptive stopping | 184–192 of 200 prompts (holdout 280/300) | same |
| Matches P, all drafting arms and baselines, 9 suites | 172–188 of 200 prompts; holdout 273–275 of 300; 512 tokens 93–94 of 100 | `experiments/divergence/agreement_arms.csv` |
| Logged FP16 margin at the first divergence | 0, 0.0156 or 0.0312 in every suite except the holdout (0.0625 at `mbpp:70`). Unique cases: 70 / 60 / 42 / 1 | `experiments/divergence/cases.json`; FP32 recompute (18/12): in all 173 unique cases P's FP32 top-2 are exactly the target's and the arm's tokens; FP32 logit gap median 0.012, max 0.053 (168/173 ≤ 0.031); FP32 prefers the target's token in 110 and the arm's in 63; `mbpp:70` gap 0.028 | `experiments/divergence/divergence_fp32.jsonl` |
| Main table, one session per setting: Qwen math (`table_qwen`) | Method 2.89× [2.84; 2.94] vs target. Method is faster than: Token Recycling 1.51×, Ouroboros 1.66×, SuffixDecoding 1.80×, static chain 1.86×, HF PLD 2.02×, HF assisted 2.14×, REST 2.79× | `experiments/round3/table_qwen_*` |
| Main table, Llama math (`table_llama`) | Method 3.29× [3.22; 3.35] vs target; 1.67× faster than Token Recycling, 1.91× than static chain, 1.92× than HF assisted, 2.12× than SuffixDecoding, 2.89× than REST | `experiments/round3/round3_tables.json` |
| Main table, Qwen code (`table_code`) | Method 2.95× [2.88; 3.02] vs target; 1.52× faster than SuffixDecoding, 1.66× than Token Recycling, 1.76× than Ouroboros, 2.11× than static chain, 2.36× than HF assisted | same |
| Store (external corpus) gain, same session | Qwen math 1.083× [1.072; 1.093], Llama 1.042× [1.033; 1.051], code 1.082× [1.070; 1.095] | same |
| Self-calibrating ranking on GPU | −2.9 to −3.4% Q calls; 1.007–1.010× speed (CI lower ≥ 1.002); cost rule within 0.26 points; +0.45–0.46 ms CPU per Q call (3 settings) | same |
| Held-out 300 prompts / 512-token outputs | 2.65× / 3.12× vs target | earlier sessions (`holdout_mixed`, `long`) |
| Tree + all sources vs static chain over a frozen store (staged session) | 1.52× (Qwen), 1.48× (Llama) | `staged`, `staged_llama` |
| Full 2×2 on Llama, one session (`grid_llama`) | Tree over chain 1.150× [1.143; 1.157] (static store), 1.131× (all sources); online sources over static store 1.297× (chain), 1.276× (tree); diagonal 1.467× [1.451; 1.484]; outputs identical across the 4 arms 200/200 | `experiments/round3/llama_grid_*` |
| Ouroboros given the same corpus | **0.995× [0.988; 1.002]** (38.50 → 38.70 ms/token); the method is 1.80× faster than Ouroboros in that session | `staged` |
| Fake candidates (decoy) on GPU | Replicated 18/12: full weight +25.5% Q calls, 1.169× slower; half weight +18.7%, 1.124×; zero-weight placebo: identical Q calls and tree nodes, 1.008× time; outputs 200/200 identical in every arm | `experiments/round3/decoy_*` |
| Leave one source out (GPU, Qwen math) | Removing request history +22.9% Q calls (full is 1.144× faster); external store +12.9% (1.083×); rejected suffixes +3.0% (1.018×); earlier requests' outputs +0.15% (1.000×). Cost rule within 1.35 points | `experiments/round3/loo_*` |
| Store gain under 3 reset request orders | −11.30 / −11.31 / −11.28% Q calls; 1.081 / 1.080 / 1.076× | `experiments/round3/order*` |
| Outputs up to 1,024 tokens | 3/100 target outputs hit the cap (median 338 tokens); method 3.04× [2.96; 3.13] vs target | `experiments/round3/eos_*` |
| Coverage explains per-prompt savings | R² 0.80–0.89 (random 10-fold), 0.81–0.88 (time-ordered). Prompt similarity ≤ 0.24. Not predictive: the first 32 tokens give R² 0.03–0.26 for the remaining saving | P71, `experiments/redo_p69_p71/` |
| Ranking vs selection, equal information | Ranking oracle −21 to −28% Q calls vs the full store; best 10 chosen documents −0.7 to −3.4%; ratio 6.4–37.9 | P69 |
| Perfect coverage at every node | −13 to −15% Q calls only; the stops move to ranking / tree budget | P70 |
| EAGLE-3 on T4 (untuned default tree) | Method speedup / EAGLE-3 speedup = 1.27× [1.23; 1.32]; MATH-500 1.46×, GSM8K 1.06× | `eagle3_results` |
| Cost stopping rule | 1.15× vs no stopping; 13–15% faster than a fixed length; a tuned static threshold reaches 1.005× [1.000; 1.009] of it; 98.6–100% of the best threshold per drafter | stopping-rule GPU runs |
| EAGLE-3 tuned tree on T4 (W5-iii), 160 held-out prompts | Best tree T16-D4-K6 (sweep on 40 prompts); tuned/default 1.030× [1.018; 1.042]; method / tuned EAGLE-3 1.223× [1.183; 1.267] (GSM8K 1.047×, MATH-500 1.377×); tuned EAGLE-3 vs naive 2.687× | `experiments/eagle_tune/eagle_tune_results.zip` |
| New ranker on CPU (P81) | Bucket + Q-draft source: −6.24 / −4.88 / −6.78% Q calls vs production on held-out prompts 100–199 (gate 7% not met; not used in the paper's method) | `experiments/ranker2/` |
| Spec-Bench, 2 groups (MT-Bench 80 dialogues × 2 turns, CNN/DM summarization 80), Qwen 1.5B→7B, T4×2, SDPA, cap 256, one session (19/12) | Full method (A11) vs AR 1.793× [1.691; 1.911] (MT), 1.722× [1.673; 1.777] (sum); vs Token Recycling 1.206× / 1.209×; vs PLD 1.468× / 1.301×; vs SuffixDecoding 1.421× / 1.337×. Prompt index on/off (A11 vs A01): −8.08% / −19.24% ms per token; GPU Q packets −13.1% / −30.0%. Off-domain (math) store, with the prompt index on: ms/token reduction 2.32% [1.55; 3.17] (MT) and −0.61% [−1.50; 0.19] (sum, A11 39.38 vs A10 39.15 ms/token; CI includes 0). A11 matches AR 207/240 (33 FP16 near-ties, no FP32 audit). AR hits the 256 cap on 103/160 MT turns. SB1–SB6 were specified in a local plan, not in this ledger: not counted as pre-registered | `experiments/specbench/` |
| Same drafts, different drafter cost (Figure 1; post hoc, prompts whose four runs match round by round) | Qwen 150/200 prompts: 89.2 -> 46.6 drafter calls per 100 tokens at 9.24 target calls in every arm; 38.86 -> 25.65 ms/token, 1.515x [1.495; 1.534]. Llama 133/200: 118.6 -> 59.9 at 11.50; 37.01 -> 25.36, 1.460x [1.437; 1.483]. All 200 prompts (same two arms): 1.515x / 1.468x | `experiments/packet_2026_12_23/` |
| Packet bounds (proved for the pure W32 tree at fixed horizon) | A packet shortened by competition costs at most 1 extra drafter call; a wider tree never needs more calls. 3,246,228 adjacent positions, 0 violations in exact arithmetic (4 from float ties) | `docs/PACKET_THEORY.vi.md` |
| Store choice screen (CPU, predicted time) | Gate not met (1 of 4 workloads): one mixed store is within 2.9 / 1.7 / 1.0 / 1.2% of the best of 10 configurations (math / code / MT / summarization). Not run on GPU | `docs/E1_STORE_SCREEN.vi.md` |
| Exact session replay with the fixed-cost stop rule, three settings (M6) | Self-replay reproduces every draft, branch and packet count on 200/200 prompts in both arms of Qwen math, Qwen code and Llama math. From target outputs only: total drafter calls within 0.79%, target calls within 0.76%, memory saving r within 0.28 points. Adaptive rule: 0/200. Fixed-cost rule costs 0.1-1.4% speed | `experiments/m6/` |
| Per-prompt direction of the memory effect from target-output replay | Code 187/200 (baseline 164), Llama 176/200 (162), Qwen math 192/200 (177, post hoc). Choosing memory per prompt saves at most 0.6% of drafter calls even with the true answer: not a use case | `experiments/m6/direction_posthoc.json` |
| Store value in rounds where it cannot help the target (post hoc, conditional replay on the drafts of `fixed2_fcost+mem_all`; hedge nodes not simulated) | Target's token missing from the candidates with and without the store: 786 / 970 / 1,002 rounds (Qwen math / code / Llama math). Drafter calls still fall 15.7% [13.8; 17.6] / 18.1% [16.1; 19.9] / 14.0% [12.1; 16.0]; counting only packets that start at or before the rejected token, 10.6% / 13.1% / 9.9%. These rounds hold 17-21% of rounds and 17-20% of the net saving. Higher than the measured session saving (7.5-10.7% per token) because drafts are held fixed | `experiments/round_value_2026_12_23/`, `scripts/round_value.py` |
| Same source inside the drafter or offered to the target (E3, registered P100-P105, 6/6 hold; Qwen 1.5B->7B, T4x2, no hedge nodes except in the method arm) | With the source already at the target, adding it inside the drafter: 1.105x [1.086; 1.125] math (store), 1.146x [1.123; 1.173] summarization (prompt index). Same with a cost-based skip-drafter baseline: 1.100x / 1.135x. Inside the drafter vs at the target: 1.083x / 1.118x. At the target alone: 1.034x / 1.073x. 73-88% of the drafter-side gain remains. Method vs skip baseline 1.102x / 1.301x, but the latter includes the hedge nodes (1.154x): not a placement effect | `experiments/e3/`, `scripts/e3_score.py`, `scripts/e3_posthoc.py` |
