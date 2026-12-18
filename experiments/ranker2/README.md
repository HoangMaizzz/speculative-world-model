# P81: a new tree ranker on CPU before any GPU run (18/12/2026)

Replay of Q packets on the archived Q drafts (same harness as `experiments/redo_p69_p71/redo_lib6.py`; production Qwen
math reproduces 22,636 Q calls, the bucket ranker 21,796). Dev = prompts 0-99, held-out = 100-199; learning online from
prompt 0. Pre-registration, gate and scoring: `docs/MEMORY_E2E_PREDICTIONS.vi.md`, section P81.

- `ranker_lib.py` — variants: production, bucket ranker, a Q-draft memory source (index of every token Q drafted in earlier
  rounds, kept across prompts, own source-kind bit in the bucket cells), token-identity cells, smoothing.
- `ranker2_dev1.json`, `ranker2_dev2.json`, `ranker2_dev3.json` — per-prompt Q calls of every run (`per_prompt`, `dev`, `held`).

Chosen on dev: bucket ranker + Q-draft source at prior 0.25. Held-out vs production: Qwen math −6.24%, Llama math −4.88%,
Qwen code −6.78% (bucket alone −4.49 / −3.43 / −4.10%); 0.82-0.96 ms per Q call in Python. Gate (≥ 7% in all three,
≥ 3 points over bucket) not met: no GPU run.
