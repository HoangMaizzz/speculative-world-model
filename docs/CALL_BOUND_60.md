# Call-bound scheduling and drafter-state memory

Run [the Kaggle cell](../kaggle/cell_call_bound_e2e_60.py) on T4 ×2 with Internet enabled.
Attach the existing dataset at `/kaggle/input/datasets/ainzkhail/e2e-60`. The launcher validates the pinned
`retrieval_alignment_data.json` before setting up the GPU environment. Either the extracted file or
the original `retrieval_alignment_kaggle_input.zip` can be used.

Both modes use the same deterministic 30 MATH-500 and 30 GSM8K prompts at offset 50, with a
maximum of 256 new tokens per prompt. The models are Qwen2.5-1.5B-Instruct (Q) and
Qwen2.5-7B-Instruct (P), both FP16 and greedy. Each arm starts with the same 16 corpus seeds and
updates its own online corpus in chronological prompt order. E2E arm order rotates across prompts
to balance execution order.

## E2E

| Arm | Change |
| --- | --- |
| `w32_backoff` | W32 + Soft Backoff tree |
| `fuse_only` | Fuse Q KV repair into the next draft packet |
| `fuse_stop` | Fused KV repair with cost-aware handoff |
| `top4_budgeted` | Q top-4 retrieval feedback and up to 8 extra P branch nodes, previous fastest arm |
| `top4_budgeted_draft8`, `top4_budgeted_draft12` | Fixed draft limits of 8 and 12, compared with the 16-token limit |
| `top4_budgeted_margin` | Online cost-aware handoff with a margin-only rejection estimate |
| `top4_budgeted_stop` | Cost-aware handoff with Q log probability, margin and top-8 entropy |
| `top4_budgeted_rlane_w32` | Add retrieval subtrees below shadow lanes within the 32-candidate Q budget |
| `top4_budgeted_rlane` | Add up to 8 retrieval descendants per shadow lane beyond the shared base budget |
| `call_bound` | Full handoff and retrieval-accelerated shadow lanes with the additional lane budget |

The rejection estimators start from fits on the earlier, disjoint W32 trace. They update on
P verdicts as the run proceeds. The warmup does not update measured-run state.

The archive `frontier_e2e_results.zip` contains the configuration, per-prompt timings and token traces.
`summary.json` gives paired E2E ratios for the complete sample and for pairs whose emitted token IDs
match exactly. It also records Q and P call counts, accepted tokens, P's extra branch tokens and
packed Q candidate nodes. The Q node cap excludes the root and any pending KV repair tokens.
Use `primary_comparison` for `call_bound` versus `top4_budgeted`, and `groups` for the ablations.
For continuation across sessions, set `RESUME` to a results ZIP from the same revision and settings.

## State replay

Set `MODE = "state-replay"` to collect `fuse_only` trajectories and one final Q hidden vector per
drafted token. The offline comparison reproduces baseline Q packet counts and tests cosine kNN and
same-token recency with 4 or 8 slots within W32. The memory stores verified continuations only
after they have been committed.

`q_states_results.zip` holds the input trace. `q_state_knn_replay.json` reports packet and node counts,
CPU lookup time, and projected speedup under the documented cost model. The estimate does not
include live GPU state retrieval, projection, synchronization, or a new P trajectory.
