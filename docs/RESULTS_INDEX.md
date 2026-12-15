# Paper results and reproduction

Run IDs use the date recorded in the local inventory, the manifest suite and
the first seven characters of the producing commit. Dates derived from file
timestamps are identification aids. Commits below refer to generation,
not to the revision of the reporter.

| Paper evidence | Run ID | Raw local file |
| --- | --- | --- |
| Table 1, Main ablations | `2026-12-12_main_63350cc` | `main_200_run_a_results.zip` |
| Table 1, related baselines | `2026-12-12_related_63350cc` | `related_200_results.zip` |
| Drafter swap | `2026-12-12_drafter_614a786` | `drafter_swap_100_new_results.zip` |
| Drafter thresholds | `2026-12-12_drafter-tau_967eb69` | `full_eval_results.zip` |
| Memory pilot, P1–P4 | `2026-12-13_memory_943e1bc` | `full_eval_results_new.zip` |
| Tables 2 and 3, Figure 5, P16–P18 | `2026-12-14_related_mem_d32d32a` | `full_eval_results_diff.zip` |
| Table 2, Figure 5, P9–P12 | `2026-12-14_memory_llama_d32d32a` | `full_eval_results_llama.zip` |
| Table 2, Figure 5, P13–P15 | `2026-12-14_memory_code_d32d32a` | `full_eval_results_diffmodel.zip` |
| Two-cluster memory, Qwen math | `2026-12-14_cluster_qwen_6ffc8ef` | `full_eval_results_qwen.zip` |
| Two-cluster memory, Llama math | `2026-12-14_cluster_llama_6ffc8ef` | `full_eval_results_llama_2.zip` |
| Two-cluster memory, Qwen code | `2026-12-14_cluster_code_6ffc8ef` | `full_eval_results_code.zip` |
| Figures 3 and 4, scaling and memory selection | Main replay with corpus from `b890b98` | `main_200_run_a_results.zip`, `memory_corpus.zip`, `output/retrieval_alignment_kaggle_input.zip` |
| P5–P8 and selection E2E follow-up | `memory_sel`, `ee97a4c` | See [recorded verdicts](MEMORY_E2E_PREDICTIONS.vi.md). Raw ZIP pending. |

## Rebuild on CPU

From a repository checkout installed with `python -m pip install -e .`, the
following example is run from the workspace where the named archives are stored.

```powershell
suffix-lab report full_eval_results_diff.zip --output results-local/related_mem
suffix-lab report full_eval_results_llama.zip --output results-local/memory_llama
suffix-lab report full_eval_results_diffmodel.zip --output results-local/memory_code
suffix-lab replay --main main_200_run_a_results.zip --seed-corpus output/retrieval_alignment_kaggle_input.zip --corpus memory_corpus.zip --output results-local/scaling
```

The saved Table 2 scores come from **reporting the measured GPU logs**. CPU
replay explains call counts and tests alternative memory configurations. The
dated replay analyses are indexed in [experiments](../experiments/replay_2026_12_14/README.md).
For the tau report, check out the producing revision under
`archive/codex/drafter-tau` and use its `scripts/full_eval_report.py`.
