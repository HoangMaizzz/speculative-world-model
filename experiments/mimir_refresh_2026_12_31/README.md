# When the useful source changes, and what full feedback is worth (CPU, 31/12/2026 – 1/1/2027)

Exploratory: written after sessions 12–17 were seen, no registered prediction, no GPU time. It answers two questions.

1. **Does it pay to choose again when the store leaves, comes back in another place and returns?** Five policies are priced on the drafts of arm N1 of session 17 (reference `tuned:hrd`). The drafts do not depend on the drawn policy, so one run prices them all. The replay of the reference gives the logged calls in 8,427 of 8,427 rounds.
2. **What are the calls of the policies that were not run worth?** The selector with every V_k against a bandit that sees only the calls of the policy it chose (EXP3). The setting of the bandit is the best of 30 on the very data it is scored on, which favours it.

```
PYTHONPATH=scripts:src python experiments/mimir_refresh_2026_12_31/refresh.py replay    # 22 minutes on one core -> calls.npz
PYTHONPATH=scripts:src python experiments/mimir_refresh_2026_12_31/refresh.py score     # 5 minutes -> scores.json, scores.csv
```

| Calls saved, %, 128 tokens, refresh schedule (28 streams) | small, other text | small, noise | small, same kind | full store, other text | full store, noise |
| --- | --- | --- | --- | --- | --- |
| Algorithm 1 over the bandit | 3.45 | 3.79 | 3.05 | 4.33 | 5.46 |
| Algorithm 1 over choosing once after 10 requests | 0.26 | 1.63 | −0.10 | 3.61 | 7.36 |
| Algorithm 1 over the learned policy alone | −0.83 | −0.84 | −0.93 | −0.63 | −1.18 |
| Fixed Share over the learned policy alone | −0.50 | −0.47 | −0.48 | −0.32 | −0.50 |
| Oracle with 3 changes over the best fixed policy | 0.41 | 0.54 | 0.41 | 0.67 | 1.12 |
| Oracle in every round over the best fixed policy | 2.68 | 2.95 | 2.95 | 3.25 | 4.44 |

On the logged calls of nine arms of sessions 12, 14, 16 and 17, Algorithm 1 needs 1.7 to 3.1% fewer calls than the bandit. Follow-the-leader and the pair (reference, learned) need 0.03 to 0.31% fewer than Algorithm 1; both also use every V_k.

Limits: math and code prompts, a store of model outputs; the 28 streams are four orders of the same 300 prompts (`disjoint` in the files: mean and 95% t interval over the 7 streams that share no prompt); the policies share one memory and one reference, so the numbers are calls, not time.
