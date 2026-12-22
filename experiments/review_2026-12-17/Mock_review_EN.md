# What Should a Speculative Drafter Remember?

**Independent mock review · 17 December 2026**  
Author-side assessment using the [ICML 2026 main-track reviewer rubric](https://icml.cc/Conferences/2026/ReviewerInstructions). The research plan targets ICML 2027. Scores refer to the claims as currently written in the 780-line Vietnamese report and draft abstract. Several passages describe older versions of the work. I use the C1–C3 formulation on lines 143–157 as the current submission.

## 1. Summary

The work asks which memories can reduce the cost of generating speculative proposals. A small autoregressive model Q verifies a retrieval tree and follows its own greedy path. A target model P then verifies the proposal. The design combines request history, recent rejected suffixes, prior requests and a precomputed corpus. The authors use logged drafts to evaluate alternative memory configurations, study coverage and candidate competition, and build a 32-node system with cache fusion, adaptive stopping and additional verifier branches. They report substantial reductions in Q calls and end-to-end time for greedy, single-request math and code decoding on two Tesla T4 GPUs.

## 2. Strengths and weaknesses

### Strengths

1. **A useful estimand with unusually direct validation.** How many Q evaluations would a fixed draft consume under another memory policy? This can be answered without rerunning Q for each policy. I independently implemented the W32 packet count and obtained exact factual counts on all 19,511 rounds across four Qwen placement arms. Cross-arm accuracy at fixed horizon is impressive even in FP16. This supports a useful experimental method for screening retrieval designs.
2. **The factorial experiment attributes substantial gains to both interventions.** In the Qwen experiment, changing only the static chain to a static tree speeds decoding by 1.200×. Adding online sources to the chain gives 1.278×. With online sources already present the tree still gives 1.186×. The combined gain is 1.515×. These comparisons use the same 47,862 generated tokens, with all four output sequences identical per prompt. The Llama endpoint comparison gives 1.479×. This evidence is stronger than an isolated comparison to target-only decoding.
3. **Competition has a measurable system cost.** On Qwen, inserting the specified decoys increases Q forwards from 22,640 to 28,416 and latency from 26.03 to 30.42 ms/token. Draft time accounts for 4.36 of the 4.39 additional ms/token. The result survives measurement of total wall time, and both arms emit identical sequences in 200/200 cases. This is the strongest mechanism experiment.
4. **The mixed holdout is useful.** I found no identical IDs or prompt-token sequences against the other audited evaluation suites and no exact prompt-token match in the three supplied corpus bundles. Across 150 math and 150 code prompts the complete method achieves 2.653× versus P. The additional corpus improves throughput by 1.080× on math and 1.100× on code. Exact matching cannot exclude paraphrases or related solutions.
5. **Negative results help define scope.** The tuned stopping threshold is competitive, the W64 result exceeded its predicted range, and a verifier-side branch in EAGLE-3 costs time despite winning some rounds. Reporting these outcomes improves the scientific value of the work.

### Weaknesses in order of importance

#### W1 · Critical for unrestricted C1 — the invariant does not determine the deployed trajectory

Lines 44–52, 143–155, 201–219, 309–322 and 422–446 make claims of different strength. At a fixed prefix and horizon, an exact greedy Q has a unique path under deterministic tie breaking. This does not determine the horizon actually submitted to P when the controller can stop after each Q call. Packet boundaries change with memory. The controller observes different states, can update its cost estimates differently, and can offer different branches to P. Even with exact arithmetic the sequence of verification rounds can change.

A minimal counterexample is a controller stopping after the first packet. One memory covers zero draft tokens and Q supplies the first token. A second memory covers three and Q supplies a fourth. The proposals have lengths one and four, although both are prefixes of the same path. A threshold first evaluated at packet boundaries exhibits the same problem. This example separates a statement about token identity from one about submitted lengths.

My independent placement reconstruction gives the following counts. A source without the external corpus still uses online sources and seeds. “Exact” counts prompts with an exact Q-call total, and absolute error sums absolute per-prompt differences.

| Source → destination | Replay Q | GPU Q | Exact | Absolute error |
|---|---:|---:|---:|---:|
| Fixed, add corpus | 22,636 | 22,640 | 178/200 | 68 |
| Fixed, remove corpus | 25,823 | 25,819 | 175/200 | 70 |
| Adaptive, add corpus | 17,840 | 17,447 | 22/200 | 639 |
| Adaptive, remove corpus | 20,699 | 19,860 | 14/200 | 1,001 |

For adaptive addition, predicted Q calls/token fall by 10.17% along the original trajectory, versus 11.97% on GPU. P rounds fall from 5,351 to 5,205. With removal, the replay overpredicts the destination count by 4.22%. No universal lower bound follows. With fixed length, a net error of four calls also conceals 68 absolute discrepancies.

**Revision.** Prove a fixed-prefix, fixed-horizon result. Label replay on frozen adaptive traces a conditional measurement. Report cross-arm errors separately in both directions. Restrict the abstract's 0.1 percentage-point agreement to the two specified Qwen decomposition contrasts. The fixed-horizon contribution survives this change.

#### W2 · Major — output agreement, draft agreement and mathematical correctness are conflated

Lines 153–165, 348–371, 534–542 and 628–637. The perturbation pair has 200 identical final outputs, 175 identical full draft histories and 181 matches to sequential P per arm. On the mixed holdout, base and full outputs match each other on 280/300 prompts. They match P on 274 and 273 respectively. Similar agreement rates can conceal different error sets.

The isolated Q test in `audit_results.txt` shows 2 flips in 4,800 FP16 positions and zero in FP32. Its prefixes are fixed. The small FP32 pair also agrees on 100/100. Neither test measures the full 7B/8B adaptive target path. The holdout example `mbpp:70` has a first target gap of 0.0625 at logged position 30. This exceeds the earlier nine-suite maximum of 0.03125. It could still be a small number of floating-point units at that magnitude. The gap alone cannot establish the cause or the unit count.

**Revision.** Give separate columns for identical drafts, output versus the paired arm, and output versus sequential P. For first differences, recompute identical prefixes with canonical KV, mask and positions at higher precision. Record actual logits and ranks. Include EOS, rollback, hedge and near-tie tests. For a claim of bitwise identity, measure an implemented fallback and its time. Otherwise limit the guarantee to the ideal algorithm. On the 273 matching holdout outputs alone the speedup remains 2.667×, a useful sensitivity check subject to post-selection.

#### W3 · Major — the strongest mechanistic conclusions exceed the interventions

Lines 266–307, 324–346 and 606–627. Selecting top-K documents by realized P-output 5-gram overlap is a hindsight heuristic. It need not choose the set minimizing Q calls. It ignores rejected Q paths, redundancy between documents, ranking weights and displacement of useful candidates. In contrast, the token-ranking oracle observes the desired Q token locally. Comparing 3.5% to 15–31% does not order the two true optima.

The decoy intervention identifies the cost of these inserted competitors. Raw source coverage, coverage after top-k pruning and coverage in the executed tree are different variables. A decoy can preserve the first while reducing both others. GPU calls rise by 25.51% versus the cited 21.1% replay increase. P36's interval includes the observed result, but a passed interval is weaker than precise point prediction.

**Revision.** Compare both policies on the same Q trace with matched information and node budget. On small document pools enumerate all subsets of a fixed size and evaluate actual replay calls. A scalable greedy selector can then be compared with the optimum on that subset. Supply a placebo that performs the same insertions and scoring work with negligible weight. Instrument candidates at all three coverage stages. Until then, describe ranking as a promising opportunity relative to the tested selectors.

#### W4 · Major — retrospective explanation and usable prediction require different validation

Lines 13–17, 155, 326–346 and 606–627. Full Q-path coverage uses future tokens that also determine how the tree saves calls. It can explain realized savings, but it is unavailable at dispatch. The report gives several R² ranges with distinct feature sets and targets. The precise folds, feature tables and regression outputs for the latest 0.68–0.83 claim were unavailable in the supplied results I located.

I ran a separate diagnostic on the 200 Qwen `placement` prompts. The response is the observed fractional reduction in fixed-horizon Q calls from adding the external corpus. Ordinary least squares used five folds stratified by dataset, repeated with 20 seeds. Mean out-of-fold R² was 0.095 for maximum prompt Jaccard, 0.191 for dataset alone, 0.354 for two whole-draft coverage features, 0.433 with dataset and Jaccard added, and 0.037 for the two features on the first 32 draft positions alone. Corresponding full emitted-output features give 0.304. See `coverage.py`. This different test supports the direction of the coverage result. It neither replicates nor disproves the reported magnitude. The first 32 positions may already contribute to the response.

**Revision.** Release one row per prompt and configuration, group all views of a prompt in the same fold, fit preprocessing inside each fold, and hold out stream blocks. Report domain-only, prompt-only, realized P, realized Q and early-Q variants. For prospective routing, predict only *remaining* savings after the observation window, including its cost. If the paper only claims explanation, mark the analysis retrospective throughout.

#### W5 · Major — comparator identity and system scope

Lines 48–80, 225–264, 348–369, 508–518 and 695–741. [Staged Speculative Decoding, §§3–4](https://arxiv.org/pdf/2308.04623) includes tree-structured batches and a Katz-backoff trigram built from draft-model samples. The static chain here is an informative controlled baseline. The 1.515× ratio is specific to that chain. The closer static-tree comparison gives 1.263× on Qwen and 1.283× on Llama. Llama lacks the online-chain cell, so only Qwen supports the full factorial decomposition.

[SSSD, §§3.1.4 and 4.1, Fig. 4](https://aclanthology.org/2026.acl-long.1530.pdf) analyzes source complementarity, retrieval time and hardware budgets. [Hierarchy Drafting](https://aclanthology.org/2025.naacl-findings.216.pdf) already organizes sources by temporal locality. [Ouroboros](https://arxiv.org/abs/2402.13720) accelerates phrase-level drafting. [Hierarchical Speculative Decoding](https://arxiv.org/abs/2510.19705) analyzes latency across stages. The contribution worth defending is controlled attribution in units of inner Q evaluations and its empirical validation. Claims that related work reports only speed, or that the invariant itself is unprecedented, are too broad.

In the EAGLE comparison the normalized ratio is 1.273×, versus a raw latency ratio of 1.304× across implementations. The normalized ratio is 1.458× on MATH-500 and 1.063× on GSM8K. The default head uses 60 nodes, depth 7 and top-k 10. EAGLE logs count more than 256 tokens on 72/200 requests, its naive reference on 71/200. Charging the same times but counting only tokens through the first EOS or token 256 yields 1.280× normalized. The direction survives this accounting change. This is a sensitivity calculation, not a fresh timed run.

**Revision.** Name the baseline by construction, tune tree budgets on development prompts and standardize termination and timing boundaries. Report both ratios and per-domain results. A single optimized runtime with matched target placement, retrieval overhead, batch 1 and one larger batch is more informative than more eager-only baselines. A different GPU alone cannot separate hardware from runtime effects.

#### W6 · Major for small differences — sequential dependence and robustness

Online stores and cost estimates depend on earlier prompts. Paired prompt bootstrap intervals condition on one realized stream. Resampling finished rows does not reconstruct other histories. Williams ordering helps within-prompt timing balance, but does not vary request history. In `eagle_ref`, the target runs first on 67/100 MATH prompts and never first on GSM8K. Domain differences could include order effects. The earlier W64 result is also exposed to predecessor bias as the authors acknowledge.

The long suite reuses 100/100 prompts from Qwen Main. It tests the cap, not independent generalization. On holdout, 235/300 full outputs reach 256 tokens. Consequently, the strongest result measures capped generation rather than time to finish a solution. A two-cluster split has roughly half the active documents, but both indexes may remain resident.

**Revision.** Replicate a small set of decisive arms across independently reset permutations, balance execution order within domains, and publish per-stream scatter. Include index build time, host RAM, per-device peak memory, prefill and decode. Treat sub-2% differences cautiously. The mixed-stream cluster result supports similar aggregate performance on that workload. It cannot establish a universal self-routing property.

#### W7 · Minor individually, consequential together — version and metric control

Lines 12–20, 82–122, 143–157, 195–219, 491–532 and 690–755 mix snapshots. The abstract reports 38/42, other sections 22/25 and the latest [prediction ledger](https://github.com/HoangMaizzz/speculative-world-model/blob/claude/memory-scaling/docs/MEMORY_E2E_PREDICTIONS.vi.md) reports 42/47. P54 passes by the interval-overlap rule despite a point estimate of 0.9795. These correlated, differently scoped tests do not constitute 47 independent validations of replay. The ledger is evidence of documented criteria. I did not establish the timestamp ordering of every run and registration.

In the common latency convention, corpus speedup for Ouroboros is 38.496/38.698 = 0.995×. The report's 1.005× uses the reciprocal. Cluster speedup over the full bank is 24.151/24.087 = 1.003×. The reported 0.997× is its latency ratio. Both conclusions of approximate parity survive. In `eagle_ref`, 66.65/20.25 gives about 3.29×, and the base speedup is about 3.12×. Distinguish total-token ratios from means of individual ratios.

**Revision.** Generate every table from one versioned manifest, explicitly define numerator and denominator, and report Q cache-fill calls separately. Use “no drafter fine-tuning” with an online hazard estimator. Distinguish the optional learned ranker from the deployed policy. Replace claims of a near-optimal stopping theorem with the empirical comparison unless assumptions and proof are supplied.

## 3. Soundness — 2/4 · Fair

The packet reconstruction, factorial experiment and large speed effects are credible. W1 affects the main measurement claim. W2–W4 affect correctness wording, identification and interpretation. The fixed-horizon insight is sound under the conditions given below. I found no evidence that the implementation deliberately bypasses target verification.

## 4. Presentation — 2/4 · Fair

The question is clear and many experiments are described precisely. W1, W5 and W7 leave a reader uncertain about the measured object, the exact baseline, and the current system. The plans and placeholder figures make a final assessment of the paper layout premature.

## 5. Significance — 3/4 · Good

A validated offline tool for reducing the number of GPU evaluations needed to study retrieval policies would be useful. The gains on two model families and the mixed holdout are practically interesting. W5–W6 limit their interpretation for serving and uncapped tasks.

## 6. Originality — 3/4 · Good

The components have substantial precedent. The combination of trace-conditioned Q-call accounting, explicit source attribution and intervention tests offers a distinct empirical question. The document-selection and ranking comparison needs a stronger design to realize its full value.

## 7. Key questions for the authors

1. **What exactly remains invariant when packet boundaries change?** A proof with fixed horizons and a separate adaptive analysis would resolve the main objection. Continued claims about arbitrary controllers would leave C1 unsupported.
2. **Can the same replay objective be used for document selection and ranking?** An equal-information experiment with a persistent gap would materially strengthen C2. A smaller gap would still support a useful policy comparison.
3. **What do the 27 holdout mismatches look like under matched-prefix recomputation?** Evidence that all first differences are explained by measured rounding would increase confidence. Material deviations at well-separated logits would require debugging before a correctness claim.
4. **Can the reported regression be regenerated with prompt-grouped folds and released features?** A stable advantage over domain and prefix controls would strengthen the explanatory result. A drop would narrow the scope to the original combinations of prompts and stores.
5. **Which speedups survive a tuned, matched comparison and changes in stream order?** Replication of the Q-call reductions would support the mechanism even if wall-clock gains shrink. A collapse of both would change the significance assessment.

## 8. Limitations

Partially adequate. The report addresses hardware, numerical precision, several failed predictions and weak incremental gains. It should discuss dependence on previous requests, availability of future Q tokens, cap censoring, memory footprint and the cost of generating the warm corpus. For reuse across users, document authorization, isolation, retention, deletion and potential timing leakage. Separate public benchmark simulation from deployment on private requests.

## 9. Overall recommendation — 3/6 · Weak Reject

The positive evidence warrants serious consideration. A useful fixed-path measurement tool and a replicated system effect survive independent checks. The central obstacle is a mismatch between the claims and the quantities identified by the experiments. Unconditional replay, unrestricted output identity and a general document-selection ceiling cannot be inferred from the current evidence. A narrower paper with a proof, reproducible mechanism analysis and calibrated comparisons could cross the acceptance threshold without a new architecture.

## 10. Confidence — 4/5

I read the complete report, inspected the cited policy, replay code and prediction ledger, checked relevant prior work, recomputed paired results and reproduced the placement packet counts independently. I did not rerun neural inference, validate the complete mask/KV implementation, verify an unavailable stopping proof, or reproduce the original per-source Shapley and latest regression pipelines. This review does not certify exhaustive novelty.

## 11. Ethical concerns

**Ethics flag — No.** The reviewed materials do not establish a violation. Cross-request storage and timing are prospective deployment risks. Any public release should document benchmark and corpus provenance and omit private request contents.

## 12. Final justification (post-rebuttal)

Not applicable — initial review.

---

## Author-side diagnostics

### Three acceptance risks

1. A reviewer can refute the broad invariant with a one-packet controller.
2. The most distinctive empirical claims depend on an asymmetric oracle comparison and a regression that is hard to reconstruct.
3. A proxy baseline, capped generations and a single eager execution regime invite an interpretation as an implementation-specific speed comparison.

### A proposition that the current approach can support

Let g be the deterministic greedy sequence of Q from a fixed committed prefix, truncated at horizon H or EOS. Assume that each packed row produces the same next-token decision as sequential Q on that path, that only ancestors are visible, that positions and committed KV agree, and that the tree contains every prefix of every candidate. The packet consumes its longest matching path of length L and emits the next greedy token when the horizon and EOS allow. The advance is min(remaining, L+1), with EOS terminating generation. A matching path contains only tokens of g. The extra token follows from the same prefix. Induction on packets thus yields g for every candidate policy. The count can be computed without Q if all inputs to building each tree and updating its state can be reconstructed along this trace.

This last condition excludes unlogged off-path logits, counterfactual timings or hidden policy states. To extend the statement across P rounds, also fix or reconstruct round boundaries, branch selection, verification, updates and stream order. A separate induction on P establishes ideal greedy output preservation if each committed token is checked against P at exactly its committed prefix, including fallback and hedge paths. FP32 agreement is a test of implementation behavior.

### Priority and minimum change

**P0.** Rewrite C1, publish packet pseudocode and the cross-arm table, separate numerical audits, and replace the claimed document ceiling with a comparison to a named heuristic. Release regression folds and per-prompt outcomes. These are the minimum revisions likely to move my recommendation if they reproduce the main findings.

**P1.** Run a matched document-versus-token experiment, zero-weight decoy control and source removals on newly ordered streams. Include the missing Llama online-chain cell if claiming a replicated factorial design. Give the simple Q-only tree and full system distinct names.

**P2.** Test a tuned baseline on an optimized runtime, with retrieval overhead and index costs. Measure longer generation through EOS on a subset. If capacity is limited, prioritize one informative regime change over a broad sweep of small variants.

**Human verification.** Have a second researcher check the packed mask, rollback, EOS, branch and cache semantics, verify the prediction record against run timestamps, and reproduce the original regression and source attribution from a clean environment. Explicitly check code benchmark provenance and near-duplicate prompts in the new holdout.

### Suggested title

*What Should a Speculative Drafter Remember? Measuring Retrieval Savings on Fixed Greedy Paths*

### Suggested abstract

Retrieval can accelerate an autoregressive drafter by reducing the number of forward passes needed to produce a greedy proposal. We study this effect by replaying retrieval policies along logged draft paths. Under exact greedy verification and a fixed horizon, the path is independent of the retrieved candidates. On 200 Qwen math prompts, replay from a trace without a preloaded corpus predicts 22,636 drafter calls with the corpus, compared with 22,640 measured on GPU. Adaptive stopping changes round boundaries and requires separate evaluation. In controlled experiments, a multi-source tree improves throughput over a static retrieval chain by 1.52× on Qwen and 1.48× on Llama. Injecting competing candidates increases latency by 16.9% on Qwen without changing the paired final outputs. On 300 held-out math and code prompts, the full system achieves 2.65× target-only throughput at batch one on two T4 GPUs, including a 1.09× gain from the external corpus. We report finite-precision agreement separately from the ideal greedy guarantee.
