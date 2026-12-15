# Drafter memory for speculative decoding

The evaluation runs a small autoregressive drafter Q and a greedy target P. The
benchmark pins models, prompts and runtime configuration in its manifest.

1. Build a retrieval tree from the current request history, the online corpus
   and up to four rejected suffixes. The W32 policy includes soft backoff to
   shorter n-gram keys. The memory experiments replace the online corpus bank
   with a pre-seeded full bank, per-request selection, or a two-cluster bank.
2. Forward Q over the packed tree. Walk the contiguous path matching Q's
   greedy tokens and keep the corresponding KV rows. The draft length and
   per-packet stop policy depend on the arm.
3. The hedge arms allocate some Q rows to alternative paths. P receives the
   main proposal and a bounded set of alternatives. P verifies using causal
   ancestor attention and commits the greedy path, with a correction or bonus
   when applicable.
4. Commit the corresponding KV rows and update the request history and corpus.
   Keep the rejected suffix only when a usable tail remains past the first error.

The implementation is in [decoding](../src/suffix_lab/decoding),
[memory](../src/suffix_lab/memory) and [evaluation](../src/suffix_lab/evaluation).
The [suite definitions](../configs/suites) specify arms and pairs in their
original order. Predictions and thresholds are in [PREDICTIONS.md](PREDICTIONS.md).

Replay re-packs the recorded draft on a fixed sequence of rounds. Changing
memory in a live run can also change packet boundaries, stop timing and the
work available to hedge branches. The replay module checks exact parity on
the unhedged Main arms and reproduces the published approximation on
related_mem. Use the original GPU logs for acceptance and wall time.
