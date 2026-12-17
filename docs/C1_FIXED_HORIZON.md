# C1: what memory can and cannot change in the drafter (paper text, 17/12/2026)

This note answers W1 of the 17/12 mock review. The claim is narrowed to what the system satisfies, proved, and
checked on every GPU trace. Numbers come from `experiments/c1/` (cross-arm replay of six trace pairs, 200 prompts each).

## Setting

- Q is the drafter, P the target. Decoding is greedy. A round starts from a committed prefix `x` and drafts at most
  `H` tokens before P verifies.
- `g(s)` is Q's greedy next token after sequence `s`, with a fixed tie-break.
- The **greedy chain** of the round is `c_1 … c_H`, with `c_j = g(x c_1 … c_{j-1})`, cut after the first EOS.
- **Memory** is any state `M` (request history, rejected suffixes, earlier outputs, an external store) from which a policy
  builds a prefix-closed tree `T(x, d, M)` of candidate continuations of the current draft `d`.
- **Packet:** one Q forward over the root (last token of `x d`) plus the nodes of `T`. It uses a tree attention mask and
  the positions each node would have in sequence.
- **Walk:** take Q's output at the root, then follow the tree for as long as the token just taken is a child of the
  current node. Stop at EOS or at the horizon.

**Lemma (packed forward).** In exact arithmetic, Q's logits at node `u` of a packet equal Q's logits on `x d u` computed
sequentially. This holds when each node attends exactly to its ancestors and to `x d`, and its position is
`|x d| + |u|`. This is the standard tree-attention identity (SpecInfer, Medusa). Our implementation is checked by
property tests (3 tests, 308 subtests, commit `0396124`) and by an FP32 audit (100/100 prompts identical).

## Proposition 1 (fixed prefix, fixed horizon)

Fix `x` and `H`, and let the round run until `H` tokens are drafted or EOS. Then for every memory `M` and every tree
policy:

1. the draft equals the greedy chain `c_1 … c_{min(H, EOS)}`;
2. the number of packets `N(M)` is a deterministic function of `(x, c, M)` and can be computed without running Q.

**Proof.** We show by induction over packets that the draft is always a prefix `c_1 … c_i` of the greedy chain.

- *Base.* The draft is empty.
- *Step.* Let the draft be `d = c_1 … c_i`. By the lemma, Q's output at the root is `g(x d) = c_{i+1}`, so every packet
  appends at least one token. Suppose the walk has appended `c_{i+1} … c_{i+k}` and the path `c_{i+1} … c_{i+k}` is a
  node of `T`. Then Q's output at that node is `g(x c_1 … c_{i+k}) = c_{i+k+1}`, again by the lemma. So every token the
  walk appends is the next token of the chain, and the invariant holds after the packet.
- *Termination.* Every packet adds at least one token, so the round ends after at most `H` packets. It ends exactly at
  the horizon or at EOS, and both are properties of `c`, not of `M`. This gives (1).
- *Count.* A packet starting at `c_1 … c_i` ends at the first `k` for which `c_{i+1} … c_{i+k+1}` is not a node of
  `T(x, c_1 … c_i, M)`, or at EOS or the horizon. The trees depend only on `x`, the current draft and `M`, so the walk
  can be replayed from `c` and `M` alone. This gives (2). ∎

**Corollary (whole decode).** Suppose the horizon schedule does not depend on memory. Then each round's draft is the
same for every memory, and so are P's verification, the next prefix, the output and the number of P calls. Online
sources (request history, rejected suffixes, earlier outputs) are functions of these tokens, so they evolve
identically. Consequently the Q-call count of any memory configuration is obtained exactly by replaying any single
arm's log under that configuration. With finite precision this holds wherever no near-tie flips an argmax.

## What adaptive stopping breaks: a one-packet counterexample

The deployed controller (`fixed2_stop`, `fuse_stop`) decides whether to hand off to P only **at packet boundaries**,
using a cost rule. Memory changes where those boundaries fall, so it changes where the round stops.

**Counterexample.** Let the hazard of continuing exceed the threshold once three tokens are drafted. Consider two
memories:

- `M₁` puts `c_1 … c_5` in the tree. One packet yields five tokens, and the first check happens after token 5. The draft
  has length at least 5.
- `M₂` has no candidates. Packets yield one token each, checks happen after tokens 1, 2 and 3, and the round stops at
  length 3.

Both drafts are prefixes of the same chain `c`. Their lengths differ, so P verifies different drafts, the next round
starts from a different prefix, and from then on the rounds differ. The final output is still P's greedy output under
both memories.

Proposition 1 therefore holds for the deployed controller only round-by-round, conditional on where each round stops.

**On the traces, the first round has the same prefix in both arms, and the measured behaviour matches this exactly:**

| Trace (200 prompts) | First-round draft length differs | Shorter draft is a prefix of the longer |
|---|---|---|
| Placement, Qwen math (`fuse_stop`) | 85 | 85/85 |
| Cluster, Llama math (`fixed2_stop`) | 89 | 89/89 |
| Cluster, Qwen code (`fixed2_stop`) | 111 | 111/111 |
| Round 3, Qwen math (`fixed2_stop`) | 99 | 99/99 |

Memory changed where the drafter stopped in 42–56% of first rounds. It never changed what the drafter wrote.

## Cross-arm replay in both directions

Every GPU log was replayed with the production W32 tree.

- **Self:** an arm's own drafts, replayed with its own store.
- **Forward:** the no-corpus arm's drafts, replayed with the corpus, to predict the corpus arm.
- **Backward:** the corpus arm's drafts, replayed without the corpus, to predict the no-corpus arm.

Errors are on total Q calls, with 95% intervals from a bootstrap over prompts. "Exact" counts prompts whose predicted
Q calls equal the measured ones.

| Trace | Stopping | Same drafts / same output | Self-replay exact | Forward: error, exact, mean abs. error | Backward: error, exact, mean abs. error | Corpus saving (Q calls per token): measured; forward; backward |
|---|---|---|---|---|---|---|
| Placement, Qwen math | fixed horizon 16 | 173 / 200 | 200/200, 200/200 | −0,02% [−0,19; +0,14], 178, 0,34 | +0,02% [−0,12; +0,17], 175, 0,35 | 12,31%; 12,33%; 12,33% |
| Placement, Qwen math | cost stop | 0 / 186 | 200/200, 200/200 | +2,25% [+1,63; +2,91], 22, 3,20 | +4,22% [+3,54; +4,88], 14, 5,00 | 11,97%; 10,17%; 15,71% |
| Cluster, Qwen math | cost stop (`fixed2`) | 0 / 189 | 145/200, 140/200 | +1,08% [+0,48; +1,68], 29, 2,64 | +4,29% [+3,73; +4,88], 17, 4,22 | 11,44%; 10,47%; 15,07% |
| Cluster, Llama math | cost stop (`fixed2`) | 1 / 184 | 153/200, 154/200 | +1,67% [+0,76; +2,64], 32, 3,44 | +5,49% [+4,38; +6,58], 16, 6,02 | 8,94%; 7,54%; 13,79% |
| Cluster, Qwen code | cost stop (`fixed2`) | 0 / 190 | 159/200, 164/200 | +2,56% [+1,89; +3,21], 28, 3,02 | +8,15% [+7,35; +8,99], 8, 7,12 | 11,42%; 9,13%; 18,07% |
| Round 3, Qwen math (same session as the main table) | cost stop (`fixed2`) | 0 / 189 | 147/200, 141/200 | +1,08% [+0,53; +1,64], 32, 2,46 | +4,42% [+3,78; +5,06], 11, 4,63 | 11,35%; 10,46%; 15,17% |

How to read it:

- **Fixed horizon.** Self-replay reproduces the GPU packet count of every prompt. Cross-arm replay is exact for 175–178
  of 200 prompts, and within 0,02% in total, in both directions. The 22–25 remaining prompts are those where FP16 drafts
  differ (173/200 identical). Outputs agree on 200/200.
- **Adaptive stopping.**
  - The two arms never have identical drafts, because the segmentation differs. Conditional replay is no longer exact,
    and both directions over-predict Q calls.
  - The predicted corpus saving is **bracketed** by the two directions in 5/5 trace pairs: forward under-predicts it,
    backward over-predicts it.
  - Each arm's stop points are tuned to its own memory, so a draft replayed under the other memory is handicapped either
    way. The bracket is an empirical observation, not a theorem.
- **Self-replay of `fixed2` arms is exact for 140–164 of 200 prompts (total −0,3 to −0,5%).** The replay builds the
  plain W32 tree. It omits the delayed-root lanes of the `fixed2` routing, which this note does not need.

## What the paper should say

- **C1 (replaces "memory cannot change the draft"):** "With a fixed prefix and a fixed horizon, a drafter-internal memory
  cannot change the draft, only the number of drafter calls needed to produce it (Proposition 1). Q-call counts of any
  memory configuration are then obtained exactly by replay. On GPU logs this holds to within 0,02% and reproduces
  175–178 of 200 prompts exactly; the rest are FP16 near-ties."
- **Adaptive controller:** "Our controller stops at packet boundaries, so memory changes where a round stops, though not
  what it drafts (shorter first-round drafts are prefixes of longer ones in 384/384 cases). For this controller we use
  replay conditionally: the two replay directions bracket the measured saving in 5/5 trace pairs, and all speed claims
  are measured on GPU."
- **Do not write:** "replay predicts GPU outcomes within 0,1 points" without the fixed-horizon qualifier; "replay is a
  lower bound"; "lossless" for draft identity.
