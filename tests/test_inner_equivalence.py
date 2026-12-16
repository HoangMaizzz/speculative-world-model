"""Property tests for the inner greedy equivalence of the memory-assisted drafter (review round 2, §4.4).

In exact arithmetic (FP32 on CPU, tiny random Qwen2 models), for every arm and every memory content:
  1. each round's draft is exactly the drafter's own sequential greedy chain from that round's prefix;
  2. at a fixed draft length, memory changes only the number of drafter packets, never the drafts;
  3. the committed output equals the target's sequential greedy output;
  4. EOS, very short horizons and memories full of EOS or of the target's own continuation do not break 1-3.
Random prompts and memories with a 48-token vocabulary make sibling collisions, repeated n-grams, misses and
rejections frequent, so tree masks, positions, KV compaction (fuse), hedge lanes and rollbacks are all exercised.
"""

import random
from pathlib import Path
import sys
import unittest

import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from benchmark_dllm_ar32 import decode_ar
import frontier_e2e_core as core
from frontier_e2e_core import Index, run

EOS = 47
ARMS = [a for a in ("fuse_only", "fuse_stop", "fixed2", "fixed2_stop", "fixed2_stop_w64") if a in core.ARMS]


def model(seed):
    torch.manual_seed(seed)
    cfg = Qwen2Config(vocab_size=48, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=512,
                      eos_token_id=EOS)
    cfg._attn_implementation = "sdpa"
    return Qwen2ForCausalLM(cfg).eval()


def memories(rng, prompt, gold, q_chain):
    """Empty, the target's continuation, the drafter's own chain, random noise and EOS-heavy noise."""
    noise = [rng.randrange(47) for _ in range(300)]
    eos_heavy = [EOS if rng.random() < .3 else rng.randrange(47) for _ in range(200)]
    return {"empty": [], "target": (list(prompt) + list(gold)) * 3, "drafter": list(q_chain) * 3,
            "noise": noise, "eos_heavy": eos_heavy}


def index_of(tokens):
    idx = Index()
    if tokens:
        idx.append([], list(tokens))
    return idx


class InnerEquivalenceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.cases = []
        rng = random.Random(0)
        for seed in range(4):
            q, p = model(100 + seed), model(200 + seed)
            for _ in range(2):
                prompt = [rng.randrange(47) for _ in range(rng.randrange(3, 10))]
                cls.cases.append((seed, q, p, prompt))

    def setUp(self):
        core.HANDOFF.clear()

    def check_case(self, q, p, prompt, limit, arm, mem_tokens):
        core.HANDOFF.clear()
        with torch.inference_mode():
            gold = decode_ar(p, prompt, {EOS}, limit)["token_ids"]
            out = run(q, p, prompt, index_of(mem_tokens), {EOS}, limit, arm)
            self.assertEqual(out["tokens"], gold, "committed output must equal the target's greedy output")
            for rd in out["rounds"]:
                prefix = list(prompt) + out["tokens"][:rd["offset"]]
                chain = decode_ar(q, prefix, {EOS}, len(rd["draft"]))["token_ids"]
                self.assertEqual(list(rd["draft"]), list(chain[:len(rd["draft"])]),
                                 f"draft is not the drafter's greedy chain at offset {rd['offset']}")
        return out

    def test_draft_is_drafter_greedy_chain_for_every_arm_and_memory(self):
        rng = random.Random(1)
        for seed, q, p, prompt in self.cases:
            with torch.inference_mode():
                gold = decode_ar(p, prompt, {EOS}, 40)["token_ids"]
                q_chain = decode_ar(q, prompt, {EOS}, 40)["token_ids"]
            for name, mem in memories(rng, prompt, gold, q_chain).items():
                for arm in ARMS:
                    with self.subTest(seed=seed, prompt=prompt, memory=name, arm=arm):
                        self.check_case(q, p, prompt, 40, arm, mem)

    def test_memory_changes_only_packet_counts_at_fixed_length(self):
        rng = random.Random(2)
        for seed, q, p, prompt in self.cases:
            with torch.inference_mode():
                gold = decode_ar(p, prompt, {EOS}, 40)["token_ids"]
                q_chain = decode_ar(q, prompt, {EOS}, 40)["token_ids"]
            drafts, packets = {}, {}
            for name, mem in memories(rng, prompt, gold, q_chain).items():
                out = self.check_case(q, p, prompt, 40, "fuse_only", mem)
                drafts[name] = [(rd["offset"], tuple(rd["draft"])) for rd in out["rounds"]]
                packets[name] = sum(rd["q_packets"] for rd in out["rounds"])
            with self.subTest(seed=seed, prompt=prompt):
                self.assertEqual(len(set(map(tuple, drafts.values()))), 1, "drafts must not depend on memory")
                self.assertLessEqual(packets["drafter"], packets["empty"],
                                     "a memory holding the drafter's own chain cannot need more packets")

    def test_short_horizons_and_eos(self):
        rng = random.Random(3)
        for seed, q, p, prompt in self.cases[:4]:
            for limit in (1, 2, 3, 5, 17):
                mem = [EOS if rng.random() < .5 else rng.randrange(47) for _ in range(120)]
                for arm in ARMS:
                    with self.subTest(seed=seed, limit=limit, arm=arm):
                        self.check_case(q, p, prompt, limit, arm, mem)


if __name__ == "__main__":
    unittest.main()
