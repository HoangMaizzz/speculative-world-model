"""Frontier benchmark regression checks with tiny real Qwen2 models."""

from collections import Counter
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile

import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from benchmark_frontier_e2e import ARCHIVE, evaluate, restore
from benchmark_dllm_ar32 import decode_ar
from frontier_e2e_core import ARMS, BASE, Feedback, Index, LiveTarget, run, select_lanes, verify
from retrieval_ouro_report import paired


def model(seed):
    torch.manual_seed(seed)
    cfg = Qwen2Config(vocab_size=48, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=256,
                      eos_token_id=47)
    cfg._attn_implementation = "sdpa"
    return Qwen2ForCausalLM(cfg).eval()


class FrontierTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_tiny_e2e_all_variants_and_nonempty_lanes(self):
        q, p = model(7), model(3)
        ids = [5, 8, 6, 9, 5, 8, 6, 9]
        with torch.inference_mode():
            gold = decode_ar(p, ids, {47}, 24)["token_ids"]
            for arm in ARMS:
                with self.subTest(arm=arm):
                    corpus = Index()
                    corpus.append([], gold * 3 + ids)
                    result = run(q,p,ids,corpus,{47},24,arm)
                    self.assertEqual(result["tokens"], gold)
                    if arm in ("fixed2", "budgeted", "top4_budgeted"):
                        self.assertGreater(result["counts"]["shadow_nodes"], 0)

    def test_verifier_commits_an_alternate_path(self):
        p = model(3)
        ids = [5, 8, 6, 9]
        counts = Counter()
        with torch.inference_mode():
            gold = tuple(decode_ar(p, ids, {47}, 6)["token_ids"])
            verifier = LiveTarget(p, ids)
            draft = ((gold[0]+1)%47, 3, 5)
            paths = {gold[:1], gold[:2]}
            tokens, accepted = verify(verifier,draft,paths,{47},6,counts)
            self.assertEqual(tokens, gold[:3])
            self.assertEqual(accepted, 2)
            self.assertEqual(verifier.cache.get_seq_length(), len(ids)+2)
            self.assertEqual(verifier.pending, list(gold[2:3]))
            tail, _ = verify(verifier,gold[3:],set(),{47},3,counts)
            self.assertEqual(tokens+tail, gold)

    def test_budget_filters_future_nodes(self):
        candidates = [(float(i), 0, i) for i in range(1, 10)] + [(.00001, 0, 20)]
        cont = {(0, token): (token,)*3 for _, _, token in candidates if token < 20}
        cont[(0, 20)] = (20,)
        self.assertTrue(select_lanes(candidates,cont,3,{47},False))
        self.assertFalse(select_lanes(candidates,cont,3,{47},True))

    def test_feedback_updates_cached_keys(self):
        index = Feedback("top4")
        index.observe((3,4,5,6),(7,),(7,8),1,[{7:.9,9:.1}],{47})
        index.primary.hits((3,4,5,6))
        index.observe((3,4,5,6),(7,),(7,8),1,[{7:.9,9:.1}],{47})
        self.assertEqual(index.primary.table[(3,4,5,6)], {7:18,9:2})
        self.assertEqual(index.primary.hits((3,4,5,6))[1][0], (7,18/21))

    def test_output_and_resume(self):
        manifest = dict(arms=[BASE,"fixed2"], prompts=[
            dict(id="math500:1",dataset="math500",prompt_tokens=[1]),
            dict(id="gsm8k:2",dataset="gsm8k",prompt_tokens=[2])])
        def fake(ids, bank, arm):
            counts = dict(rounds=1, accepted=1, wall_ms=1., draft_forwards=1)
            return dict(tokens=ids, counts=counts,
                        rounds=[dict(offset=0,draft=ids,emitted=ids,accepted=1)])
        with TemporaryDirectory() as old, TemporaryDirectory() as new:
            out, dest = Path(old), Path(new)
            for folder in (out,dest):
                (folder/"rows").mkdir()
            banks = {arm:Index() for arm in manifest["arms"]}
            evaluate(out,manifest,banks,fake,paired)
            with ZipFile(out/ARCHIVE) as archive:
                summary = json.load(archive.open("summary.json"))
                self.assertTrue(summary["complete"])
                self.assertEqual(summary["groups"]["all"]["comparisons"]["fixed2_vs_"+BASE]["exact_count"], 2)
            restore(dest,manifest,out/ARCHIVE)
            def must_not_run(*args):
                raise AssertionError("Resume repeated a measured prompt")
            banks = {arm:Index() for arm in manifest["arms"]}
            self.assertEqual(len(evaluate(dest,manifest,banks,must_not_run,paired)), 2)


if __name__ == "__main__":
    unittest.main()
