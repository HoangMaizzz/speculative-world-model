"""Full 200-prompt evaluation: prompt set, arms, resume, correctness diagnosis and report."""

from collections import Counter
import json
from pathlib import Path
import pickle
import sys
from tempfile import TemporaryDirectory
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import benchmark_full_eval as E
from benchmark_dllm_ar32 import decode_ar
import frontier_e2e_core as F
from full_eval_report import build, ratio_ci
from ouroboros_reference.cache_engine import CacheEngine
from retrieval_ouro_report import paired
from test_frontier_e2e import model

ROOT = Path(__file__).resolve().parents[1]


class PromptSetTest(unittest.TestCase):
    def test_new_prompts_are_disjoint_from_history(self):
        config = json.loads((ROOT/"configs/full_eval_200.json").read_text())
        old = json.loads((ROOT/"configs/retrieval_ouro_200.json").read_text())
        for domain, size in config["dataset_sizes"].items():
            ids = config[domain]
            self.assertEqual(len(ids), 100)
            self.assertEqual(len(set(ids)), 100)
            self.assertTrue(all(0 <= i < size for i in ids))
            self.assertFalse(set(ids) & set(config["historical"][domain]))
            self.assertFalse(set(ids) & set(old[domain]))

    def test_order_is_balanced(self):
        orders = [E.arm_order(i) for i in range(200)]
        for slot in zip(*orders, strict=True):
            counts = Counter(slot)
            self.assertEqual(set(counts), set(E.ARMS))
            self.assertLessEqual(max(counts.values()) - min(counts.values()), 1)


class ArmsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_threshold_modes_are_frozen(self):
        for mode, tau in (("static", .55), ("qconf", .5)):
            h = F.Handoff(mode=mode, tau=tau)
            w = list(h.w)
            h.start_round()
            h.add_token((-.01, 5., .05))
            self.assertTrue(h.keep_drafting())
            for _ in range(4):
                h.add_token((-1.5, .1, 2.))
            self.assertFalse(h.keep_drafting())
            h.observe_round(common=1, drafted=5, emitted=2, round_ms=100., verify_ms=50.)
            self.assertEqual(h.w, w)
            self.assertEqual(F.Handoff().load(h.state()).tau, tau)
        self.assertAlmostEqual(F.Handoff(mode="qconf").hazard((-0.6931471805599453, 0., 0.)), .5)

    def test_every_arm_matches_target_only_p(self):
        q, p = model(7), model(3)
        prompts = ([5, 8, 6, 9, 5, 8, 6, 9], [6, 9, 5, 8, 6, 9, 5, 8])
        ouro = {"bank": CacheEngine(7, 20)}
        infer = E.make_infer(q, p, {47}, 32, None, ouro, measure=False)
        with torch.inference_mode():
            for ids in prompts:
                gold = decode_ar(p, ids, {47}, 32)["token_ids"]
                for arm in E.ARMS:
                    F.HANDOFF.clear()
                    corpus = F.Index()
                    corpus.append([], gold * 2 + ids)
                    with self.subTest(arm=arm, prompt=ids[0]):
                        result = infer(ids, corpus, arm)
                        self.assertEqual(result["tokens"], gold)
                        self.assertGreater(result["counts"]["wall_ms"], 0)
                        self.assertGreater(result["counts"]["rounds"], 0)
        self.assertTrue(ouro["bank"].token_map)    # history reuse kept phrases across prompts

    def test_p_choice_reports_target_logits(self):
        p = model(3)
        prompt, ref = [5, 8, 6], [9, 4, 2]
        with torch.inference_mode():
            logits = p(torch.tensor([prompt + ref[:1]])).logits[0, -1]
            diag = E.p_choice(p, prompt, ref, [9, 7, 2], 1)
        self.assertEqual(diag["position"], 1)
        self.assertAlmostEqual(diag["reference_minus_other"], float(logits[4] - logits[7]), places=4)
        self.assertEqual(diag["top1"], int(logits.argmax()))


def fake_infer(state, handoff):
    def infer(ids, bank, arm):
        tokens = list(ids) + ([9] if arm == "fuse_qconf" and ids[0] == 2 else [7])
        if arm in ("fuse_stop", "fixed2_stop"):
            handoff.setdefault(arm, F.Handoff(mode="cost")).q_ms += 1.
        if arm == "ouro4_hist":
            state["ouro"]["bank"].token_map[ids[0]] = state["ouro"]["bank"].token_map.get(ids[0], 0) + 1
        wall = 100. + 10 * E.ARMS.index(arm) + ids[0]
        counts = dict(wall_ms=wall, prefill_ms=5., draft_ms=wall/2, verify_ms=wall/3, rounds=2, accepted=1,
                      draft_forwards=3, q_fill_calls=0, draft_tokens=4, q_candidate_nodes=30,
                      verifier_branch_nodes=1)
        return dict(tokens=tokens, counts=counts, rounds=[])
    return infer


class DriverTest(unittest.TestCase):
    def manifest(self, n=6):
        prompts = [dict(id=f"{'math500' if i % 2 == 0 else 'gsm8k'}:{i}", dataset="math500" if i % 2 == 0 else "gsm8k",
                        prompt_tokens=[i + 1, 3]) for i in range(n)]
        return dict(revision="r" * 40, arms=list(E.ARMS), prompts=prompts, max_new=8)

    def test_resume_pause_and_report(self):
        manifest = self.manifest()
        diag = lambda prompt, ref, other, pos: dict(position=pos, top1_minus_top2=.1, reference_minus_other=.1,
                                                    reference_token=ref[pos], other_token=other[pos], top1=0,
                                                    top2=1, other_rank=1)
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            (out/"rows").mkdir()
            state, handoff = {"ouro": {"bank": CacheEngine(7, 20)}}, {}
            ticks = iter([0, 0, 0, 10, 10, 10, 10])
            rows, done = E.evaluate(out, manifest, {a: F.Index() for a in E.ARMS}, fake_infer(state, handoff), paired,
                                    handoff=handoff, ouro=state["ouro"], diagnose=diag, deadline=5,
                                    clock=lambda: next(ticks))
            self.assertFalse(done)
            self.assertEqual(len(rows), 3)
            saved = pickle.loads((out/E.OURO_BANK).read_bytes())
            self.assertEqual(saved["position"], 2)
            fresh = {"ouro": {"bank": CacheEngine(7, 20)}}
            fresh_handoff = {}
            rows, done = E.evaluate(out, manifest, {a: F.Index() for a in E.ARMS},
                                    fake_infer(fresh, fresh_handoff), paired,
                                    handoff=fresh_handoff, ouro=fresh["ouro"], diagnose=diag)
            self.assertTrue(done)
            self.assertEqual(fresh_handoff["fuse_stop"].q_ms, handoff["fuse_stop"].q_ms + 3)
            self.assertEqual(len(rows), 6)
            self.assertEqual(fresh["ouro"]["bank"].token_map, {i + 1: 1 for i in range(6)})
            self.assertEqual(rows[1]["exact"]["fuse_qconf"], False)
            self.assertEqual(rows[1]["mismatch"]["fuse_qconf"]["position"], 2)
            self.assertTrue(all(rows[0]["exact"].values()))
            # a new session restores rows and the pool from the ZIP alone
            other = out/"second"
            (other/"rows").mkdir(parents=True)
            E.restore(other, manifest, out/E.ARCHIVE)
            self.assertEqual(len(list((other/"rows").glob("*.json"))), 6)
            self.assertTrue((other/E.OURO_BANK).is_file())
            _, _, result, md = build(out/E.ARCHIVE)
            self.assertEqual(result["completed"], 6)
            self.assertIn("fixed2_stop_vs_fuse_stop", result["groups"]["all"]["contrasts"])
            self.assertIn("## Bảng chính", md)
            self.assertEqual(len(result["mismatches"]), 1)
            c = ratio_ci(rows, "w32_backoff", "fixed2_stop")
            expected = sum(r["runs"]["w32_backoff"]["counts"]["wall_ms"] for r in rows) / sum(
                r["runs"]["fixed2_stop"]["counts"]["wall_ms"] for r in rows)
            self.assertAlmostEqual(c["speedup"], round(expected, 4))


if __name__ == "__main__":
    unittest.main()
