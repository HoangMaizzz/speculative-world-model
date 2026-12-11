"""Cost-aware handoff, retrieval-accelerated lanes and drafter-state logging with tiny Qwen2 models."""

from collections import Counter
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from benchmark_dllm_ar32 import decode_ar
from collect_q_states import archive, collect
import frontier_e2e_core as F
from q_state_knn_replay import load_states, merge_paths, replay
from test_frontier_e2e import model
from benchmark_frontier_e2e import arm_order, call_bound_effect, evaluate
from retrieval_ouro_report import paired
import json


class HandoffTest(unittest.TestCase):
    def test_margin_ablation_and_restore(self):
        h = F.Handoff(mode="margin")
        h.add_token((-.2, 1., .8))
        h.observe_round(common=0, drafted=1, emitted=1, round_ms=200., verify_ms=90.)
        restored = F.Handoff().load(h.state())
        self.assertEqual(restored.state(), h.state())
        self.assertEqual(h.w[1::2], [0., 0.])
        self.assertEqual(h.hazard((-.2, 1., .8)), h.hazard((-4., 1., 2.)))

    def test_rule_and_online_update(self):
        h = F.Handoff()
        h.start_round()
        confident = (-.01, 6., .05)
        unsure = (-1.2, .1, 2.)
        h.add_token(confident)
        self.assertTrue(h.keep_drafting())
        for _ in range(3):
            h.add_token(unsure)
        self.assertFalse(h.keep_drafting())
        before = h.hazard(unsure)
        h.start_round()
        for x in (confident, confident, unsure):
            h.add_token(x)
        h.observe_round(common=2, drafted=3, emitted=3, round_ms=200., verify_ms=90.)
        self.assertGreater(h.hazard(unsure), before)          # rejected token raises its hazard
        h2 = F.Handoff()
        h2.start_round()
        for x in (confident,)*3:
            h2.add_token(x)
        low = h2.hazard(confident)
        h2.observe_round(common=3, drafted=3, emitted=4, round_ms=200., verify_ms=90.)
        self.assertLess(h2.hazard(confident), low)            # accepted tokens lower it
        lp, margin, entropy = F.Handoff.features_of(7, [7, 3], [-.1, -2.5])
        self.assertEqual((lp, round(margin, 6)), (-.1, 2.4))
        self.assertAlmostEqual(entropy, .1*0.904837418 + 2.5*0.082084999, places=6)
        self.assertEqual(F.Handoff.features_of(9, [7, 3], [-.1, -2.5])[0], -2.5)   # off-list token


class ArmsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_new_arms_lossless_and_active(self):
        q, p = model(7), model(3)
        ids = [5, 8, 6, 9, 5, 8, 6, 9]
        with torch.inference_mode():
            gold = decode_ar(p, ids, {47}, 32)["token_ids"]
            for arm in ("fuse_stop", "top4_budgeted_stop", "top4_budgeted_rlane", "call_bound",
                        "top4_budgeted_draft8", "top4_budgeted_draft12", "top4_budgeted_margin",
                        "top4_budgeted_rlane_w32"):
                with self.subTest(arm=arm):
                    F.HANDOFF.clear()
                    corpus = F.Index()
                    corpus.append([], gold * 3 + ids)
                    result = F.run(q, p, ids, corpus, {47}, 32, arm)
                    self.assertEqual(result["tokens"], gold)
                    self.assertTrue(all(len(step["draft"]) <= F.ARMS[arm].draft_limit
                                        for step in result["rounds"]))
                    counts = result["counts"]
                    if F.ARMS[arm].stop:
                        self.assertGreater(counts["handoff_early"], 0)
                    if arm.startswith("top4_budgeted_rlane"):
                        self.assertGreater(counts["lane_tree_nodes"], 0)
                        self.assertGreater(counts["lane_tree_hits"], 0)
                    if arm == "top4_budgeted_rlane_w32":
                        self.assertLessEqual(counts["peak_q_candidate_nodes"], F.WIDTH)

    def test_state_log_collection_and_replay(self):
        q, p = model(7), model(3)
        eos = {47}
        corpus = [dict(id=f"{d}:{i}", token_ids=[(5 + i + k) % 40 for k in range(30)])
                  for d in ("math500", "gsm8k") for i in range(8)]
        data = dict(corpus=corpus, eos=sorted(eos))
        prompts = [dict(id="math500:1", dataset="math500", prompt_tokens=[5, 8, 6, 9, 5, 8]),
                   dict(id="gsm8k:2", dataset="gsm8k", prompt_tokens=[6, 9, 5, 8, 6, 9])]
        from benchmark_retrieval_tree_100 import seed_index
        with TemporaryDirectory() as tmp, torch.inference_mode():
            out = Path(tmp)
            n = collect(q, p, prompts, seed_index(F.Index, data), eos, 40, "fuse_only", out, F.run)
            path = archive(out, dict(revision="test", max_new=40), n)
            manifest, rows, states = load_states(path)
            self.assertEqual([s.shape[0] for s in states],
                             [sum(len(r["draft"]) for r in row["rounds"]) for row in rows])
            configs = [("knn", 4, .5, 4), ("recency", 4, 0., 4)]
            totals = replay(rows, states, data, configs, proj=8, chain=4, max_new=40)
            logged = sum(row["counts"]["draft_forwards"] for row in rows)
            self.assertEqual(totals[None]["packets"], logged)
            self.assertTrue(all(c["nodes"] <= F.WIDTH*c["packets"] for c in totals.values()))
            rows[0]["rounds"][0]["q_packets"] += 1
            with self.assertRaisesRegex(ValueError, "round 0: replayed"):
                replay(rows, states, data, [], max_new=40)

    def test_memory_paths_share_retrieval_slots(self):
        ranked = [(1,), (2,), (1, 3), (1, 4)]
        self.assertEqual(merge_paths(ranked, {(2,), (2, 9)}, width=3),
                         {(1,), (2,), (2, 9)})



class DriverTest(unittest.TestCase):
    def test_preset_balances_arm_order(self):
        manifest = dict(preset="call-bound", arms=F.CALL_BOUND_PRESET)
        orders = [arm_order(manifest, i) for i in range(60)]
        for position in zip(*orders, strict=True):
            counts = Counter(position)
            self.assertEqual(set(counts), set(F.CALL_BOUND_PRESET))
            self.assertLessEqual(max(counts.values())-min(counts.values()), 1)

    def test_handoff_state_survives_resume(self):
        manifest = dict(arms=[F.BASE, "fuse_stop"], prompts=[
            dict(id="math500:1", dataset="math500", prompt_tokens=[1]),
            dict(id="gsm8k:2", dataset="gsm8k", prompt_tokens=[2])])
        handoff = {}
        def fake(ids, bank, arm):
            if arm == "fuse_stop":
                state = handoff.setdefault(arm, F.Handoff())
                state.q_ms += 1.
            counts = dict(rounds=1, accepted=1, wall_ms=1., draft_forwards=1)
            return dict(tokens=ids, counts=counts, rounds=[dict(offset=0, draft=ids, emitted=ids, accepted=1)])
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            (out/"rows").mkdir()
            banks = {arm: F.Index() for arm in manifest["arms"]}
            evaluate(out, manifest, banks, fake, paired, handoff)
            expected = handoff["fuse_stop"].q_ms
            (out/"rows"/"001.json").unlink()
            handoff.clear()
            banks = {arm: F.Index() for arm in manifest["arms"]}
            evaluate(out, manifest, banks, fake, paired, handoff)
            self.assertEqual(handoff["fuse_stop"].q_ms, expected)
            row = json.loads((out/"rows"/"001.json").read_bytes())
            self.assertEqual(row["handoff"]["fuse_stop"]["q_ms"], expected)

    def test_call_bound_effect(self):
        keys = ("wall_ms", "draft_ms", "verify_ms", "draft_forwards", "q_fill_calls", "rounds", "draft_tokens",
                "accepted", "handoff_early", "lane_tree_nodes", "lane_tree_hits", "p_branch_extra_committed")
        def counts(wall, forwards, early):
            c = dict.fromkeys(keys, 0)
            c.update(wall_ms=wall, draft_forwards=forwards, handoff_early=early)
            return c
        rows = [dict(dataset="math500", runs={"top4_budgeted": dict(tokens=[1], counts=counts(10, 6, 0)),
                                              "call_bound": dict(tokens=[t], counts=counts(8, 4, 2))})
                for t in (1, 2)]
        result = call_bound_effect(rows, paired)
        self.assertEqual(result["exact_count"], 1)
        self.assertEqual(result["all"]["change"]["q_forward"], -4)
        self.assertEqual(result["all"]["timed_wins"], 2)
        self.assertEqual(result["exact_only"]["paired"]["wall_ratio"], 1.25)


if __name__ == "__main__":
    unittest.main()
