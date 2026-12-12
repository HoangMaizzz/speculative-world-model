import json
from pathlib import Path
from random import Random
import subprocess
import sys
import tempfile
import unittest
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"scripts"))

import longcot_reuse_core as core  # noqa: E402
from longcot_reuse_analysis import THRESHOLDS, stream_orders  # noqa: E402
from longcot_reuse_traces import LEVELS, identity, pack, plan_prompts, restore  # noqa: E402


def markov(seed, length, vocab=40, repeat=0.0, library=None):
    """Random token sequence; with probability `repeat` a step copies a phrase from `library`."""
    rng = Random(seed)
    x = []
    while len(x) < length:
        if library and rng.random() < repeat:
            x += rng.choice(library)
        else:
            x.append(rng.randrange(vocab))
    return x[:length]


class LoopTest(unittest.TestCase):
    def test_detects_trailing_loop(self):
        body = markov(1, 300)
        loop = [7, 8, 9, 10, 11, 12, 13, 14]
        result = core.detect_loop(body + loop * 30)
        self.assertTrue(result["looped"])
        self.assertEqual(result["period"], 8)

    def test_no_loop_in_random_text(self):
        self.assertFalse(core.detect_loop(markov(2, 2000, vocab=200))["looped"])

    def test_recognizes_a_loop_at_the_tail_threshold(self):
        self.assertEqual(core.detect_loop([11, 12] * 64),
                         dict(looped=True, period=2, loop_tokens=128, start=0))


class ReplayTest(unittest.TestCase):
    def test_q_chain_stops_at_first_disagreement(self):
        truth = [1, 2, 3, 4, 5, 6]
        q = [1, 2, 3, 9, 5, 6]
        self.assertEqual(core.q_chain(truth, q, 1), 2)
        self.assertEqual(core.q_chain(truth, q, 4), 2)
        self.assertEqual(core.q_chain(truth, q, 0, length=2), 2)

    def test_repeated_trajectory_is_found_in_the_store(self):
        a = markov(3, 600, vocab=500)
        seqs = {"a": a, "b": list(a)}
        order = ["a", "b"]
        index = core.StreamIndex(seqs, order)
        q = {s: [-1] * len(x) for s, x in seqs.items()}     # Q never right
        store, _, per = core.simulate(index, order, q, k=1, budget=None)
        own, _, per_own = core.simulate(index, order, q, k=1, budget=0)
        tokens, steps = per["b"]
        self.assertGreater(tokens / steps, 7.0)             # nearly every step accepts all 8 tokens
        tokens0, steps0 = per_own["b"]
        self.assertLess(tokens0 / steps0, 1.5)              # nothing to reuse without the store
        self.assertGreater(store["tokens_per_step"], own["tokens_per_step"])

    def test_q_only_matches_closed_form(self):
        x = list(range(100))
        q = {"s": [t if t % 5 else -1 for t in x]}          # wrong every 5th position
        index = core.StreamIndex({"s": x}, ["s"])
        result, _, _ = core.simulate(index, ["s"], q, k=0)
        steps, t = 0, 1
        while t < len(x):
            t += min(core.q_chain(x, q["s"], t) + 1, len(x) - t)
            steps += 1
        self.assertAlmostEqual(result["tokens_per_step"], 99 / steps)

    def test_oracle_selection_is_an_upper_bound(self):
        phrases = [markov(10 + i, 12, vocab=300) for i in range(6)]
        seqs = {i: markov(20 + i, 800, vocab=300, repeat=0.3, library=phrases) for i in range(6)}
        order = list(seqs)
        index = core.StreamIndex(seqs, order)
        q = {s: [-1] * len(x) for s, x in seqs.items()}
        values = {}
        for select in ("recent", "freq", "credit", "oracle"):
            values[select] = core.simulate(index, order, q, k=1, select=select)[0]["tokens_per_step"]
        self.assertGreaterEqual(values["oracle"], max(values["recent"], values["freq"], values["credit"]) - 1e-9)

    def test_budget_and_eviction(self):
        phrases = [markov(30 + i, 16, vocab=300) for i in range(4)]
        seqs = {i: markov(40 + i, 640, vocab=300, repeat=0.4, library=phrases) for i in range(8)}
        order = list(seqs)
        index = core.StreamIndex(seqs, order)
        q = {s: [-1] * len(x) for s, x in seqs.items()}
        unbounded, uses, _ = core.simulate(index, order, q, k=4)
        future = {c: sorted(t) for c, t in uses.items()}
        small = {}
        for evict in ("fifo", "lru", "util", "belady"):
            small[evict] = core.simulate(index, order, q, k=4, budget=640, evict=evict, future=future)[0]
        none = core.simulate(index, order, q, k=4, budget=0)[0]
        for evict, result in small.items():
            self.assertLessEqual(result["tokens_per_step"], unbounded["tokens_per_step"] + 1e-9, evict)
            self.assertGreaterEqual(result["tokens_per_step"], none["tokens_per_step"] - 1e-9, evict)

    def test_memory_respects_budget(self):
        memory = core.Memory(budget=200, evict="fifo")
        memory.insert("a", 150, 0)
        memory.insert("b", 150, 1)
        self.assertLessEqual(memory.size, 200)
        self.assertFalse(memory.holds(("a", 0)))
        self.assertTrue(memory.holds(("b", 0)))

    def test_memory_uses_token_time_and_caps_occurrence_scans(self):
        seqs = {"old": [1, 2, 3, 4], "recent": [1, 2] * 100, "next": [1, 2, 4]}
        index = core.StreamIndex(seqs, list(seqs))
        self.assertEqual(index.time("next", 2), 206)
        memory = core.Memory(budget=4, evict="fifo")
        memory.insert("old", 4, index.time("old", 4))
        memory.credit(("old", 0), 1, index.time("old", 4))
        self.assertAlmostEqual(memory.utility(("old", 0), index.time("next", 2)), .97 ** .202)
        self.assertEqual(core.lookup(index, memory, "next", 2, True, True, "recent", 4), [])

    def test_reuse_credits_every_chunk_of_the_accepted_prefix(self):
        x = list(range(90))
        seqs = {"old": x, "next": [61, 62, 63, 64, 65, 66]}
        index = core.StreamIndex(seqs, list(seqs))
        _, uses, _ = core.simulate(index, list(seqs), use_q=False, k=1)
        self.assertIn(index.time("next", 2), uses[("old", 0)])
        self.assertIn(index.time("next", 2), uses[("old", 1)])


class DecisionTest(unittest.TestCase):
    def metrics(self, q=2.0, hybrid=2.5, fifo=2.2, belady=2.4, oracle=2.6):
        cap = {512: dict(fifo=fifo, lru=fifo, util=fifo, belady=belady)}
        return dict(q_only=q, hybrid_unbounded_recent_k4=hybrid, capacity=cap,
                    selection=dict(recent=hybrid, freq=hybrid - 0.1, credit=hybrid, oracle=oracle))

    def test_go_needs_reuse_and_a_memory_problem(self):
        self.assertTrue(core.decide(self.metrics(), THRESHOLDS)["go"])
        self.assertFalse(core.decide(self.metrics(hybrid=2.2, fifo=2.0, belady=2.1, oracle=2.3), THRESHOLDS)["go"])
        flat = core.decide(self.metrics(fifo=2.45, belady=2.46, oracle=2.55), THRESHOLDS)
        self.assertFalse(flat["passed"]["G2a"])
        self.assertFalse(flat["passed"]["G2b"])
        self.assertFalse(flat["go"])


class PlanTest(unittest.TestCase):
    def test_stratified_interleaved_and_deterministic(self):
        rows = [dict(level=1 + i % 5) for i in range(500)]
        order = plan_prompts(rows)
        self.assertEqual(order, plan_prompts(rows))
        self.assertEqual(len(order), sum(LEVELS.values()))
        self.assertEqual(len(set(order)), len(order))
        levels = [rows[i]["level"] for i in order]
        self.assertEqual(levels[:3], [5, 4, 3])
        self.assertEqual({lv: levels.count(lv) for lv in set(levels)}, LEVELS)

    def test_orders_start_with_the_plan(self):
        orders = stream_orders(list("abcdef"), 3)
        self.assertEqual(orders[0], list("abcdef"))
        self.assertEqual(len(orders), 3)
        self.assertEqual(orders, stream_orders(list("abcdef"), 3))

    def test_resume_restores_and_identity_ignores_progress(self):
        with tempfile.TemporaryDirectory() as tmp:
            a, b = Path(tmp)/"a", Path(tmp)/"b"
            a.mkdir(); b.mkdir()
            manifest = dict(protocol="p", source_revision="r", target={}, drafter={}, dataset={}, max_new=8, prompts=[],
                            instruction="i", gpu0_layers=14, eos=[1], vocab_sha256="v", smoke=False, finished=False)
            (a/"manifest.json").write_text(json.dumps(manifest))
            (a/"traces.jsonl").write_text('{"id": "x"}\n')
            pack(a)
            restore(b, a/"longcot_reuse_traces.zip")
            self.assertEqual((b/"traces.jsonl").read_text(), '{"id": "x"}\n')
            self.assertEqual(identity(manifest), identity(dict(manifest, finished=True)))
            self.assertNotEqual(identity(manifest), identity(dict(manifest, source_revision="other")))


class EndToEndTest(unittest.TestCase):
    def test_analysis_cli_on_synthetic_archive(self):
        phrases = [markov(50 + i, 20, vocab=400) for i in range(5)]
        ids = [f"math500:{i}" for i in range(4)]
        traces, drafter = [], []
        for n, i in enumerate(ids):
            x = markov(60 + n, 700, vocab=400, repeat=0.25, library=phrases)
            rng = Random(n)
            q = [t if rng.random() < 0.7 else -1 for t in x]
            traces.append(dict(id=i, level=5, subject="s", prompt_tokens=[1, 2], output_tokens=x, hit_eos=True))
            drafter.append(dict(id=i, q_top1=q))
        ids.append("math500:loop")
        loop = [1, 2] * 128
        traces.append(dict(id=ids[-1], output_tokens=loop, hit_eos=False))
        drafter.append(dict(id=ids[-1], q_top1=loop))
        manifest = dict(protocol="longcot-reuse-v1", finished=True, target=dict(name="t", revision="0" * 40),
                        drafter=dict(name="d", revision="1" * 40), max_new=4096,
                        prompts=[dict(id=i) for i in ids])
        with tempfile.TemporaryDirectory() as tmp:
            archive = Path(tmp)/"longcot_reuse_traces.zip"
            with ZipFile(archive, "w") as z:
                z.writestr("manifest.json", json.dumps(manifest))
                z.writestr("traces.jsonl", "\n".join(json.dumps(t) for t in traces))
                z.writestr("drafter.jsonl", "\n".join(json.dumps(d) for d in drafter))
            out = Path(tmp)/"out"
            subprocess.run([sys.executable, str(ROOT/"scripts/longcot_reuse_analysis.py"), str(archive),
                            "--output", str(out), "--orders", "4"], check=True, capture_output=True,
                           cwd=ROOT/"scripts")
            summary = json.loads((out/"longcot_reuse_summary.json").read_text())
            self.assertIn(summary["decision"]["go"], (True, False, None))
            self.assertEqual(len(summary["per_order_decision"]), 4)
            self.assertEqual(summary["usable"], 4)
            self.assertIn("math500:loop", summary["loops"])
            m = summary["mean_metrics"]
            self.assertGreaterEqual(m["selection"]["oracle"], m["selection"]["recent"] - 1e-9)
            self.assertGreaterEqual(m["hybrid_unbounded_recent_k4"], m["q_only"] - 1e-9)
            self.assertTrue((out/"longcot_reuse_report.md").read_text().startswith("# Long-CoT"))

    def test_empty_and_smoke_checkpoints_do_not_issue_a_verdict(self):
        manifest = dict(protocol="longcot-reuse-v1", target=dict(name="t", revision="0" * 40),
                        drafter=dict(name="d", revision="1" * 40), max_new=256, prompts=[dict(id="p")])
        with tempfile.TemporaryDirectory() as tmp:
            for smoke, verdict in ((False, "PARTIAL"), (True, "SMOKE")):
                archive = Path(tmp)/"checkpoint.zip"
                with ZipFile(archive, "w") as z:
                    z.writestr("manifest.json", json.dumps(dict(manifest, finished=smoke, smoke=smoke)))
                out = Path(tmp)/verdict
                subprocess.run([sys.executable, str(ROOT/"scripts/longcot_reuse_analysis.py"), str(archive),
                                "--output", str(out)], check=True, capture_output=True, cwd=ROOT/"scripts")
                summary = json.loads((out/"longcot_reuse_summary.json").read_text())
                self.assertEqual(summary["verdict"], verdict)
                self.assertIsNone(summary["decision"])


if __name__ == "__main__":
    unittest.main()
