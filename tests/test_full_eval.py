"""Full 200-prompt evaluation: prompt set, arms, resume, correctness diagnosis and report."""

from collections import Counter
import json
from pathlib import Path
import pickle
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, call, patch
from zipfile import ZipFile

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import benchmark_full_eval as E
from benchmark_dllm_ar32 import decode_ar
import frontier_e2e_core as F
from full_eval_report import build, build_drafter, build_tau, ratio_ci, tables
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
        state = E.RunState(ouro=CacheEngine(7, 20))
        infer = E.make_infer(q, p, {47}, 32, state, measure=False)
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
        self.assertTrue(state.ouro.token_map)    # history reuse kept phrases across prompts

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
    """state: RunState whose `ouro` is a CacheEngine."""
    def infer(ids, bank, arm):
        tokens = list(ids) + ([9] if arm == "fuse_qconf" and ids[0] == 2 else [7])
        if arm in ("fuse_stop", "fixed2_stop"):
            handoff.setdefault(arm, F.Handoff(mode="cost")).q_ms += 1.
        if arm == "ouro4_hist":
            state.ouro.token_map[ids[0]] = state.ouro.token_map.get(ids[0], 0) + 1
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
        return dict(revision="r" * 40, suite="main", arms=list(E.ARMS), prompts=prompts, max_new=8)

    def test_resume_pause_and_report(self):
        manifest = self.manifest()
        diag = lambda prompt, ref, other, pos: dict(position=pos, top1_minus_top2=.1, reference_minus_other=.1,
                                                    reference_token=ref[pos], other_token=other[pos], top1=0,
                                                    top2=1, other_rank=1)
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            (out/"rows").mkdir()
            state, handoff = E.RunState(ouro=CacheEngine(7, 20)), {}
            ticks = iter([0, 0, 0, 10, 10, 10, 10])
            rows, done = E.evaluate(out, manifest, {a: F.Index() for a in E.ARMS}, fake_infer(state, handoff), paired,
                                    handoff=handoff, state=state, diagnose=diag, deadline=5,
                                    clock=lambda: next(ticks))
            self.assertFalse(done)
            self.assertEqual(len(rows), 3)
            saved = pickle.loads((out/E.STATE).read_bytes())
            self.assertEqual(saved["position"], 2)
            fresh = E.RunState(ouro=CacheEngine(7, 20))
            fresh_handoff = {}
            rows, done = E.evaluate(out, manifest, {a: F.Index() for a in E.ARMS},
                                    fake_infer(fresh, fresh_handoff), paired,
                                    handoff=fresh_handoff, state=fresh, diagnose=diag)
            self.assertTrue(done)
            self.assertEqual(fresh_handoff["fuse_stop"].q_ms, handoff["fuse_stop"].q_ms + 3)
            self.assertEqual(len(rows), 6)
            self.assertEqual(fresh.ouro.token_map, {i + 1: 1 for i in range(6)})
            self.assertEqual(rows[1]["exact"]["fuse_qconf"], False)
            self.assertEqual(rows[1]["mismatch"]["fuse_qconf"]["position"], 2)
            self.assertTrue(all(rows[0]["exact"].values()))
            # a new session restores rows and the pool from the ZIP alone
            other = out/"second"
            (other/"rows").mkdir(parents=True)
            E.restore(other, manifest, out/E.ARCHIVE)
            self.assertEqual(len(list((other/"rows").glob("*.json"))), 6)
            self.assertTrue((other/E.STATE).is_file())
            _, _, result, md = build(out/E.ARCHIVE)
            self.assertEqual(result["completed"], 6)
            self.assertIn("fixed2_stop_vs_fuse_stop", result["groups"]["all"]["contrasts"])
            self.assertIn("## Bảng chính", md)
            self.assertEqual(len(result["mismatches"]), 1)
            c = ratio_ci(rows, "w32_backoff", "fixed2_stop")
            expected = sum(r["runs"]["w32_backoff"]["counts"]["wall_ms"] for r in rows) / sum(
                r["runs"]["fixed2_stop"]["counts"]["wall_ms"] for r in rows)
            self.assertAlmostEqual(c["speedup"], round(expected, 4))

    def test_related_resumes_from_zip_with_different_rest_build_time(self):
        from related_baselines import TokenRecyclingProposer

        class SuffixHistory:
            def __init__(self):
                self.history = []

            def replay(self, history):
                self.history.extend(history)

        def state():
            return E.RunState(recycling=TokenRecyclingProposer(20), suffix=SuffixHistory())

        def infer(run_state, processed):
            def run(ids, bank, arm):
                processed.append((ids[0], arm))
                if arm == "token_recycling":
                    run_state.recycling.observe([], [(ids[0], list(range(8)))])
                if arm == "suffix_decoding":
                    run_state.suffix.history.append((ids, [7]))
                return dict(tokens=[7], counts=dict(wall_ms=1., rounds=1), rounds=[])
            return run

        with TemporaryDirectory() as tmp:
            first, second = Path(tmp)/"first", Path(tmp)/"second"
            for folder in (first, second):
                (folder/"rows").mkdir(parents=True)
            stream = [1, 2, 3, 1, 2, 4] * 3
            sources = {"math": dict(revision="pinned", rows=2)}
            with patch("related_baselines.build_rest_tokens", return_value=(stream, sources)), \
                    patch.object(E, "perf_counter", side_effect=[1., 3., 6., 11.]):
                _, meta1 = E.prepare_rest(first, None, {})
                _, meta2 = E.prepare_rest(second, None, {})
            self.assertEqual(meta1, meta2)
            self.assertNotIn("build_s", meta1)
            self.assertEqual(json.loads((first/E.REST_SETUP).read_bytes())["build_s"], 2.)
            self.assertEqual(json.loads((second/E.REST_SETUP).read_bytes())["build_s"], 5.)

            first_manifest = dict(self.manifest(4), suite="related", arms=list(E.RELATED),
                                  baselines={"rest_datastore": meta1})
            next_manifest = dict(first_manifest, baselines={"rest_datastore": meta2})
            paused = state()
            rows, done = E.evaluate(first, first_manifest, {arm: F.Index() for arm in E.RELATED},
                                    infer(paused, []), paired, state=paused, deadline=.5,
                                    clock=iter([0., 0., 1.]).__next__)
            self.assertFalse(done)
            self.assertEqual(len(rows), 2)
            with ZipFile(first/E.ARCHIVE) as zf:
                self.assertEqual(json.load(zf.open(E.REST_SETUP))["build_s"], 2.)
            incompatible = dict(next_manifest, baselines={"rest_datastore": dict(meta2, sha256="changed")})
            with self.assertRaisesRegex(ValueError, "different experiment"):
                E.restore(second, incompatible, first/E.ARCHIVE)
            E.restore(second, next_manifest, first/E.ARCHIVE)
            fresh, processed = state(), []
            final, done = E.evaluate(second, next_manifest, {arm: F.Index() for arm in E.RELATED},
                                     infer(fresh, processed), paired, state=fresh)
            self.assertTrue(done)
            self.assertEqual(final[:2], rows)
            self.assertEqual(Counter(ids for ids, _ in processed), {3: len(E.RELATED), 4: len(E.RELATED)})
            self.assertEqual(len(fresh.suffix.history), 4)
            self.assertTrue((fresh.recycling.adj[1:5] == list(range(8))).all())



class RelatedTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_rest_loads_pinned_training_revisions(self):
        from related_baselines import build_rest_tokens

        gsm_name, math_name = "openai/gsm8k", "EleutherAI/hendrycks_math"
        revisions = {gsm_name: "gsm-sha", math_name: "math-sha"}
        datasets = SimpleNamespace(
            get_dataset_config_names=Mock(return_value=["geometry", "algebra"]),
            load_dataset=Mock(side_effect=[[dict(question="q", answer="a")],
                                          [dict(problem="p", solution="s")],
                                          [dict(problem="p", solution="s")]]))
        tokenizer = SimpleNamespace(apply_chat_template=Mock(return_value=[1, 2]))
        with patch.dict(sys.modules, {"datasets": datasets}):
            stream, sources = build_rest_tokens(tokenizer, revisions)
        self.assertEqual(stream, [1, 2] * 3)
        self.assertEqual(sources[math_name], dict(split="train", revision="math-sha", rows=2))
        datasets.get_dataset_config_names.assert_called_once_with(math_name, revision="math-sha")
        self.assertEqual(datasets.load_dataset.call_args_list, [
            call(gsm_name, "main", split="train", revision="gsm-sha"),
            call(math_name, "algebra", split="train", revision="math-sha"),
            call(math_name, "geometry", split="train", revision="math-sha"),
        ])

    def test_rest_search_matches_brute_force(self):
        import random
        from related_baselines import RestDatastore, suffix_array
        rng = random.Random(1)
        data = [rng.randrange(6) for _ in range(400)]
        sa = suffix_array(data)
        self.assertEqual(sa.tolist(), sorted(range(len(data)), key=lambda i: data[i:]))
        store = RestDatastore(data)
        for _ in range(30):
            q = [rng.randrange(6) for _ in range(rng.randrange(1, 5))]
            got = sorted(store.match(q).tolist())
            want = [i for i in range(len(data)) if data[i:i + len(q)] == q]
            self.assertEqual(got, want)
        paths = store.search([1, 2], choices=8)
        self.assertTrue(paths and all(len(p) <= 10 for p in paths))

    def test_token_recycling_template_and_update(self):
        from related_baselines import TR_TEMPLATE, TokenRecyclingProposer
        self.assertEqual(len(TR_TEMPLATE), 80)
        tr = TokenRecyclingProposer(20)
        tr.observe([], [(3, [4, 5, 6, 7, 8, 9, 10, 11])])
        paths = tr.propose([1, 3], 16)
        self.assertIn((4,), paths)
        self.assertIn((5,), paths)
        self.assertEqual(len(paths), 80)

    def test_related_arms_match_target_only_p(self):
        import shutil
        if not (shutil.which("cmake") and shutil.which("ninja")):
            self.skipTest("cmake/ninja not available for the SuffixDecoding core")
        from related_baselines import RestDatastore, RestProposer
        from transformers import Qwen2Config, Qwen2ForCausalLM
        torch.manual_seed(11)
        cfg = Qwen2Config(vocab_size=40, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                          num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=256, eos_token_id=39)
        cfg._attn_implementation = "sdpa"
        q, p = Qwen2ForCausalLM(cfg).eval(), model(3)     # assistant has a smaller vocab, like Qwen 1.5B vs 7B
        # like Qwen2.5-7B's padded rows, the target never emits ids beyond the assistant's vocabulary
        p.lm_head.register_forward_hook(lambda m, i, o: o.index_fill(-1, torch.arange(40, 48), -1e4))
        q.generation_config.repetition_penalty = 1.05
        with TemporaryDirectory() as tmp:
            state = E.build_state("related", p, None, [[5, 8, 6, 9, 1, 2]], Path(tmp))
            rest = RestProposer(RestDatastore([5, 8, 6, 9, 5, 8, 6, 9, 1, 2, 3] * 4), fallback=1)
            infer = E.make_infer(q, p, {39}, 32, state, rest, measure=False)
            prompts = ([5, 8, 6, 9, 5, 8, 6, 9], [6, 9, 5, 8, 6, 9, 5, 8])
            with torch.inference_mode():
                for ids in prompts:
                    gold = decode_ar(p, ids, {39}, 32)["token_ids"]
                    for arm in E.RELATED:
                        F.HANDOFF.clear()
                        corpus = F.Index()
                        corpus.append([], gold + ids)
                        with self.subTest(arm=arm, prompt=ids[0]):
                            result = infer(ids, corpus, arm)
                            self.assertEqual(result["tokens"], gold)
            self.assertEqual(q.config.vocab_size, 40)
            self.assertEqual(q.generation_config.repetition_penalty, 1.05)
            self.assertEqual(len(state.suffix.history), 2)
            self.assertTrue(state.recycling.adj.any())
            # resume: a fresh state restored from the dump proposes the same drafts
            dumped = pickle.loads(pickle.dumps(state.dump()))
            again = E.build_state("related", p, None, [[5, 8, 6, 9, 1, 2]], Path(tmp))
            again.load(dumped)
            self.assertTrue((again.recycling.adj == state.recycling.adj).all())
            ctx = prompts[0] + gold[:5]
            state.suffix.start(prompts[0])
            again.suffix.start(prompts[0])
            self.assertEqual(state.suffix.propose(ctx, 16), again.suffix.propose(ctx, 16))

    def test_adaedl_threshold_update(self):
        h = F.Handoff(mode="adaedl")
        h.start_round()
        h.add_token((-.01, 5., .01))
        self.assertTrue(h.keep_drafting())
        h.add_token((-2., .1, 3.))
        self.assertFalse(h.keep_drafting())
        lam = h.lam
        h.observe_round(common=1, drafted=4, emitted=2, round_ms=1., verify_ms=1.)
        self.assertGreater(h.lam, lam)      # acceptance below 0.9 raises the threshold
        self.assertAlmostEqual(F.Handoff().load(h.state()).lam, h.lam)


class DrafterSuiteTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_suite_layout(self):
        arms, pairs = E.SUITES["drafter"]
        self.assertEqual(len(arms), 21)
        self.assertEqual(arms[0], "target_ar")
        self.assertEqual({E.drafter_of(a)[0] for a in arms[1:]}, {"q05", "q15", "q3"})
        from suffix_lab.assets import AR
        self.assertEqual(E.DRAFTERS["q15"][0], AR)    # the anchor is the pinned 1.5B
        self.assertNotIn("q15:fuse_qconf", arms)
        self.assertTrue(all(a in arms and b in arms for a, b in pairs))
        self.assertEqual(len(pairs), 20)
        self.assertEqual(E.drafter_of("fuse_stop"), (None, "fuse_stop"))
        self.assertEqual(E.drafter_of("q3:fixed2_stop"), ("q3", "fixed2_stop"))
        self.assertEqual(E.SUITE_CONFIG["main"], E.CONFIG)
        self.assertEqual(E.SUITE_CONFIG["drafter-main"], E.SUITE_CONFIG["main"])
        self.assertEqual(E.SUITE_CONFIG["drafter"], E.DRAFTER_CONFIG)
        self.assertEqual(E.SUITES["drafter-main"], E.SUITES["drafter"])
        self.assertEqual(E.GPU0_LAYERS["main"], 18)
        for slot in zip(*[E.arm_order(i, arms) for i in range(100)], strict=True):
            counts = Counter(slot)
            self.assertEqual(set(counts), set(arms))
            self.assertLessEqual(max(counts.values()) - min(counts.values()), 1)

    def test_new_prompts_are_disjoint_from_every_earlier_run(self):
        config = json.loads(E.DRAFTER_CONFIG.read_text())
        full = json.loads(E.CONFIG.read_text())
        old = json.loads((ROOT/"configs/retrieval_ouro_200.json").read_text())
        hist = config["historical"]
        self.assertEqual(config["historical_sha256"],
                         __import__("hashlib").sha256(json.dumps(hist, sort_keys=True).encode()).hexdigest())
        for domain, size in config["dataset_sizes"].items():
            ids = config[domain]
            self.assertEqual(len(ids), 50)
            self.assertEqual(len(set(ids)), 50)
            self.assertTrue(all(0 <= i < size for i in ids))
            for earlier in (hist[domain], full[domain], full["historical"][domain], old[domain]):
                self.assertFalse(set(ids) & set(earlier))
            self.assertTrue(set(full[domain]) <= set(hist[domain]))

    def test_swap_suites_use_their_selected_prompt_plans(self):
        class Tok:
            def apply_chat_template(self, messages, **_):
                return [len(messages[0]["content"])]

        class Data(list):
            pass

        def fake_load(path, **_):
            data = Data([{"problem": f"m{i}", "question": f"g{i}"} for i in range(500 if "MATH" in path else 1319)])
            return data

        with patch.dict(sys.modules, datasets=SimpleNamespace(load_dataset=fake_load)):
            for suite, per_domain in (("drafter", 50), ("drafter-main", 100)):
                config_path = E.SUITE_CONFIG[suite]
                prompts = E.plan(Tok(), {"HuggingFaceH4/MATH-500": "x", "openai/gsm8k": "y"}, set(), config_path)
                self.assertEqual(E.PROMPTS_PER_DOMAIN[suite], per_domain)
                self.assertEqual(Counter(p["dataset"] for p in prompts), {"math500": per_domain, "gsm8k": per_domain})
                config = json.loads(config_path.read_bytes())
                pairs = zip(config["math500"], config["gsm8k"], strict=True)
                expected = [name for a, b in pairs for name in (f"math500:{a}", f"gsm8k:{b}")]
                self.assertEqual([p["id"] for p in prompts], expected)

    def test_drafter_report_handles_empty_checkpoint(self):
        for suite in E.DRAFTER_SUITES:
            with self.subTest(suite=suite), TemporaryDirectory() as tmp:
                planned = 2 * E.PROMPTS_PER_DOMAIN[suite]
                manifest = dict(revision="d" * 40, suite=suite, arms=list(E.DRAFTER_ARMS),
                                prompts=list(range(planned)))
                out = Path(tmp)
                E.write_results(out, manifest, [], paired)
                _, _, result, md = build(out/E.ARCHIVE)
                self.assertEqual((result["completed"], result["planned"]), (0, planned))
                self.assertFalse(result["complete"])
                self.assertEqual(set(result["predictions"].values()), {"chưa đủ dữ liệu"})
                self.assertIn("Chưa có câu nào hoàn thành.", md)
                self.assertIn("mismatches.csv", tables(result))

    def test_drafter_arms_are_lossless_and_keep_separate_handoffs(self):
        p = model(3)
        drafters = {"q05": model(5), "q15": model(7), "q3": model(9)}
        ids = [5, 8, 6, 9, 5, 8, 6, 9]
        infer = E.make_infer(None, p, {47}, 32, E.RunState(), measure=False, drafters=drafters)
        F.HANDOFF.clear()
        with torch.inference_mode():
            gold = decode_ar(p, ids, {47}, 32)["token_ids"]
            for arm in E.DRAFTER_ARMS:
                corpus = F.Index()
                corpus.append([], gold * 2 + ids)
                with self.subTest(arm=arm):
                    result = infer(ids, corpus, arm)
                    self.assertEqual(result["tokens"], gold)
                    self.assertGreater(result["counts"]["rounds"], 0)
        for d in ("q05", "q15", "q3"):
            for b in ("fuse_static", "fuse_stop", "fixed2_stop") + (("fuse_qconf",) if d != "q15" else ()):
                self.assertIn(f"{d}:{b}", F.HANDOFF)
        self.assertIsNot(F.HANDOFF["q05:fuse_stop"], F.HANDOFF["q3:fuse_stop"])
        self.assertEqual(F.HANDOFF["q3:fuse_static"].mode, "static")

    def test_drafter_report_checks_predictions(self):
        arms = list(E.DRAFTER_ARMS)
        speed = {"w32_backoff": 1., "fuse_only": 1.05, "fuse_static": 1.2, "fuse_qconf": 1.21, "fuse_stop": 1.21,
                 "fixed2": 1.12, "fixed2_stop": 1.28}
        stop_scale = {"q05": 1., "q15": 1.03, "q3": 1.08}

        def counts(arm, i):
            drafter, base = E.drafter_of(arm)
            if drafter is None:
                return dict(wall_ms=3000. + i, rounds=10, accepted=0)
            s = speed[base] * (stop_scale[drafter] if "stop" in base or "static" in base or "qconf" in base else 1.)
            calls, nodes = 40. + i, 300. + 3 * i
            rounds = 12 + i % 3
            draft_tokens = 8 * rounds
            q = 30. * calls + .1 * nodes
            v = 60. * rounds + 1.7 * draft_tokens
            return dict(wall_ms=(q + v + 150 + .2 * rounds) / s * 1.0, draft_ms=q / s, verify_ms=v / s,
                        rounds=rounds, draft_forwards=calls / s, q_fill_calls=0, q_candidate_nodes=nodes / s,
                        draft_tokens=draft_tokens, verifier_branch_nodes=0, accepted=draft_tokens // 2)

        rows = []
        for i in range(12):
            domain = "math500" if i % 2 == 0 else "gsm8k"
            runs = {a: dict(tokens=[7, 8], counts=counts(a, i), rounds=[]) for a in arms}
            rows.append(dict(id=f"{domain}:{i}", dataset=domain, index=i, order=arms, runs=runs,
                             exact={a: True for a in arms}, mismatch={}))
        manifest = dict(revision="d" * 40, suite="drafter", arms=arms, prompts=[r["id"] for r in rows],
                        baselines=dict(drafters={"q05": dict(model="Qwen/Qwen2.5-0.5B-Instruct"),
                                                 "q15": dict(model="Qwen/Qwen2.5-1.5B-Instruct"),
                                                 "q3": dict(model="Qwen/Qwen2.5-3B-Instruct")}))
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"r.zip"
            with ZipFile(path, "w") as zf:
                zf.writestr("manifest.json", json.dumps(manifest))
                for r in rows:
                    zf.writestr(f"rows/{r['index']:04d}.json", json.dumps(r))
            _, _, result, md = build(path)
        self.assertEqual(result["suite"], "drafter")
        self.assertEqual(set(result["predictions"]), {"P0", "P1", "P2", "P3", "P4"})
        self.assertEqual(result["predictions"]["P0"], "đạt")
        self.assertNotIn("fuse_qconf", result["drafters"]["q15"]["cost"]["held_out"])
        self.assertIn("## Qwen/Qwen2.5-1.5B-Instruct", md)
        self.assertAlmostEqual(result["drafters"]["q3"]["stop_gain"]["speedup"], 1.21 * 1.08 / 1.05, places=3)
        self.assertAlmostEqual(result["cross"]["stop_gain_q3_over_q05"]["value"], 1.08, places=3)
        self.assertEqual(result["predictions"]["P2"], "đạt")
        self.assertIn("## Qwen/Qwen2.5-3B-Instruct", md)
        self.assertIn("## Dự đoán đăng ký trước", md)
        self.assertIsNotNone(result["drafters"]["q05"]["cost"])
        self.assertTrue(result["complete"])

        _, _, partial, partial_md = build_drafter(manifest, rows[:2])
        self.assertFalse(partial["complete"])
        self.assertEqual(partial["completed"], 2)
        self.assertEqual(set(partial["predictions"].values()), {"chưa đủ dữ liệu"})
        self.assertIn("sau khi hoàn thành đủ", partial_md)
        self.assertIn("arms_all.csv", tables(partial))

        _, _, main, main_md = build_drafter(dict(manifest, suite="drafter-main"), rows)
        self.assertTrue(main["complete"])
        self.assertEqual(set(main["predictions"]), {"P1", "P2", "P3", "P4"})
        self.assertIn("200 câu của Main", main_md)


class ThresholdStudyTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_suite_layout(self):
        arms, pairs = E.SUITES[E.TAU_SUITE]
        self.assertEqual(len(arms), 25)
        self.assertEqual(E.SUITE_CONFIG[E.TAU_SUITE], E.DRAFTER_CONFIG)
        self.assertEqual(E.PROMPTS_PER_DOMAIN[E.TAU_SUITE], 50)
        self.assertEqual(E.GPU0_LAYERS[E.TAU_SUITE], 16)
        self.assertIn(E.TAU_SUITE, E.MODEL_SUITES)
        self.assertTrue(all(a in arms and b in arms for a, b in pairs))
        self.assertEqual({F.ARMS[b].stop_tau for b in E.TAU_STATIC}, set(E.TAU_STATIC.values()))
        self.assertEqual(F.ARMS["fuse_full"].stop, "cost_full")
        # existing suites keep their arms, so their checkpoints stay resumable
        self.assertEqual(len(E.SUITES["drafter"][0]), 21)
        self.assertEqual(E.GPU0_LAYERS["main"], 18)
        for slot in zip(*[E.arm_order(i, arms) for i in range(100)], strict=True):
            counts = Counter(slot)
            self.assertLessEqual(max(counts.values()) - min(counts.values()), 1)

    def test_cost_full_charges_verify_time_and_learns_its_slope(self):
        h = F.Handoff(mode="cost_full")
        self.assertEqual(h.b_p, F.B_P_PRIOR)
        for i in range(80):
            drafted = 2 + i % 14
            h.observe_round(common=drafted, drafted=drafted, emitted=drafted + 1, round_ms=200., verify_ms=60. + 2.5 * drafted)
        self.assertAlmostEqual(h.b_p, 2.5, places=3)
        h.survival, h.ybar, h.rate, h.q_ms = .6, 2.5, .04, 35.
        cost = F.Handoff(mode="cost").load(dict(h.state(), mode="cost"))
        self.assertTrue(cost.keep_drafting())             # .6 * 2.5 = 1.5 >= .04 * 35 = 1.4
        self.assertFalse(h.keep_drafting())               # 1.5 < .04 * (35 + 2.5 * 2.5) = 1.65
        again = F.Handoff().load(h.state())
        self.assertEqual((again.mode, again.b_p, again.reg), ("cost_full", h.b_p, h.reg))
        self.assertNotIn("b_p", F.Handoff(mode="cost").state())   # other modes keep their saved state unchanged

    def test_threshold_arms_are_lossless(self):
        p = model(3)
        drafters = {"q05": model(5), "q15": model(7), "q3": model(9)}
        ids = [5, 8, 6, 9, 5, 8, 6, 9]
        infer = E.make_infer(None, p, {47}, 32, E.RunState(), measure=False, drafters=drafters)
        F.HANDOFF.clear()
        with torch.inference_mode():
            gold = decode_ar(p, ids, {47}, 32)["token_ids"]
            for arm in E.TAU_ARMS:
                corpus = F.Index()
                corpus.append([], gold * 2 + ids)
                with self.subTest(arm=arm):
                    self.assertEqual(infer(ids, corpus, arm)["tokens"], gold)
        self.assertEqual(F.HANDOFF["q3:fuse_full"].mode, "cost_full")
        self.assertEqual(F.HANDOFF["q05:fuse_t85"].tau, .85)
        self.assertIsNot(F.HANDOFF["q05:fixed2_full"], F.HANDOFF["q3:fixed2_full"])

    def test_report_scores_the_predictions(self):
        arms = list(E.TAU_ARMS)
        curve = {"q05": {"fuse_t40": .97, "fuse_static": 1., "fuse_t70": .99, "fuse_t85": .96},
                 "q15": {"fuse_t40": .96, "fuse_static": 1., "fuse_t70": 1.02, "fuse_t85": 1.},
                 "q3": {"fuse_t40": .94, "fuse_static": 1., "fuse_t70": 1.03, "fuse_t85": 1.04}}

        def speed(d, b):
            full = max(curve[d].values())
            return {**curve[d], "fuse_full": full, "fuse_stop": full / 1.03, "fixed2_stop": full / 1.03 * 1.05,
                    "fixed2_full": full * 1.06}[b]

        def counts(arm, i):
            d, b = E.drafter_of(arm)
            if d is None:
                return dict(wall_ms=9000. + i, rounds=10, accepted=0)
            s = speed(d, b)
            calls, nodes, rounds = 40. + i, 300. + 7 * (i % 4), 12 + i % 3
            tokens = (8 + i % 4) * rounds
            q, v = 30. * calls + .1 * nodes, 60. * rounds + 1.7 * tokens
            hedge = b.startswith("fixed2")
            return dict(wall_ms=(q + v + 150) / s, draft_ms=q, verify_ms=v, rounds=rounds, draft_forwards=calls,
                        q_fill_calls=0, q_candidate_nodes=nodes, draft_tokens=tokens,
                        verifier_branch_nodes=8 * rounds if hedge else 0, p_branch_wins=4 if hedge else 0,
                        p_branch_extra_committed=6 if hedge else 0, accepted=tokens // 2)

        rows = []
        for i in range(12):
            domain = "math500" if i % 2 == 0 else "gsm8k"
            runs = {a: dict(tokens=list(range(40)), counts=counts(a, i), rounds=[]) for a in arms}
            rows.append(dict(id=f"{domain}:{i}", dataset=domain, index=i, order=arms, runs=runs,
                             exact={a: True for a in arms}, mismatch={}))
        manifest = dict(revision="t" * 40, suite=E.TAU_SUITE, arms=arms, prompts=[r["id"] for r in rows])
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"r.zip"
            with ZipFile(path, "w") as zf:
                zf.writestr("manifest.json", json.dumps(manifest))
                for r in rows:
                    zf.writestr(f"rows/{r['index']:04d}.json", json.dumps(r))
            _, _, result, md = build(path)
        self.assertEqual(result["suite"], E.TAU_SUITE)
        D = result["drafters"]
        self.assertEqual([D[d]["best_tau"] for d in ("q05", "q15", "q3")], [.55, .70, .85])
        self.assertAlmostEqual(result["pooled_full_vs_stop"]["value"], 1.03, places=3)
        for key in ("T1", "T2", "T4", "T5"):
            self.assertEqual(result["predictions"][key], "đạt", key)
        self.assertIn(result["predictions"]["T3"], ("đạt", "không đạt"))
        tq = D["q15"]["tau"]
        self.assertAlmostEqual(tq["ms_per_q_call"], 30., places=1)
        self.assertAlmostEqual(tq["ms_per_draft_token"], 1.7, places=2)
        self.assertGreater(tq["tau_full"], tq["tau_q_only"])
        self.assertAlmostEqual(D["q3"]["hedge_full"]["speedup"], 1.06, places=3)
        self.assertIn("## Quét ngưỡng", md)
        self.assertIn("arms_all.csv", tables(result))
        _, _, partial, partial_md = build_tau(manifest, rows[:3])
        self.assertEqual(set(partial["predictions"].values()), {"chưa đủ dữ liệu"})
        self.assertIn("sau khi hoàn thành đủ", partial_md)


if __name__ == "__main__":
    unittest.main()
