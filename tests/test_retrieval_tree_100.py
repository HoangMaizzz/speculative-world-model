import ast
from collections import Counter, defaultdict
from heapq import heappop, heappush
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile
import sys
import unittest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
from benchmark_retrieval_tree_100 import ARCHIVE, compare, execute, restore, write_bundle
from retrieval_tree_policy import ARMS, Settings, TreePolicy, edge_weights
from retrieval_tree_replay import audit, compare_harvest, lost_key


def cpu_core():
    path = SCRIPTS / "retrieval_alignment_core.py"
    code = ast.parse(path.read_text(encoding="utf-8"))
    unit = ast.Module(body=[n for n in code.body if getattr(n,"name",None) in ("Index","tree")],type_ignores=[])
    scope = dict(Counter=Counter,defaultdict=defaultdict,heappop=heappop,heappush=heappush)
    exec(compile(unit,str(path),"exec"),scope)
    return scope["Index"],scope["tree"]


Index, tree = cpu_core()


class PolicyTests(unittest.TestCase):
    def test_native_parity_and_shorter_key(self):
        idx = Index()
        ctx = (1,2,3,4)
        for _ in range(2):
            idx.append(ctx,[5,6,7,8])
        for _ in range(8):
            idx.append(ctx[1:],[9,10,11,12])
        self.assertEqual(lost_key(ctx,[(idx,1.)],9),"shorter_key_shadowed")
        self.assertEqual(lost_key(ctx,[(idx,1.)],21),"missing_ngram")
        for width in (8,16,24,32):
            pol=TreePolicy(Settings(width=width))
            self.assertEqual(set(pol.build(ctx,[(idx,1.)],8,100,Counter())),tree(ctx,[(idx,1.)],width,8))
        weights=edge_weights(ctx,[(idx,1.)],ARMS["w16_backoff"])
        self.assertAlmostEqual(weights[9],4**4*.35*8/11)
        self.assertIn((9,),TreePolicy(ARMS["w16_backoff"]).build(ctx,[(idx,1.)],4,100,Counter()))

    def test_top1_observation_uses_node_own_prefix(self):
        ctx=(1,2,3,4,5,6,7,8)
        off=(ctx+(12,))[-8:]
        stats=Counter()
        pol=TreePolicy(ARMS["w32_backoff_rescue_all"])
        self.assertIsNone(pol.cache.candidate(off))
        pol.observe(ctx,[(11,),(12,)],[11,20,21],[0,1],0,2,stats)
        self.assertEqual(pol.cache.candidate(off),(21,1,True))
        self.assertEqual(stats["q_top1_off_path_rows"],1)
        candidate = pol.build(off,[],4,100,stats)
        self.assertIn((21,),candidate)
        self.assertEqual(stats["rescue_off_path_candidates"],1)

    def test_observe_arm_exports_without_changing_tree_weights(self):
        pol=TreePolicy(ARMS["w32_backoff_observe"],export=True)
        ctx=(1,2,3,4,5,6,7,8)
        stats=Counter()
        pol.observe(ctx,[(11,),(12,)],[11,20,21],[0,1],0,2,stats)
        self.assertEqual(pol.build(ctx,[],4,100,stats),[])
        self.assertEqual(pol.take_packets()[0]["top1"],[11,20,21])
        self.assertEqual(pol.take_packets(),[])

    def test_adaptive_curve_changes_budget(self):
        idx=Index()
        idx.append([],list(range(1,42)))
        ctx=(1,2,3,4)
        policy=TreePolicy(ARMS["adaptive_backoff"],[
            dict(cache_length=100,ms_by_width={"8":1.,"16":100.,"24":100.,"32":100.}),
            dict(cache_length=400,ms_by_width={"8":10.,"16":10.,"24":10.,"32":10.})])
        self.assertEqual(len(policy.build(ctx,[(idx,1.)],29,100,Counter())),8)
        self.assertGreater(len(policy.build(ctx,[(idx,1.)],29,400,Counter())),8)

    def test_harvest_coverage_uses_only_earlier_packets(self):
        ctx=(1,2,3,4,5,6,7,8)
        off=(ctx+(12,))[-8:]
        run=dict(rounds=[dict(packets=[
            dict(context=ctx,paths=[(11,),(12,)],top1=[11,20,21],keep=[0,1]),
            dict(context=off,paths=[],top1=[21],keep=[0])])])
        totals=compare_harvest(run)
        self.assertEqual((totals["root_probes"],totals["root_added_correct"]),(2,1))


class BenchmarkTests(unittest.TestCase):
    def test_replay_includes_fixed_width_and_backoff_controls(self):
        report = audit(Index,tree,[],[],Index(),set(),16)
        for arm in ("w16","w24","w32","w16_backoff","w32_backoff","context2"):
            self.assertIn(arm,report["totals"])
        self.assertNotIn("w32_backoff_rescue_all",report["totals"])

    def test_resume_uses_independent_online_corpora(self):
        arms=["w16","w32_backoff"]
        manifest={"arms":arms,"prompts":[dict(id="math500:0",dataset="math500",prompt_tokens=[1]),
                                        dict(id="gsm8k:0",dataset="gsm8k",prompt_tokens=[2])]}

        class Bank:
            def __init__(self):
                self.tokens=[]

            def append(self, left, tokens):
                self.tokens.append(tokens)

        def infer(ids, bank, arm):
            self.assertEqual(len(bank.tokens),ids[0]-1)
            token=ids[0]+(10 if arm=="w16" else 20)
            if bank.tokens:
                self.assertEqual(bank.tokens,[[token-1]])
            step = dict(offset=0,draft=[token],emitted=[token],accepted=1)
            return dict(tokens=[token],rounds=[step],
                        counts=dict(wall_ms=1.,draft_forwards=1,rounds=1,accepted=1))

        def paired(rows, base, arm):
            return len(rows)

        with TemporaryDirectory() as directory:
            out = Path(directory)/"original"
            restored = Path(directory)/"restored"
            for path in (out,restored):
                (path/"rows").mkdir(parents=True)
            def checkpoint(rows):
                write_bundle(out,manifest,{},rows,paired)
                raise InterruptedError
            with self.assertRaises(InterruptedError):
                execute(out,manifest,{arm:Bank() for arm in arms},infer,checkpoint)
            restore(restored,manifest,out/ARCHIVE)
            rows=execute(restored,manifest,{arm:Bank() for arm in arms},infer,lambda _:None)
            self.assertEqual(len(rows),2)
            self.assertFalse(rows[1]["comparisons"][arms[1]]["output_exact"])
            write_bundle(restored,manifest,{},rows,paired,dict(replay="complete"))
            with ZipFile(restored/ARCHIVE) as archive:
                self.assertTrue(json.load(archive.open("summary.json"))["replay_complete"])

    def test_compare_reports_q_difference_even_with_same_p_output(self):
        a=dict(tokens=[1,2],rounds=[dict(offset=0,draft=[1,8])])
        b=dict(tokens=[1,2],rounds=[dict(offset=0,draft=[1,9])])
        result=compare(a,b)
        self.assertTrue(result["output_exact"])
        self.assertFalse(result["exact_draft_trace"])
        self.assertEqual(result["first_draft_difference_offset"],0)


if __name__ == "__main__":
    unittest.main()
