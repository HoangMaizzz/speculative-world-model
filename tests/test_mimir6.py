"""Scenario 6: the tuned fixed policy, MimirDraft with its score as a feature, the stop rule on the greedy chain, sessions 9-11, scoring."""
from collections import Counter, defaultdict
from dataclasses import replace
from functools import partial
import heapq
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"scripts"), str(ROOT/"src"), str(ROOT/"tests")]

import frontier_e2e_core as F  # noqa: E402
import kaggle_mimir as K  # noqa: E402
import mimir_engine as M  # noqa: E402
import mimir_score6 as S6  # noqa: E402
import mimir_session as X  # noqa: E402
import mimir_session5 as X5  # noqa: E402
from test_mimir import EOS, LIMIT, engine, one_thread, setting  # noqa: E402,F401
from test_mimir5 import MS  # noqa: E402

EASY = (-4., -.1438, -.9046, .5)       # the tiny random models are never sure of anything; without this every draft has one token


class Slow:
    """The tuned fixed policy from the numbers of the script, with plain dictionaries"""

    def __init__(self, documents):
        self.bank, self.old = self.table(), self.table()
        for d in documents:
            self.add(self.bank, [], d)

    @staticmethod
    def table():
        return defaultdict(dict)          # key -> {token: [count, time of the last occurrence]}

    def add(self, table, before, tokens):
        text = list(before)[-8:] + list(tokens)
        for i in range(len(text) - len(tokens), len(text)):
            for n in range(1, min(i, 8) + 1):
                e = table[tuple(text[i - n:i])]
                self.time = getattr(self, "time", 0) + 1
                e[text[i]] = [e.get(text[i], [0])[0] + 1, self.time]

    def start(self, prompt):
        self.history, self.tails, self.text = self.table(), [], list(prompt)
        self.add(self.history, [], prompt)

    def scores(self, ctx):
        w = Counter()
        sources = [(self.history, 1.), (self.bank, .2), (self.old, .25)] + [(t, 1.5 * .75**age) for age, t in enumerate(reversed(self.tails))]
        for table, prior in sources:
            n = next((n for n in range(min(len(ctx), 8), 0, -1) if tuple(ctx[-n:]) in table), 0)
            for m in range(n, 0, -1):
                e = table[tuple(ctx[-m:])]
                total = sum(c for c, _ in e.values())
                for token, (c, _) in sorted(e.items(), key=lambda x: (-x[1][0], -x[1][1]))[:8]:
                    w[token] += prior * 1.5**n * .6**(n - m) * c / (total + 1)
        total = sum(w.values())
        return {t: v / total for t, v in sorted(w.items(), key=lambda x: -x[1])[:16]}

    def build(self, ctx, depth, width=64):
        heap, out = [(-p, (t,)) for t, p in self.scores(ctx).items()] if depth > 0 else [], []
        heapq.heapify(heap)
        while heap and len(out) < width:
            value, path = heapq.heappop(heap)
            out.append(path)
            if len(path) < depth:
                for t, p in self.scores(list(ctx) + list(path)).items():
                    heapq.heappush(heap, (value * .85 * p, path + (t,)))
        return out

    def observe(self, draft, accepted, emitted):
        rejected = draft[accepted + 1:]
        rejected = rejected[:next((i for i, t in enumerate(rejected) if t in EOS), len(rejected))]
        if accepted < min(len(draft), len(emitted)) and rejected:
            t = self.table()
            self.add(t, self.text[-8:] + list(draft[:accepted + 1]), rejected)
            self.tails = (self.tails + [t])[-4:]
        self.add(self.old, self.text, draft)
        self.add(self.history, self.text, emitted)
        self.text += emitted


def test_tuned_policy_follows_the_numbers_of_the_script(setting):  # noqa: F811
    _, _, prompts, _, documents = setting
    e, slow, rng, nodes = engine(M.Config("tuned", width=64), documents), Slow(documents), np.random.default_rng(3), 0
    for _, _, prompt in prompts[:3]:
        e.start(prompt), slow.start(prompt)
        for _ in range(12):
            draft = rng.integers(0, 47, size=6).tolist()
            for i in range(3):
                ctx = (slow.text + draft[:i])[-8:]
                depth = int(rng.integers(1, 7))
                a, b = e.build(ctx, None, depth, 0, {}), slow.build(ctx, depth)
                assert len(a) == len(b) and len(set(a) - set(b)) <= 1, (a, b)      # equal scores may be cut in another order
                nodes += len(a)
            accepted = int(rng.integers(0, 6))
            emitted = draft[:accepted] + [int(rng.integers(0, 47))]
            accepted = next((i for i, (x, y) in enumerate(zip(draft, emitted)) if x != y), len(emitted))
            e.observe(tuple(draft), accepted, tuple(emitted)), slow.observe(draft, accepted, emitted)
    assert nodes > 1000


def test_the_extra_feature_starts_at_zero_and_is_learned(setting):  # noqa: F811
    q, p, prompts, gold, documents = setting
    plain, extra = (engine(M.Config(kind, width=64, lr=0., stop="", routing="fuse"), documents) for kind in ("mimir", "mimirx"))
    learned = engine(M.Config("mimirx", width=64, stop="", routing="fuse"), documents)
    assert len(extra.weights()) == len(plain.weights()) + 1 == 169 and extra.weights()[-1] == 0
    with torch.inference_mode():
        for pid, _, prompt in prompts:
            a, b, c = (M.run(q, p, prompt, e, EOS, LIMIT) for e in (plain, extra, learned))
            assert a["rounds"] == b["rounds"] and a["tokens"] == c["tokens"] == gold[pid]
    assert learned.weights()[-1] != 0


def test_every_policy_drafts_the_same_tokens(setting, monkeypatch):  # noqa: F811
    q, p, prompts, gold, documents = setting
    monkeypatch.setattr(F, "HAZARD_PRIOR", EASY)
    seen, stops = {}, 0
    draft_round = F.draft_round

    def spy(*a, **k):
        out = draft_round(*a, **k)
        seen.setdefault(name, []).append((out[0], sorted(out[1])))
        return out
    monkeypatch.setattr(F, "draft_round", spy)
    calls = {}
    with torch.inference_mode():
        for name, cfg in (M.SCENARIO6 | M.OLD_RULE).items():
            e, state = engine(cfg, documents), F.Handoff(mode=cfg.stop)
            for pid, _, prompt in prompts:
                out = M.run(q, p, prompt, e, EOS, LIMIT, state)
                assert out["tokens"] == gold[pid] and max(c[1] for c in out["calls"]) <= 64
                assert sum(c[0] for c in out["calls"]) == sum(len(r["draft"]) for r in out["rounds"])
                calls[name] = calls.get(name, 0) + len(out["calls"])
                stops += out["counts"].get("handoff_early", 0)
                assert not out["counts"].get("shadow_nodes") or cfg.stop == "cost"
            if cfg.stop == "token":
                assert state.w == list(EASY)
    chain = [seen[a] for a in S6.CHAIN]
    assert all(x == chain[0] for x in chain) and stops
    assert {len(d) for d, _ in chain[0]} >= {1, 2, 3} and any(b for _, b in chain[0])
    assert len({calls[a] for a in S6.CHAIN}) > 1       # the trees differ, only the drafts do not


def test_token_rule_cuts_at_the_first_token_below_the_threshold(setting, monkeypatch):  # noqa: F811
    """Replay of the rule from Q alone: draft greedily one token at a time and stop at the first S < TOKEN_TAU."""
    q, p, prompts, _, documents = setting
    monkeypatch.setattr(F, "HAZARD_PRIOR", EASY)
    e, state = engine(M.SCENARIO6["mimir64"], documents), F.Handoff(mode="token")
    with torch.inference_mode():
        out = M.run(q, p, prompts[0][2], e, EOS, LIMIT, state)
        for r in out["rounds"]:
            text, draft, S = list(prompts[0][2]) + out["tokens"][:r["offset"]], [], 1.
            while len(draft) < min(F.DRAFT, LIMIT - r["offset"]):
                lp = q(torch.tensor([text + draft])).logits[0, -1].float().log_softmax(-1).topk(8)
                draft.append(int(lp.indices[0]))
                S *= 1 - state.hazard(F.Handoff.features_of(draft[-1], lp.indices.tolist(), lp.values.tolist()))
                if S < F.TOKEN_TAU or draft[-1] in EOS:
                    break
            assert draft == list(r["draft"])


def test_the_old_rule_changes_nothing_but_the_rule():
    assert M.OLD_RULE["mimir64_cost"] == M.SPEED["mimir64"] and M.OLD_RULE["fixed64_cost"] == M.SPEED["fixed64"]
    for a, cfg in M.OLD_RULE.items():
        assert replace(cfg, **M.CHAIN) == M.SCENARIO6[a[:-5]]
    arms = X5.configs("llama6")
    assert arms["fixed32"] == M.SPEED["fixed32"] and len(arms) == 10 and X5.public_arms("llama6") == X5.public_arms("llama")
    assert tuple(X5.configs("holdout_cost")) == tuple(a for a in S6.RULED if a != "fixed32") and X5.workload("holdout_cost")[0] == X5.workload("holdout6")[0]


@pytest.mark.parametrize("name,number,count", [("holdout6", 9, 13), ("llama6", 10, 17), ("holdout_cost", 11, 6)])
def test_session_checks_drafts_and_resumes(setting, tmp_path, monkeypatch, name, number, count):  # noqa: F811
    import related_baselines as R
    q, p, prompts, gold, documents = setting
    monkeypatch.setattr(F, "HAZARD_PRIOR", EASY)
    monkeypatch.setattr(R, "RestProposer", partial(R.RestProposer, fallback=5))
    for arms in ("SPEED", "SCENARIO6", "OLD_RULE"):         # no clock in any decision
        monkeypatch.setattr(M, arms, {k: replace(v, stop="" if v.stop == "cost" else v.stop) for k, v in getattr(M, arms).items()})

    def go(folder, left):
        return X5.experiment(tmp_path/folder, name, prompts, documents[:26], EOS, q, p, LIMIT, left, tmp_path/"build")
    with torch.inference_mode():
        (tmp_path/"whole").mkdir(), (tmp_path/"cut").mkdir()
        assert go("whole", lambda: 1e9)
        left = iter([1e9] * 4 + [0.] * 99)
        assert not go("cut", lambda: next(left))
        for f in ("whole", "cut"):
            (tmp_path/f/"manifest.json").write_text(json.dumps(dict(setting=name, revision="r")))
        X.pack(tmp_path/"cut", X5.archive(name))
        assert K.find_resume(tmp_path/"cut", number) == tmp_path/f"cut/mimir_session{number}.zip"
        X.restore(tmp_path/"new", tmp_path/f"cut/mimir_session{number}.zip", (name, "state"))
        assert go("new", lambda: 1e9)
    one, two = ([json.loads(f.read_bytes()) for f in sorted((tmp_path/f/name).glob("*.json"))] for f in ("whole", "new"))
    for a, b, (pid, _, _) in zip(one, two, prompts, strict=True):
        assert set(a["runs"]) == {X.TARGET, *X5.public_arms(name), *X5.configs(name)} and len(a["runs"]) == count
        assert all(r["tokens"] == gold[pid] for r in b["runs"].values()) and not a["drafts"] and a["weights"] == b["weights"]
        assert set(a["weights"]) == {k for k in X5.configs(name) if k.startswith("mimir")}
    x = S6.summary(one, name)
    assert ("same_drafts" in x) == (name != "holdout_cost")
    assert name == "holdout_cost" or x["same_drafts"]["prompts_with_equal_drafts"] == 6 and {v["share"] for v in x["same_drafts"]["per_arm"].values()} == {1.}
    result = subprocess.run([sys.executable, str(ROOT/"scripts/mimir_score6.py"), str(tmp_path/"whole"), "--out", str(tmp_path/"scored")], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert len((tmp_path/"scored/per_prompt.csv").read_text().splitlines()) == 1 + 6 * count


CALLS = {"fixed64": 33, "tuned64": 30, "bucket64_drafts": 31.5, "mimir64": 30, "mimirx64": 29.4, "mimir64_cost": 28,
         "fixed32": 34, "fixed64_cost": 31, "tuned64_cost": 28, "mimirx64_cost": 27.6}
TIMES = {k: v for k, v in MS.items()} | {"fixed64": 2120., "tuned64": 2005., "bucket64_drafts": 2080., "mimir64": 2000., "mimirx64": 1980., "mimir64_cost": 1920.,
                                         "fixed32": 2010., "fixed64_cost": 2030., "tuned64_cost": 1925., "mimirx64_cost": 1905.}


def fake(name, ms, calls=CALLS, n=None):
    prompts, *_ = X5.workload(name)
    arms = [a for a in ms if a in (X.TARGET, *X5.public_arms(name), *X5.configs(name))]
    return [dict(id=i, dataset=d, outputs={}, drafts={}, order=arms, weights={},
                 runs={a: dict(tokens=[1] * 100, rounds=[dict(offset=0, draft=[1])], counts=dict(
                     wall_ms=ms[a] * (1 + k % 7 / 50), prefill_ms=40., verify_ms=900., draft_ms=900., draft_forwards=calls.get(a, 0) * (1 + k % 5 / 50), rounds=10)) for a in arms})
            for k, (i, d, _) in enumerate(prompts[:n])]


def test_verdicts():
    rows = fake("holdout6", TIMES)
    s = S6.score(dict(holdout6=(rows, None)))
    assert s["verdicts"] == {f"P{i}": True for i in range(152, 159)} and s["script_threshold"]["passed"]
    x = s["settings"]["holdout6"]
    assert x["table"]["mimir64"]["ms_per_target_call"] == 90 and x["ratios"]["mimirx64"]["all"]["tuned64"][0] == pytest.approx(2005/1980, abs=1e-3)
    assert "tinh chỉnh" in S6.markdown(s) and s["next"].startswith("Mọi")
    assert S6.score(dict(holdout6=(rows[:50], None)))["verdicts"] == {}
    slow = S6.score(dict(holdout6=(fake("holdout6", TIMES | {"tuned64": 1900., "suffix_decoding": 1990.}), None)))
    assert not slow["verdicts"]["P152"] and not slow["verdicts"]["P153"] and not slow["script_threshold"]["passed"]
    rows[0]["runs"]["tuned64"]["rounds"] = [dict(offset=0, draft=[2])]
    rows[0]["drafts"] = dict(tuned64=dict(reference_minus_other=.5))
    bad = S6.score(dict(holdout6=(rows, None)))
    assert not bad["verdicts"]["P156"] and "kiểm code" in bad["next"]
    both = S6.score(dict(holdout6=(fake("holdout6", TIMES), None), llama6=(fake("llama6", TIMES), None)))
    assert set(both["settings"]["llama6"]["ratios"]["mimir64"]["all"]) == {X.TARGET, *X5.public_arms("llama6"), *CALLS} - {"mimir64"}
    assert "Llama" in S6.markdown(both)


def test_verdicts_of_sessions_10_and_11():
    llama = TIMES | dict(token_recycling=3300., suffix_decoding=4400.)
    llama["suffix_decoding+mem_all"] = 4000.
    want = {f"P{i}" for i in (147, 148, 149, 150, 151, 159, 160, 161, 162, 163, 164)}
    s = S6.score(dict(llama6=(fake("llama6", llama), None)))
    assert s["verdicts"] == dict.fromkeys(want, True), s["verdicts"]
    for change, broken in ((dict(fixed32=2100.), {"P148"}), (dict(tuned64_cost=1980.), {"P161", "P162"}), (dict(tuned64=2100.), {"P160"}),
                           ({"suffix_decoding+mem_all": 3200.}, {"P150"}), (dict(mimirx64_cost=1960.), {"P162"}), (dict(hf_pld=2400.), {"P147", "P150", "P159"})):
        got = S6.score(dict(llama6=(fake("llama6", llama | change), None)))["verdicts"]
        assert {k for k, v in got.items() if not v} == broken, (change, got)
    cost = TIMES | {"suffix_decoding+mem_all": 1.64 * TIMES["mimir64_cost"]}
    s = S6.score(dict(holdout_cost=(fake("holdout_cost", cost), None)))
    assert s["verdicts"] == {f"P{i}": True for i in range(165, 169)} and "luật dừng cũ" in S6.markdown(s)
    assert not S6.score(dict(holdout_cost=(fake("holdout_cost", cost | dict(tuned64_cost=1990.)), None)))["verdicts"]["P165"]
    assert S6.score(dict(holdout_cost=(fake("holdout_cost", cost)[:40], None)))["verdicts"] == {}


def test_llama_session_hands_its_prompts_to_eagle(tmp_path):
    import eagle3_tune as T
    (tmp_path/"out/llama6").mkdir(parents=True)
    for i, r in enumerate(fake("llama6", TIMES)):
        (tmp_path/f"out/llama6/{i:03d}.json").write_text(json.dumps(r))
    (tmp_path/"out/manifest.json").write_text(json.dumps(dict(setting="llama6", revision="r", models=X5.workload("llama6")[3])))
    X5.export_for_eagle(tmp_path/"out", tmp_path/"hand", "llama6")
    _, suite = T.read_suite(tmp_path/"hand")
    assert len(suite) == 200 and K.SESSIONS[10][-1] == ("llama6",) and 10 in K.ACCESS
    assert set(json.loads((tmp_path/"hand/rows/000.json").read_text())["runs"]) == {X.TARGET, "mimir64", "mimir64_cost"}
