"""The replay of a store that changes (experiments/mimir_refresh_2026_12_31): prices against the decoder, selectors against their definitions."""
import ctypes as C
from itertools import product
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"scripts"), str(ROOT/"src"), str(ROOT/"experiments/mimir_refresh_2026_12_31")]

import mimir_packs as K  # noqa: E402
import mimir_selection as L  # noqa: E402
import refresh as R  # noqa: E402

NAMES = list(R.NAMES.values())


def toy(seed=0):
    rng = np.random.default_rng(seed)
    text = lambda n: rng.integers(5, 30, n).tolist()  # noqa: E731
    pools = [[(text(60), []) for _ in range(4)] for _ in range(3)]
    prompts = []
    for i in range(3):
        rounds, offset = [], 0
        for _ in range(5):
            draft = (pools[0][i][0][7*len(rounds):][:9] + text(2))[:10]
            rounds.append(dict(draft=draft, emitted=draft[:6] + [31], main_accepted=6, offset=offset))
            offset += 7
        prompts.append((str(i), text(12), rounds))
    return pools, prompts


def test_prices_are_those_of_the_decoder():
    pools, prompts = toy()
    got = R.price(pools, prompts, {1, 2}, NAMES, 3, [[(i, (0, 1, 2)) for i in range(3)]], 256)[0]
    s = L.Selection(K.lineup(*NAMES, costs=""), {1, 2}, 151936, [], extras=[[d for d, _ in p] for p in pools])
    want = []
    for i, (_, prompt, rounds) in enumerate(prompts):
        s.start(prompt)
        for r in rounds:
            calls = (C.c_int * s.K)(*[-1] * s.K)
            s.lib.ms_replay(s.h, L.ints(r["draft"]), len(r["draft"]), min(16, 256 - r["offset"]), calls, (C.c_int * s.K)())
            want.append([i, *calls])
            s.observe(r["draft"], r["main_accepted"], r["emitted"])
    assert got.tolist() == want and len({tuple(w[1:]) for w in want}) > 1


def test_a_source_is_read_where_it_is_put():
    pools, prompts = toy(1)
    jobs = [[(0, (0, 1, 2)), (1, (1, 0, 2)), (2, (0, 1, 2))], [(0, (1, 0, 2)), (1, (0, 1, 2)), (2, (1, 0, 2))]]
    a, b = R.price(pools, prompts, {1, 2}, NAMES, 3, jobs, 256)
    first, second = 1 + NAMES.index(R.NAMES["first"]), 1 + NAMES.index(R.NAMES["second"])
    assert (a[:, first] == b[:, second]).all() and (a[:, second] == b[:, first]).all() and (a[:, first] != a[:, second]).any()


def test_schedule():
    for j, blocks in ((0, (10, 8, 12, 10)), (1, (12, 10, 8, 10))):
        p = R.plan("refresh", j)
        assert tuple(sum(b == k for b, _ in p) for k in range(4)) == blocks
        assert [0 in held for _, held in p] == [b != 1 for b, _ in p]
        assert {held for _, held in R.plan("stable", j)} == {p[0][1]}
    s = R.streams()
    assert len(s) == 28 and len({i for x in s[:7] for i in x}) == 280


@pytest.fixture
def V():
    return np.random.default_rng(3).integers(1, 9, (30, 4)).astype(float)


def test_algorithm1_uses_the_probabilities_of_the_decoder(V):
    totals, spread, want = [0.]*4, 0., []
    for v in V:
        want.append(np.dot(L.probabilities(totals, spread), v))
        totals, spread = [a + b for a, b in zip(totals, v)], spread + (v.max() - v.min())**2
    assert np.allclose(R.algorithm1(V), want)


def test_selectors(V):
    assert np.isclose(R.fixed_share(V, 0., 0.), V.mean(1).sum())
    totals, want = np.zeros(4), 0
    for v in V:
        want, totals = want + v[totals.argmin()], totals + v
    assert R.leader(V) == want
    assert R.leader(V, np.arange(30)) == V[:, 0].sum()                      # nothing seen: the first policy
    one = np.repeat(V[:, :1], 4, 1)
    assert np.isclose(R.bandit(one, .03, .05, .001, 5), V[:, 0].sum())      # equal policies: nothing to choose
    clear = np.tile([[1., 4., 4., 4.]], (4000, 1))
    assert R.fixed_share(clear) < R.bandit(clear, .03, .05, .001, 20) < clear.mean(1).sum()


def test_oracle_against_all_sequences():
    V, request = np.random.default_rng(5).integers(1, 9, (10, 3)).astype(float), np.repeat(np.arange(5), 2)
    per = np.add.reduceat(V, np.arange(0, 10, 2))
    for n in range(4):
        assert R.oracle(V, request, n) == min(sum(per[t, k] for t, k in enumerate(s)) for s in product(range(3), repeat=5) if sum(a != b for a, b in zip(s, s[1:])) <= n)
