"""Properties proved in docs/PACKET_THEORY.vi.md, on random small stores and drafts."""
from collections import Counter
from pathlib import Path
import random
import sys

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/d) for d in ("src", "scripts")]
from packet_theory import SETTINGS, jump, packet_gains, remaining  # noqa: E402
from retrieval_alignment_core import Index  # noqa: E402
from retrieval_tree_policy import TreePolicy  # noqa: E402


def case(seed):
    rng = random.Random(seed)
    vocab, n = rng.choice((3, 5, 9)), rng.randint(2, 16)
    draft, context = [rng.randrange(vocab) for _ in range(n)], [rng.randrange(vocab) for _ in range(4)]
    stores = []
    for weight in (1., .75, 1.5):
        index = Index()
        for _ in range(rng.randint(1, 5)):
            text = [rng.randrange(vocab) for _ in range(rng.randint(3, 20))]
            if rng.random() < .5:
                text += (context + draft)[rng.randrange(n):][:8]
            index.append((), text)
        stores.append((index, weight))
    return tuple(context), tuple(draft), stores


def maps(context, draft, sources, **kw):
    return [jump(context, draft, 16, sources, i, **kw) for i in range(len(draft))]


def test_monotone_bounds_and_greedy_optimality():
    shorter = longer = 0
    for seed in range(250):
        context, draft, stores = case(seed)
        width = random.Random(seed).choice((2, 4, 8, 32))
        a, b = maps(context, draft, stores[:1], width=width), maps(context, draft, stores, width=width)
        wide = maps(context, draft, stores, width=2 * width)
        for m in (a, b, wide):
            assert all(x <= y for x, y in zip(m, m[1:]))                    # Lemma G0
        assert all(x <= y for x, y in zip(b, wide))
        assert remaining(wide)[0] <= remaining(b)[0]                        # Theorem G1
        gains = packet_gains(a, b)
        assert sum(g for *_, g in gains) == remaining(a)[0] - remaining(b)[0]
        for _, change, g in gains:                                          # Theorem G2
            assert -1 <= g <= 0 if change < 0 else 0 <= g <= change
            shorter, longer = shorter + (change < 0), longer + (change > 0)
        n, best = len(draft), [0] * (len(draft) + 1)
        for i in range(n - 1, -1, -1):
            best[i] = 1 + min(best[a[i]], best[b[i]])
        assert remaining([max(x, y) for x, y in zip(a, b)])[0] == best[0]   # Theorem G3
    assert shorter > 50 and longer > 50


def test_map_matches_the_production_tree():
    policy = TreePolicy(SETTINGS)
    for seed in range(80):
        context, draft, stores = case(seed)
        for i, end in enumerate(maps(context, draft, stores, exact=False)):
            paths, j = policy.build((context + draft[:i])[-8:], stores, 16 - i - 1, 0, Counter()), i
            while j + 1 < len(draft) and draft[i:j + 1] in paths:
                j += 1
            assert end == j + 1
