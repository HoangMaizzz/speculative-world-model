"""Memory branch for EAGLE-3 (scripts/eagle_memory.py): retrieval and the tree edit."""

from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from eagle_memory import NgramMemory, append_chain, retrieve_chain  # noqa: E402


def test_longest_key_wins_and_min_key_stops():
    m = NgramMemory()
    m.add([1, 2, 3, 4, 1, 2, 9])
    assert m.top([7, 1, 2])[0] == 2 and m.top([7, 1, 2])[1] == {3: .5, 9: .5}
    assert m.top([3, 4, 1, 2]) == (4, {9: 1.})
    assert retrieve_chain([(m, 1.)], [3, 4, 1, 2], 3) == [9]      # after 9 only 1-token keys would hit: stop
    assert retrieve_chain([(m, 1.)], [5, 6], 3) == []
    other = NgramMemory()
    other.add([0, 1, 2, 3, 4, 5])
    # Same key length in both sources: weighted probabilities add up (3: 0.5*1 + 1*1 beats 9: 0.5*1).
    assert retrieve_chain([(m, 1.), (other, 1.)], [0, 1, 2], 1) == [3]


def test_incremental_add_matches_full_add():
    a, b = NgramMemory(), NgramMemory()
    seq = [3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5]
    a.add(seq)
    b.add(seq[:5])
    b.add(seq, start=5)
    assert all(dict(a.tables[n]) == dict(b.tables[n]) for n in range(1, 5))


def test_append_chain_builds_a_root_branch():
    draft = torch.tensor([[10, 11, 12]])
    indices = torch.tensor([[0, 1, -1], [0, 2, -1]])
    mask = torch.tensor([[[[1., 0, 0], [1, 1, 0], [1, 0, 1]]]])
    pos = torch.tensor([0, 1, 1])
    d, r, mm, p, row = append_chain(draft, indices, mask, pos, [20, 21, 22])
    assert d.tolist() == [[10, 11, 12, 20, 21, 22]] and row == 2
    assert p.tolist() == [0, 1, 1, 1, 2, 3]
    assert r.tolist() == [[0, 1, -1, -1], [0, 2, -1, -1], [0, 3, 4, 5]]
    assert mm[0, 0, :3, :3].equal(mask[0, 0]) and mm[0, 0, :3, 3:].sum() == 0
    assert mm[0, 0, 5].tolist() == [1, 0, 0, 1, 1, 1] and mm[0, 0, 3].tolist() == [1, 0, 0, 1, 0, 0]
    # Every node sees exactly its ancestors and itself: depth + 1 ones per row.
    assert (mm[0, 0].sum(-1) == p + 1).all()
    same = append_chain(draft, indices, mask, pos, [])
    assert same[0] is draft and same[4] is None
