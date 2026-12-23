"""Packet map of the W32 tree on a fixed draft (docs/PACKET_THEORY.vi.md).

jump(i) = position reached by one drafter call started at position i of an already known draft.
exact=True scores tree nodes with rationals: float products can swap two nodes whose exact scores tie."""
from fractions import Fraction
from heapq import heappop, heappush

from retrieval_tree_policy import ARMS, edge_weights

SETTINGS = ARMS["w32_backoff"]


def jump(context, draft, horizon, sources, start, width=32, exact=True, children=6):
    prefix, depth, heap = tuple(context) + tuple(draft[:start]), horizon - start - 1, []
    number, decay = (Fraction, Fraction(17, 20)) if exact else (float, .85)

    def expand(path, mass):
        weights = edge_weights((prefix + path)[-8:], sources, SETTINGS)
        total = weights.total()
        for token, weight in weights.most_common(children):
            if weight > 0:
                heappush(heap, (-mass * number(weight) / number(total), path + (token,)))

    if depth > 0:
        expand((), number(1))
    end = start
    for _ in range(width):
        if not heap or end + 1 >= len(draft):
            break
        mass, path = heappop(heap)
        if path == tuple(draft[start:end + 1]):
            end += 1
        if len(path) < depth:
            expand(path, -mass * decay)
    return end + 1


def remaining(jumps):
    """V[i]: drafter calls left from position i when every packet follows this map."""
    value = [0] * (len(jumps) + 1)
    for i in range(len(jumps) - 1, -1, -1):
        value[i] = 1 + value[jumps[i]]
    return value


def packet_gains(base, other):
    """(position, length change, calls saved) for each packet of `other`, continuing with `base` after it."""
    value, i, out = remaining(base), 0, []
    while i < len(base):
        out.append((i, other[i] - base[i], value[base[i]] - value[other[i]]))
        i = other[i]
    return out
