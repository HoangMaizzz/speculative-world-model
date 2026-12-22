"""Check the proposed fixed-candidate oracle against exhaustive short paths."""
from itertools import product


def closed_form(eligible, w):
    ends = [0] + [i for i, ok in enumerate(eligible, 1) if not ok] + [len(eligible)+1]
    return sum((b-a+w)//(w+1) for a,b in zip(ends, ends[1:]))


def dp(eligible, w):
    # One token is always available as the bonus. At most w preceding tokens
    # can come from a chain. The final token is never needed as a tree node.
    n = len(eligible)+1
    cost = [0]*(n+1)
    for start in reversed(range(n)):
        cost[start] = 1 + min(cost[end] for end in range(start+1, min(n,start+w+1)+1)
                              if all(eligible[start:end-1]))
    return cost[0]


if __name__ == "__main__":
    cases = 0
    for n in range(1,13):
        for bits in product((False, True), repeat=n-1):
            for w in (0,1,2,3,4,6,8,16,32):
                assert closed_form(bits,w) == dp(bits,w), (bits,w)
                cases += 1
    print(cases, "passed")
