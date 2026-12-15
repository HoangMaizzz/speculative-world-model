"""Order-4 next-token counts used by live drafting and CPU replay."""
from collections import Counter, defaultdict


class Index:
    def __init__(self):
        self.table = defaultdict(Counter)
        self.cache = {}

    def append(self, left, ids):
        ctx = list(left[-4:])
        for token in ids:
            for n in range(1, len(ctx)+1):
                k = tuple(ctx[-n:])
                self.table[k][token] += 1
                self.cache.pop(k, None)
            ctx = (ctx+[token])[-4:]

    def hits(self, ctx):
        for n in range(min(4,len(ctx)), 0, -1):
            k = ctx[-n:]
            if k not in self.table:
                continue
            if k not in self.cache:
                counts = self.table[k]
                den = sum(counts.values()) + 1
                self.cache[k] = [(token, count/den) for token,count in counts.most_common(8)]
            return n, self.cache[k]
        return 0, ()
