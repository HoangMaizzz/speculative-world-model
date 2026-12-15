"""Autoregressive generation on the target KV cache."""
from time import perf_counter

from .cached_target import CachedTarget


def decode_ar(model, prompt, eos, limit, *, check_finite=False):
    start = perf_counter()
    target = CachedTarget(model, prompt, check_finite=check_finite)
    tokens = [target.next_token]
    while len(tokens) < limit and tokens[-1] not in eos:
        tokens.extend(target.forward(tokens[-1:]))
    return dict(token_ids=tokens, wall_ms=1000 * (perf_counter() - start), forwards=len(tokens))
