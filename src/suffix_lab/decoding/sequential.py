"""Sequential Q proposal with optional retrieval and a legacy alignment policy."""
from collections import Counter, deque
from time import perf_counter

from .cached_target import CachedTarget
from .consensus import sync
from .retrieval import decode
from .tokens import longest_prefix
from .verifier import LiveTarget, ids_tensor
from .verdict import until_eos
from ..memory.index import Index


def clock():
    sync()
    return perf_counter()


def rollout(q, p, prompt, eos, limit, arm, corpus, selector, *, select=None, generate=None):
    retrieve = arm != "A"
    aligned = arm in ("C", "D")
    start = clock()
    prefix = list(prompt)
    qkv = q.model(ids_tensor(q, prefix[:-1]), use_cache=True).past_key_values
    v = LiveTarget(p, prefix) if aligned else CachedTarget(p, prefix)
    history, bank = Index(), deque(maxlen=4)
    if retrieve:
        history.append([], prompt)
    old = None
    steps, tokens, counts = [], [], Counter()
    tick = clock()
    counts["prefill_ms"] = 1000 * (tick - start)
    while len(tokens) < limit and (not tokens or tokens[-1] not in eos):
        remaining = limit - len(tokens)
        missing = prefix[qkv.get_seq_length():]
        assert missing
        if len(missing) > 1:
            q.model(ids_tensor(q, missing[:-1]), past_key_values=qkv, use_cache=True)
            counts["q_fill_calls"] += 1
        sources = [(history, 1.), (corpus, .75)] if retrieve else []
        sources.extend((s, 1.5 * .75 ** age) for age, s in enumerate(reversed(bank)))
        ready = aligned and old is not None
        draft, rows = decode(q, qkv, prefix[-4:], min(remaining, 16), eos, sources,
                             16 if retrieve else 0, counts, collect=ready)
        assert qkv.get_seq_length() == len(prefix) + len(draft) - 1
        drafted = clock()
        counts["draft_ms"] += 1000 * (drafted - tick)
        choice = select(rows, selector, prefix, draft, old, len(tokens), eos, True, False) if ready else None
        ranked = clock()
        counts["rank_ms"] += 1000 * (ranked - drafted)
        pos, branch, fork = 0, [], None
        if choice is not None:
            pos, root, _ = choice
            branch = [root]
            if arm == "D" and remaining > pos + 1:
                from transformers import DynamicCache

                fork = DynamicCache.from_legacy_cache(qkv.to_legacy_cache())
                fork.crop(len(prefix) + pos)
                tail, _ = generate(q, fork, root, min(3, remaining-pos-1), eos)
                branch.extend(tail)
        forked = clock()
        counts["regrow_ms"] += 1000 * (forked - ranked)
        if aligned:
            emitted, accepted, matched, gain, old = v.check(prefix, draft, branch, pos, eos, remaining, True)
        else:
            decision = v.verify(draft, eos, remaining)
            emitted = decision["committed_tokens"]
            accepted = min(decision["accepted_draft"], len(emitted))
            matched, gain = 0, 0
        verified = clock()
        counts["verify_ms"] += 1000 * (verified - forked)
        if matched:
            if fork is None:
                qkv.crop(len(prefix) + pos)
            else:
                qkv = fork
        qkv.crop(min(qkv.get_seq_length(), len(prefix) + accepted))
        reject = longest_prefix(draft, emitted)
        if retrieve and reject < min(len(draft), len(emitted)):
            suffix = until_eos(draft[reject+1:], eos, include=False)
            if suffix:
                index = Index()
                index.append(prefix[-4:] + draft[:reject+1], suffix)
                bank.append(index)
        if retrieve:
            history.append(prefix[-4:], emitted)
        steps.append(dict(offset=len(tokens), draft=draft, choice=choice, branch=branch,
                          accepted=accepted, matched=matched, extra=gain, emitted=emitted))
        prefix.extend(emitted)
        tokens.extend(emitted)
        assert v.cache.get_seq_length() + len(v.pending) == len(prefix)
        counts.update(rounds=1, accepted=accepted, eligible=int(ready), branches=int(bool(branch)),
                      branch_hits=int(matched > 0), branch_nodes=len(branch), extra=gain,
                      regrow_calls=max(0, len(branch)-1))
        tick = clock()
        counts["commit_ms"] += 1000 * (tick - verified)
    counts["wall_ms"] = 1000 * (clock() - start)
    return dict(tokens=tokens, counts=dict(counts), rounds=steps)
