"""Run live retrieval packets and bounded verifier branches with causal KV."""

from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from heapq import heappop, heappush
from time import perf_counter

import torch

from consensus_tree_core import run as original_run, sync
from retrieval_alignment_core import Index, LiveTarget, ids_tensor, longest_prefix
from retrieval_tree_policy import ARMS as TREE_ARMS, TreePolicy

BASE = "w32_backoff"
WIDTH, DRAFT, EXTRA = 32, 16, 8
DECAY = .76


@dataclass(frozen=True)
class Arm:
    feedback: str = ""
    routing: str = ""


ARMS = {
    BASE: Arm(),
    "q_history": Arm("greedy"),
    "p_history": Arm("verified"),
    "p_correction": Arm("correction"),
    "q_p_correction": Arm("mixed"),
    "q_top4": Arm("top4"),
    "fuse_only": Arm(routing="fuse"),
    "roots": Arm(routing="roots"),
    "reuse": Arm(routing="reuse"),
    "fixed2": Arm(routing="fixed2"),
    "budgeted": Arm(routing="budgeted"),
    "top4_budgeted": Arm("top4", "budgeted"),
}
DEFAULT = tuple(ARMS)
BUDGET_PRESET = (BASE, "fuse_only", "roots", "fixed2", "budgeted", "q_top4", "top4_budgeted")


class Feedback:
    def __init__(self, mode):
        self.mode = mode
        self.primary = Index()
        self.correction = Index()

    def sources(self):
        items = [(self.primary, 1.5)] if self.mode else []
        if self.mode == "mixed":
            items.append((self.correction, 1.5))
        return items

    def observe(self, prefix, draft, emitted, common, rows, eos):
        if self.mode in ("greedy", "mixed"):
            self.primary.append(prefix[-4:], draft)
        if self.mode == "verified":
            self.primary.append(prefix[-4:], emitted)
        if self.mode in ("correction", "mixed") and common < min(len(draft), len(emitted)):
            token = emitted[common]
            if token not in eos:
                index = self.primary if self.mode == "correction" else self.correction
                index.append((prefix + draft[:common])[-4:], (token,))
        if self.mode != "top4":
            return
        for position, probabilities in enumerate(rows):
            key = (prefix + draft[:position])[-4:]
            for token, probability in list(probabilities.items())[:4]:
                count = max(1, round(probability * 10))
                for length in range(1, len(key) + 1):
                    short = key[-length:]
                    self.primary.table[short][token] += count
                    self.primary.cache.pop(short, None)


def compact(cache, base, rows):
    if rows != list(range(len(rows))):
        indices = {}
        for entries in (cache.key_cache, cache.value_cache):
            for layer in entries:
                if layer.device not in indices:
                    indices[layer.device] = torch.tensor([base + j for j in rows], device=layer.device)
                layer[..., base:base + len(rows), :].copy_(layer.index_select(2, indices[layer.device]))
    cache.crop(base + len(rows))


def packed(model, cache, physical_base, tokens, positions, ancestors, linear=False):
    kwargs = {}
    if not linear:
        mask = torch.full((len(tokens), cache.get_seq_length() + len(tokens)),
                          torch.finfo(model.dtype).min, dtype=model.dtype)
        mask[:, :physical_base] = 0
        for row, parents in enumerate(ancestors):
            mask[row, [physical_base + j for j in parents]] = 0
        kwargs = dict(attention_mask=mask[None, None].to(model.device),
                      position_ids=ids_tensor(model, positions))
    return model(ids_tensor(model, tokens), past_key_values=cache, use_cache=True, **kwargs).logits[0]


def verify(verifier, draft, branches, eos, remaining, counts):
    if not branches:
        result = verifier.verify(list(draft), eos, remaining)
        tokens = tuple(result["committed_tokens"])
        return tokens, min(len(tokens), result["accepted_draft"])
    branch_order = sorted(branches, key=lambda p: (len(p), p))
    order = [draft[:length] for length in range(1, len(draft) + 1)] + branch_order
    pending = tuple(verifier.pending)
    base = verifier.cache.get_seq_length()
    indices = {path: len(pending) + i for i, path in enumerate(order)}
    ancestors = [list(range(i + 1)) for i in range(len(pending))]
    positions = list(range(base, base + len(pending)))
    for path in order:
        ancestors.append(list(range(len(pending))) + [indices[path[:i]] for i in range(1, len(path) + 1)])
        positions.append(base + len(pending) + len(path) - 1)
    logits = packed(verifier.model, verifier.cache, base,
                    pending + tuple(path[-1] for path in order), positions, ancestors)
    predicted = logits.argmax(-1).tolist()
    keep = list(range(len(pending)))
    path = ()
    row = len(pending) - 1
    while len(path) < remaining:
        token = predicted[row] if row >= 0 else verifier.next_token
        path += (token,)
        if path not in indices:
            break
        row = indices[path]
        keep.append(row)
        if token in eos:
            break
    compact(verifier.cache, base, keep)
    accepted = len(keep) - len(pending)
    verifier.pending = list(path[accepted:])
    counts["p_tree_calls"] += 1
    return path, accepted


def shortlist(alternatives, continuations, eos):
    offers = [(value * DECAY**depth, position, token, depth)
              for value, position, token in sorted(alternatives, reverse=True)[:EXTRA]
              for depth, next_token in enumerate(continuations[position, token])
              if next_token not in eos]
    return sorted(offers, reverse=True)[:EXTRA]


def select_lanes(alternatives, continuations, horizon, eos, budgeted):
    # Only alternatives from earlier packets are visible here.
    ranked = sorted(alternatives, reverse=True)
    if budgeted:
        ranked = ranked[:EXTRA]
    offers = [(value * DECAY**(len(continuations[j, token]) - int(not budgeted)),
               j, token) for value, j, token in ranked
              if j + len(continuations[j, token]) < horizon
              and continuations[j, token][-1] not in eos]
    offers = sorted(offers, reverse=True)[:2]
    if budgeted and offers:
        scores = [v for v, *_ in shortlist(alternatives, continuations, eos)]
        scores = sorted(scores + [v for v, *_ in offers], reverse=True)
        cutoff = scores[min(EXTRA, len(scores)) - 1]
        offers = [offer for offer in offers if offer[0] >= cutoff]
    return offers


def reuse_branches(draft, alternatives, known, horizon, eos):
    queue = []
    for score, position, token in alternatives:
        path = draft[:position] + (token,)
        heappush(queue, (-score * (1.35 if path in known else 1), path))
    chosen = set()
    while queue and len(chosen) < EXTRA:
        score, path = heappop(queue)
        if path in chosen:
            continue
        chosen.add(path)
        if len(path) >= horizon:
            continue
        if path in known:
            token, decay = known[path], DECAY
        elif len(path) < len(draft):
            token, decay = draft[len(path)], .38
        else:
            continue
        if token not in eos:
            heappush(queue, (score * decay, path + (token,)))
    return chosen


def draft_round(q, cache, prefix, horizon, eos, sources, feedback, mode, policy, counts):
    base = cache.get_seq_length()
    trunk = prefix[base:]
    assert trunk
    anchors = list(range(len(trunk)))
    main = []
    draft = ()
    known = {}
    alternatives = []
    continuations = {}
    lane_rows = defaultdict(list)
    probabilities = []
    survival = 1.
    delayed = mode in ("fixed2", "budgeted")
    need_prob = feedback == "top4" or mode in ("roots", "reuse", "fixed2", "budgeted")

    while len(draft) < horizon and (not draft or draft[-1] not in eos):
        construction = perf_counter()
        start = len(draft)
        if not delayed and start:
            base = cache.get_seq_length()
            trunk = draft[-1:]
            anchors = [0]
            main = []
        offset = cache.get_seq_length() - base
        ranked = policy.build((prefix + draft)[-8:], sources, horizon - start - 1,
                              len(prefix) + start - 1, counts)
        lanes = select_lanes(alternatives, continuations, horizon, eos, mode == "budgeted") if delayed else []
        paths = sorted(ranked[:WIDTH-len(lanes)], key=lambda p: (len(p), p))
        root = draft[-1:] if delayed and start else trunk
        first = len(root)
        locations = {path: first + i for i, path in enumerate(paths)}
        tokens = root + tuple(p[-1] for p in paths)
        tokens += tuple(continuations[j, token][-1] for _, j, token in lanes)
        if delayed and start:
            ancestors = [anchors + main + [offset]]
            positions = [len(prefix) + start - 1]
            main.append(offset)
        else:
            ancestors = [list(range(i + 1)) for i in range(first)]
            positions = list(range(base, base + first))
        for path in paths:
            ancestors.append(anchors + main + [offset + locations[path[:i]] for i in range(1, len(path) + 1)])
            positions.append(len(prefix) + start + len(path) - 1)
        for i, (_, j, token) in enumerate(lanes, first + len(paths)):
            prior = lane_rows[j, token]
            ancestors.append(anchors + main[:j] + prior + [offset + i])
            positions.append(len(prefix) + j + len(prior))
        counts["q_build_ms"] += (perf_counter() - construction)*1000
        logits = packed(q, cache, base, tokens, positions, ancestors,
                        linear=not paths and not lanes and offset == 0)
        top1 = logits.argmax(-1).tolist()
        for i, (_, j, token) in enumerate(lanes, first + len(paths)):
            lane_rows[j, token].append(offset + i)
            continuations[j, token] += (top1[i],)
        path = ()
        used = []
        keep = anchors.copy()
        row = first - 1
        while len(draft) < horizon:
            used.append(row)
            token = top1[row]
            draft += (token,)
            path += (token,)
            if token in eos or len(draft) == horizon or path not in locations:
                break
            row = locations[path]
            main.append(offset + row)
            keep.append(row)
        if mode == "reuse":
            known.update({draft[:start] + path: top1[row] for path, row in locations.items()})
        if need_prob:
            raw = logits[used].float()
            values, ids = raw.topk(EXTRA if mode else 4, dim=-1)
            probs = (values - raw.logsumexp(dim=-1, keepdim=True)).exp().tolist()
            for j, (row_ids, row_probs) in enumerate(zip(ids.tolist(), probs, strict=True), start):
                row_prob = dict(zip(row_ids, row_probs, strict=True))
                probabilities.append(row_prob)
                if mode in ("roots", "reuse", "fixed2", "budgeted"):
                    for token, probability in row_prob.items():
                        if token != draft[j] and token not in eos:
                            alternatives.append((survival * probability, j, token))
                            continuations[j, token] = (token,)
                    survival *= max(row_prob.get(draft[j], .01), .01)**.55
        if not delayed:
            compact(cache, base, keep)
        else:
            assert len(main) == len(draft) - 1
        counts.update(draft_forwards=1, tree_nodes=len(paths), shadow_nodes=len(lanes),
                      q_packets_with_shadow=bool(lanes),
                      displaced_nodes=len(ranked)-len(paths), q_used_nodes=len(used)-1,
                      q_zero_hit=bool(paths) and len(used)==1)
        counts["peak_packet_cache_rows"] = max(counts["peak_packet_cache_rows"],
                                                cache.get_seq_length() - base)
    if mode == "reuse":
        branches = reuse_branches(draft, alternatives, known, horizon, eos)
    else:
        branches = {draft[:j] + continuations[j, token][:d+1]
                    for _, j, token, d in shortlist(alternatives, continuations, eos)}
    assert len(branches) <= EXTRA
    assert all(path[:-1] in branches or path[:-1] == draft[:len(path)-1] for path in branches)

    def commit(emitted, common):
        need = len(prefix) + len(emitted) - 1
        if not delayed:
            cache.crop(min(cache.get_seq_length(), len(prefix) + common, need))
            return
        keep = anchors + main[:min(common, len(emitted)-1)]
        if common < min(len(draft), len(emitted)-1):
            key = common, emitted[common]
            take = min(longest_prefix(continuations.get(key, ()), emitted[common:]),
                       len(emitted)-common-1, len(lane_rows[key]))
            keep += lane_rows[key][:take]
            counts["reused_shadow_kv"] += take
        compact(cache, base, keep)
        assert cache.get_seq_length() <= need
    return draft, branches, probabilities, commit


def run(q, p, prompt, corpus, eos, limit, name):
    cfg = ARMS[name]
    policy = TreePolicy(TREE_ARMS[BASE])
    if name == BASE:
        return original_run(q, p, list(prompt), corpus, eos, limit, "base", tree_width=WIDTH, policy=policy)
    sync()
    start = perf_counter()
    prefix = tuple(prompt)
    history = Index()
    recent = deque(maxlen=4)
    feedback = Feedback(cfg.feedback)
    history.append((), prefix)
    cache = q.model(ids_tensor(q, prefix[:-1]), use_cache=True).past_key_values
    verifier = LiveTarget(p, list(prefix))
    sync()
    tick = perf_counter()
    counts = Counter(prefill_ms=(tick-start)*1000)
    rounds = []
    while len(prefix) - len(prompt) < limit and prefix[-1] not in eos:
        offset = len(prefix) - len(prompt)
        remaining = limit - offset
        missing = prefix[cache.get_seq_length():]
        if not cfg.routing and len(missing) > 1:
            q.model(ids_tensor(q, missing[:-1]), past_key_values=cache, use_cache=True)
            counts["q_fill_calls"] += 1
        sources = [(history, 1.), (corpus, .75)]
        sources.extend((idx, 1.5*.75**age) for age, idx in enumerate(reversed(recent)))
        sources += feedback.sources()
        draft, branches, probs, commit = draft_round(q, cache, prefix, min(DRAFT, remaining), eos,
                                                     sources, cfg.feedback, cfg.routing, policy, counts)
        sync()
        drafted = perf_counter()
        emitted, accepted = verify(verifier, draft, branches, eos, remaining, counts)
        sync()
        verified = perf_counter()
        common = longest_prefix(draft, emitted)
        commit(emitted, common)
        if common < min(len(draft), len(emitted)):
            suffix = []
            for token in draft[common+1:]:
                if token in eos:
                    break
                suffix.append(token)
            if suffix:
                index = Index()
                index.append((prefix + draft[:common+1])[-4:], suffix)
                recent.append(index)
        stamp = perf_counter()
        feedback.observe(prefix, draft, emitted, common, probs, eos)
        counts["feedback_ms"] += (perf_counter()-stamp)*1000
        history.append(prefix[-4:], emitted)
        prefix += emitted
        assert verifier.cache.get_seq_length() + len(verifier.pending) == len(prefix)
        assert cache.get_seq_length() < len(prefix)
        counts.update(rounds=1, accepted=accepted, main_accepted=common,
                      branch_accepted=max(0, accepted-common), verifier_branch_nodes=len(branches),
                      p_branch_wins=accepted > common,
                      p_branch_extra_committed=max(0, len(emitted)-common-1) if accepted > common else 0,
                      draft_ms=(drafted-tick)*1000, verify_ms=(verified-drafted)*1000)
        rounds.append(dict(offset=offset, draft=draft, emitted=emitted, accepted=accepted,
                           main_accepted=common, branches=sorted(branches)))
        tick = perf_counter()
        counts["maintenance_ms"] += (tick-verified)*1000
    sync()
    counts["wall_ms"] = (perf_counter()-start)*1000
    return dict(tokens=list(prefix[len(prompt):]), counts=dict(counts), rounds=rounds)
