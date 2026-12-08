"""Fixed-Q-trajectory diagnostics for the training-free tree benchmark."""

from collections import Counter, deque

from retrieval_tree_policy import ARMS, REPLAY_CONTROLS, RescueCache, TreePolicy, edge_weights


def lost_key(ctx, sources, token):
    key = ctx[-4:]
    any_key = in_longest = shortlisted = False
    for index, _ in sources:
        for n in range(1, len(key) + 1):
            any_key |= token in index.table.get(key[-n:], ())
        n, hits = index.hits(key)
        if n:
            in_longest |= token in index.table[key[-n:]]
        shortlisted |= any(other == token for other, _ in hits)
    if not any_key:
        return "missing_ngram"
    if not in_longest:
        return "shorter_key_shadowed"
    if not shortlisted:
        return "top8"
    weights = edge_weights(ctx, sources, ARMS["w16"])
    return "node_budget" if token in dict(weights.most_common(6)) else "top6"


def fixed_trajectory(index_factory, native_tree, plan, run, corpus, eos, limit, name, settings):
    prefix = tuple(plan["prompt_tokens"])
    recent, history, older = deque(), index_factory(), index_factory()
    history.append([], prefix)
    policy = TreePolicy(settings)
    stats = Counter()
    for step in run["rounds"]:
        draft = tuple(step["draft"])
        emitted = tuple(step["emitted"])
        accepted = step["accepted"]
        max_draft = min(16, limit - step["offset"])
        sources = [(history, 1.), (corpus, .75)]
        sources.extend((idx, 1.5 * .75**age) for age, (idx, _, _) in enumerate(reversed(recent)))
        if name == "all_prompt_suffix":
            sources.append((older, .75))
        start = 0
        while start < len(draft):
            ctx = (prefix + draft[:start])[-8:]
            depth = max_draft - start - 1
            if name == "w16":
                paths = native_tree(ctx[-4:], sources, 16, depth)
            else:
                paths = set(policy.build(ctx, sources, depth, len(prefix) + start - 1, stats))
            stop = start
            while stop < len(draft) and draft[stop] not in eos and draft[start:stop + 1] in paths:
                stop += 1
            assert stop < len(draft)
            zero_hit = bool(paths) and stop == start
            stats.update(draft_forwards=1, tree_nodes=len(paths), q_zero_hit=zero_hit,
                         q_used_nodes=stop-start, late_q_forwards=start > accepted)
            if name == "w16":
                if zero_hit and start == accepted < len(emitted) and emitted[start:start+1] in paths:
                    stats["zero_hit_p_root_in_tree"] += 1
                if stop + 1 < max_draft and draft[stop] not in eos:
                    reason = lost_key((prefix + draft[:stop])[-8:], sources, draft[stop])
                    stats["stop_" + reason] += 1
                    if zero_hit:
                        stats["zero_hit_" + reason] += 1
            if policy.cache is not None:
                for pos in range(start, stop + 1):
                    policy.cache.observe((prefix + draft[:pos])[-8:], draft[pos], False)
            start = stop + 1
        if accepted < min(len(draft), len(emitted)):
            tail = draft[accepted + 1:]
            tail = tail[:next((i for i, x in enumerate(tail) if x in eos), len(tail))]
            if tail:
                left = (prefix + draft[:accepted + 1])[-4:]
                idx = index_factory()
                idx.append(left, tail)
                if len(recent) == 4:
                    _, old_left, old_tail = recent.popleft()
                    if name == "all_prompt_suffix":
                        older.append(old_left, old_tail)
                recent.append((idx, left, tail))
        history.append(prefix[-4:], emitted)
        prefix += emitted
    if name == "w16":
        for key in ("draft_forwards", "tree_nodes", "q_zero_hit", "q_used_nodes"):
            if stats[key] != run["counts"].get(key, 0):
                raise ValueError(f"Baseline replay mismatch for {plan['id']}: {key}")
    return stats


def compare_harvest(run):
    """Measure novel correct predictions available before each observed forward."""
    greedy, all_nodes = RescueCache(), RescueCache()
    totals = Counter()
    for step in run["rounds"]:
        for packet in step.get("packets", ()):
            ctx, top1 = tuple(packet["context"]), packet["top1"]
            paths = [tuple(path) for path in packet["paths"]]
            keep = set(packet["keep"])
            row = packet["keep"][-1]
            probes = [(ctx, top1[0], "root")]
            if row:
                probes.append(((ctx + paths[row-1])[-8:], top1[row], "exit"))
            for key, token, split in probes:
                a, b = greedy.candidate(key), all_nodes.candidate(key)
                totals.update({split + "_probes": 1, split + "_greedy_correct": bool(a and a[0] == token),
                               split + "_all_correct": bool(b and b[0] == token),
                               split + "_added_correct": bool(b and b[0] == token and not (a and a[0] == token))})
            greedy.observe(ctx, top1[0], False)
            all_nodes.observe(ctx, top1[0], False)
            for i, path in enumerate(paths, 1):
                the_key = (ctx + path)[-8:]
                off_path = i not in keep
                all_nodes.observe(the_key, top1[i], off_path)
                if not off_path:
                    greedy.observe(the_key, top1[i], False)
    return totals


def audit(index_factory, native_tree, prompts, rows, seed_bank, eos, limit):
    control = {name: config for name, config in ARMS.items()
               if config.harvest == "none" and not config.adaptive}
    control.update(REPLAY_CONTROLS)
    totals = {name: Counter() for name in control}
    harvest = Counter()
    records = []
    for plan, row in zip(prompts, rows, strict=True):
        run = row["runs"]["w16"]
        stats = {}
        for name, settings in control.items():
            stats[name] = fixed_trajectory(index_factory, native_tree, plan, run, seed_bank, eos, limit, name, settings)
            totals[name].update(stats[name])
        if "w32_backoff_observe" in row["runs"]:
            stats["harvest"] = compare_harvest(row["runs"]["w32_backoff_observe"])
            harvest.update(stats["harvest"])
        records.append(dict(prompt=plan["id"], stats=stats))
        seed_bank.append([], run["tokens"])
    return dict(totals=totals, harvest=harvest, per_prompt=records)
