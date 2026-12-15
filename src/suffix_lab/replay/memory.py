"""Count drafter Q packets on recorded drafts under different memories (CPU only).

Replay fixes the draft tokens, stopping point and committed output. In a live
run the stop policy and hedge inventory can change with the packet boundaries.

The target decodes greedily and the retrieval tree inside Q only checks Q's own greedy chain, so a logged run's
drafts do not depend on what the tree's memory holds: only the number of Q forward passes (packets) does. Replaying
the production W32 + soft backoff policy over the logged drafts therefore gives the exact packet count of any
memory configuration. With the production memory it must reproduce every logged `q_packets`; `replay` returns that
total, and callers check it against the log before trusting a counterfactual.

Memory sources, as in production: the request's own history (prompt + committed tokens, weight 1.0), the corpus
(seed documents + earlier outputs, weight 0.75) and the most recent rejected suffixes (weight 1.5 * 0.75**age).
"""

from collections import Counter, deque
import json
from pathlib import Path
from zipfile import ZipFile

from ..memory.index import Index
from ..decoding.tree_policy import ARMS, TreePolicy

POLICY = TreePolicy(ARMS["w32_backoff"])


def seed_documents(archive):
    """The 16 seed documents of the production corpus (8 per domain, in file order)."""
    docs, seen = [], Counter()
    with ZipFile(archive) as z:
        for doc in json.loads(z.read("retrieval_alignment_data.json"))["corpus"]:
            domain = doc["id"].split(":")[0]
            if seen[domain] < 8:
                docs.append(tuple(doc["token_ids"]))
                seen[domain] += 1
    if sorted(seen.values()) != [8, 8]:
        raise ValueError("Expected 8 seed documents per domain")
    return docs


def load_run(source, arm):
    """Logged rounds of one arm from a results ZIP or folder (manifest.json + rows/NNN.json)."""
    source = Path(source)
    if source.is_file():
        with ZipFile(source) as z:
            manifest = json.loads(z.read("manifest.json"))
            rows = [json.loads(z.read(f"rows/{i:03d}.json")) for i in range(len(manifest["prompts"]))]
    else:
        manifest = json.loads((source/"manifest.json").read_text())
        rows = [json.loads((source/f"rows/{i:03d}.json").read_text()) for i in range(len(manifest["prompts"]))]
    if [p["id"] for p in manifest["prompts"]] != [r["prompt"] for r in rows]:
        raise ValueError("Rows are out of order")
    data = []
    for plan, row in zip(manifest["prompts"], rows):
        run = row["runs"][arm]
        data.append(dict(id=plan["id"], dataset=plan.get("dataset"), pre=tuple(plan["prompt_tokens"]),
                         y=tuple(run["tokens"]), rounds=run["rounds"]))
    return manifest, data


def rejected_suffix(pre, y, rd, eos):
    """(context, tail) of the drafter's rejected suffix after a round, cut at EOS, as production stores it."""
    t, a, d = rd["offset"], rd["main_accepted"], tuple(rd["draft"])
    tail = d[a + 1:]
    tail = tail[:next((j for j, w in enumerate(tail) if w in eos), len(tail))]
    return (pre + y[:t] + d[:a + 1])[-4:], tail


def packets(prefix, draft, horizon, sources, eos, policy=POLICY):
    """Q packets needed to produce `draft`: each packet verifies the longest prefix of the remaining draft found
    in the tree, plus Q's own next token."""
    i = count = 0
    while i < len(draft):
        paths = policy.build((prefix + draft[:i])[-8:], sources, horizon - i - 1, len(prefix) + i - 1, Counter())
        j = i
        while j + 1 < len(draft) and draft[j] not in eos and draft[i:j + 1] in paths:
            j += 1
        count += 1
        i = j + 1
    return count


def replay(manifest, data, seeds, *, own_recent=4, cross=True, draft_limit=None, extra_docs=(), select=None,
           policy=POLICY, select_bank=None, validate_rounds=False):
    """Total Q packets of the logged drafts under one memory configuration.

    own_recent: how many recent rejected suffixes the request keeps (production 4).
    cross: whether earlier requests' outputs join the corpus (production True).
    extra_docs: documents added to the corpus before the stream starts.
    select: if given, a function request_index -> documents; the corpus of that request is then the seeds plus
            exactly those documents (earlier outputs join only through it).
    select_bank: if given, an object with for_prompt(prompt) -> index and add_output(prompt, tokens), used as
            the E2E memory suite uses memory_bank.SelectBank."""
    eos = set(manifest["eos"])
    limit = draft_limit or manifest["draft_length"]
    bank = Index()
    for doc in list(seeds) + [tuple(x) for x in extra_docs]:
        bank.append((), doc)
    total = 0
    for ri, ex in enumerate(data):
        if select_bank is not None:
            bank = select_bank.for_prompt(list(ex["pre"]))
        elif select is not None:
            bank = Index()
            for doc in seeds:
                bank.append((), doc)
            for doc in select(ri):
                bank.append((), tuple(doc))
        pre, y = ex["pre"], ex["y"]
        history = Index()
        history.append((), pre)
        recent = deque(maxlen=own_recent) if own_recent else None
        for rd in ex["rounds"]:
            t, draft = rd["offset"], tuple(rd["draft"])
            horizon = min(limit, manifest["max_new"] - t)
            prefix = pre + y[:t]
            sources = [(history, 1.0), (bank, 0.75)]
            if recent:
                for age, (ctx, tail) in enumerate(reversed(recent)):
                    ix = Index()
                    ix.append(ctx, tail)
                    sources.append((ix, 1.5 * 0.75 ** age))
            count = packets(prefix, draft, horizon, sources, eos, policy)
            if validate_rounds and count != rd["q_packets"]:
                raise AssertionError(f"{ex['id']} offset {t}: replay {count}, logged {rd['q_packets']}")
            total += count
            history.append(prefix[-4:], rd["emitted"])
            suffix = rejected_suffix(pre, y, rd, eos)
            if recent is not None and suffix[1]:
                recent.append(suffix)
        if select_bank is not None:
            select_bank.add_output(list(pre), list(y))
        elif select is None and cross:
            bank.append((), y)
    return total


def logged_packets(data):
    return sum(rd["q_packets"] for ex in data for rd in ex["rounds"])
