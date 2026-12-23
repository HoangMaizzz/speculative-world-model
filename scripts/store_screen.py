"""CPU screen for E1 (docs/E1_STORE_SCREEN.vi.md): which store is best on each workload, from logged drafts only.
usage: store_screen.py WORKLOAD OUT.csv      WORKLOAD in qwen_math qwen_code mt sum"""
from collections import deque
import csv
import json
from pathlib import Path
import sys
from zipfile import ZipFile

from packet_theory import jump
from retrieval_alignment_core import Index

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT/"experiments/archive"
CONFIGS = [("none", .75)] + [(s, w) for s in ("math", "code", "mixed") for w in (.25, .75, 2.25)]


def corpora():
    def docs(name):
        with ZipFile(ARCHIVE/name) as z:
            return list(map(json.loads, z.open("outputs.jsonl")))
    math = [d["output_tokens"] for d in docs("memory_corpus.zip") if d["dataset"] in ("math_train", "gsm8k_train")]
    code = [d["output_tokens"] for d in docs("memory_corpus_code.zip") if d.get("role") == "memory"]
    with ZipFile(ROOT/"experiments/specbench/specbench_checkpoint.zip") as z:
        seeds = json.loads(z.read("corpus_tokens.json"))["seeds"]
    return seeds, math, code


def traces(workload):
    """(id, prompt, run) in serving order, eos, output cap, whether outputs of earlier requests enter the store."""
    if workload in ("mt", "sum"):
        with ZipFile(ROOT/"experiments/specbench/specbench_checkpoint.zip") as z:
            manifest = json.loads(z.read("manifest.json"))
            rows = [json.loads(z.read(n)) for n in sorted(z.namelist()) if n.startswith("rows/")]
        return ([(f'{r["question_id"]}_{r["turn"]}', r["prompt_tokens"], r["runs"]["F11"]) for r in rows
                 if r["group"] == workload], set(manifest["eos"]), manifest["limit"], False)
    name, arm = {"qwen_math": ("placement", "fuse_only+mem_all"), "qwen_code": ("code", "fixed2_stop+mem_all")}[workload]
    with ZipFile(ARCHIVE/f"full_eval_results_{name}.zip") as z:
        manifest = json.loads(z.read("manifest.json"))
        rows = [json.loads(z.read(f"rows/{i:03d}.json")) for i in range(len(manifest["prompts"]))]
    return ([(p["id"], p["prompt_tokens"], r["runs"][arm]) for p, r in zip(manifest["prompts"], rows)],
            set(manifest["eos"]), manifest["max_new"], True)


def main(workload, out):
    seeds, math, code = corpora()
    banks = {}
    for name, docs in (("none", []), ("math", math), ("code", code), ("mixed", math + code)):
        banks[name] = Index()
        for doc in seeds + docs:
            banks[name].append((), doc)
    items, eos, limit, online = traces(workload)
    records = []
    for pid, prompt, run in items:
        context, history, recent = tuple(prompt), Index(), deque(maxlen=4)
        history.append((), context)
        calls, logged, draft_tokens = dict.fromkeys(CONFIGS, 0), 0, 0
        for rnd in run["rounds"]:
            draft, horizon = tuple(rnd["draft"]), min(16, limit - rnd["offset"])
            logged, draft_tokens = logged + rnd["q_packets"], draft_tokens + len(draft)
            suffix = [(s, 1.5 * .75**i) for i, s in enumerate(reversed(recent))]
            for store, weight in CONFIGS:
                i, sources = 0, [(history, 1.), (banks[store], weight)] + suffix
                while i < len(draft):
                    i = jump(context[-8:], draft, horizon, sources, i, exact=False)
                    calls[store, weight] += 1
            cut = rnd["main_accepted"] + 1
            tail = draft[cut:]
            tail = tail[:next((i for i, t in enumerate(tail) if t in eos), len(tail))]
            if tail:
                index = Index()
                index.append((context + draft[:cut])[-4:], tail)
                recent.append(index)
            history.append(context[-4:], rnd["emitted"])
            context += tuple(rnd["emitted"])
        if online:
            for bank in banks.values():
                bank.append((), run["tokens"])
        c = run["counts"]
        records.append(dict(prompt=pid, tokens=len(run["tokens"]), draft_tokens=draft_tokens, logged_calls=logged,
                            wall_ms=c["wall_ms"], draft_ms=c["draft_ms"], prefill_ms=c["prefill_ms"],
                            **{f"{s}@{w}": n for (s, w), n in calls.items()}))
    with open(out, "w", newline="") as f:
        writer = csv.DictWriter(f, list(records[0]))
        writer.writeheader()
        writer.writerows(records)


if __name__ == "__main__":
    main(*sys.argv[1:])
