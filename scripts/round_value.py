"""Does the output store still save Q calls in rounds where it cannot help P? (post hoc, CPU, logged drafts only)

A round is "no opportunity" when P rejects the draft at position m and P's own token there is missing from the
candidate set (before the top-6 cut) of BOTH trees, with and without the store. No tree built by this retrieval
rule on the main draft can then make P accept more in that round.

Conditional replay: drafts are those logged by fixed2_fcost+mem_all (the arm with the store); both trees are counted
on the same drafts, so the stop rule is not re-run without the store. The two hedge nodes are not simulated.
"through" counts only packets that start at or before the reject position.
Idea and definition: external review of 23/12/2026 (measured there on fixed 16-token drafts).
usage: round_value.py OUT_DIR"""
from collections import deque
import csv
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"experiments/review_2026-12-17"))
from check_replay import Store, count_packets  # noqa: E402

ARM = "fixed2_fcost+mem_all"
SESSIONS = {"qwen_math": "m5/full_eval_results_M5.zip", "qwen_code": "m6/m5_code.zip", "llama_math": "m6/m5_llama.zip"}
FIELDS = ("rounds", "cold", "warm", "cold_through", "warm_through")


def corpora(name):
    def docs(archive):
        with ZipFile(ROOT/"experiments/archive"/archive) as z:
            return list(map(json.loads, z.open("outputs.jsonl")))
    if name == "qwen_math":
        with ZipFile(ROOT/"experiments/specbench/specbench_checkpoint.zip") as z:
            seeds = json.loads(z.read("corpus_tokens.json"))["seeds"]
        store = [d["output_tokens"] for d in docs("memory_corpus.zip") if d["dataset"] in ("math_train", "gsm8k_train")]
    else:
        rows = docs({"qwen_code": "memory_corpus_code.zip", "llama_math": "memory_corpus_llama.zip"}[name])
        seeds, store = ([d["output_tokens"] for d in rows if d.get("role") == role] for role in ("seed", "memory"))
    assert (len(seeds), len(store)) == (16, 3000)
    return seeds, store


def in_pool(key, token, sources):
    for store, _ in sources:
        k = key
        while k and k not in store.d:
            k = k[1:]
        if k and any(token == t for part in (k, k[1:]) if part and part in store.d for t, _ in store.scores(part)):
            return True
    return False


def replay(name):
    seeds, docs = corpora(name)
    with ZipFile(ROOT/"experiments"/SESSIONS[name]) as z:
        manifest = json.loads(z.read("manifest.json"))
        rows = [json.loads(z.read(f"rows/{i:03}.json")) for i in range(len(manifest["prompts"]))]
    eos, banks = set(manifest["eos"]), dict(warm=Store(), cold=Store())
    for arm, texts in (("warm", seeds + docs), ("cold", seeds)):
        for text in texts:
            banks[arm].extend((), text)
    for prompt, (info, row) in enumerate(zip(manifest["prompts"], rows, strict=True)):
        run, context = row["runs"][ARM], tuple(info["prompt_tokens"])
        history, recent = Store(), deque(maxlen=4)
        history.extend((), context)
        for index, rnd in enumerate(run["rounds"]):
            draft, m, out = tuple(rnd["draft"]), rnd["main_accepted"], rnd["emitted"]
            horizon = min(manifest["draft_length"], manifest["max_new"] - rnd["offset"])
            rejected = m < len(draft)
            suffix = [(s, 1.5 * .75**i) for i, s in enumerate(reversed(recent))]
            rec = dict(workload=name, prompt=prompt, round=index, draft=len(draft), accepted=m, logged=rnd["q_packets"])
            available = False
            for arm, bank in banks.items():
                sources = [(history, 1.), (bank, .75)] + suffix
                calls = count_packets(context[-4:], draft, horizon, sources, eos)
                rec[arm] = calls
                rec[arm + "_through"] = (count_packets(context[-4:], draft[:m+1], horizon, sources, eos)
                                         if m + 1 < len(draft) else calls)
                available |= rejected and in_pool((context + draft[:m])[-4:], out[m], sources)
            rec["group"] = "accepted" if not rejected else "opportunity" if available else "no_opportunity"
            yield rec
            tail = draft[m+1:]
            tail = tail[:next((i for i, t in enumerate(tail) if t in eos), len(tail))]
            if tail:
                store = Store()
                store.extend(context + draft[:m+1], tail)
                recent.append(store)
            history.extend(context, out)
            context += tuple(out)
        for bank in banks.values():
            bank.extend((), run["tokens"])


def pct(a, through=False):
    cold, warm = (a[..., 3], a[..., 4]) if through else (a[..., 1], a[..., 2])
    return 100 * (1 - warm / cold)


def summarize(records):
    prompts = max(r["prompt"] for r in records) + 1
    groups = ("no_opportunity", "opportunity", "accepted")
    table = np.zeros((prompts, 3, 5))
    for r in records:
        table[r["prompt"], groups.index(r["group"])] += [1] + [r[f] for f in FIELDS[1:]]
    weights = np.random.default_rng(20261223).multinomial(prompts, [1/prompts] * prompts, 10_000)
    boot, point = np.tensordot(weights, table, 1), table.sum(0)

    def ci(fn):
        lo, hi = np.percentile(fn(boot), [2.5, 97.5])
        return [round(float(v), 2) for v in (fn(point), lo, hi)]
    net = (point[:, 1] - point[:, 2]).sum()
    return dict(
        rounds={g: int(point[i, 0]) for i, g in enumerate(groups)},
        calls_no_opportunity=[int(point[0, 1]), int(point[0, 2])],
        logged_calls=sum(r["logged"] for r in records), replayed_calls=int(point[:, 2].sum()),
        rounds_matching_log_pct=round(100 * np.mean([r["logged"] == r["warm"] for r in records]), 1),
        saved_no_opportunity=ci(lambda a: pct(a[..., 0, :])),
        saved_no_opportunity_through_reject=ci(lambda a: pct(a[..., 0, :], True)),
        saved_all=ci(lambda a: pct(a.sum(-2))),
        no_opportunity_minus_other_rejected=ci(lambda a: pct(a[..., 0, :]) - pct(a[..., 1, :])),
        no_opportunity_minus_all_other=ci(lambda a: pct(a[..., 0, :]) - pct(a[..., 1:, :].sum(-2))),
        share_of_rounds_pct=round(100 * point[0, 0] / point[:, 0].sum(), 1),
        share_of_net_saving_pct=round(100 * (point[0, 1] - point[0, 2]) / net, 1),
        share_of_net_saving_through_pct=round(100 * (point[0, 3] - point[0, 4]) / net, 1))


def main(out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    summary, everything = {}, []
    for name in SESSIONS:
        records = list(replay(name))
        everything += records
        summary[name] = summarize(records)
        print(name, json.dumps(summary[name]), flush=True)
    (out/"summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    with (out/"rounds.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, list(everything[0]))
        writer.writeheader()
        writer.writerows(everything)


if __name__ == "__main__":
    main(*sys.argv[1:])
