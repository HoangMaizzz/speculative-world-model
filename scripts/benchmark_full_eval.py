"""Full paired evaluation on 100 new MATH-500 + 100 new GSM8K prompts (Kaggle T4 x2, greedy, fp16).

One run measures, on the same prompts and the same session:
  * reference and outside baselines: target-only greedy P, vanilla AR-AR speculative decoding (Q drafts
    16 tokens, no retrieval), Ouroboros gamma=4 with the phrase pool reset per prompt and kept across
    prompts (history reuse);
  * the retrieval-tree family: W32 + Soft Backoff and fuse_only;
  * stop rules on fuse_only: fixed draft length 8, a frozen hazard threshold (SpecDec++ form), a
    training-free Q-confidence threshold (prod p_top1, AdaEDL/SpecDec style) and the cost-aware handoff;
  * hedging: fixed2 lanes without a stop, runner-up roots + stop, fixed2 lanes + stop (the clean method),
    fixed2 lanes + confidence stop, and top4_budgeted_stop (previous best real run).
Every output is compared token by token with target-only P. For each mismatch the P logits at the
first differing position are stored, so near-ties can be told apart from logic errors. Thresholds and
hazard priors were tuned on the 100-prompt trace set, which is disjoint from these prompts."""

import argparse
from collections import Counter
from dataclasses import asdict
from hashlib import sha256
import io
import json
from pathlib import Path
import pickle
from random import Random
import sys
from time import perf_counter
from zipfile import ZIP_DEFLATED, ZipFile

from benchmark_online_corpus import DATA_SHA256, atomic, canonical, load_data
from benchmark_retrieval_tree_100 import first_difference, seed_index

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT/"configs/full_eval_200.json"
ARCHIVE = "full_eval_results.zip"
REFERENCE = "target_ar"
BASE = "w32_backoff"
SPECIAL = ("target_ar", "vanilla_sd", "ouro4_reset", "ouro4_hist")
FRONTIER = ("w32_backoff", "fuse_only", "fuse_len8", "fuse_static", "fuse_qconf", "fuse_stop",
            "fixed2", "roots_stop", "fixed2_stop", "fixed2_qconf", "top4_budgeted_stop")
ARMS = SPECIAL + FRONTIER
METHOD = "fixed2_stop"
PAIRS = (
    ("vanilla_sd", "w32_backoff"), ("ouro4_reset", "ouro4_hist"), ("ouro4_hist", "w32_backoff"),
    ("w32_backoff", "fuse_only"),
    ("fuse_only", "fuse_len8"), ("fuse_only", "fuse_static"), ("fuse_only", "fuse_qconf"),
    ("fuse_only", "fuse_stop"), ("fuse_len8", "fuse_stop"), ("fuse_static", "fuse_stop"),
    ("fuse_qconf", "fuse_stop"),
    ("fuse_only", "fixed2"), ("fixed2", "fixed2_stop"), ("fuse_stop", "roots_stop"),
    ("fuse_stop", "fixed2_stop"), ("roots_stop", "fixed2_stop"), ("fuse_qconf", "fixed2_qconf"),
    ("fixed2_qconf", "fixed2_stop"), ("fixed2_stop", "top4_budgeted_stop"),
    ("ouro4_hist", "fixed2_stop"), ("vanilla_sd", "fixed2_stop"))
COLUMNS = ("wall_ms", "prefill_ms", "draft_ms", "verify_ms", "maintenance_ms", "q_build_ms", "feedback_ms",
           "index_update_ms", "draft_forwards", "q_fill_calls", "rounds", "accepted", "main_accepted",
           "branch_accepted", "tree_nodes", "shadow_nodes", "q_candidate_nodes", "draft_tokens",
           "handoff_early", "verifier_branch_nodes", "p_branch_wins", "p_branch_extra_committed",
           "reused_shadow_kv", "draft_query_tokens", "draft_phrase_nodes", "accept_phrase",
           "verify_query_tokens", "peak_extra_gpu0_bytes", "peak_extra_gpu1_bytes")
OURO_BANK = "ouro4_hist_bank.pkl"


def arm_order(index):
    """Fixed shuffled order rotated by prompt position, so every arm runs in every slot equally often."""
    arms = list(ARMS)
    Random("full-eval-200-v1").shuffle(arms)
    rotation = index % len(arms)
    return arms[rotation:] + arms[:rotation]


def plan(tokenizer, datasets, excluded):
    from datasets import load_dataset

    config = json.loads(CONFIG.read_text())
    groups = []
    for domain, name in (("math500", "HuggingFaceH4/MATH-500"), ("gsm8k", "openai/gsm8k")):
        dataset = load_dataset(name, **({"name": "main"} if domain == "gsm8k" else {}), split="test",
                               revision=datasets[name])
        ids = config[domain]
        if len(ids) != 100 or len(set(ids)) != 100 or set(ids) & set(config["historical"][domain]):
            raise ValueError(f"{domain}: expected 100 distinct never-used IDs")
        if len(dataset) != config["dataset_sizes"][domain]:
            raise ValueError(f"{domain}: dataset size changed")
        group = []
        for i in ids:
            question = dataset[i]["question" if domain == "gsm8k" else "problem"]
            tokens = tokenizer.apply_chat_template([{"role": "user", "content": question}], tokenize=True,
                                                   add_generation_prompt=True)
            pid = f"{domain}:{i}"
            if pid in excluded:
                raise ValueError(f"Prompt overlaps the seed corpus or an earlier prompt set: {pid}")
            group.append(dict(id=pid, dataset=domain, prompt_tokens=tokens))
        groups.append(group)
    return [r for pair in zip(*groups, strict=True) for r in pair]


def p_choice(p, prompt, reference, other, position):
    """P logits at the first position where `other` leaves the target-only output."""
    import torch

    ids = torch.tensor([list(prompt) + list(reference[:position])], device=p.device)
    logits = p(ids, use_cache=False, logits_to_keep=1).logits[0, -1].float()
    top = logits.topk(5)
    ref, alt = reference[position], other[position]
    return dict(position=position, reference_token=ref, other_token=alt,
                top1=int(top.indices[0]), top2=int(top.indices[1]),
                top1_minus_top2=float(top.values[0] - top.values[1]),
                reference_minus_other=float(logits[ref] - logits[alt]),
                other_rank=int((logits > logits[alt]).sum()))


def compare_to_reference(rows_runs, prompt, diagnose):
    exact, diff, mismatch = {}, {}, {}
    reference = rows_runs[REFERENCE]["tokens"]
    for arm, run in rows_runs.items():
        position = first_difference(reference, run["tokens"])
        exact[arm], diff[arm] = position is None, position
        if position is not None and position < min(len(reference), len(run["tokens"])) and diagnose:
            mismatch[arm] = diagnose(prompt, reference, run["tokens"], position)
    return exact, diff, mismatch


def write_results(out, manifest, rows, paired, finished=False):
    groups = {"all": rows}
    groups.update({d: [r for r in rows if r["dataset"] == d] for d in ("math500", "gsm8k")})
    summary = dict(completed=len(rows), planned=len(manifest["prompts"]),
                   complete=len(rows) == len(manifest["prompts"]), finished=finished, groups={})
    for name, group in groups.items():
        if not group:
            continue
        arms = {}
        for arm in manifest["arms"]:
            counts, tokens = Counter(), 0
            for row in group:
                run = row["runs"][arm]
                counts.update({k: v for k, v in run["counts"].items()
                               if not k.startswith("peak_") and isinstance(v, (int, float))})
                tokens += len(run["tokens"])
            arms[arm] = dict(output_tokens=tokens, tokens_per_second=1000*tokens/counts["wall_ms"],
                             exact_vs_target=sum(row["exact"][arm] for row in group), counts=counts)
        contrasts = {}
        for base, arm in ([(REFERENCE, a) for a in manifest["arms"] if a != REFERENCE]
                          + [(BASE, a) for a in manifest["arms"] if a not in (BASE, REFERENCE)] + list(PAIRS)):
            same = [r for r in group if r["runs"][base]["tokens"] == r["runs"][arm]["tokens"]]
            contrasts[f"{arm}_vs_{base}"] = dict(all=paired(group, base, arm), exact_only=paired(same, base, arm),
                                                 exact_count=len(same))
        summary["groups"][name] = dict(arms=arms, comparisons=contrasts)
    buf = io.StringIO(newline="")
    import csv
    writer = csv.writer(buf)
    writer.writerow(["position", "prompt", "dataset", "arm", "order", "tokens", "exact_vs_target",
                     "first_difference_vs_target", "p_top1_minus_top2_at_difference", *COLUMNS])
    for row in rows:
        for order, arm in enumerate(row["order"]):
            run, diag = row["runs"][arm], row["mismatch"].get(arm, {})
            writer.writerow([row["position"], row["prompt"], row["dataset"], arm, order, len(run["tokens"]),
                             row["exact"][arm], row["first_difference"][arm], diag.get("top1_minus_top2", ""),
                             *(run["counts"].get(k, 0) for k in COLUMNS)])
    path = out/(ARCHIVE + ".tmp")
    with ZipFile(path, "w", ZIP_DEFLATED, compresslevel=3) as archive:
        archive.writestr("summary.json", json.dumps(summary, indent=2))
        archive.writestr("manifest.json", canonical(manifest))
        archive.writestr("per_prompt.csv", buf.getvalue())
        for extra in ("preflight.json", OURO_BANK):
            if (out/extra).is_file():
                archive.write(out/extra, extra)
        for row in rows:
            archive.writestr(f'rows/{row["position"]:03d}.json', canonical(row))
    path.replace(out/ARCHIVE)
    return summary


def restore(out, manifest, source):
    with ZipFile(source) as archive:
        if json.load(archive.open("manifest.json")) != manifest:
            raise ValueError("Resume ZIP belongs to a different experiment")
        done = json.load(archive.open("summary.json"))["completed"]
        for i in range(done):
            name = f"rows/{i:03d}.json"
            row = json.load(archive.open(name))
            path = out/name
            if path.exists() and json.loads(path.read_bytes()) != row:
                raise ValueError(f"Resume conflicts with {path}")
            if not path.exists():
                atomic(path, row)
        if OURO_BANK in archive.namelist() and not (out/OURO_BANK).exists():
            (out/OURO_BANK).write_bytes(archive.read(OURO_BANK))


def evaluate(out, manifest, banks, infer, paired, *, handoff=None, ouro=None, diagnose=None,
             deadline=None, clock=perf_counter):
    """Run or resume all prompts. `ouro` is a dict holding the shared Ouroboros pool under "bank";
    its pickled state is saved after every prompt together with the position it belongs to."""
    signature = sha256(canonical(manifest)).hexdigest()
    rows = []
    files = sorted((out/"rows").glob("*.json"))
    if [p.name for p in files] != [f"{i:03d}.json" for i in range(len(files))]:
        raise ValueError("Checkpoint rows must be a contiguous prefix")
    if ouro is not None and files and (out/OURO_BANK).is_file():
        saved = pickle.loads((out/OURO_BANK).read_bytes())
        if saved["position"] != len(files) - 1:
            raise ValueError("Ouroboros history pool does not match the checkpoint")
        ouro["bank"].token_map = saved["token_map"]
    elif ouro is not None and files:
        raise ValueError("Checkpoint lacks the Ouroboros history pool")
    for i, prompt in enumerate(manifest["prompts"]):
        path = out/"rows"/f"{i:03d}.json"
        if path.exists():
            row = json.loads(path.read_bytes())
            if (row["signature"], row["position"], row["prompt"], set(row["runs"])) != (
                    signature, i, prompt["id"], set(manifest["arms"])):
                raise ValueError(f"Incompatible checkpoint {path}")
            for arm, run in row["runs"].items():
                banks[arm].append([], run["tokens"])
            if handoff is not None:
                from frontier_e2e_core import Handoff
                for arm, state in row.get("handoff", {}).items():
                    handoff[arm] = Handoff().load(state)
            rows.append(row)
            continue
        if deadline is not None and clock() > deadline:
            write_results(out, manifest, rows, paired)
            print(f"Time budget reached after {len(rows)} prompts; resume from {out/ARCHIVE}", flush=True)
            return rows, False
        order = arm_order(i)
        runs = {}
        for arm in order:
            run = infer(prompt["prompt_tokens"], banks[arm], arm)
            counts = run["counts"]
            if not 0 < len(run["tokens"]) <= manifest["max_new"]:
                raise ValueError(f"Invalid output length: {prompt['id']} {arm}")
            start = perf_counter()
            banks[arm].append([], run["tokens"])
            counts["index_update_ms"] = 1000*(perf_counter()-start)
            counts["wall_ms"] += counts["index_update_ms"]
            runs[arm] = run
            print(f"{i+1}/{len(manifest['prompts'])} {prompt['id']} {arm} {counts['wall_ms']/1000:.2f}s "
                  f"Q={counts.get('draft_forwards', 0)} P={counts.get('rounds', 0)} tok={len(run['tokens'])}",
                  flush=True)
        exact, diff, mismatch = compare_to_reference(runs, prompt["prompt_tokens"], diagnose)
        row = dict(position=i, signature=signature, prompt=prompt["id"], dataset=prompt["dataset"], order=order,
                   runs=runs, exact=exact, first_difference=diff, mismatch=mismatch)
        if handoff:
            row["handoff"] = {arm: state.state() for arm, state in handoff.items()}
        if ouro is not None:
            atomic_bytes(out/OURO_BANK, pickle.dumps(dict(position=i, token_map=ouro["bank"].token_map)))
        atomic(path, row)
        rows.append(row)
        if len(rows) % 5 == 0 or len(rows) == len(manifest["prompts"]):
            write_results(out, manifest, rows, paired)
    write_results(out, manifest, rows, paired, finished=True)
    return rows, True


def atomic_bytes(path, data):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(path)


def make_infer(q, p, eos, limit, data, ouro, measure=True):
    """One callable for every arm; all timings include prefill and are GPU-synchronised."""
    import torch
    from benchmark_dllm_ar32 import CachedTarget
    from benchmark_retrieval_alignment import rollout
    from consensus_tree_core import sync
    from frontier_e2e_core import Index, run
    from ouro_qwen import ouroboros_rollout

    def target_ar(prompt, limit):
        sync()
        start = perf_counter()
        target = CachedTarget(p, list(prompt))
        sync()
        prefilled = perf_counter()
        tokens = [target.next_token]
        while len(tokens) < limit and tokens[-1] not in eos:
            tokens.extend(target.forward(tokens[-1:]))
        sync()
        end = perf_counter()
        counts = dict(wall_ms=1000*(end-start), prefill_ms=1000*(prefilled-start),
                      verify_ms=1000*(end-prefilled), rounds=len(tokens), draft_forwards=0, accepted=0)
        return dict(tokens=tokens, counts=counts, rounds=[])

    def call(prompt, bank, arm, limit=limit):
        if arm == "target_ar":
            return target_ar(prompt, limit)
        if arm == "vanilla_sd":
            return rollout(q, p, list(prompt), eos, limit, "A", Index(), None)
        if arm in ("ouro4_reset", "ouro4_hist"):
            res = ouroboros_rollout(q, p, list(prompt), eos, limit, 4,
                                    shared_bank=ouro["bank"] if arm == "ouro4_hist" else None)
            counts = dict(res["counts"])
            counts.update(rounds=counts.get("verify_rounds", 0), accepted=counts.get("accept", 0))
            return dict(tokens=res["token_ids"], counts=counts, rounds=res["rounds"])
        return run(q, p, list(prompt), bank, eos, limit, arm)

    def infer(prompt, bank, arm, limit=limit):
        if not measure:
            return call(prompt, bank, arm, limit)
        before = [torch.cuda.memory_allocated(i) for i in (0, 1)]
        for i in (0, 1):
            torch.cuda.reset_peak_memory_stats(i)
        result = call(prompt, bank, arm, limit)
        for i in (0, 1):
            result["counts"][f"peak_extra_gpu{i}_bytes"] = torch.cuda.max_memory_allocated(i) - before[i]
        return result

    return infer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--max-new", type=int, default=256, choices=range(1, 257))
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--hours", type=float, default=11.0,
                        help="stop cleanly before starting a prompt after this many hours (Kaggle limit 12h)")
    args = parser.parse_args()
    started = perf_counter()
    data = load_data(args.input)

    import torch
    from huggingface_hub import snapshot_download
    from threadpoolctl import threadpool_limits
    from benchmark_dllm_ar32 import decode_ar
    from frontier_e2e_core import ARMS as FRONTIER_ARMS, COST_PRIOR, DRAFT, EXTRA, HANDOFF, HAZARD_PRIOR, WIDTH
    from frontier_e2e_core import Index
    from ouroboros_reference.cache_engine import CacheEngine
    from ouro_qwen import LEVEL, WINDOW
    from retrieval_ouro_report import paired
    from suffix_lab.assets import AR, TARGET
    from suffix_lab.runtime import load_model, load_target, tokenizers

    if torch.cuda.device_count() != 2 or any("T4" not in torch.cuda.get_device_name(i) for i in (0, 1)):
        raise RuntimeError("Select GPU T4 x2")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    lock = json.loads((ROOT/"source-lock.json").read_text())
    paths = {name: snapshot_download(name, revision=lock["models"][name],
                                    allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model"])
             for name in (AR, TARGET)}
    tokenizer, identity = tokenizers(paths)
    excluded = {record["id"] for record in data["corpus"] + data["prompts"]}
    prompts = plan(tokenizer, lock["datasets"], excluded)
    q = load_model(paths[AR], "cuda:1")
    p, _, _ = load_target(paths[TARGET], dict(target_precision="fp16", target_gpu0_layers=18,
                                              exclude_inter_gpu_transfer_time=False))
    eos = set(data["eos"])
    config = json.loads(CONFIG.read_text())
    manifest = json.loads(canonical(dict(
        revision=args.revision, arms=list(ARMS), reference=REFERENCE, base=BASE, method=METHOD, prompts=prompts,
        prompt_config_sha256=sha256(CONFIG.read_bytes()).hexdigest(), historical_sha256=config["historical_sha256"],
        settings={arm: asdict(FRONTIER_ARMS[arm]) for arm in FRONTIER},
        baselines=dict(target_ar="greedy P with KV cache, one token per call",
                       vanilla_sd="Q drafts 16 tokens one per call, P verifies the chain (rollout arm A)",
                       ouro4_reset=dict(gamma=4, level=LEVEL, window=WINDOW, pool="reset per prompt"),
                       ouro4_hist=dict(gamma=4, level=LEVEL, window=WINDOW, pool="kept across prompts")),
        tuning="hazard prior, static tau 0.55 and confidence tau 0.5 chosen on the earlier 100-prompt trace set",
        max_new=args.max_new, draft_length=DRAFT, width=WIDTH, soft_backoff=.35, extra_p_nodes=EXTRA,
        hazard_prior=HAZARD_PRIOR, cost_prior=COST_PRIOR, corpus_sha256=DATA_SHA256, eos=sorted(eos),
        seed_documents=16, datasets=lock["datasets"], models={name: lock["models"][name] for name in paths},
        placement=p.hf_device_map, devices=[torch.cuda.get_device_name(i) for i in (0, 1)], dtype="float16",
        torch=str(torch.__version__), cuda=torch.version.cuda, vocab_sha256=identity["shared_vocab_sha256"])))
    out = args.output
    (out/"rows").mkdir(parents=True, exist_ok=True)
    path = out/"manifest.json"
    if path.exists() and json.loads(path.read_bytes()) != manifest:
        raise ValueError("Output directory already contains a different experiment")
    atomic(path, manifest)
    if args.resume:
        restore(out, manifest, args.resume)
    ouro = {"bank": CacheEngine(LEVEL, WINDOW)}

    def diagnose(prompt, reference, other, position):
        return p_choice(p, prompt, reference, other, position)

    with torch.inference_mode(), threadpool_limits(limits=2):
        warm = tokenizer.apply_chat_template([{"role": "user", "content": "What is 5 + 7?"}],
                                             tokenize=True, add_generation_prompt=True)
        gold = decode_ar(p, warm, eos, 24)["token_ids"]
        warm_infer = make_infer(q, p, eos, 24, data, {"bank": CacheEngine(LEVEL, WINDOW)}, measure=False)
        report = {}
        for arm in ARMS:
            res = warm_infer(warm, seed_index(Index, data), arm, 24)
            report[arm] = dict(first_difference=first_difference(gold, res["tokens"]),
                               wall_ms=res["counts"]["wall_ms"])
        atomic(out/"preflight.json", report)
        HANDOFF.clear()
        print("Warmup first differing token vs serial P:",
              {arm: r["first_difference"] for arm, r in report.items()}, flush=True)
        infer = make_infer(q, p, eos, args.max_new, data, ouro)
        rows, finished = evaluate(out, manifest, {arm: seed_index(Index, data) for arm in ARMS}, infer, paired,
                                  handoff=HANDOFF, ouro=ouro, diagnose=diagnose,
                                  deadline=started + 3600*args.hours)
    print(f"{'Completed' if finished else 'Paused after'} {len(rows)} prompts. Results at {out/ARCHIVE}", flush=True)
    if not finished:
        sys.exit(3)


if __name__ == "__main__":
    main()
