"""Paired 30 MATH + 30 GSM8K E2E benchmark against W32 + Soft Backoff."""

import argparse
from collections import Counter
import csv
from dataclasses import asdict
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
from random import Random
from time import perf_counter
from zipfile import ZIP_DEFLATED, ZipFile

from benchmark_online_corpus import DATA_SHA256, atomic, canonical, load_data
from benchmark_retrieval_tree_100 import compare, first_difference, seed_index

BASE = "w32_backoff"
ARCHIVE = "frontier_e2e_results.zip"
BUDGET_PRESET_OFFSET = 50
COLUMNS = ("wall_ms", "prefill_ms", "draft_ms", "verify_ms", "maintenance_ms", "q_build_ms",
           "feedback_ms", "index_update_ms", "draft_forwards", "q_fill_calls", "rounds", "accepted",
           "main_accepted", "branch_accepted", "p_tree_calls", "tree_nodes", "q_zero_hit", "shadow_nodes",
           "displaced_nodes", "reused_shadow_kv", "q_packets_with_shadow", "p_branch_wins",
           "p_branch_extra_committed", "verifier_branch_nodes", "peak_packet_cache_rows",
           "peak_extra_gpu0_bytes", "peak_extra_gpu1_bytes", "draft_tokens", "handoff_early",
           "lane_tree_nodes", "lane_tree_hits", "q_candidate_nodes", "peak_q_candidate_nodes")
PAIRS = (("fuse_only", "roots"), ("roots", "reuse"), ("roots", "fixed2"),
         ("roots", "budgeted"), ("fixed2", "budgeted"), ("budgeted", "top4_budgeted"),
         ("q_top4", "top4_budgeted"), ("fuse_only", "fuse_stop"), ("top4_budgeted", "top4_budgeted_stop"),
         ("top4_budgeted", "top4_budgeted_rlane"), ("top4_budgeted", "call_bound"),
         ("top4_budgeted_stop", "call_bound"), ("top4_budgeted_rlane", "call_bound"),
         ("top4_budgeted", "top4_budgeted_draft8"), ("top4_budgeted", "top4_budgeted_draft12"),
         ("top4_budgeted_draft8", "top4_budgeted_stop"), ("top4_budgeted_draft12", "top4_budgeted_stop"),
         ("top4_budgeted", "top4_budgeted_margin"), ("top4_budgeted_margin", "top4_budgeted_stop"),
         ("top4_budgeted", "top4_budgeted_rlane_w32"),
         ("top4_budgeted_rlane_w32", "top4_budgeted_rlane"))
PRESETS = ("verifier-budget", "call-bound")


def arm_order(manifest, index):
    arms = list(manifest["arms"])
    if manifest.get("preset") in PRESETS:
        Random(manifest["preset"] + "-v1").shuffle(arms)
        rotation = index % len(arms)
        return arms[rotation:] + arms[:rotation]
    Random("frontier-e2e-v1/" + manifest["prompts"][index]["id"]).shuffle(arms)
    return arms


def sum_counts(rows, arm):
    totals = Counter()
    for row in rows:
        totals.update(row["runs"][arm]["counts"])
    return totals


def budget_effect(rows, paired):
    """Attribute the allocation effect to budgeted vs fixed2 on equal output pairs."""
    fixed, dynamic = "fixed2", "budgeted"
    exact = [row for row in rows if row["runs"][fixed]["tokens"] == row["runs"][dynamic]["tokens"]]

    def read(counts):
        return dict(
            wall_ms=counts["wall_ms"], draft_ms=counts["draft_ms"], verify_ms=counts["verify_ms"],
            q_forward=counts["draft_forwards"] + counts["q_fill_calls"], p_forward=counts["rounds"],
            shadow_nodes=counts["shadow_nodes"], displaced=counts["displaced_nodes"],
            main_nodes=counts["tree_nodes"], packed_candidate_nodes=counts["tree_nodes"] + counts["shadow_nodes"],
            branch_accepted=counts["branch_accepted"], p_extra_committed=counts["p_branch_extra_committed"],
            retained_kv=counts["reused_shadow_kv"], p_nodes=counts["verifier_branch_nodes"],
        )

    def metrics(group):
        if not group:
            return None
        original, candidate = (read(sum_counts(group, arm)) for arm in (fixed, dynamic))
        wins = sum(row["runs"][dynamic]["counts"]["wall_ms"] < row["runs"][fixed]["counts"]["wall_ms"]
                   for row in group)
        return dict(fixed2=original, budgeted=candidate, q_main_slots_restored=original["displaced"]-candidate["displaced"],
                    change={key:candidate[key]-value for key, value in original.items()}, timed_wins=wins,
                    paired=paired(group, fixed, dynamic))

    return dict(n=len(rows), exact_count=len(exact), exact_only=metrics(exact), all=metrics(rows))


def call_bound_effect(rows, paired):
    """Decompose call_bound against top4_budgeted (the previous best real E2E arm) per mechanism."""
    old, new = "top4_budgeted", "call_bound"
    exact = [row for row in rows if row["runs"][old]["tokens"] == row["runs"][new]["tokens"]]

    def read(counts):
        return dict(wall_ms=counts["wall_ms"], draft_ms=counts["draft_ms"], verify_ms=counts["verify_ms"],
                    q_forward=counts["draft_forwards"] + counts["q_fill_calls"], p_forward=counts["rounds"],
                    draft_tokens=counts["draft_tokens"], accepted=counts["accepted"],
                    handoff_early=counts["handoff_early"], lane_tree_nodes=counts["lane_tree_nodes"],
                    lane_tree_hits=counts["lane_tree_hits"], p_extra_committed=counts["p_branch_extra_committed"],
                    q_candidate_nodes=counts["q_candidate_nodes"])

    def metrics(group):
        if not group:
            return None
        before, after = (read(sum_counts(group, arm)) for arm in (old, new))
        wins = sum(row["runs"][new]["counts"]["wall_ms"] < row["runs"][old]["counts"]["wall_ms"] for row in group)
        return {old: before, new: after, "change": {k: after[k]-v for k, v in before.items()},
                "timed_wins": wins, "paired": paired(group, old, new)}

    return dict(n=len(rows), exact_count=len(exact), exact_only=metrics(exact), all=metrics(rows))


def write_results(out, manifest, rows, paired):
    groups = {"all": rows}
    groups.update({domain: [row for row in rows if row["dataset"] == domain]
                   for domain in ("math500", "gsm8k")})
    summaries = {}
    for name, group in groups.items():
        if not group:
            continue
        arms, pairs = {}, {}
        for arm in manifest["arms"]:
            counts = Counter()
            tokens = 0
            for row in group:
                run = row["runs"][arm]
                counts.update({k: v for k, v in run["counts"].items() if not k.startswith("peak_")})
                tokens += len(run["tokens"])
            for metric in ("peak_packet_cache_rows", "peak_extra_gpu0_bytes", "peak_extra_gpu1_bytes",
                           "peak_q_candidate_nodes"):
                counts[metric] = max(row["runs"][arm]["counts"].get(metric, 0) for row in group)
            arms[arm] = dict(counts=counts, output_tokens=tokens, tokens_per_second=1000*tokens/counts["wall_ms"],
                             mean_accepted=counts["accepted"]/counts["rounds"],
                             mean_committed=tokens/counts["rounds"])
        contrasts = [(BASE, arm) for arm in manifest["arms"] if arm != BASE] + list(PAIRS)
        for base, arm in contrasts:
            if base not in arms or arm not in arms:
                continue
            matching = [row for row in group if row["runs"][base]["tokens"] == row["runs"][arm]["tokens"]]
            pairs[arm+"_vs_"+base] = dict(all=paired(group, base, arm),
                                          exact_only=paired(matching, base, arm), exact_count=len(matching))
        summaries[name] = dict(arms=arms, comparisons=pairs)
    report = dict(completed=len(rows), planned=len(manifest["prompts"]),
                  complete=len(rows)==len(manifest["prompts"]), groups=summaries)
    if manifest.get("preset") == "verifier-budget":
        report["primary_comparison"] = {name:budget_effect(group, paired)
                                        for name, group in groups.items() if group}
    if manifest.get("preset") == "call-bound":
        report["primary_comparison"] = {name:call_bound_effect(group, paired)
                                        for name, group in groups.items() if group}
    buf = StringIO(newline="")
    writer = csv.writer(buf)
    writer.writerow(["prompt", "dataset", "arm", "order", "tokens", "exact", "first_difference", *COLUMNS])
    for row in rows:
        for order, arm in enumerate(row["order"]):
            run = row["runs"][arm]
            match = row["comparisons"][arm]
            writer.writerow([row["prompt"], row["dataset"], arm, order, len(run["tokens"]),
                             match["output_exact"], match["first_output_difference"],
                             *(run["counts"].get(k, 0) for k in COLUMNS)])
    path = out / "frontier_results.tmp"
    with ZipFile(path, "w", ZIP_DEFLATED, compresslevel=3) as archive:
        archive.writestr("summary.json", json.dumps(report, indent=2))
        archive.writestr("manifest.json", canonical(manifest))
        archive.writestr("per_prompt.csv", buf.getvalue())
        if (out/"preflight.json").is_file():
            archive.write(out/"preflight.json", "preflight.json")
        for row in rows:
            archive.writestr(f'rows/{row["position"]:03d}.json', canonical(row))
    path.replace(out / ARCHIVE)
    return report


def restore(out, manifest, source):
    with ZipFile(source) as archive:
        if json.load(archive.open("manifest.json")) != manifest:
            raise ValueError("Resume ZIP belongs to a different experiment")
        done = json.load(archive.open("summary.json"))["completed"]
        if not 0 <= done <= len(manifest["prompts"]):
            raise ValueError("Invalid checkpoint progress")
        for i in range(done):
            name = f"rows/{i:03d}.json"
            row = json.load(archive.open(name))
            path = out/name
            if path.exists() and json.loads(path.read_bytes()) != row:
                raise ValueError(f"Resume conflicts with {path}")
            if not path.exists():
                atomic(path, row)


def evaluate(out, manifest, banks, infer, paired, handoff=None):
    """handoff: the process-wide cost-aware handoff states, saved per row so a resumed run continues them."""
    signature = sha256(canonical(manifest)).hexdigest()
    rows = []
    files = sorted((out/"rows").glob("*.json"))
    if len(files) > len(manifest["prompts"]) or [p.name for p in files] != [f"{i:03d}.json" for i in range(len(files))]:
        raise ValueError("Checkpoint rows must be a contiguous prefix")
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
        else:
            order = arm_order(manifest, i)
            runs = {}
            for arm in order:
                run = infer(prompt["prompt_tokens"], banks[arm], arm)
                counts = run["counts"]
                start = perf_counter()
                banks[arm].append([], run["tokens"])
                counts["index_update_ms"] = 1000*(perf_counter()-start)
                counts["wall_ms"] += counts["index_update_ms"]
                runs[arm] = run
                print(f"{i+1}/{len(manifest['prompts'])} {prompt['id']} {arm} "
                      f"{counts['wall_ms']/1000:.2f}s Q={counts['draft_forwards']} "
                      f"P={counts['rounds']} shadow={counts.get('shadow_nodes', 0)}", flush=True)
            row = dict(position=i, signature=signature, prompt=prompt["id"], dataset=prompt["dataset"],
                       order=order, runs=runs, comparisons={arm:compare(runs[BASE], run)
                                                          for arm, run in runs.items()})
            if handoff:
                row["handoff"] = {arm: state.state() for arm, state in handoff.items()}
            atomic(path, row)
        rows.append(row)
        if len(rows) == 1 or len(rows) % 5 == 0 or len(rows) == len(manifest["prompts"]):
            write_results(out, manifest, rows, paired)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--per-domain", type=int, default=30, choices=range(1, 31))
    parser.add_argument("--max-new", type=int, default=256, choices=range(1, 257))
    study = parser.add_mutually_exclusive_group()
    study.add_argument("--arms", nargs="+")
    study.add_argument("--preset", choices=PRESETS)
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    data = load_data(args.input)

    import torch
    from huggingface_hub import snapshot_download
    from threadpoolctl import threadpool_limits
    from benchmark_dllm_ar32 import decode_ar
    from benchmark_retrieval_ouro import plan
    from frontier_e2e_core import (ARMS, BUDGET_PRESET, CALL_BOUND_PRESET, COST_PRIOR, DEFAULT, DRAFT, EXTRA,
                                   HANDOFF, HAZARD_PRIOR, MARGIN_PRIOR, WIDTH, Index, run)
    from retrieval_ouro_report import paired
    from suffix_lab.assets import AR, ROOT, TARGET
    from suffix_lab.runtime import load_model, load_target, tokenizers

    offset = BUDGET_PRESET_OFFSET if args.preset else 0
    preset_arms = {"verifier-budget": BUDGET_PRESET, "call-bound": CALL_BOUND_PRESET}
    arms = args.arms or list(preset_arms.get(args.preset, DEFAULT))
    if BASE not in arms or len(set(arms)) != len(arms) or any(arm not in ARMS for arm in arms):
        parser.error(f"Select {BASE} once and use distinct arms from {', '.join(ARMS)}")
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
    prompts = plan(tokenizer, lock["datasets"], args.per_domain, excluded, offset=offset)
    if Counter(record["dataset"] for record in prompts) != {"math500":args.per_domain, "gsm8k":args.per_domain}:
        raise RuntimeError("Invalid evaluation prompt plan")
    q = load_model(paths[AR], "cuda:1")
    p, _, _ = load_target(paths[TARGET], dict(target_precision="fp16", target_gpu0_layers=18,
                                              exclude_inter_gpu_transfer_time=False))
    eos = set(data["eos"])
    manifest = json.loads(canonical(dict(revision=args.revision, arms=arms, prompts=prompts,
        preset=args.preset, per_domain_offset=offset,
        settings={arm: asdict(ARMS[arm]) for arm in arms}, max_new=args.max_new,
        draft_length=DRAFT, width=WIDTH, soft_backoff=.35, extra_p_nodes=EXTRA,
        hazard_prior=HAZARD_PRIOR, margin_prior=MARGIN_PRIOR, cost_prior=COST_PRIOR,
        corpus_sha256=DATA_SHA256, eos=sorted(eos), seed_documents=16, datasets=lock["datasets"],
        models={name: lock["models"][name] for name in paths}, placement=p.hf_device_map,
        devices=[torch.cuda.get_device_name(i) for i in (0, 1)], dtype="float16",
        torch=str(torch.__version__), cuda=torch.version.cuda, vocab_sha256=identity["shared_vocab_sha256"])))
    out = args.output
    (out/"rows").mkdir(parents=True, exist_ok=True)
    path = out/"manifest.json"
    if path.exists() and json.loads(path.read_bytes()) != manifest:
        raise ValueError("Output directory already contains a different experiment")
    atomic(path, manifest)
    if args.resume:
        restore(out, manifest, args.resume)

    with torch.inference_mode(), threadpool_limits(limits=2):
        warm = tokenizer.apply_chat_template([{"role":"user", "content":"What is 5 + 7?"}],
                                             tokenize=True, add_generation_prompt=True)
        gold = decode_ar(p, warm, eos, 24)["token_ids"]
        warm_report = {}
        for arm in arms:
            res = run(q, p, warm, seed_index(Index, data), eos, 24, arm)
            warm_report[arm] = dict(first_difference=first_difference(gold, res["tokens"]), counts=res["counts"])
        atomic(out/"preflight.json", warm_report)
        HANDOFF.clear()
        print("Warmup first differing token vs serial P:",
              {arm: report["first_difference"] for arm, report in warm_report.items()}, flush=True)

        def infer(ids, bank, arm):
            before = [torch.cuda.memory_allocated(i) for i in (0, 1)]
            for i in (0, 1):
                torch.cuda.reset_peak_memory_stats(i)
            result = run(q, p, ids, bank, eos, args.max_new, arm)
            for i in (0, 1):
                result["counts"][f"peak_extra_gpu{i}_bytes"] = torch.cuda.max_memory_allocated(i)-before[i]
            return result

        rows = evaluate(out, manifest, {arm:seed_index(Index, data) for arm in arms}, infer, paired, HANDOFF)
    print(f"Completed {len(rows)} prompts. Results at {out/ARCHIVE}", flush=True)


if __name__ == "__main__":
    main()
