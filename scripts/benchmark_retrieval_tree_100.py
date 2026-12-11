"""Paired T4x2 benchmark for training-free retrieval tree policies."""

import argparse
from collections import Counter
import csv
from dataclasses import asdict
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
from random import Random
from statistics import median
from time import perf_counter
from zipfile import ZIP_DEFLATED, ZipFile

from benchmark_online_corpus import DATA_SHA256, atomic, canonical, load_data
from retrieval_tree_policy import ARMS, TreePolicy


BASE = "w16"
ARCHIVE = "retrieval_tree_training_free_100.zip"
PHASE_METRICS = ("wall_ms", "prefill_ms", "draft_ms", "verify_ms", "maintenance_ms",
                 "index_update_ms", "q_harvest_ms", "q_cache_update_ms", "q_trace_capture_ms",
                 "draft_forwards", "q_fill_calls", "tree_nodes",
                 "q_zero_hit", "q_used_nodes", "q_kv_gathers", "rounds", "accepted",
                 "q_top1_greedy_rows", "q_top1_off_path_rows", "rescue_cache_hits",
                 "rescue_candidates", "rescue_off_path_candidates")
CONTRASTS = (
    ("w16", "w24"), ("w16", "w32"), ("w16", "w16_backoff"),
    ("w32", "w32_backoff"), ("w32_backoff", "w32_backoff_observe"),
    ("w32_backoff", "w32_backoff_rescue_greedy"),
    ("w32_backoff_rescue_greedy", "w32_backoff_rescue_all"),
    ("w32_backoff", "adaptive_backoff"),
)


def seed_index(index_factory, data):
    bank, seen = index_factory(), Counter()
    for record in data["corpus"]:
        domain = record["id"].split(":")[0]
        if seen[domain] < 8:
            seen[domain] += 1
            bank.append([], record["token_ids"])
    if seen != {"math500": 8, "gsm8k": 8}:
        raise ValueError("Online baseline requires eight seed completions per domain")
    for key in bank.table:
        bank.hits(key)
    return bank


class PacketProfile:
    """Synchronized instrumented pass. Excluded from E2E timing."""

    def __init__(self, sync_q):
        self.sync_q = sync_q
        self.rows = []

    def begin(self, cache_size, width):
        self.current = dict(cache_length=cache_size, requested_width=width)
        self.start = self.previous = perf_counter()

    def mark(self, phase, sync=False):
        if sync:
            self.sync_q()
        now = perf_counter()
        self.current[phase + "_ms"] = 1000 * (now - self.previous)
        self.previous = now

    def finish(self, nodes, generated, gather):
        self.current.update(nodes=nodes, generated=generated, kv_gather=gather,
                            packet_ms=1000 * (perf_counter() - self.start))
        self.rows.append(self.current)


def calibrate(q, data, eos, index_factory, decode, ids_tensor, sync_q):
    corpus = seed_index(index_factory, data)
    samples = []
    curve = []
    lengths = (64, 160, 256)
    widths = (0, 8, 16, 24, 32)
    # Use seed completions for shape calibration. No evaluation prompts or P labels.
    for target in lengths:
        documents = [r["token_ids"] for r in data["corpus"] if len(r["token_ids"]) >= target]
        if len(documents) < 2:
            raise ValueError(f"Missing calibration seed completions at context length {target}")
        profile = PacketProfile(sync_q)
        for turn, source in enumerate(documents[:2]):
            prefix = source[:target]
            for width in widths if turn == 0 else widths[::-1]:
                cache = q.model(ids_tensor(q, prefix[:-1]), use_cache=True).past_key_values
                sync_q()
                decode(q, cache, prefix[-4:], 16, eos, [(corpus, 1.)], width, Counter(), profile=profile)
        grouped = {}
        for width in widths:
            closest = min(abs(r["nodes"]-width) for r in profile.rows)
            grouped[width] = [r["packet_ms"] for r in profile.rows if abs(r["nodes"]-width)==closest]
        curve.append(dict(cache_length=target + 7, ms_by_width={str(w): median(xs) for w, xs in grouped.items()}))
        samples.extend(dict(calibration_context=target, **r) for r in profile.rows)
    return dict(curve=curve, packets=samples)


def first_difference(a, b):
    for i, (one, two) in enumerate(zip(a, b)):
        if one != two:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


def compare(base, result):
    output_diff = first_difference(base["tokens"], result["tokens"])
    other_rounds = {r["offset"]: r for r in result["rounds"]}
    matched_prefix_rounds = draft_matches = 0
    first_draft_offset = None
    for step in base["rounds"]:
        offset = step["offset"]
        if output_diff is not None and offset > output_diff:
            break
        if offset in other_rounds:
            matched_prefix_rounds += 1
            if tuple(step["draft"]) == tuple(other_rounds[offset]["draft"]):
                draft_matches += 1
            elif first_draft_offset is None:
                first_draft_offset = offset
    return dict(output_exact=output_diff is None, first_output_difference=output_diff,
                same_prefix_rounds=matched_prefix_rounds, same_draft_rounds=draft_matches,
                exact_draft_trace=matched_prefix_rounds==len(base["rounds"])==len(result["rounds"])==draft_matches,
                first_draft_difference_offset=first_draft_offset)


def summarize(rows, arms, paired):
    report = {}
    for arm in arms:
        counts = Counter()
        tokens = draft_total = draft_equal = exact_q = exact_p = 0
        same_output = []
        for row in rows:
            run = row["runs"][arm]
            counts.update(run["counts"])
            tokens += len(run["tokens"])
            qc = row["comparisons"][arm]
            draft_total += qc["same_prefix_rounds"]
            draft_equal += qc["same_draft_rounds"]
            exact_q += qc["exact_draft_trace"]
            if qc["output_exact"]:
                exact_p += 1
                same_output.append(row)
        report[arm] = dict(counts=counts, tokens=tokens,
                           tokens_per_second=1000*tokens/counts["wall_ms"],
                           q_tokens_per_forward=(counts["accepted"] + counts["rejected_draft_tokens"])/counts["draft_forwards"],
                           q_forward_per_1000=1000*counts["draft_forwards"]/tokens,
                           exact_output_prompts=exact_p, exact_draft_trace_prompts=exact_q,
                           same_prefix_rounds=draft_total, same_draft_rounds=draft_equal,
                           paired_all=paired(rows, BASE, arm),
                           paired_same_output=paired(same_output, BASE, arm))
    return report


def write_bundle(out, manifest, calibration, rows, paired, audit=None):
    groups = {"all": rows}
    groups.update({domain: [r for r in rows if r["dataset"]==domain] for domain in ("math500", "gsm8k")})
    summary = dict(completed=len(rows), planned=len(manifest["prompts"]),
                   complete=len(rows)==len(manifest["prompts"]), replay_complete=audit is not None,
                   groups={name:summarize(group,manifest["arms"],paired) for name,group in groups.items() if group})
    contrasts = {}
    for base,arm in CONTRASTS:
        if base not in manifest["arms"] or arm not in manifest["arms"]:
            continue
        contrasts[f"{arm}_vs_{base}"] = {}
        for name,group in groups.items():
            if not group:
                continue
            same = [r for r in group if r["runs"][base]["tokens"]==r["runs"][arm]["tokens"]]
            contrasts[f"{arm}_vs_{base}"][name] = dict(
                exact=len(same), total=len(group), all_prompts=paired(group,base,arm),
                same_output=paired(same,base,arm))
    summary["contrasts"] = contrasts
    buffer = StringIO()
    writer = csv.writer(buffer)
    writer.writerow(["prompt","dataset","arm","output_tokens","output_exact","exact_draft_trace",*PHASE_METRICS])
    for row in rows:
        for arm in row["order"]:
            c = row["comparisons"][arm]
            run = row["runs"][arm]
            writer.writerow([row["prompt"],row["dataset"],arm,len(run["tokens"]),c["output_exact"],
                             c["exact_draft_trace"],*(run["counts"].get(k,0) for k in PHASE_METRICS)])
    temporary = out / "results.tmp"
    with ZipFile(temporary, "w", ZIP_DEFLATED, compresslevel=3) as z:
        z.writestr("manifest.json", canonical(manifest))
        z.writestr("summary.json", json.dumps(summary, indent=2))
        z.writestr("calibration.json", json.dumps(calibration, indent=2))
        if (out/"preflight.json").is_file():
            z.write(out/"preflight.json", "preflight.json")
        z.writestr("per_prompt.csv", buffer.getvalue())
        if audit is not None:
            z.writestr("replay.json", json.dumps(audit, indent=2))
        for row in rows:
            z.writestr(f'rows/{row["position"]:03d}.json', canonical(row))
    temporary.replace(out / ARCHIVE)
    return summary


def execute(out, manifest, banks, infer, checkpoint):
    signature = sha256(canonical(manifest)).hexdigest()
    arms = manifest["arms"]
    folder = out / "rows"
    paths = sorted(p.name for p in folder.glob("*.json"))
    if paths != [f"{i:03d}.json" for i in range(len(paths))] or len(paths)>len(manifest["prompts"]):
        raise ValueError("Saved rows must be a contiguous prefix of this prompt plan")
    rows = []
    for i, plan in enumerate(manifest["prompts"]):
        target = folder / f"{i:03d}.json"
        if target.exists():
            row = json.loads(target.read_bytes())
            if (row["signature"],row["position"],row["prompt"],set(row["runs"])) != (signature,i,plan["id"],set(arms)):
                raise ValueError(f"Resume row does not match {plan['id']}")
            for arm in arms:
                banks[arm].append([], row["runs"][arm]["tokens"])
        else:
            order = list(arms)
            Random("training-free-v1/" + plan["id"]).shuffle(order)
            runs = {}
            for arm in order:
                run = infer(plan["prompt_tokens"], banks[arm], arm)
                counts = run["counts"]
                counts["rejected_draft_tokens"] = sum(len(r["draft"])-r["accepted"] for r in run["rounds"])
                start = perf_counter()
                banks[arm].append([],run["tokens"])
                counts["index_update_ms"] = 1000*(perf_counter()-start)
                counts["wall_ms"] += counts["index_update_ms"]
                runs[arm] = run
                print(f"{i+1}/{len(manifest['prompts'])} {plan['id']} {arm} "
                      f"{counts['wall_ms']/1000:.2f}s Q={counts['draft_forwards']} "
                      f"zero={counts.get('q_zero_hit', 0)} P={counts['rounds']}",flush=True)
            row = dict(position=i,prompt=plan["id"],dataset=plan["dataset"],signature=signature,order=order,
                       runs=runs,comparisons={arm:compare(runs[BASE],run) for arm,run in runs.items()})
            atomic(target,row)
        rows.append(row)
        if len(rows)==1 or len(rows)%5==0 or len(rows)==len(manifest["prompts"]):
            checkpoint(rows)
    return rows


def restore(out, manifest, source):
    with ZipFile(source) as z:
        if json.load(z.open("manifest.json")) != manifest:
            raise ValueError("Resume ZIP belongs to a different experiment")
        done = json.load(z.open("summary.json"))["completed"]
        if not 0<=done<=len(manifest["prompts"]):
            raise ValueError("Invalid resume progress")
        for i in range(done):
            row = json.load(z.open(f"rows/{i:03d}.json"))
            p = out / "rows" / f"{i:03d}.json"
            if p.exists() and json.loads(p.read_bytes()) != row:
                raise ValueError(f"Resume conflicts with {p}")
            if not p.exists():
                atomic(p,row)


def preflight(q, p, ids, eos, data, index_factory, decode, ids_tensor, curve, run, selected, decode_ar):
    results = {}
    greedy_q = {}
    greedy_p = decode_ar(p, ids, eos, 16)["token_ids"]
    for arm in selected:
        cfg = ARMS[arm]
        policy = make_policy(arm, curve)
        result = run(q,p,ids,seed_index(index_factory,data),eos,16,"base",tree_width=cfg.width,policy=policy)
        results[arm] = result
        tested = matched = 0
        for step in result["rounds"]:
            offset = step["offset"]
            prefix = ids + result["tokens"][:offset]
            key = tuple(prefix)
            if key not in greedy_q:
                cache = q.model(ids_tensor(q,prefix[:-1]),use_cache=True).past_key_values
                greedy_q[key],_ = decode(q,cache,prefix[-4:],16-offset,eos,[],0,Counter())
            tested += 1
            matched += step["draft"] == greedy_q[key]
        result["preflight"] = dict(q_serial_matches=matched,q_serial_tests=tested,
                                   p_greedy_difference=first_difference(greedy_p,result["tokens"]))
    return {arm:dict(compare(results[BASE],result),**result["preflight"]) for arm,result in results.items()}


def make_policy(arm, curve):
    cfg = ARMS[arm]
    if not (cfg.backoff or cfg.harvest or cfg.adaptive):
        return None
    return TreePolicy(cfg,curve,export=arm=="w32_backoff_observe")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--per-domain", type=int, default=50, choices=range(1,51))
    parser.add_argument("--max-new", type=int, default=256, choices=range(1,257))
    parser.add_argument("--arms", nargs="+", default=list(ARMS), choices=tuple(ARMS))
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    if BASE not in args.arms or len(args.arms) != len(set(args.arms)):
        parser.error("Select w16 once and do not repeat an arm")
    data = load_data(args.input)

    import torch
    from huggingface_hub import snapshot_download
    from threadpoolctl import threadpool_limits
    from benchmark_retrieval_ouro import plan
    from benchmark_dllm_ar32 import decode_ar
    from consensus_tree_core import run
    from retrieval_alignment_core import Index, decode, ids_tensor, tree
    from retrieval_ouro_report import paired
    from retrieval_tree_replay import audit
    from suffix_lab.assets import ROOT, TARGET, AR
    from suffix_lab.runtime import load_model, load_target, tokenizers

    if torch.cuda.device_count()!=2 or not all("T4" in torch.cuda.get_device_name(i) for i in range(2)):
        raise RuntimeError("Select GPU T4 x2")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    lock = json.loads((ROOT / "source-lock.json").read_text())
    paths = {name:snapshot_download(name,revision=lock["models"][name],
                                     allow_patterns=["*.json","*.safetensors","*.txt","*.model"]) for name in (AR,TARGET)}
    tokenizer, identity = tokenizers(paths)
    excluded = {r["id"] for r in data["corpus"]+data["prompts"]}
    prompts = plan(tokenizer,lock["datasets"],args.per_domain,excluded)
    if Counter(p["dataset"] for p in prompts)!={"math500":args.per_domain,"gsm8k":args.per_domain}:
        raise RuntimeError("Prompt plan is missing requested datasets")
    q = load_model(paths[AR],"cuda:1")
    eos = set(data["eos"])
    out = args.output
    (out/"rows").mkdir(parents=True,exist_ok=True)
    calibration_path = out/"calibration.json"
    with torch.inference_mode(),threadpool_limits(limits=2):
        warm = tokenizer.apply_chat_template([{"role":"user","content":"What is 5 + 7?"}],
                                              tokenize=True,add_generation_prompt=True)
        if args.resume:
            with ZipFile(args.resume) as z:
                calibration = json.load(z.open("calibration.json"))
        elif calibration_path.exists():
            calibration = json.loads(calibration_path.read_bytes())
        else:
            cache = q.model(ids_tensor(q,warm[:-1]),use_cache=True).past_key_values
            decode(q,cache,warm[-4:],8,eos,[],0,Counter())
            calibration = calibrate(q,data,eos,Index,decode,ids_tensor,lambda:torch.cuda.synchronize(q.device))
        p,_,_ = load_target(paths[TARGET],dict(target_precision="fp16",target_gpu0_layers=18,
                                               exclude_inter_gpu_transfer_time=False))
        manifest = json.loads(canonical(dict(revision=args.revision, prompts=prompts, arms=args.arms,
            settings={arm:asdict(ARMS[arm]) for arm in args.arms}, calibration_sha256=sha256(canonical(calibration)).hexdigest(),
            max_new=args.max_new, draft_length=16, corpus_sha256=DATA_SHA256, eos=sorted(eos), seed_documents=16,
            models={name:lock["models"][name] for name in paths}, datasets=lock["datasets"],
            placement=p.hf_device_map, devices=[torch.cuda.get_device_name(i) for i in range(2)],
            vocab_sha256=identity["shared_vocab_sha256"], dtype="float16", torch=str(torch.__version__), cuda=torch.version.cuda)))
        path = out/"manifest.json"
        if path.exists() and json.loads(path.read_bytes())!=manifest:
            raise ValueError("Output directory already belongs to a different experiment")
        atomic(path,manifest)
        atomic(calibration_path,calibration)
        if args.resume:
            restore(out,manifest,args.resume)
        curve = calibration["curve"]
        check = preflight(q,p,warm,eos,data,Index,decode,ids_tensor,curve,run,args.arms,decode_ar)
        atomic(out/"preflight.json",check)
        print("Warmup parity",check,flush=True)

        def infer(ids, bank, arm):
            cfg = ARMS[arm]
            return run(q,p,ids,bank,eos,args.max_new,"base",tree_width=cfg.width,policy=make_policy(arm,curve))

        def checkpoint(rows):
            result = write_bundle(out,manifest,calibration,rows,paired)
            print(f'Checkpoint {result["completed"]}/{result["planned"]}',flush=True)

        rows = execute(out,manifest,{arm:seed_index(Index,data) for arm in args.arms},infer,checkpoint)
    replay = audit(Index,tree,prompts,rows,seed_index(Index,data),eos,args.max_new)
    result = write_bundle(out,manifest,calibration,rows,paired,replay)
    for arm,info in result["groups"]["all"].items():
        print(arm,round(info["tokens_per_second"],3),f'exact {info["exact_output_prompts"]}/{len(rows)}',flush=True)
    print(out / ARCHIVE,flush=True)


if __name__ == "__main__":
    main()
