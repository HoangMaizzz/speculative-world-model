"""Generate a large memory corpus of target outputs for the online-memory scaling test (Kaggle T4 x2, greedy, fp16).

G1: Qwen2.5-7B-Instruct answers ~1,500 GSM8K-train and ~1,500 MATH-train problems (EleutherAI/hendrycks_math),
    with the same chat template as the Main suite (user turn = the problem text only) and max_new = 256.
G1b: the same model answers the MBPP train, validation and prompt splits (the MBPP test split is kept unused).

No speculative decoding runs here. The Main drafts are fixed, so the CPU replay (scripts/memory_scaling_analysis.py)
only needs these outputs as candidate memory. Outputs are generated in left-padded batches: a batched greedy
output can differ from the unbatched one at FP16 near-ties, which does not matter for a memory corpus and is
recorded in the manifest. Progress is saved after every batch; exit code 3 means the time budget ran out and the
same command with --resume continues.

Generality bundles (protocol memory-bundle-v2, --family llama or --workload code) also answer the 16 seed
documents with the same target, so a later E2E stage has seeds, memory corpus and model revisions from one place:
* --family llama --workload math: Llama 3.1-8B answers the same 3,000 GSM8K/MATH-train prompts and the 16 seed
  problems of the pinned Qwen seed data (MATH-500/GSM8K test IDs from --seed-input);
* --workload code (Qwen): every MBPP item outside the test split (474) plus 2,526 Self-OSS-Instruct tasks, and
  8 HumanEval + 8 MBPP-test seed problems from configs/full_eval_code_200.json.
Unpinned revisions (Llama weights, code datasets) are resolved once and written to the manifest.
"""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from random import Random
import sys
from time import perf_counter
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"scripts"))
sys.path.insert(0, str(ROOT/"src"))

TARGET = "Qwen/Qwen2.5-7B-Instruct"
GSM8K = "openai/gsm8k"
MATH = "EleutherAI/hendrycks_math"
MATH_SUBJECTS = ("algebra", "counting_and_probability", "geometry", "intermediate_algebra", "number_theory",
                 "prealgebra", "precalculus")
MBPP = "google-research-datasets/mbpp"
MBPP_SPLITS = ("train", "validation", "prompt")
SEED = "memory-scaling-corpus-v1"
COUNTS = {"gsm8k_train": 1500, "math_train": 1500}
SMOKE_COUNTS = {"gsm8k_train": 4, "math_train": 4}
SMOKE_MBPP = 4
GPU0_LAYERS = 14
ARCHIVE = "memory_corpus.zip"
FILES = ("manifest.json", "outputs.jsonl")
PATTERNS = ["*.json", "*.safetensors", "*.txt", "*.model"]


from model_families import (CODE_CORPUS_SIZE, CORPUS_COUNTS, HUMANEVAL, MATH500, SELF_OSS, WORKLOADS,  # noqa: E402
                            eval_rows, family as family_spec, mbpp_text)


def plan(pools, counts, mbpp=(), seed=SEED):
    """Deterministic plan. pools: {domain: [(id, text), ...]}. GSM8K and MATH are sampled without replacement
    and interleaved one by one so a paused run stays balanced; every MBPP item follows, in a seeded order."""
    picked = {}
    for domain, count in counts.items():
        pool = sorted(pools[domain])
        if len(pool) < count:
            raise ValueError(f"{domain}: only {len(pool)} items for {count}")
        picked[domain] = Random(f"{seed}:{domain}").sample(pool, count)
    order = []
    for j in range(max(counts.values())):
        for domain in counts:
            if j < len(picked[domain]):
                pid, text = picked[domain][j]
                order.append(dict(id=pid, dataset=domain, text=text))
    tail = sorted(mbpp)
    Random(f"{seed}:mbpp").shuffle(tail)
    order += [dict(id=pid, dataset="mbpp", text=text) for pid, text in tail]
    ids = [p["id"] for p in order]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate prompt IDs in the plan")
    return order


def trim(tokens, eos, pad=None):
    """Generated IDs up to and including the first EOS; trailing padding removed when no EOS was produced."""
    out = []
    for t in tokens:
        out.append(int(t))
        if t in eos:
            return out, True
    while pad is not None and out and out[-1] == pad:
        out.pop()
    return out, False


def left_pad(batch, pad):
    width = max(len(p) for p in batch)
    ids = [[pad] * (width - len(p)) + list(p) for p in batch]
    mask = [[0] * (width - len(p)) + [1] * len(p) for p in batch]
    return ids, mask, width


def read_jsonl(path):
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def append_jsonl(path, records):
    with path.open("a", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, separators=(",", ":")) + "\n")


def pack(out):
    temporary = out/(ARCHIVE + ".tmp")
    with ZipFile(temporary, "w", ZIP_DEFLATED) as z:
        for name in FILES:
            if (out/name).is_file():
                z.write(out/name, name)
    temporary.replace(out/ARCHIVE)


def restore(out, archive):
    if (out/"manifest.json").exists():
        return
    with ZipFile(archive) as z:
        for name in FILES:
            if name in z.namelist():
                (out/name).write_bytes(z.read(name))


def identity(manifest):
    keys = ("protocol", "target", "datasets", "max_new", "seed", "counts", "smoke", "prompts", "gpu0_layers", "eos",
            "family", "workload", "drafter")
    return {k: manifest[k] for k in keys if k in manifest}


def load_pools(lock, mbpp_revision, smoke, mbpp=True):
    from datasets import load_dataset
    gsm = load_dataset(GSM8K, name="main", split="train", revision=lock["datasets"][GSM8K])
    pools = {"gsm8k_train": [(f"gsm8k_train:{i}", r["question"]) for i, r in enumerate(gsm)], "math_train": []}
    for subject in MATH_SUBJECTS:
        rows = load_dataset(MATH, subject, split="train", revision=lock["rest_datasets"][MATH])
        pools["math_train"] += [(f"math_train:{subject}:{i}", r["problem"]) for i, r in enumerate(rows)]
    if not mbpp:
        return pools, []
    items = []
    for split in MBPP_SPLITS:
        rows = load_dataset(MBPP, "full", split=split, revision=mbpp_revision)
        items += [(f"mbpp_{split}:{r['task_id']}", mbpp_text(r)) for r in rows]
    if smoke:
        items = sorted(items)[:SMOKE_MBPP]
    return pools, items


def seed_plan(workload, seed_input, revisions, smoke=False):
    """The 16 seed problems of a bundle (8 per evaluation domain), as plan entries with role 'seed'.
    Math: the seed IDs of the pinned Qwen seed data (its first eight records of each domain, as
    benchmark_full_eval.seed_documents picks them). Code: configs/full_eval_code_200.json seeds."""
    if workload == "math":
        from benchmark_online_corpus import load_data
        data = load_data(seed_input)
        ids, seen = [], {}
        for record in data["corpus"]:
            domain = record["id"].split(":")[0]
            if seen.get(domain, 0) < 8:
                seen[domain] = seen.get(domain, 0) + 1
                ids.append(record["id"])
        excluded = sorted({r["id"] for r in data["corpus"] + data["prompts"]})
    else:
        config = json.loads((ROOT/WORKLOADS["code"]["config"]).read_text())
        ids = [f"{domain}:{i}" for domain in WORKLOADS["code"]["domains"] for i in config["seeds"][domain]]
        excluded = list(ids)
    texts = {}
    for domain in WORKLOADS[workload]["domains"]:
        texts[domain] = eval_rows(domain, revisions)
    seeds = [dict(id=pid, dataset=pid.split(":")[0], role="seed", text=texts[pid.split(":")[0]][int(pid.split(":")[1])])
             for pid in ids]
    if smoke:
        seeds = seeds[:2] + seeds[8:10]
    return seeds, excluded


def code_pools(revisions, smoke=False):
    """Self-OSS-Instruct instructions (the pool sampled for the code corpus) and every MBPP non-test item."""
    from datasets import load_dataset
    rows = load_dataset(SELF_OSS, split="train", revision=revisions[SELF_OSS])
    pool = [(f"self_oss:{r['id']}", r["instruction"]) for r in rows]
    mbpp = []
    for split in MBPP_SPLITS:
        part = load_dataset(MBPP, "full", split=split, revision=revisions[MBPP])
        mbpp += [(f"mbpp_{split}:{r['task_id']}", mbpp_text(r)) for r in part]
    if len(mbpp) + CORPUS_COUNTS["code"]["self_oss"] != CODE_CORPUS_SIZE:
        raise ValueError(f"Expected {CODE_CORPUS_SIZE - CORPUS_COUNTS['code']['self_oss']} MBPP non-test items, "
                         f"found {len(mbpp)}")
    if smoke:
        mbpp = sorted(mbpp)[:SMOKE_MBPP]
    return {"self_oss": pool}, mbpp


def resolve(kind, name, pinned=None):
    """A pinned revision, else the repository's current commit (recorded in the manifest)."""
    if pinned:
        return pinned
    from huggingface_hub import HfApi
    info = HfApi().model_info(name) if kind == "model" else HfApi().dataset_info(name)
    return info.sha


def generate(model, batch, eos, pad, max_new):
    import torch
    ids, mask, width = left_pad(batch, pad)
    with torch.inference_mode():
        out = model.generate(input_ids=torch.tensor(ids, device=model.device),
                             attention_mask=torch.tensor(mask, device=model.device),
                             max_new_tokens=max_new, do_sample=False, temperature=None, top_p=None, top_k=None,
                             # Qwen's generation_config sets repetition_penalty 1.05; the Main target is pure greedy.
                             repetition_penalty=1.0, eos_token_id=list(eos), pad_token_id=pad, use_cache=True)
    return [trim(row[width:].tolist(), set(eos), pad) for row in out]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--revision", required=True, help="source commit SHA recorded in the manifest")
    parser.add_argument("--max-new", type=int, default=256)
    parser.add_argument("--batch", type=int, default=24)
    parser.add_argument("--hours", type=float, default=9.0)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--smoke", action="store_true", help="4 + 4 + 4 prompts, 64 tokens")
    parser.add_argument("--no-mbpp", action="store_true", help="skip G1b")
    parser.add_argument("--mbpp-revision")
    parser.add_argument("--family", choices=("qwen", "llama"), default="qwen")
    parser.add_argument("--workload", choices=tuple(WORKLOADS), default="math")
    parser.add_argument("--seed-input", help="pinned Qwen seed data (math bundles take its 16 seed IDs)")
    args = parser.parse_args()
    if not 1 <= args.max_new <= 1024 or args.batch < 1 or not 0 < args.hours < 48:
        parser.error("--max-new must be 1..1024, --batch >= 1 and --hours in (0, 48)")
    bundle = (args.family, args.workload) != ("qwen", "math")
    if bundle and args.workload == "math" and not args.seed_input:
        parser.error("a math bundle needs --seed-input (the pinned seed data)")
    if (args.family, args.workload) == ("llama", "code"):
        parser.error("one axis at a time: Llama on math, or Qwen on code")
    started = perf_counter()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    if args.resume:
        restore(out, args.resume)

    import torch
    from huggingface_hub import HfApi, snapshot_download
    from transformers import AutoTokenizer, GenerationConfig
    from suffix_lab.runtime import load_target

    if torch.cuda.device_count() != 2 or any("T4" not in torch.cuda.get_device_name(i) for i in (0, 1)):
        raise RuntimeError("Select GPU T4 x2")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    lock = json.loads((ROOT/"source-lock.json").read_text())
    old = json.loads((out/"manifest.json").read_text()) if (out/"manifest.json").is_file() else None
    spec = family_spec(args.family)
    target = spec["target"]
    gpu0_layers = GPU0_LAYERS if not bundle else spec["corpus_gpu0_layers"]
    old_models = (old or {}).get("models", {})
    old_datasets = (old or {}).get("datasets", {})
    models = {target: resolve("model", target, lock["models"].get(target) or old_models.get(target)),
              spec["drafter"]: resolve("model", spec["drafter"], lock["models"].get(spec["drafter"])
                                       or old_models.get(spec["drafter"]))}
    target_rev = models[target]
    max_new = 64 if args.smoke else args.max_new
    if not bundle:
        mbpp_rev = args.mbpp_revision or old_datasets.get(MBPP) or HfApi().dataset_info(MBPP).sha
        datasets = {GSM8K: lock["datasets"][GSM8K], MATH: lock["rest_datasets"][MATH], MBPP: mbpp_rev}
        counts = SMOKE_COUNTS if args.smoke else COUNTS
        pools, mbpp = load_pools(lock, mbpp_rev, args.smoke)
        prompts = plan(pools, counts, () if args.no_mbpp else mbpp)
        seeds, excluded = [], []
    elif args.workload == "math":
        datasets = {GSM8K: lock["datasets"][GSM8K], MATH: lock["rest_datasets"][MATH],
                    MATH500: lock["datasets"][MATH500]}
        counts = SMOKE_COUNTS if args.smoke else CORPUS_COUNTS["math"]
        pools, _ = load_pools(lock, None, args.smoke, mbpp=False)
        prompts = plan(pools, counts)
        seeds, excluded = seed_plan("math", args.seed_input, datasets, args.smoke)
    else:
        datasets = {name: args.mbpp_revision if name == MBPP and args.mbpp_revision else
                    old_datasets.get(name) or resolve("dataset", name) for name in (MBPP, HUMANEVAL, SELF_OSS)}
        counts = {"self_oss": 4} if args.smoke else CORPUS_COUNTS["code"]
        pools, mbpp = code_pools(datasets, args.smoke)
        prompts = plan(pools, counts, mbpp)
        seeds, excluded = seed_plan("code", None, datasets, args.smoke)
    for p in prompts:
        p.setdefault("role", "memory")
    prompts = seeds + prompts
    path = snapshot_download(target, revision=target_rev, allow_patterns=PATTERNS)
    if bundle:
        # Fail now, not after hours of generation, if the drafter cannot share the target's token IDs.
        from suffix_lab.runtime import tokenizers
        drafter_path = snapshot_download(spec["drafter"], revision=models[spec["drafter"]],
                                         allow_patterns=["*.json", "*.txt", "*.model"])
        tokenizers({target: path, spec["drafter"]: drafter_path}, target)
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    configured = GenerationConfig.from_pretrained(path, local_files_only=True).eos_token_id
    eos = sorted({tokenizer.eos_token_id, *(configured if isinstance(configured, list) else [configured])} - {None})
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos[0]
    for p in prompts:
        p["prompt_tokens"] = list(tokenizer.apply_chat_template([{"role": "user", "content": p["text"]}],
                                                                tokenize=True, add_generation_prompt=True))
    manifest = dict(protocol="memory-bundle-v2" if bundle else "memory-scaling-corpus-v1",
                    source_revision=args.revision, target=dict(name=target, revision=target_rev),
                    datasets=datasets, max_new=max_new, seed=SEED, counts=counts, smoke=args.smoke,
                    gpu0_layers=gpu0_layers, eos=eos, pad=pad,
                    decoding="greedy, left-padded batches (FP16 near-ties may differ from unbatched greedy)",
                    chat_template_sha256=sha256(tokenizer.chat_template.encode()).hexdigest(),
                    torch=torch.__version__, gpus=[torch.cuda.get_device_name(i) for i in (0, 1)],
                    prompts=[dict(id=p["id"], dataset=p["dataset"],
                                  prompt_sha256=sha256(json.dumps(p["prompt_tokens"]).encode()).hexdigest())
                             for p in prompts], finished=False)
    if bundle:
        manifest.update(family=args.family, workload=args.workload, models=models,
                        drafter=dict(name=spec["drafter"], revision=models[spec["drafter"]]),
                        excluded_ids=excluded, seed_ids=[p["id"] for p in seeds])
    if old is not None and identity(old) != identity(manifest):
        raise ValueError("The output folder holds a different configuration; use a new --output")
    (out/"manifest.json").write_text(json.dumps(manifest, indent=1))
    done = {r["id"] for r in read_jsonl(out/"outputs.jsonl")}
    todo = [p for p in prompts if p["id"] not in done]
    budget = args.hours * 3600
    paused = False
    if todo:
        model, _, _ = load_target(path, dict(target_precision="fp16", target_gpu0_layers=gpu0_layers,
                                             exclude_inter_gpu_transfer_time=False))
        with torch.inference_mode():
            probe = model(torch.tensor([todo[0]["prompt_tokens"]], device=model.device)).logits[0, -1]
        if not torch.isfinite(probe).all():
            raise FloatingPointError("Non-finite target logits in FP16; stop and report")
        size, spent, i = args.batch, [], 0
        while i < len(todo):
            elapsed = perf_counter() - started
            if spent and elapsed + 1.3 * max(spent) > budget:
                paused = True
                break
            chunk = todo[i:i + size]
            t0 = perf_counter()
            try:
                results = generate(model, [p["prompt_tokens"] for p in chunk], eos, pad, max_new)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                if size == 1:
                    raise
                size = max(1, size // 2)
                print(f"Out of memory: batch size now {size}", flush=True)
                continue
            seconds = perf_counter() - t0
            records = [dict(id=p["id"], dataset=p["dataset"], prompt_tokens=p["prompt_tokens"], output_tokens=tokens,
                            hit_eos=hit, batch_size=len(chunk), **({"role": p["role"]} if bundle else {}))
                       for p, (tokens, hit) in zip(chunk, results)]
            append_jsonl(out/"outputs.jsonl", records)
            pack(out)
            spent.append(seconds)
            i += len(chunk)
            made = sum(len(r["output_tokens"]) for r in records)
            print(f"[{len(done) + i}/{len(prompts)}] batch {len(chunk)}: {made} tokens in {seconds:.1f} s "
                  f"({made / seconds:.0f} tok/s), eos {sum(r['hit_eos'] for r in records)}/{len(records)}",
                  flush=True)
    finished = {r["id"] for r in read_jsonl(out/"outputs.jsonl")}
    manifest["finished"] = all(p["id"] in finished for p in prompts)
    (out/"manifest.json").write_text(json.dumps(manifest, indent=1))
    pack(out)
    print(out/ARCHIVE, flush=True)
    if paused:
        print("Paused: rerun with --resume pointing at the archive above to finish the remaining prompts.",
              flush=True)
        raise SystemExit(3)


if __name__ == "__main__":
    main()
