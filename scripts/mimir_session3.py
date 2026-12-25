"""MimirDraft, Kaggle session 3: prompts never used to design it, and a public benchmark. Qwen2.5-1.5B -> 7B.

  holdout  test 6: 300 held-out prompts (75 MATH-500, 75 GSM8K, 50 HumanEval, 100 MBPP, interleaved), one store holding the math
           and the code texts; target alone and six tree arms, all parameters fixed before the run
  spec     test 5: Spec-Bench, six groups of 40 questions (MT-Bench: the first five of each category, two turns; the other
           groups: the first 40), math store only; target alone, Token Recycling and four tree arms

Requests of `spec` come in one shuffled stream (seed 1), the two turns of a conversation in a row. The second turn sees the
answer that the target gave to the first turn in the run of 19/12, the same for every arm. Every arm keeps its own state across
requests: stores, weights and stop rule; Token Recycling its matrix.
Decoding, checks, resume and files are those of mimir_session.py.
Predictions: docs/MEMORY_E2E_PREDICTIONS.vi.md, P112, P113, P127-P131. Scoring: mimir_score3.py.
Exit code 3: paused at the time budget; run again with --resume."""

import argparse
import hashlib
import json
from pathlib import Path
from random import Random
import sys
from time import perf_counter
from zipfile import ZipFile

from mimir_session import LIMIT, RECYCLING, TARGET, pack, phase, restore

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = "mimir_session3.zip"
PHASES = ("holdout", "spec")
QUESTIONS = ROOT/"experiments/review_2026-12-17/SpecBench_2_nhom/question.jsonl"
QUESTIONS_BLOB = "2498d09719b92937c9408f9d7e6efbeaaceb0413"      # git blob of the authors' file
GROUPS = ("mt", "translation", "summarization", "qa", "math_reasoning", "rag")
PER_GROUP, SPEC_SEED = 40, 1


def spec_questions():
    """[(question id, group, first user message)] of the 240 questions, in file order"""
    raw = QUESTIONS.read_bytes()
    assert hashlib.sha1(b"blob %d\0" % len(raw) + raw).hexdigest() == QUESTIONS_BLOB
    chosen, seen = [], {}
    for row in map(json.loads, raw.decode().splitlines()):
        number, category = int(row["question_id"]), row["category"]
        group, most = ("mt", 5) if 81 <= number <= 160 else (category, PER_GROUP)
        seen[category] = seen.get(category, 0) + 1
        if seen[category] <= most:
            chosen.append((number, group, row["turns"][0]))
    assert {g: sum(x == g for _, x, _ in chosen) for g in GROUPS} == dict.fromkeys(GROUPS, PER_GROUP) and len(chosen) == 240
    return chosen


def spec_prompts(encode):
    """[(id "question:turn", group, tokens)]. `encode`: user message -> tokens. MT-Bench prompts (with the stored first answer)
    come from the run of 19/12, whose summarization prompts also test `encode`."""
    with ZipFile(ROOT/"experiments/specbench/specbench_checkpoint.zip") as z:
        known = {(int(r["question_id"]), int(r["turn"])): r["prompt_tokens"]
                 for r in (json.loads(z.read(n)) for n in z.namelist() if n.startswith("rows/"))}
    questions = spec_questions()
    Random(SPEC_SEED).shuffle(questions)
    out = []
    for number, group, text in questions:
        tokens = list(encode(text))
        if (number, 1) in known:
            assert tokens == known[number, 1], f"question {number}: tokens differ from the run of 19/12"
        out.append((f"{number}:1", group, tokens))
        if group == "mt":
            out.append((f"{number}:2", group, known[number, 2]))
    assert len(out) == 280
    return out


def workload():
    """holdout prompts [(id, dataset, tokens)], {phase: documents}, EOS ids, model revisions, weights of the frozen arm"""
    from round_value import corpora
    with ZipFile(ROOT/"experiments/archive/full_eval_results_holdout.zip") as z:
        log = json.loads(z.read("manifest.json"))
    (math_seeds, math), (code_seeds, code) = corpora("qwen_math"), corpora("qwen_code")
    weights = json.loads((ROOT/"configs/mimir_mix_weights.json").read_text())
    prompts = [(p["id"], p["dataset"], p["prompt_tokens"]) for p in log["prompts"]]
    assert len(prompts) == 300 and not {i for i, _, _ in prompts} & set(weights["prompts"])
    return (prompts, dict(holdout=math_seeds + code_seeds + math + code, spec=math_seeds + math), set(log["eos"]), log["models"], weights["weights"])


def experiment(out, work, documents, eos, weights, q, p, limit, left):
    from mimir_engine import HOLDOUT, SPEC, Engine
    for name, configs, options in (("holdout", HOLDOUT, dict(fatal=True)), ("spec", SPEC, dict(fatal=False, recycling=True))):
        if phase(out, name, work[name], configs, lambda cfg, name=name: Engine(cfg, eos, q.config.vocab_size, documents[name], weights),
                 q, p, eos, limit, left, archive=ARCHIVE, **options) is None:
            return False
    return True


def main():
    started = perf_counter()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--hours", type=float, default=11.)
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    from dataclasses import asdict
    import torch
    import transformers
    from huggingface_hub import snapshot_download
    from threadpoolctl import threadpool_limits
    from transformers import AutoTokenizer
    from benchmark_full_eval import RunState, make_infer
    from benchmark_online_corpus import atomic, canonical
    from suffix_lab.runtime import load_model, load_target
    import device_profile
    from frontier_e2e_core import Handoff
    from mimir_engine import HOLDOUT, SPEC, Engine, library, run
    from model_families import FAMILIES
    from related_baselines import TokenRecyclingProposer

    devices = device_profile.check(torch)
    library()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    holdout, documents, eos, models, weights = workload()
    family = FAMILIES["qwen"]
    paths = {name: snapshot_download(name, revision=models[name], allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model"])
             for name in (family["drafter"], family["target"])}
    tokenizer = AutoTokenizer.from_pretrained(paths[family["target"]], local_files_only=True)

    def encode(text):
        shown = tokenizer.apply_chat_template([dict(role="user", content=text)], tokenize=False, add_generation_prompt=True)
        return tokenizer(shown, add_special_tokens=False).input_ids
    work = dict(holdout=holdout, spec=spec_prompts(encode))
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    if args.resume:
        restore(out, args.resume, (*PHASES, "state"))
    q = load_model(paths[family["drafter"]], device_profile.drafter_device())
    p, _, _ = load_target(paths[family["target"]], dict(target_precision="fp16", target_gpu0_layers=family["eval_gpu0_layers"],
                                                        exclude_inter_gpu_transfer_time=False, single_device=device_profile.single()))
    manifest = json.loads(canonical(dict(
        protocol="mimir-session3-v1", revision=args.revision, models=models, limit=LIMIT,
        prompts={name: [i for i, _, _ in w] for name, w in work.items()},
        prompt_tokens_sha256={name: hashlib.sha256(json.dumps([t for _, _, t in w]).encode()).hexdigest() for name, w in work.items()},
        arms=dict(holdout={TARGET: None, **{a: asdict(c) for a, c in HOLDOUT.items()}},
                  spec={TARGET: None, RECYCLING: None, **{a: asdict(c) for a, c in SPEC.items()}}),
        spec_seed=SPEC_SEED, order="Williams", attention=[q.config._attn_implementation, p.config._attn_implementation], devices=devices,
        torch=str(torch.__version__), transformers=transformers.__version__, cuda=torch.version.cuda, dtype="float16")))
    path = out/"manifest.json"
    if path.is_file() and json.loads(path.read_bytes()) != manifest:
        raise ValueError("The resumed results come from different code, prompts or hardware")
    atomic(path, manifest)
    with torch.inference_mode(), threadpool_limits(limits=2):
        prompt = holdout[0][2]                  # untimed warm-up of every arm, on memories that are thrown away
        infer = make_infer(q, p, eos, 24, RunState(recycling=TokenRecyclingProposer(p.config.vocab_size)), measure=False)
        for arm in (TARGET, RECYCLING):
            infer(prompt, None, arm)
        for cfg in (HOLDOUT | SPEC).values():
            run(q, p, prompt, Engine(cfg, eos, q.config.vocab_size, documents["spec"][:16], weights), eos, 24, Handoff(mode=cfg.stop) if cfg.stop else None)
        # the longest request must fit in memory before hours are spent
        longest = max((t for w in work.values() for _, _, t in w), key=len)
        infer(longest, None, RECYCLING)
        run(q, p, longest, Engine(SPEC["mimir64"], eos, q.config.vocab_size, documents["spec"][:16], weights), eos, 24, Handoff(mode="cost"))
        print(f"Ready after {(perf_counter()-started)/60:.1f} min; longest request {len(longest)} tokens", flush=True)
        finished = experiment(out, work, documents, eos, weights, q, p, LIMIT, lambda: args.hours*3600 - (perf_counter()-started))
    atomic(out/"status.json", dict(finished=finished))
    pack(out, ARCHIVE)
    print(f"{'Finished' if finished else 'Paused'}: {out/ARCHIVE}", flush=True)
    if not finished:
        sys.exit(3)


if __name__ == "__main__":
    main()
