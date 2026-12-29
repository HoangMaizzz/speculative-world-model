"""MimirDraft, Kaggle session 12: scenario 9 of the script of 28/12/2026 (evening), selection and reference rule on the GPU.

Qwen2.5-1.5B -> 7B, the 300 holdout prompts, W = 64, the store of 6,032 math and code texts, FP16, greedy, up to 256 new tokens, ten arms per
prompt in a Williams order:
  plain store          target_ar; suffix_decoding+mem_all; nomem (same drafter, no memory); tuned64_fc (the tuned fixed policy alone, pi_0);
                       mimir64_fc (MimirDraft-L alone); select64 (MimirDraft: selection among 5 policies, reference rule)
  4 useless sources    suffix_decoding+mem_all_noise4; tuned64_fc_noise4; mimir64_fc_noise4; select64_noise4 (10 policies, pi_0 without the sources)
A useless source is a copy of the store whose next tokens are drawn at random from the same text (test 2 of session 1).

Costs. Before the first prompt, pi_0 with the cost rule of the earlier sessions decodes 20 prompts outside the holdout. Milliseconds per
drafter call and tokens per millisecond of the last 16 go to costs.json; every arm of ours uses these two numbers and nothing timed later.
SuffixDecoding gets a quarter of the (context, wrong token) pairs of the useless sources, with contexts of up to 8 tokens: all of them would
need over 20 GB in its tree. This favours the baseline.

Checks, resume and files are those of mimir_session.py. Predictions: docs/MEMORY_E2E_PREDICTIONS.vi.md, P178-P189. Scoring: mimir_score9.py.
Exit code 3: paused at the time budget; run again with --resume."""

import argparse
import ctypes as C
import json
from pathlib import Path
import sys
from time import perf_counter

from mimir_session import LIMIT, TARGET, pack, phase, restore

ARCHIVE, PHASE = "mimir_session12.zip", "scenario9"
SUFFIX, SUFFIX_NOISE = "suffix_decoding+mem_all", "suffix_decoding+mem_all_noise4"
GUIDE, MIMIR = "tuned64_fc", "select64"
SAME = (GUIDE, MIMIR, "select64_noise4")        # pi_0 alone and the two decoders that follow it must write the same drafts
SHARE, CONTEXT, SOURCES = 4, 8, 4
CALIBRATION, SKIP = 20, 4


def workload():
    """holdout prompts, 20 prompts outside it (5 per dataset), store texts, EOS ids, model revisions"""
    import mimir_session2
    from mimir_session5 import workload as holdout
    prompts, documents, eos, models = holdout("holdout")
    outside, taken = [], {}
    work = mimir_session2.workload()[0]
    for i, d, t in (*work["switch"][0],):
        if taken.setdefault(d, 0) < CALIBRATION // 4:
            taken[d] += 1
            outside.append((i, d, t))
    assert len(outside) == CALIBRATION and len(taken) == 4 and not {i for i, _, _ in outside} & {i for i, _, _ in prompts}
    return prompts, outside, documents, eos, models


def useless_pairs(documents, share=SHARE, seed=1):
    """(context, wrong next token) sequences of the useless sources, every `share`-th pair"""
    from mimir_engine import ints, library
    lib = library()
    for k in range(SOURCES):
        g, at = lib.rng_new(seed, k), k
        for doc in documents:
            wrong = (C.c_int * len(doc))()
            lib.rng_next(g, ints(doc), len(doc), wrong)
            for i in range(1, len(doc)):
                at += 1
                if at % share == 0:
                    yield list(doc[max(0, i - CONTEXT):i]) + [wrong[i]]
        lib.rng_free(g)


class Published:
    """SuffixDecoding with the store, without and (`noisy`) with the useless sources; the form of mimir_session5.Public"""
    rest = None

    def __init__(self, documents, p, eos, limit, suffix_build, share=SHARE, noisy=True):
        from benchmark_full_eval import RunState
        from build_suffix_decoding import load
        from related_baselines import SuffixProposer, target_only
        cache = load(suffix_build)
        plain = SuffixProposer(cache, seed_documents=documents)
        self.arms, self.proposers, self.state, self.others = (SUFFIX,), {SUFFIX: plain}, RunState(suffix_mem=plain), {}
        if noisy:
            tree = SuffixProposer(cache, seed_documents=documents)
            for i, pair in enumerate(useless_pairs(documents, share)):
                tree.cache.start_request(f"useless{i}", [])
                tree.cache.add_active_response(f"useless{i}", pair)
                tree.cache.stop_request(f"useless{i}")
            self.arms, self.proposers[SUFFIX_NOISE] = (SUFFIX, SUFFIX_NOISE), tree
            self.others[SUFFIX_NOISE] = lambda prompt: target_only(p, prompt, eos, limit, tree)

    def save(self, out, name, count):
        pass                # both trees follow from the logged outputs

    def load(self, out, name, prompts, rows):
        for arm, proposer in self.proposers.items():
            proposer.replay([(prompt, row["runs"][arm]["tokens"]) for (_, _, prompt), row in zip(prompts, rows)])


def calibrate(out, prompts, documents, eos, q, p, limit, skip=SKIP):
    """The two frozen costs, measured once per session on prompts outside the holdout"""
    from dataclasses import replace
    from benchmark_online_corpus import atomic
    from frontier_e2e_core import Handoff
    from mimir_engine import SCENARIO9, Engine, run
    path = out/"costs.json"
    if path.is_file():
        return json.loads(path.read_bytes())
    cfg = replace(SCENARIO9[GUIDE], stop="cost")
    engine, state, rows = Engine(cfg, eos, q.config.vocab_size, documents), Handoff(mode="cost"), []
    for pid, _, prompt in prompts:
        r = run(q, p, prompt, engine, eos, limit, state)
        rows.append(dict(id=pid, tokens=len(r["tokens"]), **{k: r["counts"][k] for k in ("draft_forwards", "rounds", "draft_ms", "verify_ms")}))
    kept = rows[skip:]
    total = {k: sum(r[k] for r in kept) for k in kept[0] if k != "id"}
    costs = dict(q_ms=total["draft_ms"] / total["draft_forwards"], rate=total["tokens"] / (total["draft_ms"] + total["verify_ms"]),
                 p_ms=total["verify_ms"] / total["rounds"], guide=GUIDE, skipped=skip, prompts=rows)
    atomic(path, costs)
    print(f"Frozen costs: {costs['q_ms']:.2f} ms per drafter call, {1000*costs['rate']:.2f} tokens per second of rounds", flush=True)
    return json.loads(path.read_bytes())


def experiment(out, prompts, documents, eos, q, p, limit, left, suffix_build, costs, share=SHARE):
    import mimir_engine
    from mimir_selection import make, rule
    return phase(out, PHASE, prompts, mimir_engine.SCENARIO9, lambda cfg: make(cfg, eos, q.config.vocab_size, documents), q, p, eos, limit, left,
                 archive=ARCHIVE, fatal=True, public=Published(documents, p, eos, limit, suffix_build, share), same_drafts=SAME,
                 rule=lambda cfg: rule(cfg, costs["q_ms"], costs["rate"])) is not None


def main():
    started = perf_counter()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--hours", type=float, default=11.)
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    from dataclasses import asdict
    import tempfile
    import torch
    import transformers
    from huggingface_hub import snapshot_download
    from threadpoolctl import threadpool_limits
    from benchmark_full_eval import make_infer
    from benchmark_online_corpus import atomic, canonical
    from suffix_lab.runtime import load_model, load_target
    import device_profile
    from machine_info import machine
    from mimir_engine import SCENARIO9, library, run
    import mimir_selection
    from model_families import FAMILIES

    suffix_build = Path(tempfile.gettempdir())/"mimir_suffix_build"
    devices = device_profile.check(torch)
    library()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    prompts, outside, documents, eos, models = workload()
    family, out = FAMILIES["qwen"], args.output
    out.mkdir(parents=True, exist_ok=True)
    if args.resume:
        restore(out, args.resume, (PHASE, "costs.json"))
    paths = {name: snapshot_download(name, revision=models[name], allow_patterns=["*.json", "*.safetensors", "*.txt"]) for name in (family["drafter"], family["target"])}
    q = load_model(paths[family["drafter"]], device_profile.drafter_device())
    p, _, _ = load_target(paths[family["target"]], dict(target_precision="fp16", target_gpu0_layers=family["eval_gpu0_layers"],
                                                        exclude_inter_gpu_transfer_time=False, single_device=device_profile.single()))
    manifest = json.loads(canonical(dict(
        protocol="mimir-scenario9-v1", session=12, setting=PHASE, revision=args.revision, models=models, limit=LIMIT, prompts=[i for i, _, _ in prompts],
        calibration=[i for i, _, _ in outside], arms={TARGET: None, SUFFIX: None, SUFFIX_NOISE: dict(share_of_pairs=1/SHARE, context=CONTEXT),
                                                    **{a: asdict(c) for a, c in SCENARIO9.items()}},
        policies=mimir_selection.KINDS, guide="tuned", draw_seed=1, noise_seed=1, order="Williams", attention=[q.config._attn_implementation, p.config._attn_implementation],
        devices=devices, torch=str(torch.__version__), transformers=transformers.__version__, cuda=torch.version.cuda, dtype="float16")))
    path = out/"manifest.json"
    if path.is_file():
        old = json.loads(path.read_bytes())
        if {k: v for k, v in old.items() if k not in ("machine", "costs")} != manifest:
            raise ValueError("The resumed results come from different code, prompts or hardware")
    with torch.inference_mode(), threadpool_limits(limits=2):
        prompt = outside[0][2]          # untimed warm-up of every arm, on memories that are thrown away
        warm = Published(documents[:16], p, eos, 24, suffix_build)
        infer = make_infer(q, p, eos, 24, warm.state, measure=False)
        for arm in (TARGET, SUFFIX):
            infer(prompt, None, arm)
        warm.others[SUFFIX_NOISE](prompt)
        for cfg in SCENARIO9.values():
            run(q, p, prompt, mimir_selection.make(cfg, eos, q.config.vocab_size, documents[:16]), eos, 24, mimir_selection.rule(cfg, 45., .05))
        costs = calibrate(out, outside, documents, eos, q, p, LIMIT)
        atomic(path, manifest | dict(costs={k: costs[k] for k in ("q_ms", "rate")}, machine=machine()))
        print(f"Ready after {(perf_counter()-started)/60:.1f} min", flush=True)
        finished = experiment(out, prompts, documents, eos, q, p, LIMIT, lambda: args.hours*3600 - (perf_counter()-started), suffix_build, costs)
    atomic(out/"status.json", dict(finished=finished))
    pack(out, ARCHIVE)
    print(f"{'Finished' if finished else 'Paused'}: {out/ARCHIVE}", flush=True)
    if not finished:
        sys.exit(3)


if __name__ == "__main__":
    main()
