"""MimirDraft, Kaggle sessions 5-11: the final method against published baselines, all in one session per setting.

  session 8  holdout Qwen2.5-1.5B -> 7B, the 300 prompts of session 3 (75 MATH-500, 75 GSM8K, 50 HumanEval, 100 MBPP), one math + code store
  session 7  llama   Llama-3.2-1B -> 3.1-8B, the 200 math prompts; EAGLE-3 follows on the same prompts (kaggle_mimir.py)
  session 5  math    Qwen2.5-1.5B -> 7B, 100 MATH-500 + 100 GSM8K      replaced by session 8 on 27/12: the method's learning rate and
  session 6  code    Qwen2.5-1.5B -> 7B, 100 HumanEval + 100 MBPP      key length were chosen on these prompts

Prompts, stores, models and MimirDraft are those of sessions 1 to 3; nothing in the method changed since. Arms:
  target_ar, fixed32 (the old method, to tie this session to the earlier ones), mimir64 (the final method)
  hf_pld, hf_assisted        Hugging Face prompt lookup and assisted generation, unmodified
  token_recycling            its matrix kept across requests
  suffix_decoding            official C++ core, tree of the request and of all earlier outputs, started from the seed texts
  suffix_decoding+mem_all    the same, started from all texts of MimirDraft's store (3,016; holdout 6,032)
  rest+mem_all               REST with those texts as its datastore
  ouro4_hist                 Ouroboros, phrase pool kept across requests (Qwen only: its adapter is written for Qwen)
So every baseline that can use a store also runs with the store that MimirDraft has. Details: related_baselines.py, ouro_qwen.py.


Sessions 9 (holdout6) and 10 (llama6): scenario 6 of the script of 27/12, evening. Same prompts and stores as 8 and 7; they replace 8.
  Six arms of ours (mimir_engine.SCENARIO6): fixed64, tuned64, bucket64_drafts, mimir64, mimirx64 with a stop rule and hedge nodes that
  see the drafter's greedy chain only, so all five draft the same tokens after the same text (checked per prompt), and mimir64_cost
  with the stop rule of the earlier sessions. Public: HF prompt lookup, REST + store, Token Recycling, SuffixDecoding with and without
  the store; holdout6 also runs Ouroboros, llama6 HF assisted generation, and llama6 ends with EAGLE-3.
  Since 28/12 llama6 also runs fixed32 and mimir_engine.OLD_RULE (fixed64, tuned64, mimir64, mimirx64 with the earlier stop rule), so it
  holds every arm of session 7 (whose mimir64 is mimir64_cost here) and gives the Llama half of P145 and P147-P151.
Session 11 (holdout_cost): the 300 holdout prompts, the four OLD_RULE arms, the target and the strongest public baseline: whether
  MimirDraft and the tuned fixed policy differ under the stop rule of the speed table. Predictions P152-P168, scoring mimir_score6.py.

Settings holdout_gb10 and llama_gb10 belong to mimir_gb10_main.py (one GB10; llama_gb10 also has DFlash).

Decoding, checks, resume and files are those of mimir_session.py. --setting access only checks that Llama can be downloaded.
Predictions: docs/MEMORY_E2E_PREDICTIONS.vi.md, P145 and P147-P151. Scoring: mimir_score5.py.
Exit code 3: paused at the time budget; run again with --resume."""

import argparse
import json
from pathlib import Path
import sys
from time import perf_counter

from mimir_session import LIMIT, RECYCLING, TARGET, load_recycling, pack, phase, restore, save_recycling

ROOT = Path(__file__).resolve().parents[1]
SESSION = dict(math=5, code=6, llama=7, holdout=8, holdout6=9, llama6=10, holdout_cost=11)
SCENARIO6 = dict(holdout6="holdout", llama6="llama", holdout_cost="holdout", holdout_gb10="holdout", llama_gb10="llama")      # setting: the prompts it runs
OURS, OLD, COST = "mimir64", "fixed32", "mimir64_cost"
SUFFIX, SUFFIX_STORE, REST_STORE, OUROBOROS = "suffix_decoding", "suffix_decoding+mem_all", "rest+mem_all", "ouro4_hist"
PUBLIC = ("hf_pld", "hf_assisted", RECYCLING, SUFFIX, SUFFIX_STORE, REST_STORE, OUROBOROS)
SEEDS = dict(math=16, code=16, llama=16, holdout=32)      # the first texts of a store: eight per dataset
EAGLE_TREE = (16, 4, 6)     # the best of seven trees on T4 (sweep of 18/12 on 40 of these prompts, experiments/eagle_tune)


def public_arms(setting):
    if setting in ("holdout_cost", "holdout_gb10"):
        return (SUFFIX_STORE,)
    if setting == "llama_gb10":
        return (SUFFIX_STORE, RECYCLING)
    if setting == "holdout6":
        return ("hf_pld", REST_STORE, RECYCLING, SUFFIX, SUFFIX_STORE, OUROBOROS)
    return tuple(a for a in PUBLIC if setting not in ("llama", "llama6") or a != OUROBOROS)


def seeds(setting):
    return SEEDS[SCENARIO6.get(setting, setting)]


def archive(setting):
    return f"mimir_session{SESSION[setting]}.zip"


class Public:
    """The published baselines of one setting and the state they keep across requests"""

    def __init__(self, arms, documents, seeds, vocab, suffix_build):
        from benchmark_full_eval import RunState
        from build_suffix_decoding import load
        from ouro_qwen import LEVEL, WINDOW
        from ouroboros_reference.cache_engine import CacheEngine
        from related_baselines import RestDatastore, RestProposer, SuffixProposer, TokenRecyclingProposer
        cache = load(suffix_build)
        self.arms = tuple(arms)
        self.state = RunState(recycling=TokenRecyclingProposer(vocab), suffix=SuffixProposer(cache, seed_documents=documents[:seeds]),
                              suffix_mem=SuffixProposer(cache, seed_documents=documents),
                              ouro=CacheEngine(LEVEL, WINDOW) if OUROBOROS in arms else None)
        self.rest = RestProposer(RestDatastore([t for d in documents for t in d]))

    def save(self, out, name, count):
        """What no log can rebuild; written just before the prompt's own file, like Token Recycling in mimir_session.py"""
        from benchmark_online_corpus import atomic
        save_recycling(out, name, count, self.state.recycling.adj)
        if self.state.ouro is not None:
            atomic(out/f"state/{name}_ouro.json", dict(count=count, pool=[[k, v] for k, v in self.state.ouro.token_map.items()]))

    def load(self, out, name, prompts, rows):
        load_recycling(out, name, len(rows), self.state.recycling.adj)
        for arm, proposer in ((SUFFIX, self.state.suffix), (SUFFIX_STORE, self.state.suffix_mem)):
            if arm in self.arms:
                proposer.replay([(prompt, row["runs"][arm]["tokens"]) for (_, _, prompt), row in zip(prompts, rows)])
        if self.state.ouro is not None:
            saved = json.loads((out/f"state/{name}_ouro.json").read_bytes())
            assert saved["count"] in (len(rows), len(rows) + 1), f"{name}: the Ouroboros pool is for another prompt"
            self.state.ouro.token_map = {int(k): [tuple(p) for p in v] for k, v in saved["pool"]}


def workload(setting):
    """prompts [(id, dataset, tokens)], seed texts then store texts, EOS ids, model revisions"""
    setting = SCENARIO6.get(setting, setting)
    if setting == "math":
        import mimir_session
        prompts, documents, eos, models, _ = mimir_session.workload()
    elif setting == "holdout":
        import mimir_session3
        prompts, stores, eos, models, _ = mimir_session3.workload()
        documents = stores["holdout"]
    else:
        import mimir_session2
        work, pairs, _, _ = mimir_session2.workload()
        prompts, documents = work[setting]
        models, eos = pairs["llama" if setting == "llama" else "qwen"]
    assert (len(prompts), len(documents)) == ((300, 6032) if setting == "holdout" else (200, 3016))
    return prompts, documents, eos, models


def configs(setting):
    from mimir_engine import OLD_RULE, SPEED, SCENARIO6 as ARMS
    if setting in SCENARIO6:
        return dict(holdout6=ARMS, llama6={OLD: SPEED[OLD]} | ARMS | OLD_RULE, holdout_cost=OLD_RULE,
                    **dict.fromkeys(("holdout_gb10", "llama_gb10"), {a: OLD_RULE[a] for a in ("tuned64_cost", COST)}))[setting]
    return {a: SPEED[a] for a in (OLD, OURS)}


def experiment(out, setting, prompts, documents, eos, q, p, limit, left, suffix_build):
    from mimir_engine import Engine
    ours = configs(setting)
    chain = tuple(a for a, c in ours.items() if c.stop == "token")
    public = Public(public_arms(setting), documents, seeds(setting), p.config.vocab_size, suffix_build)
    return phase(out, setting, prompts, ours, lambda cfg: Engine(cfg, eos, q.config.vocab_size, documents), q, p, eos, limit, left,
                 archive=archive(setting), fatal=True, public=public, same_drafts=chain) is not None


def export_for_eagle(out, folder, setting="llama"):
    """The Llama session as eagle3_tune.py reads its reference: same prompts, the target and MimirDraft (every stop rule) on each"""
    prompts = workload("llama")[0]
    rows = [json.loads(f.read_bytes()) for f in sorted((out/setting).glob("*.json"))]
    assert [r["id"] for r in rows] == [i for i, _, _ in prompts]
    models = json.loads((out/"manifest.json").read_bytes())["models"]
    (folder/"rows").mkdir(parents=True)
    (folder/"manifest.json").write_text(json.dumps(dict(suite="mimir_llama", models=models,
                                                        prompts=[dict(id=i, dataset=d, prompt_tokens=t) for i, d, t in prompts])))
    for i, r in enumerate(rows):
        runs = {a: dict(tokens=r["runs"][a]["tokens"], counts=r["runs"][a]["counts"]) for a in (TARGET, OURS, COST) if a in r["runs"]}
        (folder/f"rows/{i:03d}.json").write_text(json.dumps(dict(prompt=r["id"], runs=runs)))


def main():
    started = perf_counter()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--setting", choices=("access", *SESSION), required=True)
    parser.add_argument("--hours", type=float, default=11.)
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    if args.setting == "access":
        from mimir_session2 import access
        *_, eos, models = workload("llama")
        return access(dict(llama=(models, eos)))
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
    from frontier_e2e_core import Handoff
    from mimir_engine import Engine, library, run
    from model_families import FAMILIES

    setting, suffix_build = args.setting, Path(tempfile.gettempdir())/"mimir_suffix_build"
    devices = device_profile.check(torch)
    library()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    prompts, documents, eos, models = workload(setting)
    family = FAMILIES["llama" if SCENARIO6.get(setting, setting) == "llama" else "qwen"]
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    if args.resume:
        restore(out, args.resume, (setting, "state"))
    paths = {name: snapshot_download(name, revision=models[name], allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model"])
             for name in (family["drafter"], family["target"])}
    q = load_model(paths[family["drafter"]], device_profile.drafter_device())
    p, _, _ = load_target(paths[family["target"]], dict(target_precision="fp16", target_gpu0_layers=family["eval_gpu0_layers"],
                                                        exclude_inter_gpu_transfer_time=False, single_device=device_profile.single()))
    manifest = json.loads(canonical(dict(
        protocol="mimir-public-v1", session=SESSION[setting], setting=setting, revision=args.revision, models=models, limit=LIMIT,
        prompts=[i for i, _, _ in prompts], arms={TARGET: None, **dict.fromkeys(public_arms(setting)), **{a: asdict(c) for a, c in configs(setting).items()}},
        order="Williams", attention=[q.config._attn_implementation, p.config._attn_implementation], devices=devices,
        torch=str(torch.__version__), transformers=transformers.__version__, cuda=torch.version.cuda, dtype="float16")))
    path = out/"manifest.json"
    if path.is_file() and json.loads(path.read_bytes()) != manifest:
        raise ValueError("The resumed results come from different code, prompts or hardware")
    atomic(path, manifest)
    with torch.inference_mode(), threadpool_limits(limits=2):
        prompt = prompts[0][2]          # untimed warm-up of every arm, on memories that are thrown away
        warm = Public(public_arms(setting), documents[:seeds(setting) + 8], seeds(setting), p.config.vocab_size, suffix_build)
        infer = make_infer(q, p, eos, 24, warm.state, measure=False, rest_mem=warm.rest)
        for arm in (TARGET, *warm.arms):
            infer(prompt, None, arm)
        for cfg in configs(setting).values():
            run(q, p, prompt, Engine(cfg, eos, q.config.vocab_size, documents[:seeds(setting)]), eos, 24, Handoff(mode=cfg.stop))
        print(f"Ready after {(perf_counter()-started)/60:.1f} min", flush=True)
        finished = experiment(out, setting, prompts, documents, eos, q, p, LIMIT, lambda: args.hours*3600 - (perf_counter()-started), suffix_build)
    atomic(out/"status.json", dict(finished=finished))
    pack(out, archive(setting))
    print(f"{'Finished' if finished else 'Paused'}: {out/archive(setting)}", flush=True)
    if not finished:
        sys.exit(3)


if __name__ == "__main__":
    main()
