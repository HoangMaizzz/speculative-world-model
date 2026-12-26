"""EAGLE-3 with its draft tree tuned for T4 (W5-iii of the 17/12 mock review; predictions P76-P78).

The 17/12 comparison ran EAGLE-3 with the official defaults (total_token 60, depth 7, top_k 10), where verifying the
60-node tree took 69% of EAGLE-3's time on T4. This script gives EAGLE-3 its best tree for this GPU and reruns it.
It runs in the EAGLE venv set up by kaggle_eagle3.py (--script eagle3_tune.py) and reuses the arms and timers of
eagle3_t4.py.

1. Sweep. Every 5th prompt of the eagle_ref suite (40 prompts, both datasets) runs once per tree in CONFIGS, in a
   rotated order. The tree with the lowest ms per token on these 40 prompts is chosen. The selection rule was
   registered before the run.
2. Final. All 200 prompts run three arms in a Williams order: naive (the target alone, EAGLE's own KV code),
   eagle3 (the default tree) and eagle3_tuned (the chosen tree).
   - The headline numbers use the 160 prompts that the sweep did not see.
   - The method's speedup comes from the same prompts in the eagle_ref results: fixed2_stop+mem_all against
     target_ar, both recorded in that session.

Outputs: sweep.jsonl and rows.jsonl (both resumable), eagle_tune_results.json (summary, finished flag) and
eagle_tune_results.zip.
"""

import argparse
import json
from pathlib import Path
from random import Random
import sys
from time import perf_counter
from zipfile import ZipFile

import numpy as np

CONFIGS = ((60, 7, 10), (48, 6, 10), (40, 6, 8), (32, 6, 8), (24, 5, 8), (16, 4, 6), (32, 8, 6))
DEFAULT = (60, 7, 10)
SWEEP_EVERY = 5
FINAL_ARMS = ("naive", "eagle3", "eagle3_tuned")
METHOD, TARGET_ARM = "fixed2_stop+mem_all", "target_ar"


def key(config):
    return "T{}-D{}-K{}".format(*config)


def sweep_ids(prompts):
    return [p["id"] for i, p in enumerate(prompts) if i % SWEEP_EVERY == 0]


def read_suite(path):
    """manifest and rows of the eagle_ref results, from the ZIP or from the folder Kaggle unpacks it into."""
    path = Path(path)
    if path.is_dir():
        hits = sorted(path.rglob("manifest.json"))
        if len(hits) != 1:
            raise ValueError(f"Expected one manifest.json under {path}, found {len(hits)}")
        root = hits[0].parent
        manifest = json.loads(hits[0].read_text())
        rows = [json.loads(p.read_text()) for p in sorted((root/"rows").glob("*.json"))]
        return manifest, rows
    with ZipFile(path) as z:
        manifest = json.loads(z.read("manifest.json"))
        rows = [json.loads(z.read(n)) for n in sorted(z.namelist()) if n.startswith("rows/")]
    return manifest, rows


def set_tree(model, config):
    """Change EAGLE-3's draft tree at run time (the same fields EaModel.from_pretrained sets)."""
    total, depth, top_k = config
    layer = model.ea_layer
    layer.total_tokens, layer.depth, layer.top_k = total - 1, depth, top_k
    layer.init_tree()


def rotated(items, index):
    items = list(items)
    Random("eagle3-tune-v1").shuffle(items)
    shift = index % len(items)
    return items[shift:] + items[:shift]


def choose(sweep_rows):
    """The tree with the lowest total ms per token over the sweep prompts (ties: the smaller tree)."""
    cost = {}
    for config in CONFIGS:
        k = key(config)
        wall = sum(r["runs"][k]["wall_ms"] for r in sweep_rows)
        tokens = sum(r["runs"][k]["new_tokens"] for r in sweep_rows)
        cost[k] = wall / tokens
    best = min(CONFIGS, key=lambda c: (cost[key(c)], c[0]))
    return best, cost


def ratio_ci(num_wall, num_tok, den_wall, den_tok, seed=0, reps=4000):
    """Speed of `num` relative to `den` = (den ms/token) / (num ms/token), paired bootstrap over prompts."""
    num_wall, num_tok, den_wall, den_tok = map(np.asarray, (num_wall, num_tok, den_wall, den_tok))
    est = (den_wall.sum() / den_tok.sum()) / (num_wall.sum() / num_tok.sum())
    idx = np.random.default_rng(seed).integers(0, len(num_wall), (reps, len(num_wall)))
    boot = (den_wall[idx].sum(1) / den_tok[idx].sum(1)) / (num_wall[idx].sum(1) / num_tok[idx].sum(1))
    return [float(est), *map(float, np.percentile(boot, [2.5, 97.5]))]


def method_over_eagle(rows, suite_rows, arm, seed=0, reps=4000, method_arm=METHOD):
    """(method speedup vs target_ar) / (EAGLE arm speedup vs naive), joint bootstrap over prompts."""
    by_id = {r["prompt"]: r for r in suite_rows}
    keep = [r for r in rows if r["prompt"] in by_id]
    def col(get):
        return np.array([get(r) for r in keep], float)
    tw = col(lambda r: by_id[r["prompt"]]["runs"][TARGET_ARM]["counts"]["wall_ms"])
    tt = col(lambda r: len(by_id[r["prompt"]]["runs"][TARGET_ARM]["tokens"]))
    mw = col(lambda r: by_id[r["prompt"]]["runs"][method_arm]["counts"]["wall_ms"])
    mt = col(lambda r: len(by_id[r["prompt"]]["runs"][method_arm]["tokens"]))
    nw, nt = col(lambda r: r["runs"]["naive"]["wall_ms"]), col(lambda r: r["runs"]["naive"]["new_tokens"])
    ew, et = col(lambda r: r["runs"][arm]["wall_ms"]), col(lambda r: r["runs"][arm]["new_tokens"])

    def value(i):
        method = (tw[i].sum() / tt[i].sum()) / (mw[i].sum() / mt[i].sum())
        eagle = (nw[i].sum() / nt[i].sum()) / (ew[i].sum() / et[i].sum())
        return method / eagle, method, eagle

    full = np.arange(len(keep))
    est, method, eagle = value(full)
    idx = np.random.default_rng(seed).integers(0, len(keep), (reps, len(keep)))
    boot = [value(i)[0] for i in idx]
    return dict(n=len(keep), ratio=[float(est), *map(float, np.percentile(boot, [2.5, 97.5]))],
                method_speedup=float(method), eagle_speedup=float(eagle))


def summarize(final_rows, suite_rows, sweep, best, cost, method_arm=METHOD):
    held = set(sweep)
    groups = {"held_out_160": [r for r in final_rows if r["prompt"] not in held], "all_200": final_rows}
    for dataset in sorted({r["dataset"] for r in final_rows}):
        groups[f"held_out_{dataset}"] = [r for r in groups["held_out_160"] if r["dataset"] == dataset]
    out = dict(best=key(best), sweep_ms_per_token=cost, groups={})
    for name, rows in groups.items():
        if not rows:
            continue
        g = dict(n=len(rows))
        for arm in ("eagle3", "eagle3_tuned"):
            g[f"{arm}_vs_naive"] = ratio_ci([r["runs"][arm]["wall_ms"] for r in rows],
                                            [r["runs"][arm]["new_tokens"] for r in rows],
                                            [r["runs"]["naive"]["wall_ms"] for r in rows],
                                            [r["runs"]["naive"]["new_tokens"] for r in rows])
            g[f"method_over_{arm}"] = method_over_eagle(rows, suite_rows, arm, method_arm=method_arm)
            g[f"{arm}_tokens_per_second"] = 1000 * sum(r["runs"][arm]["new_tokens"] for r in rows) / sum(r["runs"][arm]["wall_ms"] for r in rows)
            g[f"{arm}_tokens_per_round"] = sum(r["runs"][arm]["accepted"] for r in rows) / \
                sum(max(r["runs"][arm]["rounds"], 1) for r in rows)
            g[f"{arm}_verify_share"] = sum(r["runs"][arm]["verify_ms"] for r in rows) / \
                sum(r["runs"][arm]["wall_ms"] for r in rows)
        g["tuned_vs_default"] = ratio_ci([r["runs"]["eagle3_tuned"]["wall_ms"] for r in rows],
                                         [r["runs"]["eagle3_tuned"]["new_tokens"] for r in rows],
                                         [r["runs"]["eagle3"]["wall_ms"] for r in rows],
                                         [r["runs"]["eagle3"]["new_tokens"] for r in rows])
        g["tuned_matches_naive"] = sum(r["runs"]["eagle3_tuned"]["tokens"] == r["runs"]["naive"]["tokens"] for r in rows)
        g["default_matches_naive"] = sum(r["runs"]["eagle3"]["tokens"] == r["runs"]["naive"]["tokens"] for r in rows)
        out["groups"][name] = g
    return out


def run_arm(model, probe, arm, prompt, max_new, sync, torch, config=None):
    from eagle3_t4 import generate
    if config is not None:
        set_tree(model, config)
    out = generate(model, probe, "naive" if arm == "naive" else "eagle3", prompt, max_new, sync, torch)
    if config is not None:
        out["tree"] = key(config)
    return out


def load_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.is_file() else []


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eagle-src", type=Path, required=True)
    parser.add_argument("--prompts", type=Path, required=True, help="eagle_ref results (ZIP or unpacked folder)")
    parser.add_argument("--bundle", type=Path, default=None, help="unused; accepted for the driver's interface")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--hours", type=float, default=10.)
    parser.add_argument("--max-new", type=int, default=256)
    parser.add_argument("--device-map", default="auto")
    parser.add_argument("--tree", type=int, nargs=3, help="total_token depth top_k chosen by an earlier sweep: no sweep here")
    parser.add_argument("--method", default=METHOD, help="arm of the --prompts results that EAGLE-3 is compared with")
    args = parser.parse_args()
    started = perf_counter()
    sys.path.insert(0, str(args.eagle_src))
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import torch
    from huggingface_hub import snapshot_download
    from eagle.model import ea_model as ea_module
    from eagle.model.ea_model import EaModel
    from eagle3_t4 import EAGLE_HEAD, TARGET, Probe
    from eagle_memory import NgramMemory

    torch.backends.cuda.matmul.allow_tf32 = False
    manifest, suite_rows = read_suite(args.prompts)
    if manifest.get("suite") not in ("eagle_ref", "mimir_llama"):
        raise ValueError(f"Expected the eagle_ref suite or MimirDraft session 7, got {manifest.get('suite')}")
    prompts = manifest["prompts"]
    sweep = sweep_ids(prompts)
    base = snapshot_download(TARGET, revision=manifest["models"][TARGET],
                             allow_patterns=["*.json", "*.safetensors", "tokenizer*"])
    head = snapshot_download(EAGLE_HEAD)
    cuda = torch.cuda.is_available()
    sync = torch.cuda.synchronize if cuda else (lambda: None)
    model = EaModel.from_pretrained(base_model_path=base, ea_model_path=head, use_eagle3=True,
                                    torch_dtype=torch.float16 if cuda else torch.float32, low_cpu_mem_usage=True,
                                    device_map=args.device_map if cuda else None,
                                    total_token=DEFAULT[0], depth=DEFAULT[1], top_k=DEFAULT[2],
                                    **(dict(max_memory={0: "13GiB", 1: "14GiB"}) if cuda and
                                       torch.cuda.device_count() > 1 else {}))
    model.eval()
    probe = Probe(model, ea_module, sync, NgramMemory(), NgramMemory())
    args.output.mkdir(parents=True, exist_ok=True)
    sweep_path, rows_path = args.output/"sweep.jsonl", args.output/"rows.jsonl"
    by_id = {p["id"]: p for p in prompts}
    out_of_time = lambda: (perf_counter() - started) / 3600 > args.hours

    with torch.inference_mode():
        trees = (DEFAULT, tuple(args.tree)) if args.tree else CONFIGS
        for config in trees:        # compile kernels for every tree shape; not logged
            run_arm(model, probe, "eagle3", prompts[0]["prompt_tokens"], 16, sync, torch, config)
        run_arm(model, probe, "naive", prompts[0]["prompt_tokens"], 16, sync, torch)
        done = {r["prompt"]: r for r in load_jsonl(sweep_path)}
        with sweep_path.open("a") as log:
            for i, pid in enumerate([] if args.tree else sweep):
                if pid in done:
                    continue
                if out_of_time():
                    print(f"Stopping in the sweep at {i}/{len(sweep)}", flush=True)
                    break
                runs = {key(c): run_arm(model, probe, "eagle3", by_id[pid]["prompt_tokens"], args.max_new, sync, torch, c)
                        for c in rotated(CONFIGS, i)}
                row = dict(prompt=pid, dataset=by_id[pid]["dataset"], runs=runs)
                log.write(json.dumps(row) + "\n")
                log.flush()
                done[pid] = row
        sweep_rows = [done[p] for p in sweep if p in done]
        if not args.tree and len(sweep_rows) < len(sweep):
            (args.output/"eagle_tune_results.json").write_text(json.dumps(dict(finished=False, stage="sweep")))
            return
        best, cost = (tuple(args.tree), {}) if args.tree else choose(sweep_rows)
        print("sweep ms/token: " + ", ".join(f"{k} {v:.2f}" for k, v in sorted(cost.items(), key=lambda kv: kv[1])) +
              f" -> best {key(best)}", flush=True)
        arm_config = {"naive": None, "eagle3": DEFAULT, "eagle3_tuned": best}
        final = {r["prompt"]: r for r in load_jsonl(rows_path)}
        from eagle3_t4 import williams
        order_rows = williams(len(FINAL_ARMS))
        with rows_path.open("a") as log:
            for i, prompt in enumerate(prompts):
                if prompt["id"] in final:
                    continue
                if out_of_time():
                    print(f"Stopping at {i}/{len(prompts)}: time budget reached", flush=True)
                    break
                order = [FINAL_ARMS[j] for j in order_rows[i % len(order_rows)]]
                runs = {arm: run_arm(model, probe, arm, prompt["prompt_tokens"], args.max_new, sync, torch,
                                     arm_config[arm]) for arm in order}
                row = dict(prompt=prompt["id"], dataset=prompt["dataset"], position=i, order=order, runs=runs)
                log.write(json.dumps(row) + "\n")
                log.flush()
                final[prompt["id"]] = row
                if (i + 1) % 20 == 0:
                    t = {a: sum(r["runs"][a]["wall_ms"] for r in final.values()) /
                         sum(r["runs"][a]["new_tokens"] for r in final.values()) for a in FINAL_ARMS}
                    print(f"{i + 1}/{len(prompts)} ms/token " + " ".join(f"{a} {v:.2f}" for a, v in t.items()), flush=True)
    rows = [final[p["id"]] for p in prompts if p["id"] in final]
    result = dict(revision=args.revision, configs=[key(c) for c in CONFIGS], default=key(DEFAULT),
                  sweep_prompts=sweep, finished=len(rows) == len(prompts), completed=len(rows),
                  devices=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())] if cuda else ["cpu"],
                  summary=summarize(rows, suite_rows, sweep, best, cost, args.method) if rows else None, method=__doc__.strip())
    (args.output/"eagle_tune_results.json").write_text(json.dumps(result, indent=1))
    with ZipFile(args.output/"eagle_tune_results.zip", "w") as z:
        for name in ("eagle_tune_results.json", "sweep.jsonl", "rows.jsonl"):
            z.write(args.output/name, name)
    print(json.dumps(result["summary"], indent=1) if result["summary"] else "no rows", flush=True)


if __name__ == "__main__":
    main()
