"""Write the logged drafts and stores as the plain token files read by recall_replay.  usage: export_logs.py OUT_DIR

Fixed 16-token drafts (call counts of any tree are exact):
  math        Qwen math, 200 prompts      placement, fuse_only+mem_all
  math_nostore                            placement, fuse_only (check only)
  code        Qwen code, 200 prompts      tablecode, chain_store+mem_frozen (drafts only; its calls belong to a chain)
  llama       Llama math, 200 prompts     llama_staged, fuse_only+mem_all
  dev         Qwen math, 100 other prompts  drafter_swap_100, q15:fuse_only
  mix         math + code in one file, math store and code store kept apart (test 3)
  spec        MT-Bench + summarization    specbench F11
Drafts cut by the stop rule (conditional estimate: the stop rule is not re-run):
  math_stop, code_stop, llama_stop        fixed2_stop+mem_all;  code_rank  fixed2_rank+mem_all (check of the count table)"""
import json
from pathlib import Path
import sys
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/"scripts"))
from round_value import corpora  # noqa: E402

ARCHIVE = ROOT/"experiments/archive"
OUT = Path(sys.argv[1])


def seq(ids):
    return " ".join(map(str, [len(ids), *ids]))


def load(archive, arm):
    with ZipFile(ARCHIVE/f"{archive}.zip") as z:
        man = json.loads(z.read("manifest.json"))
        rows = [json.loads(z.read(f"rows/{i:03}.json")) for i in range(len(man["prompts"]))]
    prompts = []
    for info, row in zip(man["prompts"], rows, strict=True):
        assert info["id"] == row["prompt"]
        run = row["runs"][arm]
        prompts.append(dict(id=info["id"], group=row["dataset"], pre=info["prompt_tokens"], y=run["tokens"], rounds=run["rounds"]))
    return man["eos"], prompts


def write(name, eos, stores, prompts, fixed=True):
    lines = [f"16 256", seq(sorted(eos)), str(len(stores))]
    for seeds, docs in stores:
        for part in (seeds, docs):
            lines += [str(len(part)), *map(seq, part)]
    lines.append(str(len(prompts)))
    for p in prompts:
        assert [t for r in p["rounds"] for t in r["emitted"]] == list(p["y"]), p["id"]
        lines += [seq(p["pre"]), seq(p["y"]), str(len(p["rounds"]))]
        for r in p["rounds"]:
            d = r["draft"]
            if fixed:
                assert len(d) == min(16, 256 - r["offset"]) or d[-1] in eos, (name, p["id"], r["offset"])
            lines.append(f"{r['offset']} {r['main_accepted']} {r['q_packets']} {seq(d)} {seq(r['emitted'])}")
    (OUT/f"{name}.txt").write_text("\n".join(lines) + "\n")
    (OUT/f"{name}.prompts.json").write_text(json.dumps([dict(id=p["id"], group=p["group"]) for p in prompts]))
    print(name, len(prompts), "prompts", sum(len(p["y"]) for p in prompts), "tokens",
          sum(r["q_packets"] for p in prompts for r in p["rounds"]), "logged calls", flush=True)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    store = {n: corpora(n) for n in ("qwen_math", "qwen_code", "llama_math")}
    data = {}
    for name, workload, archive, arm in (
            ("math", "qwen_math", "full_eval_results_placement", "fuse_only+mem_all"),
            ("math_nostore", "qwen_math", "full_eval_results_placement", "fuse_only"),
            ("code", "qwen_code", "full_eval_results_tablecode", "chain_store+mem_frozen"),
            ("llama", "llama_math", "full_eval_results_llama_staged", "fuse_only+mem_all"),
            ("dev", "qwen_math", "drafter_swap_100_new_results", "q15:fuse_only"),
            ("math_stop", "qwen_math", "full_eval_results_staged", "fixed2_stop+mem_all"),
            ("code_stop", "qwen_code", "full_eval_results_tablecode", "fixed2_stop+mem_all"),
            ("code_rank", "qwen_code", "full_eval_results_tablecode", "fixed2_rank+mem_all"),
            ("llama_stop", "llama_math", "full_eval_results_llama_staged", "fixed2_stop+mem_all")):
        eos, prompts = data[name] = load(archive, arm)
        write(name, eos, [store[workload]], prompts, fixed=not name.endswith(("_stop", "_rank")))
    assert not {p["id"] for p in data["dev"][1]} & {p["id"] for p in data["math"][1]}
    write("mix", data["math"][0], [store["qwen_math"], store["qwen_code"]], data["math"][1] + data["code"][1])

    with ZipFile(ROOT/"experiments/specbench/specbench_checkpoint.zip") as z:
        man, corpus = json.loads(z.read("manifest.json")), json.loads(z.read("corpus_tokens.json"))
        rows = {n: json.loads(z.read(n)) for n in z.namelist() if n.startswith("rows/")}
    rows = sorted(rows.values(), key=lambda r: (r["question_id"], r["turn"]))
    prompts = [dict(id=f"{r['question_id']}:{r['turn']}", group=r["group"], pre=r["prompt_tokens"], y=r["runs"]["F11"]["tokens"],
                    rounds=r["runs"]["F11"]["rounds"]) for r in rows]
    write("spec", man["eos"], [(corpus["seeds"], corpus["corpus"])], prompts)


if __name__ == "__main__":
    main()
