"""Rebuild the two data files of session 16.  usage: mimir_data16.py NOISE GOLD VOCABULARY

NOISE       folder with the files of mimirdraft-noise-sources.zip (unrelated_0..3_*.jsonl)   -> configs/mimir_unrelated.json.gz
GOLD        HumanEval.jsonl.gz (openai/human-eval), mbpp.jsonl (google-research), test.jsonl (openai/grade-school-math, GSM8K) and
            math.jsonl (openai/prm800k, math_splits/test.jsonl = MATH-500)                   -> configs/holdout_gold.json.gz
VOCABULARY  the dashscope wheel, as for mimir_sources.py

A holdout prompt gets the entry whose question, function head or tests are found in the prompt itself."""

import gzip
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))

from mimir_packs import ROOT, UNRELATED, workload
from mimir_sources import vocabulary


def lines(path):
    with (gzip.open if path.suffix == ".gz" else open)(path, "rt") as f:
        return [json.loads(x) for x in f]


def write(name, data):
    (ROOT/"configs"/name).write_bytes(gzip.compress(json.dumps(data, separators=(",", ":")).encode(), 9, mtime=0))


def main():
    noise, gold, words = map(Path, sys.argv[1:4])
    write("mimir_unrelated.json.gz", {n: [x["tokens"] for x in lines(noise/f"unrelated_{k}_{n}.jsonl")] for k, n in enumerate(UNRELATED)})
    token = {i: b for b, i in vocabulary(words, "dashscope-1.20.11*.whl", "dashscope/resources/qwen.tiktoken").items()}
    human, code, school, math = (lines(gold/n) for n in ("HumanEval.jsonl.gz", "mbpp.jsonl", "test.jsonl", "math.jsonl"))
    code, out = {x["task_id"]: x for x in code}, {}
    for pid, dataset, tokens in workload("D")[0]:
        i, prompt = int(pid.split(":")[1]), b"".join(token.get(t, b"") for t in tokens).decode("utf-8", "replace")
        if dataset == "humaneval":
            x = human[i]
            found, out[pid] = x["prompt"].strip() in prompt, dict(prompt=x["prompt"], test=x["test"], entry=x["entry_point"], reference=x["canonical_solution"])
        elif dataset == "mbpp":
            x = code[i + 11]            # the test split is tasks 11 to 510
            found, out[pid] = all(t in prompt for t in x["test_list"]), dict(setup=x["test_setup_code"], tests=x["test_list"], reference=x["code"])
        elif dataset == "gsm8k":
            x = school[i]
            found, out[pid] = x["question"].strip() in prompt, dict(question=x["question"], answer=x["answer"].split("####")[1].strip())
        else:
            x = math[i]
            found, out[pid] = x["problem"].strip() in prompt, dict(question=x["problem"], answer=x["answer"], level=x["level"], subject=x["subject"])
        assert found, pid
    write("holdout_gold.json.gz", out)


if __name__ == "__main__":
    main()
