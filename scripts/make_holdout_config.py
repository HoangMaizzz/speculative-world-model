"""Write configs/holdout_mixed_300.json: 300 new prompts for the mixed math + code holdout (review round 2, P39).

75 MATH-500 + 75 GSM8K + 50 HumanEval + 100 MBPP-test indices that appear in no earlier config of this project
(every integer list or "domain:index" string in configs/*.json, which includes the historical lists scanned from
all result archives) and not in the pinned seed data (retrieval_alignment_data.json, passed with --seed-data).
HumanEval has only 56 unused problems, so the code half leans on MBPP. Indices are drawn with
random.Random('holdout-mixed-300-v1:<domain>'); the stream order interleaves the four domains with one more
shuffle, so math and code requests arrive mixed and the memory sees both in the same run.
"""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
from random import Random
import re
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
PATH = ROOT/"configs/holdout_mixed_300.json"
SEED = "holdout-mixed-300-v1"
SIZES = {"math500": 500, "gsm8k": 1319, "humaneval": 164, "mbpp": 500}
COUNTS = {"math500": 75, "gsm8k": 75, "humaneval": 50, "mbpp": 100}
PATTERN = re.compile(r"\b(math500|gsm8k|humaneval|mbpp):(\d+)\b")


def used_ids(texts, configs):
    used = defaultdict(set)

    def walk(o, key=None):
        if isinstance(o, dict):
            for k, v in o.items():
                walk(v, k)
        elif isinstance(o, list):
            if key in SIZES and all(isinstance(x, int) for x in o):
                used[key].update(o)
            else:
                for x in o:
                    walk(x, key)
        elif isinstance(o, str):
            for d, i in PATTERN.findall(o):
                used[d].add(int(i))

    for config in configs:
        walk(config)
    for text in texts:
        for d, i in PATTERN.findall(text):
            used[d].add(int(i))
    return used


def build(seed_text, configs):
    used = used_ids([seed_text], configs)
    config = dict(description=__doc__.strip(), dataset_sizes=SIZES, counts=COUNTS,
                  excluded_counts={d: len(used[d]) for d in SIZES})
    order = []
    for domain, size in SIZES.items():
        free = sorted(set(range(size)) - used[domain])
        if len(free) < COUNTS[domain]:
            raise ValueError(f"{domain}: only {len(free)} unused indices")
        config[domain] = Random(f"{SEED}:{domain}").sample(free, COUNTS[domain])
        order += [f"{domain}:{i}" for i in config[domain]]
    Random(f"{SEED}:order").shuffle(order)
    config["order"] = order
    config["historical"] = {d: sorted(used[d]) for d in SIZES}
    config["historical_sha256"] = sha256(json.dumps(config["historical"], sort_keys=True).encode()).hexdigest()
    return config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed-data", type=Path, required=True,
                        help="retrieval_alignment_kaggle_input.zip or retrieval_alignment_data.json")
    args = parser.parse_args()
    if args.seed_data.suffix == ".zip":
        with ZipFile(args.seed_data) as z:
            text = z.read("retrieval_alignment_data.json").decode()
    else:
        text = args.seed_data.read_text()
    configs = [json.loads(p.read_text()) for p in sorted((ROOT/"configs").glob("*.json")) if p != PATH]
    PATH.write_text(json.dumps(build(text, configs), indent=1) + "\n")
    print(PATH)


if __name__ == "__main__":
    main()
