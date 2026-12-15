"""Write configs/full_eval_code_200.json: 100 HumanEval + 100 MBPP-test prompts and 8 + 8 seed documents.

HumanEval (164 problems) and the MBPP test split (500) were never used in this project; the MBPP train,
validation and prompt splits are kept for the code memory corpus. Indices are positions in the pinned split.
Evaluation prompts are drawn first, seeds from the indices left over, with random.Random(SEED).
"""

from hashlib import sha256
import json
from pathlib import Path
from random import Random

ROOT = Path(__file__).resolve().parents[2]
PATH = ROOT/"configs/full_eval_code_200.json"
SEED = "full-eval-code-200-v1"
SIZES = {"humaneval": 164, "mbpp": 500}


def build():
    config = dict(description=(
        "100 HumanEval (openai/openai_humaneval test) + 100 MBPP test (google-research-datasets/mbpp full/test) "
        "indices, then 8 + 8 seed-document indices from the rest. Drawn with random.Random('" + SEED + "'). "
        "Neither split was used in any earlier run of this project; the MBPP train/validation/prompt splits form "
        "part of the code memory corpus."), dataset_sizes=SIZES, seeds={}, historical={d: [] for d in SIZES})
    for domain, size in SIZES.items():
        rng = Random(f"{SEED}:{domain}")
        picked = rng.sample(range(size), 100)
        rest = sorted(set(range(size)) - set(picked))
        config[domain] = picked
        config["seeds"][domain] = rng.sample(rest, 8)
    config["historical_sha256"] = sha256(json.dumps(config["historical"], sort_keys=True).encode()).hexdigest()
    return config


if __name__ == "__main__":
    PATH.write_text(json.dumps(build(), indent=1) + "\n")
    print(PATH)
