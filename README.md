# Speculative World Model

Benchmarks for two-level greedy speculative decoding and drafter memory. The main evaluation uses
Qwen on MATH-500 and GSM8K. Companion suites test Llama and code generation.

## Reproduce results

Clone the repository and check out the revision appropriate to the experiment. For the refactored
code, work from a checkout with Python 3.12 or later.

```powershell
python -m pip install -r requirements-kaggle.txt
python -m pip install -e .
suffix-lab --help
```

Install an appropriate PyTorch build when running GPU code or model tests. Reporting and packet replay
use saved results and can run on CPU. See the [paper results index](docs/RESULTS_INDEX.md) for the
original run IDs and commands, the [method](docs/METHOD.md) for the code layout, and
[the Kaggle guide](kaggle/README.md) for generating a cell from a pinned commit.

```powershell
suffix-lab report path/to/full_eval_results.zip --output results-local
python -m pytest -q
```

The default tests cover unit, integration and lightweight replay regressions. To check the complete
paper archives on the local machine, set `PAPER_RUNS` to the workspace containing the original ZIPs
and run `python -m pytest -q tests/golden`. Historical tests are available with
`python -m pytest -q tests/legacy`.

## Code and provenance

Suite metadata lives in [configs/suites](configs/suites). The prompt plans and predictions are in
[configs/prompts](configs/prompts) and [configs/predictions](configs/predictions). JSON-compatible YAML
keeps suite parsing independent of GPU setup. Decoding, model families, memory and replay live in
[src/suffix_lab](src/suffix_lab). Existing script entry points remain available.

The frozen pre-refactor revision is tagged `paper/2026-12-15`. The [legacy directory](legacy)
links branch-only files and their source commits. Use the matching archive tag for old notebooks and
GPU checkpoints. Raw experiment logs and model weights stay outside the source tree.
