# Run on Kaggle

Generate a single copy-paste cell for a published commit. Choose **GPU T4 × 2**
and enable Internet. Add the input dataset for the chosen suite. The Main
suite uses the pinned `retrieval_alignment_data.json`; the launcher accepts
its mounted folder or ZIP. Bundle-based suites also require a compatible
memory-corpus ZIP or extracted bundle.

```powershell
suffix-lab kaggle --suite main --revision <full-commit-SHA> --input /kaggle/input/datasets/ainzkhail/e2e-final --output main_cell.py
```

For a smoke run, add `--smoke-per-domain 2 --max-new 32` when generating the cell.
Paste the generated file into one cell. If the benchmark pauses at its time
budget, download `full_eval_results.zip`, mount it, and generate the cell again
with `--resume /kaggle/input/.../full_eval_results.zip`. Use the same suite
and revision.

The [older launch instructions](../legacy/KAGGLE_CELLS.md) and [notebooks](../legacy/notebooks)
record the original experiments. Their pinned revisions are preserved by the
`archive/*` tags.
