"""Build the single Kaggle input ZIP from the pinned source tarball."""
import argparse
import ast
import base64
import io
from pathlib import Path, PurePosixPath
import tarfile
from zipfile import ZIP_DEFLATED, ZipFile
from specbench_common import HERE, REVISION, digest, question_rows, stable_json

INCLUDE = ("scripts/", "src/", "third_party/", "configs/")


def substitute(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"Expected one match in pinned source: {old[:90]}")
    return source.replace(old, new, 1)


def patch_core(source):
    source = substitute(source, "import torch\n", "import torch\n\nfrom specbench_common import build_history\n")
    source = substitute(source, "name, state_log=None):", "name, state_log=None, *, prompt_omit=()):")
    source = substitute(source, "    history = Index()\n", "")
    source = substitute(source, "    history.append((), prefix)\n",
        "    history = build_history(Index, prefix, prompt_omit)\n"
        "    history_ms = (perf_counter() - start) * 1000\n")
    return substitute(source, "counts = Counter(prefill_ms=(tick-start)*1000)",
        "counts = Counter(prefill_ms=(tick-start)*1000, prompt_index_ms=history_ms)")


def patch_pld(source):
    source = substitute(source, "assistant=None, lookup=None):", "assistant=None, lookup=None, profile_prefill=False):")
    source = substitute(source, """    start = perf_counter()
    try:
        out = p.generate(ids, attention_mask=torch.ones_like(ids), generation_config=config, **kwargs)
    finally:
        if saved is not None:""", """    prefill = []
    hook = None

    def record_prefill(_module, _inputs, _output):
        if not prefill:
            sync()
            prefill.append((perf_counter() - start) * 1000)

    if profile_prefill:
        hook = p.register_forward_hook(record_prefill)
    start = perf_counter()
    try:
        out = p.generate(ids, attention_mask=torch.ones_like(ids), generation_config=config, **kwargs)
    finally:
        if hook is not None:
            hook.remove()
        if saved is not None:""")
    source = substitute(source, "    tokens = out[0, len(prompt):].tolist()[:limit]",
        "    raw_tokens = out[0, len(prompt):].tolist()\n    tokens = raw_tokens[:limit]")
    source = substitute(source, 'return dict(tokens=tokens, counts=dict(wall_ms=1000 * (perf_counter() - start), rounds=0, draft_forwards=0),',
        'return dict(tokens=tokens, counts=dict(wall_ms=1000 * (perf_counter() - start), rounds=0, draft_forwards=0,\n'
        '                       prefill_ms=prefill[0] if prefill else 0.0, computed_token_overshoot=len(raw_tokens)-len(tokens)),')
    return source


def build(source, questions, seeds, output):
    question_rows(questions)
    files = {}
    with tarfile.open(source, "r:gz") as ar:
        for member in ar:
            if not member.isfile():
                continue
            parts = PurePosixPath(member.name).parts
            if len(parts)<2 or ".." in parts:
                continue
            if not parts[0].endswith("-"+REVISION[:7]):
                raise ValueError("Unexpected pinned source archive root")
            name = "/".join(parts[1:])
            if name.startswith(INCLUDE) or name in {
                "requirements-kaggle.txt","source-lock.json","pyproject.toml","LICENSE",
                "data/memory_corpus_v1.jsonl.gz","data/memory_corpus_v1.manifest.json"}:
                files["repo/"+name] = ar.extractfile(member).read()
    if "repo/data/memory_corpus_v1.jsonl.gz" not in files:
        raise ValueError("The pinned source archive is missing the corpus")
    f = "repo/scripts/frontier_e2e_core.py"
    files[f] = patch_core(files[f].decode()).encode()
    f = "repo/scripts/related_baselines.py"
    files[f] = patch_pld(files[f].decode()).encode()
    # Reuse the exact Index class for CPU-only replay without importing the model runtime.
    code = files["repo/scripts/retrieval_alignment_core.py"].decode()
    cls, = [n for n in ast.parse(code).body if isinstance(n,ast.ClassDef) and n.name=="Index"]
    files["cpu_index.py"] = ("from collections import Counter, defaultdict\n\n" +
        ast.get_source_segment(code, cls)+"\n").encode()
    files["question.jsonl"] = questions.read_bytes()
    with ZipFile(seeds) as z:
        files["retrieval_alignment_data.json"] = z.read("retrieval_alignment_data.json")
    for name in ("schedule.csv", "analyze.py", "run_specbench.py", "replay_specbench.py", "specbench_common.py"):
        files[name] = (HERE/name).read_bytes()
    for name, data in files.items():
        if name.endswith(".py"):
            compile(data, name, "exec")
    files["bundle_manifest.json"] = stable_json(dict(revision=REVISION,
        archive_sha256=digest(source.read_bytes()), hashes={n:digest(x) for n,x in files.items()})).encode()
    with ZipFile(output, "w", compression=ZIP_DEFLATED, compresslevel=6) as z:
        for name, data in sorted(files.items()):
            z.writestr(name, data)


if __name__=="__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for arg in ("source","questions","seeds","output"):
        ap.add_argument("--"+arg, type=Path, required=True)
    ap.add_argument("--kaggle-text", type=Path, help="Write a text transport of the same ZIP for Kaggle")
    a = ap.parse_args()
    build(a.source,a.questions,a.seeds,a.output)
    if a.kaggle_text:
        a.kaggle_text.write_bytes(base64.encodebytes(a.output.read_bytes()))
