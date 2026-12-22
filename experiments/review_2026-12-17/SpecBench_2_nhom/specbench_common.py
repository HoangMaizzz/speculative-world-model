"""I/O and source selection shared by GPU, offline replay and packaging."""
import hashlib
import json
import os
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

HERE = Path(__file__).resolve().parent
REVISION = "416cc0cf35c436a2c6f2e145aca43a15e3bdc6c7"
MODELS = {
    "Qwen/Qwen2.5-1.5B-Instruct": "989aa7980e4cf806f80c7fef2b1adb7bc71aa306",
    "Qwen/Qwen2.5-7B-Instruct": "a09a35458c702b33eeacc393d103063234e8bc28",
}
QUESTION_BLOB = "2498d09719b92937c9408f9d7e6efbeaaceb0413"
EOS = {151643, 151645}
LIMIT = 256
ARMS = ("AR", "TR", "PLD", "SD", "F11", "A11", "A01", "A10")
CHECKPOINT = "specbench_checkpoint.zip"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def stable_json(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def atomic_json(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(stable_json(obj), encoding="utf-8")
    os.replace(tmp, path)


def key(row):
    return f"{int(row['question_id'])}_{int(row['turn'])}"


def build_history(index_type, prompt, omit=()):
    """Mask occurrences by target position while preserving actual input and left context."""
    index = index_type()
    if isinstance(omit, range) and omit == range(len(prompt)):
        return index
    if not omit:
        index.append((), prompt)
        return index
    omitted = set(omit)
    start = 0
    for pos in sorted(omitted) + [len(prompt)]:
        if not 0 <= pos <= len(prompt):
            raise ValueError("Prompt omission index out of range")
        if start < pos:
            index.append(prompt[max(0, start-4):start], prompt[start:pos])
        start = pos + 1
    return index


def question_rows(path):
    raw = path.read_bytes()
    blob = hashlib.sha1(b"blob "+str(len(raw)).encode()+b"\0"+raw).hexdigest()
    if blob != QUESTION_BLOB:
        raise ValueError("Wrong Spec-Bench question.jsonl Git blob")
    selected = {r["question_id"]: r for r in map(json.loads, raw.splitlines())
                if 81 <= r["question_id"] <= 160 or 241 <= r["question_id"] <= 320}
    if selected.keys() != set(range(81,161)) | set(range(241,321)):
        raise ValueError("Missing benchmark IDs")
    return selected


def checkpoint(root, destination):
    """Archive only ID-keyed data and metadata. Never serialize executable objects."""
    tmp = destination.with_suffix(".tmp")
    root = root.resolve()
    files = [root/n for n in ("manifest.json","pilot.json","corpus_audit.json","corpus_tokens.json")]
    files += sorted((root/"history").glob("*.json"))
    files += sorted((root/"rows").glob("*.json"))
    files += sorted((root/"checks").glob("*.json"))
    with ZipFile(tmp, "w", compression=ZIP_DEFLATED, compresslevel=3) as z:
        for path in files:
            if path.is_file():
                z.write(path, path.relative_to(root).as_posix())
    os.replace(tmp, destination)


def restore(source, root):
    if source is None:
        return
    with ZipFile(source) as z:
        for name in z.namelist():
            parts = name.split("/")
            if name not in ("manifest.json","pilot.json","corpus_audit.json","corpus_tokens.json") and (
                    len(parts)!=2 or parts[0] not in ("history","rows","checks")
                    or not parts[1].removesuffix(".json").replace("_","").isdigit()
                    or not parts[1].endswith(".json")):
                raise ValueError(f"Unexpected checkpoint member {name!r}")
            dest = root.joinpath(*parts)
            raw = z.read(name)
            json.loads(raw)
            if dest.exists():
                if dest.read_bytes() != raw:
                    raise ValueError(f"Conflicting checkpoint file {dest}")
            else:
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(raw)
