"""Read pinned benchmark input and write stable JSON checkpoints."""
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile

DATA = "retrieval_alignment_data.json"
DATA_SHA256 = "5c8835603b8242166c1549d72fd5850c181feb9e391abe3bee189147150a16b4"


def load_data(path):
    path = Path(path)
    candidates = [path] if path.is_file() else sorted(path.rglob(DATA)) + sorted(
        path.rglob("retrieval_alignment_kaggle_input.zip"))
    for candidate in candidates:
        if candidate.suffix == ".zip":
            with ZipFile(candidate) as z:
                if DATA not in z.namelist():
                    continue
                raw = z.read(DATA)
        else:
            raw = candidate.read_bytes()
        if sha256(raw).hexdigest() == DATA_SHA256:
            return json.loads(raw)
    raise ValueError(f"Mount datatest with the pinned {DATA} or retrieval_alignment_kaggle_input.zip under {path}")


def canonical(data):
    return json.dumps(data, sort_keys=True, separators=(",", ":")).encode()


def atomic(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_bytes(canonical(value))
    temporary.replace(path)
