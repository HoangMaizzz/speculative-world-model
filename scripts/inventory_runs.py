"""Inventory local ZIPs and propose locations without moving any input."""

import argparse
import csv
from datetime import datetime
from hashlib import sha256
import json
import os
from pathlib import Path, PurePosixPath
import re
from zipfile import BadZipFile, ZipFile

SKIP = {".git", ".test-deps", ".testdeps", "__pycache__", ".venv", "site-packages"}
FIELDS = (
    "run_id", "kind", "suite", "commit", "date", "date_source", "prompt_count", "arms",
    "completed", "sha256", "bytes", "old_path", "proposed_path", "report_sections", "note",
)
REPORTS = {
    "main": "Call-bound §1 Run chính/§4 Kiểm định/§5 Accuracy; Bộ nhớ Bảng 1",
    "related": "Call-bound §2 Baseline; Bộ nhớ Bảng 1",
    "drafter": "Call-bound §3 Đổi drafter/§4 Kiểm định",
    "drafter-tau": "Call-bound Thiết lập và Kết quả hướng tới (bản sau đã chạy)",
    "memory": "Bộ nhớ đối chứng E2E gốc / P1–P4",
    "memory_sel": "Bộ nhớ Hình 3–4 / E2E chọn lọc",
    "related_mem": "Bộ nhớ Bảng 2–3 / Hình 5 / replay Qwen toán",
    "memory_code": "Bộ nhớ Bảng 2 / Hình 5 / replay code",
    "memory_llama": "Bộ nhớ Bảng 2 / Hình 5 / replay Llama",
    "cluster_qwen": "Bộ nhớ §Bộ nhớ 2 cụm trên GPU / P19–P25",
    "cluster_llama": "Bộ nhớ §Bộ nhớ 2 cụm trên GPU / P19–P25",
    "cluster_code": "Bộ nhớ §Bộ nhớ 2 cụm trên GPU / P19–P25",
}


def matching_json(archive, files, name):
    matches = [k for k in files if PurePosixPath(k).name == name and files[k].file_size <= 16 * 2**20]
    if not matches:
        return {}
    key = min(matches, key=lambda k: (k.count("/"), k))
    doc = json.loads(archive.read(key))
    return doc if isinstance(doc, dict) else {}


def slug(value):
    return re.sub(r"[^a-z0-9_-]+", "_", value.lower()).strip("_") or "unknown"


def inspect_file(path, root):
    row = dict.fromkeys(FIELDS, "")
    info = path.stat()
    rel = path.relative_to(root).as_posix()
    row.update(old_path=rel, bytes=info.st_size, date=datetime.fromtimestamp(info.st_mtime).date().isoformat(),
               date_source="file_mtime")
    with path.open("rb") as stream:
        digest = sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
        row["sha256"] = digest.hexdigest()
    suite = path.stem
    commit = ""
    kind = "unclassified"
    try:
        with ZipFile(path) as archive:
            files = {i.filename: i for i in archive.infolist() if not i.is_dir()}
            manifest = matching_json(archive, files, "manifest.json")
            summary = matching_json(archive, files, "summary.json")
            analysis = matching_json(archive, files, "analysis.json")
            if not manifest and isinstance(summary.get("manifest"), dict):
                manifest = summary["manifest"]
            revision = matching_json(archive, files, "runtime.json")
            commit = (manifest.get("source_revision") or manifest.get("revision")
                      or revision.get("revision") or "")
            if not isinstance(commit, str) or not re.fullmatch(r"[a-f0-9]{7,40}", commit):
                commit = ""
            name = manifest.get("suite") or analysis.get("suite") or manifest.get("protocol") or summary.get("protocol")
            suite = str(name or suite)
            prompt_count = manifest.get("prompts", manifest.get("planned", summary.get("planned", "")))
            if isinstance(prompt_count, (list, dict)):
                prompt_count = len(prompt_count)
            arms = manifest.get("arms", [])
            row.update(prompt_count=prompt_count, arms="|".join(map(str, arms)) if isinstance(arms, (list, dict)) else "",
                       completed=summary.get("complete", summary.get("finished", manifest.get("finished", ""))))
            if "outputs.jsonl" in files and path.name.startswith("memory_corpus"):
                kind = "corpus"
            elif any(k.startswith("rows/") or k in {"cases.jsonl", "traces.jsonl", "completed.jsonl"} for k in files):
                kind = "run"
            elif any(PurePosixPath(k).name == "retrieval_alignment_data.json" for k in files):
                kind = "kaggle_input"
            elif "checkpoint.sqlite" in files or "rounds.jsonl" in files:
                kind = "checkpoint"
            elif analysis or any(PurePosixPath(k).name.lower().endswith("report.md") for k in files):
                kind = "analysis"
                reports = [k for k in files if PurePosixPath(k).name.lower().endswith("report.md")]
                if reports:
                    header = archive.read(reports[0]).decode("utf-8", errors="replace").splitlines()[:6]
                    for line in header:
                        if found := re.search(r"revision ([a-f0-9]{7,40})", line):
                            commit = found[1]
                        if found := re.search(r"Suite `([a-zA-Z0-9_-]+)`", line):
                            suite = found[1]
            elif any(k.endswith((".py", ".patch", ".bundle")) for k in files):
                kind = "research_bundle"
            elif summary or manifest or "results.json" in files:
                kind = "results"
            elif "python.exe" in files and "python312.dll" in files:
                kind = "environment"
            elif "encodings/__init__.pyc" in files and "os.pyc" in files:
                kind = "environment"
            else:
                row["note"] = "No recognized run manifest. Retain as-is pending provenance."
    except (BadZipFile, OSError, UnicodeError, ValueError, RuntimeError) as error:
        row["note"] = f"{type(error).__name__}: {error}"
    row.update(kind=kind, suite=suite, commit=commit, report_sections=REPORTS.get(suite, ""))
    if kind == "run" and commit:
        row["run_id"] = f"{row['date']}_{slug(suite)}_{commit[:7]}"
        row["proposed_path"] = f"runs/{row['run_id']}/{path.name}"
    elif kind == "corpus":
        row["proposed_path"] = f"corpora/{path.name}"
    else:
        row["proposed_path"] = rel
    return row


def walk_zips(root):
    for directory, dirs, names in os.walk(root):
        scratch = Path(directory) == root / "tmp"
        dirs[:] = sorted(name for name in dirs
                         if name not in SKIP and not (scratch and name.startswith("refactor-")))
        for name in sorted(names):
            if name.lower().endswith(".zip") and not (scratch and name.startswith("refactor-")):
                yield Path(directory) / name


def link_archives(rows):
    primary_by_hash = {}
    runs = [row for row in rows if row["run_id"]]
    for row in rows:
        prior = primary_by_hash.setdefault(row["sha256"], row)
        if prior is not row:
            row["run_id"] = prior["run_id"]
            row["proposed_path"] = row["old_path"]
            row["note"] = f"Byte-identical copy of {prior['old_path']}. Retain until reviewed."
            continue
        if row["kind"] != "analysis" or not row["commit"]:
            continue
        options = [run for run in runs if run["suite"] == row["suite"]
                   and run["commit"].startswith(row["commit"])]
        if len({run["sha256"] for run in options}) == 1:
            run = options[0]
            row.update(commit=run["commit"], run_id=run["run_id"],
                       proposed_path=f"runs/{run['run_id']}/{Path(row['old_path']).name}")
        elif not options:
            row["note"] = "No raw run with matching suite and commit found."


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workspace", type=Path)
    parser.add_argument("--output", type=Path, default=Path("RUNS.csv"))
    args = parser.parse_args()
    root = args.workspace.resolve(strict=True)
    rows = [inspect_file(path, root) for path in walk_zips(root)]
    link_archives(rows)
    with args.output.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        if row["old_path"] != row["proposed_path"]:
            print("{} -> {}".format(row["old_path"], row["proposed_path"]))
    print(f"{len(rows)} ZIPs inventoried. Dry run only.")


if __name__ == "__main__":
    main()
