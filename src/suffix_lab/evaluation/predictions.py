"""Preregistered memory predictions shared by the reporter and documentation."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
PREDICTIONS = json.loads((ROOT / "configs/predictions/memory.yaml").read_text(encoding="utf-8"))


def limit(prediction, threshold):
    return PREDICTIONS[prediction]["limits"][threshold]


def markdown():
    lines = [
        "# Registered memory predictions",
        "",
        "Generated from [memory.yaml](../configs/predictions/memory.yaml). "
        "The registration commits retain the original protocol.",
        "",
        "| ID | Registered condition | Registration commit |",
        "| --- | --- | --- |",
    ]
    for name, item in PREDICTIONS.items():
        description = item["prediction"].replace("|", r"\|")
        lines.append(f"| {name} | {description} | `{item['registration_commit']}` |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    (ROOT / "docs/PREDICTIONS.md").write_text(markdown(), encoding="utf-8")
