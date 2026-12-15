"""Suite definitions stored as JSON-compatible YAML."""

from dataclasses import dataclass
import json
from pathlib import Path


@dataclass(frozen=True)
class Suite:
    prompt_config: str
    prompts_per_domain: int
    gpu0_layers: int
    family: str
    workload: str
    requires_bundle: bool
    memory: bool
    arms: tuple[str, ...]
    pairs: tuple[tuple[str, str], ...]


def load_suites(directory):
    directory = Path(directory)
    names = json.loads((directory / "index.json").read_text(encoding="utf-8"))
    suites = {}
    if len(set(names)) != len(names):
        raise ValueError("Duplicate suite names")
    for name in names:
        row = json.loads((directory / f"{name}.yaml").read_text(encoding="utf-8"))
        if row.pop("name") != name:
            raise ValueError(f"Incorrect name in suite configuration {name}")
        arms = tuple(row.pop("arms"))
        pairs = tuple(tuple(pair) for pair in row.pop("pairs"))
        if not arms or len(set(arms)) != len(arms):
            raise ValueError(f"Empty or duplicate arms for {name}")
        if not all(len(pair) == 2 and set(pair) <= set(arms) for pair in pairs):
            raise ValueError(f"Unknown arm in comparisons for {name}")
        suites[name] = Suite(arms=arms, pairs=pairs, **row)
    return suites
