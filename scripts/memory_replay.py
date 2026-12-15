"""Compatibility import for `suffix_lab.replay.memory`."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from suffix_lab.replay import memory as _implementation

sys.modules[__name__] = _implementation
