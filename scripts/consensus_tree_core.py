"""Compatibility import for `suffix_lab.decoding.consensus`."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from suffix_lab.decoding import consensus as _implementation

sys.modules[__name__] = _implementation
