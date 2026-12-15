"""Compatibility import for `suffix_lab.models.families`."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from suffix_lab.models import families as _implementation

sys.modules[__name__] = _implementation
