"""No torch/model/network imports in the diagnostic core."""
__version__ = "0.1.0"


# Preserve imports made by legacy checkout entry points. Paper suites import
# exclusively from the current package tree.
from pathlib import Path

_legacy_sources = Path(__file__).resolve().parents[2] / "legacy" / "src" / "suffix_lab"
if _legacy_sources.is_dir():
    __path__.append(str(_legacy_sources))
