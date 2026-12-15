"""Compatibility entry point for the retired experiment."""
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import runpy
import sys

_legacy = Path(__file__).resolve().parents[1] / "legacy" / "scripts" / Path(__file__).name
sys.path.insert(0, str(Path(__file__).resolve().parent))
if __name__ == "__main__":
    runpy.run_path(str(_legacy), run_name="__main__")
else:
    _spec = spec_from_file_location(__name__, _legacy)
    _module = module_from_spec(_spec)
    sys.modules[__name__] = _module
    _spec.loader.exec_module(_module)
    globals().update(_module.__dict__)
