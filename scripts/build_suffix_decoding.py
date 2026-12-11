"""Compile the vendored SuffixDecoding core (third_party/arctic_suffix_decoding) and import it.

The built package is laid out as arctic_inference.suffix_decoding so the official cache.py imports
its extension unchanged. Needs cmake, ninja and nanobind==2.9.2 in the running Python."""

from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT/"third_party/arctic_suffix_decoding"


def build(out):
    out = Path(out)
    package = out/"pkg/arctic_inference/suffix_decoding"
    if not any(package.glob("_C*.so")):
        work = out/"cmake"
        subprocess.run(["cmake", "-S", str(SOURCE/"csrc"), "-B", str(work), "-G", "Ninja",
                        f"-DPython_EXECUTABLE={sys.executable}"], check=True, stdout=subprocess.DEVNULL)
        subprocess.run(["cmake", "--build", str(work)], check=True, stdout=subprocess.DEVNULL)
        package.mkdir(parents=True, exist_ok=True)
        for lib in work.glob("_C*.so"):
            shutil.copy2(lib, package/lib.name)
        shutil.copy2(SOURCE/"cache.py", package/"cache.py")
        (package/"__init__.py").write_text("from .cache import SuffixDecodingCache, SuffixDecodingDraft\n")
        (package.parent/"__init__.py").write_text("")
    return out/"pkg"


def load(out):
    path = str(build(out))
    if path not in sys.path:
        sys.path.insert(0, path)
    from arctic_inference.suffix_decoding import SuffixDecodingCache
    return SuffixDecodingCache


if __name__ == "__main__":
    print(load(sys.argv[1] if len(sys.argv) > 1 else "/tmp/suffix_decoding_build"))
