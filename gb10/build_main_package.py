"""Build the ZIP for the person who runs mimir_gb10_main.py on a GB10.  usage: build_main_package.py OUT.zip   (from a clean commit)
Tracked files that the run needs, read from HEAD, and the prompts and store texts of both parts (repo/inputs)."""
from pathlib import Path
import subprocess
import sys
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]
FOLDERS = ("scripts/", "src/", "configs/", "third_party/")
FILES = {"source-lock.json", "gb10/gb10_driver.py", "gb10/setup_native.sh", "gb10/requirements-gb10.txt"}


def git(*args):
    return subprocess.run(["git", "-C", str(ROOT), *args], check=True, capture_output=True).stdout


def main():
    if git("status", "--porcelain", "--untracked-files=no").strip():
        raise SystemExit("Commit first: the package must match one revision")
    revision = git("rev-parse", "HEAD").decode().strip()
    names = [n for n in git("ls-files").decode().splitlines() if n.startswith(FOLDERS) or n in FILES]
    assert FILES <= set(names), FILES - set(names)
    members = {f"repo/{n}": git("show", f"HEAD:{n}") for n in names}
    sys.path[:0] = [str(ROOT/"scripts"), str(ROOT/"src")]
    from mimir_gb10_main import PARTS, freeze
    members |= {f"repo/inputs/{part}.json.gz": freeze(part) for part in PARTS}
    members |= {"repo/REVISION.txt": revision.encode() + b"\n", "run_main.sh": git("show", "HEAD:gb10/run_main.sh"),
                "HUONG_DAN.md": git("show", "HEAD:gb10/HUONG_DAN_MAIN.md")}
    with ZipFile(sys.argv[1], "w", ZIP_DEFLATED) as z:
        for name, data in sorted(members.items()):
            info = ZipInfo("gb10_main/" + name, (2026, 12, 28, 0, 0, 0))
            info.external_attr = (0o755 if name.endswith(".sh") else 0o644) << 16
            z.writestr(info, data, ZIP_DEFLATED)
    print(f"{sys.argv[1]}: {len(members)} files, {Path(sys.argv[1]).stat().st_size / 2**20:.1f} MB, revision {revision}")


if __name__ == "__main__":
    main()
