from hashlib import sha256
from pathlib import Path
import subprocess
import sys
import tempfile

INPUT = Path("/kaggle/input/datasets/ainzkhail/e2e-60")
URL = "https://github.com/HoangMaizzz/speculative-world-model.git"
REV = "<COMMIT_SHA>"  # SHA 40 ký tự của commit đã push
DATA_SHA = "5c8835603b8242166c1549d72fd5850c181feb9e391abe3bee189147150a16b4"
RESUME = None  # Có thể điền đường dẫn frontier_e2e_results.zip của lần chạy này

if not INPUT.is_dir():
    raise FileNotFoundError(f"Kaggle chưa mount dataset: {INPUT}")
data = next(
    (p for p in sorted(INPUT.rglob("retrieval_alignment_data.json"))
     if sha256(p.read_bytes()).hexdigest() == DATA_SHA),
    None,
)
if data is None:
    raise FileNotFoundError(f"Không tìm thấy retrieval_alignment_data.json đúng phiên bản trong {INPUT}")
if RESUME and not Path(RESUME).is_file():
    raise FileNotFoundError(RESUME)

temp = Path("/kaggle/temp")
temp.mkdir(parents=True, exist_ok=True)
repo = Path(tempfile.mkdtemp(prefix="call_bound60_", dir=temp))
def run(*args):
    subprocess.run(args, cwd=repo, check=True)

run("git", "init", "-q")
run("git", "fetch", "--depth", "1", URL, REV)
run("git", "checkout", "--detach", "-q", REV)
cmd = [sys.executable, "-u", "scripts/kaggle_frontier_e2e.py",
       "--input", str(data), "--revision", REV,
       "--preset", "call-bound", "--per-domain", "30", "--max-new", "256"]
if RESUME:
    cmd += ["--resume", str(RESUME)]
run(*cmd)
