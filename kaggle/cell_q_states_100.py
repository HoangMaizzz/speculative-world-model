from hashlib import sha256
from pathlib import Path
import subprocess
import sys
import tempfile

INPUT = Path("/kaggle/input/datasets/ainzkhail/e2e-60")
URL = "https://github.com/HoangMaizzz/speculative-world-model.git"
REVISION = "e2a6b39f0f7829add73fbd15702a1d962878e233"
DATA_SHA = "5c8835603b8242166c1549d72fd5850c181feb9e391abe3bee189147150a16b4"

if not INPUT.is_dir():
    raise FileNotFoundError(f"Kaggle chưa mount dataset: {INPUT}")
data = next(
    (p for p in sorted(INPUT.rglob("retrieval_alignment_data.json"))
     if sha256(p.read_bytes()).hexdigest() == DATA_SHA),
    None,
)
if data is None:
    raise FileNotFoundError(f"Không tìm thấy retrieval_alignment_data.json đúng phiên bản trong {INPUT}")

temp = Path("/kaggle/temp")
temp.mkdir(parents=True, exist_ok=True)
repo = Path(tempfile.mkdtemp(prefix="q_states100_", dir=temp))
def run(*args):
    subprocess.run(args, cwd=repo, check=True)

run("git", "init", "-q")
run("git", "fetch", "--depth", "1", URL, REVISION)
run("git", "checkout", "--detach", "-q", "FETCH_HEAD")
revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
# Thu trạng thái ẩn của Q trên 100 câu trace rồi chạy replay bộ nhớ kNN trên CPU.
# Chạy lại cell sẽ tiếp tục từ các câu đã lưu trong /kaggle/working.
run(sys.executable, "-u", "scripts/kaggle_q_states.py",
    "--input", str(data), "--revision", revision, "--per-domain", "50", "--max-new", "256")
