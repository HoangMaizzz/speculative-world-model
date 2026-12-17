import os
from pathlib import Path
import subprocess
import sys
import tempfile

# Việc 5: EAGLE-3 trên T4 trước GB10 (docs/MEMORY_E2E_PREDICTIONS.vi.md, P50-P54). GPU T4 x2, Internet On.
# Gắn: bundle Llama (memory_corpus_llama.zip) và dataset e2e-60; bật Kaggle Secret HF_TOKEN (quyền đọc Llama).
STAGES = "E"                       # eagle_ours (method trên cặp Llama) rồi eagle3 (EAGLE-3 chính thức, có/không bộ nhớ)
INPUT = Path("/kaggle/input")
BUNDLES = Path("/kaggle/input")
RESUME = None  # Phiên trước hết giờ: gắn output của phiên đó làm input rồi điền thư mục của nó ở đây.
HOURS = 11
URL = "https://github.com/HoangMaizzz/speculative-world-model.git"
REF = "3ec2b88bc3809587424c8363a10e42047d5abb0a"

if RESUME and not Path(RESUME).is_dir():
    raise FileNotFoundError(RESUME)
try:
    from kaggle_secrets import UserSecretsClient
    os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")  # không in ra
except Exception as error:
    raise SystemExit(f"Cần Kaggle Secret HF_TOKEN để tải Llama ({type(error).__name__})")

scratch = Path("/kaggle/temp")
scratch.mkdir(parents=True, exist_ok=True)
repo = Path(tempfile.mkdtemp(prefix="eagle_", dir=scratch))

def run(*args):
    subprocess.run(args, cwd=repo, check=True)

run("git", "init", "-q")
run("git", "fetch", "--depth", "1", URL, REF)
run("git", "checkout", "--detach", "-q", "FETCH_HEAD")
revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
resume_args = ["--resume", str(Path(RESUME).resolve())] if RESUME else []
run(sys.executable, "-u", "scripts/kaggle_pipeline.py", "--revision", revision, "--input", str(INPUT),
    "--stages", STAGES, "--hours", str(HOURS), "--bundles", str(BUNDLES), *resume_args)
