import os
from pathlib import Path
import subprocess
import sys
import tempfile

# Phản biện vòng 2, notebook R2 (docs/MEMORY_E2E_PREDICTIONS.vi.md, P34-P42). GPU T4 x2, Internet On.
# Chạy song song được với notebook còn lại (R1 / R2). Dữ liệu được tìm tự động trong mọi input đã gắn.
STAGES = "R2"
INPUT = Path("/kaggle/input")      # chứa retrieval_alignment_kaggle_input.zip (dataset e2e-60)
BUNDLES = Path("/kaggle/input")    # R2: memory_corpus.zip của code và của Llama
RESUME = None  # Phiên trước hết giờ: gắn output của phiên đó làm input rồi điền thư mục của nó ở đây.
HOURS = 11
URL = "https://github.com/HoangMaizzz/speculative-world-model.git"
REF = "52e045bb2f2a1763fedc8e8df807f78914478bc7"

if RESUME and not Path(RESUME).is_dir():
    raise FileNotFoundError(RESUME)
try:
    from kaggle_secrets import UserSecretsClient
    os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")  # không in ra
except Exception as error:  # chưa gắn secret: vẫn chạy holdout và fp32, bỏ qua Llama
    print("Không đọc được Kaggle Secret HF_TOKEN:", type(error).__name__)

scratch = Path("/kaggle/temp")
scratch.mkdir(parents=True, exist_ok=True)
repo = Path(tempfile.mkdtemp(prefix="review_", dir=scratch))

def run(*args):
    subprocess.run(args, cwd=repo, check=True)

run("git", "init", "-q")
run("git", "fetch", "--depth", "1", URL, REF)
run("git", "checkout", "--detach", "-q", "FETCH_HEAD")
revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
resume_args = ["--resume", str(Path(RESUME).resolve())] if RESUME else []
run(sys.executable, "-u", "scripts/kaggle_pipeline.py", "--revision", revision, "--input", str(INPUT),
    "--stages", STAGES, "--hours", str(HOURS), "--bundles", str(BUNDLES), *resume_args)
