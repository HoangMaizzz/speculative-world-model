import os
from pathlib import Path
import subprocess
import sys
import tempfile


# Nhóm M6: tổng quát hoá Mở rộng 1 (P91-P96). GPU T4 x2, Internet On.
# Cần gắn làm input (Add Input): seed data (retrieval_alignment_kaggle_input.zip), memory_corpus_code.zip,
# memory_corpus_llama.zip, full_eval_results_M5.zip (kết quả M5 ngày 22/12), và Kaggle Secret HF_TOKEN (cho Llama).
# Thứ tự: m5_rereplay (~1,5 giờ) -> m5_code + replay (~3,5 giờ) -> m5_llama + replay (~3,5 giờ).
STAGES = "M6"
INPUT = Path("/kaggle/input")      # các file trên được tìm tự động theo nội dung
BUNDLES = Path("/kaggle/input")
RESUME = None  # Phiên trước hết giờ: gắn output của phiên đó làm input rồi điền thư mục của nó ở đây.
HOURS = 11.3
URL = "https://github.com/HoangMaizzz/speculative-world-model.git"
REF = "1d547d6ad6c10964fae2f5f6441ebd671c931a29"

if RESUME and not Path(RESUME).is_dir():
    raise FileNotFoundError(RESUME)
try:
    from kaggle_secrets import UserSecretsClient
    os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")  # không in ra
except Exception as error:
    raise SystemExit(f"Cần Kaggle Secret HF_TOKEN để tải Llama ({type(error).__name__})")

scratch = Path("/kaggle/temp")
scratch.mkdir(parents=True, exist_ok=True)
repo = Path(tempfile.mkdtemp(prefix="m6_", dir=scratch))

def run(*args):
    subprocess.run(args, cwd=repo, check=True)

run("git", "init", "-q")
run("git", "fetch", "--depth", "1", URL, REF)
run("git", "checkout", "--detach", "-q", "FETCH_HEAD")
revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
resume_args = ["--resume", str(Path(RESUME).resolve())] if RESUME else []
run(sys.executable, "-u", "scripts/kaggle_pipeline.py", "--revision", revision, "--input", str(INPUT),
    "--stages", STAGES, "--hours", str(HOURS), "--bundles", str(BUNDLES), *resume_args)
