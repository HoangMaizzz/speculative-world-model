from pathlib import Path
import subprocess
import sys
import tempfile

INPUT = Path("/kaggle/input/datasets/ainzkhail/e2e-60")
RESUME = None  # ZIP full_eval_results.zip từ suite drafter-main cùng commit.
HOURS = 11
URL = "https://github.com/HoangMaizzz/speculative-world-model.git"
REVISION = "614a786ec4ccc74b48e9a933900fcaf18af7b0d5"

input_path = INPUT if INPUT.is_dir() else Path("/kaggle/input")
checkpoint = Path(RESUME).resolve() if RESUME else None
if checkpoint is not None and not checkpoint.is_file():
    raise FileNotFoundError(checkpoint)

scratch = Path("/kaggle/temp")
scratch.mkdir(parents=True, exist_ok=True)
repo = Path(tempfile.mkdtemp(prefix="full_eval_drafter_main_", dir=scratch))

def run(*args):
    subprocess.run(args, cwd=repo, check=True)

print("Drafter swap · 100 MATH-500 + 100 GSM8K của Main · 21 cấu hình", flush=True)
run("git", "init", "-q")
run("git", "fetch", "--depth", "1", URL, REVISION)
run("git", "checkout", "--detach", "-q", "FETCH_HEAD")
revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
resume_args = ["--resume", str(checkpoint)] if checkpoint else []
run(
    sys.executable, "-u", "scripts/kaggle_full_eval.py",
    "--input", str(input_path), "--revision", revision,
    "--suite", "drafter-main", "--max-new", "256", "--hours", str(HOURS), *resume_args,
)
