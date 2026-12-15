from pathlib import Path
import subprocess
import sys
import tempfile

INPUT = Path("/kaggle/input/datasets/ainzkhail/e2e-60")
RESUME = None  # Điền đường dẫn full_eval_results.zip của suite drafter-tau để chạy tiếp.
HOURS = 8  # ước tính ~4,7 giờ cho 100 câu × 25 cấu hình
URL = "https://github.com/HoangMaizzz/speculative-world-model.git"
REVISION = "967eb69a7621da956b50584ebd9a8c556d11b307"

input_path = INPUT if INPUT.is_dir() else Path("/kaggle/input")
checkpoint = Path(RESUME).resolve() if RESUME else None
if checkpoint is not None and not checkpoint.is_file():
    raise FileNotFoundError(checkpoint)

scratch = Path("/kaggle/temp")
scratch.mkdir(parents=True, exist_ok=True)
repo = Path(tempfile.mkdtemp(prefix="full_eval_drafter_tau_", dir=scratch))

def run(*args):
    subprocess.run(args, cwd=repo, check=True)

print("Drafter Tau · 50 MATH-500 + 50 GSM8K · 25 cấu hình", flush=True)
run("git", "init", "-q")
run("git", "fetch", "--depth", "1", URL, REVISION)
run("git", "checkout", "--detach", "-q", "FETCH_HEAD")
revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
resume_args = ["--resume", str(checkpoint)] if checkpoint else []
run(
    sys.executable, "-u", "scripts/kaggle_full_eval.py",
    "--input", str(input_path), "--revision", revision,
    "--suite", "drafter-tau", "--max-new", "256", "--hours", str(HOURS), *resume_args,
)
