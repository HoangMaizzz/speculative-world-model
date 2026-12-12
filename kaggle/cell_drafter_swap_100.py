from pathlib import Path
import subprocess
import sys
import tempfile

INPUT = Path("/kaggle/input/datasets/ainzkhail/e2e-60")
RESUME = None  # Điền đường dẫn full_eval_results.zip của suite drafter để chạy tiếp.
HOURS = 7  # ước tính ~4-4,5 giờ cho 100 câu mới × 21 cấu hình
URL = "https://github.com/HoangMaizzz/speculative-world-model.git"
REF = "refs/heads/claude/drafter-swap"  # đổi nếu bạn push dưới tên nhánh khác

if not INPUT.is_dir():
    raise FileNotFoundError(f"Kaggle chưa mount dataset: {INPUT}")
checkpoint = Path(RESUME).resolve() if RESUME else None
if checkpoint is not None and not checkpoint.is_file():
    raise FileNotFoundError(checkpoint)

scratch = Path("/kaggle/temp")
scratch.mkdir(parents=True, exist_ok=True)
repo = Path(tempfile.mkdtemp(prefix="full_eval_drafter_", dir=scratch))

def run(*args):
    subprocess.run(args, cwd=repo, check=True)

run("git", "init", "-q")
run("git", "fetch", "--depth", "1", URL, REF)
run("git", "checkout", "--detach", "-q", "FETCH_HEAD")
revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
resume_args = ["--resume", str(checkpoint)] if checkpoint else []
run(
    sys.executable, "-u", "scripts/kaggle_full_eval.py",
    "--input", str(INPUT), "--revision", revision,
    "--suite", "drafter", "--max-new", "256", "--hours", str(HOURS), *resume_args,
)
