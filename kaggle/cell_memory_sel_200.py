from pathlib import Path
import subprocess
import sys
import tempfile

INPUT = Path("/kaggle/input/datasets/ainzkhail/e2e-60")  # cùng dataset với các run Main trước
RESUME = None  # Điền đường dẫn full_eval_results.zip của suite memory_sel để chạy tiếp.
HOURS = 11     # ước tính ~2–2,5 giờ cho 200 câu × 5 arm
URL = "https://github.com/HoangMaizzz/speculative-world-model.git"
REVISION = "d7ed2de2eba551d0476aa2f30da7f52e7ca2857a"

if not INPUT.is_dir():
    raise FileNotFoundError(f"Kaggle chưa mount dataset: {INPUT}")
checkpoint = Path(RESUME).resolve() if RESUME else None
if checkpoint is not None and not checkpoint.is_file():
    raise FileNotFoundError(checkpoint)

scratch = Path("/kaggle/temp")
scratch.mkdir(parents=True, exist_ok=True)
repo = Path(tempfile.mkdtemp(prefix="memory_sel_", dir=scratch))

def run(*args):
    subprocess.run(args, cwd=repo, check=True)

run("git", "init", "-q")
run("git", "fetch", "--depth", "1", URL, REVISION)
run("git", "checkout", "--detach", "-q", "FETCH_HEAD")
revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
resume_args = ["--resume", str(checkpoint)] if checkpoint else []
run(
    sys.executable, "-u", "scripts/kaggle_full_eval.py",
    "--input", str(INPUT), "--revision", revision,
    "--suite", "memory_sel", "--max-new", "256", "--hours", str(HOURS), *resume_args,
)
