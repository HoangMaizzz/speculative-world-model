from pathlib import Path
import subprocess
import sys
import tempfile

INPUT = Path("/kaggle/input/datasets/ainzkhail/e2e-60")
MODE = "e2e"  # Đổi thành "state-replay" để thu hidden state và chạy replay.
RESUME = None  # Với e2e, có thể điền đường dẫn frontier_e2e_results.zip từ lần trước.
URL = "https://github.com/HoangMaizzz/speculative-world-model.git"
REF = "refs/heads/codex/call-bound-e2e-60"  # Có thể thay bằng SHA muốn chạy.

if not INPUT.is_dir():
    raise FileNotFoundError(f"Kaggle chưa mount dataset: {INPUT}")
if MODE not in ("e2e", "state-replay"):
    raise ValueError(f"MODE không hợp lệ: {MODE}")
if RESUME and MODE != "e2e":
    raise ValueError("RESUME chỉ áp dụng cho MODE='e2e'")
if RESUME and not Path(RESUME).is_file():
    raise FileNotFoundError(RESUME)

scratch = Path("/kaggle/temp")
scratch.mkdir(parents=True, exist_ok=True)
repo = Path(tempfile.mkdtemp(prefix="call_bound60_", dir=scratch))


def run(*args):
    subprocess.run(args, cwd=repo, check=True)


run("git", "init", "-q")
run("git", "fetch", "--depth", "1", URL, REF)
run("git", "checkout", "--detach", "-q", "FETCH_HEAD")
revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
common = ["--input", str(INPUT), "--revision", revision, "--per-domain", "30", "--max-new", "256"]
if MODE == "e2e":
    resume = ["--resume", str(Path(RESUME).resolve())] if RESUME else []
    run(sys.executable, "-u", "scripts/kaggle_frontier_e2e.py", *common,
        "--preset", "call-bound", *resume)
else:
    run(sys.executable, "-u", "scripts/kaggle_q_states.py", *common, "--offset", "50")
