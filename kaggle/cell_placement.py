import os
from pathlib import Path
import subprocess
import sys
import tempfile

# Suite placement (docs/MEMORY_E2E_PREDICTIONS.vi.md, P26–P33). GPU T4 x2, Internet On, khoảng 2,5 giờ.
# 9 arm trên 200 câu Main: Ouroboros γ=4 và γ=16, cây trong drafter có/không bộ nhớ và luật dừng, W64.
# Chỉ cần gắn dataset e2e-60 như mọi lần; corpus bộ nhớ có sẵn trong repo, không cần bundle, không cần HF_TOKEN.
STAGES = "P"
INPUT = Path("/kaggle/input/datasets/yumesakihikari/e2e-60")
RESUME = None  # Phiên trước hết giờ: gắn output của phiên đó làm input rồi điền thư mục của nó ở đây.
HOURS = 11
URL = "https://github.com/HoangMaizzz/speculative-world-model.git"
REF = "COMMIT_SHA"  # commit SHA đầy đủ, để mọi phiên dùng cùng code

if not INPUT.is_dir():
    raise FileNotFoundError(f"Kaggle chưa mount dataset: {INPUT}")
if RESUME and not Path(RESUME).is_dir():
    raise FileNotFoundError(RESUME)

scratch = Path("/kaggle/temp")
scratch.mkdir(parents=True, exist_ok=True)
repo = Path(tempfile.mkdtemp(prefix="placement_", dir=scratch))

def run(*args):
    subprocess.run(args, cwd=repo, check=True)

run("git", "init", "-q")
run("git", "fetch", "--depth", "1", URL, REF)
run("git", "checkout", "--detach", "-q", "FETCH_HEAD")
revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
resume_args = ["--resume", str(Path(RESUME).resolve())] if RESUME else []
run(sys.executable, "-u", "scripts/kaggle_pipeline.py", "--revision", revision, "--input", str(INPUT),
    "--stages", STAGES, "--hours", str(HOURS), *resume_args)
