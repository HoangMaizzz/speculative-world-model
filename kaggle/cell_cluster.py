import os
from pathlib import Path
import subprocess
import sys
import tempfile

# Bộ nhớ phân cụm (docs/MEMORY_E2E_PREDICTIONS.vi.md, P19–P25). GPU T4 x2, Internet On, ~6–6,5 giờ.
# Chạy 3 suite: Qwen toán, Qwen code, rồi Llama toán; mỗi suite 5 arm trên 200 câu.
# Cần gắn làm input: dataset e2e-60 như mọi lần, và output của notebook đã chạy nhóm A,B (hoặc một dataset chứa hai
# file memory_corpus.zip của Llama và code). Bundle được nhận ra bằng manifest, không cần sửa đường dẫn.
STAGES = "K"
INPUT = Path("/kaggle/input/datasets/ainzkhail/e2e-60")  # cùng dataset với các run trước
BUNDLES = Path("/kaggle/input")  # tìm memory_corpus.zip ở mọi input đã gắn
RESUME = None  # Phiên trước hết giờ: gắn output của phiên đó làm input rồi điền thư mục của nó ở đây.
HOURS = 11
URL = "https://github.com/HoangMaizzz/speculative-world-model.git"
REF = "refs/heads/claude/memory-scaling"  # thay bằng commit SHA đầy đủ để mọi phiên dùng cùng code

if not INPUT.is_dir():
    raise FileNotFoundError(f"Kaggle chưa mount dataset: {INPUT}")
if RESUME and not Path(RESUME).is_dir():
    raise FileNotFoundError(RESUME)
try:
    from kaggle_secrets import UserSecretsClient
    os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")  # không in ra
except Exception as error:  # chưa gắn secret: vẫn chạy hai suite Qwen, bỏ qua Llama
    print("Không đọc được Kaggle Secret HF_TOKEN:", type(error).__name__)

scratch = Path("/kaggle/temp")
scratch.mkdir(parents=True, exist_ok=True)
repo = Path(tempfile.mkdtemp(prefix="cluster_", dir=scratch))

def run(*args):
    subprocess.run(args, cwd=repo, check=True)

run("git", "init", "-q")
run("git", "fetch", "--depth", "1", URL, REF)
run("git", "checkout", "--detach", "-q", "FETCH_HEAD")
revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
resume_args = ["--resume", str(Path(RESUME).resolve())] if RESUME else []
run(sys.executable, "-u", "scripts/kaggle_pipeline.py", "--revision", revision, "--input", str(INPUT),
    "--stages", STAGES, "--hours", str(HOURS), "--bundles", str(BUNDLES), *resume_args)
