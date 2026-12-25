#!/usr/bin/env bash
# No-root setup for the GB10 run: everything goes under <package>/env, nothing outside it is changed
# (no sudo, no apt, no Docker, no edits to ~/.bashrc).
#   env/bin/uv        uv (only if no uv is on PATH)
#   env/python        a standalone Python 3.12 downloaded by uv
#   env/swm           method + baselines: torch 2.9.1 (official cu130 aarch64 wheel), same pins as the Kaggle runs
#   env/eagle         official EAGLE-3: torch 2.9.1 cu130, transformers 4.53.1
#   env/eagle-src     SafeAILab/EAGLE @ cb7e0841
# Usage: setup_native.sh <package dir>. Safe to rerun: finished steps are skipped.
set -euo pipefail
PKG="$(cd "${1:?package dir}" && pwd)"
ENV="$PKG/env"
REQ="$PKG/repo/gb10/requirements-gb10.txt"
TORCH="torch==2.9.1"
TORCH_INDEX="https://download.pytorch.org/whl/cu130"
EAGLE_COMMIT="cb7e0841fe0c206c6ed74a197ad5e2a1f13f5a2b"
mkdir -p "$ENV"
export UV_PYTHON_INSTALL_DIR="$ENV/python" UV_CACHE_DIR="$ENV/uv-cache" UV_NO_PROGRESS=1 UV_PYTHON_PREFERENCE=only-managed

[ "$(uname -m)" = "aarch64" ] || echo "warning: expected aarch64 (DGX Spark), found $(uname -m)"
for tool in git curl; do command -v "$tool" >/dev/null || { echo "missing $tool on PATH"; exit 1; }; done

UV="$(command -v uv || true)"
if [ -z "$UV" ]; then
  if [ ! -x "$ENV/bin/uv" ]; then
    curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR="$ENV/bin" UV_NO_MODIFY_PATH=1 sh \
    || { echo "uv installer failed; trying pip (PyPI) into $ENV/uvpkg"
         python3 -m pip install -q --break-system-packages --target "$ENV/uvpkg" uv
         mkdir -p "$ENV/bin" && ln -sf "$ENV/uvpkg/bin/uv" "$ENV/bin/uv"; }
  fi
  UV="$ENV/bin/uv"
fi
echo "uv: $("$UV" --version)"

make_env() {  # name, extra packages...
  local dir="$ENV/$1"; shift
  if [ ! -f "$dir/.done" ]; then
    rm -rf "$dir"
    "$UV" venv --python 3.12 "$dir"
    "$UV" pip install --python "$dir/bin/python" "$TORCH" --index-url "$TORCH_INDEX"
    "$UV" pip install --python "$dir/bin/python" "$@"
    "$dir/bin/python" -c "import torch, transformers; print('$(basename "$dir")', torch.__version__, torch.version.cuda, transformers.__version__)"
    touch "$dir/.done"
  fi
}
make_env swm -r "$REQ" nanobind==2.9.2 cmake==3.31.6 ninja==1.11.1.4 threadpoolctl
if [ "${SWM_SKIP_EAGLE:-0}" != 1 ]; then   # the test 4 package needs no EAGLE
make_env eagle transformers==4.53.1 accelerate==1.10.1 safetensors huggingface_hub sentencepiece protobuf tokenizers

if [ ! -f "$ENV/eagle-src/COMMIT" ]; then
  rm -rf "$ENV/eagle-src"
  git init -q "$ENV/eagle-src"
  git -C "$ENV/eagle-src" fetch -q --depth 1 https://github.com/SafeAILab/EAGLE.git "$EAGLE_COMMIT"
  git -C "$ENV/eagle-src" checkout --detach -q FETCH_HEAD
  echo "$EAGLE_COMMIT" > "$ENV/eagle-src/COMMIT"
fi
fi
echo "setup done: $ENV"
