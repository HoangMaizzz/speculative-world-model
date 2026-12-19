#!/usr/bin/env bash
# GB10 (DGX Spark) runner. Usage: ./run_gb10.sh {setup|check|calib|e2e|extra|status|shell}
# Environment (optional): IMAGE_BASE, HF_CACHE (default ~/.cache/huggingface), DOCKER (e.g. "sudo docker"), HF_TOKEN.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
IMAGE_BASE="${IMAGE_BASE:-nvcr.io/nvidia/pytorch:26.01-py3}"
TAG="${TAG:-swm-gb10:1}"
HF_CACHE="${HF_CACHE:-$HOME/.cache/huggingface}"
DOCKER="${DOCKER:-docker}"
mkdir -p "$HF_CACHE" "$HERE/results"
run() {
  $DOCKER run --rm --gpus all --ipc=host --ulimit memlock=-1 --ulimit stack=67108864 \
    -e HF_TOKEN -e HF_HOME=/hf -e SWM_CALIB_PROMPTS \
    -v "$HF_CACHE":/hf -v "$HERE":/work -w /work "$@"
}
case "${1:-help}" in
  setup)  $DOCKER pull "$IMAGE_BASE"
          $DOCKER build --build-arg BASE="$IMAGE_BASE" -t "$TAG" -f "$HERE/repo/gb10/Dockerfile" "$HERE/repo/gb10" ;;
  check|calib|e2e|extra|status)
          run "$TAG" python3 /work/repo/gb10/gb10_driver.py "$1" 2>&1 | tee -a "$HERE/results/run_$1.log" ;;
  shell)  run -it "$TAG" bash ;;
  *)      sed -n '2,3p' "$0"; exit 1 ;;
esac
