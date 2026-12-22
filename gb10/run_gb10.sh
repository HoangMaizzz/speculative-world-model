#!/usr/bin/env bash
# GB10 (DGX Spark) runner. Usage: ./run_gb10.sh {setup|check|calib|e2e|extra|m5|status|shell}
# Default mode is native (no root, no Docker): setup builds Python environments under ./env.
# Optional environment: HF_TOKEN, HF_CACHE (default ~/.cache/huggingface), SWM_MODE=docker (needs docker access;
# then also IMAGE_BASE, TAG, DOCKER).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
HF_CACHE="${HF_CACHE:-$HOME/.cache/huggingface}"
MODE="${SWM_MODE:-native}"
mkdir -p "$HF_CACHE" "$HERE/results"

if [ "$MODE" = "docker" ]; then
  IMAGE_BASE="${IMAGE_BASE:-nvcr.io/nvidia/pytorch:26.01-py3}"
  TAG="${TAG:-swm-gb10:1}"
  DOCKER="${DOCKER:-docker}"
  run() {
    $DOCKER run --rm --gpus all --ipc=host --ulimit memlock=-1 --ulimit stack=67108864 \
      -e HF_TOKEN -e HF_HOME=/hf -e SWM_CALIB_PROMPTS \
      -v "$HF_CACHE":/hf -v "$HERE":/work -w /work "$@"
  }
  case "${1:-help}" in
    setup)  $DOCKER pull "$IMAGE_BASE"
            $DOCKER build --build-arg BASE="$IMAGE_BASE" -t "$TAG" -f "$HERE/repo/gb10/Dockerfile" "$HERE/repo/gb10" ;;
    check|calib|e2e|extra|m5|status)
            run "$TAG" python3 /work/repo/gb10/gb10_driver.py "$1" 2>&1 | tee -a "$HERE/results/run_$1.log" ;;
    shell)  run -it "$TAG" bash ;;
    *)      sed -n '2,5p' "$0"; exit 1 ;;
  esac
  exit
fi

ENV="$HERE/env"
export SWM_ROOT="$HERE" SWM_PY="$ENV/swm/bin/python" EAGLE_PY="$ENV/eagle/bin/python" EAGLE_SRC="$ENV/eagle-src"
export HF_HOME="$HF_CACHE" HF_HUB_DISABLE_TELEMETRY=1 TOKENIZERS_PARALLELISM=false PATH="$ENV/swm/bin:$PATH"   # cmake, ninja for SuffixDecoding
case "${1:-help}" in
  setup)  bash "$HERE/repo/gb10/setup_native.sh" "$HERE" 2>&1 | tee -a "$HERE/results/run_setup.log" ;;
  check|calib|e2e|extra|m5|status)
          [ -x "$SWM_PY" ] || { echo "run ./run_gb10.sh setup first"; exit 1; }
          "$SWM_PY" "$HERE/repo/gb10/gb10_driver.py" "$1" 2>&1 | tee -a "$HERE/results/run_$1.log" ;;
  shell)  echo "Environment: source $ENV/swm/bin/activate  (EAGLE: $ENV/eagle/bin/python)"
          exec bash --rcfile <(echo "source ~/.bashrc 2>/dev/null; source $ENV/swm/bin/activate") ;;
  *)      sed -n '2,5p' "$0"; exit 1 ;;
esac
