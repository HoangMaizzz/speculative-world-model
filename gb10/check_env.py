"""Environment check for the GB10 run: GPU, torch/CUDA build, FP16 matmul and attention, packages, disk, Hugging Face
access to the gated Llama models (the token itself is never printed). Writes a JSON report."""
import argparse
import importlib
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rep, problems = {}, []
    rep["python"] = sys.version.split()[0]
    rep["machine"] = platform.machine()
    import torch
    rep["torch"] = torch.__version__
    rep["torch_cuda"] = torch.version.cuda
    rep["cuda_available"] = torch.cuda.is_available()
    if not torch.cuda.is_available():
        problems.append("CUDA not available (driver, or --gpus all in Docker mode)")
    else:
        rep["device"] = torch.cuda.get_device_name(0)
        rep["capability"] = list(torch.cuda.get_device_capability(0))
        rep["arch_list"] = torch.cuda.get_arch_list()
        rep["total_memory_gib"] = round(torch.cuda.get_device_properties(0).total_memory / 2**30, 1)
        if "GB10" not in rep["device"]:
            problems.append(f"expected an NVIDIA GB10, found {rep['device']}")
        cap = "sm_%d%d" % tuple(rep["capability"])
        if not any(x in rep["arch_list"] for x in (cap, "sm_120", "compute_120")):
            problems.append(f"this torch build has no kernels for {cap}: use a newer torch (native) or NGC image (Docker)")
        x = torch.randn(4096, 4096, device="cuda", dtype=torch.float16)
        y = (x @ x).float().abs().mean().item()
        q = torch.randn(1, 8, 64, 128, device="cuda", dtype=torch.float16)
        att = torch.softmax((q @ q.transpose(-1, -2)) / 11.3, -1) @ q
        rep["fp16_matmul_ok"] = bool(y == y) and bool(torch.isfinite(att).all())
        torch.cuda.synchronize()
        import time
        t = time.perf_counter()
        for _ in range(20):
            x @ x
        torch.cuda.synchronize()
        rep["fp16_matmul_tflops"] = round(20 * 2 * 4096**3 / (time.perf_counter() - t) / 1e12, 1)
    for mod in ("transformers", "accelerate", "numpy", "pandas", "huggingface_hub", "safetensors", "threadpoolctl",
                "nanobind"):
        try:
            rep[mod] = importlib.import_module(mod).__version__
        except Exception as e:  # noqa: BLE001
            problems.append(f"cannot import {mod}: {type(e).__name__}")
    root = os.environ.get("SWM_ROOT", "/work")
    sys.path.insert(0, os.path.join(root, "repo", "scripts"))
    try:  # SuffixDecoding baseline: needs a C++ compiler on the machine
        import build_suffix_decoding
        build_suffix_decoding.load(tempfile.mkdtemp(prefix="sd_check_"))
        rep["suffix_decoding_build"] = True
    except Exception as e:  # noqa: BLE001
        rep["suffix_decoding_build"] = False
        problems.append(f"cannot build SuffixDecoding ({type(e).__name__}): needs g++/c++ on PATH (ask the admin for build-essential)")
    eagle_py = os.environ.get("EAGLE_PY", "/opt/eagle/bin/python")
    probe = "import torch, transformers; assert torch.cuda.is_available(); print(torch.__version__, transformers.__version__)"
    r = subprocess.run([eagle_py, "-c", probe], capture_output=True, text=True)
    rep["eagle_env"] = r.stdout.strip() or r.stderr.strip()[-300:]
    if r.returncode:
        problems.append("EAGLE environment cannot import torch/transformers with CUDA")
    if not os.path.isfile(os.path.join(os.environ.get("EAGLE_SRC", "/opt/eagle-src"), "COMMIT")):
        problems.append("EAGLE source missing (run setup again)")
    for path in (root, os.environ.get("HF_HOME", "/hf")):
        if os.path.isdir(path):
            rep[f"free_gb_{path}"] = round(shutil.disk_usage(path).free / 1e9, 1)
    if rep.get(f"free_gb_{os.environ.get('HF_HOME', '/hf')}", 1e9) < 60:
        problems.append("less than 60 GB free for the model cache")
    try:
        from huggingface_hub import model_info
        for repo in ("meta-llama/Llama-3.1-8B-Instruct", "meta-llama/Llama-3.2-1B-Instruct"):
            model_info(repo, token=os.environ.get("HF_TOKEN") or None)
        rep["llama_access"] = True
    except Exception as e:  # noqa: BLE001
        rep["llama_access"] = False
        problems.append(f"no access to the gated Llama models ({type(e).__name__}): set HF_TOKEN or huggingface-cli login")
    rep["hf_token_set"] = bool(os.environ.get("HF_TOKEN"))
    try:  # another job on the same GPU slows and adds noise to every timing; reported, not a hard stop
        apps = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader"],
                              capture_output=True, text=True, timeout=20).stdout.strip().splitlines()
        rep["other_gpu_processes"] = [a for a in apps if a.split(",")[0].strip() != str(os.getpid())]
        rep["load1"] = round(os.getloadavg()[0], 2)
    except (OSError, subprocess.SubprocessError):
        rep["other_gpu_processes"] = None
    rep["problems"] = problems
    with open(a.out, "w") as f:
        json.dump(rep, f, indent=1)
    print(json.dumps(rep, indent=1))
    if rep.get("other_gpu_processes"):
        print("WARNING: other processes are using the GPU now:", "; ".join(rep["other_gpu_processes"]),
              "\n  Timings (ms/token) will be slower and noisier. Best: run when they have finished, or set SWM_WAIT_IDLE=1.")
    print("OK" if not problems else "PROBLEMS:\n  - " + "\n  - ".join(problems))
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
