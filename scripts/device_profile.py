"""Which GPUs the benchmark runs on: Kaggle T4 x2 (default) or one NVIDIA GB10 (DGX Spark).

Set SWM_DEVICE=gb10 to run on a single GB10: both models go to cuda:0 (128 GB unified memory) and the target is not
split. Everything else (FP16, eager attention, greedy, arms, prompts) is unchanged, so counts per token are comparable
across hardware (P43). SWM_PROMPT_LIMIT=N keeps only the first N planned prompts (the GB10 calibration pass)."""
import os

PROFILE = os.environ.get("SWM_DEVICE", "t4x2").lower()
if PROFILE not in ("t4x2", "gb10"):
    raise ValueError(f"SWM_DEVICE must be t4x2 or gb10, not {PROFILE!r}")


def single():
    return PROFILE == "gb10"


def gpu_indices():
    return (0,) if single() else (0, 1)


def drafter_device():
    return "cuda:0" if single() else "cuda:1"


def check(torch):
    """Raise unless the visible GPUs match the profile; return their names."""
    n = torch.cuda.device_count()
    names = [torch.cuda.get_device_name(i) for i in range(n)]
    if single():
        if n < 1:
            raise RuntimeError("SWM_DEVICE=gb10 but no CUDA device is visible")
        if "GB10" not in names[0] and os.environ.get("SWM_ALLOW_ANY_GPU") != "1":
            raise RuntimeError(f"SWM_DEVICE=gb10 expects an NVIDIA GB10, found {names[0]!r} "
                               "(set SWM_ALLOW_ANY_GPU=1 to run the single-GPU profile elsewhere)")
        return names[:1]
    if n != 2 or any("T4" not in name for name in names[:2]):
        raise RuntimeError("Select GPU T4 x2")
    return names[:2]


def prompt_limit():
    value = os.environ.get("SWM_PROMPT_LIMIT", "").strip()
    if not value:
        return None
    limit = int(value)
    if limit < 1:
        raise ValueError("SWM_PROMPT_LIMIT must be positive")
    return limit
