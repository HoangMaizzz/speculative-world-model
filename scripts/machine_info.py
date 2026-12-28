"""GPU, driver and CPU of this machine, for the manifest of a timed run."""
import os
from pathlib import Path
import platform
import subprocess
import sys


def machine():
    """What the timing depends on besides the code"""
    def first(command):
        try:
            return subprocess.run(command, capture_output=True, text=True, timeout=20).stdout.strip().splitlines()[0]
        except (OSError, IndexError, subprocess.SubprocessError):
            return None
    try:
        cpu = sorted({x.split(":", 1)[1].strip() for x in Path("/proc/cpuinfo").read_text().splitlines() if x.startswith(("model name", "CPU part"))})
    except OSError:
        cpu = []
    return dict(gpu=first(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"]), driver=first(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"]),
                cpu=cpu, cores=os.cpu_count(), machine=platform.machine(), system=platform.release(), python=sys.version.split()[0])
