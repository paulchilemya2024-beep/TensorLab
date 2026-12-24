import csv
import io
import os
import platform
import shutil
import subprocess
import sys

GPU_FIELDS = ("index", "name", "utilization.gpu", "memory.used", "memory.total", "temperature.gpu")

def _number(raw):
    try:
        return float(raw)
    except (ValueError, TypeError):
        return None

def parse_gpu_rows(raw):
    gpus = []
    for row in csv.reader(io.StringIO(raw), skipinitialspace=True):
        if len(row) != len(GPU_FIELDS):
            continue
        index, name, util, used, total, temp = (v.strip() for v in row)
        if not index.isdigit():
            continue
        gpus.append({"index": int(index), "name": name, "utilization_pct": _number(util),
                     "memory_used_mib": _number(used), "memory_total_mib": _number(total),
                     "temperature_c": _number(temp)})
    return gpus

def gpu_snapshot():
    if not shutil.which("nvidia-smi"):
        return []
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=" + ",".join(GPU_FIELDS), "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5, check=True,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        return parse_gpu_rows(result.stdout)
    except (OSError, subprocess.SubprocessError):
        return []

def gpu_driver_versions():
    if not shutil.which("nvidia-smi"):
        return []
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=5, check=True,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        return [line.strip() for line in result.stdout.splitlines() if line.strip()]
    except (OSError, subprocess.SubprocessError):
        return []


def inspect_hardware():
    try:
        import psutil
        ram = psutil.virtual_memory().total
    except ImportError:
        ram = None
    try:
        import torch
        torch_info = {"version": torch.__version__, "cuda_build": torch.version.cuda,
                      "cuda_available": torch.cuda.is_available()}
    except ImportError:
        torch_info = {"installed": False}
    return {"os": platform.platform(), "python": sys.version.split()[0],
            "cpu": platform.processor(), "logical_cpus": os.cpu_count(),
            "ram_bytes": ram, "gpus": gpu_snapshot(), "gpu_driver_versions": gpu_driver_versions(), "torch": torch_info}

