"""Best-effort, credential-safe environment inventory."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import platform
import shutil
import socket
import subprocess
import sys
from typing import Any, Dict, List

import psutil

_SAFE_ENVIRONMENT_KEYS = (
    "CUDA_VISIBLE_DEVICES",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "LIBREYOLO_DATASETS_DIR",
    "LIBREYOLO_WEIGHTS_DIR",
    "LYBENCH_CONTAINER_IMAGE",
)
_NVIDIA_FIELDS = (
    "index",
    "uuid",
    "name",
    "driver_version",
    "memory.total",
    "memory.used",
    "temperature.gpu",
    "utilization.gpu",
    "power.draw",
    "power.limit",
    "pstate",
    "clocks.current.sm",
    "clocks.current.memory",
)


def _package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _cpu_model() -> str | None:
    value = platform.processor().strip()
    if value:
        return value
    if sys.platform.startswith("linux"):
        try:
            for line in open("/proc/cpuinfo", encoding="utf-8"):
                if line.lower().startswith("model name"):
                    return line.split(":", 1)[1].strip()
        except OSError:
            pass
    return None


def nvidia_smi_snapshot() -> Dict[str, Any]:
    executable = shutil.which("nvidia-smi")
    if executable is None:
        return {"available": False, "gpus": [], "warning": "nvidia-smi not found"}
    command = [
        executable,
        f"--query-gpu={','.join(_NVIDIA_FIELDS)}",
        "--format=csv,noheader,nounits",
    ]
    try:
        completed = subprocess.run(command, text=True, capture_output=True, timeout=10, check=False)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"available": False, "gpus": [], "warning": str(exc)}
    if completed.returncode != 0:
        return {
            "available": False,
            "gpus": [],
            "warning": completed.stderr.strip() or f"nvidia-smi exited {completed.returncode}",
        }
    gpus = []
    for line in completed.stdout.splitlines():
        values = [item.strip() for item in line.split(",")]
        if len(values) != len(_NVIDIA_FIELDS):
            return {"available": False, "gpus": [], "warning": "unexpected nvidia-smi output"}
        gpus.append(dict(zip(_NVIDIA_FIELDS, values, strict=True)))
    return {"available": True, "gpus": gpus, "warning": None}


def capture_environment(*, include_torch: bool = True) -> Dict[str, Any]:
    memory = psutil.virtual_memory()
    warnings: List[str] = []
    result: Dict[str, Any] = {
        "python": {
            "version": platform.python_version(),
            "implementation": platform.python_implementation(),
            "executable": sys.executable,
        },
        "platform": {
            "system": platform.system(),
            "release": platform.release(),
            "version": platform.version(),
            "machine": platform.machine(),
            "hostname": socket.gethostname(),
            "cpu_model": _cpu_model(),
            "cpu_physical_count": psutil.cpu_count(logical=False),
            "cpu_logical_count": psutil.cpu_count(logical=True),
            "memory_total_bytes": int(memory.total),
            "memory_available_bytes": int(memory.available),
        },
        "packages": {
            "libreyolo": _package_version("libreyolo"),
            "libreyolo-bench": _package_version("libreyolo-bench"),
            "torch": _package_version("torch"),
            "torchvision": _package_version("torchvision"),
        },
        "environment": {
            key: os.environ[key] for key in _SAFE_ENVIRONMENT_KEYS if key in os.environ
        },
        "nvidia_smi": nvidia_smi_snapshot(),
        "torch": None,
        "warnings": warnings,
    }
    if include_torch:
        try:
            import torch

            cuda_available = bool(torch.cuda.is_available())
            devices = []
            if cuda_available:
                for index in range(torch.cuda.device_count()):
                    properties = torch.cuda.get_device_properties(index)
                    devices.append(
                        {
                            "index": index,
                            "name": properties.name,
                            "compute_capability": [properties.major, properties.minor],
                            "total_memory_bytes": int(properties.total_memory),
                        }
                    )
            result["torch"] = {
                "version": torch.__version__,
                "cuda_available": cuda_available,
                "mps_available": bool(
                    hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
                ),
                "cuda_runtime": torch.version.cuda,
                "cudnn_version": torch.backends.cudnn.version(),
                "cuda_device_count": torch.cuda.device_count() if cuda_available else 0,
                "cuda_devices": devices,
                "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
                "deterministic_algorithms": bool(torch.are_deterministic_algorithms_enabled()),
            }
        except Exception as exc:  # environment capture must not mask benchmark work
            warnings.append(f"PyTorch environment inspection failed: {exc}")
    return result


def capture_environment_subprocess() -> Dict[str, Any]:
    command = [sys.executable, "-m", "libreyolo_bench.environment", "--json"]
    completed = subprocess.run(command, text=True, capture_output=True, check=False)
    if completed.returncode != 0:
        return {
            "warnings": [completed.stderr.strip() or "environment helper failed"],
            "nvidia_smi": nvidia_smi_snapshot(),
        }
    try:
        return json.loads(completed.stdout)
    except json.JSONDecodeError as exc:
        return {"warnings": [f"environment helper returned invalid JSON: {exc}"]}


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    value = capture_environment()
    if args.json:
        print(json.dumps(value, sort_keys=True))
    else:
        print(json.dumps(value, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
