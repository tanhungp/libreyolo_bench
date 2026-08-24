#!/usr/bin/env python3
"""Read-only pre-install compatibility check for native benchmark execution."""

from __future__ import annotations

import argparse
import json
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence


def _command_version(command: Sequence[str]) -> str | None:
    try:
        completed = subprocess.run(command, text=True, capture_output=True, timeout=10, check=False)
    except (OSError, subprocess.TimeoutExpired):
        return None
    output = completed.stdout.strip() or completed.stderr.strip()
    return output.splitlines()[0] if completed.returncode == 0 and output else None


def inspect(device: str, minimum_free_gib: float) -> Dict[str, Any]:
    repo = Path(__file__).resolve().parents[1]
    free_bytes = shutil.disk_usage(repo).free
    python_ok = sys.version_info >= (3, 10)
    uv = shutil.which("uv")
    nvidia_smi = shutil.which("nvidia-smi")
    checks: List[Dict[str, Any]] = [
        {
            "name": "python_3_10_or_newer",
            "ok": python_ok,
            "detail": platform.python_version(),
        },
        {
            "name": "uv_available",
            "ok": uv is not None,
            "detail": _command_version([uv, "--version"]) if uv else "not found",
        },
        {
            "name": "disk_space",
            "ok": free_bytes >= minimum_free_gib * 1024**3,
            "detail": f"{free_bytes / 1024**3:.1f} GiB free",
        },
    ]
    gpu_detail = None
    if nvidia_smi:
        gpu_detail = _command_version(
            [nvidia_smi, "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"]
        )
    if device == "cuda":
        checks.append(
            {
                "name": "nvidia_gpu_visible",
                "ok": gpu_detail is not None,
                "detail": gpu_detail or "nvidia-smi unavailable or failed",
            }
        )
    return {
        "schema_version": 1,
        "read_only": True,
        "compatible": all(check["ok"] for check in checks),
        "requested_device": device,
        "platform": {
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
        },
        "checks": checks,
        "docker": _command_version(["docker", "--version"]) if shutil.which("docker") else None,
        "nvidia_smi": gpu_detail,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--minimum-free-gib", type=float, default=10.0)
    parser.add_argument("--json", action="store_true", dest="as_json")
    args = parser.parse_args(argv)
    report = inspect(args.device, args.minimum_free_gib)
    if args.as_json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        print("This check is read-only; it did not install or change anything.")
        for check in report["checks"]:
            print(f"[{'OK' if check['ok'] else 'FAIL'}] {check['name']}: {check['detail']}")
        print(f"Compatible: {'yes' if report['compatible'] else 'no'}")
    return 0 if report["compatible"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
