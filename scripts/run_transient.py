#!/usr/bin/env python3
"""Run a benchmark with all benchmark-owned state isolated for later rollback."""

from __future__ import annotations

import argparse
import json
import os
import secrets
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Sequence

MARKER = "libreyolo-bench-transient-v1"


def _write_state(path: Path, state: Dict[str, Any]) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(state, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("lybench_args", nargs=argparse.REMAINDER, help="arguments after --")
    args = parser.parse_args(argv)
    repo = Path(__file__).resolve().parents[1]
    config = args.config.expanduser().resolve()
    if not config.is_file():
        parser.error(f"config does not exist: {config}")
    uv = shutil.which("uv")
    if uv is None:
        parser.error("uv is required; run scripts/check_environment.py first")
    root = repo / ".lybench-transient"
    if root.exists():
        parser.error(
            f"{root} already exists; inspect it and run scripts/rollback.py "
            "before another transient run"
        )
    root.mkdir()
    work = root / "work"
    work.mkdir()
    state_path = root / "state.json"
    state: Dict[str, Any] = {
        "schema_version": 1,
        "marker": MARKER,
        "nonce": secrets.token_hex(16),
        "repository": str(repo),
        "transient_root": str(root),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "config": str(config),
        "status": "setting_up",
        "commands": [],
    }
    _write_state(state_path, state)
    environment = os.environ.copy()
    environment.update(
        {
            "UV_PROJECT_ENVIRONMENT": str(root / "venv"),
            "UV_CACHE_DIR": str(root / "uv-cache"),
            "UV_PYTHON_INSTALL_DIR": str(root / "python"),
            "LIBREYOLO_DATASETS_DIR": str(root / "datasets"),
            "HF_HOME": str(root / "huggingface"),
            "TORCH_HOME": str(root / "torch-cache"),
            "XDG_CACHE_HOME": str(root / "xdg-cache"),
        }
    )
    sync_command = [uv, "sync", "--project", str(repo), "--frozen"]
    state["commands"].append(sync_command)
    _write_state(state_path, state)
    sync = subprocess.run(sync_command, cwd=work, env=environment, check=False)
    if sync.returncode != 0:
        state["status"] = "setup_failed"
        state["returncode"] = sync.returncode
        _write_state(state_path, state)
        print(f"Setup failed. Roll back with: {sys.executable} {repo / 'scripts/rollback.py'}")
        return sync.returncode
    extra_args = list(args.lybench_args)
    if extra_args[:1] == ["--"]:
        extra_args = extra_args[1:]
    run_command = [
        uv,
        "run",
        "--project",
        str(repo),
        "--no-sync",
        "lybench",
        "run",
        str(config),
        *extra_args,
    ]
    state["status"] = "running"
    state["commands"].append(run_command)
    _write_state(state_path, state)
    completed = subprocess.run(run_command, cwd=work, env=environment, check=False)
    state["status"] = "completed" if completed.returncode == 0 else "benchmark_failed"
    state["returncode"] = completed.returncode
    state["finished_at"] = datetime.now(timezone.utc).isoformat()
    state["results_root"] = str(work / "results")
    _write_state(state_path, state)
    print(f"Transient state: {root}")
    print(f"Rollback when finished: {sys.executable} {repo / 'scripts/rollback.py'}")
    return completed.returncode


if __name__ == "__main__":
    raise SystemExit(main())
