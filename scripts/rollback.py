#!/usr/bin/env python3
"""Remove only state created by scripts/run_transient.py."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Sequence

MARKER = "libreyolo-bench-transient-v1"


def validate_target(repo: Path, root: Path) -> dict:
    if root.is_symlink():
        raise RuntimeError(f"refusing a symlinked transient root: {root}")
    manifest = root / "state.json"
    if not manifest.is_file():
        raise RuntimeError(f"rollback manifest is missing: {manifest}")
    state = json.loads(manifest.read_text(encoding="utf-8"))
    resolved_repo = repo.resolve()
    resolved_root = root.resolve()
    if state.get("marker") != MARKER or state.get("schema_version") != 1:
        raise RuntimeError("rollback manifest marker/schema is invalid")
    nonce = state.get("nonce")
    if not isinstance(nonce, str) or len(nonce) != 32:
        raise RuntimeError("rollback manifest nonce is invalid")
    try:
        int(nonce, 16)
    except ValueError as exc:
        raise RuntimeError("rollback manifest nonce is invalid") from exc
    if Path(str(state.get("repository"))).resolve() != resolved_repo:
        raise RuntimeError("rollback manifest belongs to a different repository")
    if Path(str(state.get("transient_root"))).resolve() != resolved_root:
        raise RuntimeError("rollback manifest names a different transient root")
    if resolved_root != resolved_repo / ".lybench-transient":
        raise RuntimeError("rollback target is not the repository's .lybench-transient directory")
    if resolved_root in {resolved_repo, Path.home().resolve(), Path("/").resolve()}:
        raise RuntimeError("rollback target is too broad")
    return state


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    repo = Path(__file__).resolve().parents[1]
    root = repo / ".lybench-transient"
    try:
        state = validate_target(repo, root)
    except (OSError, ValueError, json.JSONDecodeError, RuntimeError) as exc:
        print(f"rollback refused: {exc}", file=sys.stderr)
        return 1
    print(f"Validated transient run {state.get('nonce')} at {root}")
    print("This removes its isolated venv, uv/cache data, weights, datasets, logs, and results.")
    if args.dry_run:
        print("Dry run: nothing removed.")
        return 0
    shutil.rmtree(root)
    print(f"Removed {root}. This benchmark-owned transient state is not recoverable.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
