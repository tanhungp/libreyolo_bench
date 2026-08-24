import json

import pytest

from scripts.rollback import MARKER, validate_target


def test_rollback_target_requires_exact_manifest(tmp_path):
    repo = tmp_path / "repo"
    root = repo / ".lybench-transient"
    root.mkdir(parents=True)
    state = {
        "schema_version": 1,
        "marker": MARKER,
        "repository": str(repo),
        "transient_root": str(root),
        "nonce": "0123456789abcdef0123456789abcdef",
    }
    (root / "state.json").write_text(json.dumps(state), encoding="utf-8")
    assert validate_target(repo, root)["nonce"] == "0123456789abcdef0123456789abcdef"


def test_rollback_target_rejects_wrong_repository(tmp_path):
    repo = tmp_path / "repo"
    root = repo / ".lybench-transient"
    root.mkdir(parents=True)
    state = {
        "schema_version": 1,
        "marker": MARKER,
        "repository": str(tmp_path / "elsewhere"),
        "transient_root": str(root),
        "nonce": "0123456789abcdef0123456789abcdef",
    }
    (root / "state.json").write_text(json.dumps(state), encoding="utf-8")
    with pytest.raises(RuntimeError, match="different repository"):
        validate_target(repo, root)
