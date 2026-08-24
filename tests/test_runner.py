from libreyolo_bench.libreyolo_adapter import UnsupportedCaseError
from libreyolo_bench.runner import _classify_exception, _safe_remove_checkpoints


def test_exception_classification():
    assert _classify_exception(UnsupportedCaseError("no"))[0] == "unsupported"
    assert _classify_exception(RuntimeError("CUDA out of memory"))[0] == "oom"
    assert _classify_exception(ValueError("bad"))[0] == "failed"


def test_checkpoint_cleanup_is_case_scoped(tmp_path):
    case_dir = tmp_path / "case"
    checkpoint = case_dir / "training" / "run" / "weights" / "best.pt"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(b"checkpoint")
    outside = tmp_path / "user.pt"
    outside.write_bytes(b"user")
    assert _safe_remove_checkpoints(case_dir) == 1
    assert not checkpoint.exists()
    assert outside.exists()
