from types import SimpleNamespace

from libreyolo_bench import environment


def test_nvidia_smi_snapshot_parses_explicit_fields(monkeypatch):
    monkeypatch.setattr(environment.shutil, "which", lambda _: "/usr/bin/nvidia-smi")
    values = [
        "0",
        "GPU-uuid",
        "NVIDIA T4",
        "580.1",
        "15360",
        "1200",
        "52",
        "80",
        "55.5",
        "70",
        "P0",
        "1590",
        "5001",
    ]
    monkeypatch.setattr(
        environment.subprocess,
        "run",
        lambda *args, **kwargs: SimpleNamespace(
            returncode=0, stdout=", ".join(values) + "\n", stderr=""
        ),
    )
    snapshot = environment.nvidia_smi_snapshot()
    assert snapshot["available"] is True
    assert snapshot["gpus"][0]["name"] == "NVIDIA T4"
    assert snapshot["gpus"][0]["memory.total"] == "15360"


def test_environment_capture_does_not_dump_arbitrary_secrets(monkeypatch):
    monkeypatch.setenv("SOME_SECRET_TOKEN", "do-not-record")
    monkeypatch.setenv("OMP_NUM_THREADS", "4")
    captured = environment.capture_environment(include_torch=False)
    assert captured["environment"] == {"OMP_NUM_THREADS": "4"}
