from pathlib import Path

from libreyolo_bench.cli import main

ROOT = Path(__file__).resolve().parents[1]


def test_cli_plan_smoke(capsys):
    status = main(["plan", str(ROOT / "configs/smoke.yaml")])
    output = capsys.readouterr().out
    assert status == 0
    assert "Cases: 1" in output
    assert "yolo9t-inference-b1-fp32-r0" in output


def test_cli_doctor_rejects_unknown_device(capsys):
    status = main(["doctor", "--device", "quantum"])
    assert status == 2
    assert "doctor.device" in capsys.readouterr().err
