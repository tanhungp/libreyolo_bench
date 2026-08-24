from pathlib import Path

import pytest
import yaml

from libreyolo_bench.config import ConfigError, case_id, expand_cases, load_workload
from libreyolo_bench.libreyolo_adapter import source_identity
from libreyolo_bench.runner import prepare_workload

ROOT = Path(__file__).resolve().parents[1]


def test_smoke_expands_deterministically():
    workload = load_workload(ROOT / "configs/smoke.yaml")
    first = expand_cases(workload)
    second = expand_cases(workload)
    assert first == second
    assert len(first) == 1
    assert first[0]["workload"] == "inference"
    assert first[0]["batch_size"] == 1
    assert first[0]["precision"] == "fp32"
    assert first[0]["case_id"] == case_id({k: v for k, v in first[0].items() if k != "case_id"})


def test_standard_matrix_count():
    workload = load_workload(ROOT / "configs/standard.yaml")
    cases = expand_cases(workload)
    # 2 models * 1 scope * 1 size * 2 batches * 2 precisions * 3 repeats + 2 training
    assert len(cases) == 26


@pytest.mark.parametrize(
    "config_name,device,platform_label",
    [
        ("apple-m2-model-suite.yaml", "mps", "apple-m2"),
        ("dgx-spark-model-suite.yaml", "cuda:0", "dgx-spark"),
        ("nvidia-t4-model-suite.yaml", "cuda:0", "nvidia-t4"),
    ],
)
def test_hardware_model_suite_matrix(config_name, device, platform_label):
    workload = load_workload(ROOT / "configs" / config_name)
    cases = expand_cases(workload)
    model_ids = {case["model"]["id"] for case in cases}

    assert workload.resolved["execution"]["device"] == device
    assert workload.resolved["execution"]["platform_label"] == platform_label
    assert model_ids == {
        "yolo9t",
        "yolo9c",
        "yolox-s",
        "rtdetr-r18",
        "dfine-n",
        "deimv2-pico",
    }
    # 6 models * 2 batches * 2 precisions * 3 repeats + 6 training cases.
    assert len(cases) == 78


def test_relative_inference_source_resolves_against_workload(tmp_path):
    image = tmp_path / "image.jpg"
    image.write_bytes(b"not decoded during validation")
    config = {
        "schema_version": 1,
        "name": "relative",
        "models": [{"id": "m", "checkpoint": "model.pt"}],
        "data": {"yaml": "coco8.yaml", "inference_source": "image.jpg"},
        "inference": {"iterations": 1, "warmup_iterations": 0},
        "training": {"enabled": False},
    }
    path = tmp_path / "workload.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    workload = load_workload(path)
    assert workload.resolved["data"]["inference_source"] == str(image.resolve())


@pytest.mark.parametrize("section,key", [("predict_kwargs", "batch"), ("predict_kwargs", "save")])
def test_inference_owned_keys_are_rejected(tmp_path, section, key):
    config = {
        "schema_version": 1,
        "name": "bad",
        "models": [{"id": "m", "checkpoint": "model.pt"}],
        "data": {"yaml": "coco8.yaml", "inference_source": "libreyolo:sample"},
        "inference": {section: {key: 99}},
    }
    path = tmp_path / "bad.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    with pytest.raises(ConfigError, match="benchmark-owned"):
        load_workload(path)


def test_unknown_model_filter_is_rejected():
    workload = load_workload(ROOT / "configs/smoke.yaml")
    with pytest.raises(ConfigError, match="unknown id"):
        expand_cases(workload, model_ids=["missing"])


def test_prepare_unknown_model_filter_is_rejected_before_loading():
    workload = load_workload(ROOT / "configs/smoke.yaml")
    with pytest.raises(ConfigError, match="unknown id"):
        prepare_workload(workload, model_ids=["missing"])


def test_source_identity_is_independent_of_machine_path(tmp_path):
    first = tmp_path / "machine-a" / "image.jpg"
    second = tmp_path / "machine-b" / "image.jpg"
    first.parent.mkdir()
    second.parent.mkdir()
    first.write_bytes(b"same image bytes")
    second.write_bytes(b"same image bytes")
    assert source_identity([first])["source_sha256"] == source_identity([second])["source_sha256"]
