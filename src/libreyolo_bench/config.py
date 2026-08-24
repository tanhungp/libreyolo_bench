"""Workload parsing, validation, and deterministic matrix expansion."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Sequence

import yaml


class ConfigError(ValueError):
    """A workload is invalid."""


_TOP_KEYS = {
    "schema_version",
    "name",
    "execution",
    "models",
    "data",
    "inference",
    "training",
    "artifacts",
}
_EXECUTION_KEYS = {
    "device",
    "platform_label",
    "output_dir",
    "continue_on_error",
    "inference_timeout_seconds",
    "training_timeout_seconds",
}
_MODEL_KEYS = {"id", "checkpoint", "task", "init_kwargs"}
_DATA_KEYS = {"yaml", "inference_source", "split", "allow_download_scripts"}
_INFERENCE_KEYS = {
    "enabled",
    "scopes",
    "batch_sizes",
    "image_sizes",
    "precisions",
    "warmup_iterations",
    "iterations",
    "repeats",
    "predict_kwargs",
}
_TRAINING_KEYS = {"enabled", "batch_sizes", "image_sizes", "repeats", "kwargs"}
_ARTIFACT_KEYS = {"keep_checkpoints", "keep_case_logs"}
_OWNED_INIT = {"model", "model_path", "checkpoint", "task", "device"}
_OWNED_PREDICT = {"source", "batch", "imgsz", "device", "save", "stream"}
_OWNED_TRAIN = {
    "data",
    "batch",
    "imgsz",
    "device",
    "project",
    "name",
    "exist_ok",
    "allow_download_scripts",
}
_DEVICE_RE = re.compile(r"^(auto|cpu|mps|cuda(?::\d+)?)$")


@dataclass(frozen=True)
class Workload:
    path: Path
    resolved: Dict[str, Any]

    @property
    def name(self) -> str:
        return str(self.resolved["name"])


def _mapping(value: Any, path: str) -> Dict[str, Any]:
    if not isinstance(value, dict):
        raise ConfigError(f"{path}: expected a mapping, got {type(value).__name__}")
    return dict(value)


def _unknown(mapping: Mapping[str, Any], allowed: Iterable[str], path: str) -> None:
    bad = sorted(set(mapping) - set(allowed))
    if bad:
        raise ConfigError(f"{path}: unknown key(s): {', '.join(bad)}")


def _required(mapping: Mapping[str, Any], key: str, path: str) -> Any:
    if key not in mapping:
        raise ConfigError(f"{path}.{key}: required field is missing")
    return mapping[key]


def _boolean(value: Any, path: str) -> bool:
    if not isinstance(value, bool):
        raise ConfigError(f"{path}: expected true or false")
    return value


def _positive_int(value: Any, path: str, *, allow_zero: bool = False) -> int:
    minimum = 0 if allow_zero else 1
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        qualifier = "non-negative" if allow_zero else "positive"
        raise ConfigError(f"{path}: expected a {qualifier} integer")
    return value


def _number_or_none(value: Any, path: str) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0:
        raise ConfigError(f"{path}: expected a positive number or null")
    return float(value)


def _string(value: Any, path: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"{path}: expected a non-empty string")
    return value.strip()


def _list(value: Any, path: str) -> List[Any]:
    if not isinstance(value, list) or not value:
        raise ConfigError(f"{path}: expected a non-empty list")
    return list(value)


def _int_list(value: Any, path: str) -> List[int]:
    return [
        _positive_int(item, f"{path}[{index}]") for index, item in enumerate(_list(value, path))
    ]


def _string_list(value: Any, path: str) -> List[str]:
    return [_string(item, f"{path}[{index}]") for index, item in enumerate(_list(value, path))]


def _check_owned(kwargs: Mapping[str, Any], owned: set, path: str) -> None:
    collisions = sorted(set(kwargs) & owned)
    if collisions:
        raise ConfigError(
            f"{path}: benchmark-owned key(s) cannot be overridden: {', '.join(collisions)}"
        )


def _resolve_local_or_name(value: str, base: Path) -> str:
    if value.startswith("libreyolo:"):
        return value
    candidate = Path(value).expanduser()
    if candidate.is_absolute():
        return str(candidate.resolve())
    local = (base / candidate).resolve()
    if local.exists() or len(candidate.parts) > 1:
        return str(local)
    return value


def _resolve_inference_source(value: str, base: Path) -> str:
    if value.startswith("libreyolo:"):
        return value
    candidate = Path(value).expanduser()
    if not candidate.is_absolute():
        candidate = base / candidate
    return str(candidate.resolve())


def load_workload(path: Path) -> Workload:
    path = path.expanduser().resolve()
    if not path.is_file():
        raise ConfigError(f"workload: file does not exist: {path}")
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ConfigError(f"workload: invalid YAML in {path}: {exc}") from exc
    root = _mapping(raw, "workload")
    _unknown(root, _TOP_KEYS, "workload")
    if root.get("schema_version") != 1:
        raise ConfigError("workload.schema_version: expected integer 1")

    name = _string(_required(root, "name", "workload"), "workload.name")
    execution = _mapping(root.get("execution", {}), "workload.execution")
    _unknown(execution, _EXECUTION_KEYS, "workload.execution")
    device = _string(execution.get("device", "auto"), "workload.execution.device").lower()
    if not _DEVICE_RE.match(device):
        raise ConfigError("workload.execution.device: expected auto, cpu, mps, cuda, or cuda:N")
    output_dir = _string(execution.get("output_dir", "results"), "workload.execution.output_dir")
    execution_resolved = {
        "device": device,
        "platform_label": _string(
            execution.get("platform_label", "unspecified"),
            "workload.execution.platform_label",
        ),
        "output_dir": str(Path(output_dir).expanduser().resolve()),
        "continue_on_error": _boolean(
            execution.get("continue_on_error", True),
            "workload.execution.continue_on_error",
        ),
        "inference_timeout_seconds": _number_or_none(
            execution.get("inference_timeout_seconds", 900),
            "workload.execution.inference_timeout_seconds",
        ),
        "training_timeout_seconds": _number_or_none(
            execution.get("training_timeout_seconds"),
            "workload.execution.training_timeout_seconds",
        ),
    }

    models_raw = _list(_required(root, "models", "workload"), "workload.models")
    models: List[Dict[str, Any]] = []
    ids = set()
    for index, model_value in enumerate(models_raw):
        model_path = f"workload.models[{index}]"
        model = _mapping(model_value, model_path)
        _unknown(model, _MODEL_KEYS, model_path)
        model_id = _string(_required(model, "id", model_path), f"{model_path}.id")
        if model_id in ids:
            raise ConfigError(f"{model_path}.id: duplicate model id {model_id!r}")
        ids.add(model_id)
        init_kwargs = _mapping(model.get("init_kwargs", {}), f"{model_path}.init_kwargs")
        _check_owned(init_kwargs, _OWNED_INIT, f"{model_path}.init_kwargs")
        models.append(
            {
                "id": model_id,
                "checkpoint": _resolve_local_or_name(
                    _string(
                        _required(model, "checkpoint", model_path),
                        f"{model_path}.checkpoint",
                    ),
                    path.parent,
                ),
                "task": _string(model.get("task", "detect"), f"{model_path}.task"),
                "init_kwargs": init_kwargs,
            }
        )

    data = _mapping(_required(root, "data", "workload"), "workload.data")
    _unknown(data, _DATA_KEYS, "workload.data")
    data_yaml = _resolve_local_or_name(
        _string(_required(data, "yaml", "workload.data"), "workload.data.yaml"),
        path.parent,
    )
    source = _resolve_inference_source(
        _string(
            _required(data, "inference_source", "workload.data"),
            "workload.data.inference_source",
        ),
        path.parent,
    )
    data_resolved = {
        "yaml": data_yaml,
        "inference_source": source,
        "split": _string(data.get("split", "val"), "workload.data.split"),
        "allow_download_scripts": _boolean(
            data.get("allow_download_scripts", False),
            "workload.data.allow_download_scripts",
        ),
    }

    inference = _mapping(root.get("inference", {}), "workload.inference")
    _unknown(inference, _INFERENCE_KEYS, "workload.inference")
    inference_enabled = _boolean(inference.get("enabled", True), "workload.inference.enabled")
    predict_kwargs = _mapping(
        inference.get("predict_kwargs", {}), "workload.inference.predict_kwargs"
    )
    _check_owned(predict_kwargs, _OWNED_PREDICT, "workload.inference.predict_kwargs")
    scopes = _string_list(inference.get("scopes", ["pipeline"]), "workload.inference.scopes")
    invalid_scopes = sorted(set(scopes) - {"pipeline", "file_e2e"})
    if invalid_scopes:
        raise ConfigError(
            "workload.inference.scopes: unsupported value(s): " + ", ".join(invalid_scopes)
        )
    precisions = [
        item.lower()
        for item in _string_list(
            inference.get("precisions", ["fp32"]), "workload.inference.precisions"
        )
    ]
    invalid_precisions = sorted(set(precisions) - {"fp32", "fp16", "bf16"})
    if invalid_precisions:
        raise ConfigError(
            "workload.inference.precisions: unsupported value(s): " + ", ".join(invalid_precisions)
        )
    inference_resolved = {
        "enabled": inference_enabled,
        "scopes": scopes,
        "batch_sizes": _int_list(
            inference.get("batch_sizes", [1]), "workload.inference.batch_sizes"
        ),
        "image_sizes": _int_list(
            inference.get("image_sizes", [640]), "workload.inference.image_sizes"
        ),
        "precisions": precisions,
        "warmup_iterations": _positive_int(
            inference.get("warmup_iterations", 10),
            "workload.inference.warmup_iterations",
            allow_zero=True,
        ),
        "iterations": _positive_int(
            inference.get("iterations", 50), "workload.inference.iterations"
        ),
        "repeats": _positive_int(inference.get("repeats", 3), "workload.inference.repeats"),
        "predict_kwargs": predict_kwargs,
    }

    training = _mapping(root.get("training", {}), "workload.training")
    _unknown(training, _TRAINING_KEYS, "workload.training")
    training_enabled = _boolean(training.get("enabled", False), "workload.training.enabled")
    train_kwargs = _mapping(training.get("kwargs", {}), "workload.training.kwargs")
    _check_owned(train_kwargs, _OWNED_TRAIN, "workload.training.kwargs")
    if training_enabled and "epochs" not in train_kwargs:
        raise ConfigError("workload.training.kwargs.epochs: required when training is enabled")
    if "epochs" in train_kwargs:
        _positive_int(train_kwargs["epochs"], "workload.training.kwargs.epochs")
    training_resolved = {
        "enabled": training_enabled,
        "batch_sizes": _int_list(training.get("batch_sizes", [4]), "workload.training.batch_sizes"),
        "image_sizes": _int_list(
            training.get("image_sizes", [640]), "workload.training.image_sizes"
        ),
        "repeats": _positive_int(training.get("repeats", 1), "workload.training.repeats"),
        "kwargs": train_kwargs,
    }

    artifacts = _mapping(root.get("artifacts", {}), "workload.artifacts")
    _unknown(artifacts, _ARTIFACT_KEYS, "workload.artifacts")
    artifacts_resolved = {
        "keep_checkpoints": _boolean(
            artifacts.get("keep_checkpoints", False),
            "workload.artifacts.keep_checkpoints",
        ),
        "keep_case_logs": _boolean(
            artifacts.get("keep_case_logs", True), "workload.artifacts.keep_case_logs"
        ),
    }

    if not inference_enabled and not training_enabled:
        raise ConfigError("workload: at least one of inference or training must be enabled")

    return Workload(
        path=path,
        resolved={
            "schema_version": 1,
            "name": name,
            "execution": execution_resolved,
            "models": models,
            "data": data_resolved,
            "inference": inference_resolved,
            "training": training_resolved,
            "artifacts": artifacts_resolved,
            "workload_path": str(path),
        },
    )


def canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def case_id(case: Mapping[str, Any]) -> str:
    return hashlib.sha256(canonical_json(case).encode("utf-8")).hexdigest()[:8]


def expand_cases(
    workload: Workload,
    *,
    only: str | None = None,
    model_ids: Sequence[str] | None = None,
) -> List[Dict[str, Any]]:
    if only not in {None, "inference", "training"}:
        raise ConfigError("only: expected inference or training")
    selected = set(model_ids or [])
    known = {model["id"] for model in workload.resolved["models"]}
    unknown = sorted(selected - known)
    if unknown:
        raise ConfigError("model filter: unknown id(s): " + ", ".join(unknown))

    root = workload.resolved
    cases: List[Dict[str, Any]] = []
    models = [model for model in root["models"] if not selected or model["id"] in selected]
    if root["inference"]["enabled"] and only in {None, "inference"}:
        cfg = root["inference"]
        for model in models:
            for scope in cfg["scopes"]:
                for image_size in cfg["image_sizes"]:
                    for batch_size in cfg["batch_sizes"]:
                        for precision in cfg["precisions"]:
                            for repeat in range(cfg["repeats"]):
                                case = {
                                    "schema_version": 1,
                                    "workload_name": root["name"],
                                    "workload": "inference",
                                    "model": model,
                                    "data": root["data"],
                                    "execution": root["execution"],
                                    "artifacts": root["artifacts"],
                                    "scope": scope,
                                    "image_size": image_size,
                                    "batch_size": batch_size,
                                    "precision": precision,
                                    "warmup_iterations": cfg["warmup_iterations"],
                                    "iterations": cfg["iterations"],
                                    "predict_kwargs": cfg["predict_kwargs"],
                                    "repeat": repeat,
                                }
                                case["case_id"] = case_id(case)
                                cases.append(case)
    if root["training"]["enabled"] and only in {None, "training"}:
        cfg = root["training"]
        for model in models:
            for image_size in cfg["image_sizes"]:
                for batch_size in cfg["batch_sizes"]:
                    for repeat in range(cfg["repeats"]):
                        case = {
                            "schema_version": 1,
                            "workload_name": root["name"],
                            "workload": "training",
                            "model": model,
                            "data": root["data"],
                            "execution": root["execution"],
                            "artifacts": root["artifacts"],
                            "image_size": image_size,
                            "batch_size": batch_size,
                            "training_kwargs": cfg["kwargs"],
                            "repeat": repeat,
                        }
                        case["case_id"] = case_id(case)
                        cases.append(case)
    if not cases:
        raise ConfigError("filters selected no benchmark cases")
    return cases


def case_slug(case: Mapping[str, Any]) -> str:
    parts = [
        str(case["case_id"]),
        str(case["model"]["id"]),
        str(case["workload"]),
        f"b{case['batch_size']}",
    ]
    if case["workload"] == "inference":
        parts.append(str(case["precision"]))
    parts.append(f"r{case['repeat']}")
    return "-".join(re.sub(r"[^A-Za-z0-9_.-]+", "-", part) for part in parts)
