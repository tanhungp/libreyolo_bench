"""The single version-sensitive boundary around LibreYOLO."""

from __future__ import annotations

import hashlib
import importlib.resources
import math
import os
import random
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple

import numpy as np
import yaml
from PIL import Image


class UnsupportedCaseError(RuntimeError):
    """The installed model/version explicitly cannot execute a requested case."""


_IMAGE_EXTENSIONS = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def load_model(model_config: Mapping[str, Any], device: str) -> Any:
    from libreyolo import LibreYOLO

    return LibreYOLO(
        model_config["checkpoint"],
        task=model_config["task"],
        device=device,
        **dict(model_config.get("init_kwargs") or {}),
    )


def model_device(model: Any) -> str:
    return str(getattr(model, "device", "cpu"))


def _first_floating_dtype(model: Any) -> str | None:
    try:
        for parameter in model.model.parameters():
            if parameter.is_floating_point():
                return str(parameter.dtype).replace("torch.", "")
    except (AttributeError, TypeError):
        return None
    return None


def apply_inference_precision(model: Any, precision: str) -> str:
    if precision == "fp32":
        dtype = _first_floating_dtype(model)
        if dtype not in {None, "float32"}:
            raise UnsupportedCaseError(
                f"requested fp32 but loaded model's first floating parameter is {dtype}"
            )
        return "fp32"
    recipe = {"fp16": "fp16", "bf16": "bf16"}.get(precision)
    if recipe is None:
        raise UnsupportedCaseError(f"unknown inference precision: {precision}")
    quantize = getattr(model, "quantize", None)
    if not callable(quantize):
        raise UnsupportedCaseError(
            f"installed LibreYOLO does not expose public precision casting for {precision}"
        )
    try:
        quantize(recipe=recipe, calib=None, verbose=False)
    except (NotImplementedError, ValueError, TypeError, RuntimeError) as exc:
        raise UnsupportedCaseError(str(exc)) from exc
    expected = "float16" if precision == "fp16" else "bfloat16"
    effective = _first_floating_dtype(model)
    if effective is not None and effective != expected:
        raise UnsupportedCaseError(
            f"requested {precision}, but effective parameter dtype is {effective}"
        )
    return precision


def model_metadata(model: Any, requested_checkpoint: str) -> Dict[str, Any]:
    info: Dict[str, Any] = {}
    model_info = getattr(model, "info", None)
    if callable(model_info):
        try:
            value = model_info(detailed=False, verbose=False)
            if isinstance(value, dict):
                info = value
        except (TypeError, RuntimeError):
            pass
    resolved_path = getattr(model, "model_path", None)
    path = Path(str(resolved_path)).expanduser() if resolved_path else None
    digest = hash_file(path) if path is not None and path.is_file() else None
    return {
        "requested_checkpoint": requested_checkpoint,
        "resolved_checkpoint": str(path.resolve()) if path is not None and path.exists() else None,
        "checkpoint_sha256": digest,
        "family": getattr(model, "family", info.get("family")),
        "size": getattr(model, "size", info.get("size")),
        "task": getattr(model, "task", info.get("task")),
        "input_size": getattr(model, "input_size", info.get("input_size")),
        "parameter_count": info.get("parameters") or info.get("parameter_count"),
        "trainable_parameter_count": info.get("trainable_parameters"),
    }


def hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def resolve_inference_paths(source: str) -> List[Path]:
    if source.lower() in {"libreyolo:sample", "libreyolo:sample_image"}:
        from libreyolo import SAMPLE_IMAGE

        sample = Path(str(SAMPLE_IMAGE)).expanduser().resolve()
        if not sample.is_file():
            raise FileNotFoundError(f"LibreYOLO SAMPLE_IMAGE is not a local file: {SAMPLE_IMAGE}")
        return [sample]
    path = Path(source).expanduser().resolve()
    if path.is_dir():
        paths = sorted(
            candidate
            for candidate in path.rglob("*")
            if candidate.is_file() and candidate.suffix.lower() in _IMAGE_EXTENSIONS
        )
    elif path.is_file() and path.suffix.lower() in _IMAGE_EXTENSIONS:
        paths = [path]
    elif path.is_file():
        paths = []
        for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            entry = line.strip()
            if not entry or entry.startswith("#"):
                continue
            candidate = Path(entry).expanduser()
            if not candidate.is_absolute():
                candidate = path.parent / candidate
            candidate = candidate.resolve()
            if not candidate.is_file():
                raise FileNotFoundError(
                    f"{path}:{line_number}: image path does not exist: {candidate}"
                )
            paths.append(candidate)
    else:
        raise FileNotFoundError(f"inference source does not exist: {path}")
    if not paths:
        raise ValueError(f"inference source contains no supported images: {path}")
    return paths


def source_identity(paths: Sequence[Path]) -> Dict[str, Any]:
    digest = hashlib.sha256()
    records = []
    for path in paths:
        file_digest = hash_file(path)
        record = {"path": str(path), "size_bytes": path.stat().st_size, "sha256": file_digest}
        records.append(record)
        digest.update(file_digest.encode("ascii"))
        digest.update(b"\n")
    return {"sample_count": len(paths), "source_sha256": digest.hexdigest(), "files": records}


def build_request_sources(paths: Sequence[Path], batch_size: int, scope: str) -> List[Any]:
    selected = [paths[index % len(paths)] for index in range(batch_size)]
    if scope == "file_e2e":
        return [str(path) for path in selected]
    if scope != "pipeline":
        raise ValueError(f"unknown inference scope: {scope}")
    images = []
    for path in selected:
        with Image.open(path) as image:
            images.append(image.convert("RGB").copy())
    return images


def predict(
    model: Any,
    sources: Sequence[Any],
    *,
    batch_size: int,
    image_size: int,
    predict_kwargs: Mapping[str, Any],
) -> Any:
    try:
        return model.predict(
            list(sources),
            batch=batch_size,
            imgsz=image_size,
            save=False,
            stream=False,
            **dict(predict_kwargs),
        )
    except NotImplementedError as exc:
        raise UnsupportedCaseError(str(exc)) from exc


def _iter_tensors(value: Any) -> Iterable[Any]:
    try:
        import torch
    except ImportError:
        return
    if isinstance(value, torch.Tensor):
        yield value
        return
    if isinstance(value, (list, tuple)):
        for item in value:
            yield from _iter_tensors(item)
        return
    if isinstance(value, dict):
        for item in value.values():
            yield from _iter_tensors(item)
        return
    for field in (
        "boxes",
        "masks",
        "keypoints",
        "probs",
        "obb",
        "semantic_mask",
        "panoptic",
        "depth",
        "embeddings",
        "points",
    ):
        item = getattr(value, field, None)
        if item is not None and item is not value:
            data = getattr(item, "data", item)
            yield from _iter_tensors(data)


def validate_prediction(results: Any, expected_count: int) -> None:
    if isinstance(results, list):
        result_list = results
    elif isinstance(results, tuple):
        result_list = list(results)
    else:
        result_list = [results]
    if len(result_list) != expected_count:
        raise RuntimeError(
            f"prediction returned {len(result_list)} result(s), expected {expected_count}"
        )
    import torch

    for tensor in _iter_tensors(result_list):
        if tensor.is_floating_point() and not bool(torch.isfinite(tensor).all()):
            raise RuntimeError("prediction result contains NaN or infinity")


def train(
    model: Any,
    *,
    data_yaml: str,
    batch_size: int,
    image_size: int,
    training_kwargs: Mapping[str, Any],
    case_artifact_dir: Path,
    allow_download_scripts: bool,
) -> Any:
    kwargs = dict(training_kwargs)
    try:
        return model.train(
            data=data_yaml,
            batch=batch_size,
            imgsz=image_size,
            device=model_device(model),
            project=str(case_artifact_dir / "training"),
            name="run",
            exist_ok=True,
            allow_download_scripts=allow_download_scripts,
            **kwargs,
        )
    except NotImplementedError as exc:
        raise UnsupportedCaseError(str(exc)) from exc


def locate_dataset_yaml(data_yaml: str) -> Path | None:
    candidate = Path(data_yaml).expanduser()
    if candidate.is_file():
        return candidate.resolve()
    names = [data_yaml]
    if not data_yaml.endswith(".yaml"):
        names.append(data_yaml + ".yaml")
    try:
        root = importlib.resources.files("libreyolo") / "config" / "datasets"
        for name in names:
            resource = root / name
            if resource.is_file():
                return Path(str(resource)).resolve()
    except (ModuleNotFoundError, AttributeError, TypeError):
        return None
    return None


def _count_image_path(path: Path) -> int:
    if path.is_dir():
        return sum(
            1
            for candidate in path.rglob("*")
            if candidate.is_file() and candidate.suffix.lower() in _IMAGE_EXTENSIONS
        )
    if path.is_file() and path.suffix.lower() == ".txt":
        count = 0
        for line in path.read_text(encoding="utf-8").splitlines():
            value = line.strip()
            if value and not value.startswith("#"):
                count += 1
        return count
    if path.is_file() and path.suffix.lower() in _IMAGE_EXTENSIONS:
        return 1
    return 0


def count_training_images(data_yaml: str, split: str = "train") -> Tuple[int | None, List[str]]:
    warnings: List[str] = []
    yaml_path = locate_dataset_yaml(data_yaml)
    if yaml_path is None:
        return None, [f"could not resolve dataset YAML for counting: {data_yaml}"]
    try:
        definition = yaml.safe_load(yaml_path.read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError) as exc:
        return None, [f"could not read dataset YAML for counting: {exc}"]
    values = definition.get(split)
    if values is None:
        return None, [f"dataset YAML has no {split!r} split"]
    if not isinstance(values, list):
        values = [values]
    configured_root = Path(str(definition.get("path", ""))).expanduser()
    roots = []
    if configured_root.is_absolute():
        roots.append(configured_root)
    else:
        datasets_dir = Path(
            os.environ.get("LIBREYOLO_DATASETS_DIR", str(Path.home() / "datasets"))
        ).expanduser()
        roots.extend([datasets_dir / configured_root, yaml_path.parent / configured_root])
    total = 0
    found_any = False
    for value in values:
        item = Path(str(value)).expanduser()
        candidates = [item] if item.is_absolute() else [root / item for root in roots]
        matched = next((candidate for candidate in candidates if candidate.exists()), None)
        if matched is None:
            warnings.append(f"could not resolve dataset split entry: {value}")
            continue
        found_any = True
        total += _count_image_path(matched)
    if not found_any or total == 0:
        return None, warnings or ["training split resolved to zero images"]
    return total, warnings


def finite_number(value: Any) -> float | None:
    try:
        converted = float(value)
    except (TypeError, ValueError):
        return None
    return converted if math.isfinite(converted) else None
