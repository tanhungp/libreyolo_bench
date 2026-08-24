"""Benchmark coordinator, worker execution, and preparation."""

from __future__ import annotations

import os
import shutil
import signal
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import psutil
import yaml

from .config import ConfigError, Workload, case_slug, expand_cases
from .environment import capture_environment_subprocess, nvidia_smi_snapshot
from .measurements import peak_memory, reset_peak_memory, summarize_latency, synchronize, timed_call
from .results import SCHEMA_VERSION, atomic_write_json, read_json, write_summary_csv


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def _git(command: Sequence[str]) -> str | None:
    try:
        completed = subprocess.run(
            ["git", *command], text=True, capture_output=True, check=False, timeout=5
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    return completed.stdout.strip() if completed.returncode == 0 else None


def git_state() -> Dict[str, Any]:
    commit = _git(["rev-parse", "--short", "HEAD"])
    status = _git(["status", "--porcelain", "--untracked-files=normal"])
    return {"commit": commit or "nogit", "dirty": bool(status) if status is not None else None}


def _run_id() -> str:
    state = git_state()
    suffix = state["commit"]
    if state["dirty"]:
        suffix += "-dirty"
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"{timestamp}-{suffix}"


def _json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if hasattr(value, "item"):
        try:
            return _json_safe(value.item())
        except (TypeError, ValueError, RuntimeError):
            pass
    return repr(value)


def _requested_case(case: Mapping[str, Any]) -> Dict[str, Any]:
    internal = {"run_id", "case_dir", "worker_started_at"}
    return {key: value for key, value in case.items() if key not in internal}


def _base_result(case: Mapping[str, Any], started_at: str | None = None) -> Dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "run_id": case["run_id"],
        "case_id": case["case_id"],
        "status": "failed",
        "workload": case["workload"],
        "requested": _requested_case(case),
        "effective": {},
        "model": {},
        "data": {},
        "metrics": {},
        "telemetry": {},
        "warnings": [],
        "error": None,
        "started_at": started_at or case.get("worker_started_at") or utc_now(),
        "finished_at": None,
    }


def _classify_exception(exc: BaseException) -> Tuple[str, str]:
    from .libreyolo_adapter import UnsupportedCaseError

    if isinstance(exc, UnsupportedCaseError):
        return "unsupported", type(exc).__name__
    message = str(exc).lower()
    oom_markers = (
        "out of memory",
        "cuda error: memory allocation",
        "cudnn_status_alloc_failed",
        "cannot allocate memory",
    )
    if isinstance(exc, MemoryError) or any(marker in message for marker in oom_markers):
        return "oom", type(exc).__name__
    return "failed", type(exc).__name__


def _model_load(case: Mapping[str, Any]) -> Tuple[Any, int]:
    from .libreyolo_adapter import load_model, model_device

    started = time.perf_counter_ns()
    model = load_model(case["model"], case["execution"]["device"])
    synchronize(model_device(model))
    return model, time.perf_counter_ns() - started


def _inference_case(case: Mapping[str, Any], result: Dict[str, Any]) -> None:
    from .libreyolo_adapter import (
        apply_inference_precision,
        build_request_sources,
        model_device,
        model_metadata,
        predict,
        resolve_inference_paths,
        source_identity,
        validate_prediction,
    )

    paths = resolve_inference_paths(case["data"]["inference_source"])
    result["data"] = source_identity(paths)
    sources = build_request_sources(paths, case["batch_size"], case["scope"])
    model, load_ns = _model_load(case)
    device = model_device(model)
    effective_precision = apply_inference_precision(model, case["precision"])
    result["model"] = model_metadata(model, case["model"]["checkpoint"])
    result["effective"] = {
        "device": device,
        "precision": effective_precision,
        "batch_size": case["batch_size"],
        "image_size": case["image_size"],
        "scope": case["scope"],
    }

    def call() -> Any:
        return predict(
            model,
            sources,
            batch_size=case["batch_size"],
            image_size=case["image_size"],
            predict_kwargs=case["predict_kwargs"],
        )

    probe = call()
    synchronize(device)
    validate_prediction(probe, case["batch_size"])
    for _ in range(case["warmup_iterations"]):
        call()
        synchronize(device)
    reset_peak_memory(device)
    latency_samples = []
    for _ in range(case["iterations"]):
        _, elapsed = timed_call(call, device)
        latency_samples.append(elapsed)
    result["metrics"] = {
        "model_load_seconds": load_ns / 1_000_000_000.0,
        **summarize_latency(latency_samples, case["batch_size"]),
    }
    result["telemetry"].update(peak_memory(device))
    graph_info = getattr(model, "graph_info", None)
    if callable(graph_info):
        try:
            result["telemetry"]["cuda_graph"] = _json_safe(graph_info())
        except RuntimeError as exc:
            result["warnings"].append(f"could not read CUDA graph info: {exc}")


def _safe_remove_checkpoints(case_dir: Path) -> int:
    root = case_dir.resolve()
    removed = 0
    training_root = (root / "training").resolve()
    if root not in training_root.parents:
        raise RuntimeError("training artifact directory escaped the case directory")
    if not training_root.exists():
        return 0
    for checkpoint in training_root.rglob("*.pt"):
        resolved = checkpoint.resolve()
        if root not in resolved.parents:
            raise RuntimeError(f"refusing to remove checkpoint outside case directory: {resolved}")
        resolved.unlink()
        removed += 1
    return removed


def _training_case(case: Mapping[str, Any], result: Dict[str, Any]) -> None:
    from .libreyolo_adapter import (
        count_training_images,
        hash_file,
        locate_dataset_yaml,
        model_device,
        model_metadata,
        train,
    )

    model, load_ns = _model_load(case)
    device = model_device(model)
    case_dir = Path(case["case_dir"])
    result["model"] = model_metadata(model, case["model"]["checkpoint"])
    result["effective"] = {
        "device": device,
        "batch_size": case["batch_size"],
        "image_size": case["image_size"],
        "training_kwargs": case["training_kwargs"],
    }
    image_count, count_warnings = count_training_images(case["data"]["yaml"], split="train")
    dataset_yaml_path = locate_dataset_yaml(case["data"]["yaml"])
    result["warnings"].extend(count_warnings)
    result["data"] = {
        "dataset_yaml": case["data"]["yaml"],
        "resolved_dataset_yaml": str(dataset_yaml_path) if dataset_yaml_path else None,
        "dataset_yaml_sha256": hash_file(dataset_yaml_path) if dataset_yaml_path else None,
        "split": "train",
        "train_image_count": image_count,
    }
    reset_peak_memory(device)

    def training_call() -> Any:
        return train(
            model,
            data_yaml=case["data"]["yaml"],
            batch_size=case["batch_size"],
            image_size=case["image_size"],
            training_kwargs=case["training_kwargs"],
            case_artifact_dir=case_dir,
            allow_download_scripts=case["data"]["allow_download_scripts"],
        )

    training_result, elapsed_ns = timed_call(training_call, device)
    epochs = int(case["training_kwargs"]["epochs"])
    elapsed_seconds = elapsed_ns / 1_000_000_000.0
    throughput = image_count * epochs / elapsed_seconds if image_count is not None else None
    result["metrics"] = {
        "model_load_seconds": load_ns / 1_000_000_000.0,
        "training_elapsed_seconds": elapsed_seconds,
        "completed_epochs": epochs,
        "seconds_per_epoch": elapsed_seconds / epochs,
        "effective_end_to_end_images_per_second": throughput,
        "training_result": _json_safe(training_result),
    }
    result["telemetry"].update(peak_memory(device))


def execute_worker(case_file: Path) -> int:
    case = read_json(case_file)
    result = _base_result(case)
    result_path = Path(case["case_dir"]) / "result.json"
    seed = int((case.get("training_kwargs") or {}).get("seed", 0))
    try:
        from .libreyolo_adapter import seed_everything

        seed_everything(seed)
        memory_before = psutil.virtual_memory()
        result["telemetry"]["before"] = {
            "host_memory_available_bytes": int(memory_before.available),
            "nvidia_smi": nvidia_smi_snapshot(),
        }
        if case["workload"] == "inference":
            _inference_case(case, result)
        else:
            _training_case(case, result)
        result["status"] = "ok"
    except BaseException as exc:  # worker must always leave a structured result
        status, error_type = _classify_exception(exc)
        result["status"] = status
        result["error"] = {
            "type": error_type,
            "message": str(exc),
            "stderr_log": str(Path(case["case_dir"]) / "stderr.log"),
        }
        traceback.print_exc()
    finally:
        memory_after = psutil.virtual_memory()
        result["telemetry"]["after"] = {
            "host_memory_available_bytes": int(memory_after.available),
            "nvidia_smi": nvidia_smi_snapshot(),
        }
        result["finished_at"] = utc_now()
        atomic_write_json(result_path, _json_safe(result))
        if (
            result["status"] == "ok"
            and case["workload"] == "training"
            and not case["artifacts"]["keep_checkpoints"]
        ):
            try:
                result["telemetry"]["removed_checkpoint_count"] = _safe_remove_checkpoints(
                    Path(case["case_dir"])
                )
            except (OSError, RuntimeError) as exc:
                result["warnings"].append(f"checkpoint cleanup failed: {exc}")
            atomic_write_json(result_path, _json_safe(result))
    return 0 if result["status"] == "ok" else 1


def _fallback_result(case: Mapping[str, Any], status: str, message: str) -> Dict[str, Any]:
    result = _base_result(case)
    result["status"] = status
    result["error"] = {
        "type": "WorkerProcessError",
        "message": message,
        "stderr_log": str(Path(case["case_dir"]) / "stderr.log"),
    }
    result["finished_at"] = utc_now()
    return result


def _terminate_process(process: subprocess.Popen[Any]) -> None:
    if process.poll() is not None:
        return
    try:
        if os.name == "nt":
            process.terminate()
        else:
            os.killpg(process.pid, signal.SIGTERM)
        process.wait(timeout=5)
    except (ProcessLookupError, subprocess.TimeoutExpired):
        if process.poll() is None:
            if os.name == "nt":
                process.kill()
            else:
                os.killpg(process.pid, signal.SIGKILL)
            process.wait()


def run_workload(
    workload: Workload,
    *,
    only: str | None = None,
    model_ids: Sequence[str] | None = None,
) -> Tuple[Path, int]:
    cases = expand_cases(workload, only=only, model_ids=model_ids)
    run_id = _run_id()
    output_root = Path(workload.resolved["execution"]["output_dir"])
    run_dir = output_root / run_id
    if run_dir.exists():
        run_dir = output_root / f"{run_id}-{os.getpid()}"
        run_id = run_dir.name
    (run_dir / "cases").mkdir(parents=True, exist_ok=False)
    environment = capture_environment_subprocess()
    environment["platform_label"] = workload.resolved["execution"]["platform_label"]
    atomic_write_json(run_dir / "environment.json", environment)
    resolved_yaml = yaml.safe_dump(workload.resolved, sort_keys=False)
    (run_dir / "resolved-config.yaml").write_text(resolved_yaml, encoding="utf-8")
    manifest: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "run_id": run_id,
        "workload_name": workload.name,
        "workload_path": str(workload.path),
        "started_at": utc_now(),
        "finished_at": None,
        "git": git_state(),
        "case_count": len(cases),
        "completed_case_count": 0,
        "status_counts": {},
    }
    atomic_write_json(run_dir / "manifest.json", manifest)

    had_failure = False
    for raw_case in cases:
        case = dict(raw_case)
        case["run_id"] = run_id
        case_dir = run_dir / "cases" / case_slug(case)
        case_dir.mkdir(parents=True)
        case["case_dir"] = str(case_dir.resolve())
        case["worker_started_at"] = utc_now()
        case_file = case_dir / "case.json"
        atomic_write_json(case_file, case)
        stdout_path = case_dir / "stdout.log"
        stderr_path = case_dir / "stderr.log"
        command = [
            sys.executable,
            "-m",
            "libreyolo_bench.cli",
            "_worker",
            "--case",
            str(case_file),
        ]
        creationflags = 0
        if os.name == "nt":
            creationflags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        timeout = case["execution"][f"{case['workload']}_timeout_seconds"]
        interrupted = False
        with (
            stdout_path.open("w", encoding="utf-8") as stdout,
            stderr_path.open("w", encoding="utf-8") as stderr,
        ):
            process = subprocess.Popen(
                command,
                stdout=stdout,
                stderr=stderr,
                start_new_session=os.name != "nt",
                creationflags=creationflags,
            )
            try:
                process.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                _terminate_process(process)
                fallback = _fallback_result(case, "failed", f"case timed out after {timeout}s")
                atomic_write_json(case_dir / "result.json", fallback)
            except KeyboardInterrupt:
                interrupted = True
                _terminate_process(process)
                fallback = _fallback_result(
                    case, "interrupted", "benchmark interrupted by operator"
                )
                atomic_write_json(case_dir / "result.json", fallback)

        result_path = case_dir / "result.json"
        if not result_path.is_file():
            fallback = _fallback_result(
                case, "failed", f"worker exited {process.returncode} without result.json"
            )
            atomic_write_json(result_path, fallback)
        result = read_json(result_path)
        status = result.get("status", "failed")
        manifest["completed_case_count"] += 1
        manifest["status_counts"][status] = manifest["status_counts"].get(status, 0) + 1
        had_failure = had_failure or status != "ok"
        write_summary_csv(run_dir)
        atomic_write_json(run_dir / "manifest.json", manifest)
        if status == "ok" and not case["artifacts"]["keep_case_logs"]:
            stdout_path.unlink(missing_ok=True)
            stderr_path.unlink(missing_ok=True)
        if interrupted:
            manifest["finished_at"] = utc_now()
            atomic_write_json(run_dir / "manifest.json", manifest)
            raise KeyboardInterrupt
        if status != "ok" and not case["execution"]["continue_on_error"]:
            break
    manifest["finished_at"] = utc_now()
    atomic_write_json(run_dir / "manifest.json", manifest)
    write_summary_csv(run_dir)
    return run_dir, 1 if had_failure else 0


def prepare_workload(workload: Workload, model_ids: Sequence[str] | None = None) -> List[str]:
    from .libreyolo_adapter import (
        count_training_images,
        load_model,
        locate_dataset_yaml,
        resolve_inference_paths,
    )

    messages = []
    selected = set(model_ids or [])
    known = {model["id"] for model in workload.resolved["models"]}
    unknown = sorted(selected - known)
    if unknown:
        raise ConfigError("model filter: unknown id(s): " + ", ".join(unknown))
    for model in workload.resolved["models"]:
        if selected and model["id"] not in selected:
            continue
        loaded = load_model(model, workload.resolved["execution"]["device"])
        synchronize(getattr(loaded, "device", "cpu"))
        messages.append(f"prepared model {model['id']}")
        del loaded
    paths = resolve_inference_paths(workload.resolved["data"]["inference_source"])
    messages.append(f"validated {len(paths)} inference source image(s)")
    if workload.resolved["training"]["enabled"]:
        data_yaml = workload.resolved["data"]["yaml"]
        yaml_path = locate_dataset_yaml(data_yaml)
        if yaml_path is None:
            raise FileNotFoundError(f"dataset YAML could not be resolved: {data_yaml}")
        selected_models = [
            model
            for model in workload.resolved["models"]
            if not selected or model["id"] in selected
        ]
        if all(model["task"] == "detect" for model in selected_models):
            executable = shutil.which("libreyolo")
            if executable is None:
                raise RuntimeError("libreyolo CLI was not found in PATH")
            completed = subprocess.run(
                [executable, "doctor", data_yaml, "download=true", "fast=true"],
                text=True,
                capture_output=True,
                check=False,
            )
            if completed.returncode != 0:
                details = completed.stderr.strip() or completed.stdout.strip()
                raise RuntimeError(f"dataset preparation failed: {details}")
        else:
            image_count, warnings = count_training_images(data_yaml, split="train")
            if image_count is None:
                raise RuntimeError(
                    "non-detection datasets must already exist locally: " + "; ".join(warnings)
                )
        messages.append(f"prepared dataset {data_yaml}")
    return messages
