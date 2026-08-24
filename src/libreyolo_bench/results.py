"""Versioned result artifacts and summary rendering."""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping

SCHEMA_VERSION = 1


def atomic_write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, sort_keys=True, ensure_ascii=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _get(mapping: Mapping[str, Any], dotted: str) -> Any:
    value: Any = mapping
    for part in dotted.split("."):
        if not isinstance(value, Mapping):
            return None
        value = value.get(part)
    return value


SUMMARY_COLUMNS = [
    "run_id",
    "case_id",
    "status",
    "workload",
    "model_id",
    "checkpoint",
    "family",
    "task",
    "device",
    "scope",
    "image_size",
    "batch_size",
    "precision_requested",
    "precision_effective",
    "repeat",
    "model_load_seconds",
    "latency_median_ms",
    "latency_p90_ms",
    "latency_p95_ms",
    "images_per_second",
    "training_elapsed_seconds",
    "seconds_per_epoch",
    "effective_end_to_end_images_per_second",
    "torch_peak_allocated_bytes",
    "torch_peak_reserved_bytes",
    "error_type",
    "error_message",
]


def summary_row(result: Mapping[str, Any]) -> Dict[str, Any]:
    requested = result.get("requested") or {}
    effective = result.get("effective") or {}
    model = result.get("model") or {}
    metrics = result.get("metrics") or {}
    telemetry = result.get("telemetry") or {}
    error = result.get("error") or {}
    return {
        "run_id": result.get("run_id"),
        "case_id": result.get("case_id"),
        "status": result.get("status"),
        "workload": result.get("workload"),
        "model_id": _get(requested, "model.id"),
        "checkpoint": _get(requested, "model.checkpoint"),
        "family": model.get("family"),
        "task": model.get("task"),
        "device": effective.get("device"),
        "scope": requested.get("scope"),
        "image_size": requested.get("image_size"),
        "batch_size": requested.get("batch_size"),
        "precision_requested": requested.get("precision"),
        "precision_effective": effective.get("precision"),
        "repeat": requested.get("repeat"),
        "model_load_seconds": metrics.get("model_load_seconds"),
        "latency_median_ms": _get(metrics, "latency_ms.median"),
        "latency_p90_ms": _get(metrics, "latency_ms.p90"),
        "latency_p95_ms": _get(metrics, "latency_ms.p95"),
        "images_per_second": metrics.get("images_per_second"),
        "training_elapsed_seconds": metrics.get("training_elapsed_seconds"),
        "seconds_per_epoch": metrics.get("seconds_per_epoch"),
        "effective_end_to_end_images_per_second": metrics.get(
            "effective_end_to_end_images_per_second"
        ),
        "torch_peak_allocated_bytes": telemetry.get("torch_peak_allocated_bytes"),
        "torch_peak_reserved_bytes": telemetry.get("torch_peak_reserved_bytes"),
        "error_type": error.get("type"),
        "error_message": error.get("message"),
    }


def load_results(run_dir: Path) -> List[Dict[str, Any]]:
    results = []
    for path in sorted((run_dir / "cases").glob("*/result.json")):
        try:
            value = read_json(path)
        except (OSError, json.JSONDecodeError):
            continue
        if isinstance(value, dict) and value.get("schema_version") == SCHEMA_VERSION:
            results.append(value)
    return results


def write_summary_csv(run_dir: Path, results: Iterable[Mapping[str, Any]] | None = None) -> Path:
    source = load_results(run_dir) if results is None else results
    rows = [summary_row(result) for result in source]
    output = run_dir / "summary.csv"
    temporary = output.with_name(output.name + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=SUMMARY_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, output)
    return output


def format_table(results: Iterable[Mapping[str, Any]]) -> str:
    rows = [summary_row(result) for result in results]
    columns = [
        "status",
        "workload",
        "model_id",
        "batch_size",
        "precision_effective",
        "latency_median_ms",
        "images_per_second",
        "training_elapsed_seconds",
    ]
    if not rows:
        return "No completed cases."
    rendered = [
        ["" if row[column] is None else str(row[column]) for column in columns] for row in rows
    ]
    widths = [
        max(len(columns[index]), *(len(row[index]) for row in rendered))
        for index in range(len(columns))
    ]

    def line(values: List[str]) -> str:
        return "  ".join(value.ljust(widths[index]) for index, value in enumerate(values))

    header = [line(columns), line(["-" * width for width in widths])]
    return "\n".join(header + [line(row) for row in rendered])
