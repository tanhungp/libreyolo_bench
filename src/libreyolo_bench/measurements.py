"""Model-agnostic timing and metric helpers."""

from __future__ import annotations

import math
import statistics
import time
from typing import Any, Callable, Dict, List, Tuple


def is_cuda_device(device: Any) -> bool:
    return str(device).lower().startswith("cuda")


def synchronize(device: Any) -> None:
    import torch

    if is_cuda_device(device):
        torch.cuda.synchronize(device)
    elif str(device).lower().startswith("mps") and hasattr(torch, "mps"):
        torch.mps.synchronize()


def reset_peak_memory(device: Any) -> None:
    if not is_cuda_device(device):
        return
    import torch

    torch.cuda.reset_peak_memory_stats(device)


def peak_memory(device: Any) -> Dict[str, int | None]:
    if not is_cuda_device(device):
        return {"torch_peak_allocated_bytes": None, "torch_peak_reserved_bytes": None}
    import torch

    return {
        "torch_peak_allocated_bytes": int(torch.cuda.max_memory_allocated(device)),
        "torch_peak_reserved_bytes": int(torch.cuda.max_memory_reserved(device)),
    }


def timed_call(function: Callable[[], Any], device: Any) -> Tuple[Any, int]:
    synchronize(device)
    started = time.perf_counter_ns()
    value = function()
    synchronize(device)
    return value, time.perf_counter_ns() - started


def percentile(sorted_values: List[int], quantile: float) -> float:
    if not sorted_values:
        raise ValueError("at least one sample is required")
    if not 0 <= quantile <= 1:
        raise ValueError("quantile must be between zero and one")
    if len(sorted_values) == 1:
        return float(sorted_values[0])
    position = (len(sorted_values) - 1) * quantile
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return float(sorted_values[lower])
    fraction = position - lower
    return sorted_values[lower] + (sorted_values[upper] - sorted_values[lower]) * fraction


def summarize_latency(samples_ns: List[int], batch_size: int) -> Dict[str, Any]:
    if not samples_ns:
        raise ValueError("at least one latency sample is required")
    if batch_size <= 0:
        raise ValueError("batch size must be positive")
    ordered = sorted(samples_ns)
    total_ns = sum(samples_ns)

    def milliseconds(value: float) -> float:
        return value / 1_000_000.0

    return {
        "latency_samples_ns": list(samples_ns),
        "latency_ms": {
            "min": milliseconds(float(ordered[0])),
            "max": milliseconds(float(ordered[-1])),
            "mean": milliseconds(statistics.fmean(samples_ns)),
            "median": milliseconds(statistics.median(samples_ns)),
            "p90": milliseconds(percentile(ordered, 0.90)),
            "p95": milliseconds(percentile(ordered, 0.95)),
            "population_stddev": milliseconds(statistics.pstdev(samples_ns)),
        },
        "measured_requests": len(samples_ns),
        "measured_images": len(samples_ns) * batch_size,
        "measured_wall_seconds": total_ns / 1_000_000_000.0,
        "images_per_second": (len(samples_ns) * batch_size) / (total_ns / 1_000_000_000.0),
    }
