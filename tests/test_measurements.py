import pytest

from libreyolo_bench.measurements import percentile, summarize_latency


def test_percentile_uses_linear_interpolation():
    assert percentile([10, 20, 30, 40], 0.5) == 25
    assert percentile([10, 20, 30, 40], 0.9) == pytest.approx(37)


def test_latency_summary_uses_aggregate_time_for_throughput():
    summary = summarize_latency([1_000_000_000, 3_000_000_000], batch_size=2)
    assert summary["measured_images"] == 4
    assert summary["measured_wall_seconds"] == 4
    assert summary["images_per_second"] == 1
    assert summary["latency_ms"]["median"] == 2000
    assert summary["latency_ms"]["population_stddev"] == 1000


def test_latency_summary_rejects_empty_samples():
    with pytest.raises(ValueError, match="at least one"):
        summarize_latency([], 1)
