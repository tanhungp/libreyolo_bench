from libreyolo_bench.results import atomic_write_json, load_results, summary_row, write_summary_csv


def _result():
    return {
        "schema_version": 1,
        "run_id": "run",
        "case_id": "case",
        "status": "ok",
        "workload": "inference",
        "requested": {
            "model": {"id": "m", "checkpoint": "m.pt"},
            "batch_size": 1,
            "image_size": 640,
            "precision": "fp32",
            "repeat": 0,
            "scope": "pipeline",
        },
        "effective": {"device": "cpu", "precision": "fp32"},
        "model": {"family": "fake", "task": "detect"},
        "metrics": {
            "model_load_seconds": 0.1,
            "latency_ms": {"median": 2.0, "p90": 2.2, "p95": 2.3},
            "images_per_second": 500.0,
        },
        "telemetry": {},
        "error": None,
    }


def test_atomic_result_and_csv_round_trip(tmp_path):
    case_dir = tmp_path / "cases" / "one"
    atomic_write_json(case_dir / "result.json", _result())
    assert not (case_dir / "result.json.tmp").exists()
    results = load_results(tmp_path)
    assert results == [_result()]
    output = write_summary_csv(tmp_path)
    assert "images_per_second" in output.read_text(encoding="utf-8")
    assert summary_row(results[0])["model_id"] == "m"


def test_invalid_partial_json_is_ignored(tmp_path):
    path = tmp_path / "cases" / "bad" / "result.json"
    path.parent.mkdir(parents=True)
    path.write_text("{", encoding="utf-8")
    assert load_results(tmp_path) == []


def test_explicit_empty_summary_does_not_reload_results(tmp_path):
    case_dir = tmp_path / "cases" / "one"
    atomic_write_json(case_dir / "result.json", _result())
    output = write_summary_csv(tmp_path, results=[])
    assert len(output.read_text(encoding="utf-8").splitlines()) == 1
