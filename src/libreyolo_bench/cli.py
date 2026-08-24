"""Command-line interface for the benchmark harness."""

from __future__ import annotations

import argparse
import csv
import io
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence

from .config import ConfigError, case_slug, expand_cases, load_workload
from .environment import capture_environment_subprocess
from .results import SUMMARY_COLUMNS, format_table, load_results, summary_row
from .runner import execute_worker, prepare_workload, run_workload


def _add_filters(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--only", choices=("inference", "training"))
    parser.add_argument("--model", action="append", dest="models", help="model id; repeatable")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="lybench", description="Benchmark LibreYOLO models reproducibly"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    doctor = subparsers.add_parser("doctor", help="inspect environment compatibility")
    doctor.add_argument("--device", default="auto", help="auto, cpu, mps, cuda, or cuda:N")
    doctor.add_argument("--json", action="store_true", dest="as_json")

    plan = subparsers.add_parser("plan", help="validate and expand a workload")
    plan.add_argument("config", type=Path)
    plan.add_argument("--json", action="store_true", dest="as_json")
    _add_filters(plan)

    prepare = subparsers.add_parser("prepare", help="download and validate workload assets")
    prepare.add_argument("config", type=Path)
    prepare.add_argument("--model", action="append", dest="models")

    run = subparsers.add_parser("run", help="execute a workload")
    run.add_argument("config", type=Path)
    _add_filters(run)

    summarize = subparsers.add_parser("summarize", help="render an existing run")
    summarize.add_argument("run_dir", type=Path)
    summarize.add_argument("--format", choices=("table", "csv", "json"), default="table")

    worker = subparsers.add_parser("_worker", help=argparse.SUPPRESS)
    worker.add_argument("--case", required=True, type=Path)
    return parser


def _doctor(device: str, as_json: bool) -> int:
    if not re.match(r"^(auto|cpu|mps|cuda(?::\d+)?)$", device):
        raise ConfigError("doctor.device: expected auto, cpu, mps, cuda, or cuda:N")
    environment = capture_environment_subprocess()
    checks: List[Dict[str, Any]] = []
    packages = environment.get("packages") or {}
    checks.append(
        {
            "name": "libreyolo_installed",
            "ok": bool(packages.get("libreyolo")),
            "detail": packages.get("libreyolo") or "not installed",
        }
    )
    torch_info = environment.get("torch") or {}
    if device == "mps":
        checks.append(
            {
                "name": "requested_mps_device",
                "ok": bool(torch_info.get("mps_available")),
                "detail": "mps",
            }
        )
    wants_cuda = device.startswith("cuda")
    checks.append(
        {
            "name": "requested_device",
            "ok": not wants_cuda or bool(torch_info.get("cuda_available")),
            "detail": device,
        }
    )
    if wants_cuda and ":" in device and torch_info.get("cuda_available"):
        try:
            index = int(device.split(":", 1)[1])
            count = int(torch_info.get("cuda_device_count", 0))
            checks.append(
                {
                    "name": "cuda_device_index",
                    "ok": index < count,
                    "detail": f"requested {index}, detected {count} device(s)",
                }
            )
        except ValueError:
            checks.append({"name": "cuda_device_index", "ok": False, "detail": device})
    executable = shutil.which("libreyolo")
    libreyolo_checks = None
    if executable:
        completed = subprocess.run(
            [executable, "checks", "json=true", "quiet=true"],
            text=True,
            capture_output=True,
            check=False,
        )
        try:
            libreyolo_checks = json.loads(completed.stdout) if completed.stdout.strip() else None
        except json.JSONDecodeError:
            libreyolo_checks = {"raw": completed.stdout.strip(), "stderr": completed.stderr.strip()}
    report = {
        "compatible": all(check["ok"] for check in checks),
        "requested_device": device,
        "checks": checks,
        "environment": environment,
        "libreyolo_checks": libreyolo_checks,
    }
    if as_json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        for check in checks:
            mark = "OK" if check["ok"] else "FAIL"
            print(f"[{mark}] {check['name']}: {check['detail']}")
        print(f"Compatible: {'yes' if report['compatible'] else 'no'}")
    return 0 if report["compatible"] else 1


def _plan(args: argparse.Namespace) -> int:
    workload = load_workload(args.config)
    cases = expand_cases(workload, only=args.only, model_ids=args.models)
    if args.as_json:
        print(json.dumps(cases, indent=2, sort_keys=True))
        return 0
    print(f"Workload: {workload.name}")
    print(f"Cases: {len(cases)}")
    for case in cases:
        details = [
            case_slug(case),
            f"imgsz={case['image_size']}",
            f"batch={case['batch_size']}",
        ]
        if case["workload"] == "inference":
            details.extend([f"scope={case['scope']}", f"precision={case['precision']}"])
        print("  " + " ".join(details))
    return 0


def _summarize(run_dir: Path, output_format: str) -> int:
    run_dir = run_dir.expanduser().resolve()
    results = load_results(run_dir)
    if output_format == "json":
        print(json.dumps(results, indent=2, sort_keys=True))
    elif output_format == "csv":
        buffer = io.StringIO()
        writer = csv.DictWriter(buffer, fieldnames=SUMMARY_COLUMNS)
        writer.writeheader()
        writer.writerows(summary_row(result) for result in results)
        print(buffer.getvalue(), end="")
    else:
        print(format_table(results))
    return 0 if results else 1


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "doctor":
            return _doctor(args.device.lower(), args.as_json)
        if args.command == "plan":
            return _plan(args)
        if args.command == "prepare":
            workload = load_workload(args.config)
            for message in prepare_workload(workload, args.models):
                print(message)
            return 0
        if args.command == "run":
            workload = load_workload(args.config)
            run_dir, status = run_workload(workload, only=args.only, model_ids=args.models)
            print(f"Results: {run_dir}")
            return status
        if args.command == "summarize":
            return _summarize(args.run_dir, args.format)
        if args.command == "_worker":
            return execute_worker(args.case)
    except ConfigError as exc:
        print(f"configuration error: {exc}", file=sys.stderr)
        return 2
    except FileNotFoundError as exc:
        print(f"not found: {exc}", file=sys.stderr)
        return 3
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        return 130
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    parser.error("unknown command")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
