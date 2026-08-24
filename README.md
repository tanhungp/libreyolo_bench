# LibreYOLO Bench

A lightweight command-line harness for measuring LibreYOLO training and inference
performance across CPUs and NVIDIA GPUs, including DGX Spark and cloud T4 systems.

The benchmark runs every matrix case in a fresh process, synchronizes CUDA around
timed work, and writes raw JSON plus a spreadsheet-friendly CSV. It uses
LibreYOLO's public Python API rather than model-family internals.

See [the design document](docs/design.md) for the measurement contract and
implementation decisions.

## Quick start with uv

Requirements:

- Python 3.10 or newer (the repository defaults to Python 3.11);
- [uv](https://docs.astral.sh/uv/); and
- for CUDA, a working NVIDIA driver visible through `nvidia-smi`.

The read-only preflight does not install anything:

```bash
python scripts/check_environment.py --device cpu
# Use --device cuda on an NVIDIA host.
```

Create the locked environment and inspect it:

```bash
uv sync --frozen
uv run lybench doctor --device auto
```

Plan, prepare, and run the CPU-safe smoke workload:

```bash
uv run lybench plan configs/smoke.yaml
uv run lybench prepare configs/smoke.yaml
uv run lybench run configs/smoke.yaml
```

`prepare` populates model/data caches before timing. Run it while network access is
available, then run the benchmark offline. The smoke workload uses LibreYOLO's
bundled sample image and performs only two measured requests; it confirms the
installation rather than producing a stable performance number.

For development:

```bash
uv sync --frozen --extra dev
uv run pytest
uv run ruff check .
```

## Workloads

- `configs/smoke.yaml`: CPU-safe, one model, FP32 batch 1 inference.
- `configs/training-smoke.yaml`: one YOLOv9 model and one `coco8` epoch.
- `configs/standard.yaml`: YOLOv9/YOLOX, batch 1/8, FP32/FP16, and training.
- `configs/dgx-spark.yaml`: the standard CUDA matrix labelled for DGX Spark.
- `configs/nvidia-t4.yaml`: the same comparison matrix labelled for a T4 GPU.
- `configs/dgx-spark-model-suite.yaml`: six-model CNN/DETR training and inference
  matrix for DGX Spark.
- `configs/nvidia-t4-model-suite.yaml`: the same six-model matrix for a T4 GPU.
- `configs/apple-m2-model-suite.yaml`: the same six-model matrix using Apple MPS.

The DGX Spark and T4 profiles are ready to run as-is on their named platform. For
other systems, copy `standard.yaml`, then set `execution.device` and
`execution.platform_label`. Keep all other workload settings and the software lock
the same when comparing machines.

For copy-paste DGX Spark, T4, and generic NVIDIA workflows, see the
[CUDA quick guide](docs/cuda-quickstart.md).

Useful filters:

```bash
uv run lybench plan configs/standard.yaml --only inference --model yolo9t
uv run lybench run configs/standard.yaml --only inference --model yolo9t
```

The expanded CUDA suites add YOLOv9-c, RT-DETR-R18, D-FINE-N, and DEIMv2-Pico.
Run a single model first, then remove the filter for the full 78-case suite:

```bash
uv run lybench prepare configs/dgx-spark-model-suite.yaml --model yolo9c
uv run lybench run configs/dgx-spark-model-suite.yaml --model yolo9c
uv run lybench run configs/dgx-spark-model-suite.yaml
```

On an Apple M2, use the equivalent MPS profile:

```bash
uv run lybench prepare configs/apple-m2-model-suite.yaml --model yolo9c
uv run lybench run configs/apple-m2-model-suite.yaml --model yolo9c
```

Each run is written under `results/<UTC>-<git-sha>/`:

```text
manifest.json
environment.json
resolved-config.yaml
summary.csv
cases/<case-id>-.../{case.json,result.json,stdout.log,stderr.log}
```

Render an existing run without importing LibreYOLO or requiring a GPU:

```bash
uv run lybench summarize results/<run-id>
uv run lybench summarize results/<run-id> --format csv
uv run lybench summarize results/<run-id> --format json
```

An `unsupported`, `oom`, or `failed` result is retained as a row. The harness never
silently lowers precision or retries with a smaller batch.

## Reversible transient run

Use this when the benchmark should leave the machine as close as possible to its
starting state:

```bash
python scripts/run_transient.py configs/smoke.yaml
# Inspect or copy .lybench-transient/work/results first.
python scripts/rollback.py --dry-run
python scripts/rollback.py
```

The transient wrapper isolates the uv environment/cache, any uv-managed Python,
LibreYOLO datasets, Hugging Face/Torch/XDG caches, model weights, working directory,
logs, and results beneath `.lybench-transient/`. It creates a state manifest before
installing anything. Rollback validates that marker and refuses any path other than
this repository's exact `.lybench-transient` directory.

Rollback permanently removes the transient benchmark results as well, so copy any
results you want to keep first. It does not modify or roll back NVIDIA drivers,
CUDA, Docker, system packages, cloud resources, or pre-existing user data because
the benchmark does not install or change them.

Pass normal run filters after `--`:

```bash
python scripts/run_transient.py configs/standard.yaml -- --only inference --model yolo9t
```

## NVIDIA container

The Dockerfile is parameterized because the NGC tag must support the host
architecture and driver. Its default is an NVIDIA PyTorch image suitable for
common x86 GPU hosts; confirm the current DGX Spark-compatible image in NVIDIA's
documentation before building on ARM64/SBSA.

```bash
docker build -t libreyolo-bench \
  --build-arg BASE_IMAGE=nvcr.io/nvidia/pytorch:25.04-py3 .

docker run --rm --gpus=all \
  -v "$PWD/configs:/workspace/libreyolo-bench/configs:ro" \
  -v "$PWD/results:/workspace/libreyolo-bench/results" \
  -v "$PWD/weights:/workspace/libreyolo-bench/weights" \
  -v "$HOME/datasets:/root/datasets" \
  libreyolo-bench doctor --device cuda
```

Then replace the final command with `prepare configs/standard.yaml` or
`run configs/standard.yaml`. Pin the exact image tag used and record it through
`LYBENCH_CONTAINER_IMAGE`; the harness includes that variable in environment
metadata.

## Measurement contract in brief

- Default `pipeline` inference preloads RGB images and times preprocessing,
  transfer, forward, postprocessing, and result creation.
- `file_e2e` additionally includes image file reads and decoding.
- Model/data downloads, model construction, warmup, and artifact writes are outside
  primary timing. Model construction time is reported separately.
- CUDA is synchronized immediately before and after every timed sample.
- Training times the complete public `model.train()` call. Validation and saving
  are included when enabled in `training.kwargs`.
- Results are comparable only when their model/data/settings/software fields match
  apart from the dimension intentionally being tested.

See [docs/design.md](docs/design.md) for the exact metrics, schema, safety rules,
and acceptance criteria.
