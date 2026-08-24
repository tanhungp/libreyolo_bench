# LibreYOLO Benchmark Harness — Design

Status: implemented in v0.1.0

Audience: implementation agent and benchmark operators

Scope: first useful release (v1)

## 1. Summary

`libreyolo-bench` is a small, reproducible command-line harness for comparing the
training and inference performance of LibreYOLO models across hardware. The first
targets are a local NVIDIA DGX Spark and NVIDIA GPU virtual machines such as an
Azure NCasT4_v3 instance with a T4 GPU. The same commands and workload files must
also run on CPU for development and smoke tests.

The harness will:

- expand a YAML workload into independent benchmark cases;
- run every case in a fresh process through LibreYOLO's public Python API;
- collect timing, throughput, peak memory, model, software, and hardware data;
- retain a self-contained result directory with JSON and a flat CSV summary; and
- continue past unsupported models and out-of-memory cases without hiding them.

This is deliberately not an experiment tracker, cloud provisioner, hyperparameter
search system, or new model runner. It should remain easy to clone, inspect, and
modify.

## 2. Goals and non-goals

### Goals

1. A new operator can clone the repository and run a smoke benchmark with only a
   documented Python environment, or an NVIDIA container on GPU hosts.
2. The same committed workload can be run on different machines and produce
   results that are comparable when their comparison fields match.
3. A workload can cover several LibreYOLO checkpoints, input sizes, batch sizes,
   and inference/training settings without duplicating commands.
4. Results include enough environment information to explain most performance
   differences later.
5. Failures are case-local, explicit, and machine-readable.
6. The implementation uses public LibreYOLO APIs wherever possible, isolating all
   version-sensitive behavior in one adapter module.

### Non-goals for v1

- Distributed or multi-node training.
- Running cases concurrently on one GPU.
- Provisioning Azure or other cloud machines.
- Uploading results to a server, database, W&B, or MLflow.
- Comparing model accuracy as a primary function. Validation performed by
  `model.train()` may be retained as a correctness signal, but v1 has no separate
  accuracy-benchmark workflow.
- Export/backend benchmarks (ONNX, TensorRT, OpenVINO). Native LibreYOLO/PyTorch is
  the v1 execution path; backends can be added later as new adapters.
- Automatically choosing a batch size or retrying an OOM with a smaller batch.
- Private-kernel microbenchmarks. The useful v1 question is how the supported
  LibreYOLO pipeline performs on a machine.
- Changing GPU clocks, power limits, or host settings.

## 3. Benchmark contract

A number is comparable only when all workload dimensions except the dimension
being studied are equal. Every result must therefore carry the following fields:

| Group | Required comparison fields |
| --- | --- |
| Model | requested model/checkpoint, resolved family, size, task, checkpoint SHA-256 |
| Data | dataset/image-list identity and SHA-256, split, number of samples |
| Inference | scope, input size, batch size, precision, CUDA graph setting, warmups, measured iterations |
| Training | input size, batch size, epochs, seed, workers, pretrained/resume policy, and exact `train.kwargs` |
| Software | benchmark commit, LibreYOLO version, Python, PyTorch, CUDA runtime, cuDNN, container image when supplied |
| Hardware | operator platform label, CPU architecture, CPU count, RAM, GPU name/count, GPU compute capability and reported memory |

The result renderer should warn when asked to compare records whose applicable
fields differ. It must not attempt to normalize results from unlike workloads.

The authoritative timing is host wall-clock time from `time.perf_counter_ns()`.
On CUDA, call `torch.cuda.synchronize(device)` immediately before starting and
immediately after ending every timed sample. Without these synchronizations, the
host mostly measures asynchronous kernel submission rather than completed work.

Downloads, dataset preparation, model loading, warmup, validation, result writing,
and optional checkpoint cleanup are outside the primary timed region. Model load
time is still reported separately.

## 4. Measurement semantics

### 4.1 Inference

The default inference scope is `pipeline`:

- Load/decode the configured image set into RGB memory before warmup.
- Call `model.predict(images, batch=N, save=False, ...)` through the public API.
- Include LibreYOLO preprocessing, host-to-device transfer, forward pass,
  postprocessing, and result construction.
- Exclude file I/O, initial model construction/download, and result serialization.

An optional `file_e2e` scope passes image paths instead and therefore includes
file reads and decoding. `pipeline` and `file_e2e` results must never be combined.
No forward-only scope is included in v1 because it would depend on private
family-specific methods and would not represent the supported user API.

The worker constructs a deterministic list of exactly `batch_size` inputs for
each request, cycling through the configured image list when needed. It performs
`warmup_iterations` unmeasured requests, then `iterations` measured requests.
Each request contributes one latency sample. Repeat the entire case
`repeats` times in fresh worker processes; do not treat iterations in one process
as independent machine runs.

Report:

- model load seconds;
- warm pipeline latency: median, p90, p95, minimum, maximum, mean, and population
  standard deviation in milliseconds per request;
- throughput as `total_images / sum(measured_wall_seconds)`;
- batch size and sample count;
- peak PyTorch allocated and reserved GPU bytes during measured iterations; and
- pre- and post-case GPU telemetry snapshots when `nvidia-smi` is available.

Percentiles use linear interpolation over sorted request samples. Keep the raw
latency samples in `result.json`; summary files contain only aggregates. Never
derive throughput as `batch / median_latency`, because that is not the aggregate
rate actually observed.

Before timing, run one correctness probe and require:

- the call returns one result per input;
- no exception is raised; and
- result tensors inspected by the adapter contain no NaN or infinity.

The probe is deliberately task-agnostic and is not an accuracy test.

### 4.2 Training

Training performance is an end-to-end call to the public `model.train()` method.
It intentionally includes the training dataloader, augmentation, forward/backward,
optimizer, and any validation or checkpoint work enabled by the supplied training
arguments. Those choices are part of the comparison key.

Rules:

1. Prepare/download the starting checkpoint and dataset before the timer starts.
2. Construct the model before the timer and report construction separately.
3. Reset PyTorch peak-memory statistics, synchronize CUDA, start the clock, call
   `model.train(data=..., ...)`, synchronize, and stop the clock.
4. Run every repeat in a new process and start from the same configured checkpoint.
   A repeat must never start from the preceding repeat's trained weights.
5. Do not infer or silently change unsupported arguments. Record the exact call
   arguments and fail the case if LibreYOLO rejects them.

Report elapsed seconds and seconds per completed epoch. Report images/second only
when the training split can be counted reliably; calculate it as:

```text
train_image_count * completed_epochs / elapsed_seconds
```

This is explicitly named `effective_end_to_end_images_per_second`, because it may
include validation and checkpoint overhead. If the image count or completed epoch
count cannot be established, emit `null` with a warning rather than fabricating a
throughput value.

Training precision and behavior are passed in `training.kwargs` (for example the
LibreYOLO-supported AMP setting). Unlike inference precision, the harness must not
manipulate the underlying PyTorch module around a trainer.

### 4.3 Inference precision

The inference precision values are `fp32`, `fp16`, and `bf16`. `fp32` leaves the
loaded model unchanged. For lower precision, the LibreYOLO adapter should prefer
the public quantization/cast API supported by the installed version (currently
`model.quantize(recipe="fp16" | "bf16", calib=None)`). It must fail as
`unsupported` if the installed model/version cannot apply the requested precision;
it must not silently fall back to FP32.

Record both `precision_requested` and `precision_effective`, verified from model
parameters when possible.

### 4.4 CUDA graphs

Expose LibreYOLO's public `cuda_graph` inference option as `false`, `true`, or
`auto`. It defaults to `false` so the baseline works for every family. If enabled,
warmup includes graph capture and the result records `model.graph_info()` when the
method is available. Unsupported families produce an `unsupported` case, not an
eager fallback labeled as a graph result.

## 5. Workload configuration

Use YAML because LibreYOLO already uses YAML for dataset definitions and operators
are likely to edit these files by hand. Validate eagerly with small dataclasses and
explicit conversion functions; do not add a large configuration framework.

Example `configs/standard.yaml`:

```yaml
schema_version: 1
name: standard

execution:
  device: auto                   # cpu, mps, cuda, cuda:0, or auto
  platform_label: local          # e.g. dgx-spark or azure-nc8as-t4-v3
  output_dir: results
  continue_on_error: true

models:
  - id: yolo9t
    checkpoint: LibreYOLO9t.pt
    task: detect
    init_kwargs: {}

data:
  yaml: coco8.yaml
  inference_source: libreyolo:sample
  split: val
  allow_download_scripts: false # never opt in implicitly

inference:
  enabled: true
  scopes: [pipeline]
  batch_sizes: [1, 8]
  image_sizes: [640]
  precisions: [fp32, fp16]
  warmup_iterations: 10
  iterations: 50
  repeats: 3
  predict_kwargs:
    conf: 0.25
    iou: 0.45
    max_det: 300
    cuda_graph: false

training:
  enabled: true
  batch_sizes: [8]
  image_sizes: [640]
  repeats: 1
  kwargs:
    epochs: 3
    workers: 4
    seed: 0
    pretrained: true

artifacts:
  keep_checkpoints: false
  keep_case_logs: true
```

`inference_source` is either a directory, one image, a UTF-8 text file containing
one image path per line, or the smoke-test token `libreyolo:sample`. The token
resolves to LibreYOLO's packaged `SAMPLE_IMAGE`; record the actual resolved file
and hash. Resolve relative paths against the workload file's directory, not the
caller's current directory. Ignore blank lines and lines beginning with `#`. Sort
directory discovery lexicographically. Record the resolved ordered list and its
content hash.

The initial matrix is the Cartesian product of:

- model;
- workload (`inference` or `training`);
- scope (inference only);
- input size;
- batch size;
- inference precision; and
- repeat index.

Keep arbitrary LibreYOLO options in `init_kwargs`, `predict_kwargs`, and
`training.kwargs`. The harness owns and rejects collisions for these keys:
`model/checkpoint`, `task`, `device`, `source/data`, `batch`, `imgsz`, `project`,
`name`, `exist_ok`, and `allow_download_scripts`. This prevents a YAML override
from making recorded dimensions disagree with execution, bypassing the dataset
script gate, or writing trainer files outside the case directory.

Validation failures should name the full YAML path, bad value, and expected form,
then exit before starting any worker.

Commit three small starting workloads. `smoke.yaml` is inference-only (one
flagship detection model, FP32, batch 1, one warmup, two measured iterations) and
must work with `device: auto` on CPU. `training-smoke.yaml` uses the same model and
`coco8.yaml` for one epoch. `standard.yaml` is the broader example above. These are
examples, not a hard-coded model registry. Hardware-labelled baseline copies cover
DGX Spark and T4. Separate model-suite copies add YOLOv9-c and representative
RT-DETR, D-FINE, and DEIMv2 checkpoints without making the short baseline
unexpectedly expensive.

## 6. Command-line interface

Install a console script named `lybench` and implement it with `argparse`.

```text
lybench doctor
lybench plan configs/smoke.yaml
lybench prepare configs/smoke.yaml
lybench run configs/smoke.yaml [--only inference|training] [--model ID]
lybench summarize results/RUN_ID [--format table|csv|json]
```

- `doctor` prints environment detection and exits nonzero when the requested
  default device is unusable. It should also show LibreYOLO's version and may
  include captured output from `libreyolo checks --json` when available.
- `plan` validates and prints the fully expanded cases without loading a model.
- `prepare` constructs each model once to populate LibreYOLO's weight cache. For a
  detection dataset with a URL download, it may call the public
  `libreyolo doctor DATA download=true fast=true` command. Other datasets must
  already exist locally; `prepare` validates their resolved split paths and fails
  with download instructions instead of invoking private data utilities.
  `prepare` never executes embedded Python download blocks; those datasets must be
  installed by the operator. The `data.allow_download_scripts` flag is forwarded
  only when explicitly true, but a timed worker still refuses to start if the
  dataset is absent. It writes no benchmark result and makes timed runs suitable
  for offline execution.
- `run` creates a run directory, captures the environment once, and sequentially
  launches one worker subprocess per case.
- `summarize` reads existing JSON only. It never imports LibreYOLO or needs a GPU.

The parent invokes a private command such as `lybench _worker --case CASE_JSON`.
The private command is not a supported user interface. Pass a small case JSON file,
not a long collection of environment variables or shell-quoted arguments.

Default to sequential execution. Parallel cases on one GPU distort measurements
and make peak memory attribution unreliable.

## 7. Architecture and repository layout

```text
CLI -> validate/expand config -> run manifest -> worker subprocess per case
                                                  |
                              LibreYOLO adapter <-+-> measurement helpers
                                                  |
                                           atomic result JSON
                                                  |
                                      summary CSV / terminal table
```

Proposed layout:

```text
libreyolo_bench/
├── configs/
│   ├── apple-m2-model-suite.yaml
│   ├── dgx-spark-model-suite.yaml
│   ├── dgx-spark.yaml
│   ├── nvidia-t4-model-suite.yaml
│   ├── nvidia-t4.yaml
│   ├── smoke.yaml
│   ├── standard.yaml
│   └── training-smoke.yaml
├── docker/
│   └── Dockerfile
├── docs/
│   └── design.md
├── scripts/
│   ├── check_environment.py  # read-only pre-install compatibility report
│   ├── run_transient.py      # isolated uv install and benchmark run
│   └── rollback.py           # manifest-guarded transient-state removal
├── src/libreyolo_bench/
│   ├── __init__.py
│   ├── cli.py                 # argparse commands and exit codes
│   ├── config.py              # YAML parsing, validation, matrix expansion
│   ├── runner.py              # parent coordinator and private worker entry
│   ├── libreyolo_adapter.py   # the only LibreYOLO-specific boundary
│   ├── measurements.py        # timing, synchronization, aggregates
│   ├── environment.py         # system/GPU/software inventory
│   └── results.py             # schema, atomic JSON, CSV rendering
├── tests/
│   ├── test_config.py
│   ├── test_measurements.py
│   ├── test_results.py
│   ├── test_runner.py
│   └── test_smoke.py
├── README.md
├── pyproject.toml
└── uv.lock
```

Do not create base classes for one implementation. `libreyolo_adapter.py` can
expose ordinary functions such as `load_model`, `prepare_model`, `run_inference`,
`run_training`, and `extract_model_metadata`. If another backend is added later,
the need for an interface will be concrete.

### Responsibilities

`config.py` contains validated case mappings that callers treat as immutable. It
resolves paths, expands the matrix in stable order, creates a canonical JSON
representation, and derives a short case ID from its SHA-256.

`runner.py` owns subprocesses, signal forwarding, status mapping, logs, and
continuing after a failed case. It does not import `torch` or LibreYOLO in the
parent process, so the parent cannot initialize CUDA before forking. Use
`subprocess`, never Python `multiprocessing`/`fork`, for workers.

`libreyolo_adapter.py` is the only module allowed to know details such as:

```python
from libreyolo import LibreYOLO

model = LibreYOLO(checkpoint, task=task, device=device, **init_kwargs)
results = model.predict(sources, batch=batch, imgsz=imgsz, save=False, **kwargs)
train_result = model.train(data=data_yaml, batch=batch, imgsz=imgsz, **kwargs)
```

It also normalizes metadata/result differences between LibreYOLO versions. Avoid
calling private `_preprocess`, `_forward`, or `_postprocess` methods.

`measurements.py` has no model-specific logic. Its CUDA helper imports torch
lazily, synchronizes only for a CUDA device, resets/reads peak memory statistics,
and summarizes integer nanosecond samples without rounding the raw values.

`environment.py` is best-effort: inability to query one field produces `null` and
a warning, not a failed benchmark. Never query a cloud metadata IP automatically.
The operator provides `platform_label`; this avoids surprising network access and
credential exposure.

## 8. Results and artifact layout

```text
results/20260824T103000Z-a1b2c3d/
├── manifest.json
├── resolved-config.yaml
├── environment.json
├── summary.csv
└── cases/
    └── 7fd91c2b-yolo9t-inference-b1-fp16-r0/
        ├── case.json
        ├── result.json
        ├── stdout.log
        └── stderr.log
```

Use UTC in run IDs. Include the current Git short SHA and append `-dirty` when the
repository has non-ignored changes. Do not fail outside a Git checkout; use
`nogit`.

Write `case.json` before spawning. Workers write `result.json.tmp`, flush and
`fsync`, then `os.replace` it with `result.json`. This prevents an interrupted
process from leaving valid-looking partial JSON. The parent creates `summary.csv`
from completed result files after every case, making partial runs inspectable.

All JSON carries `schema_version: 1`. Store bytes as integer bytes, durations as
integer nanoseconds in raw samples and floating-point seconds/milliseconds in
aggregates, and timestamps as UTC RFC 3339 strings.

Minimum result shape:

```json
{
  "schema_version": 1,
  "run_id": "20260824T103000Z-a1b2c3d",
  "case_id": "7fd91c2b",
  "status": "ok",
  "workload": "inference",
  "requested": {},
  "effective": {},
  "model": {},
  "data": {},
  "metrics": {},
  "telemetry": {},
  "warnings": [],
  "error": null,
  "started_at": "2026-08-24T10:30:00Z",
  "finished_at": "2026-08-24T10:31:00Z"
}
```

`requested` is the canonical case from YAML. `effective` contains values observed
after model construction. Any mismatch is either a warning or a failed case when
it compromises the benchmark (for example requested FP16 but effective FP32).

Allowed statuses:

| Status | Meaning |
| --- | --- |
| `ok` | correctness probe and all timed work completed |
| `unsupported` | model/task/precision/option is explicitly unsupported |
| `oom` | CUDA, host, or unified-memory exhaustion was recognized |
| `failed` | other exception or nonzero worker exit |
| `interrupted` | SIGINT/SIGTERM or parent shutdown |

For non-`ok` status, `error` contains a stable `type`, a concise `message`, and the
path to `stderr.log`. Keep full tracebacks in logs, not in the CSV. Never turn an
OOM into a smaller successful workload automatically.

## 9. Environment capture

Capture once per run and add case-level dynamic snapshots.

Run-level fields:

- benchmark version and Git state;
- LibreYOLO, Python, PyTorch, torchvision, CUDA runtime, and cuDNN versions;
- OS, kernel, machine architecture, hostname, CPU model/count, and total RAM;
- container image identifier supplied via `LYBENCH_CONTAINER_IMAGE` (nullable);
- GPU count, name, UUID, compute capability, and PyTorch-reported total memory;
- `nvidia-smi` driver version and CUDA compatibility version when available; and
- sanitized execution-affecting environment variables: `CUDA_VISIBLE_DEVICES`,
  `OMP_NUM_THREADS`, `MKL_NUM_THREADS`, and LibreYOLO cache/dataset paths.

Do not dump the full process environment: it may contain tokens and credentials.

Case-level snapshots query, where supported, GPU temperature, utilization, power
draw/limit, performance state, SM clock, memory clock, and used memory immediately
before and after the case. These are context, not averaged power measurements.
Invoke `nvidia-smi` with explicit `--query-gpu` fields and CSV/no-units output;
parsing failure is a warning.

DGX Spark uses a unified-memory architecture. PyTorch allocated/reserved bytes and
`nvidia-smi` memory fields do not represent all system pressure there, so also
record total and available host memory before/after. Label these values; do not
combine them into a synthetic "GPU peak memory" number.

## 10. Reproducibility and operational rules

- Commit `uv.lock` and pin LibreYOLO to an exact released version in normal use.
  A source checkout may be used, but record its commit and dirty state.
- Seed Python, NumPy, and PyTorch with the case seed before model construction.
  Record deterministic-algorithm and cuDNN benchmark settings; do not enable
  strict determinism by default because the goal is representative performance.
- `prepare` must complete all downloads before an offline timed run. A timed worker
  should fail clearly if it unexpectedly needs network access.
- Use a fixed input list. Content-hash local workload files and checkpoint files.
- Avoid other GPU workloads. Record telemetry but do not pretend it fully proves
  host isolation.
- Keep the host power mode, container, driver, and software lock constant for
  cross-machine comparisons whenever possible.
- Run at least three inference repeats. One training repeat is acceptable for an
  initial survey; important comparisons should use three.
- Do not mix cold model-load latency with warm inference latency. Both are useful,
  but they answer different questions.
- Do not compare a requested batch with an effective smaller final batch. Inference
  requests always use exactly the configured batch by cycling inputs.

## 11. Packaging and platform setup

Runtime dependencies should remain small:

- `libreyolo` (exact version);
- `PyYAML` for workload files; and
- `psutil` for portable CPU/RAM information.

LibreYOLO 1.5.0 requires Python 3.10 or newer. Set `.python-version` to 3.11 as a
widely available cross-platform default while keeping `requires-python = ">=3.10"`.

Use the Python standard library for CLI parsing, subprocesses, JSON, CSV,
statistics, hashing, and timestamps. Development dependencies are `pytest` and a
single formatter/linter such as Ruff. Do not require pandas, rich, hydra, pydantic,
or a database.

Provide one parameterized `docker/Dockerfile` based on a pinned NVIDIA PyTorch NGC
image. The repository README must show the exact validated image tag separately
for each architecture when those tags differ. The container command mounts the
repository, dataset/cache, and result directories and passes `--gpus=all`.

DGX Spark is ARM64/SBSA and has an NVIDIA container runtime and unified memory; use
an NVIDIA-documented, DGX Spark-compatible PyTorch image rather than assuming an
x86 CUDA wheel works. Azure NCasT4_v3 uses x86-64 T4 GPUs with 16 GB GPU memory;
ensure the NVIDIA driver/container runtime is installed and use the same pinned
container wherever architecture support permits.

The Dockerfile must not bake model weights, datasets, result files, or credentials
into the image. Platform-specific provisioning scripts do not belong in v1.

### Compatibility and reversible transient execution

Three cross-platform, standard-library Python scripts support machines used only
temporarily for benchmarking:

- `scripts/check_environment.py` is strictly read-only. It checks Python and uv,
  free disk, CPU architecture, and (when requested) `nvidia-smi`. It supports JSON
  output and must not create a virtual environment, install packages, pull a
  container, or change host settings.
- `scripts/run_transient.py CONFIG` creates `.lybench-transient/state.json` before
  doing any setup. It directs `UV_PROJECT_ENVIRONMENT`, `UV_CACHE_DIR`,
  `UV_PYTHON_INSTALL_DIR`, `LIBREYOLO_DATASETS_DIR`, `HF_HOME`, `TORCH_HOME`, and
  `XDG_CACHE_HOME` beneath `.lybench-transient/`, runs the locked uv sync, and
  executes the workload from `.lybench-transient/work/`. Consequently bare model
  weights and relative results also remain beneath that root.
- `scripts/rollback.py` reads and validates the state schema, unpredictable nonce,
  repository path, exact transient root, and non-symlink target. It refuses the
  repository root, home directory, filesystem root, a different checkout, a
  missing/invalid manifest, or any path other than this repository's exact
  `.lybench-transient` directory. `--dry-run` validates without deleting.

Rollback removes the isolated virtual environment, uv/Python/model/dataset caches,
weights, logs, and results. This is irreversible, so operators must copy desired
results out first. It does not and cannot roll back NVIDIA drivers, CUDA, Docker,
system packages, cloud resources, or user assets; the benchmark never mutates
those. Container images pulled manually are likewise outside this rollback and
must be removed explicitly by the operator if desired.

The normal `uv sync` workflow is not described as reversible because it may reuse
uv's global cache and a pre-existing project environment. Operators who need a
clean rollback must use `run_transient.py` from the start.

## 12. Failure handling and cleanup

The parent sets a configurable per-case timeout, with no timeout by default for
training and a conservative default for inference. On timeout or interruption:

1. send SIGTERM to the worker process group;
2. wait a short fixed grace period;
3. send SIGKILL if it remains;
4. write an `interrupted` or `failed` result from the parent; and
5. continue only when configured to do so.

Capture stdout/stderr directly to case-owned files to avoid retaining large logs
in parent memory.

When `keep_checkpoints: false`, remove only checkpoint files inside the resolved
case artifact directory after a successful metrics write. Before deletion, resolve
both paths and assert that the target is a descendant of that case directory.
Never delete user-supplied checkpoints, datasets, caches, or paths returned outside
the run root. Preserve failed-case artifacts for diagnosis.

## 13. Testing strategy

Most tests must run without a GPU, network, or LibreYOLO download.

### Unit tests

- valid/invalid YAML, unknown keys, owned-key collisions, relative paths;
- deterministic matrix order and stable case IDs;
- percentile and throughput calculations, including zero/one sample edges;
- atomic result replacement and schema-required fields;
- environment query parsing with mocked `nvidia-smi` output;
- OOM/unsupported/general exception classification; and
- cleanup containment checks.

### Runner tests

Use a fake adapter selected only by test injection. Verify fresh subprocesses,
logging, continuation, timeout, interruption, and incremental CSV regeneration.
Do not add a production plugin system merely to enable the fake.

### Integration tests

- Default CI: a tiny fake-model end-to-end run and `summarize` round trip.
- Optional network test: one LibreYOLO checkpoint, one bundled/sample image, CPU,
  batch 1, one warmup, two iterations.
- Manual GPU smoke: the same case on CUDA plus FP16 and peak-memory assertions.
- Manual training smoke: `coco8.yaml`, one epoch, one supported flagship model.

Tests should assert structure and invariants, not performance thresholds, because
shared CI hardware is noisy.

## 14. Implementation sequence

1. Package/CLI skeleton; config validation; stable matrix expansion; result schema;
   fake-adapter tests.
2. Environment capture, coordinator/worker subprocesses, atomic per-case results,
   logs, and summary rendering.
3. LibreYOLO adapter plus inference preparation, precision handling, correctness
   probe, synchronization, timing, and peak memory.
4. Training path, dataset counting, safe artifact ownership/cleanup, and training
   smoke test.
5. Dockerfile, smoke/standard workloads, README quickstart, and manual validation
   on one x86 NVIDIA GPU and DGX Spark.

Each step should leave a runnable, tested repository. Do not build export backends,
remote result storage, power sampling daemons, or cloud automation during these
steps.

## 15. Acceptance criteria

The first release is complete when all of the following are true:

1. `lybench plan configs/smoke.yaml` prints stable cases and catches configuration
   errors before importing LibreYOLO.
2. `lybench prepare` followed by an offline `lybench run` completes the inference
   smoke workload on CPU and CUDA.
3. At least one supported model completes `configs/training-smoke.yaml` for one
   epoch.
4. Batch 1 and batch >1 execute as true LibreYOLO batch requests, and each measured
   request has explicit CUDA synchronization.
5. Every case runs in a new process and produces an atomic result with raw timing
   samples, aggregates, effective settings, and failure status.
6. A failed/OOM/unsupported case does not erase previous results or prevent later
   cases when `continue_on_error` is true.
7. `summary.csv` is usable with ordinary spreadsheet tools and can be regenerated
   from JSON alone.
8. The captured environment distinguishes DGX Spark ARM64/unified-memory runs from
   Azure T4 x86-64 runs without relying on cloud metadata services.
9. Cleanup cannot delete any file outside its case directory.
10. The README contains copy-paste native and container quickstarts and explains
    the benchmark contract in plain language.

## 16. Primary references

- [LibreYOLO repository and supported model matrix](https://github.com/LibreYOLO/libreyolo)
- [LibreYOLO model API](https://www.libreyolo.com/docs/reference/model-api)
- [LibreYOLO quickstart: public predict, train, and validation calls](https://www.libreyolo.com/docs/quickstart)
- [LibreYOLO model/task concepts](https://www.libreyolo.com/docs/concepts)
- [NVIDIA DGX Spark software stack and unified-memory notes](https://docs.nvidia.com/dgx/dgx-spark-porting-guide/porting/software-requirements.html)
- [NVIDIA container runtime for DGX Spark](https://docs.nvidia.com/dgx/dgx-spark/nvidia-container-runtime-for-docker.html)
- [Azure NCasT4_v3/T4 guidance](https://learn.microsoft.com/en-us/azure/virtual-machines/migration/sizes/n-series-migration)
