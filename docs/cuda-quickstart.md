# CUDA quick guide: DGX Spark, T4, and other NVIDIA GPUs

This guide starts from a completed smoke run and moves to the repeatable CUDA
benchmark matrix. The commands and measurement methodology apply to any CUDA GPU;
DGX Spark and NVIDIA T4 have ready-to-run profiles.

## 1. Verify that this uv environment can use CUDA

Run all three checks from the repository root:

```bash
nvidia-smi
python scripts/check_environment.py --device cuda
uv run lybench doctor --device cuda
```

Then verify PyTorch directly:

```bash
uv run python -c 'import torch; print("CUDA:", torch.cuda.is_available()); print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none"); print("PyTorch:", torch.__version__, "CUDA runtime:", torch.version.cuda)'
```

Do not continue until `CUDA: True` is printed. On a DGX Spark, the GPU name should
identify the GB10/Blackwell device. If `nvidia-smi` works but PyTorch reports
`False`, the Python/PyTorch build is not compatible with the installed NVIDIA
stack; fix that environment before benchmarking.

## 2. Choose the hardware profile

Use the committed profile matching the machine.

On DGX Spark:

```bash
PROFILE=configs/dgx-spark.yaml
```

On an NVIDIA T4, including an Azure NCasT4_v3 VM:

```bash
PROFILE=configs/nvidia-t4.yaml
```

Both profiles use `cuda:0`; the difference is the platform label recorded with
the results:

```yaml
execution:
  device: cuda:0
  platform_label: dgx-spark  # or nvidia-t4
```

For another NVIDIA GPU, make a machine-local copy and change `platform_label`:

```bash
cp configs/standard.yaml configs/my-gpu.local.yaml
PROFILE=configs/my-gpu.local.yaml
```

Local `*.local.yaml` workloads are git-ignored. Set `device: cuda:0` and use a
stable label such as `azure-a10`, `aws-t4`, or `local-rtx4090`. The resolved
configuration is copied into every result directory, so the exact settings remain
available later.

The standard workload currently exercises:

- YOLOv9-t and YOLOX-s;
- FP32 and FP16 inference;
- batch sizes 1 and 8;
- 10 warmups, 50 measured requests, and 3 fresh-process repeats; and
- three training epochs at batch 8.

### Run the broader model suite

The baseline profiles above intentionally stay short. For a broader comparison,
select the matching model-suite profile instead.

On DGX Spark:

```bash
PROFILE=configs/dgx-spark-model-suite.yaml
```

On an NVIDIA T4:

```bash
PROFILE=configs/nvidia-t4-model-suite.yaml
```

The expanded suite contains six trainable 640 px detectors:

| Model ID | Checkpoint | Architecture role |
| --- | --- | --- |
| `yolo9t` | `LibreYOLO9t.pt` | small YOLOv9 CNN baseline |
| `yolo9c` | `LibreYOLO9c.pt` | larger YOLOv9-c CNN |
| `yolox-s` | `LibreYOLOXs.pt` | YOLOX CNN baseline |
| `rtdetr-r18` | `LibreRTDETRr18.pt` | RT-DETR with a ResNet-18 backbone |
| `dfine-n` | `LibreDFINEn.pt` | compact D-FINE transformer detector |
| `deimv2-pico` | `LibreDEIMv2pico.pt` | compact DEIMv2 transformer detector |

These checkpoints work with the base locked LibreYOLO install and support both
prediction and training. The full suite contains 78 cases: 72 inference cases and
6 training cases. Use `--model MODEL_ID` while preparing or running to stage it:

```bash
uv run lybench plan "$PROFILE" --model yolo9c
uv run lybench prepare "$PROFILE" --model yolo9c
uv run lybench run "$PROFILE" --model yolo9c
```

Classic `LibreDETR`, `LibreDeformableDETR`, `LibreDINODETR`, and `LibreLWDETR`
checkpoints can also be placed in a local inference-only workload, but LibreYOLO
1.5.0 does not implement training for those families. Their native published input
sizes also differ from this 640 px suite, so they are not mixed into the default
hardware comparison. RF-DETR is likewise omitted because it requires LibreYOLO's
optional `rfdetr` dependencies; adding it would change the locked software stack.

## 3. Inspect and prepare the run

Print the matrix before downloading or running anything:

```bash
uv run lybench plan "$PROFILE"
```

An unfiltered baseline profile contains 26 cases: 24 inference and 2 training.
An unfiltered model-suite profile contains 78 cases: 72 inference and 6 training.

Download model weights and the small reference dataset before timing:

```bash
uv run lybench prepare "$PROFILE"
```

Preparation is intentionally outside benchmark timing. Once it succeeds, the run
should not need network access.

## 4. Run inference first

Start with one model to confirm the CUDA path and estimate runtime:

```bash
uv run lybench run "$PROFILE" --only inference --model yolo9t
```

That command runs 12 cases: two batch sizes, two precisions, and three repeats.
Then run the complete inference matrix:

```bash
uv run lybench run "$PROFILE" --only inference
```

Each case is a new process. CUDA is synchronized around every timed request, and
model loading and warmup are reported or performed separately from measured
latency.

## 5. Run training

Run one model first:

```bash
uv run lybench run "$PROFILE" --only training --model yolo9t
```

Then run both configured models:

```bash
uv run lybench run "$PROFILE" --only training
```

Alternatively, execute inference and training together with no `--only` filter:

```bash
uv run lybench run "$PROFILE"
```

The harness times the complete public `model.train()` call. Dataloader,
augmentation, forward/backward, optimizer, and any trainer validation/checkpoint
work are therefore included. Case-owned checkpoints are removed after the result
has been written because `keep_checkpoints` is false.

## 6. Inspect the result

Every run prints its result path, for example:

```text
Results: /path/to/libreyolo_bench/results/20260824T120000Z-abc1234
```

Use that exact path:

```bash
uv run lybench summarize results/<run-id>
uv run lybench summarize results/<run-id> --format csv
```

Confirm the worker actually used CUDA:

```bash
uv run python -c 'import glob,json,sys; root=sys.argv[1]; print(sorted({json.load(open(p))["effective"].get("device") for p in glob.glob(root + "/cases/*/result.json")}))' results/<run-id>
```

The output should contain only `cuda` or `cuda:0`, not `cpu` or `mps`.

Important summary fields are:

- inference: median/p90/p95 request latency, images/second, and peak allocated and
  reserved CUDA memory;
- training: total seconds, seconds/epoch, effective end-to-end images/second, and
  peak CUDA memory; and
- status: `ok`, `unsupported`, `oom`, `failed`, or `interrupted`.

Full raw samples, effective settings, software/hardware inventory, and logs remain
under the run directory. Do not discard failed or OOM rows when comparing systems.

## 7. Make it a representative workload

`standard.yaml` is a stable hardware survey, but it deliberately uses LibreYOLO's
single sample image and the tiny `coco8` dataset. It is useful for repeatable model
and device comparisons, not for estimating production dataloader behavior or
accuracy.

For a representative benchmark, change the local workload:

```yaml
data:
  yaml: /absolute/path/to/data.yaml
  inference_source: /absolute/path/to/inference-images
  split: val

training:
  kwargs:
    epochs: 10
    workers: 8
```

Choose enough images and epochs that startup, validation, and checkpoint overhead
do not dominate. Keep the model list, input size, batch size, precision, dataset,
software lock, and warmup/iteration counts identical when comparing DGX Spark with
another NVIDIA system.

## Hardware notes

- Stop other GPU-heavy processes before a measured run and keep the system power
  mode and thermal conditions consistent.
- DGX Spark uses unified memory. Its PyTorch allocated/reserved CUDA memory does not
  represent all system memory pressure; inspect the host memory snapshots in
  `result.json` as well.
- A T4 normally has much less accelerator memory than DGX Spark. The committed T4
  profile starts conservatively at batch sizes 1 and 8. If a larger model reports
  `oom`, lower the batch size in a local profile; do not alter completed result
  rows.
- FP16 and FP32 are separate cases. Never combine their rows into one comparison.
- If a case reports `oom`, reduce the configured batch size in a new workload and
  treat it as a different benchmark. The harness intentionally does not retry with
  a smaller batch.
- `cuda_graph: false` is the baseline. Test CUDA graphs in a separate local
  workload (`cuda_graph: true`) and compare only models that report graph support.

For complete measurement semantics, see [the design document](design.md).
