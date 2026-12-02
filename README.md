# TrainFit

TrainFit finds a microbatch size and activation checkpoint setting for full-parameter transformer fine-tuning under a GPU memory budget. It measures complete optimizer updates on Pythia and WikiText-103 while keeping the effective batch, starting weights, data order, precision, and AdamW settings fixed.

Arshia Sangwan. Solo project for NYU High Performance Machine Learning. AI tools assisted development.

## How it works

TrainFit packs the dataset into fixed-length sequences without padding. A microbatch contributes its summed next-token loss divided by the total valid targets in the effective batch. The optimizer steps once after accumulation.

The horizon-aware scheduler first measures a small microbatch. It uses measured trials to forecast update latency, peak reserved memory, and probe cost for the remaining settings. For each setting, it estimates the value of a probe as

```text
remaining updates × feasibility weight × estimated time saved per update − probe cost
```

It measures the highest positive score, updates the forecasts, and stops when no probe has a positive score. Each trial runs in a fresh process. The recommendation is a measured setting, and the comparison driver checks sampled gradients and repeats the selected setting independently.

## Results

The measurements below use one NVIDIA A100-SXM4-40GB on NYU Burst, PyTorch 2.9.1, CUDA 12.8, and FP32. The budget uses decimal GB. Reserved memory is the greater of the warmup and timed allocator peaks, reported in GiB.

| Workload | Budget | Method | Microbatch / checkpoint | s/update | Useful targets/s | Reserved GiB |
|---|---|---|---|---|---|---|
| Pythia-1B, length 512 | 20 GB | Horizon-aware | 4 / on | 3.430 | 2,383 | 17.551 |
| Pythia-410M, length 1024 | 20 GB | Horizon-aware | 2 / off | 1.568 | 5,220 | 13.666 |
| Pythia-1B, length 1024 | 26 GB | Exhaustive reference | 8 / on | 3.368 | 2,422 | 22.088 |

With 1,000 planned updates on 1B at length 512, TrainFit found the exhaustive winner in three probes and spent 169.17 seconds searching. The exhaustive search tried ten settings and spent 470.28 seconds. Checkpoint-on recovery found the same setting in 131.65 seconds. With 50 planned updates, TrainFit tried one setting and kept microbatch one with checkpointing off. The horizon plot combines measured search and verification costs with projected training time. [Horizon plot](results/horizon-contrast.png)

On 410M at length 1024, the horizon-aware recommendation reduced fresh update latency by 11.9% relative to checkpoint-on recovery. The adaptive search took 110.50 seconds and recovery took 36.01 seconds. The 410M reference audit was interrupted. The 26 GB row reports the completed reference only.

A matched 100-update 1B run processed 817,600 useful targets per configuration and evaluated 64 held-out sequences. The final held-out loss differed by 0.000775. Longer learning behavior and transfer to other accelerators remain open.

[Benchmark table](results/benchmarks.csv), [memory and throughput](results/memory-throughput.png), [loss curves](results/learning-behavior.png), and [measurement metadata](results/measurement-metadata.json).

## Milestones

| Milestone | Status |
|---|---|
| Deterministic WikiText-103 packing and fixed-batch Pythia training | Complete |
| Isolated CUDA timing, memory guard, and independent recommendation verification | Complete |
| Horizon-aware search and comparison with checkpoint-aware recovery | Measured on A100 |
| Matched longer training run | Complete for 1B at 100 updates |
| Wider hardware and precision evaluation | Open |

## Run

Use Python 3.11 to 3.13 and install uv. [Installation guide](https://docs.astral.sh/uv/)

```bash
uv sync --locked --extra dev --extra baselines
.venv/bin/pytest -q
```

Prepare the pinned dataset and model in accessible Burst storage before allocating a GPU. This example takes an ordered prefix of WikiText-103.

```bash
HF_HUB_CACHE="$SCRATCH/trainfit-1b-hub" .venv/bin/trainfit prepare \
  --config configs/final/1b-512.yaml --output data/final-1b-512 \
  --sequences 1600 --cache-model
```

From an allocated NYU Burst terminal, set `TRAINFIT_STOP_EPOCH` to a Unix timestamp several minutes before the allocation ends. Use a fresh output directory. The driver runs the methods serially and saves evidence to persistent storage.

```bash
.venv/bin/python scripts/research_evaluation.py \
  --config configs/final/1b-512.yaml --memory-budget-gb 20 \
  --methods horizon recovery-on default reference recovery-both \
  --horizon-updates 1000 --seed 42 --skip-extra-410m \
  --stop-epoch "$TRAINFIT_STOP_EPOCH" --output runs/1b-512

.venv/bin/python scripts/review_final_block.py \
  --run runs/1b-512 --output runs/1b-512-reviewed
```

To repeat the short-horizon experiment, use `--methods horizon --horizon-updates 50` and a fresh output directory.

## Repository

| Path | Contents |
|---|---|
| [`src/trainfit/`](src/trainfit/) | CLI, packing, optimizer update, isolated profiling, search and verification |
| [`configs/`](configs/) | Pinned Pythia and WikiText-103 workloads |
| [`scripts/`](scripts/) | Reference, recovery, comparison, numerical checks and learning evaluation |
| [`tests/`](tests/) | Accumulation, checkpointing, optimizer updates, isolation and selection tests |
| [`results/`](results/) | Archived measurement summaries and figures |

Download the EleutherAI models and prepare the WikiText-103 token cache before running the experiments. [Pythia](https://huggingface.co/EleutherAI), [WikiText-103](https://huggingface.co/datasets/Salesforce/wikitext).
