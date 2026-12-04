# TrainFit

TrainFit finds a microbatch size and activation checkpoint setting for full-parameter transformer fine-tuning under a GPU memory budget. It measures complete optimizer updates while holding the starting weights, ordered data, effective batch, precision, and AdamW settings fixed.

Arshia Sangwan. Solo project for NYU High Performance Machine Learning. AI tools assisted development.

## How it works

TrainFit packs WikiText-103 into fixed-length token sequences without padding. Each microbatch contributes its summed next-token loss divided by the total valid targets in the effective batch. AdamW steps once after accumulation.

The scheduler first measures the smallest configured microbatch. It uses previous trials to estimate update time, peak reserved memory, and measurement cost. It runs the next configuration with the highest positive score.

```text
planned updates × estimated feasibility × estimated savings per update − probe cost
```

The estimate guides the search. Each candidate runs in its own process, and the final choice comes from measurements. TrainFit checks the selected configuration's gradients and repeats its timing and memory measurements in a new process. A warmup memory rejection, physical OOM, timeout and worker failure each leave a distinct status in the trial record. Only feasible measurements enter ranking.

## Results

These are fresh FP32 measurements on an NVIDIA A100-SXM4-40GB with PyTorch 2.9.1 and CUDA 12.8. Each row uses its own fixed workload. The memory limit is in decimal GB, and observed peak allocator reserve is in GiB.

| Pythia model | Sequence length | Budget | Microbatch and checkpoint | Seconds per update | Useful targets/s | Reserved GiB |
|---|---|---|---|---|---|---|
| 1B | 512 | 20 GB | 4, on | 3.430 | 2,383 | 17.551 |
| 410M | 1024 | 20 GB | 2, off | 1.573 | 5,198 | 13.666 |
| 1B | 1024 | 26 GB | 8, on | 3.371 | 2,421 | 22.088 |

All three adaptive searches matched their measured exhaustive winners. At length 512 the 1B search used three of ten probes and 169.17 seconds of search time. The exhaustive run used 470.28 seconds. Checkpoint-on recovery reached the same choice in 131.65 seconds.

For 410M at length 1024, TrainFit and combined recovery both chose microbatch two with checkpointing off in all three independent comparisons. TrainFit chose a faster setting than checkpoint-on recovery in each block. Search took about 72 seconds longer than checkpoint-on recovery, at the median.

| Workload seed | TrainFit search (s) | Combined recovery search (s) | Exhaustive search (s) |
|---|---:|---:|---:|
| 42 | 105.84 | 102.38 | 266.62 |
| 123 | 108.18 | 119.41 | 260.79 |
| 456 | 107.68 | 105.87 | 257.70 |

A separate 1B sweep measured one probe at 50 planned updates, two at both 250 and 500, and three at 1,000. The 50-update run kept the smallest microbatch with checkpointing off. The three longer inputs selected microbatch four with checkpointing on. In six paired GPU runs, TrainFit selected a faster setting than three-probe random search. The random baseline sometimes spent less time profiling. [Horizon sensitivity](results/d1-horizon-sensitivity.png), [paired random search](results/random-paired-latency.png).

At length 1024 and a 26 GB budget, the 1B model used one probe at 50 planned updates and kept microbatch one without checkpointing. At 1,000 updates it used two probes and switched to microbatch eight with checkpointing. [26 GB horizon comparison](results/e7-horizon-sensitivity.png).

At 250 planned updates, four independent runs on one A100 selected microbatch four with checkpointing on. The full scheduler used two probes and 150 seconds of search. Removing the feasibility weight used eight probes and 306 seconds. Removing the probe-cost term used three probes and 166 seconds. Without the stopping rule, it used ten probes and 456 seconds.

![Search time and probe counts for the four live scheduler variants](results/d1-live-ablations.png)

The separate 100-update learning checks used the same starting weights, data and 64 held-out sequences within each pair. The final held-out loss difference was 0.000775 for 1B and 0.008461 for 410M. The latter exceeded the 0.001 threshold even though the selected configuration passed the short gradient check. A second A100 node exactly reproduced the 410M loss trajectories for both microbatch sizes at the same seed. Two separate runs with the original microbatch size agreed exactly. [1B loss curves](results/learning-behavior.png), [410M loss curves](results/learning-behavior-410m.png).

[Benchmark table](results/benchmarks.csv), [memory and throughput](results/memory-throughput.png), [projected cost](results/projected-cost.png), [search cost and regret](results/search-regret.png), [policy replay summary](results/replay-summary.json), [measurement metadata](results/measurement-metadata.json).

## Milestones

| Milestone | Status |
|---|---|
| Fixed-batch Pythia training and deterministic WikiText packing | Complete |
| Isolated CUDA timing, memory budgeting and verification | Complete on the tested A100 workloads |
| Horizon-aware selection and independent baseline comparisons | Complete for the three reported workloads |
| Paired 100-update learning checks | Complete for two workloads with different outcomes |
| Longer learning and other accelerator families | Open |

## Run

Use Python 3.12 and [uv](https://docs.astral.sh/uv/) to install the locked environment.

```bash
uv sync --locked --python 3.12 --extra dev --extra baselines
.venv/bin/pytest -q
```

For a small CPU smoke run, cache the model and prepare a short ordered WikiText prefix.

```bash
.venv/bin/trainfit prepare --config configs/pythia410m_cpu_smoke.yaml \
  --output data/wikitext-cpu-32 --sequences 64 --cache-model
.venv/bin/trainfit benchmark --config configs/pythia410m_cpu_smoke.yaml \
  --microbatch 1 --output runs/cpu-smoke
```

For the A100 experiment, prepare the model and data in Burst-accessible storage before starting the GPU run.

```bash
HF_HUB_CACHE="$SCRATCH/trainfit-1b-hub" .venv/bin/trainfit prepare \
  --config configs/final/1b-512.yaml --output data/final-1b-512 \
  --sequences 1600 --cache-model
```

In an allocated NYU Burst terminal, set `TRAINFIT_STOP_EPOCH` to a Unix timestamp several minutes before the allocation ends. The comparison uses an offline cache, serial workers, and a fresh output directory.

```bash
.venv/bin/python scripts/research_evaluation.py \
  --config configs/final/1b-512.yaml --memory-budget-gb 20 \
  --methods horizon random-k reference recovery-on recovery-both default \
  --horizon-updates 1000 --seed 42 --policy-seed 0 --random-probes 3 \
  --skip-extra-410m --stop-epoch "$TRAINFIT_STOP_EPOCH" --output runs/1b-512

.venv/bin/python scripts/review_final_block.py \
  --run runs/1b-512 --output runs/1b-512-reviewed
```

Use `--methods horizon --horizon-updates 50` for the short run and omit the random-policy flags. Choose a new output directory. Model weights and token caches are downloaded separately. [Pythia](https://huggingface.co/EleutherAI), [WikiText-103](https://huggingface.co/datasets/Salesforce/wikitext).

## Repository

| Path | Contents |
|---|---|
| [src/trainfit](src/trainfit/) | CLI, token packing, optimizer updates, timing and search |
| [configs](configs/) | Pinned workloads and candidate grids |
| [scripts](scripts/) | Baselines, learning checks and result analysis |
| [tests](tests/) | Training and search correctness |
| [results](results/) | Measurement summaries and figures |
