# TrainFit

**Horizon-aware GPU configuration search for transformer fine-tuning**

Arshia Sangwan | NYU Tandon | High Performance Machine Learning | Fall 2026

![TrainFit project highlights](docs/figures/project-highlights.svg)

[Overview](#overview) | [Approach](#approach) | [Milestones](#milestones) | [Repository](#repository-structure) | [Getting started](#getting-started) | [Results](#results) | [Final findings](#final-findings)

## Overview

When fine-tuning a large language model on a GPU with limited memory, the choice of microbatch size and activation checkpointing determines how efficiently the hardware is used. A larger microbatch can improve utilization but requires more memory, whereas checkpointing reduces activation memory by recomputing intermediate values during the backward pass. The fastest configuration is not necessarily the largest one that fits.

TrainFit searches for a fast configuration within a specified GPU memory budget. Rather than profiling every possible combination, it estimates how much training time another measurement could save and stops when the expected benefit no longer outweighs its cost.

The project evaluates full-parameter fine-tuning of Pythia-410M and Pythia-1B on WikiText-103 using NVIDIA A100 GPUs on NYU Burst. Across the three primary workloads, TrainFit found the fastest measured feasible configuration with 60–72% less search time than exhaustive search. The largest improvement in optimizer-update speed was 1.30× over the fixed default, excluding tuning overhead.

## Approach

![TrainFit architecture showing the horizon scheduler, isolated GPU worker, measurement feedback, and independent verification](docs/figures/trainfit-architecture.png)

Read the diagram from left to right. In the center, the scheduler sends one setting to a fresh GPU worker and receives its measurement record. When the loop ends, the fastest measured setting within budget goes to independent verification.

### Fixed effective batch

TrainFit varies the microbatch size and activation checkpointing while holding the initial weights, training data, effective batch, precision and optimizer settings constant.

Given an effective batch of $N$ sequences and a microbatch size $b$, the number of accumulation steps is $N/b$. Each microbatch contributes its summed next-token loss divided by the total number of valid targets in the effective batch. AdamW then performs one optimizer update.

![Microbatch size and gradient accumulation](docs/figures/microbatch-and-accumulation.svg)

### Horizon-aware search

TrainFit starts with the smallest configured microbatch and uses previous measurements to estimate the latency, memory usage and cost of profiling untested configurations. Its next-probe score is

$$
A(c) = H\,w(c)\max(0,T_{best}-\widehat{T}(c)) - \widehat{C}(c)
$$

| Term | Meaning |
|---|---|
| $H$ | Number of planned optimizer updates |
| $T_{best}$ | Lowest measured update latency among feasible configurations |
| $\widehat{T}(c)$ | Predicted update latency for configuration $c$ |
| $w(c)$ | Memory feasibility weight between zero and one |
| $\widehat{C}(c)$ | Predicted time required to measure configuration $c$ |

A positive score indicates that the estimated future training savings exceed the cost of another profiling run. TrainFit measures the candidate with the highest positive score and updates its estimates. If no feasible configuration has been found, the search continues looking for one. Otherwise, it stops when no remaining candidate has a positive score.

The memory weight is a heuristic, not a calibrated probability. The final recommendation comes from measured feasible configurations, not predictions alone.

### Measurement and verification

Every candidate runs in a fresh process so that one trial's CUDA memory allocator does not affect another. Timing covers complete synchronized optimizer updates, including forward and backward computation, accumulation, finite-gradient validation and AdamW. Peak reserved memory is checked during warmup and measured execution. Over-budget configurations, out-of-memory errors, timeouts and worker failures are recorded separately.

The selected configuration undergoes an independent timing and memory check and a sampled gradient comparison. Longer learning runs are evaluated separately.

## Milestones

| Milestone | Status |
|---|---|
| Define training workloads and configuration search space | Completed |
| Implement deterministic data preparation and gradient accumulation | Completed |
| Implement isolated GPU profiling and memory checks | Completed |
| Develop horizon-aware configuration search | Completed |
| Evaluate against exhaustive search and batch reduction baselines | Completed |
| Analyze training horizons, random search and scheduler ablations | Completed |
| Evaluate learning behavior and end-to-end training time | Completed |
| Package reproducible experiments and document the implementation | Completed |

## Repository structure

![Repository structure](docs/figures/repository-structure.svg)

```text
TrainFit/
├── configs/                      # Workload and experiment configurations
│   ├── final/                    # Pythia model and sequence-length settings
│   ├── course_study.yaml         # Primary evaluation protocol
│   └── pythia410m_cpu_smoke.yaml # CPU smoke test
├── src/trainfit/
│   ├── cli.py                    # Command-line interface
│   ├── config.py                 # Workload and candidate definitions
│   ├── data.py                   # Token packing and data validation
│   ├── model.py                  # Model initialization
│   ├── train.py                  # Gradient accumulation and optimizer updates
│   ├── runner.py                 # Candidate process management
│   ├── worker.py                 # GPU timing and memory measurement
│   ├── horizon.py                # Horizon-aware scheduling
│   ├── search.py                 # Candidate ranking and verification
│   └── results.py                # Measurement records and metadata
├── scripts/                      # Baselines, validation and analysis
├── tests/                        # Unit and integration tests
├── results/                      # Benchmark data and experiment plots
├── docs/                         # Architecture, final findings and figures
├── pyproject.toml
└── uv.lock
```

The [architecture and code guide](docs/architecture.md) describes each module, evaluation script and test file.

## Getting started

### Environment

| Component | Configuration |
|---|---|
| Hardware | NVIDIA A100-SXM4-40GB (single GPU) |
| Platform | NYU Burst |
| Framework | PyTorch 2.9.1, CUDA 12.8, Transformers 4.57.3 |
| Python | 3.12 |
| Models | Pythia-410M, Pythia-1B |
| Dataset | WikiText-103 raw, ordered token sequences |
| Optimizer | AdamW, learning rate 2e-5, weight decay 0.01 |
| Precision | FP32, TF32 disabled |

### 1. Install

Install [uv](https://docs.astral.sh/uv/) and run these commands from a terminal with access to the repository.

```bash
git clone https://github.com/ArshiaSangwan/TrainFit.git
cd TrainFit
uv sync --locked --python 3.12 --extra dev --extra baselines
.venv/bin/pytest -q
.venv/bin/ruff check .
.venv/bin/ruff format --check .
```

The course test suite passed 38 tests in a clean locked environment.

### 2. Run a CPU smoke test

This downloads the pinned model and dataset, prepares a small token cache and runs a complete optimizer update on CPU.

```bash
.venv/bin/trainfit prepare \
  --config configs/pythia410m_cpu_smoke.yaml \
  --output data/wikitext-cpu-32 \
  --sequences 64 --cache-model

.venv/bin/trainfit benchmark \
  --config configs/pythia410m_cpu_smoke.yaml \
  --microbatch 1 --output runs/cpu-smoke
```

Data preparation requires internet access. Use a new output directory for each preparation or experiment. The packed data path must match the configuration.

### 3. Prepare the GPU workload

Before starting an allocation, prepare the model and data in Burst-accessible storage.

```bash
export HF_HUB_CACHE="${SCRATCH:?Set SCRATCH to Burst storage}/trainfit-1b-hub"

.venv/bin/trainfit prepare \
  --config configs/final/1b-512.yaml \
  --output data/final-1b-512 \
  --sequences 1600 --cache-model
```

The 1,600 sequences are sufficient for profiling. The planned horizon is an input to the scheduler, not the number of productive training updates executed by the comparison controller.

### 4. Preview and run the comparison

The GPU experiments require an authorized NYU Burst allocation with one visible CUDA GPU and an approved course partition. Use the same model cache inside the allocation. Set `TRAINFIT_STOP_EPOCH` to a future Unix timestamp several minutes before the allocation expires.

To inspect the protocol without launching workers, run:

```bash
.venv/bin/python scripts/research_evaluation.py \
  --config configs/final/1b-512.yaml --memory-budget-gb 20 \
  --methods horizon random-k reference recovery-on recovery-both default \
  --horizon-updates 1000 --seed 42 --policy-seed 0 --random-probes 3 \
  --skip-extra-410m --dry-run --output runs/1b-512
```

Inside the allocation:

```bash
: "${TRAINFIT_STOP_EPOCH:?Set a cutoff before allocation expiry}"
export HF_HUB_CACHE="${SCRATCH:?Set SCRATCH to Burst storage}/trainfit-1b-hub"

.venv/bin/python scripts/research_evaluation.py \
  --config configs/final/1b-512.yaml --memory-budget-gb 20 \
  --methods horizon random-k reference recovery-on recovery-both default \
  --horizon-updates 1000 --seed 42 --policy-seed 0 --random-probes 3 \
  --skip-extra-410m --stop-epoch "$TRAINFIT_STOP_EPOCH" \
  --output runs/1b-512

.venv/bin/python scripts/review_final_block.py \
  --run runs/1b-512 --output runs/1b-512-reviewed
```

The comparison controller includes the independent numerical and performance checks. For a short-horizon run, use `--methods horizon --horizon-updates 50`, omit the random-search flags and choose a new output directory.

### Workload configurations

| Model | Sequence length | Memory budget | Effective batch | Attention | Config |
|---|---:|---:|---:|---|---|
| Pythia-1B | 512 | 20 GB | 16 | SDPA | [1b-512.yaml](configs/final/1b-512.yaml) |
| Pythia-410M | 1024 | 20 GB | 8 | Eager | [410m-1024.yaml](configs/final/410m-1024.yaml) |
| Pythia-1B | 1024 | 26 GB | 8 | SDPA | [1b-1024.yaml](configs/final/1b-1024.yaml) |

For another workload, prepare the data directory specified in its YAML file and use the corresponding memory budget. The [evaluation protocol](configs/course_study.yaml) records the primary experimental settings.

### Command reference

| Command | Purpose |
|---|---|
| `trainfit inspect --output environment.json` | Record the environment |
| `trainfit prepare --help` | Download and pack data |
| `trainfit benchmark --help` | Measure a single configuration |
| `trainfit tune --help` | Search for a feasible configuration |
| `trainfit verify --help` | Verify the recommendation using matching correctness evidence |

Activate the virtual environment or prefix these commands with `.venv/bin/`. For the standalone tuning command, specify `--promotion-policy horizon --horizon-updates 1000` to use horizon-aware search; the default is the top-k policy. A standalone tuning recommendation is not independently verified until the verification step succeeds.

## Results

### Baselines

All methods use the same effective batch, memory budget and workload within each comparison. Batch reduction uses Accelerate's executable-batch-size recovery with a descending sequence of legal batch divisors. On a memory failure or budget rejection, it tries the next smaller microbatch.

| Method | Description | CLI identifier |
|---|---|---|
| Fixed default | Microbatch 1 with activation checkpointing disabled; no configuration search. | `default` |
| Exhaustive search | Measure every microbatch and checkpointing combination, then select the fastest measured feasible setting. | `reference` |
| Batch reduction (checkpoint on) | Start with the largest microbatch and reduce it until it fits, keeping checkpointing enabled throughout. | `recovery-on` |
| Batch reduction (both modes) | Run batch reduction independently with checkpointing off and on; compare the two feasible selections and choose the faster one. | `recovery-both` |
| Random search | Measure a seeded random subset of configurations, including the shared starting configuration, and choose the fastest feasible one measured. | `random-k` |
| Top-k search | Screen the candidate grid, then measure the highest-ranked configurations with a longer timing window. | `top-k` |
| TrainFit | Select measurements based on the planned training horizon, estimated performance gain, memory feasibility and probe cost. | `horizon` |

The recovery implementation is in [recovery_baseline.py](scripts/recovery_baseline.py). Unlike exhaustive search, each batch reduction pass stops at its first feasible size rather than evaluating all feasible sizes.

### Configuration search

TrainFit found the same fastest measured feasible configuration as exhaustive search in all three primary workloads.

![Search time comparison](docs/figures/search-time-comparison.svg)

| Workload | TrainFit (s) | Exhaustive (s) | Checkpoint-on batch reduction (s) | Both-mode batch reduction (s) | Reduction vs exhaustive |
|---|---:|---:|---:|---:|---:|
| 1B, 512, 20 GB | 169.17 | 470.28 | 131.65 | 316.64 | 64.0% |
| 410M, 1024, 20 GB | 105.84 | 266.62 | 35.16 | 102.38 | 60.3% |
| 1B, 1024, 26 GB | 140.62 | 499.30 | 63.33 | 185.97 | 71.8% |

Search time includes candidate setup, warmup, measured updates and failed attempts. Independent verification and productive training are excluded.

Checkpoint-on batch reduction finds the same configurations as TrainFit sooner on the two 1B workloads. For Pythia-410M, it selects a slower configuration with a fresh latency of 1.787 seconds per update. Both-mode batch reduction matches the fastest measured settings on all three workloads and remains competitive in search time.

### Training performance

| Model | Length | Budget | Microbatch | Accumulation | Checkpointing | Seconds/update | Targets/s | Peak reserved GiB |
|---|---:|---:|---:|---:|---|---:|---:|---:|
| 1B | 512 | 20 GB | 4 | 4 | On | 3.430 | 2,383 | 17.551 |
| 410M | 1024 | 20 GB | 2 | 4 | Off | 1.573 | 5,198 | 13.666 |
| 1B | 1024 | 26 GB | 8 | 1 | On | 3.371 | 2,421 | 22.088 |

The memory budget is specified in decimal GB, while peak allocator reserve is reported in binary GiB. All three selected configurations fit their respective budgets.

![Optimizer update latency](docs/figures/optimizer-update-latency.svg)

### Training horizon and scheduler ablation

With a 50-update horizon, TrainFit kept microbatch one without checkpointing for each primary workload. Longer horizons justified further measurements and resulted in faster configurations.

![Training horizon and profiling effort](docs/figures/training-horizon.svg)

For Pythia-1B at a sequence length of 512 and a 250-update horizon, all four scheduler variants selected microbatch four with checkpointing enabled. The complete scheduler used two probes and 149.80 seconds, compared with ten probes and 455.77 seconds without economic stopping.

![Scheduler ablation](docs/figures/scheduler-ablation.svg)

The full scheduler reduced search time by 67.1% relative to the no-stopping variant. Removing memory feasibility weighting also increased the number of over-budget measurements.

### Random search

In six paired GPU comparisons, TrainFit selected a faster training configuration than three-probe random search. Random search sometimes spent less time profiling.

![Paired random search comparison](docs/figures/random-search-comparison.svg)

### End-to-end training

Two Pythia-410M runs each completed 250 optimizer updates and processed 2,046,000 target tokens.

![End-to-end training time](docs/figures/end-to-end-training-time.svg)

TrainFit saved 35.45 seconds (7.62%) during training and evaluation. However, the additional setup and verification cost made the complete run 36.14 seconds (6.38%) longer than the fixed default. This comparison demonstrates the importance of accounting for tuning overhead when training is short.

### Learning behavior

| Model | Updates | Absolute held-out loss difference | Tolerance |
|---|---:|---:|---:|
| Pythia-1B | 100 | 0.000775 | 0.001 |
| Pythia-410M | 100 | 0.008461 | 0.001 |
| Pythia-410M | 250 | 0.007773 | 0.001 |

![Held-out loss difference](docs/figures/learning-loss-difference.svg)

The sampled gradient checks passed, but the 410M learning comparisons exceeded the loss tolerance. The 100-update discrepancy was reproduced on a second A100 node, while two runs with the same microbatch size produced identical learning trajectories. A fixed effective batch alone does not guarantee identical numerical behavior across execution configurations.

### Experimental records

| File | Contents |
|---|---|
| [benchmarks.csv](results/benchmarks.csv) | Search time, update latency, throughput, memory and verification |
| [measurement-metadata.json](results/measurement-metadata.json) | Model revisions, workload and hardware settings |
| [followup.json](results/followup.json) | Horizon sweeps, live ablations and repeated comparisons |
| [replay-summary.json](results/replay-summary.json) | Search-policy analysis using archived trial measurements |
| [learning-comparison.json](results/learning-comparison.json) | 1B learning and validation history |
| [Final findings](docs/final-findings.md) | End-to-end timings, learning results and experiment records |

The [results directory](results/) also contains detailed memory-throughput, projected-cost and learning plots. Trace replay and projected costs are separate from live GPU measurements.

## Final findings

TrainFit reduces the cost of discovering fast, memory-feasible configurations by considering how much training remains. The results show that a small number of carefully selected measurements can find the same configuration as exhaustive search. The ablation study demonstrates how memory weighting and economic stopping reduce unnecessary profiling.

The practical batch reduction baselines remain competitive, and the cost of tuning does not always pay off during short training runs. The numerical experiments also show that passing a sampled gradient check does not guarantee equivalent longer-run learning. The conclusions are limited to the measured single-GPU FP32 Pythia workloads and candidate grids.

[Detailed final findings](docs/final-findings.md) | [Architecture and code guide](docs/architecture.md) | [Pythia](https://huggingface.co/EleutherAI) | [WikiText-103](https://huggingface.co/datasets/Salesforce/wikitext)
