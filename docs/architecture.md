# Architecture and code guide

TrainFit separates workload preparation, GPU measurements, configuration search and verification into independent modules.

![Repository map](figures/repository-structure.svg)

## Core modules

| Module | Responsibility |
|---|---|
| [cli.py](../src/trainfit/cli.py) | Command-line interface: inspect, prepare, benchmark, tune, verify. |
| [config.py](../src/trainfit/config.py) | Immutable workload identity, pinned model/data revisions, legal candidate grid, validation of microbatch divisibility. |
| [data.py](../src/trainfit/data.py) | Deterministic ordered token packing, train/validation manifests and SHA-256 checks. |
| [model.py](../src/trainfit/model.py) | Pretrained Pythia initialization and execution settings. |
| [train.py](../src/trainfit/train.py) | Token-normalized accumulated cross-entropy, finite-gradient validation and one AdamW update per effective batch. |
| [worker.py](../src/trainfit/worker.py) | Single-candidate process, warmup, synchronized timing, peak memory recording and distinct failure statuses. |
| [runner.py](../src/trainfit/runner.py) | Launch and bound isolated workers, validate immutable results and track failed or incomplete trials. |
| [horizon.py](../src/trainfit/horizon.py) | Predict latency, memory feasibility and probe cost from measured neighbors, select positive expected net savings. |
| [search.py](../src/trainfit/search.py) | Rank measured feasible candidates, implement tuning policies, write recommendations and independently verify them. |
| [results.py](../src/trainfit/results.py) | Environment metadata, hashes and atomic result serialization. |

## Experiment scripts

| Script | Purpose |
|---|---|
| [research_evaluation.py](../scripts/research_evaluation.py) | Serial, matched course evaluation controller; supports dry runs, stopping deadlines and baseline methods. |
| [reference_grid.py](../scripts/reference_grid.py) | Exhaustive long-measurement reference and predeclared manual comparator. |
| [recovery_baseline.py](../scripts/recovery_baseline.py) | Accelerate-based batch-size recovery with fixed effective batch and checkpoint mode. |
| [check_target.py](../scripts/check_target.py) | Pretrained Pythia sampled gradient and checkpoint checks. |
| [check_optimizer_update.py](../scripts/check_optimizer_update.py) | Separate optimizer-update diagnostic. |
| [learning_check.py](../scripts/learning_check.py) | Matched learning and held-out comparison from a verified recommendation. |
| [review_final_block.py](../scripts/review_final_block.py) | Audit one block and derive fair cost and regret comparisons. |
| [course_results.py](../scripts/course_results.py), [course_followup.py](../scripts/course_followup.py) | Aggregate and plot benchmark and follow-up experiments. |
| [course_replay.py](../scripts/course_replay.py) | Policy replay using archived reference trials; not fresh GPU runs. |
| [analyze_results.py](../scripts/analyze_results.py), [plot_style.py](../scripts/plot_style.py) | Result analysis and shared plotting palette. |

## Data and measurement flow

1. `prepare` writes ordered packed arrays and adjacent manifests. Each next-token loss is normalized by all valid targets in the effective batch, so the accumulation count changes without changing the intended objective.
2. `benchmark` or the comparison controller launches fresh candidate processes. Each worker initializes the same pretrained model and executes complete warmup and measured optimizer updates. CUDA synchronization bounds the timings.
3. The memory guard considers allocator reserve during warmup and measured execution. Budget rejections, OOMs, timeouts and worker failures remain recorded but do not rank as feasible candidates.
4. Horizon search uses measured candidates to choose its next probe. The chosen setting is based on measured feasible timings, not forecasts alone.
5. The comparison controller performs a separate sampled gradient check and independent fresh timing/memory verification. Short checks do not establish identical long-run learning.
6. The review scripts audit the records and summarize measured search cost, latency, memory and projected economic trade-offs. Training-path measurements are a separate experiment.

## Testing

| Test file | Coverage |
|---|---|
| [test_training.py](../tests/test_training.py) | Token packing, loss and gradient agreement, one optimizer step, nonfinite-gradient rejection, held-out evaluation. |
| [test_search_runner.py](../tests/test_search_runner.py) | Configuration validation, ranking, horizon decisions, worker isolation, failed probes, verification identity. |
| [test_research.py](../tests/test_research.py) | Baseline ordering, ablations, cost accounting, resume checks, evaluation aggregation. |

From the repository root:

```bash
uv sync --locked --python 3.12 --extra dev --extra baselines
.venv/bin/pytest -q
.venv/bin/ruff check .
.venv/bin/ruff format --check .
.venv/bin/python -m compileall -q src scripts tests
```

The course test suite passed 38 tests in a clean locked checkout. Unit-test timing fixtures exercise control flow; they are not GPU benchmark measurements.

## Experiment records

The [benchmark CSV](../results/benchmarks.csv), [follow-up results](../results/followup.json) and [measurement metadata](../results/measurement-metadata.json) contain the primary evaluation records. See [final findings](final-findings.md) for the end-to-end training comparison.
