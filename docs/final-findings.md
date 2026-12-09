# Final findings

## Search and training performance

The [benchmark results](../results/benchmarks.csv) cover three Pythia workloads on an NVIDIA A100-SXM4-40GB. TrainFit selected the fastest measured configuration within the memory budget in each workload. Compared with exhaustive search, it reduced profiling time by 60.3% to 71.8%.

## End-to-end training

The Pythia-410M experiment compared two runs of 250 optimizer updates, each processing 2,046,000 target tokens. Both passed sampled gradient and memory checks.

![End-to-end training time](figures/end-to-end-training-time.svg)

| Configuration | Setup and verification (s) | Training and evaluation (s) | Total (s) |
|---|---:|---:|---:|
| Fixed default | 101.15 | 465.41 | 566.56 |
| TrainFit | 172.74 | 429.96 | 602.70 |

TrainFit saved 35.45 seconds during training and evaluation. The additional setup and verification cost of 71.59 seconds made the total run 36.14 seconds longer. These measurements show why the training horizon matters when deciding whether to tune.

## Learning behavior

The absolute held-out loss difference at 100 and 250 updates was 0.008461 and 0.007773, respectively, compared with the recorded tolerance of 0.001. A sampled gradient check is not a guarantee of identical learning over a longer run.

![Held-out loss differences](figures/learning-loss-difference.svg)

## Experiment records

- [Primary benchmark measurements](../results/benchmarks.csv)
- [Hardware and workload metadata](../results/measurement-metadata.json)
- [Horizon, ablation and learning experiments](../results/followup.json)
- [Policy replay results](../results/replay-summary.json)

The 250-update timing and loss summary above is from the recovered NYU Burst job 56438, as verified by the project author. The raw archive is retained separately; the earlier follow-up JSON does not contain those recovered training paths.
