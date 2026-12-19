# Week 10 — Does separate error correction help?

**The pilot favored auto on p95 for all three filters.** The proposed adaptive policy changed decisions and preserved pixel correctness, but it missed the primary latency objective on this workload. Keep auto as the reference. This is a development run on one laptop, not a held-out study.

## What ran

The [scheduler](../../src/batch.cpp) and [uncertainty model](../../src/uncertainty.hpp) implement the [Week 9 proposal](../week9/README.md). The new modes are opt-in. The original --benchmark and four original batch policies remain available.

| Mode | Score in milliseconds |
|---|---|
| auto | Predicted wait + service, including GPU transfers |
| adaptive | Base + 0.5 × wait margin + 0.5 × post-start margin |
| wait-only | Base + 0.5 × wait margin |
| work-only | Base + 0.5 × post-start margin |
| total-error | Base + 0.5 × total error margin, grouped by both state and resolution |

The CPU wins when its score is at most 1.05 times the GPU score. The weights are starting values, with no tuning on the pilot. All modes retain the same underlying three calibration groups and 80/20 service update. Only the correction uses four size groups.

Each device learns from successful dispatches in the current operation and batch. The errors are actual wait minus predicted wait, time from worker start to completion minus predicted service, and actual latency minus the base estimate. Warm-ups and CUDA retries do not supply correction samples. An unpaired calibration or unavailable GPU keeps adaptive jobs on CPU.

Each history holds the last 128 signed errors. The margin is the nonnegative part of the nearest-rank 90th percentile. State codes are 0 for idle, 1 for active alone, 2 for one or two pending jobs, and 3 for three or more pending. Idle devices receive zero separate wait correction. Resolution cutoffs by pixel count are 640 × 480, 1280 × 720 and 1920 × 1080. Each bucket needs 32 samples. Otherwise the model uses the device-wide history for this operation or zero if that too is cold. After a gap of more than 256 completed jobs, the affected history expires. Short demos generally exercise only the cold path.

The new CSV fields keep the original estimates separate from adjusted scores. Age counts completed jobs since the last sample. A cold source also represents unused components. The decision timer starts inside the scheduler lock and stops before insertion. It excludes time waiting for the lock and learning during completion. These scores are heuristics, not latency guarantees.

## Reproduce or verify

In Ubuntu, from the project root with the CUDA build ready, use a fresh destination for each run.

```bash
python3 research/week10/check.py research/week10/pilot
app=./build/gpu/heteroflow
"$app" --calibrate build/study.csv
"$app" --batch demo/inputs build/try-adaptive sobel adaptive build/study.csv
"$app" --benchmark-adaptive build/study.csv build/study-results
python3 research/week10/check.py build/study-results
```

[The checker](check.py) replays completions in CSV order up to the recorded count at each decision, checks margins, score arithmetic, routing, matched resolution orders, throughput and p95. The replay targets the 240-job benchmark. A separate [unit test](../../tests/uncertainty_test.cpp) covers expiry beyond 256 completions.

## Development pilot

The CPU and GPU used four OpenMP workers and the existing CUDA kernels. Each run uses 240 images drawn by repeating the original 24 synthetic input buffers ten times, shuffled with seeds 1001–1005. Five policies rotate their execution order. Three filters × five policies × five trials × 240 jobs = 18,000 outputs. Each was checked against the single-threaded CPU reference. The eight-job window controls outstanding processing. The benchmark retains completed images for validation after timing. File I/O is excluded.

| Filter | Auto images/s | Adaptive images/s | Auto p95 (ms) | Adaptive p95 (ms) | Adaptive routes changed out of 1,200 |
|---|---:|---:|---:|---:|---:|
| Grayscale | 699.2 | 666.5 | 21.121 | 26.086 | 151 |
| Gaussian blur | 481.7 | 480.0 | 33.676 | 35.119 | 127 |
| Sobel | 488.1 | 439.3 | 32.989 | 35.189 | 86 |

Values are medians of five per-run metrics. A change compares the adjusted decision to unadjusted scores at that same decision point. A full auto run has a different queue history. The [raw jobs](pilot/jobs.csv), [run summaries](pilot/runs.csv) and [calibration](pilot/calibration.csv) cover all five policies.

The next question is whether positive margins overcorrect when wait and processing errors cancel. Compare the sign and correlation of errors, the frequency of pooled estimates and the effect of splitting the base resolution groups. Freeze separate test traces before tuning. The independent-arrival generator, refresh experiments, matched memory budgets, additional prior-work baselines and multi-machine evaluation remain future experiments.
