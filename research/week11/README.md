# Week 11 — Scheduling mixed-size bursts

## Results

**Keep auto for general use.** Ready improved the median performance of grayscale and Sobel over Week 10 adaptive in stage two, but blur regressed. No stage-two paired p95 interval against auto excluded zero. The Week 9 grayscale objective remains unmet.

### Stage one

Median of ten runs. Each cell gives throughput in images/s followed by p95 latency in ms. Higher throughput and lower p95 are preferable.

| Operation | auto | adaptive | total-error | split | balanced |
|---|---:|---:|---:|---:|---:|
| Grayscale | 951.4 / 16.53 | 928.6 / 15.55 | 891.0 / 16.55 | 876.0 / 17.29 | 883.3 / 17.39 |
| Blur | 624.1 / 26.66 | 565.6 / 28.99 | 570.6 / 27.71 | 595.9 / 28.36 | 566.6 / 28.15 |
| Sobel | 347.0 / 48.47 | 349.0 / 52.77 | 359.7 / 46.82 | 368.2 / 47.44 | 363.6 / 45.04 |

[Stage one results](stage1/runs.csv) and [job decisions](stage1/jobs.csv)

### Stage two

| Operation | auto | adaptive | total-error | balanced | ready |
|---|---:|---:|---:|---:|---:|
| Grayscale | 908.2 / 16.40 | 808.7 / 18.66 | 762.0 / 18.22 | 854.5 / 16.53 | 883.4 / 16.87 |
| Blur | 576.7 / 24.67 | 567.5 / 26.30 | 556.7 / 27.49 | 557.3 / 26.87 | 556.5 / 28.83 |
| Sobel | 377.9 / 44.65 | 360.7 / 47.92 | 369.6 / 45.45 | 351.9 / 43.21 | 380.2 / 45.16 |

[Stage two results](stage2/runs.csv) and [job decisions](stage2/jobs.csv)

Ready reassigned 2,958 of its 7,200 jobs across devices. The cross-device move count says how often the mechanism activated, not how many decisions helped. All 72,000 outputs across both stages matched the reference. They represent repeated processing of synthetic inputs, not 72,000 distinct images.

### Paired p95 changes for ready

These are geometric mean changes and exploratory 95% intervals. Negative change means faster tail response.

| Operation | vs adaptive | vs auto |
|---|---:|---:|
| Grayscale | −6.99% [−18.14%, +5.79%] | −1.83% [−13.70%, +7.68%] |
| Blur | +8.53% [−0.67%, +18.18%] | +8.12% [−0.95%, +17.34%] |
| Sobel | −6.26% [−11.76%, −0.12%] | −1.73% [−10.58%, +8.67%] |

The Sobel comparison against adaptive is promising but marginal before adjustment for multiple comparisons. This is a two-stage development experiment. It cannot establish a general win. The benchmark uses a closed window on one laptop, predecoded data and a new calibration for each stage. It measures enqueue to completion and excludes disk I/O. A confirmatory study should freeze the policy, use independent arrival times, include real inputs, and account for any delay before admission. Do not pick the winning mode after observing the test trace.

## How the policies differ

Week 10's adaptive policy added half of each positive p90 error to the predicted finish time. In the Week 10 pilot, auto predicted about 1.28 ms of CPU processing for both 720p and 1080p grayscale images (median estimates), while median measured times were 0.87 and 1.93 ms. A large correction learned from one resolution can distort a short job's score.

* **split** gives 720p and 1080p separate moving averages. Initialize the 720p bucket by interpolating the 320 × 240 and 1920 × 1080 calibration anchors by pixel count. If the small pair is missing, use the medium calibration. A missing medium pair keeps the group on CPU.
* **balanced** starts from split. Add the smaller of 10% of estimated finish time or one eighth of the sum of wait and processing margins. After finishing a job, a worker with no local work can take a pending job if its own estimated service time multiplied by 1.05 is below the estimated finish time on the original lane.
* **ready** uses the same initial assignment as balanced. After a completion, if at least two jobs are waiting, consider the oldest three across the queues. Pick the job with the highest estimated ratio of other-device service time to this device's service time. When the oldest has been passed over twice as head, select it next. This replaces the idle-only move rule. It changes the order within a queue as well as allowing reassignment across queues.

Both new adaptive modes leave running jobs untouched, retain the original input for CUDA recovery and keep at most eight jobs in flight. Initial scores remain in the log. The backend field identifies the final device. Cross-device moves use moved_to_cpu or moved_to_gpu. These jobs update the executing device's service estimate, but their mixed queue history is excluded from uncertainty training. The decision timer covers initial assignment only. Use throughput and completion latency to account for subsequent scheduling costs.

## Experiment design

Each stage uses a fresh calibration, five policies, three filters and ten paired trials of 240 images. The same 24 synthetic buffers are reused ten times per run. We shuffle resolution order with seeds 11001–11010 in stage one and 12001–12010 in stage two. The run order rotates so every policy runs twice in each position. All filters use the same four CPU workers and CUDA implementation. The executable checks every image against the single-threaded reference and rejects device failures during benchmarking.

Stage one compares auto, adaptive, total-error, split and balanced. Only 17 of 7,200 balanced jobs moved. Its paired p95 intervals versus auto all included zero. This motivated the second stage, replacing split with ready and retaining balanced as a control. Compare policies within a stage. Absolute speeds vary between calibrations.

The [analysis](compare.py) verifies per-job correction histories, score arithmetic, initial versus final placement, matched size order, throughput and p95. We report the median of ten runs per policy. For uncertainty, we separately calculate the geometric mean of per-seed ratios and percentile bootstrap intervals from 10,000 paired resamples. The ratio of two medians and the geometric mean of paired ratios can differ. Intervals are exploratory, unadjusted for multiple comparisons and conditional on this machine and workload.

## Reproduce

Run from the project root in Ubuntu after the Release CUDA build. Use new directories on repeat runs.

```bash
app=./build/gpu/heteroflow
"$app" --calibrate build/stage1.csv
"$app" --benchmark-compare build/stage1.csv build/stage1
python3 research/week11/compare.py build/stage1
"$app" --calibrate build/stage2.csv
"$app" --benchmark-ready build/stage2.csv build/stage2
python3 research/week11/compare.py build/stage2
"$app" --batch demo/inputs build/ready-demo sobel ready build/stage2.csv
```

The small demo checks the CLI. Learning requires a longer batch. To verify the saved measurements directly, use the same Python commands with research/week11/stage1 and research/week11/stage2 as the folders.
