# Native high-resolution images and GPU queue congestion

**The dynamic threshold did not reliably improve Gaussian blur on both collections.** Keep `auto` for general use. DIV2K showed a small median improvement over `guarded`. On the larger NASA images the GPU wait increased and throughput fell. Results are too variable to claim a general gain or loss.

## Gaussian blur measurements

Medians of eight paired runs per policy. The first p95 is latency for all jobs, the second is queue wait for jobs processed on GPU. Lower times and higher throughput are preferable.

| Dataset | Policy | Images/s | Latency p95 (ms) | GPU wait p95 (ms) | GPU to CPU moves |
|---|---|---:|---:|---:|---:|
| DIV2K | auto | 550.7 | 19.00 | 14.88 | 0 |
| DIV2K | ready | 536.7 | 17.80 | 13.46 | 195 |
| DIV2K | guarded | 542.8 | 18.08 | 14.67 | 141 |
| DIV2K | dynamic | 547.8 | 17.60 | 14.41 | 113 |
| NASA | auto | 153.0 | 74.51 | 58.19 | 0 |
| NASA | ready | 152.6 | 71.48 | 56.31 | 171 |
| NASA | guarded | 131.8 | 100.02 | 69.73 | 76 |
| NASA | dynamic | 126.3 | 95.28 | 75.08 | 82 |

Moves are totals over 768 blur jobs per policy and dataset. The [DIV2K runs](results/div2k/runs.csv) and [NASA runs](results/nasa/runs.csv) also contain grayscale and Sobel results. The [DIV2K job log](results/div2k/jobs.csv) and [NASA job log](results/nasa/jobs.csv) include per-job waiting, service, placement and threshold measurements.

### Paired effects of dynamic versus guarded

| Dataset | Throughput | Overall p95 | GPU wait p95 |
|---|---:|---:|---:|
| DIV2K | +0.92% [−4.45%, +5.67%] | −1.94% [−10.15%, +6.67%] | +0.27% [−12.77%, +13.32%] |
| NASA | −3.73% [−31.02%, +30.25%] | +2.29% [−27.42%, +51.45%] | +5.96% [−20.45%, +45.39%] |

Every interval includes zero. On NASA, comparing the separate p95 medians suggests an improvement, but the matched estimate points in the opposite direction. Dynamic p95 ranged from 55.0 to 315.5 ms. Other policies also had large swings. All trials were retained. The tests do not establish what caused that variation.

### What the queue data says

Across 191 dynamic transfer checks on DIV2K, the rule allowed 10 moves the fixed rule would have blocked and blocked 21 it would have allowed. NASA had 181 checks, with 18 relaxations and 16 tightenings. The threshold changed behavior on both datasets.

For the five slowest blur jobs from each of eight runs, median wait under dynamic was 14.27 ms on DIV2K and 72.21 ms on NASA, compared with median service of 4.38 and 24.78 ms. Waiting was a substantial part of the slow jobs. The number of GPU jobs in these subsets was 31 of 40 on DIV2K and 24 of 40 on NASA. These are observations of the selected device, not proof that switching would have completed an image sooner.

**Next experiment.** Split the large bucket by pixel count or fit service time as a function of pixels. Log device clocks, power and CPU load, and use longer independent trial blocks. Compare the revised model against the existing threshold on a separate evaluation set before promoting it.

## Test design

The [input manifest](inputs.csv) fixes 24 original PNG files from the [DIV2K validation archive](https://data.vision.ee.ethz.ch/cvl/DIV2K/) and 24 original JPEGs from the [NASA Image and Video Library](https://images.nasa.gov/). DIV2K inputs have 2.35–3.82 million pixels and NASA inputs have 6.02–12.05 million. Eight NASA inputs contain at least as many pixels as a UHD frame. These are convenience samples, not the full collections. They include portrait and landscape images. NASA assets can include processed imagery. The word native refers to the pixel dimensions provided by the source, not the camera's raw sensor output.

The [preparation script](prepare.py) verifies SHA-256 digests, rejects duplicate files and images at or below 1920 × 1080 pixels by area, decodes without EXIF rotation and writes lossless PNGs with no resizing or cropping. Original files stay in the ignored build folder. We used OpenCV 5.0.0 to prepare inputs.

All four policies use the same calibration and kernels. Each dataset has three operations, eight paired shuffles (seeds 14001–14008), four policies and 96 jobs per run (four copies of each input). Policy execution order rotates. We limited runs to 96 jobs to bound memory for high-resolution outputs. Across both collections there are 192 runs, 18,432 jobs and 6,144 Gaussian blur results. Timing starts after decoding and excludes validation and file I/O. At most eight images are in flight. p95 is rank 92 of 96 per run. GPU queue time is enqueue to worker start for jobs that ultimately ran on the GPU. A lower GPU wait can reflect a change in the mix of jobs assigned to that device.

### How reassignment works

The [worker](../../src/batch.cpp) reconsiders waiting work after a completion. When a CPU worker considers pulling a large image from the GPU queue, the scheduler estimates GPU time remaining through that image, including any active work and jobs ahead of it. The measured CPU and GPU service estimates include the existing online updates. The four modes are:

- **auto** assigns once at enqueue based on expected completion.
- **ready** lets workers reconsider the oldest waiting jobs with no additional transfer threshold.
- **guarded** leaves the candidate on the GPU unless estimated CPU service time × 1.05 is below the GPU finish estimate.
- **dynamic** uses the same comparison with a [variable multiplier](../../src/uncertainty.hpp). Compute C as CPU work already queued divided by the candidate’s CPU cost and G as GPU work behind this candidate divided by its GPU cost. Clamp 1.05 + 0.15 × (C − G) to the range 0.65–1.35. A bigger GPU backlog lowers the threshold for taking work on the CPU. A bigger CPU backlog raises it. The constants are experimental choices, fixed before the runs.

Every image is in the current model's large bucket, so these normalized backlogs reduce to queued job counts. The model does not yet distinguish a 6 MP image from a 12 MP image. The algorithm has no direct GPU utilization signal. The logs record transfer checks, vetoes and the last multiplier. The relaxed and tightened counters count decisions that differ from applying the fixed rule to the same queue state. They are not comparisons of identical jobs across independent runs.

### Verification and uncertainty

The executable checks every output pixel against the single-threaded CPU before saving results. [The analysis script](analyze.py) checks recorded image IDs, dimensions, common order, completed-job histories, corrected initial scores, routing changes, counts and timing summaries. Per-policy figures are medians of run metrics. Paired changes are geometric means of per-seed ratios with exploratory 95% percentile intervals from 10,000 bootstrap resamples of whole pairs. Comparing the two medians can give a different percentage. Positive throughput and negative latency changes are favorable. No multiple-comparison adjustment was made.

These are closed-window tests on one laptop. The same files are reused, arrivals depend on completions and each sample has only eight shuffles. Compare within each dataset, not against absolute times from previous weeks. Do not interpret an interval spanning zero as proof of equality.

## Reproduction

To check saved results, run `python3 research/congestion/analyze.py` from the project root. No downloads are needed. For new measurements, use the Release CUDA build, fresh output directories and Python with OpenCV for input preparation. If uncached, preparation downloads original NASA files and the DIV2K validation archive (about 449 MB).

```bash
python3 research/congestion/prepare.py
app=./build/gpu/heteroflow
"$app" --calibrate build/highres/profile.csv
for name in div2k nasa
do
  "$app" --benchmark-congestion build/highres/profile.csv "build/highres/$name-native" "build/fresh-hi/$name"
done
python3 research/congestion/analyze.py build/fresh-hi/div2k build/fresh-hi/nasa
```
