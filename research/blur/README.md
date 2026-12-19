# Gaussian blur on real photographs

**No reliable improvement on both datasets.** The new `guarded` scheduler blocked some expensive moves from GPU to CPU. The slowest jobs shifted toward the GPU. The paired estimates for throughput and p95 latency were inconclusive. Keep `auto` for general use and treat `guarded` as experimental.

## What changed

The [Week 11 stage-two results](../week11/stage2/runs.csv) showed higher median blur p95 with `ready` than with `adaptive` (28.826 versus 26.304 ms). Looking at 4K jobs completed on CPU, median service time was similar (12.98 versus 12.97 ms), but median queue time rose from 7.64 to 12.41 ms. Of the 120 slowest `ready` jobs, 44 had moved from GPU to CPU at 4K. This suggested a reassignment problem worth testing.

The [scheduler](../../src/batch.cpp) now offers `guarded` alongside `ready`. When the CPU considers taking a waiting image larger than 1920 × 1080 pixels from the GPU, estimate how long the GPU needs to finish the active job, the jobs ahead, and the candidate itself. Leave the job queued if CPU service time multiplied by 1.05 is at least that GPU finish estimate. The Gaussian kernel is unchanged. A veto counts an attempted move, so a single image can have several vetoes.

## What we measured

We used all 24 [Kodak images](https://r0k.us/graphics/kodak/) and the first 24 test filenames in sorted order from the [Berkeley BSDS500 mirror](https://github.com/BIDS/BSDS500). The [manifest](photos.csv) records each source URL, original SHA-256 digest and dimensions. All 48 hashes were checked. Images stay under the ignored build directory.

- Native photos retain their original dimensions. Kodak images have 768 × 512 pixels and Berkeley images have 481 × 321 pixels, including portrait orientations. Neither activates the large-image rule. Timing differences here reflect run variability or bookkeeping.
- In the scaled workloads, each collection contributes six images at each of 321 × 239, 1280 × 720, 1920 × 1080 and 3840 × 2160. OpenCV 5.0.0 resizes directly with bilinear interpolation. Aspect ratios can change. The 4K inputs are enlarged photographs, not native 4K captures.
- One shared calibration, eight shuffled orders (seeds 13001–13008), four policies, three filters and four workloads gave 384 runs of 240 jobs. Each photo appears ten times per run. The policy order rotates. The benchmark allows eight jobs in flight and excludes decoding, validation and file output from the timer.
- All 92,160 output images matched the single-threaded CPU reference. Of these, 30,720 were blur jobs. The [analysis](analyze.py) checks input order, dimensions, history replay, initial scores, device assignments after moves, job counts and timing summaries. The same inputs were reused across runs.

## Blur results

Each cell below shows **images per second / p95 milliseconds**, taking the median of eight runs separately for each metric. Higher throughput and lower latency are better. P95 uses rank 228 of 240.

| Workload | auto | adaptive | ready | guarded |
|---|---:|---:|---:|---:|
| [Berkeley native](results/bsds-native/runs.csv) | 4298 / 2.491 | 4257 / 2.526 | 4109 / 2.311 | 4368 / 2.233 |
| [Kodak native](results/kodak-native/runs.csv) | 2250 / 4.392 | 2212 / 4.588 | 2256 / 4.313 | 2316 / 4.125 |
| [Berkeley scaled](results/bsds-scaled/runs.csv) | 569 / 26.003 | 615 / 26.280 | 575 / 26.492 | 621 / 25.756 |
| [Kodak scaled](results/kodak-scaled/runs.csv) | 548 / 27.707 | 493 / 33.093 | 540 / 30.003 | 529 / 30.547 |

### Does the gain repeat within matched trials?

Compare `guarded` against `ready` on each matched image order. These are geometric means of paired ratios minus one, with exploratory 95% percentile intervals from 10,000 bootstrap resamples of eight trial pairs. Ratios of separate medians can differ from paired ratios, even in direction. All intervals below include zero. There is no correction for multiple comparisons.

| Workload | Throughput change (higher is better) | P95 change (lower is better) |
|---|---:|---:|
| Berkeley native | +2.34% [−3.84%, +9.23%] | −0.13% [−4.85%, +5.15%] |
| Kodak native | −0.29% [−4.17%, +4.03%] | −4.21% [−8.91%, +0.02%] |
| Berkeley scaled | +0.78% [−7.33%, +8.23%] | +2.32% [−3.97%, +9.46%] |
| Kodak scaled | +0.02% [−8.14%, +8.13%] | −0.43% [−8.64%, +14.13%] |

### Where did the slow jobs go?

For each policy and collection, take the slowest 12 blur jobs in each run, 96 observations in total. Counts below describe that subset. Changes are from `ready` to `guarded`.

| Scaled dataset | 4K jobs on CPU | Of those, moved to CPU | 4K jobs on GPU | Vetoes across all guarded blur jobs |
|---|---:|---:|---:|---:|
| Berkeley | 50 → 37 | 33 → 12 | 37 → 48 | 103 |
| Kodak | 47 → 30 | 25 → 7 | 34 → 52 | 117 |

The rule reduced the targeted moves in both collections. It left more large jobs on the GPU, which can keep later jobs waiting. This pattern is consistent with a trade-off between the two queues. It cannot establish the counterfactual completion time for a specific image. The practical next experiment is to test an explicit queue-delay limit on a separate collection of native high-resolution photographs, with arrivals independent of job completions.

## Reproduce

From the repository root, replay all saved results with Python 3 and no downloads.

```bash
python3 research/blur/analyze.py
```

To run fresh experiments, prepare the photos with Python, NumPy and OpenCV. The preparation script requires internet access if originals are absent. Use a Release CUDA build and choose fresh output directories.

```bash
python3 research/blur/prepare.py
app=./build/gpu/heteroflow
"$app" --calibrate build/photos/profile.csv
for set in bsds-native kodak-native kodak-scaled bsds-scaled
do
  "$app" --benchmark-photos build/photos/profile.csv "build/photos/$set" "build/fresh-results/$set"
done
python3 research/blur/analyze.py build/fresh-results/*
```
