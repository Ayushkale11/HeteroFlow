# Phase 4 | Choosing CPU threads on each host

HeteroFlow keeps its four-worker CPU baseline. The opt-in flag `--threads auto` chooses once at startup using the OpenMP processor and thread limits, Linux CPU affinity and readable cgroup quotas. It rounds fractional quotas down, keeps at least one worker and caps the team at eight. Eight is an experimental ceiling. The selector does not measure bandwidth, identify performance cores or retune under load.

## Laptop results

An i7-13650HX with 20 visible logical processors and an RTX 3050 Laptop GPU under WSL2 selected eight workers. All 14 CPU and 25 CUDA-enabled tests passed. Each cell below compares eight workers with four. Throughput is a geometric mean in images per second. Lower p95 latency is better.

| Dataset | Scheduler | Four | Eight | Throughput change (95% interval) | p95 change |
|---|---|---:|---:|---:|---:|
| Seneca | Auto | 119.1 | 124.7 | +4.68% (-1.84 to +12.21%) | -11.40% |
| Seneca | Operation | 122.9 | 120.9 | -1.58% (-9.00 to +7.04%) | +3.90% |
| Seneca | Fallback | 121.6 | 120.0 | -1.31% (-7.48 to +4.82%) | -1.48% |
| Aukerman | Auto | 57.7 | 61.3 | +6.38% (-0.13 to +13.07%) | -7.00% |
| Aukerman | Operation | 61.4 | 60.7 | -1.17% (-6.22 to +4.09%) | +4.76% |
| Aukerman | Fallback | 60.9 | 60.8 | -0.24% (-7.35 to +7.17%) | +2.04% |

The CPU portion took 19.16–23.91% less time per assigned job. The job mix also changed. For example, Operation sent 64.6 of 96 Seneca jobs to the GPU on average with four threads and 55.6 with eight. Faster CPU work did not consistently translate into higher batch throughput. All six throughput intervals include zero. Keep selection opt-in pending further replication.

## Protocol

Repeat the Phase 3 Sobel experiment on 24 native images per dataset. Each of 18 paired trials per policy uses the same order of 96 jobs. Alternate which team runs first and rotate scheduler order. Calibrate CPUs separately and reuse identical GPU costs. The comparison includes the effects of recalibration and scheduling. It excludes image decoding, calibration and correctness checks from the timed batches. All 20,736 laptop outputs matched the reference. Telemetry covers both arms on the same clock. Resample paired trial log ratios 10,000 times for pointwise bootstrap intervals. These quantify within-session variation only.

[Full measurements](results/laptop/comparison.txt) · [Host details](results/laptop/hardware.json) · [CPU tests](results/laptop/cpu-tests.txt) · [CUDA build tests](results/laptop/gpu-tests.txt)

## Reproduction

Run from the repository root. On a Linux CUDA host with the project dependencies, Python OpenCV and NumPy, use `python3 -B research/phase4/run.py`. The script builds both configurations, runs CTest, prepares the pinned inputs, runs the comparisons and saves a ZIP. Use `python3 -B research/phase4/run.py --audit research/phase4/results/laptop` to replay the stored decisions and recalculate the results offline. The laptop used local.py with existing Release builds, test logs and prepared images.

To regenerate the private notebooks from the current project, run `python research/phase4/package.py`. The full notebook needs a CUDA runtime. The CPU control notebook runs the CPU suite and compares grayscale plus Sobel on identical in-memory images without a scheduler. Each dataset gets one warm-up pair and 18 timed pairs of 24 images with alternating execution order and pixel equality checks. To reproduce that control locally after image preparation, run `python3 -B research/phase4/cpu_pair.py build/new-control` using a fresh output path.

## CPU-only controls

| Host | Selected vs baseline | Seneca throughput (95% interval) | Aukerman throughput (95% interval) |
|---|---|---:|---:|
| [Laptop](results/laptop-cpu/summary.txt) | 8 vs 4 | +6.32% (+1.32 to +12.20%) | +7.33% (+2.49 to +12.43%) |
| [Colab Xeon](results/colab-cpu/summary.txt) | 2 vs 4 | -0.61% (-12.64 to +12.89%) | +2.26% (-7.01 to +12.47%) |

The [Colab CPU suite](results/colab-cpu/cpu-tests.txt) passed all 14 tests with two visible CPUs. The selected team reduced oversubscription. Neither Colab interval establishes a throughput gain. Colab denied both GPU allocation attempts due to its usage limit. The Colab CUDA suite and paired scheduling experiments remain pending. No previous GPU results are included in this comparison.
