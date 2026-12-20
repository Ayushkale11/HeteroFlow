# Phase 2: Sobel regression and adaptive fallback

**Keep auto as the general recommendation.** The Seneca loss from [Phase 1](../validation/README.md) did not recur. Fallback beat auto on Aukerman in this experiment, but neither collection established that switching improves on staying with operation. Fallback remains available only in the benchmark.

## What changed on Seneca?

Phase 1 showed 13.11% lower throughput and 39.47% higher p95 latency for operation versus auto. Only two jobs separated their CPU counts (283 versus 281 of 864). Mean service per image rose 15.34% and worker overlap rose 0.22%. In Phase 2 mean service fell 7.95% and overlap rose 0.17%. For a fixed batch, images/s equals 1,000 times overlap divided by mean service in milliseconds. Overlap is summed service time divided by elapsed time. Both runs therefore track processing time much more closely than worker idleness.

In this session, CPU and GPU service averaged 21.92 and 11.84 ms for operation versus 22.98 and 13.15 ms for auto. The original session lacks telemetry. Changes to trial order, calibration, concurrent load and device clocks cannot be separated retrospectively. The rerun provides no evidence of a reproducible routing defect.

## Whole-trial paired changes

Higher images/s and lower latency are favorable. Brackets show exploratory 95% intervals. Each row uses 18 matched shuffles. Changes are geometric means of within-shuffle ratios. Intervals resample whole pairs 10,000 times without adjustment for multiple comparisons.

| Collection | Comparison | Images/s | Latency p95 | Throughput wins |
|---|---|---:|---:|---:|
| Seneca | operation vs auto | +8.83% [+3.25, +15.74] | -14.29% [-22.14, -6.28] | 13/18 |
| Seneca | fallback vs auto | +5.14% [-1.31, +12.50] | -9.42% [-20.01, +2.33] | 12/18 |
| Seneca | fallback vs operation | -3.39% [-8.20, +3.19] | +5.68% [-6.41, +17.55] | 5/18 |
| Aukerman | operation vs auto | +5.88% [+0.22, +12.73] | -9.47% [-18.55, -0.96] | 12/18 |
| Aukerman | fallback vs auto | +9.10% [+2.75, +16.17] | -10.42% [-19.83, -1.37] | 12/18 |
| Aukerman | fallback vs operation | +3.04% [-2.40, +9.28] | -1.05% [-7.94, +5.88] | 11/18 |

## Fallback rule

The [gate](../../src/fallback.hpp) checks consecutive, non-overlapping groups of eight completions. It switches permanently for that batch after two successive groups each take more than 115% of the sum of their frozen pixel-scaled calibration estimates on the executing devices. Only completed service times inform this decision. Warm-up is excluded. [The scheduler](../../src/batch.cpp) keeps an unscaled moving average for auto from the first completion. At the switch it adopts that history, stops scaling pending estimates and leaves existing placements intact. Subsequent submissions use the normal auto rule. The next trial starts fresh.

All 36 fallback trials switched. The median first auto dispatch was image 24 on Seneca and 28 on Aukerman. Auto handled 1,316 and 1,170 of the 1,728 fallback dispatches respectively. The gate measures departure from isolated calibration, which can happen under simultaneous CPU/GPU work even when operation is faster than auto. It cannot observe what auto would have achieved. With no sustained operation regression in this session, protection against such regressions remains unproven.

## Telemetry

The [machine](results/environment.txt) was an i7-13650HX with 20 WSL logical CPUs and one RTX 3050 Laptop GPU. We used a persistent nvidia-smi query at a requested 100 ms interval. WSL CPU utilization uses /proc/stat deltas across all virtual CPUs. GPU readings reflect the whole device. Averages below give each trial equal weight and exclude samples outside timed boundaries. The 402 Seneca and 813 Aukerman readings had maximum within-run gaps of 126.2 and 122.3 ms, including boundary gaps.

| Collection | Mode | WSL CPU % | GPU % | GPU MHz | GPU W | GPU C |
|---|---|---:|---:|---:|---:|---:|
| Seneca | auto | 24.41 | 28.07 | 1274 | 12.74 | 59.12 |
| Seneca | operation | 24.72 | 30.86 | 1276 | 13.07 | 59.28 |
| Seneca | fallback | 24.56 | 29.49 | 1285 | 12.76 | 59.11 |
| Aukerman | auto | 29.89 | 37.33 | 1694 | 18.60 | 62.08 |
| Aukerman | operation | 29.66 | 38.35 | 1692 | 19.12 | 62.28 |
| Aukerman | fallback | 29.58 | 35.93 | 1605 | 18.16 | 62.13 |

GPU temperatures ranged from 58 to 64 C and clocks from 622 to 1957 MHz. This does not establish or exclude throttling. Sensor refresh rates and telemetry overhead limit interpretation. CPU package temperature and power, per-process utilization and throttling flags were not measured. The follow-up should repeat on a second CPU/GPU configuration before changing defaults.

## Reproduction and checks

Both [native collections](../validation/inputs.csv) reuse 24 images four times per trial, with an eight-job window, a shared fresh calibration and no resizing. All six permutations of the three policies repeat three times with seeds 19001 through 19018. Timing excludes loading, warm-up and output validation. All 108 batches (10,368 outputs) matched single-thread CPU references. [Replay](replay.py) checks order, completion-visible forecasts, device choices, queue depths and the first fallback dispatch. [Summary](summary.py) joins telemetry using monotonic timestamps.

Run from the repository root. The first two commands audit stored data without hardware access. Use Python 3.10 or later. The fresh experiment requires the CUDA Release build, WSL or Linux and nvidia-smi.

```bash
python3 research/phase2/analyze.py
python3 research/phase2/summary.py
python3 research/validation/prepare.py
app=build/gpu/heteroflow
out=build/new-phase2
mkdir -p "$out"
"$app" --calibrate "$out/profile.csv"
for name in seneca aukerman; do
  python3 research/phase2/monitor.py "$out/$name.csv" "$app" --benchmark-sobel-validation "$out/profile.csv" "build/validation/$name" "$out/$name"
  cp "$out/$name.csv" "$out/$name/telemetry.csv"
done
python3 research/phase2/analyze.py "$out/seneca" "$out/aukerman"
```

Raw [Seneca runs](results/seneca/runs.csv) and [telemetry](results/seneca/telemetry.csv), [Aukerman runs](results/aukerman/runs.csv) and [telemetry](results/aukerman/telemetry.csv) are saved with the corresponding job logs and calibration files.
