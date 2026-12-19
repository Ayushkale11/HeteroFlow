# Scheduling when the GPU queue builds up

Grayscale showed the most consistent GPU queue improvement. With pressure compared to auto, GPU p95 wait fell about 16.5% on both datasets. Only DIV2K Sobel showed an all-job p95 wait interval entirely below zero (-8.17%, interval -12.79% to -3.45%). No mean wait or throughput interval excluded zero. On NASA, pixel-pressure raised Sobel CPU wait p95 by 32.46% and end-to-end p95 by 15.37% compared with pixel. Keep auto for general use.

## Routing rule

The [scheduler](../../src/batch.cpp) estimates queue wait from remaining work on the active device and the predicted service times of pending images. This measures demand in HeteroFlow's own queue. It does not query other applications or hardware utilization.

- `pressure` starts from the same device times as `auto`.
- `pixel-pressure` starts from the [pixel model](../pixels/README.md) used by `pixel`.

Let W be predicted GPU wait, S the current image's predicted GPU service time, and C the predicted CPU completion time including its queue. All times are in milliseconds. The normal CPU tie rule is C <= 1.05 (W + S). Above 1.5 services of GPU backlog, the scheduler allows some extra CPU time to avoid adding more GPU work.

```text
allowance = min(0.8 S, max(0, 0.4 (W - 1.5 S)))
use CPU if C <= 1.05 (W + S) + allowance
```

For example, with W = 20 ms and S = 10 ms the ordinary CPU cutoff is 31.5 ms. The allowance raises it to 33.5 ms, so a 32 ms CPU forecast now wins. A 40 ms CPU forecast still sends the job to the GPU. The constants are heuristic and fixed for both datasets. The rule applies only at dispatch. It leaves the eight-job window, service estimates, CPU fallback and FIFO order unchanged.

## Results

Changes compare `pressure` with `auto` and `pixel-pressure` with `pixel`. Negative times and positive throughput changes are favorable. Brackets give exploratory 95% intervals for GPU wait. The [analysis](analyze.py) reports intervals for every metric plus medians in milliseconds or images per second.

| Set | Filter | Mode | GPU wait p95 | CPU wait p95 | All wait p95 | Mean wait | Latency p95 | Images/s |
|---|---|---|---:|---:|---:|---:|---:|---:|
| DIV2K | blur | pressure | -17.78% [-28.30%, -6.65%] | +8.26% | +0.26% | -0.06% | -1.38% | +0.06% |
| DIV2K | blur | pixel-pressure | -11.07% [-20.63%, -3.59%] | +10.93% | +2.68% | +1.47% | +4.26% | -1.41% |
| DIV2K | grayscale | pressure | -16.47% [-31.73%, -3.14%] | -7.86% | -8.32% | -3.61% | -8.12% | +3.55% |
| DIV2K | grayscale | pixel-pressure | +3.90% [-5.79%, +15.31%] | +0.52% | +2.64% | +0.22% | +0.59% | -0.39% |
| DIV2K | sobel | pressure | -13.75% [-20.00%, -8.05%] | +10.44% | -8.17% | -1.24% | -4.58% | +0.65% |
| DIV2K | sobel | pixel-pressure | -1.03% [-9.75%, +10.98%] | +9.02% | +1.87% | +1.04% | +4.93% | -0.69% |
| NASA | blur | pressure | +8.55% [-7.32%, +30.20%] | +12.92% | +9.36% | +4.60% | +9.19% | -4.71% |
| NASA | blur | pixel-pressure | +1.03% [-17.43%, +33.01%] | +4.69% | +3.10% | +2.39% | +5.26% | -1.98% |
| NASA | grayscale | pressure | -16.53% [-26.88%, -2.95%] | +2.86% | -2.65% | -4.08% | -3.64% | +4.75% |
| NASA | grayscale | pixel-pressure | -5.67% [-19.53%, +10.40%] | -7.48% | -2.55% | -1.05% | -4.94% | +1.12% |
| NASA | sobel | pressure | +1.38% [-11.46%, +15.92%] | +13.12% | +5.38% | +1.68% | +9.66% | -1.19% |
| NASA | sobel | pixel-pressure | +9.12% [-5.59%, +30.42%] | +32.46% | +12.23% | +3.99% | +15.37% | -3.55% |

The device-specific p95 depends on which images each device received. All-job wait includes every image from submission to worker start. Latency also includes processing. Each value is a geometric mean of eight paired ratios, so it can differ from the ratio of medians. Intervals use 10,000 bootstrap resamples of complete trial pairs. These are exploratory comparisons without a multiple-testing correction.

## Workload and validation

A single calibration on the RTX 3050 laptop served both collections. The [input manifest](../congestion/inputs.csv) lists 24 native images per collection. Each trial repeats every photograph four times. The four earlier congestion policies and four earlier pixel policies overlap on `auto` and `dynamic`. We ran the six distinct controls and two new modes together, rotating their order across eight shuffles (16001 through 16008). This gives 384 runs and 36,864 images, with warm-up and file I/O outside timing.

The benchmark checks each output against a single-thread CPU result. The audit replays device forecasts, pressure overrides and the older scheduling decisions. It checks the matched image orders, dimensions and run summaries. Results come from one machine and a closed workload. Use within-run comparisons because calibration and machine load vary between studies.

- DIV2K [runs](results/div2k/runs.csv), [jobs](results/div2k/jobs.csv)
- NASA [runs](results/nasa/runs.csv), [jobs](results/nasa/jobs.csv)

## Reproduce

Check the saved results with `python3 research/pressure/analyze.py`. For a new experiment use the Release CUDA build, [prepare the native inputs](../congestion/README.md#reproduction) and choose unused output folders.

```bash
app=./build/gpu/heteroflow
"$app" --calibrate build/fresh-pressure.csv
for name in div2k nasa; do
  "$app" --benchmark-pressure build/fresh-pressure.csv "build/highres/$name-native" "build/fresh-pressure/$name"
done
python3 research/pressure/analyze.py build/fresh-pressure/{div2k,nasa}
"$app" --batch build/highres/div2k-native build/pressure-example blur pressure build/fresh-pressure.csv
```

In the batch output, `decisions.csv` records the actual wait under `queue_ms`. The `gpu_pressure` reason marks images routed to CPU by the extra allowance.
