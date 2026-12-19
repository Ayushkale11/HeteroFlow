# Operation-aware scheduling

NASA Sobel showed the clearest improvement over auto. Throughput rose 18.10%, mean queue wait fell 13.82%, and latency p95 fell 24.40%. The throughput gain over pixel alone was inconclusive (+4.68%, interval -7.22% to +16.92%), so these runs cannot attribute the gain to the GPU margin alone.

NASA grayscale regressed against auto. Throughput fell 6.91% and mean wait rose 7.08% (interval +0.93% to +13.67%). On DIV2K all three throughput intervals crossed zero. Gaussian blur did not show a consistent improvement across datasets. Keep auto for general use and repeat the Sobel comparison against pixel on independent images before changing defaults.

## What changes at dispatch

The [operation policy](../../src/operation_policy.hpp) uses each worker's predicted remaining work and pending queue. HeteroFlow calibrates CPU and GPU times separately for each filter. Every completed job updates its device's service estimate with a 20% weight. The scheduler evaluates the current queues for every submission. The thresholds stay fixed throughout the experiment.

| Filter | Rule | Why |
|---|---|---|
| Grayscale | Use the calibrated size group and the usual 5% CPU tie margin. Allow [pressure relief](../pressure/README.md) only when CPU service is predicted to be at least as fast as GPU service. | Earlier runs showed shorter GPU waits. The guard limits transfers to a slower CPU. |
| Gaussian blur | Use [pixel-count estimates](../pixels/README.md) and choose the earliest expected finish. Exact ties go to CPU. | Pixel count improved service estimates. Extra GPU queue penalties did not reliably improve blur. |
| Sobel | Use pixel-count estimates. If GPU service is faster, allow an extra wait strictly below one quarter of the smaller of the service advantage and GPU service time. | Avoid putting expensive Sobel jobs on CPU for a marginal predicted win. A large GPU backlog still favors CPU. |

For example, with CPU service of 20 ms and GPU service of 8 ms, the Sobel margin is 2 ms. If the CPU is idle and GPU wait is 13 ms, the scheduler accepts 21 ms on the GPU. At 14 ms of GPU wait it selects the CPU. Decisions are logged in `decisions.csv`. Each batch uses one filter. This experiment does not mix filters within a queue.

## Paired changes from auto

Lower waiting time and latency are better. Higher images/s is better. GPU p95 considers only jobs served by the GPU, whose membership changes with routing. Overall wait includes every image. Latency includes service. Brackets show exploratory 95% bootstrap intervals for throughput.

| Dataset | Filter | GPU wait p95 | Overall wait p95 | Mean wait | Latency p95 | Images/s |
|---|---|---:|---:|---:|---:|---:|
| DIV2K | grayscale | -16.76% | -11.20% | -8.40% | -11.14% | +9.06% [-5.39%, +30.30%] |
| DIV2K | blur | +3.57% | +1.61% | -0.15% | +3.29% | -0.11% [-7.48%, +7.24%] |
| DIV2K | sobel | +6.51% | +2.18% | +0.90% | -3.32% | -1.03% [-9.43%, +6.52%] |
| NASA | grayscale | +0.70% | +14.70% | +7.08% | +12.44% | -6.91% [-12.22%, -1.43%] |
| NASA | blur | +1.30% | -6.08% | -5.78% | -3.75% | +5.82% [-4.08%, +18.05%] |
| NASA | sobel | -21.22% | -22.94% | -13.82% | -24.40% | +18.10% [+3.47%, +36.24%] |

## Comparison with the closest previous rule

These comparisons isolate the CPU guard for grayscale, removal of the 5% CPU tie margin for blur, and the changed tie rule for Sobel. The same input orders are used for all policies.

| Dataset | Filter | Baseline | Mean wait | Latency p95 | Images/s |
|---|---|---|---:|---:|---:|
| DIV2K | grayscale | pressure | +5.02% | +7.05% | -4.55% [-18.98%, +6.62%] |
| DIV2K | blur | pixel | -0.48% | -1.12% | +0.14% [-8.01%, +7.65%] |
| DIV2K | sobel | pixel | -4.97% | -9.24% | +6.47% [-5.44%, +19.30%] |
| NASA | grayscale | pressure | -3.16% | +1.30% | +3.45% [-5.75%, +13.86%] |
| NASA | blur | pixel | -7.78% | -8.79% | +8.71% [-4.56%, +27.17%] |
| NASA | sobel | pixel | -4.57% | -1.18% | +4.68% [-7.22%, +16.92%] |

## Experiment design

We reused the [native input manifest](../congestion/inputs.csv) and one fresh calibration on an RTX 3050 laptop. Each trial shuffles four copies of 24 images. Nine order seeds (17001 through 17009) rotate the eight previous policies and the new policy through every execution position once per filter. The eight-job window and FIFO behavior for the new policy match auto. Warm-up, input decoding, output verification and file writes are outside the timed interval.

The 486 runs contain 46,656 jobs across both datasets. The benchmark compares every output against a single-thread CPU reference. The [audit](analyze.py) checks the placement decisions, forecasts at submission, completion histories, trial rotation, order, dimensions and run statistics. It prints absolute medians and intervals for all six metrics including CPU queue wait.

Percentages are geometric means of nine matched trial ratios, not changes between separate medians. Intervals resample whole pairs 10,000 times. These comparisons use new shuffles of previously studied images on one laptop. They are exploratory, with no correction for multiple comparisons or independent hardware validation.

- DIV2K [runs](results/div2k/runs.csv), [job log](results/div2k/jobs.csv), [calibration](results/div2k/calibration.csv)
- NASA [runs](results/nasa/runs.csv), [job log](results/nasa/jobs.csv), [calibration](results/nasa/calibration.csv)

## Reproduce

Use `python3 research/operation/analyze.py` to check saved measurements. For a new run use the Release CUDA build, [prepare native inputs](../congestion/README.md#reproduction), and supply fresh folders.

```bash
app=./build/gpu/heteroflow
"$app" --calibrate build/new-operation.csv
for name in div2k nasa; do
  "$app" --benchmark-operation build/new-operation.csv "build/highres/$name-native" "build/new-operation/$name"
done
python3 research/operation/analyze.py build/new-operation/{div2k,nasa}
"$app" --batch build/highres/div2k-native build/example-operation sobel operation build/new-operation.csv
```
