# Can the scheduler predict processing time from image size?

A 2.4 MP photo and a 12 MP photo previously shared one timing estimate for each device. In these runs, accounting for the difference reduced Gaussian blur prediction error on both collections. It did not establish a throughput improvement for blur. Keep `auto` as the general recommendation.

## How the prediction works

For each filter, the [scheduler](../../src/batch.cpp) builds independent [curves](../../src/pixel_model.hpp) for CPU and GPU using pixel counts and median wall times from the calibration CSV. GPU time includes transfers. Between two measured sizes the estimate follows a straight line. Smaller inputs use the first point. Above the last point the slope cannot be negative.

For each device, divide the curve estimate at the image size by the estimate at its size group's calibration point. Limit this multiplier to 0.05 through 16. Fall back to 1 when the reference is missing or there are fewer than two points. The scheduler multiplies the group's current time by this factor when estimating service and queued work. Missing CPU/GPU pairs still use CPU fallback.

For example, suppose the reference time is 10 ms and the multiplier is 0.5. The scheduler predicts 5 ms. If the device takes 6 ms, the equivalent reference measurement is 12 ms. With a 20% weight on the new measurement, the reference rises to 10.4 ms. The next same-size image gets a 5.2 ms prediction. Only the device that processed the image learns from its service time.

## Matched results

Each cell gives the percentage change from the corresponding baseline. Higher throughput is better. Lower latency and lower mean absolute prediction error (MAE) are better. Brackets give exploratory 95% bootstrap intervals for throughput.

| Images | Filter | Mode vs baseline | Images/s change | Latency p95 change | Service MAE change |
|---|---|---|---:|---:|---:|
| DIV2K | Blur | pixel vs auto | +4.69% [-8.50, +21.25] | -4.76% | -56.98% |
| NASA | Blur | pixel vs auto | +5.98% [-17.84, +33.29] | -6.76% | -31.39% |
| DIV2K | Grayscale | pixel vs auto | +4.22% [-4.18, +12.98] | -7.49% | -65.00% |
| NASA | Grayscale | pixel vs auto | +14.78% [+1.59, +30.85] | -17.92% | -36.75% |
| DIV2K | Sobel | pixel vs auto | -0.91% [-3.82, +2.52] | -0.31% | -66.36% |
| NASA | Sobel | pixel vs auto | +0.26% [-18.37, +23.47] | +1.46% | -11.93% |
| DIV2K | Blur | pixel-dynamic vs dynamic | +8.21% [-9.29, +35.48] | +4.86% | -56.93% |
| NASA | Blur | pixel-dynamic vs dynamic | -10.74% [-43.74, +49.39] | +30.85% | -15.60% |
| DIV2K | Grayscale | pixel-dynamic vs dynamic | -1.59% [-7.94, +4.32] | +20.80% | -65.85% |
| NASA | Grayscale | pixel-dynamic vs dynamic | +5.59% [-16.03, +28.93] | +19.78% | -33.79% |
| DIV2K | Sobel | pixel-dynamic vs dynamic | +0.58% [-5.67, +7.24] | +17.61% | -68.54% |
| NASA | Sobel | pixel-dynamic vs dynamic | -4.37% [-16.80, +11.66] | +21.03% | -14.31% |

For blur with `pixel`, median trial MAE fell from 1.76 to 0.68 ms on DIV2K and from 5.25 to 3.00 ms on NASA. The paired error change intervals were [-69.16%, -36.63%] and [-54.32%, -2.58%]. The only throughput interval excluding zero was NASA grayscale with `pixel`. Treat it as exploratory given the number of comparisons. With dynamic reassignment, p95 latency rose in all six comparisons. GPU queue wait p95 rose too. A better service estimate alone did not resolve congestion.

## Experiment and checks

We used the same [48 native files](../congestion/inputs.csv) as the previous congestion study. Each trial used 24 photographs four times each, with eight jobs outstanding. Each of eight shuffled orders (seeds 15001 through 15008) ran under all four policies in rotating order. The timed workload excludes image file I/O. The benchmark compared every result to the single-thread CPU reference.

[DIV2K](results/div2k/runs.csv) and [NASA](results/nasa/runs.csv) contain 192 runs and 18,432 jobs together. The separate congestion rerun used the same calibration with the earlier seeds 14001 through 14008 and four original policies. See [DIV2K controls](controls/div2k/runs.csv) and [NASA controls](controls/nasa/runs.csv). Comparisons above use only within-experiment pairs.

The [audit](analyze.py) reconstructs both device forecasts at submission using the logged number of completed jobs. Service MAE averages absolute errors between predicted service (estimate minus wait) and observed service for the executing device, including moved jobs. Placement can change which devices supply observations. No counterfactual times are available.

Percentages are geometric means of eight paired ratios, which can differ from comparing two medians. Intervals resample whole pairs 10,000 times. Trials reuse photos on one laptop. There was no multiple-comparison correction. Repeat NASA grayscale with fresh orders and monitor GPU wait before changing defaults.

## Reproduce

Run from the repository root with Python 3. Saved results need no downloads.

```bash
python3 research/pixels/analyze.py
python3 research/congestion/analyze.py research/pixels/controls/{div2k,nasa}
```

For fresh runs, follow the [native data preparation instructions](../congestion/README.md#reproduction) and build the Release CUDA executable. Choose new output directories for each run.

```bash
app=./build/gpu/heteroflow
"$app" --calibrate build/new-profile.csv
for name in div2k nasa; do
  "$app" --benchmark-pixels build/new-profile.csv "build/highres/$name-native" "build/new-pixels/$name"
done
for name in div2k nasa; do
  "$app" --benchmark-congestion build/new-profile.csv "build/highres/$name-native" "build/new-controls/$name"
done
python3 research/pixels/analyze.py build/new-pixels/{div2k,nasa}
python3 research/congestion/analyze.py build/new-controls/{div2k,nasa}
```
