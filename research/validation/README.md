# Does operation-aware scheduling generalize?

The earlier 6.91% NASA grayscale slowdown did not repeat with either starting profile. Neither replication establishes a speedup. Across two new image collections, none of the six throughput comparisons established an improvement. The largest adverse result was Seneca Sobel, with 13.11% lower throughput and 39.47% higher p95 latency. Keep auto as the general recommendation.

The routing rules and thresholds were frozen at [bf89a78](https://github.com/Ayushkale11/HeteroFlow/commit/bf89a7807b6425a672304bf01b7712c903611277). Changes in this study are confined to the experiment harness, data preparation, analysis and documentation. The primary comparison is `operation` against `auto`. Positive throughput and negative times are favorable.

## Why NASA grayscale slowed down

Each row compares the two policies within a session. Wins count matched shuffles in which the operation-aware mode finished more images per second. Service excludes time waiting for a worker. Overlap is total recorded service divided by wall time, in equivalent busy workers.

| Session | Wins | Images/s change [95% interval] | Mean wait | Latency p95 | Mean service | Overlap |
|---|---:|---|---:|---:|---:|---:|
| Original | 2/9 | -6.91% [-12.22%, -1.43%] | +7.08% | +12.44% | +7.15% | -0.26% |
| Fresh calibration | 9/16 | +4.56% [-4.73%, +15.01%] | -4.94% | -11.65% | -4.48% | -0.12% |
| Archived calibration | 10/16 | +2.69% [-2.66%, +7.75%] | -2.34% | -3.63% | -2.48% | +0.14% |

In the original run, 96 pressure overrides led to just six more CPU jobs in aggregate (506 versus 500 of 864). Each dispatch affects later queue states, so overrides do not map one-to-one to the final device counts. CPU wait rose 10.45%. The average processing time rose from 6.12 to 6.55 ms, while worker overlap barely changed. For a fixed workload, throughput equals 1,000 times overlap divided by mean service in milliseconds. This accounts for the observed loss without assuming the GPU was idle. The logs cannot separate host contention, clock changes and scheduling effects.

In the fresh run, 156 overrides coincided with **fewer** CPU jobs (852 versus 884 of 1,536). Service fell 4.48% while overlap again changed by less than 1%. The matched throughput estimates across four consecutive balanced blocks were +9.03%, +8.56%, +1.36% and -0.37%. This variation limits the case for a stable speedup.

Reusing the original calibration also failed to reproduce the slowdown. Operation won 10 of 16 pairs. Relative to pressure alone the guard changed throughput by -5.25% with fresh calibration and +4.20% with archived calibration. Both intervals include zero. The data do not justify removing the guard or attributing the earlier regression to it. A follow-up should log power, clocks and concurrent load for each trial on a second machine before tuning thresholds.

The original benchmark rotated nine policies, leaving most predecessor relationships unchanged. The replication ran 16 fresh shuffles (seeds 18001 through 18016) across auto, operation, pixel and pressure. Four balanced execution orders place each policy in each position four times and each directed predecessor pair four times. The later sensitivity run reused exactly those orders and inputs with the archived calibration. This changes the starting estimates, but the two sessions are sequential and do not isolate calibration from runtime conditions.

## Independent native-resolution images

We sampled 24 evenly spaced JPEGs from each of two public OpenDroneMap repositories, ordered by file path. [Seneca](https://github.com/OpenDroneMap/odm_data_seneca) has one 3240 x 2430 frame and 23 at 3600 x 2700. [Aukerman](https://github.com/OpenDroneMap/odm_data_aukerman) has 24 frames at 4896 x 3672. The [manifest](inputs.csv) pins source revisions, names, dimensions and SHA-256 hashes. All 48 source files are distinct and have no exact file matches in the NASA or DIV2K manifest. Images were decoded into color and stored as lossless PNGs without resizing or cropping. Neither collection was used to tune the scheduler.

| Collection | Filter | Wins | Images/s change [95% interval] | Mean wait | Latency p95 change [95% interval] |
|---|---|---:|---|---:|---|
| Seneca | grayscale | 5/9 | +0.07% [-3.05%, +3.27%] | +0.62% | +6.13% [-4.16%, +19.21%] |
| Seneca | blur | 5/9 | +4.19% [-2.85%, +14.02%] | -4.31% | +5.04% [-13.85%, +24.20%] |
| Seneca | sobel | 2/9 | -13.11% [-21.98%, -2.44%] | +15.87% | +39.47% [+9.78%, +70.73%] |
| Aukerman | grayscale | 5/9 | +5.88% [-4.79%, +18.12%] | -5.81% | -11.00% [-26.02%, +6.92%] |
| Aukerman | blur | 5/9 | -2.02% [-10.83%, +7.03%] | +1.16% | +0.84% [-11.17%, +14.36%] |
| Aukerman | sobel | 3/9 | -3.84% [-8.14%, +0.34%] | +4.25% | +1.26% [-5.79%, +8.49%] |

Each collection uses the same nine-policy protocol as the [operation study](../operation/README.md). For each filter we rotated policy order across nine shuffles (17001 through 17009), with four copies of each photo and eight outstanding jobs. Each trial starts with its own scheduler. The two collections and fresh NASA trial share one calibration. Timing excludes decoding, warm-up, file writes and output verification.

## How much confidence to place in these results

The unit of analysis is a paired trial. Percentages are geometric means of paired ratios. Exploratory percentile intervals use 10,000 resamples of complete pairs with no multiple-comparison adjustment. Repeating an image does not create an independent observation. Both collections are aerial sequences with similar image sizes within a collection. They test new sources and resolutions on one RTX 3050 laptop, with no independent hardware replication. Overlapping scenes, laptop power state and background activity can all affect generalization.

We ran 614 batches and verified 58,944 outputs against single-thread CPU references. This excludes the previously published comparison. The audit checks dimensions, order, logged forecasts, device choices, worker timing summaries and matched pair counts. The stored CSV files allow reanalysis without downloading images.

- NASA [fresh runs](results/nasa/runs.csv) and [archived calibration runs](results/archived/nasa/runs.csv)
- [Seneca runs](results/seneca/runs.csv) and [Aukerman runs](results/aukerman/runs.csv)
- [Analysis](analyze.py) and [input preparation](prepare.py)

## Reproduction

Run `python3 research/validation/analyze.py` from the project root to audit the saved files. For a new experiment, build the Release CUDA configuration and prepare the [NASA inputs](../congestion/README.md#reproduction). The preparation script needs Python, NumPy and OpenCV. Choose unused output directories.

```bash
python3 research/validation/prepare.py
app=./build/gpu/heteroflow
out=build/new-validation
"$app" --calibrate build/validation/new-profile.csv
"$app" --benchmark-gray-validation build/validation/new-profile.csv build/highres/nasa-native "$out/nasa"
for name in seneca aukerman; do
  "$app" --benchmark-operation build/validation/new-profile.csv "build/validation/$name" "$out/$name"
done
"$app" --benchmark-gray-validation research/operation/results/nasa/calibration.csv build/highres/nasa-native "$out/archived/nasa"
python3 research/validation/analyze.py "$out"
```
