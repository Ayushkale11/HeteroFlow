# Phase 3 | Sobel on a second CPU and GPU

Keep auto as the default. The gains measured on the [Phase 2 laptop](../phase2/README.md) did not consistently carry over to the hosted runtime. Neither alternative demonstrated a reliable advantage in throughput or p95 latency on either collection.

The [Colab run](results/colab-t4/hardware.json) used an Intel Xeon at 2.00 GHz, two logical CPUs available to the process, a Tesla T4, CUDA 13.0 and driver 580.82.07. The same four OpenMP workers used on the laptop shared those two logical CPUs. This tests portability of the fixed configuration. The change in CPU resources, GPU, software stack and shared host prevents attributing the result to any one component.

## Findings

Each comparison is relative to auto on the same machine. Positive throughput and negative p95 latency changes are favorable. The T4 intervals use 10,000 paired bootstrap resamples of 18 matched shuffles and are exploratory.

| Dataset | Mode | Laptop throughput | Colab throughput [95% interval] | Colab latency p95 |
|---|---|---:|---:|---:|
| Seneca | operation | +8.83% | -11.82% [-25.07%, +3.57%] | +17.08% |
| Seneca | fallback | +5.14% | -8.00% [-20.40%, +7.37%] | +13.33% |
| Aukerman | operation | +5.88% | +0.03% [-11.27%, +12.97%] | -5.53% |
| Aukerman | fallback | +9.10% | +1.34% [-9.12%, +12.91%] | -3.52% |

Fallback switched in all 36 trials. Versus staying with operation it raised the throughput estimate by 4.32% on Seneca and 1.30% on Aukerman. Both intervals include zero. For a follow-up, compare two and four CPU workers on the same hosted configuration using independent calibrations.

## Verification

The notebook pinned HeteroFlow at 66d3e8a1b8e78e86909e372b687b1eaca2686a02. The [CPU build](results/colab-t4/cpu-tests.txt) passed 12 tests and the [CUDA build](results/colab-t4/gpu-tests.txt) passed 23. All 108 runs completed with 10,368 outputs verified against single-thread references. Job IDs, image IDs, dimensions and trial orders matched the Phase 2 logs. The local replay reproduced the [downloaded comparison](results/colab-t4/comparison.txt). There were 830 timed telemetry samples on Seneca and 1,593 on Aukerman. Maximum within-trial sampling gaps were below 200 ms.

From the repository root, audit the saved results with Python 3.10 or newer.

    python -B research/phase3/run.py --audit research/phase3/results/colab-t4

Use the private HeteroFlow-Phase3.ipynb notebook for another hosted run. It contains the source, tests and reference summary and downloads the pinned input photos. Keep its result ZIP before the runtime expires.
