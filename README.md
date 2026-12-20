# HeteroFlow

[Watch the 87-second demo](demo/HeteroFlow.mp4) · [Run it locally](demo/README.md) · [View benchmark results](benchmarks/week7/comparison.png)

HeteroFlow is a C++17 image processing project built around one question. **For the next image in a batch, which processor can return the finished pixels sooner?**

A traffic camera might produce a small license plate crop and a full 4K frame at the same time. The CPU can start on the crop immediately. The GPU can process thousands of pixels in parallel, but the frame has to travel there and back. If several frames are already waiting, even a large image might finish sooner on the CPU.

HeteroFlow makes that choice for each image using measured processing times and the work already queued on each device.

**Project status.** Grayscale, Gaussian blur and Sobel edge detection run on [the CPU](src/cpu.cpp) or [an NVIDIA GPU](src/kernels.cu). [Batch mode](#process-a-folder) uses the calibrated processing times and current queues to pick a device per image. [Compare scheduling policies](#compare-scheduling-policies) on mixed image sizes. [Run the current build](#try-it-on-ubuntu).

## How a batch moves through HeteroFlow

```mermaid
flowchart TD
    A[Folder of PNG and JPEG images] --> B[OpenCV reader]
    B --> C{Scheduler}
    C --> D[CPU queue]
    C --> E[GPU queue]
    D --> F[OpenMP workers]
    E --> G[Upload → CUDA kernels → Download]
    G -->|CUDA failure| D
    F --> H[Completed image in CPU memory]
    G -->|Success| H
    H --> I[PNG writer and CSV log]
    H --> J[Timing history]
    J --> C
```

Each job carries an ID, a decoded 8-bit BGR image, an operation, and an enqueue time. The scheduler assigns the whole image to one device. That lets the CPU work on a crop while the GPU processes a different frame. The ID keeps each result paired with its input even when jobs finish out of order.

The queues have a size limit so a burst of large images can’t consume all available memory. The reader pauses when there’s no room. A corrupt file gets an error entry in the log. If CUDA fails, the CPU retries the job using the original input buffer. The writer saves one result per successful job and records any fallback.

## How the scheduler chooses

The finish line is the moment the processed image is back in CPU memory, ready to save. The scheduler estimates the time from now to that point for both devices.

| Path | Estimated time to finish |
| --- | --- |
| CPU | Queue wait + CPU processing |
| GPU | Queue wait + upload + kernel execution + download, including launch and synchronization overhead |

Here’s an example using **illustrative numbers**. The same 4K frame changes destinations when the GPU queue fills up.

| Image | CPU estimate | GPU estimate | Choice |
| --- | ---: | ---: | --- |
| Small crop | 0.8 ms | 1.3 ms | CPU |
| 4K frame, both idle | 18 ms | 8 ms | GPU |
| 4K frame, GPU busy | 18 ms | 14 ms waiting + 8 ms processing | CPU |

**Calibration.** Group images by operation and pixel count. Warm up both processors, run ten trials per group, and use the median time for each device. Recalibrate periodically so a device that rarely gets selected can become competitive again.

**Queue wait.** Add the estimated time left on the running job to the predicted processing times of the jobs ahead. A single CPU job can use several threads, so the estimate treats the CPU team as one processor.

**Learning from completed jobs.** Update the successful device’s estimate with 80% of the old value and 20% of the latest processing time. An 8 ms estimate followed by a 10 ms sample becomes 8.4 ms. Queue wait stays out of that sample because the scheduler already counts it separately.

**Close calls.** The scheduler favors the CPU when estimates are within 5%, leaving the GPU free for other work. The CPU also handles uncalibrated groups and runs where CUDA is unavailable. Both adaptive policies use the same 5% margin, so the benchmark isolates the effect of including queue waits.

## Image operations

| Operation | Pixel calculation | Correctness check |
| --- | --- | --- |
| Grayscale | Round `0.299R + 0.587G + 0.114B` to the nearest integer | Pure red becomes 76 |
| Gaussian blur | Average a 3 × 3 grayscale neighborhood with weights of 4 at the center, 2 on the sides, and 1 at the corners. Divide the weighted sum by 16 and round. | A white dot on black becomes 64 at the center |
| Sobel edges | Compute horizontal and vertical grayscale gradients, round their magnitude, and clamp it to 255 | A flat image gives zero. A sharp step produces a bright edge. |

Both neighborhood filters use the nearest valid pixel at the image border. The single-threaded CPU result is the reference for checking every other implementation.

### CPU and CUDA execution

The CPU workers split the output by rows. All workers finish grayscale before blur or Sobel starts. They can then read neighboring rows from the same grayscale image while writing to separate rows of a new image.

The CUDA design uses one worker, one stream, and reusable device buffers. Each 16 × 16 block assigns one thread per output pixel. A 641 × 479 image needs 41 × 30 blocks, so threads outside the image must skip the output write. For blur and Sobel, the intermediate grayscale image stays on the GPU.

GPU Sobel and the optional shared-memory blur use an 18 × 18 tile for each 16 × 16 block. Each block loads its tile and a one-pixel border so neighboring threads can reuse pixels. Every thread must reach the synchronization barrier before the block starts computing, including threads beyond the image edge.

## Compare scheduling policies

See the [Gaussian blur investigation](research/blur/README.md) and the [native high-resolution comparison](research/congestion/README.md) for GPU queue measurements. The experimental `guarded` and `dynamic` modes check whether a CPU worker should take a large waiting image from the GPU queue. Use `--benchmark-congestion` to compare both with `auto` and `ready`.

The experimental [pixel-count predictor](research/pixels/README.md) estimates CPU and GPU time from the actual image dimensions and learns from completed jobs. Try `pixel` in place of `auto` or `pixel-dynamic` in place of `dynamic`. The first improved Gaussian blur timing estimates on both native datasets. Throughput gains were inconclusive, so `auto` remains the default recommendation.

The [GPU queue experiment](research/pressure/README.md) adds `pressure` and `pixel-pressure`. When the GPU is backed up, these modes can send a close decision to the CPU. Compared with `auto`, `pressure` cut the 95th percentile of GPU queue wait for grayscale by about 16.5% on both datasets. Overall throughput gains were inconclusive. Run `--benchmark-pressure` to compare all eight policies on the same image orders.

The experimental [operation-aware scheduler](research/operation/README.md) selects a rule for each filter. Use `operation` as the batch mode to try guarded GPU queue relief for grayscale, earliest predicted finish for Gaussian blur and a bounded GPU preference for Sobel. Use `--benchmark-operation` to compare all nine policies on the same native images.

The [independent validation study](research/validation/README.md) revisits NASA grayscale with balanced execution orders and tests all nine modes on Seneca and Aukerman. No throughput gain over `auto` was conclusive on the new collections. Seneca Sobel throughput fell 13.11%. Keep `auto` for general use.

[Phase 2](research/phase2/README.md) repeated Sobel under CPU and GPU monitoring. The earlier Seneca regression did not recur. The experimental fallback switched in every trial without a consistent advantage over staying with `operation`. Run `--benchmark-sobel-validation` to compare the three strategies.

The [Week 11 comparison](research/week11/README.md) tests separate 720p estimates (`split`), capped uncertainty adjustments with idle-worker reassignment (`balanced`) and choosing again when a worker finishes (`ready`). Across two experiments, no new policy consistently improved on `auto`. Use `--benchmark-compare` and `--benchmark-ready` to reproduce the two stages.

For the research extension, see the [Week 9 literature review](research/week9/README.md) and [Week 10 adaptive scheduler and pilot results](research/week10/README.md). The experimental batch modes are `adaptive`, `wait-only`, `work-only` and `total-error`. Use `--benchmark-adaptive` for the longer comparison. The original `auto` policy had lower p95 latency than `adaptive` on all three pilot workloads.

On an Intel Core i7-13650HX and RTX 3050 Laptop GPU, queue-aware scheduling processed 962 blur images/s in bursts, compared with 677 when ignoring queues, 518 on CPU and 499 on GPU. Throughput and latency can favor different policies. For burst grayscale, automatic scheduling reached 1,349 images/s but had a higher p95 latency than CPU alone (10.88 vs 8.97 ms).

[View the comparison chart](benchmarks/week7/comparison.png) · [Inspect the raw measurements, calibration and hardware](benchmarks/week7)

The experiment compares four policies on the same shuffled mix of crops, 720p, 1080p, and 4K images. Calibration uses a separate set of images.

| Policy | What it measures |
| --- | --- |
| CPU only | Performance of the OpenMP implementation |
| GPU only | CUDA performance including both transfers |
| Automatic, processing time only | How well image size and operation predict the best device |
| Automatic, including queue wait | How much the current load changes the outcome |

After the CUDA build, run these commands from the project root. Choose a new results directory. The optional chart command requires Python 3 and Matplotlib.

```bash
./build/gpu/heteroflow --calibrate build/gpu/profile.csv
./build/gpu/heteroflow --benchmark build/gpu/profile.csv build/gpu/results
python3 tools/plot_benchmark.py build/gpu/results
```

Each run uses 24 synthetic images in a fixed shuffle, six per size. Each operation runs five times per policy with one job in flight, then five times with up to eight in flight. Policy order rotates. Workers warm up on a 4K frame before timing, with four OpenMP threads on the CPU. Input generation, disk I/O and pixel checks happen outside the timed interval. Every image must match the single-threaded reference.

`jobs.csv` records the two estimates, predicted waits, actual queue delay, service time and enqueue-to-completion latency. `runs.csv` reports median latency, p95 at rank `ceil(0.95 * count)` and throughput in images per elapsed batch second. The chart shows the median of each metric across the five runs. The results directory also contains the calibration used for the experiment.

## Try it on Ubuntu

These commands work on Ubuntu 22.04, including under WSL 2. Start in the root of the repository.

```bash
sudo apt update
sudo apt install build-essential cmake libopencv-imgcodecs-dev python3
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j 2
```

Run all three operations on the included color bars. The results go into the build directory so you can compare them with the samples below.

```bash
./build/heteroflow samples/colors.png build/gray.png
./build/heteroflow samples/colors.png build/blur.png blur 4
./build/heteroflow samples/colors.png build/sobel.png sobel 4
```

| Input | Grayscale | Gaussian blur |
| --- | --- | --- |
| ![Five color bars](samples/colors.png) | ![Five gray bars](samples/gray.png) | ![Gray bars with softened edges](samples/blur.png) |

The two gray images look almost identical at this scale. Zoom in where the red and green bars meet. Across four pixels, the sharp jump from `76, 76, 150, 150` becomes `76, 95, 132, 150`. The middle of each bar stays the same because all its neighbors have the same brightness.

## Run it on your own image

```text
./build/heteroflow <input-image> <output.png> [grayscale|blur|sobel] [1|4|cpu|gpu]
```

Use a PNG or JPEG as input and choose a separate PNG for the output. The defaults are `grayscale` and one thread. By default, `cpu` and `4` request four workers. Use `--worker-count` to see the hardware-selected count. Prefix a command with `--threads auto` and use `cpu` to select it, for example `heteroflow --threads auto input.png edges.png sobel cpu`. Explicit `1` and `4` stay fixed. Both `blur` and `sobel` include grayscale conversion, so you can pass the original color image directly.

## Check the results

```bash
ctest --test-dir build --output-on-failure
```

The [grayscale test](tests/cpu_test.cpp) checks six known colors in a cropped image. The [blur test](tests/blur_test.cpp) checks a single pixel, a white dot on black, and an edge.

The [threading test](tests/thread_test.cpp) measures the team size inside all three operations and compares every output pixel against the single-threaded reference. Four workers can’t split 479 rows evenly, so the 641 × 479 input exercises the last few rows. If OpenMP limits the team to fewer than four workers, CTest marks this check as skipped.

The [command-line test](tests/cli_test.cmake) runs both conversions in a fresh directory, compares the saved PNGs with the samples, and checks that a corrupt input fails without producing an output file.

The [median test](tests/median_test.cpp) checks the two middle values of ten unsorted samples. The [calibration test](tests/calibration_test.py) uses the Python standard library to verify the CSV layout, timing values, trial counts, and behavior after a failed write.

## Run on an NVIDIA GPU

The optional GPU build requires a CUDA-capable GPU, a compatible driver, and the CUDA Toolkit. The commands below target the RTX 3050 Laptop GPU with CUDA 12.8. For a different GPU, set the architecture to its compute capability without the decimal point.

```bash
cmake -S . -B build/gpu -DCMAKE_BUILD_TYPE=Release -DHETEROFLOW_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86
cmake --build build/gpu -j 3
./build/gpu/heteroflow samples/colors.png build/gpu/gray.png grayscale gpu
./build/gpu/heteroflow samples/colors.png build/gpu/blur.png blur gpu
./build/gpu/heteroflow samples/colors.png build/gpu/sobel.png sobel gpu
ctest --test-dir build/gpu --output-on-failure
```

The [GPU test](tests/gpu_test.cpp) checks each pixel against the single-threaded CPU reference for all three operations and both blur kernels. It includes single-row and single-column crops, a 641 × 479 crop and a 1080p frame. Run `./build/gpu/gpu_test` to see the largest difference and its coordinates for each case.

### Compare the CUDA blur kernels

```bash
./build/gpu/heteroflow samples/colors.png build/gpu/shared.png blur gpu-shared
./build/gpu/blur_benchmark
```

The [benchmark](src/blur_benchmark.cpp) compares the original and shared-memory blur on the same five inputs. Both use 16 × 16 blocks. After two warm-ups per kernel, it alternates the order for ten trials and checks each result against the CPU. CUDA events measure blur alone. The host timer includes upload, grayscale conversion, blur, synchronization and download.

On the RTX 3050 Laptop GPU the original blur kernel was faster at all five sizes, so it remains the default for GPU blur and calibration. Use `blur gpu-shared` to run the tiled version directly. Sobel uses the tiled kernel on the GPU.

## Calibrate the processors

Run this in Ubuntu after building with CUDA. The CPU-only build supports the same flag and emits CPU rows only.

```bash
./build/gpu/heteroflow --calibrate build/gpu/calibration.csv
```

Run calibration again to include Sobel. Profiles created before Sobel support still work for grayscale and blur. Automatic mode uses the CPU for operations missing from the profile.

Pass a CSV filename to protect the previous results. HeteroFlow replaces the file only after the new data has been written and synced successfully. Omit the filename to print the completed CSV to standard output. Shell redirection with `>` truncates an existing file before HeteroFlow starts.

The [calibration run](src/timing.cpp) generates reproducible 320 × 240, 1920 × 1080, and 3840 × 2160 images. Each operation gets one warm-up per backend followed by ten measured trials, alternating which backend goes first. Every result must match the single-threaded reference. Calibration uses four OpenMP workers by default. Use `--threads auto --calibrate aware.csv` for the hardware-selected team, then use `--threads auto` with that profile when running batches. Recalibrate when changing hardware or worker limits. See the [paired thread experiments](research/phase4/README.md).

Use `median_total_ms` to compare devices. The steady clock starts after decoding and stops when the output is in CPU memory. File I/O and correctness checks fall outside that interval. A single command-line conversion includes startup costs. Calibration reuses the CUDA context, device buffer, and events after warm-up.

The GPU columns show separate CUDA event medians for upload, kernels, and download. Blur includes both kernels. These medians can sum to a different value than the host total because each column is aggregated independently and the host also measures runtime overhead.

## Process a folder

After calibration, run the [scheduler](src/batch.cpp) on a folder of PNG or JPEG files. Choose a new output directory for each run.

```bash
./build/gpu/heteroflow --batch samples build/results blur auto build/gpu/calibration.csv
```

Choose `grayscale`, `blur` or `sobel` for the batch. Replace `auto` with `cpu` or `gpu` to force a path, or `service` to compare processing costs while ignoring both queue waits. Automatic mode uses the CPU when the optional profile is missing, a group lacks calibration, or CUDA is unavailable. Forced GPU mode requires a working device at startup.

If you supply a profile, use the ten-column CSV from `--calibrate`. Malformed rows stop the batch before it creates the output directory. Automatic routing needs both CPU and GPU measurements for the same operation and size group. A missing pair keeps that group on the CPU for the entire batch.

The reader sorts filenames and assigns numeric IDs. Up to eight decoded jobs can be in flight. Each successful input produces an ID-named PNG. In `decisions.csv`, match the input filename to the output ID and compare the two predicted finish times. In `auto`, each prediction includes its queue wait. Blank predictions indicate missing timing information or an unavailable processor. Service time measures processing alone, while latency starts at enqueue and ends when the result reaches CPU memory.

The initial size groups use pixel count. Small images have up to 640 × 480 pixels, medium images have up to 1920 × 1080, and larger images use the 4K calibration. Timing updates apply within a batch. Rerun calibration to refresh the starting values for future batches.

The [project brief](HeteroFlow.docx) includes the full build sequence, filter specifications, and demo plan.
