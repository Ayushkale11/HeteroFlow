# HeteroFlow interview demo

[Watch the 87-second replay](HeteroFlow.mp4). The silent video combines timestamped terminal output and image results from a local run with a separate Week 7 burst replay.

Build the [CUDA configuration](../README.md#run-on-an-nvidia-gpu) with tests enabled. From the repository root in Ubuntu, run

```bash
python3 demo/run.py
```

The script recalibrates on the current machine and writes a fresh directory under `build/gpu`. Open `auto/decisions.csv` to match each numbered PNG to its source. The three checkerboards vary in resolution so the image content stays simple while the transfer cost changes.

## Two-minute walkthrough

**Open the crop and the 4K image.** “I wanted to know which processor could get a finished image back to the CPU sooner. For Sobel, both paths convert to grayscale and measure brightness changes in two directions. On the GPU I keep the grayscale image in device memory between kernels.”

**Show the live results.** “I compare all four modes pixel by pixel against a single-threaded reference. Two force a device. The other two choose a device, and only one of those accounts for the queue. The GPU estimate includes the upload and download.”

**Compare prediction with measurement.** The recorded [calibration](calibration.csv) gave a 4K GPU estimate of 5.001 ms. The [automatic routing log](decisions.csv) shows an actual latency of 13.158 ms. Calibration uses warmed-up runs, while this batch had just three images. Check `service_ms` and `latency_ms` before drawing conclusions about speed. Only the selected device ran that job in automatic mode.

**Replay the burst.** In [the recorded job log](../benchmarks/week7/jobs.csv), filter for Sobel, burst, auto, repeat 1, ID 3. The GPU needed an estimated 1.424 ms for processing, but it already had 5.797 ms of work. The CPU estimate was 2.065 ms, so the scheduler chose it. Actual CPU latency was 4.189 ms. The log measures the selected path only.

**Finish with a trade-off.** Show the [comparison chart](../benchmarks/week7/comparison.png). “Queue-aware scheduling improved burst blur throughput from 677 to 962 images per second over the policy that ignored queues. For grayscale bursts, CPU alone had better p95 latency, 8.97 ms versus 10.88 ms with automatic routing. If I had a strict latency target, I’d test a policy that penalizes high-variance finish times.”

## Interview questions

- **Why use a moving average?** It gives the latest successful processing time 20% weight. I measure queue wait separately so I only count it once.
- **Why keep the basic blur kernel?** It beat the tiled kernel at every tested size on the RTX 3050. Loading a tile and synchronizing its threads also take time.
- **What happens if CUDA fails?** The scheduler keeps the original input, retries the active job on the CPU, moves pending GPU work to the CPU queue and disables GPU routing for that batch.
- **How far do these results generalize?** The benchmark used synthetic images, one laptop and four CPU workers. It excluded decoding and file I/O. A production evaluation would also measure the target workload and end-to-end time.
