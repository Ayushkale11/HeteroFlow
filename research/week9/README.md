# HeteroFlow Week 9 — Where do slow image jobs lose time?

**Research question.** Can a CPU/GPU dispatcher reduce the 95th percentile of image completion latency by learning queue-wait errors separately from post-start errors, while keeping throughput close to its existing queue-aware policy?

**Status.** Targeted literature review, reproducible pilot analysis and proposed study. No new scheduling policy has been tested. The pilot uses [Week 7 measurements](../../benchmarks/week7) and the [Week 8 implementation](../../src/batch.cpp) at commit 30ef5b8.

## 1. What previous work already establishes

I searched for heterogeneous earliest finish time, data-aware scheduling, stochastic completion time, CPU/GPU image pipelines, prediction uncertainty, queue delay, tail latency and heterogeneous inference. I selected work that changes either the novelty claim, the comparison policy or the measurement plan. This is a focused review of accessible papers, author copies, indexed abstracts and one project tutorial. It is not a systematic review. The 2026 preprint is listed separately from peer-reviewed evidence.

| Work | Relevant evidence | Consequence for HeteroFlow |
|---|---|---|
| Topcuoglu, Hariri & Wu (2002), [Performance-effective and low-complexity task scheduling for heterogeneous computing](https://doi.org/10.1109/71.993206) | HEFT prioritizes dependent tasks and assigns them by estimated finish time. | Earliest finish is established. Here independent images arrive online. We do not implement HEFT’s graph ranking. |
| Smith et al. (ICPP 2009), [Stochastic-Based Robust Dynamic Resource Allocation in a Heterogeneous Computing System](https://www.engr.colostate.edu/~aam/pdf/conferences/121.pdf) | The completion distribution incorporates queued work and conditions the active task on elapsed execution. See the discussion of the GT operator. | This is a close conceptual precedent. Accounting for uncertain remaining work is already known. Compare with a distribution-based queue model. |
| Augonnet et al. (ICPADS 2010), [Data-Aware Task Scheduling on Multi-Accelerator based Platforms](https://www.par.univie.ac.at/project/peppher/publications/icpads10.pdf) | StarPU evaluates transfer cost prediction and prefetching in accelerator scheduling. Its [runtime tutorial](https://starpu.gitlabpages.inria.fr/tutorials/2019-05-EXA2PRO/) also describes performance model calibration. | Transfer timing and measured costs are baseline features. Retain both across comparisons. |
| Teodoro et al. (IPDPS 2013), [High-throughput Analysis of Large Microscopy Image Datasets on CPU-GPU Cluster Platforms](https://pubmed.ncbi.nlm.nih.gov/25419546/) | The indexed abstract describes a heterogeneous pipeline for large pathology images on a distributed platform. | CPU/GPU image processing has application precedents. Our scope is a single host and short individual filters. Avoid direct comparisons of raw images/s across systems. |
| Li et al. (IEEE Transactions on Computers, 2014), [Scheduling Precedence Constrained Stochastic Tasks on Heterogeneous Cluster Systems](https://www.cs.newpaltz.edu/~lik/publications/Xiaoyong-Tang-IEEE-TC-2014.pdf) | Models random execution and communication times in task graphs and studies expected application completion time. | A standard-deviation penalty alone is weak grounds for novelty. Per-image p95 is different from whole-graph completion. |
| Gentry, Denninnart & Salehi (IPDPS 2019), [Robust Dynamic Resource Allocation via Probabilistic Task Pruning in Heterogeneous Computing Systems](https://hpcclab.org/paperPdf/ipdps19/ipdps19.pdf) | Combines execution distributions along a queue and considers deferring or dropping tasks under deadlines. | Model the queue as well as the incoming task. Keep all valid images and account for every failure so dropping work cannot improve the result. |
| Wydrowski et al. (NSDI 2024), [Load is not what you should balance: Introducing Prequal](https://www.usenix.org/conference/nsdi24/presentation/wydrowski) | PReQuaL routes distributed requests using estimated latency and active requests in flight. | Include a simple load-sensitive baseline. Device counters are cheap and may capture much of the benefit. |
| Wang et al. (IEEE TPDS 2025), [A Tail Latency SLO Guaranteed Task Scheduling Scheme for User-Facing Services](https://ieeexplore.ieee.org/document/10891045/) | TailGuard translates query-level latency objectives into deadlines before dequeueing tasks in a fan-out service. | Queue delay deserves a separate measurement. Our independent images have no query fan-out or formal deadline guarantee. |
| Cao et al. (2026 preprint), [EdgeServing: Deadline-Aware Multi-DNN Serving at the Edge](https://arxiv.org/abs/2605.05527) | Considers how inference scheduling changes future queues on a shared GPU and uses early exits. | Measure how today's decision affects subsequent waiting. HeteroFlow keeps output fidelity fixed and routes whole jobs between two devices. |

**Novelty boundary.** These studies rule out strong claims that heterogeneous placement, transfer awareness, queue uncertainty or tail-aware scheduling are new. They do not settle the comparative question below for this particular short-job workload. Before submission, extend citation tracking from Smith, Gentry and StarPU, search IEEE Xplore, ACM DL and recent proceedings for conditional latency quantiles, residual learning, dispatch under service-time uncertainty and heterogeneous image streams, and record inclusion and exclusion decisions. Verify any close recent preprints against their full methods. Do not claim priority based on this search.

## 2. A result already visible in the logs

Run `python3 research/week9/analyze.py` from the repository root. The [script](analyze.py) needs only the Python standard library. It checks job IDs, p95 and throughput against all 120 [run summaries](../../benchmarks/week7/runs.csv) and reads 2,880 [job records](../../benchmarks/week7/jobs.csv). The diagnosis uses only the 360 burst jobs assigned by auto. In service mode the estimate omits queue time, so the subtraction below would be wrong.

For the selected device only, let W be its predicted wait and F its estimated total at dispatch. Let Q be queue_ms and L be latency_ms. All values are milliseconds.

- Wait error = Q − W.
- Post-start error = (L − Q) − (F − W).
- Total error = L − F = wait error + post-start error.

Positive error means the prediction was too optimistic. Post-start time includes worker overhead. It can differ from service_ms. The split is an accounting identity, not a causal decomposition. A previous job taking longer can increase the next job’s wait. Absolute errors can cancel in the signed total.

| Filter | Jobs with larger absolute wait error, all 120 | Same count in slowest two per run, 10 total | Median absolute wait error, slow subset | Median absolute post-start error, slow subset |
|---|---:|---:|---:|---:|
| Grayscale | 85 | 9 | 1.528 ms | 0.589 ms |
| Gaussian blur | 77 | 1 | 0.393 ms | 1.932 ms |
| Sobel | 90 | 8 | 6.046 ms | 4.214 ms |

For each 24-image run the nearest-rank p95 is observation 23. The diagnostic subset includes observations 23 and 24 in each of five runs. It is an exploratory top-two subset (8.3%), not a population estimate for the slowest 5%. In blur the larger error switches from waiting for most jobs to post-start for most slow jobs. This is a reason to test the split, not proof that the split fixes tail latency.

| Burst filter | CPU images/s | Auto images/s | CPU p95 | Service-only p95 | Auto p95 |
|---|---:|---:|---:|---:|---:|
| Grayscale | 1,157 | 1,349 | 8.966 ms | 9.435 ms | 10.875 ms |
| Blur | 518 | 962 | 19.793 ms | 24.447 ms | 12.232 ms |
| Sobel | 207 | 540 | 51.657 ms | 36.493 ms | 21.884 ms |

Entries are medians of five per-run metrics. The benchmark shuffles once with seed 701 and reuses one resolution order across all 120 runs. Each run uses a closed window of one or eight jobs, not a stream arriving independently of completions. The log records only the selected path. It cannot show that switching an individual job would have helped. One machine, one order and five short runs cannot support general performance claims.

## 3. Candidate contribution

**Working title.** Predicting Queue Wait and Processing Errors Separately for CPU–GPU Image Dispatch

**Gap to test.** A simple estimate of total completion time treats two different errors alike. A long wait can depend on the work ahead, while post-start cost depends on the new image. Can we exploit this distinction with small online histories, at lower overhead than modeling an entire queue distribution? Does it beat simply fixing the coarse image sizes or learning one total error?

A useful paper would contribute an error analysis by operation, a lightweight dispatcher and a reproducible comparison showing when each approach wins. A well-supported negative result about the limits of extra prediction work would also be informative.

### Proposed method for Week 10

1. Keep the four CPU workers, ordered device queues, eight-job cap, GPU transfer accounting, existing 80/20 service update, 5% CPU preference, correctness checks and fallback policy fixed. Leave auto unchanged as a baseline.
2. At enqueue, save each candidate’s predicted wait W, service S, active-job elapsed time, pending count, operation, pixel count and prediction timestamp. Record actual worker start and finish times. Compute the two signed errors above only after completion of a successfully assigned job. Log fallback separately and retain its latency in operational results.
3. For each device and operation, group wait errors by queue state (idle, active only, 1–2 pending, 3+ pending). Group post-start errors by resolution, separating 720p and 1080p. Use the last 128 completed observations per group. Back off to device and operation when fewer than 32 observations exist, then to zero correction if still sparse. Never add a wait penalty to an idle device with no work ahead. Mark stale groups and report how often the policy falls back.
4. For each error history calculate the positive part of its empirical 90th percentile, called U_wait and U_work. Use a nearest-rank quantile. Score each device in ms as **W + S + a × U_wait + b × U_work**. Choose CPU if its score is at most 1.05 times GPU’s score. Fit nonnegative a and b on development traces only. Use a small fixed grid such as 0, 0.25, 0.5 and 1. These are starting choices, not discovered optima.
5. This score is a routing heuristic. Adding two quantiles does not give the quantile of their sum. Correlation, double counting and scarce device samples can hurt. Log component scores, model age, fallback counts and decision duration. Compare with a single total-error correction using the same history budget and access to the same features. Refresh histories using identical calibration traffic across learned policies, account for its cost and test a no-refresh variant.

**Worked example, illustrative only.** A CPU forecast of 3.0 ms and GPU forecast of 2.6 ms select the GPU. With a = b = 0.5, CPU margins of 0.1 and 0.3 give 3.2 ms. GPU margins of 1.2 and 0.4 give 3.4 ms. The CPU now wins because the GPU wait estimate has recently been too low. The actual benefit must be measured with a fresh run.

## 4. Experiment plan and decision rule

**Primary hypothesis.** For mixed-resolution grayscale bursts on held-out traces, separate corrections lower arrival-to-completion p95 versus auto and a matched single-error baseline, with throughput at least 95% of auto. The 5% throughput tolerance is a proposed study decision, independent of the scheduler’s 5% tie rule. Secondary questions cover blur, Sobel, low load, model overhead and generalization.

- **Comparators.** Retain cpu, gpu, service and auto. Add auto with only the 720p/1080p split, a device-aware shortest-queue rule with predicted service as tie-break, a single total-error quantile, wait-only, post-start-only and both corrections. Include a sampled queue-completion comparator inspired by Smith et al., conditioning active work on elapsed time. State which parts are adaptations. Do not call a reimplementation StarPU or HEFT.
- **Workload.** Use distinct seeds for development and final testing. Start with 30 held-out paired traces of at least 1,000 images per primary condition and check precision with a separate pilot. Generate images incrementally, avoiding thousands of resident 4K buffers. Keep identical arrival times and images across policies. Include uniform, mixed and size-clustered orders, controlled CPU/GPU interference and a real image collection with documented license and preprocessing. Validate on a second CPU/GPU pair if available. Otherwise restrict claims to this host.
- **Arrival timing.** Keep the existing closed-loop benchmark for continuity. Add scheduled arrivals independent of completions at low, medium and near-saturation loads defined in advance relative to baseline capacity. Track scheduled arrival, admission, dispatch, worker start and finish on one steady clock. Include waiting outside the eight-job window in the primary latency. Count all arrivals, verify output integrity and drain the backlog. Report sustained overload separately. Measure file reading and saving in a separate end-to-end run.
- **Fairness.** Rotate or randomize policy order within trace blocks. Fix compiler, clocks or power mode where possible, warm-up, threading, data and transfer behavior. Reset model state between independent runs. Implement the same features and comparable memory and tuning budgets for the matched controls. Never learn from future samples or an unexecuted device. Record thermals, driver, toolkit, seeds, raw logs and code revision.
- **Analysis.** Compute p50, p95, p99, images/s, scheduler overhead, both residuals, CPU/GPU shares, failures and memory per run. Pair runs by seed and machine. Bootstrap whole trace pairs, not individual jobs, for 95% intervals on geometric mean ratios. Predeclare the primary comparisons and adjust for multiple tests. Report both devices individually and show the throughput–latency frontier. Treat p99 and subgroup effects as exploratory until adequately powered.
- **Decision.** Support the primary claim only if adjusted upper bounds for both p95 ratios are below 1 and the lower throughput bound versus auto is at least 0.95. If a simpler model matches it, report that result. If improvements vanish after separating resolutions, attribute the gain to size modeling. Never substitute an exploratory win for the primary claim.

**Next implementation step.** Extend the benchmark logger and arrival generator first. Unit-test the error identity, bounded history, cold start, idle-device rule, no updates on failure and reproducibility. Freeze the evaluation traces before tuning. No Week 9 result demonstrates a faster new scheduler yet.
