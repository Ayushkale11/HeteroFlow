"""Check queue decisions and compare native workloads using paired shuffles."""
import math
import sys
from pathlib import Path
from statistics import mean, median

here = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(here.parent))
from congestion.analyze import audit, paired, p95, read, validate
from pixels.analyze import forecast_error

pairs = {"pressure": "auto", "pixel-pressure": "pixel"}
policies = ("auto", "pressure", "pixel", "pixel-pressure",
            "ready", "guarded", "dynamic", "pixel-dynamic")
aliases = {"pixel": "auto", "pixel-dynamic": "dynamic",
           "pressure": "auto", "pixel-pressure": "auto"}
metrics = ("GPU_p95", "CPU_p95", "all_p95", "mean_wait", "latency_p95", "images/s")


def check_route(row):
    # audit() maps pressure modes to auto for history replay. Only a logged
    # override can deviate from the ordinary 5% tie rule.
    if row["reason"] == "gpu_pressure":
        assert row["mode"] == "auto" and row["backend"] == "cpu"
        assert not row["cpu_score_ms"] and not row["gpu_score_ms"]
        return
    validate(row)


def verify_pressure(job):
    cpu = float(job["cpu_estimate_ms"])
    gpu = float(job["gpu_estimate_ms"])
    wait = float(job["gpu_wait_ms"])
    service = gpu - wait
    assert service > 0
    # Compute in service units independently of the C++ time-domain rule.
    allowance = service * min(.8, .4 * max(0, wait / service - 1.5))
    if cpu <= gpu:
        reason = "cpu_sooner"
    elif cpu <= 1.05 * gpu:
        reason = "within_5_percent"
    elif cpu <= 1.05 * gpu + allowance:
        reason = "gpu_pressure"
    else:
        reason = "gpu_sooner"
    assert reason == job["reason"]
    assert job["backend"] == ("gpu" if reason == "gpu_sooner" else "cpu")


def summarize(jobs, runs, op, mode, trials):
    samples = []
    overrides = 0
    for trial in range(1, trials + 1):
        key = (op, trial, mode)
        batch, run = jobs[key], runs[key]
        overrides += sum(j["reason"] in ("gpu_pressure", "gray_pressure", "sobel_gpu_margin") for j in batch)
        waits = [float(j["queue_ms"]) for j in batch]
        device = [p95([float(j["queue_ms"]) for j in batch if j["backend"] == d])
                  for d in ("gpu", "cpu")]
        samples.append((*device, p95(waits), mean(waits),
                        float(run["p95_ms"]), float(run["images_per_second"])))
    return list(zip(*samples)), overrides


def check(folder):
    jobs, runs = audit(folder, aliases, policies, check_route)
    anchors = {(r["operation"], r["backend"], r["group"]):
               (int(r["width"])*int(r["height"]), float(r["median_total_ms"]))
               for r in read(folder, "calibration.csv")}
    for (op, trial, mode), batch in jobs.items():
        forecast_error(batch, anchors, ("pixel", "pixel-pressure", "pixel-dynamic"))
        for j in batch:
            if mode in pairs:
                verify_pressure(j)
            else:
                assert j["reason"] != "gpu_pressure"
            assert 0 <= float(j["queue_ms"]) <= float(j["latency_ms"])
    print("Medians", *metrics, "overrides")
    for op in ("blur", "grayscale", "sobel"):
        results = {}
        for mode in policies:
            results[mode], overrides = summarize(jobs, runs, op, mode, 8)
            print(op, mode, *(round(median(v), 3) for v in results[mode]), overrides)
        for mode, base in pairs.items():
            print(op, mode, "vs", base)
            for label, new, old in zip(metrics, results[mode], results[base]):
                print(label, paired(new, old))


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Enable assertions to check results.")
    for folder in (list(map(Path, sys.argv[1:])) or [here/"results"/k for k in ("div2k", "nasa")]):
        check(folder)
