"""Audit Week 11's matched experiments and estimate paired changes by seed."""
import math
import random
import statistics as stats
import sys
from collections import defaultdict
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "week10"))
from check import read, replay, verify


def validate(job):
    mode = job["mode"]
    assert None not in job and None not in job.values()
    if mode in ("balanced", "ready", "guarded", "dynamic"):
        for d in ("cpu", "gpu"):
            base = float(job[d + "_estimate_ms"])
            wait, work = [float(job[d + "_" + k + "_margin_ms"]) for k in ("wait", "work")]
            assert wait >= 0 and work >= 0
            if job[d + "_state"] == "0":
                assert wait == 0
            score = base + min(0.1 * base, 0.125 * (wait + work))
            assert math.isclose(score, float(job[d + "_score_ms"]), rel_tol=1e-8)
        initial_cpu = float(job["cpu_score_ms"]) <= 1.05 * float(job["gpu_score_ms"])
        moved = job["reason"].startswith("moved_to_")
        if moved:
            assert job["reason"] == "moved_to_" + job["backend"]
        assert (job["backend"] == "cpu") == (initial_cpu != moved)
    elif mode == "split":
        verify(dict(job, mode="auto"))
    else:
        verify(job)


def paired(new, base):
    # Bootstrap matched order pairs. A trial, not a job, is the resampling unit.
    logs = [math.log(x/y) for x, y in zip(new, base)]
    rng = random.Random(11042)
    draws = sorted(sum(rng.choices(logs, k=len(logs)))/len(logs) for _ in range(10000))
    return " / ".join(f"{100*math.expm1(x):+.2f}%" for x in
                      (stats.mean(logs), draws[249], draws[9749]))


def main(root):
    policies = ("auto", "adaptive", "total-error", "split", "balanced")
    jobs = defaultdict(list)
    runs = {}
    for event in read(root, "jobs.csv"):
        key = event["operation"], int(event["repeat"]), event["mode"]
        validate(event)
        jobs[key].append(event)
    for row in read(root, "runs.csv"):
        key = row["operation"], int(row["repeat"]), row["mode"]
        assert key not in runs
        runs[key] = row
    assert set(jobs) == set(runs) and len(runs) == 150
    if any(mode == "ready" for _, _, mode in runs):
        policies = ("auto", "adaptive", "total-error", "balanced", "ready")
    for op in ("grayscale", "blur", "sobel"):
        orders = {}
        results = {}
        print(op, "median images/s, median p95 ms, moves")
        for mode in policies:
            rates, tails = [], []
            moves = 0
            for trial in range(1, 11):
                key = op, trial, mode
                rows = jobs[key]
                if mode != "split":
                    replay(rows)
                batch = sorted(rows, key=lambda x: int(x["id"]))
                assert [int(x["id"]) for x in batch] == list(range(1, 241))
                shape = tuple((x["width"], x["height"]) for x in batch)
                assert orders.setdefault(trial, shape) == shape
                moves += sum(x["reason"].startswith("moved_to_") for x in batch)
                r = runs[key]
                assert int(r["gpu_jobs"]) == sum(x["backend"] == "gpu" for x in batch)
                times = sorted(float(x["latency_ms"]) for x in batch)
                assert math.isclose(float(r["p95_ms"]), times[227])
                assert math.isclose(float(r["images_per_second"]), 240/float(r["seconds"]))
                rates.append(float(r["images_per_second"]))
                tails.append(times[227])
            results[mode] = rates, tails
            print(mode, round(stats.median(rates), 2), round(stats.median(tails), 3), moves)
        assert len(set(orders.values())) == 10
        for base in policies[:-1]:
            rates, tails = results[policies[-1]]
            print(policies[-1], "vs", base, "rate", paired(rates, results[base][0]),
                  "p95", paired(tails, results[base][1]))


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run with assertions enabled.")
    main(Path(sys.argv[1]))
