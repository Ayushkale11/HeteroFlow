"""Validate every recorded decision and compare within each photo workload."""
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median
import sys

here = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(here.parent / "week11"))
from compare import paired, read, replay, validate


def large(row):
    return int(row["width"]) * int(row["height"]) > 1920 * 1080


def describe(jobs, modes):
    # Count the slowest 5% of each run, keeping the cut independent of other trials.
    for mode in modes:
        batches = [batch for (op, _, m), batch in jobs.items() if op == "blur" and m == mode]
        rows = [j for batch in batches for j in batch]
        tail = [j for batch in batches for j in sorted(batch, key=lambda x: float(x["latency_ms"]))[-12:]]
        cpu = [j for j in rows if large(j) and j["backend"] == "cpu"]
        gpu_tail = sum(large(j) and j["backend"] == "gpu" for j in tail)
        print(mode, "large GPU jobs in slowest 5%:", gpu_tail, "of", len(tail))
        if not cpu:
            continue
        slow = [j for j in tail if large(j) and j["backend"] == "cpu"]
        print(mode, "large CPU count, wait, service, tail count, moved among tail, vetoes:",
              len(cpu), *(round(median(float(j[k]) for j in cpu), 3) for k in ("queue_ms", "service_ms")),
              len(slow), sum(j["reason"] == "moved_to_cpu" for j in slow),
              sum(int(j.get("vetoes", 0)) for j in rows))


def group_jobs(folder):
    jobs = defaultdict(list)
    for row in read(folder, "jobs.csv"):
        jobs[row["operation"], int(row["repeat"]), row["mode"]].append(row)
    return jobs


def check(folder):
    dataset, kind = folder.name.split("-")
    photos = {int(p["index"]): p for p in read(here, "photos.csv") if p["dataset"] == dataset}
    assert len(photos) == 24
    prefix = "scaled_" if kind == "scaled" else ""
    jobs = group_jobs(folder)
    summaries = read(folder, "runs.csv")
    assert len(summaries) == 96
    runs = {(r["operation"], int(r["repeat"]), r["mode"]): r for r in summaries}
    assert set(jobs) == set(runs) and len(jobs) == 96
    orders = {}
    for key, batch in jobs.items():
        op, trial, mode = key
        replay(batch)
        ordered = sorted(batch, key=lambda j: int(j["id"]))
        assert [int(j["id"]) for j in ordered] == list(range(1, 241))
        order = tuple(int(j["photo_id"]) for j in ordered)
        assert orders.setdefault(trial, order) == order
        assert Counter(order) == Counter({i: 10 for i in photos})
        for row in ordered:
            validate(row)
            photo = photos[int(row["photo_id"])]
            assert all(row[k] == photo[prefix+k] for k in ("width", "height"))
            if int(row["vetoes"]):
                assert mode == "guarded" and large(row)
        r = runs[key]
        assert int(r["jobs"]) == len(ordered)
        assert int(r["gpu_jobs"]) == sum(j["backend"] == "gpu" for j in ordered)
        times = sorted(float(j["latency_ms"]) for j in batch)
        assert math.isclose(float(r["median_ms"]), median(times))
        assert math.isclose(float(r["p95_ms"]), times[227])
        assert math.isclose(float(r["images_per_second"]), 240 / float(r["seconds"]))
    assert len(set(orders.values())) == 8
    print("\n", folder.name, "median images/s and p95 ms")
    modes = ("auto", "adaptive", "ready", "guarded")
    for op in ("grayscale", "blur", "sobel"):
        metrics = {}
        for mode in modes:
            subset = [runs[op, trial, mode] for trial in range(1,9)]
            metrics[mode] = [[float(r[k]) for r in subset] for k in ("images_per_second", "p95_ms")]
            print(op, mode, *(round(median(m), 4) for m in metrics[mode]))
        if op == "blur":
            for baseline in ("auto", "adaptive"):
                for idx, metric in enumerate(("rate", "p95")):
                    print("ready vs", baseline, metric, paired(metrics["ready"][idx],metrics[baseline][idx]))
            for baseline in modes[:-1]:
                for idx, metric in enumerate(("rate", "p95")):
                    print("guarded vs", baseline, metric, paired(metrics["guarded"][idx],metrics[baseline][idx]))
    describe(jobs, modes)


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run with assertions enabled.")
    print("Week 11 stage two")
    describe(group_jobs(here.parent / "week11/stage2"), ("auto","adaptive","ready"))
    folders = list(map(Path, sys.argv[1:])) or [
        here / "results" / (name + "-" + kind)
        for name in ("bsds", "kodak") for kind in ("native", "scaled")]
    for folder in folders:
        check(folder)
