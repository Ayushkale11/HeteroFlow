"""Verify and summarize --benchmark-adaptive output with the Python standard library."""
import csv
import math
from collections import defaultdict
from pathlib import Path
from statistics import median
import sys


def read(folder, name):
    with (folder / name).open(newline="") as file:
        return list(csv.DictReader(file))


def verify(row):
    assert None not in row and None not in row.values()
    mode = row["mode"]
    for device in ("cpu", "gpu"):
        def field(key):
            return row[device + "_" + key]
        estimate = float(field("estimate_ms"))
        if mode == "auto":
            assert not field("score_ms")
            continue
        wait, work, total = (float(field(k + "_margin_ms")) for k in ("wait", "work", "total"))
        assert min(wait, work, total) >= 0
        if int(row["completed"]) < 32:
            assert wait == work == total == 0
        if field("state") == "0" or mode in ("work-only", "total-error"):
            assert wait == 0
        if mode in ("wait-only", "total-error"):
            assert work == 0
        if mode != "total-error":
            assert total == 0
        assert math.isclose(float(field("score_ms")), estimate + 0.5 * (wait + work + total),
                            rel_tol=1e-9, abs_tol=1e-9)
    choice = "estimate_ms" if mode == "auto" else "score_ms"
    cpu, gpu = float(row["cpu_" + choice]), float(row["gpu_" + choice])
    if not math.isclose(cpu, 1.05 * gpu, rel_tol=1e-9):
        assert row["backend"] == ("cpu" if cpu <= 1.05 * gpu else "gpu")


def replay(completions):
    """Reconstruct the exact histories visible when each dispatch was made."""
    if completions[0]["mode"] == "auto":
        return
    history = defaultdict(list)
    processed = 0
    for job in sorted(completions, key=lambda r: int(r["id"])):
        tick = int(job["completed"])
        assert processed <= tick < int(job["id"])
        for event in completions[processed:tick]:
            if event["reason"].startswith("moved_to_"):
                continue
            device = event["backend"]
            predicted = float(event[device + "_estimate_ms"])
            predicted_wait = float(event[device + "_wait_ms"])
            wait = float(event["queue_ms"]) - predicted_wait
            total = float(event["latency_ms"]) - predicted
            for kind, error in (("wait", wait), ("work", total - wait), ("total", total)):
                key = group(event, device, kind)
                history[device, kind, key].append(error)
                history[device, kind, None].append(error)
        processed = tick
        for device in ("cpu", "gpu"):
            for kind in ("wait", "work", "total"):
                if kind == "wait" and job[device + "_state"] == "0":
                    continue
                if (job["mode"], kind) not in {("adaptive", "wait"), ("adaptive", "work"),
                                              ("balanced", "wait"), ("balanced", "work"),
                                              ("ready", "wait"), ("ready", "work"),
                                              ("guarded", "wait"), ("guarded", "work"),
                                              ("dynamic", "wait"), ("dynamic", "work"),
                                              ("wait-only", "wait"), ("work-only", "work"),
                                              ("total-error", "total")}:
                    continue
                key = group(job, device, kind)
                errors = history[device, kind, key]
                source = "group"
                if len(errors) < 32:
                    errors = history[device, kind, None]
                    source = "pooled"
                recent = sorted(errors[-128:])
                margin = 0
                if len(recent) >= 32:
                    margin = max(0, recent[math.ceil(0.9 * len(recent)) - 1])
                else:
                    source = "cold"
                assert job[device + "_" + kind + "_source"] == source
                assert math.isclose(float(job[device + "_" + kind + "_margin_ms"]), margin,
                                    rel_tol=1e-8, abs_tol=1e-8)


def group(row, device, kind):
    # Match C++ pixel-count groups, including portrait images.
    queue = row[device + "_state"]
    pixels = int(row["width"]) * int(row["height"])
    size = sum(pixels > bound for bound in (640*480, 1280*720, 1920*1080))
    return {"wait": queue, "work": size, "total": (queue, size)}[kind]


def main(folder):
    modes = ("auto", "total-error", "wait-only", "work-only", "adaptive")
    jobs = defaultdict(list)
    for row in read(folder, "jobs.csv"):
        verify(row)
        jobs[row["operation"], row["repeat"], row["mode"]].append(row)
    runs = read(folder, "runs.csv")
    assert len(jobs) == len(runs) == 75
    orders = {}
    for r in runs:
        key = r["operation"], r["repeat"]
        replay(jobs[key + (r["mode"],)])
        batch = sorted(jobs[key + (r["mode"],)], key=lambda j: int(j["id"]))
        assert [int(j["id"]) for j in batch] == list(range(1, 241))
        order = [(j["width"], j["height"]) for j in batch]
        assert orders.setdefault(key, order) == order
        times = sorted(float(j["latency_ms"]) for j in batch)
        assert math.isclose(times[227], float(r["p95_ms"]))
        assert math.isclose(240 / float(r["seconds"]), float(r["images_per_second"]))
    print("operation mode images/s p95_ms decision_us changed_routes")
    for op in ("grayscale", "blur", "sobel"):
        for mode in modes:
            subset = [r for r in runs if r["mode"] == mode and r["operation"] == op]
            assert len(subset) == 5
            rows = [j for r in subset for j in jobs[op, r["repeat"], mode]]
            changed = sum((float(j["cpu_estimate_ms"]) <= 1.05 * float(j["gpu_estimate_ms"]))
                          != (j["backend"] == "cpu") for j in rows)
            metrics = [median(float(r[col]) for r in subset) for col in ("images_per_second", "p95_ms")]
            metrics.append(median(float(j["decision_us"]) for j in rows))
            print(op, mode, *(round(x, 3) for x in metrics), changed)


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O so validation is enabled.")
    main(Path(sys.argv[1]))
