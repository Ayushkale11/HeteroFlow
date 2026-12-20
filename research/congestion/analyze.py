"""Replay decisions, measure GPU congestion and pair by image order."""
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

here = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(here.parent / "week11"))
from compare import paired, read, replay, validate

modes = ("auto", "ready", "guarded", "dynamic")


def p95(values):
    return sorted(values)[math.ceil(.95 * len(values)) - 1]


def audit(folder, aliases=None, policies=modes, validate_row=validate, trials=8, replay_modes=None,
          manifest_dir=here, operations=("grayscale", "blur", "sobel")):
    aliases = aliases or {}
    replay_modes = replay_modes or aliases
    photos = {int(p["id"]): p for p in read(manifest_dir, "inputs.csv") if p["set"] == folder.name}
    assert len(photos) == 24
    jobs = defaultdict(list)
    summaries = read(folder, "runs.csv")
    expected = {(op, rep, mode) for op in operations
                for rep in range(1, trials + 1) for mode in policies}
    assert len(summaries) == len(expected)
    runs = {(r["operation"],int(r["repeat"]),r["mode"]): r for r in summaries}
    for row in read(folder,"jobs.csv"):
        mode = row["mode"]
        validate_row(dict(row, mode=aliases.get(mode, mode)))
        p = photos[int(row["photo_id"])]
        assert all(row[k] == p[k] for k in ["width","height"])
        assert int(p["width"]) * int(p["height"]) > 1920 * 1080
        n, v, a, b = (int(row[k]) for k in ["transfer_checks","vetoes","relaxed","tightened"])
        assert 0 <= b <= v <= n and 0 <= a <= n-v
        if not n:
            assert float(row["last_factor"]) == 0
        if n:
            assert aliases.get(mode, mode) in ("guarded","dynamic")
            assert 0.65 <= float(row["last_factor"]) <= 1.35
            if mode == "guarded":
                assert float(row["last_factor"]) == 1.05 and a == b == 0
        jobs[row["operation"],int(row["repeat"]),mode].append(row)
    assert set(jobs) == set(runs) == expected
    orders = {}
    for key, batch in jobs.items():
        replay([dict(j, mode=replay_modes.get(j["mode"], j["mode"])) for j in batch])
        ordered = sorted(batch, key=lambda j: int(j["id"]))
        assert [int(j["id"]) for j in ordered] == list(range(1,97))
        order = tuple(int(j["photo_id"]) for j in ordered)
        assert orders.setdefault(key[1],order) == order
        assert Counter(order) == Counter({i:4 for i in photos})
        r = runs[key]
        assert len(batch) == int(r["jobs"])
        lat = [float(j["latency_ms"]) for j in batch]
        assert int(r["gpu_jobs"]) == sum(j["backend"] == "gpu" for j in batch)
        assert math.isclose(float(r["p95_ms"]),p95(lat))
        assert math.isclose(float(r["median_ms"]),median(lat))
        assert math.isclose(float(r["images_per_second"]),96/float(r["seconds"]))
    assert len(set(orders.values())) == trials
    print(folder.name, "verified jobs",sum(map(len,jobs.values())))
    return jobs, runs


def check(folder):
    jobs, runs = audit(folder)
    for operation in ("blur","grayscale","sobel"):
        metrics = {}
        for mode in modes:
            keys = [(operation,i,mode) for i in range(1,9)]
            batches = [jobs[k] for k in keys]
            rates = [float(runs[k]["images_per_second"]) for k in keys]
            tails = [float(runs[k]["p95_ms"]) for k in keys]
            queues = [p95([float(j["queue_ms"]) for j in batch if j["backend"]=="gpu"])
                      for batch in batches]
            metrics[mode] = rates,tails,queues
            print(operation,mode,"images/s, p95, GPU wait p95",*(round(median(x),3) for x in metrics[mode]))
            if operation == "blur":
                rows = [j for b in batches for j in b]
                slow = [j for batch in batches for j in
                        sorted(batch, key=lambda j: float(j["latency_ms"]))[-5:]]
                print(" slowest five per run: GPU jobs, CPU moves, wait ms, service ms",
                      sum(j["backend"] == "gpu" for j in slow),
                      sum(j["reason"] == "moved_to_cpu" for j in slow),
                      *(round(median(float(j[key]) for j in slow), 3) for key in ("queue_ms","service_ms")))
                print(" GPU jobs, checks, vetoes, relaxed, tightened, moves to CPU",
                      sum(int(runs[k]["gpu_jobs"]) for k in keys),
                      *(sum(int(j[k]) for j in rows) for k in ("transfer_checks","vetoes","relaxed","tightened")),
                      sum(j["reason"]=="moved_to_cpu" for j in rows))
        if operation == "blur":
            for baseline in modes[:-1]:
                for i, metric in enumerate(("throughput","p95","gpu_wait_p95")):
                    print("dynamic vs",baseline,metric,paired(metrics["dynamic"][i],metrics[baseline][i]))


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run with assertions enabled.")
    for folder in (list(map(Path,sys.argv[1:])) or [here/"results"/k for k in ("div2k","nasa")]):
        check(folder)
