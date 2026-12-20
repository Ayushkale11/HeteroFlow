"""Verify the frozen scheduler on new collections and diagnose NASA grayscale."""
import math
import sys
from collections import Counter
from pathlib import Path
from statistics import mean, geometric_mean

here = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(here.parent))
from operation.analyze import audit_trials, check, paired, read

prior = here.parent / "operation/results/nasa"
rotation = ("auto", "operation", "pixel", "pressure")


def verify_order(runs):
    transitions = Counter()
    for i in range(16):
        start = i % 4
        row = tuple(m for _, t, m in runs if t == i + 1)
        expected = rotation[start:] + rotation[:start]
        assert row == expected[:2] + expected[2:][::-1]
        transitions.update(zip(row, row[1:]))
    assert len(transitions) == 12 and set(transitions.values()) == {4}


def measures(batch, run):
    stats = dict(rate=float(run["images_per_second"]), p95=float(run["p95_ms"]),
                 wait=mean(float(j["queue_ms"]) for j in batch),
                 service=mean(float(j["service_ms"]) for j in batch))
    # Sum of service times divided by elapsed wall time, in worker equivalents.
    stats["overlap"] = stats["service"] * len(batch) / (1000 * float(run["seconds"]))
    for dev in ("cpu", "gpu"):
        jobs = [j for j in batch if j["backend"] == dev]
        mp = sum(int(j["width"])*int(j["height"]) for j in jobs) / 1e6
        stats[dev+"_count"] = len(jobs)
        stats[dev+"_wait"] = mean(float(j["queue_ms"]) for j in jobs)
        stats[dev+"_ms_mp"] = sum(float(j["service_ms"]) for j in jobs) / mp
    return stats


def diagnose(folder, original=False):
    if original:
        jobs, runs = audit_trials(folder)
        repeats = 9
    else:
        jobs, runs = audit_trials(folder, rotation, 16, operations=("grayscale",))
        verify_order(runs)
        old = read(prior, "jobs.csv")
        original_orders = {tuple(int(j["photo_id"]) for j in
                           sorted((j for j in old if j["operation"] == "grayscale" and
                                   j["mode"] == "auto" and int(j["repeat"]) == n),
                                  key=lambda j: int(j["id"]))) for n in range(1, 10)}
        for t in range(1, 17):
            batch = jobs["grayscale", t, "auto"]
            assert tuple(int(j["photo_id"]) for j in sorted(batch, key=lambda j: int(j["id"]))) not in original_orders
        repeats = 16
    values = {}
    for mode in rotation:
        keys = [("grayscale", t, mode) for t in range(1, repeats+1)]
        batches = [measures(jobs[k], runs[k]) for k in keys]
        values[mode] = {label: [m[label] for m in batches] for label in batches[0]}
        overrides = sum(j["reason"] in ("gray_pressure", "gpu_pressure") for k in keys for j in jobs[k])
        print(mode, "CPU jobs", sum(values[mode]["cpu_count"]), "overrides", overrides)
    new = values["operation"]
    for base in ("auto", "pressure", "pixel"):
        old = values[base]
        changes = [a/b for a, b in zip(new["rate"], old["rate"])]
        print("operation vs", base, "wins", sum(v > 1 for v in changes), "/", repeats)
        labels = new.keys() if base == "auto" else ("rate", "wait", "p95")
        for k in labels:
            print(k, round(mean(old[k]), 4), round(mean(new[k]), 4), paired(new[k], old[k]))
        assert math.isclose(geometric_mean(changes),
                            geometric_mean(new["overlap"])/geometric_mean(old["overlap"]) *
                            geometric_mean(old["service"])/geometric_mean(new["service"]))
        if not original and base == "auto":
            for i in range(0, repeats, 4):
                print("balanced block", i//4+1, round(100*(geometric_mean(changes[i:i+4])-1), 2))
    return values


def independent(folder):
    results = check(folder, manifest_dir=here)
    print("Holdout comparisons with auto. Rate and latency intervals are paired by shuffle.")
    for op, measures_by_mode in results.items():
        new = measures_by_mode["operation"]
        base = measures_by_mode["auto"]
        wins = sum(a > b for a, b in zip(new[-1], base[-1]))
        print(folder.name, op, wins, "of 9 wins",
              "rate", paired(new[-1], base[-1]), "p95", paired(new[-2], base[-2]))
    return results


def main(root):
    inputs = read(here, "inputs.csv")
    hashes = {p["sha256"] for p in inputs}
    seen = {p["sha256"] for p in read(here.parent/"congestion", "inputs.csv")}
    assert len(inputs) == len(hashes) == 48 and not hashes & seen
    assert len({(root/d/"calibration.csv").read_bytes()
                for d in ("nasa", "seneca", "aukerman")}) == 1
    print("Original NASA")
    diagnose(prior, True)
    print("NASA replication")
    diagnose(root/"nasa")
    print("NASA archived calibration sensitivity")
    archived = root/"archived"/"nasa"
    assert read(archived, "calibration.csv") == read(prior, "calibration.csv")
    def schedule(folder):
        return sorted((j["repeat"], j["mode"], j["id"], j["photo_id"])
                      for j in read(folder, "jobs.csv"))
    assert schedule(root/"nasa") == schedule(archived)
    diagnose(archived)
    for d in ("seneca", "aukerman"):
        independent(root/d)


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run with assertions enabled")
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else here/"results")
