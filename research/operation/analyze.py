"""Replay all nine scheduling policies and pair measurements by input order."""
import sys
from pathlib import Path
from statistics import median

here = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(here.parent))
from pressure.analyze import (aliases, audit, check_route, forecast_error, metrics,
                              paired, policies, read, summarize, verify_pressure)

modes = (*policies, "operation")
trials = len(modes)


def validate_choice(row):
    if row["mode"] != "operation":
        check_route(row)
        return
    assert not row["cpu_score_ms"] and not row["gpu_score_ms"]
    c, g = (float(row[d + "_estimate_ms"]) for d in ("cpu", "gpu"))
    wc, wg = (float(row[d + "_wait_ms"]) for d in ("cpu", "gpu"))
    cpu, gpu = c - wc, g - wg
    assert min(cpu, gpu) > 0
    reason = "cpu_sooner" if c <= g else "gpu_sooner"
    if row["operation"] == "grayscale":
        limit = 1.05 * g
        extra = gpu * min(.8, max(0, .4 * (wg / gpu - 1.5)))
        if c <= limit:
            reason = "gray_cpu"
        elif cpu <= gpu and c <= limit + extra:
            reason = "gray_pressure"
        else:
            reason = "gray_gpu"
    if row["operation"] == "sobel" and 0 <= 4 * (g - c) < min(cpu - gpu, gpu):
        reason = "sobel_gpu_margin"
    assert row["reason"] == reason, (row["id"], row["reason"], reason)
    gpu_choice = reason in ("gray_gpu", "gpu_sooner", "sobel_gpu_margin")
    assert row["backend"] == ("gpu" if gpu_choice else "cpu")


def audit_trials(folder, policies=modes, repeats=trials, **kwargs):
    jobs, runs = audit(folder, aliases, policies, validate_choice, repeats,
                       dict(aliases, operation="auto"), **kwargs)
    anchors = {(r["operation"], r["backend"], r["group"]):
               (int(r["width"])*int(r["height"]), float(r["median_total_ms"]))
               for r in read(folder, "calibration.csv")}
    for (op, trial, mode), batch in jobs.items():
        pixel_modes = {"pixel", "pixel-pressure", "pixel-dynamic"}
        if op != "grayscale":
            pixel_modes.add("operation")
        forecast_error(batch, anchors, pixel_modes)
        for j in batch:
            if mode in ("pressure", "pixel-pressure"):
                verify_pressure(j)
            else:
                assert j["reason"] != "gpu_pressure"
            assert 0 <= float(j["queue_ms"]) <= float(j["latency_ms"])
    return jobs, runs


def check(folder, **kwargs):
    jobs, runs = audit_trials(folder, **kwargs)
    output = {}
    print("Medians", *metrics, "overrides")
    for op in ("blur", "grayscale", "sobel"):
        for i in range(trials):
            actual = tuple(m for f, t, m in runs if f == op and t == i + 1)
            assert actual == modes[i:] + modes[:i]
        results = {}
        for mode in modes:
            results[mode], count = summarize(jobs, runs, op, mode, trials)
            print(op, mode, *(round(median(v), 3) for v in results[mode]), count)
        for base in ("auto", "pressure" if op == "grayscale" else "pixel"):
            print(op, "operation vs", base)
            for label, a, b in zip(metrics, results["operation"], results[base]):
                print(label, paired(a, b))
        output[op] = results
    return output


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Enable assertions to check results.")
    for folder in (list(map(Path, sys.argv[1:])) or [here/"results"/k for k in ("div2k", "nasa")]):
        check(folder)
