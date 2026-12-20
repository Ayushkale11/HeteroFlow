"""Compare whole matched Sobel trials. Changes are ratios, not ratios of medians."""
import sys
from pathlib import Path
from statistics import mean, median, correlation

sys.dont_write_bytecode = True
from summary import summarize
from congestion.analyze import paired, read

here = Path(__file__).resolve().parent


def diagnostic(folder):
    """Verify the throughput identity for both historical and new Sobel runs."""
    batches = {}
    for r in read(folder, "jobs.csv"):
        if r["operation"] == "sobel":
            batches.setdefault((r["mode"], int(r["repeat"])), []).append(r)
    values = {"auto": [], "operation": []}
    for r in read(folder, "runs.csv"):
        m = r["mode"]
        if m not in values or r["operation"] != "sobel":
            continue
        jobs = batches[m, int(r["repeat"])]
        service = mean(float(j["service_ms"]) for j in jobs)
        overlap = sum(float(j["service_ms"]) for j in jobs) / (1000*float(r["seconds"]))
        assert abs(1000*overlap/service - float(r["images_per_second"])) < 1e-6
        values[m].append((float(r["images_per_second"]), service, overlap,
                          sum(j["backend"] == "cpu" for j in jobs)))
    for label, a, b in zip(("rate", "service", "overlap"),
                           zip(*values["operation"]), zip(*values["auto"])):
        print(folder.name, "operation vs auto", label, paired(a, b))
    print("CPU totals", {m: sum(v[3] for v in runs) for m, runs in values.items()})


def compare(folder):
    print("Historical")
    diagnostic(here.parent/"validation"/"results"/folder.name)
    print("Current")
    diagnostic(folder)
    rows = summarize(folder)
    print(folder.name, sum(r["samples"] for r in rows), "samples, max gap ms",
          round(max(r["max_gap_ms"] for r in rows), 2))
    groups = {mode: sorted((r for r in rows if r["mode"] == mode), key=lambda r: r["trial"])
              for mode in ("auto", "operation", "fallback")}
    for mode, data in groups.items():
        assert [r["trial"] for r in data] == list(range(1, 19))
        keys = ("ips", "p95", "mean_wait", "mean_service", "overlap", "gpu_jobs", "cpu_wait",
                "gpu_wait", "cpu_service", "gpu_service", "decision_us", "cpu_pct", "gpu_pct",
                "temp_c", "sm_mhz", "power_w")
        print(mode, "means", *(f"{k}={mean(float(r[k]) for r in data):.2f}" for k in keys))
        print("images/s by position", *(round(mean(float(r["ips"]) for r in data if r["position"] == i), 2)
                                        for i in (1, 2, 3)))
    switches = [r["switch_id"] for r in groups["fallback"] if r["switch_id"]]
    print("switched", len(switches), "median first auto id", median(switches) if switches else "-",
          "auto dispatches", sum(r["auto_jobs"] for r in groups["fallback"]))
    for new, old in (("operation", "auto"), ("fallback", "auto"), ("fallback", "operation")):
        print(new, "vs", old)
        for k in ("ips", "p95", "mean_wait", "mean_service", "overlap"):
            a, b = ([float(r[k]) for r in groups[m]] for m in (new, old))
            print(k, paired(a, b), "wins", sum((x > y if k == "ips" else x < y) for x, y in zip(a, b)))
    for k in ("cpu_pct", "gpu_pct", "sm_mhz", "power_w", "temp_c"):
        x = [r[k] for r in rows]
        if max(x) > min(x):
            print(k, "correlation with rate", round(correlation(x, [float(r["ips"]) for r in rows]), 3))


if __name__ == "__main__":
    for folder in (list(map(Path, sys.argv[1:])) or [here/"results"/d for d in ("seneca", "aukerman")]):
        compare(folder)
