"""Run live Sobel comparisons, then replay a recorded scheduling decision."""
import csv
from pathlib import Path
import subprocess
import tempfile


root = Path(__file__).resolve().parents[1]
build = root / "build/gpu"
program = build / "heteroflow"
samples = root / "demo/inputs"


def run(*args):
    subprocess.run(args, check=True, stdout=subprocess.DEVNULL)


def main():
    if not program.is_file() or not (build / "compare_png").is_file():
        raise SystemExit("Build the CUDA configuration with tests in build/gpu first.")
    files = sorted(samples.glob("*.png"))
    if [p.name for p in files] != ["crop.png", "frame.png", "large.png"]:
        raise SystemExit("Expected crop.png, frame.png and large.png in demo/inputs.")
    output = Path(tempfile.mkdtemp(prefix="demo-", dir=build))
    profile = output / "calibration.csv"
    print("Calibrating the CPU and GPU on this machine...", flush=True)
    run(program, "--calibrate", profile)
    with profile.open(newline="") as stream:
        for row in csv.DictReader(stream):
            if row["operation"] == "sobel" and row["backend"] == "gpu":
                print(f"{row['group']:6} GPU Sobel medians (ms)   " + "   ".join(
                    f"{stage} {float(row[f'median_{stage}_ms']):.3f}"
                    for stage in ("upload", "kernels", "download", "total")))
    for source in files:
        run(program, source, output / source.name, "sobel", "1")
    for mode in ("cpu", "gpu", "service", "auto"):
        folder = output / mode
        run(program, "--batch", samples, folder, "sobel", mode, profile)
        with (folder / "decisions.csv").open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        rows.sort(key=lambda r: int(r["id"]))
        if len(rows) != len(files):
            raise RuntimeError(f"Unexpected job count for {mode}")
        for index, (source, row) in enumerate(zip(files, rows), 1):
            if (row["input"], row["id"], row["output"]) != (source.name, str(index), f"{index}.png"):
                raise RuntimeError(f"Wrong file mapping for {mode} job {index}")
            if mode in ("cpu", "gpu"):
                valid = row["backend"] == mode and row["reason"] == "forced_" + mode
            else:
                cpu, gpu = (float(row[d + "_estimate_ms"]) for d in ("cpu", "gpu"))
                expected = "cpu" if cpu <= gpu * 1.05 else "gpu"
                valid = row["reason"] in {"cpu_sooner", "gpu_sooner", "within_5_percent"}
                # Logged estimates are rounded. Allow either route at the tie boundary.
                valid &= row["backend"] == expected or abs(cpu - gpu * 1.05) <= 1e-5 * cpu
            if not valid:
                raise RuntimeError(f"Demo could not verify {mode}: {row['reason']}")
            run(build / "compare_png", output / row["input"], folder / row["output"])
        print(f"{mode:>7}  {len(rows)} images matched the single-threaded CPU reference")
        if mode == "auto":
            decisions = rows
    print("\nLive Sobel decisions      CPU estimate    GPU estimate    Selected")
    for row in decisions:
        size = f"{row['width']} x {row['height']}"
        print(f"{size:20} {float(row['cpu_estimate_ms']):10.3f} ms"
              f"  {float(row['gpu_estimate_ms']):10.3f} ms    {row['backend']} ({row['reason']})")
    print(f"\nImages and logs: {output}")

    with (root / "benchmarks/week7/jobs.csv").open(newline="") as stream:
        job = next(r for r in csv.DictReader(stream)
                   if r["operation"] == "sobel" and r["workload"] == "burst"
                   and r["mode"] == "auto" and r["repeat"] == "1" and r["id"] == "3")
    print("\nRecorded Week 7 burst · Sobel · 1080p · job 3")
    for device in ("cpu", "gpu"):
        wait = float(job[device + "_wait_ms"])
        total = float(job[device + "_estimate_ms"])
        print(f"{device.upper()}  {wait:.3f} ms queued + {total - wait:.3f} ms processing = {total:.3f} ms")
    print(f"Selected {job['backend'].upper()} · measured latency {float(job['latency_ms']):.3f} ms")


if __name__ == "__main__":
    main()
