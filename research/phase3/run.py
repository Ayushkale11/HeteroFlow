"""Run the fixed Phase 2 protocol on one Linux CUDA host."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.dont_write_bytecode = True
sys.path.insert(0, str(HERE.parent / "phase2"))
from summary import summarize
from congestion.analyze import paired

SOURCE = "66d3e8a1b8e78e86909e372b687b1eaca2686a02"


def capture(*args):
    return subprocess.check_output(args, text=True).strip()


def run(*args):
    print("+", *args, flush=True)
    subprocess.run(args, check=True)


def check_source():
    for line in (HERE / "checksums.txt").read_text().splitlines():
        digest, name = line.split("  ")
        data = (ROOT / name).read_bytes().replace(b"\r\n", b"\n")
        if hashlib.sha256(data).hexdigest() != digest:
            raise SystemExit(f"Phase 2 source mismatch: {name}")


def hardware():
    for program in ("nvidia-smi", "nvcc", "cmake", "ctest", "g++"):
        if not shutil.which(program):
            raise SystemExit(f"Missing {program}. Select a GPU runtime and install the CUDA build tools.")
    gpu = capture("nvidia-smi", "--query-gpu=name,compute_cap,driver_version",
                  "--format=csv,noheader,nounits").splitlines()
    if len(gpu) != 1 or os.getenv("CUDA_VISIBLE_DEVICES") in ("", "-1"):
        raise SystemExit("This protocol requires one visible NVIDIA GPU.")
    name, capability, driver = next(csv.reader(gpu, skipinitialspace=True))
    arch = capability.replace(".", "")
    if not arch.isdigit():
        raise SystemExit("GPU compute capability unavailable.")
    cpu = next(s.split(":", 1)[1].strip() for s in Path("/proc/cpuinfo").read_text().splitlines()
               if s.startswith("model name"))
    quota = Path("/sys/fs/cgroup/cpu.max")
    return dict(commit=SOURCE, cpu=cpu, gpu=name, cuda_arch=arch, driver=driver,
                cpu_affinity_count=len(os.sched_getaffinity(0)),
                cpu_quota=quota.read_text().strip() if quota.exists() else "unknown",
                kernel=platform.release(), nvcc=capture("nvcc", "--version"),
                compiler=capture("g++", "--version").splitlines()[0],
                python=platform.python_version())


def report(out):
    baseline = json.loads((HERE / "baseline.json").read_text())
    text = ["Paired percentage changes (estimate / lower / upper 95% bootstrap bounds).",
            "Higher throughput and lower p95 are favorable. Intervals are exploratory."]
    for dataset, old in baseline.items():
        folder = out / dataset
        rows = summarize(folder)
        if len(rows) != 54:
            raise ValueError("Incomplete run set")
        if (folder/"calibration.csv").read_bytes() != (out/"profile.csv").read_bytes():
            raise ValueError("Calibration mismatch")
        text.append(f"\n{dataset}: {len(rows)} runs, {sum(r['samples'] for r in rows)} timed samples")
        for key in ("ips", "p95"):
            values = {m: [float(r[key]) for r in rows if r["mode"] == m] for m in old[key]}
            for a, b in (("operation", "auto"), ("fallback", "auto"), ("fallback", "operation")):
                text.append(f"{key} {a} vs {b} | laptop {paired(old[key][a], old[key][b])}"
                            f" | current {paired(values[a], values[b])}")
    return "\n".join(text) + "\n"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true", help="Check hardware and telemetry only")
    parser.add_argument("--audit", type=Path, help="Audit a completed results folder without a GPU")
    args = parser.parse_args()
    if args.audit:
        print(report(args.audit))
        return
    os.chdir(ROOT)
    check_source()
    hw = hardware()
    print(json.dumps(hw, indent=2), flush=True)
    if "13650HX" in hw["cpu"] or "3050" in hw["gpu"]:
        print("At least one model matches the laptop family. Check independence before interpreting.")
    os.environ.update(OMP_DYNAMIC="FALSE", PYTHONDONTWRITEBYTECODE="1")
    monitor = HERE.parent / "phase2/monitor.py"
    with tempfile.TemporaryDirectory() as temp:
        probe = Path(temp) / "probe.csv"
        run(sys.executable, monitor, "--timeout", "15", probe, "sleep", "2")
        if len(probe.read_text().splitlines()) < 6:
            raise SystemExit("Too few telemetry samples.")
    if args.check:
        return
    build = ROOT / "build"
    build.mkdir(exist_ok=True)
    work = Path(tempfile.mkdtemp(dir=build, prefix="phase3-"))
    out = work / "results"
    out.mkdir()
    (out/"hardware.json").write_text(json.dumps(hw, indent=2))
    for variant in ("cpu", "gpu"):
        path = work / variant
        options = ["-DHETEROFLOW_CUDA=ON", "-DCMAKE_CUDA_ARCHITECTURES=" + hw["cuda_arch"]] if variant == "gpu" else ["-DHETEROFLOW_CUDA=OFF"]
        run("cmake", "-S", ".", "-B", path, "-DCMAKE_BUILD_TYPE=Release", *options)
        run("cmake", "--build", path, "-j", "2")
        log = out / (variant + "-tests.txt")
        run("ctest", "--test-dir", path, "--output-on-failure", "--no-tests=error", "-O", log)
        if "Skipped" in log.read_text() or "Not Run" in log.read_text():
            raise SystemExit(f"Inspect incomplete tests in {log}")
    run(sys.executable, HERE.parent / "validation/prepare.py")
    app = work / "gpu/heteroflow"
    run(app, "--calibrate", out/"profile.csv")
    for name in ("seneca", "aukerman"):
        folder = out / name
        telemetry = work / (name + ".csv")
        run(sys.executable, monitor, telemetry, app, "--benchmark-sobel-validation",
            out/"profile.csv", build/"validation"/name, folder)
        telemetry.rename(folder/"telemetry.csv")
    results = report(out)
    print(results)
    (out/"comparison.txt").write_text(results)
    print(shutil.make_archive(str(work/"phase3-results"), "zip", out))


if __name__ == "__main__":
    main()
