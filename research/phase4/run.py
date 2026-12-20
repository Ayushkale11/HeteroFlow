"""Run the fixed Phase 4 protocol on one Linux CUDA host."""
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

SOURCE = "3156ef0d80045cad0ae4e0991fabb974ea048923 + phase4 checksums"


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
            raise SystemExit(f"Phase 4 source mismatch: {name}")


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


def experiment(app, out):
    monitor = HERE.parent / "phase2/monitor.py"
    chosen = int(capture(app, "--worker-count"))
    print("Selected CPU workers:", chosen, flush=True)
    fixed, raw, aware = out/"four.csv", out/"raw.csv", out/"aware.csv"
    run(app, "--calibrate", fixed)
    run(app, "--threads", "auto", "--calibrate", raw)
    # Share the same GPU costs in both arms. Each gets its own CPU costs.
    old = fixed.read_text().splitlines()
    new = raw.read_text().splitlines()
    assert len(old) == len(new) and all(a.split(",")[:6] == b.split(",")[:6] for a,b in zip(old,new))
    aware.write_text("\n".join(b if ",cpu," in b else a for a,b in zip(old,new))+"\n")
    for name in ("seneca", "aukerman"):
        scratch = out.parent / ("paired-" + name)
        telemetry = out / (name + ".csv")
        run(sys.executable, monitor, telemetry, app, "--benchmark-threads",
            fixed, aware, build_inputs(name), scratch)
        for arm in ("four", "aware"):
            folder = out / arm / name
            folder.parent.mkdir(exist_ok=True)
            (scratch/arm).rename(folder)
            shutil.copyfile(telemetry, folder/"telemetry.csv")
    text = report(out)
    print(text, flush=True)
    (out/"comparison.txt").write_text(text)


def build_inputs(name):
    return ROOT/"build"/"validation"/name


def report(out):
    lines = ["Hardware-selected vs four workers. Paired change / 95% lower / upper."]
    for name in ("seneca", "aukerman"):
        data = {}
        orders = []
        times = {}
        for arm in ("four", "aware"):
            folder = out/arm/name
            assert (folder/"calibration.csv").read_bytes() == (out/(arm+".csv")).read_bytes()
            assert (folder/"telemetry.csv").read_bytes() == (out/(name+".csv")).read_bytes()
            with (folder/"jobs.csv").open() as f:
                orders.append(sorted((r["mode"],r["repeat"],r["id"],r["photo_id"]) for r in csv.DictReader(f)))
            with (folder/"runs.csv").open() as f:
                runs = list(csv.DictReader(f))
            workers = {int(r["cpu_workers"]) for r in runs}
            assert len(workers) == 1 and (workers == {4} if arm=="four" else 1 <= min(workers) <= 8)
            lines.append(f"{name} {arm}: {min(workers)} workers")
            times[arm] = {(r["mode"],int(r["repeat"])):(int(r["start_ns"]),int(r["end_ns"])) for r in runs}
            data[arm] = summarize(folder)
        assert orders[0] == orders[1] and len(orders[0]) == 5184
        for k in times["four"]:
            a,b = times["four"][k], times["aware"][k]
            assert (a[1] <= b[0] if k[1] % 2 else b[1] <= a[0])
        for mode in ("auto","operation","fallback"):
            for metric in ("ips","p95","mean_wait","cpu_service"):
                a,b = [[float(r[metric]) for r in data[arm] if r["mode"]==mode] for arm in ("aware","four")]
                lines.append(f"{name} {mode} {metric} {paired(a,b)}")
    return "\n".join(lines)+"\n"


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
    work = Path(tempfile.mkdtemp(dir=build, prefix="phase4-"))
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
    experiment(app, out)
    print(shutil.make_archive(str(work/"phase4-results"), "zip", out))


if __name__ == "__main__":
    main()
