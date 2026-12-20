#!/usr/bin/env python3
"""Run a benchmark while recording GPU and WSL host telemetry."""
import argparse
import csv
import subprocess
import sys
import time
from pathlib import Path


def cpu_mem():
    fields = Path('/proc/stat').read_text().splitlines()[0].split()[1:]
    vals = list(map(int, fields[:8]))
    idle = vals[3] + vals[4]
    total = sum(vals)
    mem = next(x for x in Path('/proc/meminfo').read_text().splitlines()
               if x.startswith('MemAvailable:'))
    return total, idle, int(mem.split()[1])


def parse_gpu(line):
    parts = [p.strip() for p in line.split(',')]
    if len(parts) != 5 or any(p in ('', '[N/A]', 'N/A') for p in parts):
        return None
    try:
        return [float(p) for p in parts]
    except ValueError:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('output', type=Path)
    ap.add_argument('benchmark', nargs=argparse.REMAINDER)
    ap.add_argument('--timeout', type=float, default=3600.0)
    ns = ap.parse_args()
    if not ns.benchmark:
        ap.error('benchmark command is required')
    ns.output.parent.mkdir(parents=True, exist_ok=True)
    query = ('temperature.gpu,clocks.sm,clocks.mem,power.draw,utilization.gpu')
    sampler = subprocess.Popen(
        ['nvidia-smi', f'--query-gpu={query}', '--format=csv,noheader,nounits',
         '-lms', '100'], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True, bufsize=1)
    writer = None
    bench = None
    try:
        with ns.output.open('w', newline='', buffering=1) as out:
            writer = csv.writer(out)
            writer.writerow(['ns', 'temp_c', 'sm_mhz', 'mem_mhz', 'power_w',
                             'gpu_pct', 'cpu_pct', 'available_kib'])
            prev_total, prev_idle, _ = cpu_mem()
            first = None
            deadline = time.monotonic() + ns.timeout
            while first is None:
                if time.monotonic() > deadline:
                    raise RuntimeError('timeout waiting for valid GPU counter')
                line = sampler.stdout.readline()
                if not line:
                    raise RuntimeError('nvidia-smi exited before valid counter')
                first = parse_gpu(line)
            bench = subprocess.Popen(ns.benchmark)
            while True:
                if time.monotonic() > deadline:
                    bench.kill()
                    raise RuntimeError('benchmark timeout')
                line = sampler.stdout.readline()
                if line:
                    gpu = parse_gpu(line)
                    if gpu is not None:
                        total, idle, avail = cpu_mem()
                        dt, di = total - prev_total, idle - prev_idle
                        cpu_pct = 100.0 * (dt - di) / dt if dt > 0 else 0.0
                        writer.writerow([time.monotonic_ns(), *gpu, cpu_pct, avail])
                        prev_total, prev_idle = total, idle
                if bench.poll() is not None:
                    break
            rc = bench.returncode
            if rc:
                raise RuntimeError(f'benchmark failed with exit code {rc}')
    finally:
        if bench is not None and bench.poll() is None:
            bench.kill()
            bench.wait()
        if sampler.poll() is None:
            sampler.terminate()
            try:
                sampler.wait(timeout=2)
            except subprocess.TimeoutExpired:
                sampler.kill()
                sampler.wait()
    return 0


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except (OSError, RuntimeError) as exc:
        print(f'monitor: {exc}', file=sys.stderr)
        raise SystemExit(1)
