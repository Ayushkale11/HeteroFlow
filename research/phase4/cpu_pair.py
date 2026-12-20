"""CPU-only control experiment, independent of the heterogeneous queue."""
import csv
import os
from pathlib import Path
import subprocess
import sys
from run import ROOT, check_source, run, capture, paired

os.chdir(ROOT)
check_source()
os.environ["OMP_DYNAMIC"] = "FALSE"
out = Path(sys.argv[1]).resolve()
out.mkdir(parents=True)
exe = out/"pair"
run("g++","-O3","-DNDEBUG","-std=c++17","-fopenmp","-Isrc","-I/usr/include/opencv4",
    "research/phase4/cpu_pair.cpp","src/cpu.cpp","-lopencv_imgcodecs","-lopencv_core","-o",exe)
cpu = next(x for x in Path("/proc/cpuinfo").read_text().splitlines() if x.startswith("model name"))
summary = [cpu, f"Affinity {len(os.sched_getaffinity(0))}"]
for name in ("seneca", "aukerman"):
    paths = sorted((ROOT/"build/validation"/name).glob("*.png"))
    assert len(paths)==24
    raw = capture(exe,*paths)
    (out/(name+".csv")).write_text(raw+"\n")
    rows = list(csv.DictReader(raw.splitlines()))
    assert len(rows)==36
    n = int(rows[1]["workers"])
    fixed,aware = [],[]
    for index in range(18):
        a,b = rows[2*index:2*index+2]
        if index%2: a,b=b,a
        assert int(a["workers"])==4 and int(b["workers"])==n
        fixed.append(24000/float(a["ms"]))
        aware.append(24000/float(b["ms"]))
    summary.append(f"{name} {n} vs 4 CPU throughput {paired(aware,fixed)}")
exe.unlink()
(out/"summary.txt").write_text("\n".join(summary)+"\n")
print(*summary,sep="\n")
