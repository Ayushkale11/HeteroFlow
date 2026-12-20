import os
from pathlib import Path
import subprocess
import sys
import tempfile

app, sample = sys.argv[1:]
with tempfile.TemporaryDirectory() as tmp:
    reference = Path(tmp) / "ref.png"
    subprocess.run([app, sample, reference, "sobel", "1"], check=True)
    for limit in (1, 2, 8):
        env = dict(os.environ, OMP_THREAD_LIMIT=str(limit), OMP_DYNAMIC="FALSE")
        count = int(subprocess.check_output([app, "--worker-count"], env=env))
        assert 1 <= count <= limit
        result = Path(tmp) / f"{limit}.png"
        log = subprocess.check_output([app, "--threads", "auto", sample, result, "sobel", "cpu"],
                                      env=env, text=True)
        assert f"CPU workers: {count}" in log and result.read_bytes() == reference.read_bytes()
    if hasattr(os, "sched_getaffinity"):
        cpu = min(os.sched_getaffinity(0))
        assert int(subprocess.check_output([app, "--worker-count"],
                   preexec_fn=lambda: os.sched_setaffinity(0, {cpu}))) == 1
