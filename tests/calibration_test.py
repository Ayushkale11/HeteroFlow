import csv
import io
import itertools
import math
import os
from pathlib import Path
import resource
import signal
import subprocess
import sys
import tempfile


program = sys.argv[1]
cuda = sys.argv[2] == "1"
fields = [
    "group", "width", "height", "operation", "backend", "trials",
    "median_total_ms", "median_upload_ms", "median_kernels_ms", "median_download_ms",
]
sizes = {"small": (320, 240), "medium": (1920, 1080), "large": (3840, 2160)}


def validate(data):
    reader = csv.DictReader(io.StringIO(data))
    assert reader.fieldnames == fields
    backends = ["cpu", "gpu"] if cuda else ["cpu"]
    remaining = set(itertools.product(sizes, ["grayscale", "blur", "sobel"], backends))
    for row in reader:
        assert None not in row
        remaining.remove((row["group"], row["operation"], row["backend"]))
        assert (int(row["width"]), int(row["height"])) == sizes[row["group"]]
        assert row["trials"] == "10"
        for field in fields[6:]:
            if row["backend"] == "cpu" and field != "median_total_ms":
                assert row[field] == ""
            else:
                assert 0 < float(row[field]) < math.inf
    assert not remaining, remaining


def limit_file_size():
    # Allow a partial write, then make the next write return EFBIG.
    signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
    resource.setrlimit(resource.RLIMIT_FSIZE, (64, 64))


def run(*args, stdout=subprocess.PIPE, **kwargs):
    return subprocess.run([program, "--calibrate", *args], text=True,
                          stdout=stdout, stderr=subprocess.PIPE, **kwargs)


with tempfile.TemporaryDirectory() as directory:
    output = Path(directory) / "profile.csv"
    output.write_text("previous data")
    saved = run(output)
    assert saved.returncode == 0 and not saved.stdout, saved.stderr
    previous = output.read_text()
    validate(previous)

    limited = dict(os.environ, OMP_THREAD_LIMIT="1")
    for args in [(), (output,)]:
        failed = run(*args, env=limited)
        assert failed.returncode == 1 and not failed.stdout
        assert "four OpenMP workers" in failed.stderr
    if cuda:
        failed = run(output, env=dict(os.environ, CUDA_VISIBLE_DEVICES="-1"))
        assert failed.returncode == 1 and not failed.stdout

    failed = run(output, preexec_fn=limit_file_size)
    assert failed.returncode == 1 and "Save calibration file" in failed.stderr, failed.stderr
    assert output.read_text() == previous
    assert list(output.parent.iterdir()) == [output]

    with open("/dev/full", "wb") as full:
        failed = run(stdout=full)
        assert failed.returncode == 1 and "standard output" in failed.stderr, failed.stderr

    printed = run()
    assert printed.returncode == 0, printed.stderr
    validate(printed.stdout)
