import csv
from pathlib import Path
import subprocess
import sys
import tempfile


def exercise(root, scenario):
    # At 3.25 services the third job still prefers GPU under auto, but a
    # backlog of two GPU services should trigger the pressure adjustment.
    pressure = sys.argv[2:] in (["pressure"], ["pixel-pressure"])
    cpu_ms = 3250 if pressure else 2500
    profile = root / "costs.csv"
    profile.write_text(
        "group,width,height,operation,backend,trials,median_total_ms,"
        "median_upload_ms,median_kernels_ms,median_download_ms\n"
        f"small,320,240,blur,cpu,10,{cpu_ms},,,\n"
        "small,320,240,blur,gpu,10,1000,300,400,300\n"
    )
    output = root / scenario
    run = subprocess.run([sys.argv[1], root / (scenario + "-input"), output, profile, scenario, *sys.argv[2:]],
                         capture_output=True, text=True)
    assert run.returncode == 0, run.stderr
    with (output / "decisions.csv").open() as log:
        rows = sorted(csv.DictReader(log), key=lambda row: int(row["id"]))
    count = 80 if sys.argv[2:] and scenario == "busy" else 24
    assert len(rows) == len(list(output.glob("*.png"))) == count
    for index, row in enumerate(rows, 1):
        assert row["id"] == str(index) and row["input"] == f"{100 + index}.png"
        assert row["output"] == f"{index}.png"
        assert float(row["latency_ms"]) >= float(row["service_ms"]) > 0
    assert float(rows[1]["gpu_wait_ms"]) > 0
    if pressure:
        for row in rows:
            assert None not in row and None not in row.values()
            assert 0 <= float(row["queue_ms"]) <= float(row["latency_ms"])
        assert float(rows[2]["cpu_estimate_ms"]) > 1.05 * float(rows[2]["gpu_estimate_ms"])
        assert rows[2]["reason"] == "gpu_pressure" and rows[2]["backend"] == "cpu"
    else:
        assert float(rows[2]["gpu_estimate_ms"]) > float(rows[2]["cpu_estimate_ms"])
        assert rows[2]["reason"] == "cpu_sooner" or (
            sys.argv[2:] in (["balanced"], ["ready"], ["guarded"], ["dynamic"], ["pixel-dynamic"]) and rows[2]["reason"] == "moved_to_gpu")
    if sys.argv[2:] and not pressure and sys.argv[2:] != ["operation"]:
        assert all(None not in row and None not in row.values() for row in rows)
        assert rows[0]["cpu_wait_margin_ms"] == "0"
        assert rows[0]["gpu_work_margin_ms"] == "0"
        assert rows[0]["gpu_score_ms"] == rows[0]["gpu_estimate_ms"]
        if scenario == "busy":
            # At least 72 jobs have finished before the last dispatch. One device
            # must have 32 observations for this single resolution.
            if sys.argv[2:] == ["adaptive"]:
                assert "group" in (rows[-1]["cpu_work_source"], rows[-1]["gpu_work_source"])
            for row in rows:
                cpu, gpu = float(row["cpu_score_ms"]), float(row["gpu_score_ms"])
                initial = "cpu" if cpu <= 1.05 * gpu else "gpu"
                if row["reason"].startswith("moved_to_"):
                    assert sys.argv[2:] in (["balanced"], ["ready"], ["guarded"], ["dynamic"], ["pixel-dynamic"])
                    assert row["backend"] != initial and row["reason"] == "moved_to_" + row["backend"]
                else:
                    assert row["backend"] == initial
        if scenario == "fail":
            assert not rows[-1]["gpu_score_ms"]
    if scenario == "busy":
        assert all(row["backend"] == "gpu" or row["reason"] == "moved_to_cpu" for row in rows[:2])
        assert all(row["reason"] != "cuda_fallback" for row in rows)
    else:
        assert "Launch grayscale kernel" in run.stderr, run.stderr
        assert all(row["backend"] == "cpu" for row in rows)
        assert all(row["reason"] == "cuda_fallback" for row in rows[:2])
        assert rows[-1]["reason"] == "gpu_unavailable"
        for row in rows:
            if row["reason"] == "gpu_unavailable":
                assert not row["gpu_estimate_ms"]
                assert float(row["gpu_wait_ms"]) == 0, row
    print(scenario, "verified", count, "outputs", flush=True)


with tempfile.TemporaryDirectory() as directory:
    exercise(Path(directory), "busy")
    exercise(Path(directory), "fail")
