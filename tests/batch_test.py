import csv
import os
from pathlib import Path
import shutil
import subprocess
import struct
import sys
import zlib
import tempfile


program, compare, samples, cuda = sys.argv[1:]


def check_batch(source, destination, profile, env=None, mode="auto"):
    subprocess.run([program, "--batch", source, destination, "blur", mode, profile],
                   check=True, env=env)
    with (destination / "decisions.csv").open(newline="") as log:
        rows = list(csv.DictReader(log))
    assert len(rows) == len(list(source.iterdir()))
    assert {row["input"] for row in rows} == {p.name for p in source.iterdir()}
    assert len({row["id"] for row in rows}) == len(rows)
    valid = []
    for row in rows:
        assert None not in row and None not in row.values()
        if row["input"] == "bad.png":
            assert row["reason"] == "decode_error" and not row["output"]
            continue
        assert float(row["latency_ms"]) >= float(row["service_ms"]) > 0
        subprocess.run([compare, Path(samples) / "blur.png", destination / row["output"]],
                       check=True)
        valid.append(row)
    assert len(valid) == len({row["output"] for row in valid}) == 12
    assert len(list(destination.glob("*.png"))) == 12
    return sorted(valid, key=lambda row: int(row["id"]))


with tempfile.TemporaryDirectory() as directory:
    root = Path(directory)
    source = root / "inputs"
    source.mkdir()
    for index in range(12):
        shutil.copyfile(Path(samples) / "colors.png", source / f'crop,"{index}".PnG')
    (source / "bad.png").write_bytes(b"broken")
    profile = root / "calibration.csv"
    header = ("group,width,height,operation,backend,trials,median_total_ms,"
              "median_upload_ms,median_kernels_ms,median_download_ms\n")
    cpu = "small,320,240,blur,cpu,10,10,,,\n"
    gpu = "small,320,240,blur,gpu,10,1,0.3,0.4,0.3\n"
    for data in ("", cpu + cpu, cpu.rstrip(",\n"), cpu + gpu.replace("0.3", "nan"),
                 cpu.replace("320", "3840"), cpu.replace(",10,10", ",0,10"), gpu + ","):
        profile.write_text(header + data)
        invalid = root / "invalid"
        failed = subprocess.run([program, "--batch", source, invalid, "blur", "auto", profile],
                                capture_output=True, text=True)
        assert failed.returncode == 1 and "calibration" in failed.stderr, failed.stderr
        assert not invalid.exists()
    profile.write_bytes((header + cpu + gpu).replace("\n", "\r\n").encode())
    rows = check_batch(source, root / "disabled", profile, dict(os.environ, CUDA_VISIBLE_DEVICES="-1"))
    assert all(row["backend"] == "cpu" and row["reason"] == "gpu_unavailable" for row in rows)
    assert all(not row["gpu_estimate_ms"] for row in rows)
    disabled = check_batch(source, root / "adaptive-disabled", profile,
                           dict(os.environ, CUDA_VISIBLE_DEVICES="-1"), "adaptive")
    assert all(r["reason"] == "gpu_unavailable" and not r["gpu_score_ms"] for r in disabled)
    balanced = check_batch(source, root / "balanced-disabled", profile,
                           dict(os.environ, CUDA_VISIBLE_DEVICES="-1"), "balanced")
    assert all(r["reason"] == "gpu_unavailable" and not r["gpu_score_ms"] for r in balanced)
    ready = check_batch(source, root / "ready-disabled", profile,
                        dict(os.environ, CUDA_VISIBLE_DEVICES="-1"), "ready")
    assert all(r["reason"] == "gpu_unavailable" and not r["gpu_score_ms"] for r in ready)
    # A 720p row must interpolate the CPU anchors even without CUDA.
    def chunk(tag, data):
        return (struct.pack(">I", len(data)) + tag + data
                + struct.pack(">I", zlib.crc32(tag + data)))

    hd = root / "hd"
    hd.mkdir()
    dimensions = struct.pack(">IIBBBBB", 1280, 720, 8, 2, 0, 0, 0)
    (hd / "test.png").write_bytes(bytes.fromhex("89504e470d0a1a0a") +
                                  chunk(b"IHDR", dimensions) +
                                  chunk(b"IDAT", zlib.compress(bytes((1280 * 3 + 1) * 720))) +
                                  chunk(b"IEND", b""))
    anchors = root / "anchors.csv"
    anchors.write_text(header + cpu + gpu + "medium,1920,1080,blur,cpu,10,36,,,\n"
                       + "medium,1920,1080,blur,gpu,10,8,1,6,1\n")
    for mode in ("auto", "split", "balanced", "ready", "guarded", "dynamic", "pixel", "pixel-dynamic", "pressure", "pixel-pressure", "operation"):
        dest = root / ("hd-" + mode)
        subprocess.run([program, "--batch", hd, dest, "blur", mode, anchors],
                       env=dict(os.environ, CUDA_VISIBLE_DEVICES="-1"), check=True)
        with (dest / "decisions.csv").open() as log:
            row = next(csv.DictReader(log))
        assert float(row["cpu_estimate_ms"]) == (36 if mode in ("auto", "pressure") else 21)
        assert row["backend"] == "cpu"
    # The profile dimensions are user supplied. At 720p the interpolation
    # fraction is 11/15 between 320x240 and 1280x960, giving 32 ms.
    anchors.write_text(header + cpu + gpu + "medium,1280,960,blur,cpu,10,40,,,\n"
                       + "medium,1280,960,blur,gpu,10,8,1,6,1\n")
    dest = root / "custom-pixels"
    subprocess.run([program, "--batch", hd, dest, "blur", "pixel", anchors],
                   env=dict(os.environ, CUDA_VISIBLE_DEVICES="-1"), check=True)
    with (dest / "decisions.csv").open() as log:
        assert float(next(csv.DictReader(log))["cpu_estimate_ms"]) == 32

    # Exercise the operation-specific forecast selection without a GPU.
    custom = anchors.read_text()
    for op, expected in (("grayscale", 40), ("sobel", 32)):
        anchors.write_text(custom.replace("blur", op))
        dest = root / ("operation-" + op)
        subprocess.run([program, "--batch", hd, dest, op, "operation", anchors],
                       env=dict(os.environ, CUDA_VISIBLE_DEVICES="-1"), check=True)
        with (dest / "decisions.csv").open() as log:
            row = next(csv.DictReader(log))
        assert float(row["cpu_estimate_ms"]) == expected
        assert row["backend"] == "cpu" and row["reason"] == "gpu_unavailable"
    anchors.write_text(header + gpu)
    missing = check_batch(source, root / "operation-missing", anchors,
                          mode="operation")
    assert all(row["reason"] == "uncalibrated" for row in missing)

    # Week 4 profiles have no Sobel data. The scheduler must still produce edges.
    edges = root / "edges"
    subprocess.run([program, "--batch", source, edges, "sobel", "auto", profile], check=True)
    reference = root / "sobel.png"
    subprocess.run([program, Path(samples) / "colors.png", reference, "sobel", "1"], check=True)
    with (edges / "decisions.csv").open(newline="") as log:
        edge_rows = [row for row in csv.DictReader(log) if row["output"]]
    assert len(edge_rows) == 12
    for row in edge_rows:
        assert row["operation"] == "sobel" and row["reason"] == "uncalibrated"
        subprocess.run([compare, reference, edges / row["output"]], check=True)
    if cuda == "1":
        # A lone GPU row must not become usable after the first CPU job completes.
        profile.write_text(header + gpu.replace(",10,1,", ",10,0.000001,"))
        partial = check_batch(source, root / "partial", profile)
        assert all(r["backend"] == "cpu" and r["reason"] == "uncalibrated" for r in partial)
        profile.write_text(header + cpu + gpu)
        shared = root / "shared.png"
        subprocess.run([program, Path(samples) / "colors.png", shared, "blur", "gpu-shared"],
                       check=True)
        subprocess.run([compare, Path(samples) / "blur.png", shared], check=True)
        rows = check_batch(source, root / "gpu", profile)
        assert rows[0]["backend"] == "gpu" and rows[0]["reason"] == "gpu_sooner"
        profile.write_text(header + "small,320,240,blur,cpu,10,1.04,,,\n"
                           + "small,320,240,blur,gpu,10,1,0.3,0.4,0.3\n")
        rows = check_batch(source, root / "close", profile)
        assert rows[0]["backend"] == "cpu" and rows[0]["reason"] == "within_5_percent"
