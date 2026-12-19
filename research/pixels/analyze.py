"""Replay large-image forecasts and compare paired trials at native resolution."""
import math
import sys
from pathlib import Path
from statistics import mean, median

here = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(here.parent))
from congestion.analyze import audit, p95, paired, read

pairs = {"pixel": "auto", "pixel-dynamic": "dynamic"}


def forecast_error(batch, anchors, pixel_modes=pairs):
    # All native photos are in the large group. Rebuild the model in completion
    # order, advancing only to the tick visible when each job was submitted.
    op, mode = batch[0]["operation"], batch[0]["mode"]
    current = {d: anchors[op, d, "large"][1] for d in ("cpu", "gpu")}

    def scale(job, device):
        if mode not in pixel_modes:
            return 1
        area = int(job["width"]) * int(job["height"])
        x, y = anchors[op, device, "medium"]
        end, ref = anchors[op, device, "large"]
        assert area > x
        if area > end and ref < y:
            return 1
        return min(16, max(.05, (y + (ref-y)*(area-x)/(end-x)) / ref))

    seen, errors = 0, []
    for job in sorted(batch, key=lambda j: int(j["id"])):
        tick = int(job["completed"])
        assert seen <= tick < int(job["id"])
        for done in batch[seen:tick]:
            d = done["backend"]
            current[d] = .8 * current[d] + .2 * float(done["service_ms"]) / scale(done, d)
        seen = tick
        for d in current:
            predicted = float(job[d+"_estimate_ms"]) - float(job[d+"_wait_ms"])
            expected = current[d] * scale(job, d)
            assert math.isclose(predicted, expected, abs_tol=1e-7, rel_tol=1e-8), (
                op, mode, job["id"], d, predicted, expected)
            if d == job["backend"]:
                errors.append(abs(predicted - float(job["service_ms"])))
    return mean(errors)


def check(folder):
    jobs, runs = audit(folder, pairs, (*pairs, *pairs.values()))
    anchors = {(r["operation"], r["backend"], r["group"]):
               (int(r["width"])*int(r["height"]), float(r["median_total_ms"]))
               for r in read(folder, "calibration.csv")}
    labels = ("images/s", "p95_ms", "GPU_wait_p95_ms", "service_MAE_ms")
    print(*labels)
    for op in ("blur", "grayscale", "sobel"):
        for new, base in pairs.items():
            measurements = []
            for mode in (base, new):
                keys = [(op, i, mode) for i in range(1, 9)]
                values = [[float(runs[k][field]) for k in keys]
                          for field in ("images_per_second", "p95_ms")]
                values.append([p95([float(j["queue_ms"]) for j in jobs[k]
                                    if j["backend"] == "gpu"]) for k in keys])
                values.append([forecast_error(jobs[k], anchors) for k in keys])
                measurements.append(values)
                print(op, mode, *(round(median(v), 4) for v in values))
            for label, a, b in zip(labels, *measurements):
                print(label, paired(b, a))


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run with assertions enabled.")
    for folder in (list(map(Path, sys.argv[1:])) or [here/"results"/k for k in ("div2k","nasa")]):
        check(folder)
