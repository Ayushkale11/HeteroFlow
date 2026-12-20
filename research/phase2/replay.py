"""Independent replay of fallback and forecasts using completion-order logs."""
import itertools
import math
import sys
from pathlib import Path

here = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(here.parent))
from congestion.analyze import audit, read
from operation.analyze import validate_choice

POLICIES = ("auto", "fallback", "operation")


def validate(row):
    if row["mode"] == "fallback":
        row = dict(row, mode="auto" if row["fallback_active"] == "1" else "operation")
    validate_choice(row)


def scale(job, anchors, d):
    area = int(job["width"]) * int(job["height"])
    x, y = anchors[d, "medium"]
    end, ref = anchors[d, "large"]
    assert area > x
    if area > end and ref < y:
        return 1.0
    return min(16.0, max(.05, (y + (ref - y) * (area - x) / (end - x)) / ref))


def trigger(batch, anchors):
    # CSV rows are in completion order. 'completed' is the count at dispatch.
    previous_slow = False
    for end in range(8, len(batch) + 1, 8):
        block = batch[end-8:end]
        expected = sum(anchors[j["backend"], "large"][1] *
                       scale(j, anchors, j["backend"]) for j in block)
        slow = sum(float(j["service_ms"]) for j in block) > 1.15 * expected
        if previous_slow and slow:
            return end
        previous_slow = slow
    return len(batch) + 1


def verify(batch, anchors):
    mode = batch[0]["mode"]
    switch = trigger(batch, anchors) if mode == "fallback" else len(batch)+1
    raw = {d: anchors[d, "large"][1] for d in ("cpu", "gpu")}
    pixel = raw.copy()
    seen = 0
    for job in sorted(batch, key=lambda j: int(j["id"])):
        tick = int(job["completed"])
        assert seen <= tick < int(job["id"])
        assert int(job["fallback_active"]) == (tick >= switch)
        for done in batch[seen:tick]:
            d = done["backend"]
            ms = float(done["service_ms"])
            raw[d] = .8 * raw[d] + .2 * ms
            pixel[d] = .8 * pixel[d] + .2 * ms / scale(done, anchors, d)
        seen = tick
        for d in raw:
            expected = raw[d] if mode == "auto" or tick >= switch else pixel[d] * scale(job, anchors, d)
            actual = float(job[d + "_estimate_ms"]) - float(job[d + "_wait_ms"])
            assert math.isclose(actual, expected, abs_tol=1e-7, rel_tol=1e-8), (job["id"], d, actual, expected)
            served = sum(j["backend"] == d for j in batch[:tick])
            assigned = sum(j["backend"] == d and int(j["id"]) < int(job["id"]) for j in batch)
            assert int(job[d+"_depth"]) == assigned - served


def audit_folder(folder):
    if not __debug__:
        raise SystemExit("Run with assertions enabled.")
    folder = Path(folder)
    jobs, runs = audit(folder, policies=POLICIES, validate_row=validate, trials=18,
                       replay_modes=dict.fromkeys(POLICIES, "auto"),
                       manifest_dir=here.parent / "validation", operations=("sobel",))
    orders = list(itertools.permutations(POLICIES)) * 3
    assert list(runs) == [("sobel", t, m) for t, seq in enumerate(orders, 1) for m in seq]
    anchors = {(r["backend"], r["group"]): (int(r["width"]) * int(r["height"]), float(r["median_total_ms"]))
               for r in read(folder, "calibration.csv") if r["operation"] == "sobel"}
    for batch in jobs.values():
        verify(batch, anchors)
    return jobs, runs


if __name__ == "__main__":
    for path in sys.argv[1:] or [here / "results" / d for d in ("seneca", "aukerman")]:
        audit_folder(path)
