"""Fetch deterministic, evenly spaced images from two pinned ODM collections."""
import csv
import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen
import cv2
import numpy as np

here = Path(__file__).resolve().parent
base = here.parents[1] / "build" / "validation"
sources = {"seneca": "9220acfdca75cc5e2dd6d27fe48550c5ae0877f2",
           "aukerman": "4e8031630f4193494c79b1c1d3524108826d1ba9"}


def fetch(url, path):
    if not path.exists():
        for i in range(4):
            try:
                with urlopen(url, timeout=60) as response:
                    data = response.read()
                path.write_bytes(data)
                break
            except OSError:
                if i == 3:
                    raise
                time.sleep(2 ** i)
    return path.read_bytes()


def prepare(row):
    folder = base / row["set"]
    folder.mkdir(exist_ok=True, parents=True)
    path = folder / row["name"]
    data = fetch(row["url"], path)
    img = cv2.imdecode(np.frombuffer(data, dtype=np.uint8),
                       cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if img is None:
        raise ValueError(f"Cannot decode {path}")
    h, w = img.shape[:2]
    if w*h <= 1920*1080:
        raise ValueError(path)
    actual = dict(row, width=str(w), height=str(h), sha256=hashlib.sha256(data).hexdigest())
    if "sha256" in row and actual != row:
        raise ValueError(path)
    if not cv2.imwrite(str(folder / f"{int(row['id']):02}.png"), img,
                       [cv2.IMWRITE_PNG_COMPRESSION, 1]):
        raise OSError(path)
    print(row["set"], row["id"], w, h, flush=True)
    return actual


def select():
    for name, rev in sources.items():
        repo = "OpenDroneMap/odm_data_" + name
        tree = json.loads(fetch(f"https://api.github.com/repos/{repo}/git/trees/{rev}?recursive=1",
                                base / (name + ".json")))
        assert tree["sha"] == rev
        files = sorted(f["path"] for f in tree["tree"]
                       if f["path"].lower().endswith(".jpg") and f["path"].startswith("images/"))
        for i in range(24):
            path = files[round(i*(len(files)-1)/23)]
            yield dict(set=name, id=str(i+1), name=Path(path).name,
                       url=f"https://raw.githubusercontent.com/{repo}/{rev}/{path}")


if __name__ == "__main__":
    base.mkdir(exist_ok=True, parents=True)
    manifest = here / "inputs.csv"
    if manifest.exists():
        with manifest.open(newline="") as f:
            rows = list(csv.DictReader(f))
    else:
        rows = list(select())
    with ThreadPoolExecutor(4) as pool:
        saved = list(pool.map(prepare, rows))
    with (here.parent/"congestion"/"inputs.csv").open(newline="") as f:
        prior = {r["sha256"] for r in csv.DictReader(f)}
    hashes = {r["sha256"] for r in saved}
    if len(hashes) != 48 or hashes & prior:
        raise ValueError("Check image overlap")
    if not manifest.exists():
        with manifest.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(saved[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(saved)
