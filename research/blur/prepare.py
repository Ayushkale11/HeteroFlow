"""Download benchmark inputs only into ignored build/. Requires OpenCV and NumPy."""
import csv
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen

import cv2
import numpy as np

root = Path(__file__).resolve().parents[2]
dest = root / "build" / "photos"
manifest = Path(__file__).with_name("photos.csv")
sizes = [(321, 239), (1280, 720), (1920, 1080), (3840, 2160)]


def sources():
    if manifest.exists():
        with manifest.open(newline="") as f:
            return list(csv.DictReader(f))
    api = "https://api.github.com/repos/BIDS/BSDS500/contents/BSDS500/data/images/test"
    with urlopen(api, timeout=25) as response:
        names = sorted(row["name"] for row in json.load(response) if row["name"].endswith(".jpg"))
    base = "https://raw.githubusercontent.com/BIDS/BSDS500/master/BSDS500/data/images/test/"
    return [dict(dataset="kodak", index=i, url=f"https://r0k.us/graphics/kodak/kodak/kodim{i:02}.png")
            for i in range(1,25)] + [dict(dataset="bsds", index=i, url=base + name)
                                      for i,name in enumerate(names[:24],1)]


def prepare(row):
    name, index = row["dataset"], int(row["index"])
    source = dest / "originals" / name / Path(row["url"]).name
    source.parent.mkdir(parents=True, exist_ok=True)
    if not source.exists():
        for attempt in range(3):
            try:
                with urlopen(row["url"], timeout=25) as response:
                    data = response.read()
                if cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR) is None:
                    raise ValueError("Bad input " + row["url"])
                source.write_bytes(data)
                break
            except OSError:
                if attempt == 2:
                    raise
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    if row.get("sha256", digest) != digest:
        raise ValueError("Source changed " + str(source))
    image = cv2.imread(str(source), cv2.IMREAD_COLOR)
    w, h = sizes[(index-1) % len(sizes)]
    row.update(sha256=digest, width=image.shape[1], height=image.shape[0], scaled_width=w, scaled_height=h)
    for kind in ["native","scaled"]:
        folder = dest / (name + "-" + kind)
        folder.mkdir(parents=True,exist_ok=True)
        pixels = image if kind == "native" else cv2.resize(image,(w,h),interpolation=cv2.INTER_LINEAR)
        if not cv2.imwrite(str(folder / f"{index:02}.png"), pixels):
            raise OSError(folder)
    return row


if __name__ == "__main__":
    rows = sources()
    if len(rows) != 48:
        raise ValueError("Expected 24 images per collection")
    with ThreadPoolExecutor(4) as pool:
        records = list(pool.map(prepare, rows))
    if not manifest.exists():
        with manifest.open("w",newline="") as f:
            writer = csv.DictWriter(f,fieldnames=records[0].keys(),lineterminator="\n")
            writer.writeheader()
            writer.writerows(records)
    print("Prepared", len(records), "verified originals, native and scaled sets",cv2.__version__)
