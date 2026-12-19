"""Restore original-resolution benchmark PNGs with no cropping or scaling."""
import csv
import hashlib
import zipfile
from pathlib import Path
from urllib.request import urlopen

import cv2

here = Path(__file__).resolve().parent
base = here.parents[1] / "build/highres"
archive = "https://data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_valid_HR.zip"
manifest = here / "inputs.csv"


def source(row):
    path = base / row["set"] / row["name"]
    if not path.exists():
        path.parent.mkdir(exist_ok=True, parents=True)
        if row["set"] == "div2k":
            bundle = base / "DIV2K_valid_HR.zip"
            if not bundle.exists():
                with urlopen(archive, timeout=180) as response, bundle.open("wb") as target:
                    import shutil
                    shutil.copyfileobj(response, target)
            with zipfile.ZipFile(bundle) as z:
                path.write_bytes(z.read("DIV2K_valid_HR/" + path.name))
        else:
            with urlopen(row["url"], timeout=60) as response:
                path.write_bytes(response.read())
    return path


def prepare(rows):
    hashes = set()
    for r in rows:
        path = source(r)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != r.get("sha256",digest) or digest in hashes:
            raise ValueError(path)
        hashes.add(digest)
        image = cv2.imread(str(path), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
        height, width = image.shape[:2]
        if width*height <= 1920*1080:
            raise ValueError(path)
        r.update(width=width,height=height,sha256=digest)
        out = base / (r["set"] + "-native")
        out.mkdir(exist_ok=True)
        if not cv2.imwrite(str(out / f"{int(r['id']):02}.png"), image,
                           [cv2.IMWRITE_PNG_COMPRESSION, 1]):
            raise OSError(out)
    print("Verified",len(hashes),"originals and saved full-size inputs with OpenCV",cv2.__version__)


if __name__ == "__main__":
    with manifest.open(newline="") as f:
        prepare(list(csv.DictReader(f)))
