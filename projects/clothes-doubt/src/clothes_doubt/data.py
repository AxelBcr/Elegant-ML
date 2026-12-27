"""Fashion-MNIST: download, check, read, split; and one image as a small PNG."""

import base64
import gzip
import hashlib
import struct
import urllib.request
import zlib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parents[2]
SOURCE = "http://fashion-mnist.s3-website.eu-central-1.amazonaws.com/"
SHA256 = {
    "train-images-idx3-ubyte.gz": "3aede38d61863908ad78613f6a32ed271626dd12800ba2636569512369268a84",
    "train-labels-idx1-ubyte.gz": "a04f17134ac03560a47e3764e11b92fc97de4d1bfaf8ba1a3aa29af54cc90845",
    "t10k-images-idx3-ubyte.gz": "346e55b948d973a97e58d2351dde16a484bd415d4595297633bb08f03db6a073",
    "t10k-labels-idx1-ubyte.gz": "67da17c76eaffca5446c3361aaab5c3cd6d1c2608764d35dfb1850b086bf8dd5",
}
CLASSES = ["T-shirt", "Trouser", "Pullover", "Dress", "Coat", "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]


def fetch():
    (ROOT / "data").mkdir(exist_ok=True)
    for name, expected in SHA256.items():
        path = ROOT / "data" / name
        if not path.exists():
            urllib.request.urlretrieve(SOURCE + name, path)
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise SystemExit(f"{path} differs from the published file: delete it and fetch again")


def load(part):
    """part: 'train' or 't10k'. Images as bytes, one row of 784 pixels each, and their labels."""
    images = gzip.decompress((ROOT / f"data/{part}-images-idx3-ubyte.gz").read_bytes())
    labels = gzip.decompress((ROOT / f"data/{part}-labels-idx1-ubyte.gz").read_bytes())
    return np.frombuffer(images, np.uint8, offset=16).reshape(-1, 784), np.frombuffer(labels, np.uint8, offset=8)


def first_copies(images):
    """Rows of the images kept once each copy is removed."""
    return np.array(sorted({image.tobytes(): row for row, image in reversed(list(enumerate(images)))}.values()))


def split(images, seed, validation=5_000, calibration=10_000):
    rows = np.random.default_rng(seed).permutation(first_copies(images))
    return {
        "validation": rows[:validation],
        "calibration": rows[validation : validation + calibration],
        "training": rows[validation + calibration :],
    }


def scale(images):
    return images.astype(np.float32) / 255


def png(image):
    """A 28 by 28 image as a PNG data URI."""
    def chunk(kind, body):
        return struct.pack(">I", len(body)) + kind + body + struct.pack(">I", zlib.crc32(kind + body))

    lines = b"".join(b"\0" + line.tobytes() for line in image.reshape(28, 28))
    header = struct.pack(">IIBBBBB", 28, 28, 8, 0, 0, 0, 0)
    data = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(lines, 9)) + chunk(b"IEND", b"")
    return "data:image/png;base64," + base64.b64encode(data).decode()
