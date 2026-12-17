"""Loading: restricted unpickling of the logit files, CIFAR images, arm Z inference and the shared network table."""

from __future__ import annotations

import functools
import importlib
import io
import pickle
import tarfile
import time
from dataclasses import dataclass

import numpy as np

from .fetch import DATA, ZOO, sha256_of

ALLOWED_GLOBALS = {
    ("numpy.core.multiarray", "_reconstruct"),
    ("numpy._core.multiarray", "_reconstruct"),
    ("numpy", "ndarray"),
    ("numpy", "dtype"),
}


class RestrictedUnpickler(pickle.Unpickler):
    """Accepts only the NumPy globals needed to rebuild arrays; anything else is refused."""

    def find_class(self, module, name):
        if (module, name) not in ALLOWED_GLOBALS:
            raise pickle.UnpicklingError(f"global {module}.{name} is refused")
        module = module.replace("numpy.core.", "numpy._core.")
        return getattr(importlib.import_module(module), name)


def restricted_loads(raw: bytes, encoding: str = "ASCII"):
    return RestrictedUnpickler(io.BytesIO(raw), encoding=encoding).load()


# Arm G in Guo's table order: (Kull's name, file name, dataset, image set d).
G_NETS = [
    ("c10_resnet110", "resnet110_c10", "c10", 0),
    ("c10_resnet110_SD", "resnet110_SD_c10", "c10", 0),
    ("c10_resnet_wide32", "resnet_wide32_c10", "c10", 0),
    ("c10_densenet40", "densenet40_c10", "c10", 0),
    ("c10_lenet5", "lenet5_c10", "c10", 0),
    ("c100_resnet110", "resnet110_c100", "c100", 1),
    ("c100_resnet110_SD", "resnet110_SD_c100", "c100", 1),
    ("c100_resnet_wide32", "resnet_wide32_c100", "c100", 1),
    ("c100_densenet40", "densenet40_c100", "c100", 1),
    ("c100_lenet5", "lenet5_c100", "c100", 1),
    ("SVHN_resnet152_SD", "resnet152_SD_SVHN", "svhn", 2),
]
Z_ARCHS = ["resnet20", "resnet32", "resnet44", "resnet56"]
# Arm Z: (name, dataset, arch, image set d).
Z_NETS = [(f"Z_{ds}_{a}", ds, a, 3 if ds == "c10" else 4) for ds in ("c10", "c100") for a in Z_ARCHS]

# Zoo accuracy gate (README best epoch, epoch 200), recorded in the screen.
ZOO_ACC = {
    ("c100", "resnet20"): (68.83, 68.48), ("c100", "resnet32"): (70.16, 70.00),
    ("c100", "resnet44"): (71.63, 71.63), ("c100", "resnet56"): (72.63, 72.37),
    ("c10", "resnet20"): (92.60, 92.56), ("c10", "resnet32"): (93.53, 93.41),
    ("c10", "resnet44"): (94.01, 93.85), ("c10", "resnet56"): (94.37, 94.21),
}
NORM = {
    "c10": ((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.201)),
    "c100": ((0.507, 0.4865, 0.4409), (0.2673, 0.2564, 0.2761)),
}


@dataclass
class Net:
    name: str
    arm: str
    dataset: str
    d: int
    zc: np.ndarray
    yc: np.ndarray
    zt: np.ndarray
    yt: np.ndarray

    @property
    def K(self) -> int:
        return self.zc.shape[1]


def load_logits(file_name: str):
    """((logits_val, y_val), (logits_test, y_test)) as float32 logits and int64 labels."""
    raw = (DATA / "logits" / f"probs_{file_name}_logits.p").read_bytes()
    (zc, yc), (zt, yt) = restricted_loads(raw)
    return zc, np.asarray(yc).reshape(-1).astype(np.int64), zt, np.asarray(yt).reshape(-1).astype(np.int64)


def cifar_test(dataset: str):
    """Official test images (N, 3, 32, 32) uint8 and labels."""
    tar_name, member, key = {
        "c10": ("cifar-10-python.tar.gz", "cifar-10-batches-py/test_batch", b"labels"),
        "c100": ("cifar-100-python.tar.gz", "cifar-100-python/test", b"fine_labels"),
    }[dataset]
    with tarfile.open(DATA / "cifar" / tar_name, "r:gz") as tf:
        d = restricted_loads(tf.extractfile(member).read(), encoding="bytes")
    return np.asarray(d[b"data"], dtype=np.uint8).reshape(-1, 3, 32, 32), np.asarray(d[key], dtype=np.int64)


def cifar10_1():
    x = np.load(DATA / "cifar10_1" / "cifar10.1_v6_data.npy", allow_pickle=False)
    y = np.load(DATA / "cifar10_1" / "cifar10.1_v6_labels.npy", allow_pickle=False)
    return np.ascontiguousarray(x.transpose(0, 3, 1, 2)), y.astype(np.int64)


def _zoo_weights(dataset: str, arch: str):
    prefix = {"c10": "cifar10", "c100": "cifar100"}[dataset]
    return next((f, h) for f, _, h in ZOO if f.startswith(f"{prefix}_{arch}-"))


def zoo_logits(dataset: str, arch: str, images: str = "test") -> np.ndarray:
    """float32 logits of a zoo network on its test set ("test") or on CIFAR-10.1 ("c10_1"), cached by weight hash."""
    file, sha = _zoo_weights(dataset, arch)
    cache = DATA / "zoo_logits" / f"{dataset}_{arch}_{images}.npz"
    if cache.exists():
        c = np.load(cache, allow_pickle=False)
        if str(c["weights_sha256"]) == sha:
            return c["logits"]
    import torch

    from .zoo_resnet import cifar_resnet

    if sha256_of(DATA / "zoo" / file) != sha:
        raise ValueError(f"sha256 mismatch for {file}")
    x, _ = cifar_test(dataset) if images == "test" else cifar10_1()
    model = cifar_resnet(arch, 10 if dataset == "c10" else 100)
    model.load_state_dict(torch.load(DATA / "zoo" / file, map_location="cpu", weights_only=True))
    model.eval()
    mean, std = (torch.tensor(v, dtype=torch.float32).view(1, 3, 1, 1) for v in NORM[dataset])
    out = []
    with torch.inference_mode():
        for i in range(0, len(x), 500):
            xb = torch.from_numpy(x[i:i + 500]).float().div_(255.0)
            out.append(model((xb - mean) / std).numpy())
    logits = np.concatenate(out).astype(np.float32)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, logits=logits, weights_sha256=np.array(sha))
    return logits


def stratified_half(y: np.ndarray, seed: int = 0):
    """Per class in increasing label order, a permutation of its indices; first half to calibration."""
    rng = np.random.default_rng(seed)
    cal, ev = [], []
    for k in np.unique(y):
        idx = rng.permutation(np.flatnonzero(y == k))
        cal.append(idx[: len(idx) // 2])
        ev.append(idx[len(idx) // 2:])
    return np.sort(np.concatenate(cal)), np.sort(np.concatenate(ev))


def zoo_gate() -> dict:
    """Gate (2): every zoo network's test accuracy within 0.05 points of its README or epoch-200 value."""
    out, t0 = {}, time.perf_counter()
    for name, ds, arch, _ in Z_NETS:
        _, y = cifar_test(ds)
        acc = 100.0 * float((zoo_logits(ds, arch).argmax(1) == y).mean())
        best, last = ZOO_ACC[(ds, arch)]
        out[name] = {
            "accuracy": acc, "readme_best": best, "epoch200": last,
            "matches": "readme_best" if abs(acc - best) <= 0.05 + 1e-9 else
                       "epoch200" if abs(acc - last) <= 0.05 + 1e-9 else None,
        }
    return {"networks": out, "passed": all(v["matches"] for v in out.values()),
            "seconds": time.perf_counter() - t0}


def build_networks(with_z: bool = True) -> list[Net]:
    """The 11 G networks and (with_z) the 8 Z networks, logits in float64."""
    nets = []
    for name, file, ds, d in G_NETS:
        zc, yc, zt, yt = load_logits(file)
        nets.append(Net(name, "G", ds, d, zc.astype(np.float64), yc, zt.astype(np.float64), yt))
    if with_z:
        for name, ds, arch, d in Z_NETS:
            _, y = cifar_test(ds)
            cal, ev = stratified_half(y, 0)
            z = zoo_logits(ds, arch).astype(np.float64)
            nets.append(Net(name, "Z", ds, d, z[cal], y[cal], z[ev], y[ev]))
    for d in {n.d for n in nets}:
        same = [n for n in nets if n.d == d]
        for n in same[1:]:
            if not (np.array_equal(n.yc, same[0].yc) and np.array_equal(n.yt, same[0].yt)):
                raise ValueError(f"networks of image set {d} disagree on labels: {n.name}")
    return nets


CACHE = DATA / "cache" / "networks.npz"


def save_networks(nets: list[Net]) -> None:
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    arrays = {}
    for n in nets:
        for f in ("zc", "yc", "zt", "yt"):
            arrays[f"{n.name}|{f}"] = getattr(n, f)
        arrays[f"{n.name}|meta"] = np.array([n.arm, n.dataset, str(n.d)])
    np.savez(CACHE, **arrays)
    load_networks.cache_clear()


@functools.cache
def load_networks() -> dict[str, Net]:
    """Worker-side access to the network table written by save_networks (read once per process)."""
    c = np.load(CACHE, allow_pickle=False)
    out = {}
    for name in dict.fromkeys(k.split("|")[0] for k in c.files):
        arm, ds, d = (str(v) for v in c[f"{name}|meta"])
        out[name] = Net(name, arm, ds, int(d), c[f"{name}|zc"], c[f"{name}|yc"], c[f"{name}|zt"], c[f"{name}|yt"])
    return out
