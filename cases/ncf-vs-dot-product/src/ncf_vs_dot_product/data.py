"""Load the NCF split of MovieLens 1M, remove test items from their own negatives, and build the holdout split."""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

CASE = Path(__file__).resolve().parents[2]
DATA = CASE / "data"
RESULTS = CASE / "results"
N_USERS, N_ITEMS = 6040, 3706


@dataclass
class Split:
    """Training rows and, per user, one held-out item and its negatives (padded; `neg_mask` marks the real ones)."""

    train: np.ndarray  # (n, 2) int64 user, item in file order
    test: np.ndarray  # (n_users,) held-out item per user
    neg: np.ndarray  # (n_users, 99) int64
    neg_mask: np.ndarray  # (n_users, 99) bool, False where a negative equals the held-out item (dedupe)
    n_users: int = N_USERS
    n_items: int = N_ITEMS

    def train_mask(self) -> np.ndarray:
        m = np.zeros((self.n_users, self.n_items), dtype=bool)
        m[self.train[:, 0], self.train[:, 1]] = True
        return m

    def csr(self):
        """Items of each user in a CSR layout (indptr, indices), sorted by user."""
        order = np.argsort(self.train[:, 0], kind="stable")
        counts = np.bincount(self.train[:, 0], minlength=self.n_users)
        return np.concatenate([[0], np.cumsum(counts)]), self.train[order, 1]


def _read_ints(path: Path, cols: int) -> np.ndarray:
    return np.loadtxt(path, dtype=np.int64, usecols=range(cols))


def parse_raw() -> dict:
    """Parse the three NCF files once and cache them in data/parsed.npz."""
    cache = DATA / "parsed.npz"
    if cache.exists():
        return dict(np.load(cache))
    train = _read_ints(DATA / "ml-1m.train.rating", 4)
    test = _read_ints(DATA / "ml-1m.test.rating", 4)
    neg_users, neg_test, negs = [], [], []
    for line in (DATA / "ml-1m.test.negative").read_text().splitlines():
        head, *rest = line.split("\t")
        u, i = head.strip("()").split(",")
        neg_users.append(int(u))
        neg_test.append(int(i))
        negs.append([int(x) for x in rest])
    out = {"train": train, "test": test, "neg_users": np.array(neg_users), "neg_test": np.array(neg_test),
           "neg": np.array(negs, dtype=np.int64)}
    tmp = cache.with_name("parsed.tmp.npz")
    np.savez(tmp, **out)
    tmp.replace(cache)
    return out


def dedupe_mask(neg: np.ndarray, test_items: np.ndarray) -> np.ndarray:
    """False where a negative equals the user's held-out item: NCF's `evaluate.py` keys candidates in a dict, so the
    duplicate collapses."""
    return neg != test_items[:, None]


def load_split(log=print) -> Split:
    raw = parse_raw()
    train, test, neg = raw["train"], raw["test"], raw["neg"]
    assert neg.shape == (N_USERS, 99), neg.shape
    assert np.array_equal(raw["neg_users"], test[:, 0]) and np.array_equal(raw["neg_test"], test[:, 1])
    assert np.array_equal(test[:, 0], np.arange(N_USERS))
    mask = dedupe_mask(neg, test[:, 1])
    log(f"loaded {len(train):,} training rows, {len(test):,} test rows, {neg.shape[1]} negatives per user; "
        f"dedupe removes the held-out item from the negatives of {int((~mask).any(1).sum())} users")
    no_train = np.setdiff1d(test[:, 1], train[:, 1])
    log(f"test items without a training row: {len(no_train)} (kept)")
    return Split(train=train[:, :2].copy(), test=test[:, 1].copy(), neg=neg, neg_mask=mask)


def build_holdout(split: Split, log=print, write: bool = True) -> Split:
    """Holdout of Rendle's `create_hold_out.pl`: each user's first train-file row is the held-out item; 99 negatives
    drawn without replacement from the items absent from the user's train-file rows (the test item can be drawn)."""
    users = split.train[:, 0]
    first = np.r_[True, users[1:] != users[:-1]]
    assert np.array_equal(users[first], np.arange(split.n_users)), "train file is not grouped by user"
    hold_item = split.train[first, 1]
    hold_train = split.train[~first]
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence(2026)))
    mask = split.train_mask()
    all_items = np.arange(split.n_items)
    neg = np.empty((split.n_users, 99), dtype=np.int64)
    for u in range(split.n_users):
        neg[u] = rng.choice(all_items[~mask[u]], 99, replace=False)
    hold = Split(train=hold_train, test=hold_item, neg=neg, neg_mask=np.ones_like(neg, dtype=bool))
    if not write:
        return hold
    out = DATA / "holdout"
    out.mkdir(parents=True, exist_ok=True)
    files = {"holdout.train.rating": hold_train, "holdout.test.rating": np.c_[np.arange(split.n_users), hold_item],
             "holdout.test.negative": np.c_[np.arange(split.n_users), neg]}
    hashes = {}
    for name, arr in files.items():
        with open(out / name, "w", newline="\n") as f:  # LF on every platform, so the hashes agree
            np.savetxt(f, arr, fmt="%d", delimiter="\t")
        hashes[name] = hashlib.sha256((out / name).read_bytes()).hexdigest()
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "holdout_sha256.json").write_text(json.dumps(hashes, indent=2) + "\n")
    log(f"holdout: {len(hold_train):,} training rows, {split.n_users} held-out rows, 99 negatives each")
    return hold


def load_ratings_dat() -> np.ndarray:
    """ratings.dat of the GroupLens zip as (user, movie, rating, timestamp), raw ids."""
    import zipfile
    with zipfile.ZipFile(DATA / "ml-1m.zip") as z:
        text = z.read("ml-1m/ratings.dat").decode()
    return np.array([[int(x) for x in line.split("::")] for line in text.splitlines()], dtype=np.int64)
