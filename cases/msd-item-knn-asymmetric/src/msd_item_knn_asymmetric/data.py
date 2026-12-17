"""Read the MSD triplets, index users and songs, and build the matrices and splits every arm uses.

Song index: first appearance over train, valid visible, valid hidden, test visible, test hidden (386,213 songs).
User index: first appearance in each split's file (train_triplets.txt; the visible file of each evaluation split).
Every seeded draw starts from these orders. Rows of the training CSR keep each user's songs in file order.
"""

import time
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as pacsv
import scipy.sparse as sp

DATA = Path(__file__).resolve().parents[2] / "data"
CACHE = DATA / "cache"
TRAIN_ZIP = DATA / "train_triplets.txt.zip"
EVAL_ZIP = DATA / "EvalDataYear1MSDWebsite.zip"
EVAL_FILES = {
    "valid_vis": "year1_valid_triplets_visible.txt",
    "valid_hid": "year1_valid_triplets_hidden.txt",
    "test_vis": "year1_test_triplets_visible.txt",
    "test_hid": "year1_test_triplets_hidden.txt",
}
SCREEN = {  # counts from the screen (README); the build stops if one differs
    "train_triplets": 48_373_586,
    "train_users": 1_019_318,
    "train_songs": 384_546,
    "songs": 386_213,
    "valid_users": 10_000,
    "test_users": 100_000,
    "valid_vis": 131_039,
    "valid_hid": 135_938,
    "test_vis": 1_319_894,
    "test_hid": 1_368_430,
}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _read(f) -> pa.Table:
    return pacsv.read_csv(
        f,
        read_options=pacsv.ReadOptions(column_names=["user", "song", "count"], block_size=1 << 26),
        parse_options=pacsv.ParseOptions(delimiter="\t"),
        convert_options=pacsv.ConvertOptions(
            column_types={"user": pa.string(), "song": pa.string(), "count": pa.int32()}
        ),
    )


def _member(z: zipfile.ZipFile, name: str) -> str:
    (m,) = [n for n in z.namelist() if n.endswith(name)]
    return m


def _csr(rows: np.ndarray, cols: np.ndarray, vals: np.ndarray, n_rows: int, n_cols: int) -> sp.csr_matrix:
    """CSR with each row's entries in file order (stable sort by row)."""
    order = np.argsort(rows, kind="stable") if np.any(np.diff(rows) < 0) else np.arange(rows.size)
    indptr = np.zeros(n_rows + 1, np.int64)
    np.cumsum(np.bincount(rows, minlength=n_rows), out=indptr[1:])
    m = sp.csr_matrix((vals[order].astype(np.int32), cols[order].astype(np.int32), indptr), shape=(n_rows, n_cols))
    return m


def _no_duplicates(rows: np.ndarray, cols: np.ndarray, n_cols: int) -> bool:
    key = np.sort(rows.astype(np.int64) * n_cols + cols)
    return not np.any(key[1:] == key[:-1])


def build_cache() -> None:
    """Read both zips once, check the screen's facts, write data/cache/msd.npz."""
    CACHE.mkdir(parents=True, exist_ok=True)
    log("reading train_triplets.txt")
    with zipfile.ZipFile(TRAIN_ZIP) as z, z.open(_member(z, "train_triplets.txt")) as f:
        tr = _read(f)
    ev = {}
    with zipfile.ZipFile(EVAL_ZIP) as z:
        for k, name in EVAL_FILES.items():
            with z.open(_member(z, name)) as f:
                ev[k] = _read(f)
    log(f"read {tr.num_rows} training triplets; evaluation files {[ev[k].num_rows for k in EVAL_FILES]}")
    for t in [tr, *ev.values()]:
        assert all(c.null_count == 0 for c in t.columns), "empty field"

    chunks = list(tr["song"].chunks)
    for k in EVAL_FILES:
        chunks += ev[k]["song"].chunks
    song_ids = pc.unique(pa.chunked_array(chunks))
    n_songs = len(song_ids)

    def song_index(col):
        return pc.index_in(col, value_set=song_ids).to_numpy().astype(np.int32)

    train_users = pc.unique(tr["user"])
    tu = pc.index_in(tr["user"], value_set=train_users).to_numpy().astype(np.int32)
    ts = song_index(tr["song"])
    tc = tr["count"].to_numpy().astype(np.int32)
    n_train = len(train_users)
    assert _no_duplicates(tu, ts, n_songs), "duplicate (user, song) in training"
    out = {"n_songs": np.int64(n_songs)}
    train = _csr(tu, ts, tc, n_train, n_songs)
    out.update(train_indptr=train.indptr, train_indices=train.indices, train_data=train.data)
    del tu, ts, tc, tr

    for split in ("valid", "test"):
        vis, hid = ev[f"{split}_vis"], ev[f"{split}_hid"]
        users = pc.unique(vis["user"])
        assert not pc.any(pc.is_in(users, value_set=train_users)).as_py(), "evaluation user in training"
        vu = pc.index_in(vis["user"], value_set=users).to_numpy().astype(np.int32)
        hu = pc.index_in(hid["user"], value_set=users)
        assert hu.null_count == 0 and len(pc.unique(hid["user"])) == len(users), "visible and hidden users differ"
        hu = hu.to_numpy().astype(np.int32)
        vs, hs = song_index(vis["song"]), song_index(hid["song"])
        nu = len(users)
        assert _no_duplicates(vu, vs, n_songs) and _no_duplicates(hu, hs, n_songs), f"duplicates in {split}"
        kv = vu.astype(np.int64) * n_songs + vs
        kh = hu.astype(np.int64) * n_songs + hs
        assert np.intersect1d(kv, kh).size == 0, f"{split}: a song is in both halves"
        dv, dh = np.bincount(vu, minlength=nu), np.bincount(hu, minlength=nu)
        assert np.all((dh == dv) | (dh == dv + 1)), f"{split}: halves are not split at ceil(n/2)"
        v = _csr(vu, vs, vis["count"].to_numpy(), nu, n_songs)
        h = _csr(hu, hs, hid["count"].to_numpy(), nu, n_songs)
        for name, m in ((f"{split}_vis", v), (f"{split}_hid", h)):
            out.update({f"{name}_indptr": m.indptr, f"{name}_indices": m.indices, f"{name}_data": m.data})

    np.savez(CACHE / "msd.npz", **out)
    log(f"wrote {CACHE / 'msd.npz'}")


@dataclass
class MSD:
    n_songs: int
    train: sp.csr_matrix  # training users x songs, play counts
    valid_vis: sp.csr_matrix
    valid_hid: sp.csr_matrix
    test_vis: sp.csr_matrix
    test_hid: sp.csr_matrix


def load() -> MSD:
    path = CACHE / "msd.npz"
    if not path.exists():
        build_cache()
    z = np.load(path)
    n_songs = int(z["n_songs"])

    def m(name):
        indptr = z[f"{name}_indptr"]
        return sp.csr_matrix((z[f"{name}_data"], z[f"{name}_indices"], indptr), shape=(indptr.size - 1, n_songs))

    d = MSD(n_songs, m("train"), m("valid_vis"), m("valid_hid"), m("test_vis"), m("test_hid"))
    check_screen(d)
    return d


def check_screen(d: MSD) -> None:
    got = {
        "train_triplets": d.train.nnz,
        "train_users": d.train.shape[0],
        "train_songs": int(np.count_nonzero(np.bincount(d.train.indices, minlength=d.n_songs))),
        "songs": d.n_songs,
        "valid_users": d.valid_vis.shape[0],
        "test_users": d.test_vis.shape[0],
        "valid_vis": d.valid_vis.nnz,
        "valid_hid": d.valid_hid.nnz,
        "test_vis": d.test_vis.nnz,
        "test_hid": d.test_hid.nnz,
    }
    bad = {k: (got[k], v) for k, v in SCREEN.items() if got[k] != v}
    assert not bad, f"data differ from the screen: {bad}"


@dataclass
class Train:
    """The binary training relation in the two orientations the kernels walk."""

    uptr: np.ndarray  # user -> songs (CSR indptr, int64)
    uidx: np.ndarray  # int32
    sptr: np.ndarray  # song -> users (CSC indptr, int64)
    sidx: np.ndarray  # int32
    n: np.ndarray  # listeners per song, int64
    ulen: np.ndarray  # songs per user, int64
    poprank: np.ndarray  # rank of each song by (listeners desc, index asc)
    pop_order: np.ndarray  # songs in that order

    @property
    def n_songs(self) -> int:
        return self.n.size


def make_train(csr: sp.csr_matrix) -> Train:
    csr = csr.tocsr()
    csc = csr.tocsc()
    n = np.diff(csc.indptr).astype(np.int64)
    pop_order = np.lexsort((np.arange(n.size), -n)).astype(np.int64)
    poprank = np.empty(n.size, np.int64)
    poprank[pop_order] = np.arange(n.size)
    return Train(
        csr.indptr.astype(np.int64),
        csr.indices.astype(np.int32),
        csc.indptr.astype(np.int64),
        csc.indices.astype(np.int32),
        n,
        np.diff(csr.indptr).astype(np.int64),
        poprank,
        pop_order,
    )


def split_halves(csr: sp.csr_matrix, users: np.ndarray, rng: np.random.Generator):
    """For each user (in the given order) shuffle its songs and hide ceil(n/2): returns visible, hidden CSR."""
    vi, hi, vp, hp = [], [], [0], [0]
    for u in users:
        s = csr.indices[csr.indptr[u] : csr.indptr[u + 1]]
        p = s[rng.permutation(s.size)]
        k = -(-s.size // 2)
        hi.append(p[:k])
        vi.append(p[k:])
        vp.append(vp[-1] + s.size - k)
        hp.append(hp[-1] + k)
    n = csr.shape[1]

    def mk(idx, ptr):
        idx = np.concatenate(idx).astype(np.int32)
        return sp.csr_matrix((np.ones(idx.size, np.int32), idx, np.array(ptr, np.int64)), shape=(len(users), n))

    return mk(vi, vp), mk(hi, hp)


def drop_rows(csr: sp.csr_matrix, rows: np.ndarray) -> sp.csr_matrix:
    keep = np.ones(csr.shape[0], bool)
    keep[rows] = False
    return csr[np.flatnonzero(keep)]


@dataclass
class Holdout:
    train: sp.csr_matrix  # training matrix without the held-out users
    vis: sp.csr_matrix
    hid: sp.csr_matrix
    users: np.ndarray  # held-out users (training indices, ascending)


def hv_split(train: sp.csr_matrix) -> tuple[Holdout, np.ndarray]:
    """E2: 100,000 training users (seed 2013) split in halves; 20,000 of them scored (seed 2014)."""
    rng = np.random.default_rng(2013)
    users = np.sort(rng.permutation(train.shape[0])[:100_000])
    vis, hid = split_halves(train, users, rng)
    sample = np.random.default_rng(2014).permutation(users.size)[:20_000]
    return Holdout(drop_rows(train, users), vis, hid, users), sample


def calibration_users(train: sp.csr_matrix):
    """A5: 50,000 training users (seed 2016) split like E2; queried against the full matrix leaving each one out."""
    rng = np.random.default_rng(2016)
    users = np.sort(rng.permutation(train.shape[0])[:50_000])
    vis, hid = split_halves(train, users, rng)
    return users, vis, hid


def subsample_users(n_users: int, frac: float) -> np.ndarray:
    """A8: nested subsamples of training users (seed 2015)."""
    perm = np.random.default_rng(2015).permutation(n_users)
    return np.sort(perm[: int(round(frac * n_users))])


def binary(csr: sp.csr_matrix) -> sp.csr_matrix:
    m = csr.copy()
    m.data = np.ones_like(m.data)
    return m


if __name__ == "__main__":
    t = time.time()
    d = load()
    log(f"loaded and checked in {time.time() - t:.1f} s")
