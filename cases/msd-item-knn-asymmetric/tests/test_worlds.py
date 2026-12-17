"""Known-truth worlds: popularity is Bayes in the first, a cluster posterior in the second; plus leakage checks."""

import numpy as np
import pytest

from msd_item_knn_asymmetric import aggregate, data, ease, ials, knn, metrics, simulate

GRID = knn.asym_grid([0.0, 0.25, 0.5], [1, 3, 5])


def _split(w, n_val):
    return (w.vis[:n_val], w.hid[:n_val]), (w.vis[n_val:], w.hid[n_val:])


def arms(train, val, test):
    """AP per test user of every arm, each tuned on the validation users."""
    tr = data.make_train(train)
    (vv, vh), (tv, th) = val, test
    out = {"popularity": knn.popularity(tr, tv, th)["ap"]}
    g = int(knn.item_scores(tr, vv, vh, GRID)["ap"].mean(0).argmax())
    best = GRID[g]
    isr = knn.item_scores(tr, tv, th, [best], K=1000, mode=1)
    out["IS"] = isr["ap"][:, 0]
    usr = knn.user_scores(tr, tv, th, [(0.3, 5)], K=1000, mode=1)
    out["US"] = usr["ap"][:, 0]
    dr = aggregate.draws(np.arange(tv.shape[0]), seed=1)
    bl = aggregate.stochastic(isr["lists"][:, 0], usr["lists"][:, 0], dr, 0.8, tr.n_songs)
    out["blend"] = metrics.list_metrics(bl, th)[:, 0]
    songs = tr.pop_order[: int((tr.n > 0).sum())]
    G = ease.gram(train, songs)
    lam = max((100.0, 1000.0), key=lambda l: metrics.list_metrics(
        ease.ease_lists(ease.inverse(G, l), songs, vv, tr.poprank), vh)[:, 0].mean())
    out["EASE"] = metrics.list_metrics(ease.ease_lists(ease.inverse(G, lam), songs, tv, tr.poprank), th)[:, 0]
    m = ials.fit(train, factors=16, reg=10.0, alpha=10.0, iterations=8)
    lists = ials.ials_lists(m, ials.fold_in(m, tv), tv, tr.n > 0, tr.poprank)
    out["iALS"] = metrics.list_metrics(lists, th)[:, 0]
    return out, best


@pytest.fixture(scope="module")
def popularity_world():
    w = simulate.make_world(n_train=20_000, n_eval=4_000, clusters=0, seed=11)
    return arms(w.train, *_split(w, 2_000))[0]


@pytest.fixture(scope="module")
def cluster_world():
    return simulate.make_world(n_train=40_000, n_eval=4_000, clusters=20, seed=12)


def test_popularity_world_no_arm_beats_popularity(popularity_world):
    pop = popularity_world["popularity"]
    for name, ap in popularity_world.items():
        if name != "popularity":
            p = metrics.paired(ap, pop, n_boot=10)
            assert p["delta"] < 3 * p["se"], name


def test_cluster_world(cluster_world):
    w = cluster_world
    val, test = _split(w, 2_000)
    res, best = arms(w.train, val, test)
    oracle = metrics.list_metrics(simulate.oracle_lists(w)[2_000:], test[1])[:, 0]
    for name, ap in res.items():
        p = metrics.paired(ap, oracle, n_boot=10)
        assert p["delta"] < 3 * p["se"], name
    p = metrics.paired(res["IS"], res["popularity"], n_boot=10)
    assert p["delta"] > 5 * p["se"]
    small = knn.item_scores(data.make_train(w.train[:5_000]), *test, [best])["ap"][:, 0]
    assert res["IS"].mean() > small.mean()


def test_hidden_half_never_reaches_a_list(cluster_world):
    w = cluster_world
    tr = data.make_train(w.train[:5_000])
    vis = w.vis[:300]
    hid_a = w.hid[:300]
    rng = np.random.default_rng(3)
    hid_b = simulate._csr([rng.choice(2000, 7, replace=False) for _ in range(300)], 2000)
    runs = []
    for hid in (hid_a, hid_b):
        r = [knn.item_scores(tr, vis, hid, [(0.15, 3)], mode=1)["lists"],
             knn.user_scores(tr, vis, hid, [(0.3, 5)], mode=1)["lists"],
             knn.popularity(tr, vis, hid)["lists"]]
        songs = tr.pop_order[:500]
        r.append(ease.ease_lists(ease.inverse(ease.gram(w.train[:5_000], songs), 50.0), songs, vis, tr.poprank))
        runs.append(r)
    for a, b in zip(*runs):
        np.testing.assert_array_equal(a, b)


def test_holdout_split_hides_ceil_half(cluster_world):
    w = cluster_world
    users = np.array([3, 10, 99, 5000])
    vis, hid = data.split_halves(w.train, users, np.random.default_rng(2013))
    for k, u in enumerate(users):
        full = set(w.train.indices[w.train.indptr[u] : w.train.indptr[u + 1]].tolist())
        v = set(vis.indices[vis.indptr[k] : vis.indptr[k + 1]].tolist())
        h = set(hid.indices[hid.indptr[k] : hid.indptr[k + 1]].tolist())
        assert not v & h and v | h == full and len(h) == -(-len(full) // 2)
    rest = data.drop_rows(w.train, users)
    assert rest.shape[0] == w.train.shape[0] - users.size
