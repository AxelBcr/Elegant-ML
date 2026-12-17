"""The numba kernels against brute-force ports of Aiolli's `PredSI`, `PredSIc` and `PredSU` (Python sets)."""

import math

import numpy as np
import pytest
import scipy.sparse as sp

from msd_item_knn_asymmetric import data, knn

N_SONGS = 80
K = 20


def _csr(rows, n=N_SONGS):
    ptr = np.cumsum([0] + [len(r) for r in rows])
    idx = np.concatenate([np.asarray(sorted(r), np.int32) for r in rows])
    return sp.csr_matrix((np.ones(idx.size, np.int32), idx, ptr), shape=(len(rows), n))


@pytest.fixture(scope="module")
def toy():
    rng = np.random.default_rng(0)
    pop = rng.dirichlet(np.ones(N_SONGS) * 0.3)
    train = [set(rng.choice(N_SONGS, rng.integers(1, 15), replace=False, p=pop).tolist()) for _ in range(300)]
    vis, hid = [], []
    for _ in range(40):
        h = rng.choice(N_SONGS, rng.integers(2, 16), replace=False, p=pop).tolist()
        k = -(-len(h) // 2)
        hid.append(set(h[:k]))
        vis.append(set(h[k:]))
    s2u = {}
    for v, songs in enumerate(train):
        for s in songs:
            s2u.setdefault(s, set()).add(v)
    return train, s2u, vis, hid, data.make_train(_csr(train))


def brute_si(s2u, user_songs, a, q):
    """`PredSI.Score`."""
    out = {}
    for s in s2u:
        out[s] = 0.0
        for j in user_songs:
            if j not in s2u:
                continue
            up = len(s2u[s] & s2u[j])
            if up > 0:
                out[s] += math.pow(up / (math.pow(len(s2u[s]), a) * math.pow(len(s2u[j]), 1 - a)), q)
    return out


def brute_su(u2s, user_songs, a, q):
    """`PredSU.Score`."""
    out = {}
    for songs in u2s:
        w = float(len(songs & user_songs))
        if w > 0:
            w = math.pow(w / (math.pow(len(user_songs), a) * math.pow(len(songs), 1 - a)), q)
        for s in songs:
            out[s] = out.get(s, 0.0) + w
    return out


def brute_rank(scores, vis, tr, K=K):
    pos = [s for s, v in scores.items() if v > 0 and s not in vis]
    pos.sort(key=lambda s: (-scores[s], tr.poprank[s]))
    lst = pos[:K]
    for s in tr.pop_order:
        if len(lst) >= K or tr.n[s] == 0:
            break
        if s not in vis and s not in lst:
            lst.append(s)
    return lst


def assert_same_ranking(got, want, scores):
    """Same score at every rank; same song wherever no other song is within float error of its score."""
    assert len(got) == len(want)
    sg = np.array([scores.get(s, 0.0) for s in got])
    sw = np.array([scores.get(s, 0.0) for s in want])
    np.testing.assert_allclose(sg, sw, rtol=1e-9, atol=1e-300)
    allv = np.array(list(scores.values()))
    for k in range(len(want)):
        if sw[k] > 0 and np.sum(np.abs(allv - sw[k]) <= 1e-9 * sw[k]) == 1:
            assert got[k] == want[k]
    fill = [k for k in range(len(want)) if sw[k] == 0]
    assert [got[k] for k in fill] == [want[k] for k in fill]


def test_exact_ties_break_by_popularity_then_index():
    rows = [{0, 1, 2}, {0, 1, 2}, {0, 3}, {4, 5}, {4, 5}, {4, 5}]
    tr = data.make_train(_csr(rows, 6))
    for K, want in ((1, [1]), (2, [1, 2]), (3, [1, 2, 3])):
        res = knn.item_scores(tr, _csr([{0}], 6), _csr([{3}], 6), [(0.5, 1)], K=K, mode=1)
        assert res["lists"][0, 0].tolist() == want


@pytest.mark.parametrize("a", [0.0, 0.15, 0.5, 1.0])
def test_item_based_equals_predsi(toy, a):
    train, s2u, vis, hid, tr = toy
    cfg = [(a, q) for q in (1, 3, 5)]
    res = knn.item_scores(tr, _csr(vis), _csr(hid), cfg, K=K, mode=1)
    for u in range(len(vis)):
        for g, (_, q) in enumerate(cfg):
            sc = brute_si(s2u, vis[u], a, q)
            want = brute_rank(sc, vis[u], tr)
            got = [int(s) for s in res["lists"][u, g, : len(want)]]
            assert_same_ranking(got, want, sc)


@pytest.mark.parametrize("a", [0.0, 0.3, 0.5, 1.0])
def test_user_based_equals_predsu(toy, a):
    train, s2u, vis, hid, tr = toy
    cfg = [(a, q) for q in (1, 3, 5)]
    res = knn.user_scores(tr, _csr(vis), _csr(hid), cfg, K=K, mode=1)
    for u in range(len(vis)):
        for g, (_, q) in enumerate(cfg):
            sc = brute_su(train, vis[u], a, q)
            want = brute_rank(sc, vis[u], tr)
            got = [int(s) for s in res["lists"][u, g, : len(want)]]
            assert_same_ranking(got, want, sc)


def test_similarity_closed_forms(toy):
    """With one played song j and q = 1 the score of i is w_ij: the set formula, the cosine at 1/2, c/n_j at 0."""
    train, s2u, vis, hid, tr = toy
    j = int(tr.pop_order[3])
    others = [s for s in range(N_SONGS) if s != j and tr.n[s] > 0]
    for a in (0.0, 0.5, 0.15):
        res = knn.item_scores(tr, _csr([{j}]), _csr([set(others)]), [(a, 1)], mode=2)
        for p, i in enumerate(others):
            c = len(s2u[i] & s2u[j])
            want = c / (len(s2u[i]) ** a * len(s2u[j]) ** (1 - a))
            assert res["hscore"][p] == pytest.approx(want, rel=1e-12, abs=1e-15)
            if a == 0.5:
                assert want == pytest.approx(c / math.sqrt(len(s2u[i]) * len(s2u[j])), abs=1e-15)
            if a == 0.0:
                assert want == pytest.approx(c / len(s2u[j]), abs=1e-15)


def test_leave_own_user_out_equals_deleting_the_user(toy):
    train, s2u, vis, hid, tr = toy
    users = [v for v in range(len(train)) if len(train[v]) >= 4][:20]
    qv, qh = [], []
    for v in users:
        songs = sorted(train[v])
        qh.append(set(songs[: len(songs) // 2]))
        qv.append(set(songs[len(songs) // 2 :]))
    res = knn.item_scores(tr, _csr(qv), _csr(qh), [(0.15, 3)], mode=2, skip=np.array(users))
    hcsr = _csr(qh)
    for k, v in enumerate(users):
        s2u_minus = {s: us - {v} for s, us in s2u.items() if us - {v}}
        sc = brute_si(s2u_minus, qv[k], 0.15, 3)
        got = res["hscore"][hcsr.indptr[k] : hcsr.indptr[k + 1]]
        for p, i in enumerate(hcsr.indices[hcsr.indptr[k] : hcsr.indptr[k + 1]]):
            assert got[p] == pytest.approx(sc.get(int(i), 0.0) / len(qv[k]), rel=1e-9, abs=1e-15)


def test_calibrated_equals_predsic(toy):
    train, s2u, vis, hid, tr = toy
    rng = np.random.default_rng(5)
    h = rng.uniform(0.0, 0.3, N_SONGS)
    h[rng.choice(N_SONGS, 10, replace=False)] = np.nan
    res = knn.item_scores(tr, _csr(vis), _csr(hid), [(0.15, 3)], K=K, mode=3, h_cal=h)
    for u in range(len(vis)):
        raw = brute_si(s2u, vis[u], 0.15, 3)
        sc = {}
        for s, r in raw.items():
            r /= len(vis[u])
            sc[s] = 0.0 if np.isnan(h[s]) else knn.calibrate(r, h[s], 0.5)
        want = brute_rank(sc, vis[u], tr)
        assert_same_ranking([int(s) for s in res["lists"][u, 0, : len(want)]], want, sc)


def test_u2_example_rare_song_points_to_the_hit():
    """Listeners of rare song r all played hit p; for a user who played only r, p ranks first at alpha = 0 for
    every q, and its weight (n_r / n_p)^alpha shrinks as alpha grows."""
    r, p = 0, 1
    rows = [{r, p, 2 + k} for k in range(3)] + [{p, 5 + (k % 20)} for k in range(47)] + [{6, 7}, {8, 9}]
    tr = data.make_train(_csr(rows, 30))
    n_r, n_p = tr.n[r], tr.n[p]
    for q in (1, 2, 3, 5):
        res = knn.item_scores(tr, _csr([{r}], 30), _csr([{p}], 30), [(0.0, q)], K=10, mode=1)
        assert res["lists"][0, 0, 0] == p
    w = [knn.item_scores(tr, _csr([{r}], 30), _csr([{p}], 30), [(a, 1)], mode=2)["hscore"][0] for a in (0, .5, 1)]
    np.testing.assert_allclose(w, [(n_r / n_p) ** a for a in (0, 0.5, 1)], rtol=1e-12)
    assert w[0] > w[1] > w[2]


def test_ablation_kernels_reduce_to_the_item_based_score(toy):
    """A3 with k above the catalogue and the linear blend at p = 1 equal the item-based ranker at q = 1."""
    train, s2u, vis, hid, tr = toy
    V, H = _csr(vis), _csr(hid)
    ref = knn.item_scores(tr, V, H, [(0.5, 1), (0.2, 1)])["ap"]
    nb = knn.neighbour_scores(tr, V, H, [0.5, 0.2], [N_SONGS])
    np.testing.assert_allclose(nb, ref, atol=1e-12)
    lin = knn.linear_blend(tr, V, H, 0.2, 1, 0.3, 5, 1.0)
    np.testing.assert_allclose(lin, ref[:, 1], atol=1e-12)
