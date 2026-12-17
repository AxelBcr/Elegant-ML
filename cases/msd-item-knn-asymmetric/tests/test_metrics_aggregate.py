import numpy as np
import scipy.sparse as sp

from msd_item_knn_asymmetric import aggregate, knn, metrics


def _hid(rows, n_songs):
    ptr = np.cumsum([0] + [len(r) for r in rows])
    idx = np.concatenate([np.asarray(r, np.int32) for r in rows])
    return sp.csr_matrix((np.ones(idx.size, np.int32), idx, ptr), shape=(len(rows), n_songs))


def test_ap_worked_example_and_edges():
    a, x, b = 0, 1, 2
    out = metrics.list_metrics(np.array([[a, x, b]], np.int32), _hid([[a, b]], 3))
    assert np.isclose(out[0, 0], (1 / 1 + 2 / 3) / 2)
    assert metrics.list_metrics(np.array([[x]], np.int32), _hid([[a, b]], 3))[0, 0] == 0.0
    hidden = np.arange(600)
    full = metrics.list_metrics(np.arange(500, dtype=np.int32)[None, :], _hid([hidden], 700))
    assert full[0, 0] == 1.0  # normalised by min(tau, |H|) = 500


def test_ap_matches_aiolli_port():
    rng = np.random.default_rng(1)
    n_songs, nq = 3000, 200
    lists = np.stack([rng.permutation(n_songs)[:500] for _ in range(nq)]).astype(np.int32)
    hidden = [rng.choice(n_songs, rng.integers(1, 800), replace=False) for _ in range(nq)]
    hidden[0] = lists[0, :50]  # a user with many hits
    got = metrics.list_metrics(lists, _hid(hidden, n_songs))[:, 0]
    want = [metrics.ap(list(lists[u]), set(hidden[u].tolist())) for u in range(nq)]
    np.testing.assert_allclose(got, want, rtol=0, atol=1e-12)
    mark = np.zeros(n_songs, np.uint8)
    for u in range(5):
        mark[:] = 0
        mark[hidden[u]] = 1
        assert abs(knn.ap_list(lists[u], 500, mark, len(hidden[u]), 500) - want[u]) < 1e-12


def test_stochastic_aggregation():
    rng = np.random.default_rng(2)
    n_songs, nq = 5000, 2000
    l1 = np.stack([rng.permutation(2500)[:1000] for _ in range(nq)]).astype(np.int32)
    l2 = (np.stack([rng.permutation(2500)[:1000] for _ in range(nq)]) + 2500).astype(np.int32)
    users = np.arange(nq)
    dr = aggregate.draws(users, seed=7)
    only1 = aggregate.stochastic(l1, l2, dr, 1.0, n_songs)
    np.testing.assert_array_equal(only1, l1[:, :500])
    mix = aggregate.stochastic(l1, l2, dr, 0.8, n_songs)
    assert mix.shape == (nq, 500)
    assert all(np.unique(r).size == 500 for r in mix)
    share = (mix < 2500).mean()
    assert abs(share - 0.8) < 0.02
    again = aggregate.stochastic(l1, l2, aggregate.draws(users, seed=7), 0.8, n_songs)
    np.testing.assert_array_equal(mix, again)
    other = aggregate.stochastic(l1, l2, aggregate.draws(users, seed=8), 0.8, n_songs)
    assert (other != mix).any()


def test_stochastic_skips_songs_on_both_lists():
    rng = np.random.default_rng(3)
    nq = 300
    l1 = np.stack([rng.permutation(1500)[:1000] for _ in range(nq)]).astype(np.int32)
    l2 = np.stack([rng.permutation(1500)[:1000] for _ in range(nq)]).astype(np.int32)
    out = aggregate.stochastic(l1, l2, aggregate.draws(np.arange(nq), seed=1), 0.5, 1500)
    assert all(np.unique(r).size == 500 for r in out)


def test_borda_puts_shared_top_songs_first():
    l1 = np.array([[5, 6, 7, 8]], np.int32)
    l2 = np.array([[5, 9, 6, 10]], np.int32)
    poprank = np.arange(11)
    out = aggregate.borda(l1, l2, 0.5, poprank, 11, K=3)
    assert out[0, 0] == 5 and out[0, 1] == 6
