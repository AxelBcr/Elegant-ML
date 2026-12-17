import numpy as np
import torch

from ncf_vs_dot_product import synth


def test_generator_moments():
    for d in (16, 64):
        data = synth.generate(d, 1000, np.random.default_rng(d))
        p, q, y = data["fresh"]
        y = y.astype(np.float64)
        n = len(y)
        sq = (y - y.mean()) ** 2
        assert abs(sq.mean() - 1.13 ** 2) <= 3 * sq.std() / np.sqrt(n)
        res2 = (y - np.einsum("ij,ij->i", p, q, dtype=np.float64)) ** 2
        rmse = np.sqrt(res2.mean())
        assert abs(rmse - 0.85) <= 3 * res2.std() / np.sqrt(n) / (2 * rmse)
        P, Q = data["P"], data["Q"]
        known = {r.tobytes() for r in np.r_[P, Q]}
        assert not any(r.tobytes() in known for r in np.r_[p, q])
        u, i, _ = data["train"]
        pairs = np.r_[u * 1000 + i, data["test"][0] * 1000 + data["test"][1]]
        assert len(np.unique(pairs)) == len(pairs) == 100 * 1000


def test_bilinear_recovers_the_identity():
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    data = synth.generate(8, 2000, rng)
    model = synth.fit(synth.Bilinear(8), data, rng)
    W = model.W.detach().double().numpy()
    assert np.linalg.norm(W - np.eye(8)) / np.linalg.norm(np.eye(8)) < 0.05


def test_mlp_learns_a_two_dimensional_dot_product():
    out = synth.run_cell(2, 2000, 4, np.random.SeedSequence([2026, 7, 2, 2000, 4, 0]), epochs=16)
    assert out["fresh"] < 0.03, out
