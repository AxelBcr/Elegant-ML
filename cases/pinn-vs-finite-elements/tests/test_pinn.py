import time

import numpy as np
import pytest
import torch

from pinn_vs_finite_elements import optim, pinn, problems as pb, train

torch.set_num_threads(1)


def test_autograd_laplacian_matches_analytic():
    xy = torch.rand(50, 2, dtype=torch.float64, requires_grad=True)
    u = torch.sin(xy[:, 0]) * torch.cos(2 * xy[:, 1])
    (g,) = torch.autograd.grad(u.sum(), xy, create_graph=True)
    lap = sum(torch.autograd.grad(g[:, d].sum(), xy, retain_graph=True)[0][:, d] for d in range(2))
    exact = -5 * torch.sin(xy[:, 0]) * torch.cos(2 * xy[:, 1])
    assert (lap - exact).abs().max() < 1e-12


CASES = [pinn.Config("p1d", inputs="fourier", widths=(7, 6)), pinn.Config("p2d", inputs="fourier", widths=(7, 6)),
         pinn.Config("p2d", inputs="exact", K_f=3, widths=(7, 6)), pinn.Config("ac", inputs="periodic", K_f=3,
                                                                              ic="hard", widths=(7, 6)),
         pinn.Config("p3d", widths=(7, 6))]


@pytest.mark.parametrize("cfg", CASES, ids=lambda c: f"{c.problem}-{c.inputs}")
def test_taylor_mode_jets_match_autograd(cfg):
    """u, its first derivatives and the needed second derivatives, against double backward, in float64."""
    s = pinn.Setup(cfg, np.random.default_rng(0))
    theta = pinn.init_params(cfg, s.sizes, torch.Generator().manual_seed(0), torch.float64)
    c = np.random.default_rng(1).random((40, pinn.DIM[cfg.problem]))
    F = torch.as_tensor(pinn.feature_jet(cfg, c, s.B))
    AB = pinn.output_jet(cfg, c)
    A, B = (None, None) if AB is None else map(torch.as_tensor, AB)
    jet = pinn.combine(A, B, pinn.mlp_jet(theta, s.sizes, F, s.D, s.sec), s.D, s.sec)

    ct = torch.tensor(c, requires_grad=True)

    def features_torch(ct):
        if cfg.inputs == "fourier":
            z = 2 * np.pi * ct @ torch.as_tensor(s.B).T
            return torch.cat([torch.cos(z), torch.sin(z)], 1)
        if cfg.inputs == "exact":
            kx = np.pi * torch.arange(cfg.K_f + 1, dtype=torch.float64)
            ky = np.pi * (2 * torch.arange(cfg.K_f + 1, dtype=torch.float64) + 1) / 2
            return torch.cat([torch.cos(kx * ct[:, :1]), torch.sin(ky * ct[:, 1:])], 1)
        if cfg.inputs == "periodic":
            k = 2 * np.pi * torch.arange(1, cfg.K_f + 1, dtype=torch.float64)
            return torch.cat([ct[:, :1], torch.cos(k * ct[:, 1:]), torch.sin(k * ct[:, 1:])], 1)
        return ct

    def u_torch(ct):
        N = pinn.mlp_jet(theta, s.sizes, features_torch(ct)[None], 0, [])[0]
        if cfg.problem == "p1d":
            x = ct[:, 0]
            return x * pb.E1 + x * (1 - x) * N
        if cfg.problem == "p2d":
            y = ct[:, 1]
            return (torch.sin(np.pi * y / 2) if cfg.inputs == "exact" else y) * N
        if cfg.problem == "p3d":
            return torch.prod(ct * (1 - ct), 1) * N
        x = ct[:, 1]
        u0 = 0.5 + 0.25 * torch.sin(2 * np.pi * x) + 0.25 * torch.sin(16 * np.pi * x)
        return u0 + ct[:, 0] * N

    u = u_torch(ct)
    (g,) = torch.autograd.grad(u.sum(), ct, create_graph=True)
    assert (jet[0] - u).abs().max() < 1e-12
    for d in range(s.D):
        assert (jet[1 + d] - g[:, d]).abs().max() < 1e-12
    for j, d in enumerate(s.sec):
        (gg,) = torch.autograd.grad(g[:, d].sum(), ct, retain_graph=True)
        assert (jet[1 + s.D + j] - gg[:, d]).abs().max() < 1e-10 * (1 + gg[:, d].abs().max())


def jet_at(cfg, c, seed=0):
    s = pinn.Setup(cfg, np.random.default_rng(seed))
    theta = pinn.init_params(cfg, s.sizes, torch.Generator().manual_seed(seed), torch.float64)
    F = torch.as_tensor(pinn.feature_jet(cfg, c, s.B))
    A, B = map(torch.as_tensor, pinn.output_jet(cfg, c))
    return pinn.combine(A, B, pinn.mlp_jet(theta, s.sizes, F, s.D, s.sec), s.D, s.sec)


def test_hard_constraints_hold():
    u = jet_at(pinn.Config("p1d", inputs="fourier"), np.array([[0.0], [1.0]]))
    assert abs(u[0, 0]) < 1e-14 and abs(u[0, 1] - pb.E1) < 1e-14
    t = np.linspace(0, 1, 9)
    cfg = pinn.Config("p2d", inputs="exact")
    assert jet_at(cfg, np.c_[t, 0 * t])[0].abs().max() < 1e-14  # u(x, 0) = 0
    assert jet_at(cfg, np.c_[0 * t, t])[1].abs().max() < 1e-14  # u_x(0, y) = 0
    assert jet_at(cfg, np.c_[1 + 0 * t, t])[1].abs().max() < 1e-13  # u_x(1, y) = 0
    assert jet_at(cfg, np.c_[t, 1 + 0 * t])[2].abs().max() < 1e-13  # u_y(x, 1) = 0
    cfg = pinn.Config("ac", inputs="periodic", ic="hard")
    a, b = jet_at(cfg, np.c_[t, 0 * t]), jet_at(cfg, np.c_[t, 1 + 0 * t])
    assert (a[0] - b[0]).abs().max() < 1e-13 and (a[2] - b[2]).abs().max() < 1e-11  # periodic in x
    assert (jet_at(cfg, np.c_[0 * t, t])[0] - torch.as_tensor(pb.u0_ac(t))).abs().max() < 1e-14  # u(0, x) = u0


def test_latin_hypercube_one_point_per_stratum():
    pts = pb.lhs(64, 2, 0)
    for d in range(2):
        assert sorted(np.floor(pts[:, d] * 64).astype(int)) == list(range(64))


def test_in_place_bfgs_update_equals_scipys():
    rng = np.random.default_rng(0)
    n = 50
    Q = rng.normal(size=(n, n))
    A = Q @ Q.T / n + np.eye(n)  # random quadratic 0.5 x^T A x
    H = optim.new_inverse_hessian(n)
    ref = np.eye(n)
    ptr = H.__array_interface__["data"][0]
    for _ in range(20):
        s = rng.normal(size=n)
        y = A @ s
        optim.bfgs_update(H, s, y)
        rho = 1 / (y @ s)
        A1, A2 = np.eye(n) - rho * np.outer(s, y), np.eye(n) - rho * np.outer(y, s)
        ref = A1 @ ref @ A2 + rho * np.outer(s, s)  # scipy.optimize BFGS's update
    assert H.__array_interface__["data"][0] == ptr
    assert np.abs(H - ref).max() < 1e-12 * np.abs(ref).max()


def test_small_strong_pinn_reaches_1e_4():
    cfg = pinn.Config("toy", widths=(20, 20), n_adam=1000, qn="bfgs", N_f=256, cap=20.0)
    t0 = time.perf_counter()
    info = train.run(cfg, 0, measure_eval=False)
    assert time.perf_counter() - t0 < 25
    assert info["states"][-1]["e"] < 1e-4
