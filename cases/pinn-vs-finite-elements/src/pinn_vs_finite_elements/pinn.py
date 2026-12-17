"""Physics-informed networks: tanh MLPs whose input derivatives are propagated exactly in one forward pass (Taylor
mode), input features, output transforms that hold boundary or initial conditions exactly, and the losses."""

import math
from dataclasses import asdict, dataclass

import numpy as np
import torch

from . import problems as pb


@dataclass(frozen=True)
class Config:
    problem: str  # p1d, p2d, ac, p3d, ac_eps (A8), toy (tests: u'' = -pi^2 sin(pi x), u(0) = u(1) = 0)
    arm: str = "P2"  # P2 (strong recipe) or P0 (the source's vanilla recipe)
    widths: tuple = (30, 30, 30)
    lr0: float = 5e-3
    n_adam: int = 5000
    qn: str = "bfgs"  # bfgs, lbfgs, ssbroyden, adam (Adam until the cap), none
    sqrt_loss: bool = False
    resample2: bool = True
    inputs: str = "x"  # p1d: x | fourier; p2d: a | fourier | exact; ac: periodic | raw; p3d: x
    sigma: float = 1.0
    K_f: int = 8
    w_N: float = 1.0
    N_f: int = 1024
    ic: str = "soft100"  # ac: soft100 | soft1000 | hard
    hard: bool = True  # False puts every boundary and initial condition in the loss (A4)
    dtype: str = "float64"
    cap: float = 120.0
    eps: float = pb.EPS
    resample_adam: int = 500  # Adam steps between collocation samples; 0 = one sample per run (P0), 1 = every step

    def asdict(self):
        return asdict(self)


DIM = {"p1d": 1, "toy": 1, "p2d": 2, "ac": 2, "ac_eps": 2, "p3d": 3}


def is_ac(problem):
    return problem in ("ac", "ac_eps")


def directions(problem):
    """(number of first-derivative directions, directions with a second derivative)."""
    if is_ac(problem):  # coordinates (tau or t, x): the residual needs u_tau and u_xx
        return 2, [1]
    return DIM[problem], list(range(DIM[problem]))


def _jet(value, firsts, seconds):
    return np.concatenate([value[None], np.stack(firsts), np.stack(seconds)]) if firsts else value[None]


def feature_jet(cfg: Config, c: np.ndarray, B: np.ndarray | None, deriv=True) -> np.ndarray:
    n, dim = c.shape
    D, sec = directions(cfg.problem)
    kind = cfg.inputs
    if kind in ("x", "a", "raw") or cfg.arm == "P0":
        val = c
        firsts = [np.broadcast_to(np.eye(dim)[d], (n, dim)) for d in range(D)]
        seconds = [np.zeros((n, dim)) for _ in sec]
    elif kind == "fourier":
        z = 2 * np.pi * c @ B.T
        cz, sz = np.cos(z), np.sin(z)
        val = np.concatenate([cz, sz], 1)
        w = [2 * np.pi * B[:, d] for d in range(D)]
        firsts = [np.concatenate([-sz * w[d], cz * w[d]], 1) for d in range(D)]
        seconds = [np.concatenate([-cz * w[d] ** 2, -sz * w[d] ** 2], 1) for d in sec]
    elif kind == "exact":  # P-2D (c): cos(k pi x), k = 0..K_f, and sin((2l+1) pi y / 2), l = 0..K_f
        kx = np.pi * np.arange(cfg.K_f + 1)
        ky = np.pi * (2 * np.arange(cfg.K_f + 1) + 1) / 2
        x, y = c[:, :1], c[:, 1:]
        zx, zy = np.zeros((n, len(kx))), np.zeros((n, len(ky)))
        val = np.concatenate([np.cos(kx * x), np.sin(ky * y)], 1)
        firsts = [np.concatenate([-kx * np.sin(kx * x), zy], 1), np.concatenate([zx, ky * np.cos(ky * y)], 1)]
        seconds = [np.concatenate([-kx**2 * np.cos(kx * x), zy], 1), np.concatenate([zx, -ky**2 * np.sin(ky * y)], 1)]
    elif kind == "periodic":  # AC: tau, cos(2 pi k x), sin(2 pi k x), k = 1..K_f
        k = 2 * np.pi * np.arange(1, cfg.K_f + 1)
        t, x = c[:, :1], c[:, 1:]
        ck, sk = np.cos(k * x), np.sin(k * x)
        zk = np.zeros((n, len(k)))
        val = np.concatenate([t, ck, sk], 1)
        firsts = [np.concatenate([np.ones((n, 1)), zk, zk], 1), np.concatenate([np.zeros((n, 1)), -k * sk, k * ck], 1)]
        seconds = [np.concatenate([np.zeros((n, 1)), -(k**2) * ck, -(k**2) * sk], 1)]
    else:
        raise ValueError(kind)
    return _jet(val, firsts, seconds) if deriv else val[None]


def output_jet(cfg: Config, c: np.ndarray, deriv=True):
    """u = A + B * N_theta; returns the jets of A and B (S, n), or None for A = 0, B = 1 (no hard condition)."""
    p, n = cfg.problem, c.shape[0]
    D, sec = directions(p)
    z, o = np.zeros(n), np.ones(n)
    if cfg.arm == "P0" or (cfg.ic != "hard" if is_ac(p) else not cfg.hard):
        return None
    if p in ("p1d", "toy"):
        x = c[:, 0]
        A = (x * pb.E1, [o * pb.E1], [z]) if p == "p1d" else (z, [z], [z])
        Bj = (x * (1 - x), [1 - 2 * x], [-2 * o])
    elif p == "p2d":
        y = c[:, 1]
        A = (z, [z, z], [z, z])
        if cfg.inputs == "exact":
            s, co = np.sin(np.pi * y / 2), np.cos(np.pi * y / 2)
            Bj = (s, [z, np.pi / 2 * co], [z, -(np.pi / 2) ** 2 * s])
        else:
            Bj = (y, [z, o], [z, z])
    elif p == "p3d":
        q = c * (1 - c)
        A = (z, [z] * 3, [z] * 3)
        Bj = (q.prod(1), [(1 - 2 * c[:, d]) * np.delete(q, d, 1).prod(1) for d in range(3)],
              [-2 * np.delete(q, d, 1).prod(1) for d in range(3)])
    elif is_ac(p):  # hard initial condition: u = u0(x) + tau * N
        x = c[:, 1]
        A = (pb.u0_ac(x), [z, pb.du0_ac(x)], [pb.d2u0_ac(x)])
        Bj = (c[:, 0], [o, z], [z])
    else:
        raise ValueError(p)
    if not deriv:
        return A[0][None], Bj[0][None]
    return _jet(A[0], A[1][:D], A[2][: len(sec)]), _jet(Bj[0], Bj[1][:D], Bj[2][: len(sec)])


def layer_sizes(cfg: Config, n_features: int):
    return [n_features, *cfg.widths, 1]


def n_params(sizes):
    return sum(a * b + b for a, b in zip(sizes[:-1], sizes[1:]))


def init_params(cfg: Config, sizes, gen: torch.Generator, dtype):
    """P2: Glorot uniform weights (Keras); P0: Flax's LeCun truncated normal (Glorot uniform last layer for AC)."""
    parts = []
    for i, (fi, fo) in enumerate(zip(sizes[:-1], sizes[1:])):
        W = torch.empty(fo, fi, dtype=torch.float64)
        last = i == len(sizes) - 2
        if cfg.arm == "P0" and not (last and is_ac(cfg.problem)):
            std = math.sqrt(1.0 / fi) / 0.87962566103423978
            torch.nn.init.trunc_normal_(W, std=std, a=-2 * std, b=2 * std, generator=gen)
        else:
            a = math.sqrt(6.0 / (fi + fo))
            W.uniform_(-a, a, generator=gen)
        parts += [W.reshape(-1), torch.zeros(fo, dtype=torch.float64)]
    return torch.cat(parts).to(dtype)


def mlp_jet(theta, sizes, J, D, sec):
    """Forward pass carrying value, D first derivatives and the pure second derivatives in `sec`: J is (S, n, m)."""
    sec_idx = slice(1 + sec[0], 2 + sec[-1]) if sec else slice(0, 0)  # sec is contiguous; a slice keeps backward cheap
    off = 0
    nl = len(sizes) - 1
    for li in range(nl):
        fi, fo = sizes[li], sizes[li + 1]
        W = theta[off: off + fi * fo].view(fo, fi)
        off += fi * fo
        b = theta[off: off + fo]
        off += fo
        Z = J @ W.T
        Z0 = Z[0] + b
        if li == nl - 1:
            return torch.cat([Z0[None], Z[1:]])[..., 0]
        T0 = torch.tanh(Z0)
        s = 1 - T0 * T0
        parts = [T0[None]]
        if D:
            parts.append(s * Z[1: 1 + D])
        if sec:
            parts.append(s * (Z[1 + D:] - 2 * T0 * Z[sec_idx] ** 2))
        J = torch.cat(parts)
    raise AssertionError


def combine(A, B, Nj, D, sec):
    if A is None:
        return Nj
    sec_idx = slice(1 + sec[0], 2 + sec[-1]) if sec else slice(0, 0)  # sec is contiguous; a slice keeps backward cheap
    parts = [(A[0] + B[0] * Nj[0])[None]]
    if D:
        parts.append(A[1: 1 + D] + B[1: 1 + D] * Nj[0] + B[0] * Nj[1: 1 + D])
    if sec:
        parts.append(A[1 + D:] + B[1 + D:] * Nj[0] + 2 * B[sec_idx] * Nj[sec_idx] + B[0] * Nj[1 + D:])
    return torch.cat(parts)


class Setup:
    """Holds the run's fixed randomness (Fourier matrix), samples collocation points and computes the loss."""

    def __init__(self, cfg: Config, rng: np.random.Generator):
        self.cfg, self.rng = cfg, rng
        self.dtype = torch.float32 if cfg.dtype == "float32" else torch.float64
        self.D, self.sec = directions(cfg.problem)
        dim = DIM[cfg.problem]
        self.B = None
        if cfg.inputs == "fourier" and cfg.arm == "P2":
            self.B = rng.normal(0.0, cfg.sigma, size=(16 if dim == 1 else 32, dim))
        nf = feature_jet(cfg, np.full((1, dim), 0.5), self.B).shape[-1]
        self.sizes = layer_sizes(cfg, nf)
        self.T = pb.T_END if is_ac(cfg.problem) else 1.0
        self.phase = "main"  # AC P0 trains on the initial-condition loss alone in its first phase

    def _lhs(self, n, d):
        return pb.lhs(n, d, self.rng)

    def sample(self, n_res=None, n_bnd=None, n_ic=None):
        cfg, p = self.cfg, self.cfg.problem
        groups = {}
        if p in ("p1d", "toy"):
            groups["res"] = self._lhs(n_res or cfg.N_f, 1)
            if cfg.arm == "P0" or not cfg.hard:
                groups["b0"], groups["b1"] = np.zeros((1, 1)), np.ones((1, 1))
        elif p == "p2d":
            groups["res"] = self._lhs(n_res or cfg.N_f, 2)
            if cfg.arm == "P0":
                g = self._lhs(n_bnd or 250, 2)
                groups["dir"] = np.c_[g[:, 0], 0 * g[:, 0]]
                groups["nx0"], groups["nx1"] = np.c_[0 * g[:, 1], g[:, 1]], np.c_[1 + 0 * g[:, 1], g[:, 1]]
                groups["ny1"] = np.c_[g[:, 0], 1 + 0 * g[:, 0]]
            else:
                if cfg.inputs != "exact" or not cfg.hard:
                    e = [self._lhs(200, 1)[:, 0] for _ in range(3)]
                    groups["nx0"], groups["nx1"] = np.c_[0 * e[0], e[0]], np.c_[1 + 0 * e[1], e[1]]
                    groups["ny1"] = np.c_[e[2], 1 + 0 * e[2]]
                if not cfg.hard:
                    e = self._lhs(200, 1)[:, 0]
                    groups["dir"] = np.c_[e, 0 * e]
        elif p == "p3d":
            groups["res"] = self._lhs(n_res or cfg.N_f, 3)
        elif is_ac(p):
            if cfg.arm == "P0":
                r = self._lhs(n_res or 20000, 2)
                groups["res"] = np.c_[r[:, 0] * pb.T_END, r[:, 1]]
                t = self._lhs(n_bnd or 250, 1)[:, 0] * pb.T_END
                groups["per0"], groups["per1"] = np.c_[t, 0 * t], np.c_[t, 1 + 0 * t]
                x = self._lhs(n_ic or 500, 1)[:, 0]
                groups["ic"] = np.c_[0 * x, x]
            else:
                groups["res"] = self._lhs(n_res or cfg.N_f, 2)
                if cfg.ic != "hard":
                    x = self._lhs(512, 1)[:, 0]
                    groups["ic"] = np.c_[0 * x, x]
                if cfg.inputs == "raw":
                    t = self._lhs(200, 1)[:, 0]
                    groups["per0"], groups["per1"] = np.c_[t, 0 * t], np.c_[t, 1 + 0 * t]
        else:
            raise ValueError(p)
        names = list(groups)
        c = np.concatenate([groups[k] for k in names])
        cuts = np.cumsum([0] + [len(groups[k]) for k in names])
        batch = {"slices": {k: slice(cuts[i], cuts[i + 1]) for i, k in enumerate(names)}, "c": c}
        batch["F"] = torch.as_tensor(feature_jet(cfg, c, self.B), dtype=self.dtype)
        AB = output_jet(cfg, c)
        batch["A"], batch["B"] = (None, None) if AB is None else (torch.as_tensor(AB[0], dtype=self.dtype),
                                                                   torch.as_tensor(AB[1], dtype=self.dtype))
        res = groups["res"]
        if p == "p1d":
            f = pb.f_1d(res[:, 0])
        elif p == "toy":
            f = -np.pi**2 * np.sin(np.pi * res[:, 0])
        elif p == "p2d":
            f = pb.f_2d(res[:, 0], res[:, 1])
        elif p == "p3d":
            f = -3 * np.pi**2 * np.prod(np.sin(np.pi * res), 1)
        else:
            f = None
        if f is not None:
            batch["f"] = torch.as_tensor(f, dtype=self.dtype)
        if "ic" in groups:
            batch["u0"] = torch.as_tensor(pb.u0_ac(groups["ic"][:, 1]), dtype=self.dtype)
        return batch

    def u_jet(self, theta, batch):
        Nj = mlp_jet(theta, self.sizes, batch["F"], self.D, self.sec)
        return combine(batch["A"], batch["B"], Nj, self.D, self.sec)

    def loss(self, theta, batch):
        cfg, p, D = self.cfg, self.cfg.problem, self.D
        u = self.u_jet(theta, batch)
        S = batch["slices"]
        r = S["res"]
        mean2 = lambda v: torch.mean(v * v)  # noqa: E731
        if p in ("p1d", "toy"):
            L = mean2(u[1 + D, r] - batch["f"])
            if "b0" in S:
                L = L + mean2(u[0, S["b0"]]) + mean2(u[0, S["b1"]] - (pb.E1 if p == "p1d" else 0.0))
        elif p in ("p2d", "p3d"):
            L = mean2(u[1 + D:, r].sum(0) - batch["f"])
            if cfg.arm == "P0":
                L = L + mean2(u[0, S["dir"]]) + mean2(u[1, S["nx0"]]) + mean2(u[1, S["nx1"]]) + mean2(u[2, S["ny1"]])
            elif "nx0" in S:
                neu = torch.cat([u[1, S["nx0"]], u[1, S["nx1"]], u[2, S["ny1"]]])
                bnd = mean2(neu) + (mean2(u[0, S["dir"]]) if "dir" in S else 0.0)
                L = L + cfg.w_N * bnd
        else:
            eps, T = cfg.eps, self.T
            uu = u[0, r]
            g = uu * (1 - uu) * (1 - 2 * uu)
            if cfg.arm == "P0":  # unscaled time t, the source's loss
                res = u[1, r] - eps * u[3, r] + (2 / eps) * g
                ic = mean2(u[0, S["ic"]] - batch["u0"])
                if self.phase == "ini":
                    return ic
                return mean2(res) + 1000 * ic + mean2(u[0, S["per0"]] - u[0, S["per1"]])
            res = u[1, r] - eps * T * u[3, r] + (2 * T / eps) * g
            L = mean2(res)
            if "ic" in S:
                L = L + (100.0 if cfg.ic in ("soft100", "hard") else 1000.0) * mean2(u[0, S["ic"]] - batch["u0"])
            if "per0" in S:
                L = L + mean2(u[0, S["per0"]] - u[0, S["per1"]]) + mean2(u[2, S["per0"]] - u[2, S["per1"]])
        return L


    def eval_coords(self):
        p = self.cfg.problem
        if is_ac(p):
            t = pb.AC_T / (self.T if self.cfg.arm == "P2" else 1.0)
            tt, xx = np.meshgrid(t, pb.AC_X, indexing="ij")
            return np.c_[tt.ravel(), xx.ravel()]
        if p == "toy":
            return np.linspace(0, 1, 201)[:, None]
        X = pb.eval_points(p)
        return X[:, None] if X.ndim == 1 else X

    def prepare_eval(self, c):
        F = torch.as_tensor(feature_jet(self.cfg, c, self.B, deriv=False), dtype=self.dtype)
        AB = output_jet(self.cfg, c, deriv=False)
        AB = None if AB is None else tuple(torch.as_tensor(a, dtype=self.dtype) for a in AB)
        return F, AB

    @torch.no_grad()
    def predict(self, theta, prepared, chunk=200_000):
        F, AB = prepared
        out = []
        for i in range(0, F.shape[1], chunk):
            Nj = mlp_jet(theta, self.sizes, F[:, i: i + chunk], 0, [])
            out.append(Nj[0] if AB is None else AB[0][0, i: i + chunk] + AB[1][0, i: i + chunk] * Nj[0])
        return torch.cat(out).double().numpy()

    def error(self, values):
        """The judged error; for AC also the error against the source's FEM reference (A9) when data/ has it."""
        p = self.cfg.problem
        if p == "toy":
            x = np.linspace(0, 1, 201)
            return pb.rel_l2(values, np.sin(np.pi * x)), None
        if is_ac(p):
            v = values.reshape(len(pb.AC_T), len(pb.AC_X))
            src = pb.source_ac_reference() if p == "ac" else None
            return pb.ac_error(v, pb.ac_reference(self.cfg.eps)), (None if src is None else pb.ac_error(v, src))
        return pb.error(p, values), None
