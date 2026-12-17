"""Every arm as a policy in the environment, run for one supply seed over the test period (one worker job).

Scenario arms draw on common random numbers: for day t, the normals Z (S, J, H + L, 3) come from one generator seeded
by t, shared by every arm and seed; demand uses Z[..., 0], yield Z[..., 1], and B3's inventory Z[..., 2].  The first
S' rows coincide for every S, so ablation 7 compares nested samples.
"""

import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import special, stats

from .baselines import BS_SAFETY_WIDE, BS_SLOPE_WIDE, seasonal_naive, tune_base_stock
from .decision import path_quantile_order, saa_order
from .env import L, order_up_to, simulate
from .fetch import DATA
from .hurdle import HurdleModel
from .pipeline_a import FOLDS, H, HL
from .quantiles import C1_LEVELS, inverse_sample, pinball
from .sde import (amplitude_interval, fit_ou, harmonic_amplitude, parametric_bootstrap, seasonal_design,
                  simulate_paths, sorted_eigs)

WORK = Path(os.environ.get("INVENTORY_WORK", DATA))  # run.py --smoke points this to data/smoke
CRN_SEED = 20261216


@dataclass
class Context:
    demand: np.ndarray  # (days, J)
    calendar: pd.DatetimeIndex  # trading days plus HL future days
    n_train: int
    starts: list[int]  # month origins of the test period (refits)
    scale: np.ndarray  # (J,) training mean daily demand
    rho: np.ndarray  # (seeds, days) simulated yield
    sums: np.ndarray  # (days, 8, J) same-weekday (L + 1)-day sums for the seasonal naive
    b_config: dict  # n_harm, weekday of pipeline B
    grids: dict = field(default_factory=dict)  # name -> (file, levels)
    qt: dict = field(default_factory=dict)  # tau -> (n_test, J) quantile-at-tau* levels
    corr: list = field(default_factory=list)  # per month (HL, HL) copula correlation of A


_CTX: Context | None = None
_GRIDS: dict = {}


def context() -> Context:
    global _CTX
    if _CTX is None:
        _CTX = pd.read_pickle(WORK / "context.pkl")
    return _CTX


def grid(name):
    if name not in _GRIDS:
        file, levels = context().grids[name]
        _GRIDS[name] = (np.load(WORK / file, mmap_mode="r"), np.asarray(levels))
    return _GRIDS[name]


def normals(t: int, S: int, J: int) -> np.ndarray:
    z = np.random.default_rng([CRN_SEED, t]).standard_normal((S, J, HL, 3))
    return np.ascontiguousarray(z.transpose(1, 0, 2, 3))  # (J, S, HL, 3)


class BModel:
    """Monthly refits of pipeline B for one seed, every SKU; exposes paths and analytic demand quantiles."""

    def __init__(self, c: Context, rho: np.ndarray | None, scheme: str, diagonal: bool = False,
                 inventory: np.ndarray | None = None):
        self.c, self.scheme, self.diagonal = c, scheme, diagonal
        logd = np.log1p(c.demand)
        J = logd.shape[1]
        cols = [logd]
        if rho is not None:
            cols.append(np.repeat(special.logit(np.clip(rho, 1e-6, 1 - 1e-6))[:, None], J, 1))
        if inventory is not None:
            cols.append(inventory)
        self.X = np.stack(cols, axis=-1)  # (days, J, c)
        self.first = 0 if inventory is None else int(np.flatnonzero(~np.isnan(inventory).any(1))[0])
        self.design = seasonal_design(c.calendar, **c.b_config)
        self.month = None
        self.log = []

    def refit(self, T):
        J, n_c = self.X.shape[1], self.X.shape[2]
        des = self.design[self.first:T]
        self.A, self.Q = np.empty((J, n_c, n_c)), np.empty((J, n_c, n_c))
        self.mu = np.empty((len(self.design), J, n_c))
        self.theta00 = np.empty(J)
        no_log = no_sigma = 0
        unstable = []
        for j in range(J):
            f = fit_ou(self.X[self.first:T, j], des, diagonal=self.diagonal, **self.c.b_config)
            self.A[j], self.Q[j] = f.transition(self.scheme)
            self.mu[:, j] = self.design @ f.coef
            self.theta00[j] = f.theta[0, 0] if f.theta is not None else -np.log(max(f.A[0, 0], 1e-3))
            no_log += f.theta is None
            no_sigma += f.theta is not None and f.P is None
            if np.max(np.abs(np.linalg.eigvals(self.A[j]))) >= 1:
                unstable.append(j)
        self.log.append(dict(origin=T, no_real_log=no_log, sigma_not_pd=no_sigma, unstable_transition=len(unstable),
                             unstable_skus=unstable))
        # h-step moments of Y for the analytic quantiles
        self.Apow = np.empty((HL, J, n_c, n_c))
        self.V = np.empty((HL, J, n_c, n_c))
        P, V = np.broadcast_to(np.eye(n_c), (J, n_c, n_c)), np.zeros((J, n_c, n_c))
        for k in range(HL):
            V = self.A @ V @ self.A.transpose(0, 2, 1) + self.Q
            P = self.A @ P
            self.Apow[k], self.V[k] = P, V

    def update(self, t):
        T = max(s for s in self.c.starts if s <= t)
        if T != self.month:
            self.refit(T)
            self.month = T

    def paths(self, t, Z):
        """X paths (J, S, HL, c) for days t .. t + HL - 1 from the state on day t - 1."""
        y0 = self.X[t - 1] - self.mu[t - 1]
        Y = simulate_paths(y0, self.A, self.Q, Z[..., :self.X.shape[2]])
        return self.mu[t:t + HL].transpose(1, 0, 2)[:, None] + Y

    def demand_quantiles(self, t, levels):
        """(J, H, n_levels) quantiles of demand from the Gaussian h-step law of the scheme used for the paths."""
        y0 = self.X[t - 1] - self.mu[t - 1]
        m = np.einsum("kjab,jb->kja", self.Apow[:H], y0)[..., 0] + self.mu[t:t + H, :, 0]  # (H, J)
        sd = np.sqrt(self.V[:H, :, 0, 0])
        z = stats.norm.ppf(levels)
        q = np.exp(np.clip(m[..., None] + sd[..., None] * z, -30, 30)) - 1
        return np.maximum(q, 0).transpose(1, 0, 2)


def _sn_inventory(c: Context, rho, tau, rho_bar, h, b):
    """Net inventory / training mean demand under the seasonal naive over the whole history (B3's third component)."""
    first = int(np.flatnonzero(~np.isnan(c.sums).any(axis=(1, 2)))[0])
    level = seasonal_naive(c.sums[first:], tau)[0]
    out = simulate(lambda t, net, tr: order_up_to(level[t], net, tr, rho_bar), c.demand[first:],
                   np.repeat(rho[first:, None], c.demand.shape[1], 1), level[0], h, b, 0.0)
    inv = np.full(c.demand.shape, np.nan)
    inv[first:] = out.net / c.scale
    return inv


def _tune_wide(c, rho, rho_bar, h, b, K, end):
    """Base-stock (a, c) per SKU on the wide grid by simulated cost before `end`, two SKUs at a time (memory)."""
    parts = [tune_base_stock(c.demand[:, js], c.sums[:, :, js], rho[None], c.n_train, np.array([rho_bar]), h, b, K,
                             BS_SAFETY_WIDE, BS_SLOPE_WIDE, end) for js in np.array_split(np.arange(c.demand.shape[1]), 25)]
    return np.concatenate([p[0][0] for p in parts]), np.concatenate([p[1][0] for p in parts])


def _metrics(rec, i, t, D, qfun, c, tau):
    """Forecast metrics for origin t (test index i): C1 loss, pinball at tau*, CRPS, coverage, PIT, energy score."""
    n_days, J = c.demand.shape
    hm = min(H, n_days - t)
    y = c.demand[t:t + hm].T  # (J, hm)
    sc = c.scale[:, None]
    q19 = qfun(C1_LEVELS)[:, :hm]
    rec["c1"][i] = pinball(q19, y, C1_LEVELS).mean(axis=(1, 2)) / c.scale
    rec["pin_tau"][i] = pinball(qfun(np.array([tau]))[:, :hm], y, np.array([tau]))[..., 0].mean(1) / c.scale
    qc = qfun(np.array([0.05, 0.1, 0.9, 0.95]))[:, :hm]
    rec["cov90"][i, :, :hm] = (y >= qc[..., 0]) & (y <= qc[..., 3])
    rec["cov80"][i, :, :hm] = (y >= qc[..., 1]) & (y <= qc[..., 2])
    x = np.sort(D[:, :, :hm], axis=1)
    S = x.shape[1]
    w = (2 * np.arange(1, S + 1) - S - 1)[None, :, None]
    crps = np.abs(x - y[:, None]).mean(1) - (w * x).sum(1) / S**2
    rec["crps"][i] = crps.mean(1) / c.scale
    if t + L < n_days:
        W0 = D[:, :, :L + 1].sum(2)
        y4 = c.demand[t:t + L + 1].sum(0)
        u = np.random.default_rng([CRN_SEED, t, 9]).random(J)
        rec["pit_cum"][i] = ((W0 < y4[:, None]).sum(1) + u * (W0 == y4[:, None]).sum(1)) / S
        rec["pin_tau_cum"][i] = pinball(np.quantile(W0, tau, axis=1)[:, None], y4, np.array([tau]))[:, 0] / c.scale
    if hm == H:
        X = D[:, :, :H] / sc[:, :, None]
        yy = (y / sc)[:, None]
        es = np.linalg.norm(X - yy, axis=2).mean(1) - 0.5 * np.linalg.norm(X - np.roll(X, 1, axis=1), axis=2).mean(1)
        rec["es"][i] = es


def run_job(job: dict) -> dict:
    """One arm, one seed.  job: name, seed, setting (h, b, K, constant_yield), spec (arm options), S."""
    c = context()
    st, spec, seed = job["setting"], job["spec"], job["seed"]
    h, b, K = st["h"], st["b"], st["K"]
    tau = b / (b + h)
    n_days, J = c.demand.shape
    T0 = c.n_train
    n_test = n_days - T0
    rho = np.ones(n_days) if st["constant_yield"] else c.rho[seed]
    rho_bar = rho[:c.n_train].mean()
    net0 = seasonal_naive(c.sums[T0], tau)[0]
    kind = spec["kind"]
    info: dict = {}
    rec = None

    if kind == "sn":
        def policy(t, net, tr):
            return order_up_to(seasonal_naive(c.sums[T0 + t], tau)[0], net, tr, rho_bar)
    elif kind == "bs" and spec.get("grid") == "wide":
        ends = c.starts if spec.get("monthly") else [c.n_train]
        tuned = {T: _tune_wide(c, rho, rho_bar, h, b, K, T) for T in ends}
        info["bs_tuned"] = {T: dict(a_over_mean=(a / ((L + 1) * c.scale)).tolist(), c=cc.tolist())
                            for T, (a, cc) in tuned.items()}

        def policy(t, net, tr):
            a, cc = tuned[max(T for T in ends if T <= T0 + t)]
            return order_up_to(a + cc * c.sums[T0 + t].mean(0), net, tr, rho_bar)
    elif kind == "bs":
        a, cc = tune_base_stock(c.demand, c.sums, rho[None], c.n_train, np.array([rho_bar]), h, b, K)
        info["bs_a_over_mean"] = (a[0] / ((L + 1) * c.scale)).tolist()
        info["bs_c"] = cc[0].tolist()

        def policy(t, net, tr):
            return order_up_to(a[0] + cc[0] * c.sums[T0 + t].mean(0), net, tr, rho_bar)
    elif kind == "qt":
        level = c.qt[round(tau, 4)]

        def policy(t, net, tr):
            return order_up_to(level[t], net, tr, rho_bar)
    else:
        S = spec.get("S", 1000)
        const = st["constant_yield"]
        need_b = spec["demand"] == "B" or spec.get("yield") == "B" or spec.get("scale_a")
        bm = None
        if need_b:
            inv = _sn_inventory(c, rho, tau, rho_bar, h, b) if spec.get("b3") else None
            bm = BModel(c, None if const else rho, spec.get("scheme", "em"), spec.get("diagonal", False), inv)
        hm = None
        if spec["demand"] == "hurdle":
            hm = HurdleModel(c.demand, None if const else rho, seasonal_design(c.calendar, **c.b_config), c.starts, S,
                             CRN_SEED + 11)
        if spec["demand"] == "A":
            G, levels = grid(spec.get("grid", "A"))
        rec = {k: np.full((n_test, J), np.nan) for k in ("c1", "pin_tau", "crps", "pit_cum", "pin_tau_cum", "es")}
        rec |= {k: np.full((n_test, J, H), np.nan) for k in ("cov80", "cov90")}
        tail = spec.get("tail", "exp")

        def policy(i, net, tr):
            t = T0 + i
            Z = normals(t, S, J)
            if bm is not None:
                bm.update(t)
                Xp = bm.paths(t, Z)
            if hm is not None:
                hm.update(t)
                D, R_h = hm.paths(t, Z, HL)

                def qfun(lv):
                    return hm.demand_quantiles(t, lv, H)
            if spec["demand"] == "A":
                g = np.asarray(G[i])  # (J, HL, n_levels)
                zd = Z[..., 0]
                if spec.get("copula"):
                    m = max(k for k, s in enumerate(c.starts) if s <= t)
                    zd = zd @ np.linalg.cholesky(c.corr[m]).T
                D = inverse_sample(g, levels, stats.norm.cdf(zd).transpose(0, 2, 1), tail).transpose(0, 2, 1)
                if spec.get("schaake"):
                    D = _schaake(D, c.demand[:t], t)
                if spec.get("scale_a"):
                    med = inverse_sample(g, levels, np.full(g.shape[:2] + (1,), 0.5), tail)[..., 0]
                    f = (1 - np.minimum(bm.theta00 / 2, 0.9)) ** -0.5
                    D = np.maximum(med[:, None] + (D - med[:, None]) * f[:, None, None], 0)

                def qfun(lv):
                    return inverse_sample(g[:, :H], levels, np.broadcast_to(lv, (J, H, len(lv))), tail)
            elif spec["demand"] == "B":
                D = np.maximum(np.expm1(Xp[..., 0]), 0)
                qfun = (lambda lv: bm.demand_quantiles(t, lv))
            if const:
                R, rho_hat = None, np.ones((J, HL))
            elif spec["yield"] == "B":
                R = special.expit(Xp[..., 1])
                rho_hat = R.mean(1)
            elif spec["yield"] == "hurdle":
                R, rho_hat = R_h, R_h.mean(1)
            else:
                emp = np.sort(rho[:max(s for s in c.starts if s <= t)])
                k = np.minimum((stats.norm.cdf(Z[..., 1]) * len(emp)).astype(int), len(emp) - 1)
                R, rho_hat = emp[k], np.full((J, HL), emp.mean())
            if spec.get("shuffle"):
                perm = np.argsort(np.random.default_rng([CRN_SEED, t, 5]).random((J, S, HL)), axis=1)
                D = np.take_along_axis(D, perm, 1)
                R = None if R is None else np.take_along_axis(R, perm, 1)
            if spec.get("metrics", True):
                _metrics(rec, i, t, D, qfun, c, tau)
            if spec.get("decision") == "path":
                return path_quantile_order(D, rho_hat, net, tr, tau)
            return saa_order(D, R, rho_hat, net, tr, h, b, K)

    out = simulate(policy, c.demand[T0:], np.repeat(rho[T0:, None], J, 1), net0, h, b, K)
    res = dict(name=job["name"], seed=seed, setting=st, cost=out.cost, orders=out.orders, info=info)
    if rec is not None and spec.get("metrics", True):
        res["metrics"] = rec
    if kind == "scen" and bm is not None:
        res["info"]["b_fits"] = bm.log
    if kind == "scen" and hm is not None:
        res["info"]["hurdle_fits"] = hm.log
    return res


def b_cv_job(job: dict) -> float:
    """Pipeline B's C1 loss on the time-ordered folds that tune A, for one design choice and one seed."""
    c = context()
    cfg = dict(n_harm=job["n_harm"], weekday=job["weekday"])
    logd = np.log1p(c.demand)
    J = logd.shape[1]
    lr = np.repeat(special.logit(np.clip(c.rho[job["seed"]], 1e-6, 1 - 1e-6))[:, None], J, 1)
    X = np.stack([logd, lr], axis=-1)
    design = seasonal_design(c.calendar, **cfg)
    z = stats.norm.ppf(C1_LEVELS)
    losses = []
    for v0, v1 in FOLDS:
        o = np.arange(v0, v1)
        for j in range(J):
            f = fit_ou(X[:v0, j], design[:v0], **cfg)
            A, Q = f.transition("em")
            mu = design @ f.coef
            y = X[o - 1, j] - mu[o - 1]  # (n_o, c)
            V = np.zeros_like(Q)
            loss = 0.0
            for k in range(H):
                y = y @ A.T
                V = A @ V @ A.T + Q
                q = np.maximum(np.expm1(np.clip(mu[o + k, 0][:, None] + y[:, :1] + np.sqrt(V[0, 0]) * z, -30, 30)), 0)
                loss += pinball(q, c.demand[o + k, j], C1_LEVELS).mean()
            losses.append(loss / H / c.scale[j])
    return float(np.mean(losses))


def c3_job(job: dict) -> dict:
    """C3 for one SKU: B fitted on the training period (seed 0), parametric bootstrap of the demand harmonic and
    the eigenvalues of A."""
    c = context()
    j, n_boot = job["sku"], job["n_boot"]
    T = c.n_train
    X = np.column_stack([np.log1p(c.demand[:T, j]), special.logit(np.clip(c.rho[0, :T], 1e-6, 1 - 1e-6))])
    design = seasonal_design(c.calendar[:T], **c.b_config)
    fit = fit_ou(X, design, **c.b_config)
    boot = parametric_bootstrap(fit, design, n_boot, np.random.default_rng([CRN_SEED, j]))
    ab = boot["coef"][:, 1:3, 0]
    amp_lo, amp_hi = amplitude_interval(fit.coef[1:3, 0], np.cov(ab.T), stats.chi2.ppf(0.9, 2))
    ev = sorted_eigs(fit.A)
    bias = boot["eigs"].mean(0) - ev
    lo, hi = np.percentile(boot["eigs"], [5, 95], axis=0) - 2 * bias
    real_log = fit.theta is not None
    half = np.where((ev > 0) & (ev < 1), np.log(2) / -np.log(np.clip(ev, 1e-12, 1 - 1e-12)), np.nan)
    return dict(sku=j, amplitude=harmonic_amplitude(fit.coef), amplitude_ci=[amp_lo, amp_hi],
                c3a=bool(amp_lo > 0), eig=ev.tolist(), eig_bias=bias.tolist(), eig_ci=np.column_stack([lo, hi]).tolist(),
                real_log=real_log, c3b=bool(real_log and np.all((lo > 0) & (hi < 1))), half_life=half.tolist(),
                theta=None if fit.theta is None else fit.theta.tolist(),
                sigma_not_pd=fit.theta is not None and fit.P is None)


def _schaake(D, history, t):
    """Schaake shuffle: reorder each step's samples to the rank pattern of S historical HL-day demand windows."""
    J, S, n = D.shape
    rng = np.random.default_rng([CRN_SEED, t, 4])
    starts = rng.integers(0, t - n + 1, S)
    hist = history[starts[:, None] + np.arange(n)]  # (S, n, J)
    hist = hist.transpose(2, 0, 1) + 1e-6 * rng.random((J, S, n))  # random tie-breaking
    ranks = np.argsort(np.argsort(hist, axis=1), axis=1)
    return np.take_along_axis(np.sort(D, axis=1), ranks, axis=1)
