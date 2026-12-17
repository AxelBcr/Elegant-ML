"""E2, the rolling test: every arm's forecasts and order-up-to levels at origins 20..50, and the arrays that score them.

Arrays over origins have one column per origin o = 20..50 (column o-20). Validation origins 20..25, test origins
27..50 (one-month targets in months 28..51) and 27..49 (two-month targets; cost months 29..51). Point arms are
(F, s2): F (parts, origins, 3) the forecasts of months o+1..o+3 clipped at 0, s2 the mean squared one-step error of
the fit in force at o over months o-11..o (the W-NB variance per month).
"""

import multiprocessing
import time
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from . import bootstrap as bs
from . import gbm, local, pooled, wrappers
from .inventory import backorder_cost, cost, simulate
from .metrics import pinball

O0, O1 = 20, 50
ORIGINS = np.arange(O0, O1 + 1)
VAL = np.arange(20, 26)
TEST1 = np.arange(27, 51)
TAUS = (0.8, 0.9, 0.95)
REFITS = tuple(range(27, 49, 3))
STEPS = 3
LOCAL = ("SES", "Theta", "ETS", "ADIDA")
CROSTON = ("Croston", "SBA", "TSB")
POINT = ("Zero", "SES", "Theta", "ETS", "Croston", "SBA", "TSB", "ADIDA", "PR", "PQR-0.5", "LGBM-Tweedie")
GRID_C = (0.05, 0.1, 0.2, 0.3)
GRID_TZ = (0.1, 0.2, 0.3)
GRID_TP = (0.01, 0.02, 0.05, 0.1, 0.2, 0.3)


def col(o):
    return np.asarray(o) - O0


def pool(workers, **kw):
    """Process pool started by spawn on every platform: fork after BLAS or OpenMP start-up can hang on Linux."""
    return ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn"), **kw)


def window(y, origins, p):
    """Demand over the p months after each origin: (parts, len(origins))."""
    o = np.asarray(origins)
    return sum(y[:, o + j] for j in range(p))


def _local_chunk(args):
    rows, idx, arms, theta_rule = args
    warnings.simplefilter("ignore")
    n, nO = len(idx), ORIGINS.size
    F = {a: np.zeros((n, nO, STEPS)) for a in arms}
    S2 = {a: np.zeros((n, nO)) for a in arms}
    errs = {a: 0 for a in arms}
    for r, row in enumerate(rows):
        res = local.run_series(row, ORIGINS, STEPS, arms=arms, theta_rule=theta_rule)
        for a in arms:
            F[a][r], S2[a][r] = res[a][0], res[a][1]
            errs[a] += res[a][2]
    return idx, F, S2, errs


def local_arms(y, parts, workers: int, arms=LOCAL, theta_rule="v8.13", log=print):
    """SES, Theta, ETS, ADIDA refit at every origin for the given parts. Returns {arm: (F, s2)}, fallback counts."""
    n, nO = y.shape[0], ORIGINS.size
    res = {a: (np.full((n, nO, STEPS), np.nan), np.full((n, nO), np.nan)) for a in arms}
    errs = {a: 0 for a in arms}
    chunks = [c for c in np.array_split(np.asarray(parts), max(1, 4 * workers)) if c.size]
    t0 = time.time()
    with pool(workers) as ex:
        for idx, F, S2, e in ex.map(_local_chunk, [(y[c], c, arms, theta_rule) for c in chunks]):
            for a in arms:
                res[a][0][idx], res[a][1][idx] = F[a], S2[a]
                errs[a] += e[a]
    log(f"local arms {arms} on {len(parts)} parts x {nO} origins: {time.time() - t0:.0f} s; "
        f"fallbacks to the seasonal naive {errs}")
    return res, errs


def path_arm(y, fc):
    """A flat-forecast path (Croston family) as a point arm (F, s2)."""
    F = np.repeat(fc[:, ORIGINS][..., None], STEPS, axis=2)
    return F, np.stack([local.path_sigma2(y, fc, o) for o in ORIGINS], 1)


def nb_rule(arm, tau, p=2, mu=None):
    """W-NB order-up-to level: mean of the next p months, variance p * s2."""
    F, s2 = arm
    mu = np.clip(F[..., :p], 0, None).sum(-1) if mu is None else np.clip(mu, 0, None)
    return wrappers.nb_level(mu, p * s2, tau)


def val_pinball(y, S, tau, parts, p=2):
    D = window(y, VAL, p)[parts]
    return float(pinball(D - S[parts][:, col(VAL)], tau).mean())


def val_point(y, F, parts, scale=None, kind="mse"):
    e = y[np.ix_(parts, VAL)] - F[parts][:, col(VAL), 0]
    if kind == "mse":
        return float((e ** 2).mean())
    if kind == "mase":
        return float((np.abs(e).mean(1) / scale[parts]).mean())
    return float(np.sqrt((e ** 2).mean(1) / scale[parts]).mean())


def croston_family(y, parts, p=2, log=print):
    """Constants chosen on validation: by one-month MSE (point arms "Croston") and, per tau, by the W-NB p-month
    pinball loss (decision arms "Croston@0.9")."""
    out, choice = {}, {}
    cands = {"Croston": [(a,) for a in GRID_C], "SBA": [(a,) for a in GRID_C],
             "TSB": [(az, ap) for az in GRID_TZ for ap in GRID_TP]}
    for arm, grid in cands.items():
        arms = {}
        for c in grid:
            fc = local.tsb_path(y, *c) if arm == "TSB" else local.croston_path(y, c[0], sba=arm == "SBA")
            arms[c] = path_arm(y, fc)
        mse = {c: val_point(y, arms[c][0], parts) for c in grid}
        cp = min(mse, key=mse.get)
        out[arm] = arms[cp]
        choice[arm] = {"point": list(cp)}
        for tau in TAUS:
            pb = {c: val_pinball(y, nb_rule(arms[c], tau, p), tau, parts, p) for c in grid}
            cd = min(pb, key=pb.get)
            out[f"{arm}@{tau}"] = arms[cd]
            choice[arm][f"decision_{tau}"] = list(cd)
    log(f"Croston family constants (validation, p = {p}): {choice}")
    return out, choice


def pooled_arms(y, train_parts, lags=pooled.LAGS, refits=REFITS, levels=(0.5,) + TAUS, p=2, normalise=True,
                log=print):
    """PR and PQR fitted at origin 20 (validation) and at each refit origin, used at every origin until the next fit.

    PQR at 0.5 on one-month targets (recursive), PQR at tau on direct p-month targets. Returns
    {"PR": (F, s2), "PQR-0.5": (F, s2), "PQR@tau": S} and the coefficients {(name, fit origin): beta}.
    """
    n, nO = y.shape[0], ORIGINS.size
    fits = (20,) + tuple(refits)
    use = {o: max(f for f in fits if f <= o) for o in ORIGINS}
    coefs = {}
    t0 = time.time()
    for f in fits:
        X, t, _, _ = pooled.design(y, f, lags, 1, train_parts, normalise=normalise)
        coefs[("PR", f)] = pooled.fit_ols(X, t)
        if any(tau != 0.5 for tau in levels):
            Xp, tp, _, _ = pooled.design(y, f, lags, p, train_parts, normalise=normalise)
        for tau in levels:
            Xa, ta = (X, t) if tau == 0.5 else (Xp, tp)
            coefs[(f"PQR-{tau}", f)] = pooled.fit_quantile(Xa, ta, tau)[0]
    log(f"pooled fits at origins {fits} (lags {lags}, levels {levels}, p {p}): {time.time() - t0:.0f} s")
    res = {}
    for name in ("PR", "PQR-0.5"):
        if name == "PQR-0.5" and 0.5 not in levels:
            continue
        F = np.empty((n, nO, STEPS))
        s2 = np.empty((n, nO))
        for o in ORIGINS:
            b = coefs[(name, use[o])]
            F[:, col(o)] = pooled.forecast_recursive(y, o, b, STEPS)
            s2[:, col(o)] = pooled.insample_mse(y, o, b)
        res[name] = (np.clip(F, 0, None), s2, float(np.mean(F[..., 0] < 0)))
    for tau in levels:
        if tau != 0.5:
            res[f"PQR@{tau}"] = np.maximum(
                np.stack([pooled.forecast_direct(y, o, coefs[(f"PQR-{tau}", use[o])]) for o in ORIGINS], 1), 0)
    return res, coefs


_G = {}


def _gbm_init(y):
    _G["fe"] = gbm.Features(y)


def _parse(obj):
    kind, h = obj.split("@")
    return int(h), *(("tweedie", None) if kind == "tweedie" else ("quantile", float(kind[1:])))


def _tune_job(args):
    obj, k, cfg, train_parts, val_parts, cols = args
    h, objective, tau = _parse(obj)
    fe = _G["fe"]
    Xtr, ttr, _, _ = fe.rows(train_parts, np.arange(16, 20 - h + 2), h)
    Xva, tva, _, _ = fe.rows(val_parts, VAL + 1, h)
    return obj, k, *gbm.try_config(Xtr, ttr, Xva, tva, cfg, objective, tau, 1, cols)


def _refit_job(args):
    obj, f, origins, cfg, rounds, seed, train_parts, cols = args
    h, objective, tau = _parse(obj)
    fe = _G["fe"]
    n = fe.y.shape[0]
    X, t, _, _ = fe.rows(train_parts, np.arange(16, f - h + 2), h)
    model = gbm.fit(X, t, cfg, rounds, objective, tau, 1, cols, seed)
    sub = (lambda Z: Z) if cols is None else (lambda Z: Z[:, cols])
    pred, s2 = {}, {}
    for o in origins:
        pred[o] = model.predict(sub(fe.rows(np.arange(n), np.array([o + 1]), h)[0]))
        if objective == "tweedie" and h == 1:
            months = np.arange(max(16, o - 11), o + 1)
            Xi, ti, _, _ = fe.rows(np.arange(n), months, 1)
            s2[o] = ((ti - model.predict(sub(Xi))).reshape(n, months.size) ** 2).mean(1)
    return obj, seed, pred, s2


def gbm_arms(y, train_parts, val_parts, workers: int, objectives, cols=None, refits=REFITS, seeds=(2026,),
             log=print):
    """LightGBM objectives named "tweedie@h" or "q<tau>@h" (h-month target): random search at origin 20 (targets up
    to month 20, early stopping on validation), then refits at each refit origin with the stopped round count.
    Each configuration and each refit is a one-thread job on `workers` processes (deterministic per job).
    Returns {objective: (pred (parts, origins), s2)} with s2 for one-month Tweedie, and the tuning record."""
    n, nO = y.shape[0], ORIGINS.size
    fits = (20,) + tuple(refits)
    use = {o: max(f for f in fits if f <= o) for o in ORIGINS}
    t0 = time.time()
    with pool(workers, initializer=_gbm_init, initargs=(y,)) as ex:
        cfgs = {obj: gbm.configs(_parse(obj)[1]) for obj in objectives}
        jobs = [(obj, k, c, train_parts, val_parts, cols) for obj in objectives for k, c in enumerate(cfgs[obj])]
        table = {}
        for obj, k, rounds, vloss in ex.map(_tune_job, jobs):
            table.setdefault(obj, []).append((vloss, k, rounds))
        tuning = {}
        for obj in objectives:
            vloss, k, rounds = min(table[obj])
            tuning[obj] = {"config": {a: (float(v) if isinstance(v, float) else int(v)) for a, v in cfgs[obj][k].items()},
                           "rounds": int(rounds), "val_loss": float(vloss)}
        t1 = time.time()
        jobs = [(obj, f, [o for o in ORIGINS if use[o] == f], cfgs[obj][min(table[obj])[1]], tuning[obj]["rounds"],
                 seed, train_parts, cols) for obj in objectives for f in fits for seed in seeds]
        res = {}
        for obj, seed, pred, s2 in ex.map(_refit_job, jobs):
            key = obj if len(seeds) == 1 else f"{obj}|seed{seed}"
            P, S2 = res.setdefault(key, (np.full((n, nO), np.nan), np.full((n, nO), np.nan)))
            for o, v in pred.items():
                P[:, col(o)] = v
            for o, v in s2.items():
                S2[:, col(o)] = v
    log(f"LightGBM {objectives}: tuning {t1 - t0:.0f} s, refits {time.time() - t1:.0f} s; tuning {tuning}")
    return res, tuning


def empirical_rule(y, tau, p=2):
    """Smallest past overlapping p-month sum with empirical CDF >= tau, at each origin (0 with no history)."""
    sums = sum(y[:, j:y.shape[1] - p + 1 + j] for j in range(p))  # sums[:, t-1] = y_t + ... + y_{t+p-1}
    S = np.zeros((y.shape[0], ORIGINS.size))
    for o in ORIGINS:
        S[:, col(o)] = wrappers.empirical_quantile(sums[:, :o - p + 1], tau, axis=1)
    return S


def decision_rules(y, point, cro, g, pqr, tau, p=2):
    """Every decision rule at tau for protection p = L + 1 months: Zero, W-NB on each non-zero point arm, LightGBM-q,
    Empirical, PQR."""
    d = {"Zero": np.zeros((y.shape[0], ORIGINS.size))}
    for name in POINT[1:]:
        if name in CROSTON:
            d[f"{name}+NB"] = nb_rule(cro[f"{name}@{tau}"], tau, p)
        elif name == "LGBM-Tweedie":
            d[f"{name}+NB"] = nb_rule(point[name], tau, p, mu=g[f"tweedie@{p}"][0])
        else:
            d[f"{name}+NB"] = nb_rule(point[name], tau, p)
    d["LGBM-q"] = np.clip(g[f"q{tau}@{p}"][0], 0, None)
    d["Empirical"] = empirical_rule(y, tau, p)
    d["PQR"] = pqr
    return d


def run_arms(y, complete, workers, train_parts=None, local_res=None, log=print):
    """Every main E2 arm. Returns point arms, decision rules {tau: {name: S}}, and extras for the diagnostics."""
    n = y.shape[0]
    parts_c = np.flatnonzero(complete)
    train_parts = np.arange(n) if train_parts is None else train_parts
    zero = np.zeros((n, ORIGINS.size))
    point = {"Zero": (np.zeros((n, ORIGINS.size, STEPS)), zero)}
    local_err = None
    if local_res is None:
        local_res, local_err = local_arms(y, parts_c, workers, log=log)
    clipped = {}
    for a, (F, s2) in local_res.items():
        clipped[a] = float(np.mean(F[parts_c][..., 0] < 0))
        point[a] = (np.clip(F, 0, None), s2)
    cro, cro_choice = croston_family(y, parts_c, log=log)
    for arm in CROSTON:
        point[arm] = cro[arm]
    pool, coefs = pooled_arms(y, train_parts, log=log)
    for name in ("PR", "PQR-0.5"):
        point[name] = pool[name][:2]
        clipped[name] = pool[name][2]
    objectives = ("tweedie@1", "tweedie@2") + tuple(f"q{tau}@2" for tau in TAUS)
    g, tuning = gbm_arms(y, train_parts, parts_c, workers, objectives, log=log)
    F = np.full((n, ORIGINS.size, STEPS), np.nan)
    F[..., 0] = np.clip(g["tweedie@1"][0], 0, None)
    point["LGBM-Tweedie"] = (F, g["tweedie@1"][1])
    decisions = {tau: decision_rules(y, point, cro, g, pool[f"PQR@{tau}"], tau) for tau in TAUS}
    extras = {"croston_choice": cro_choice, "gbm_tuning": tuning, "clipped_share": clipped,
              "local_fallbacks": local_err, "coefs": coefs, "gbm": g, "cro": cro, "local_res": local_res}
    return point, decisions, extras


class Scorer:
    """Score arrays of the test window and the bootstrap weights of each scoring set (shared by all arms)."""

    def __init__(self, y, complete, s1, s2, H, B=2000, seed=2026, mode="two-way", months=None):
        self.y = y
        self.parts = np.flatnonzero(complete)
        self.scaled = np.flatnonzero(complete & (s1 > 0))
        self.H = np.flatnonzero(H)
        self.s1, self.s2 = s1, s2
        self.B, self.seed, self.mode = B, seed, mode
        self.months = TEST1 + 1 if months is None else np.asarray(months)  # scored target months (A13 splits them)
        self._w = {}

    def w(self, key, n_parts, n_months):
        if key not in self._w:
            self._w[key] = bs.weights(n_parts, n_months, self.B, self.seed, self.mode)
        return self._w[key]

    def errors(self, F, parts):
        """One-month errors at the scored months (target month m from origin m-1)."""
        o = self.months - 1
        return self.y[np.ix_(parts, o)] - F[parts][:, col(o), 0]

    def point_summary(self, F):
        e_s, e = self.errors(F, self.scaled), self.errors(F, self.parts)
        mase = np.abs(e_s).mean(1) / self.s1[self.scaled]
        rmsse = np.sqrt((e_s ** 2).mean(1) / self.s2[self.scaled])
        return {"mean_mase": float(mase.mean()), "median_mase": float(np.median(mase)),
                "mean_rmsse": float(rmsse.mean()), "median_rmsse": float(np.median(rmsse)),
                "mean_mae": float(np.abs(e).mean(1).mean()), "mean_rmse": float(np.sqrt((e ** 2).mean(1)).mean())}

    def boot_point(self, F, parts, kind="mase"):
        """Bootstrap draws and point value of the mean over parts of MASE (or RMSSE)."""
        e = self.errors(F, parts)
        X = np.abs(e) / self.s1[parts, None] if kind == "mase" else e ** 2 / self.s2[parts, None]
        W, V = self.w(("pt", parts.size), parts.size, X.shape[1])
        root = kind != "mase"
        per = X.mean(1)
        return bs.mean_of_series_means(X, W, V, root), float((np.sqrt(per) if root else per).mean())

    def cost_arrays(self, S, tau, lead=1, parts=None):
        """Cost (b = h tau/(1-tau), h = 1) for months 28+L..51; (b+h) times the pinball loss of S against
        (L+1)-month demand at origins 27..50-L (the same windows); overshoot flags for decision months 29..51-L.
        Columns are restricted to cost months in self.months (all of them by default)."""
        parts = self.parts if parts is None else parts
        b = backorder_cost(tau)
        I, over, _ = simulate(S[parts][:, col(np.arange(27, 51))], self.y[parts], 28, lead)
        C = cost(I, b)[:, lead:]
        org = np.arange(27, 51 - lead)
        D = window(self.y[parts], org, lead + 1)
        rho = (b + 1) * pinball(D - S[parts][:, col(org)], tau)
        keep = np.isin(np.arange(28 + lead, 52), self.months)
        return C[:, keep], rho[:, keep], over[:, 1:24 - lead]

    def boot_total(self, C):
        W, V = self.w(("cost",) + C.shape, C.shape[0], C.shape[1])
        return bs.total(C, W, V), float(C.sum())


def rel(a_boot, b_boot, a, b):
    """Interval and point value of (a - b) / b."""
    return bs.interval((a_boot - b_boot) / b_boot), (a - b) / b


def diff(a_boot, b_boot, a, b):
    return bs.interval(a_boot - b_boot), a - b
