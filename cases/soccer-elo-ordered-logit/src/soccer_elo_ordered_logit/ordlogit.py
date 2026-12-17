"""Ordered logit on a rating difference x, fitted jointly with the rating filter that produces x.

Parameters: the filter's own (k0, gamma for Elo; lambda, gamma for pi-ratings), the slope beta (one, or one per cut
point) and the cut points theta1 < theta2 = theta1 + exp(eta). L-BFGS-B minimises the weighted mean RPS (or the log
loss) over the matches with positive weight; the filter-parameter gradient comes from central differences of x.
"""

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

BETA_BOUNDS = (0.01, 5.0)


def probs(x: np.ndarray, beta: float, th1: float, th2: float, beta2: float | None = None) -> np.ndarray:
    s1 = expit(th1 - beta * x)
    s2 = expit(th2 - (beta if beta2 is None else beta2) * x)
    return np.column_stack([1.0 - s2, s2 - s1, s1])


def ol_loss(x, y, w, b1, b2, th1, eta, loss="rps"):
    """Weighted mean loss, its gradient in (b1, b2, th1, eta), and its derivative in each x."""
    th2 = th1 + np.exp(eta)
    s1 = expit(th1 - b1 * x)
    s2 = expit(th2 - b2 * x)
    g1 = s1 * (1.0 - s1)
    g2 = s2 * (1.0 - s2)
    if loss == "rps":
        rw = (1.0 - s2) - (y == 0)
        rl = s1 - (y == 2)
        per = 0.5 * (rw ** 2 + rl ** 2)
        d1 = rl * g1
        d2 = -rw * g2
    else:
        pd_ = np.clip(s2 - s1, 1e-12, None)
        per = np.where(y == 0, -np.log(np.clip(1.0 - s2, 1e-300, None)),
                       np.where(y == 2, -np.log(np.clip(s1, 1e-300, None)), -np.log(pd_)))
        d1 = np.where(y == 0, 0.0, np.where(y == 2, -(1.0 - s1), g1 / pd_))
        d2 = np.where(y == 0, s2, np.where(y == 2, 0.0, -g2 / pd_))
    W = w.sum()
    wd1 = w * d1 / W
    wd2 = w * d2 / W
    grad = np.array([-(wd1 * x).sum(), -(wd2 * x).sum(), (wd1 + wd2).sum(), wd2.sum() * np.exp(eta)])
    return float((w * per).sum() / W), grad, -(b1 * wd1 + b2 * wd2)


def ordered(ol_start=(0.5, -1.0, 0.25), loss="rps", two_slopes=False) -> dict:
    """The ordered logit as an outcome model for `fit`: theta = (beta[, beta2], theta1, eta)."""
    b0, t1, t2 = ol_start

    def lossfn(x, y, w, th):
        b1, b2 = th[0], th[1] if two_slopes else th[0]
        val, g, dx = ol_loss(x, y, w, b1, b2, th[-2], th[-1], loss)
        return val, (g if two_slopes else np.array([g[0] + g[1], g[2], g[3]])), dx

    def unpack(th):
        return dict(beta=float(th[0]), beta2=float(th[1] if two_slopes else th[0]), th1=float(th[-2]),
                    th2=float(th[-2] + np.exp(th[-1])))

    start = [b0, b0, t1, np.log(t2 - t1)] if two_slopes else [b0, t1, np.log(t2 - t1)]
    bounds = [BETA_BOUNDS] * (2 if two_slopes else 1) + [(None, None), (None, None)]
    return dict(start=start, bounds=bounds, loss=lossfn, unpack=unpack)


def fit(run, y, w, f_starts=((),), f_bounds=(), f_scale=(), ol_start=(0.5, -1.0, 0.25), loss="rps",
        two_slopes=False, h_rel=1e-4, outcome=None):
    """Fit filter and outcome model together; `run(f)` returns x for every match. The lowest objective wins.
    The outcome model defaults to the ordered logit built from ol_start, loss and two_slopes."""
    om = outcome or ordered(ol_start, loss, two_slopes)
    f_scale = np.asarray(f_scale, float)
    nf = len(f_scale)
    mask = w > 0
    ym, wm = y[mask], w[mask]

    def obj(z):
        f = z[:nf] * f_scale
        val, g, dx = om["loss"](run(f)[mask], ym, wm, z[nf:])
        gf = np.empty(nf)
        for j in range(nf):
            hj = h_rel * f_scale[j]
            fp, fm = f.copy(), f.copy()
            fp[j] += hj
            fm[j] -= hj
            gf[j] = dx @ ((run(fp)[mask] - run(fm)[mask]) / (2 * hj)) * f_scale[j]
        return val, np.concatenate([gf, g])

    bounds = [(lo / s, hi / s) for (lo, hi), s in zip(f_bounds, f_scale)] + list(om["bounds"])
    best, funs = None, []
    for fs in f_starts:
        z0 = np.concatenate([np.asarray(fs, float) / f_scale if nf else [], om["start"]])
        res = minimize(obj, z0, jac=True, method="L-BFGS-B", bounds=bounds,
                       options=dict(maxiter=2000, maxfun=5000, ftol=1e-13, gtol=1e-8))
        funs.append(float(res.fun))
        if best is None or res.fun < best.fun:
            best = res
    f = best.x[:nf] * f_scale
    return dict(f=f.tolist(), theta=best.x[nf:].tolist(), **om["unpack"](best.x[nf:]), fun=float(best.fun),
                start_funs=funs, converged=bool(best.success), nit=int(best.nit), x=run(f))
