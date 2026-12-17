"""U1 (paired batter bootstrap), U2 (hypergeometric reshuffles) and the half-sampling check, run in parallel
processes over pre-drawn resamples so the result does not depend on the number of workers."""

from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

import numpy as np

from . import arms, metrics


def reshuffle(sp, rng):
    """Weinstein et al. (2018, Section 5): H1* ~ Hypergeometric(N1 + N2, H1 + H2, N1), H2* = H1 + H2 - H1*."""
    h = sp.H1 + sp.H2
    h1 = rng.hypergeometric(h, sp.N1 + sp.N2 - h, sp.N1)
    return h1, h - h1


def score_all(sp, extra: dict | None = None) -> tuple[dict, dict]:
    """TSE* of every arm over V, and of the grouped rules within each group (Table 3 style)."""
    pr, rp, par = arms.predict(sp)
    if extra:
        pr.update(extra)
    out = {k: v["tse"] for k, v in metrics.table(sp, pr, rp, sp.V).items()}
    sub = {n: pr[n] for n in ("naive",) + arms.GROUPED}
    for lab, k in (("np", False), ("p", True)):
        t = metrics.table(sp, sub, rp, sp.V & (sp.pitcher == k))
        out.update({f"{n}@{lab}": v["tse"] for n, v in t.items() if n != "naive"})
    q = {"js_mu": par["js"]["mu"], "js_B": par["js"]["B"]}
    for lab in ("nonpitchers", "pitchers"):
        q[f"js_g_mu_{lab}"] = par["js_g"][lab]["mu"]
        q[f"js_g_B_{lab}"] = par["js_g"][lab]["B"]
    return out, q


def _boot(args):
    sp, idxs, fixed = args
    rows = []
    for idx in idxs:
        s, q = score_all(sp.take(idx), None if fixed is None else {k: v[idx] for k, v in fixed.items()})
        rows.append({**s, **q})
    return rows


def _shuffle(args):
    sp, draws = args
    rows = []
    for h1, h2 in draws:
        s, q = score_all(replace(sp, H1=h1, H2=h2))
        rows.append({**s, **q})
    return rows


def _pmap(fn, tasks, jobs):
    if jobs <= 1:
        return [r for t in tasks for r in fn(t)]
    with ProcessPoolExecutor(jobs) as ex:
        return [r for chunk in ex.map(fn, tasks) for r in chunk]


def _chunks(items, n):
    k = max(1, len(items) // (4 * n))
    return [items[i:i + k] for i in range(0, len(items), k)]


def bootstrap(sp, reps: int, seed: int, jobs: int, fixed: dict | None = None, size: int | None = None,
              replace_: bool = True) -> list[dict]:
    """Resample batters of S1 (with replacement, or `size` of them without), refit every rule on each resample and
    score on the resampled batters in V. `fixed` holds predictions that stay attached to each batter (the boosted
    model, trained on other seasons)."""
    rng = np.random.default_rng(seed)
    n = len(sp) if size is None else size
    idxs = [rng.choice(len(sp), n, replace=replace_) for _ in range(reps)]
    return _pmap(_boot, [(sp, c, fixed) for c in _chunks(idxs, jobs)], jobs)


def reshuffles(sp, rounds: int, seed: int, jobs: int) -> list[dict]:
    rng = np.random.default_rng(seed)
    draws = [reshuffle(sp, rng) for _ in range(rounds)]
    return _pmap(_shuffle, [(sp, c) for c in _chunks(draws, jobs)], jobs)


def interval(x, level: float = 0.90) -> list[float]:
    a = (1 - level) / 2
    return [float(np.quantile(x, a)), float(np.quantile(x, 1 - a))]
