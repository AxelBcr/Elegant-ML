"""Portfolio rules of RFS section 1 and the two extensions, as weights from one estimation window.

Every rule reads the window's sample mean `mu` and maximum-likelihood covariance `S` (divisor M); lw-min also reads
the window itself. Unconstrained rules return x / |1'x| (RFS eq. 1).
"""

import numpy as np
import quadprog
from scipy.linalg import cho_factor, cho_solve
from scipy.special import betainc, betaln, hyp2f1
from sklearn.covariance import LedoitWolf

SOURCE_ARMS = ["mv", "bs", "min", "vw", "mv-c", "bs-c", "min-c", "g-min-c", "mv-min", "ew-min"]
OPTIMISERS = ["mv", "bs", "min", "mv-c", "bs-c", "min-c", "g-min-c", "mv-min", "ew-min"]
EXTENSIONS = ["lw-min", "vt"]
ARMS = ["1/N"] + SOURCE_ARMS + EXTENSIONS


def moments(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mu = X.mean(0)
    D = X - mu
    return mu, D.T @ D / len(X)


def normalise(x: np.ndarray) -> np.ndarray:
    return x / abs(x.sum())


def _qp(G: np.ndarray, a: np.ndarray, C: np.ndarray, b: np.ndarray, meq: int) -> np.ndarray:
    # quadprog minimises 1/2 x'Gx - a'x subject to C'x >= b, the first meq rows as equalities.
    return quadprog.solve_qp(G, a, C, b, meq)[0]


def min_c(S: np.ndarray, floor: float = 0.0) -> np.ndarray:
    n = len(S)
    C = np.column_stack([np.ones(n), np.eye(n)])
    b = np.concatenate([[1.0], np.full(n, floor)])
    return _qp(S, np.zeros(n), C, b, 1)


def mv_c(mu: np.ndarray, S: np.ndarray, convention: str = "A") -> np.ndarray | None:
    """Long-only mean-variance: argmax x'mu - x'Sx/2 with x >= 0 (A), plus 1'x <= 1 (B); None when x = 0."""
    n = len(S)
    if convention == "A":
        C, b = np.eye(n), np.zeros(n)
    else:
        C, b = np.column_stack([np.eye(n), -np.ones(n)]), np.concatenate([np.zeros(n), [-1.0]])
    if (mu <= 0).all():
        return None
    x = np.maximum(_qp(S, mu, C, b, 0), 0.0)
    return x / x.sum() if x.sum() > 0 else None


def log_incomplete_beta(x: float, a: float, b: float) -> float:
    """log B_x(a, b), the unregularised incomplete beta function, finite where betainc underflows."""
    i = betainc(a, b, x)
    if i > 0:
        return float(np.log(i) + betaln(a, b))
    # B_x(a,b) = x^a (1-x)^b / a * 2F1(a+b, 1; a+1; x); the series converges fast for the small x reached here.
    return float(a * np.log(x) + b * np.log1p(-x) - np.log(a) + np.log(hyp2f1(a + b, 1.0, a + 1.0, x)))


def psi2_adjusted(psi2: float, n: int, m: int) -> float:
    """Kan and Zhou (2007) eq. 66: the adjusted estimator of the squared slope of the asymptote."""
    a, b = (n - 1) / 2, (m - n + 1) / 2
    x = psi2 / (1 + psi2)
    log_t2 = (np.log(2) + a * np.log(psi2) - (m - 2) / 2 * np.log1p(psi2) - np.log(m)
              - log_incomplete_beta(x, a, b))
    return ((m - n - 1) * psi2 - (n - 1)) / m + float(np.exp(log_t2))


def bayes_stein(mu: np.ndarray, S: np.ndarray, m: int) -> tuple[np.ndarray, np.ndarray]:
    """Jorion (1986) as in NBER 2006 App. A.1 (eqs. A1-A5): Bayes-Stein mean and covariance from one window."""
    n = len(mu)
    one = np.ones(n)
    S_t = S * m / (m - n - 2)
    cf = cho_factor(S_t)
    St1 = cho_solve(cf, one)
    b_t = St1.sum()
    mu_min = mu @ St1 / b_t
    dev = mu - mu_min
    phi = (n + 2) / ((n + 2) + m * dev @ cho_solve(cf, dev))
    tau = m * phi / (1 - phi)
    mu_bs = (1 - phi) * mu + phi * mu_min * one
    S_bs = S_t * (1 + 1 / (m + tau)) + tau / (m * (m + 1 + tau)) * np.outer(one, one) / b_t
    return mu_bs, S_bs


def ew_min_cd(S: np.ndarray, Sinv1: np.ndarray, m: int) -> tuple[float, float]:
    """NBER 2006 App. A.5: weights c on 1/N and d on S^{-1}1 minimising expected variance, c + d 1'S^{-1}1 = 1."""
    n = len(S)
    a, b = S.sum(), Sinv1.sum()
    kappa = m**2 * (m - 2) / ((m - n - 1) * (m - n - 2) * (m - n - 4))
    d = ((m - n - 2) * a * b - n**2 * m) / (n**2 * (m - n - 2) * kappa * b - 2 * m * n**2 * b + (m - n - 2) * a * b**2)
    return 1 - d * b, d


class Log:
    """Counts of the special windows the plan asks to log."""

    def __init__(self) -> None:
        self.mvc_zero = {"mv-c": 0, "bs-c": 0}
        self.psi2a_nonpositive = 0
        self.denominators = {"mv": [], "bs": [], "mv-min": []}


def weights(mu: np.ndarray, S: np.ndarray, m: int, arms: list[str], mkt: int = 0, X: np.ndarray | None = None,
            convention: str = "A", log: Log | None = None, raw: bool = False) -> dict[str, np.ndarray]:
    """Weights of every requested arm from one window (mu, S maximum likelihood, m months).

    raw=True returns the unnormalised directions x of mv, bs and mv-min (ablation 3)."""
    n = len(mu)
    norm = (lambda x: x) if raw else normalise
    one = np.ones(n)
    cf = cho_factor(S)
    Sinv1, Sinvmu = cho_solve(cf, one), cho_solve(cf, mu)
    b = Sinv1.sum()
    mu_min = mu @ Sinv1 / b
    psi2 = max(float(mu @ Sinvmu - b * mu_min**2), 1e-300)
    out: dict[str, np.ndarray] = {}
    need = set(arms)

    if "1/N" in need:
        out["1/N"] = one / n
    if "vw" in need:
        out["vw"] = np.eye(n)[mkt]
    if "mv" in need:
        out["mv"] = norm(Sinvmu)
        if log:
            log.denominators["mv"].append(Sinvmu.sum())
    if "min" in need:
        out["min"] = Sinv1 / b
    if "vt" in need:
        iv = 1 / np.diag(S)
        out["vt"] = iv / iv.sum()

    if need & {"bs", "bs-c"}:
        mu_bs, S_bs = bayes_stein(mu, S, m)
        if "bs" in need:
            x = cho_solve(cho_factor(S_bs), mu_bs)
            out["bs"] = norm(x)
            if log:
                log.denominators["bs"].append(x.sum())
        if "bs-c" in need:
            w = mv_c(mu_bs, S_bs, convention)
            if w is None:
                w = min_c(S)
                if log:
                    log.mvc_zero["bs-c"] += 1
            out["bs-c"] = w

    if "mv-c" in need:
        w = mv_c(mu, S, convention)
        if w is None:
            w = min_c(S)
            if log:
                log.mvc_zero["mv-c"] += 1
        out["mv-c"] = w
    if "min-c" in need:
        out["min-c"] = min_c(S)
    if "g-min-c" in need:
        out["g-min-c"] = min_c(S, 1 / (2 * n))

    if "mv-min" in need:
        p2a = psi2_adjusted(psi2, n, m)
        if p2a <= 0 and log:
            log.psi2a_nonpositive += 1
        r = n / m
        x = p2a / (p2a + r) * Sinvmu + r / (p2a + r) * mu_min * Sinv1
        out["mv-min"] = norm(x)
        if log:
            log.denominators["mv-min"].append(x.sum())
    if "ew-min" in need:
        c, d = ew_min_cd(S, Sinv1, m)
        out["ew-min"] = c / n * one + d * Sinv1
    if "lw-min" in need:
        Slw = LedoitWolf().fit(X).covariance_
        x = cho_solve(cho_factor(Slw), one)
        out["lw-min"] = x / x.sum()
    return out
