"""Tests of the README's plan. Laws written here are outside the 16, except in the data tests and the scorer audit."""

import numpy as np
import pytest

from symbolic_regression_physical_laws import baselines, data, exact, stats
from symbolic_regression_physical_laws.fetch import SRBENCH, TABLES
from symbolic_regression_physical_laws.laws import Law

HAS_DATA = SRBENCH.exists() and TABLES.exists()


def law(formula, lo, hi, features=None):
    d = len(lo)
    return Law("test", formula, tuple(features or [f"x{j}" for j in range(d)]), tuple(lo), tuple(hi))


def check(model, truth):
    """(symbolic hit, strict hit, numeric hit) with the gate's in-range R2 on 2,000 points of the box."""
    X = np.random.default_rng(1).uniform(truth.lo, truth.hi, size=(2000, truth.d))
    y, yh = truth.f(X), exact.evaluate(model, X)
    r = exact.assess(model, truth, exact.r2(y, yh))
    P = np.vstack([X[:1000], np.random.default_rng(2).uniform(*truth.ext_box(), size=(1000, truth.d))])
    return r["hit"], r["strict"], exact.numeric_check(truth.f(P), exact.evaluate(model, P))[0]


BOX3 = ([1, 1, 1], [5, 5, 5])
I10_7 = law("x0/sqrt(1-x1**2/x2**2)", [1, 1, 3], [5, 2, 10])


@pytest.mark.parametrize("model, truth, expect", [
    ("0.0795775*x0/(x1*x2**2)", law("x0*x2/(4*pi*x1*x2**3)", *BOX3), (True, None, True)),
    ("0.5*x0*x1**2 + 3", law("x0*x1**2/2", [1, 1], [5, 5]), (True, False, True)),
    ("1.02*x0*x1", law("x0*x1", [1, 1], [5, 5]), (True, False, True)),
    ("x0*(1 + 0.5*x1**2/x2**2)", I10_7, (False, False, False)),
    ("3.2", law("x0*x1", [1, 1], [5, 5]), (False, False, False)),
    ("x0*x1 + 100", law("x0*x1", [1, 1], [5, 5]), (False, False, None)),
    ("sin(x0 + 1.58)", law("cos(x0)", [1], [5]), (False, False, False)),
    # the review reported a symbolic hit here; this port of SRBench's scorer gives a miss (README, Limits)
    ("sin(x0 + 1.5708)", law("cos(x0)", [1], [5]), (False, False, True)),
    ("x0/sqrt(1.0000001 - (x1/x2)**2)", I10_7, (False, False, True)),
])
def test_exact_match_checker(model, truth, expect):
    for got, want in zip(check(model, truth), expect):
        if want is not None:
            assert got == want


def test_gamma_parses_as_variable():
    truth = law("p*V/(gamma-1)", [2, 1, 1], [5, 5, 5], features=["gamma", "p", "V"])
    assert str(exact.true_model(truth)) == "x1*x2/(x0 - 1)"
    assert check("x1*x2/(x0 - 1)", truth)[0]


def test_snapping():
    snaps = {0.995: "1", 1.99: "2", 0.33333334: "1/3", 0.0795775: "1/(4*pi)", 6.30: "2*pi", -2.5: "-5/2"}
    for c, want in snaps.items():
        assert str(exact.snap_value(c)) == want
    assert exact.snap_value(0.0123) is None
    truth = law("x0*x1/(x2-1)", [1, 1, 2], [5, 5, 5])
    assert not check("x0*x1/(x2 - 0.995)", truth)[0]
    assert check(exact.snap("x0*x1/(x2 - 0.995)", 3), truth)[0]


def test_noise_injection():
    z = np.random.default_rng(3).standard_normal(100_000)
    y = np.random.default_rng(4).uniform(1, 5, 100_000)
    c = data.Cell(None, 0, 0, None, y, z, None, None, None, None)
    assert np.array_equal(c.y_noisy(0.0), y)
    for g in (0.01, 0.1):
        assert 0.98 <= np.std(c.y_noisy(g) - y) / (g * data.rms(y)) <= 1.02
    assert np.allclose(c.y_noisy(0.1) - y, 10 * (c.y_noisy(0.01) - y))


@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_loglin_recovers_power_law(sign):
    g = np.random.default_rng(5)
    X = g.uniform(1, 5, size=(1000, 2))
    m = baselines.LogLin().fit(X, sign * 2.5 * X[:, 0] ** 2 / X[:, 1])
    assert np.allclose(m.coef[1:], [2, -1], atol=1e-8)
    Xe = g.uniform(5, 7, size=(1000, 2))
    ye = sign * 2.5 * Xe[:, 0] ** 2 / Xe[:, 1]
    assert abs(exact.r2(ye, m.predict(Xe)) - 1) < 1e-10


def test_metrics():
    y = np.random.default_rng(6).normal(size=100)
    assert exact.r2(y, np.full_like(y, y.mean())) == pytest.approx(0, abs=1e-12)
    assert baselines.clip(-37) == -1 and baselines.clip(-np.inf) == -1 and baselines.clip(0.5) == 0.5


def test_cluster_bootstrap_coverage():
    """16 laws drawn with p0 ~ U(0.4, 0.9) and p1 ~ U(0.1, 0.6) (true D = 0.3), 2 seeds each."""
    covered = 0
    for rep in range(500):
        g = np.random.default_rng([7, rep])
        p0, p1 = g.uniform(0.4, 0.9, 16), g.uniform(0.1, 0.6, 16)
        r0 = g.binomial(2, p0) / 2
        r1 = g.binomial(2, p1) / 2
        ci = stats.boot_mean(r0 - r1, b=2000, seed=rep)
        covered += ci["lo"] <= 0.3 <= ci["hi"]
    assert 0.90 <= covered / 500 <= 0.98


def test_bic_selection():
    from symbolic_regression_physical_laws.run import bic_index

    front = [{"loss": 1.0, "equation": "x0"}, {"loss": 0.5, "equation": "1.3*x0"},
             {"loss": 0.499, "equation": "1.3*x0 + 0.01*x1 + 0.2"}, {"loss": 1e-3, "equation": "1.3*x0*exp(0.7*x1)"}]
    assert bic_index(front) == 3
    assert bic_index(front[:3]) == 1


@pytest.mark.skipif(not HAS_DATA, reason="data/ absent")
def test_data_subset_and_srbench():
    from symbolic_regression_physical_laws import laws, srbench_ref

    counts, eligible, drawn = laws.subset_rule()
    assert counts["eligible"] == 77 and drawn == list(laws.SUBSET)
    for lw in laws.subset():
        X, y, err = data.table(lw)
        assert err < 1e-10
        c = data.cell(lw, 0, 0)
        a, b = lw.ext_box()
        assert np.all((c.Xext >= a) & (c.Xext <= b)) and np.all(np.isfinite(c.yext))
    df = srbench_ref.runs()
    r0 = srbench_ref.r0(df)
    assert round(100 * r0["AIFeynman"]["rate"], 1) == 52.6 and round(100 * r0["GP-GOMEA"]["rate"], 1) == 27.1
    r1 = srbench_ref.r1(df)
    want = {"AIFeynman": (69.3, 9.3, 4.0), "gplearn": (24.2, 23.1, 24.4), "DSR": (28.1, 31.9, 24.4),
            "Operon": (22.5, 3.1, 0.0)}
    for m, vals in want.items():
        assert tuple(round(100 * r1[f"{m}|{g}"]["rate"], 1) for g in (0.0, 0.01, 0.1)) == vals


@pytest.mark.skipif(not HAS_DATA, reason="data/ absent")
def test_scorer_audit():
    """The 16 laws as PySR would print them: the review found II.11.28 and I.15.3x missing; II.6.15b misses too
    (sympy rewrites sin*cos as sin(2x)/2 in the prediction only)."""
    from symbolic_regression_physical_laws import laws

    missed = set()
    for lw in laws.subset():
        for form in exact.audit_forms(lw).values():
            if not exact.assess(form, lw, 0.99)["hit"]:
                missed.add(lw.name)
    assert missed == {"feynman_II_11_28", "feynman_I_15_3x", "feynman_II_6_15b"}


@pytest.mark.slow
def test_pysr_wiring():
    from symbolic_regression_physical_laws import pysr_arm

    g = np.random.default_rng(8)
    X = g.uniform(0.5, 3, size=(500, 2))
    truth = law("1.7*x0*exp(-x1)", [0.5, 0.5], [3, 3])
    r = pysr_arm.fit(X, truth.f(X), seed=0)
    f = r["front"][r["chosen"]]["equation"]
    print(f, r["wall"], r["early_stop"])
    assert check(f, truth)[0]
    model = pysr_arm.regressor(truth.f(X), seed=0, timeout=5.0)
    model.fit(X, truth.f(X))
    best = str(model.sympy())
    assert np.allclose(model.predict(X[:100]), exact.evaluate(best, X[:100]), rtol=1e-5)
