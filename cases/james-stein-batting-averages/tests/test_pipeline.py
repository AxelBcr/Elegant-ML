import numpy as np
import pandas as pd
import pytest

from james_stein_batting_averages import data, gbm
from james_stein_batting_averages.efron_morris import analyse
from james_stein_batting_averages.uncertainty import reshuffle

from .conftest import simulate

BROWN = data.DATA / "Brown_batting_data.txt"


def test_boosted_pipeline_learns_the_shrinkage_from_simulated_seasons(df):
    rng = np.random.default_rng(7)
    seasons = [simulate(data.split(df, s), rng) for s in range(1996, 2006)]
    params = {"learning_rate": 0.05, "max_iter": 200, "max_leaf_nodes": 8, "min_samples_leaf": 50,
              "l2_regularization": 1.0, "max_features": 1.0}
    test, theta = seasons[-1]
    pred, _ = gbm.fit_predict(params, [s for s, _ in seasons[:-1]], test, seeds=(0,))
    g = test.pitcher.astype(int)
    mu, t2 = np.array([0.53, 0.40])[g], np.array([0.0011, 0.0040])[g]
    oracle = mu + t2 / (t2 + test.s2) * (test.X1 - mu)
    star = {k: gbm._tse_star(test, d) for k, d in
            (("gbm", pred), ("mean", np.full(len(test), test.X1.mean())), ("oracle", oracle))}
    assert star["gbm"] < star["mean"], star
    assert star["gbm"] - star["oracle"] < 0.10, star


def test_reshuffles_keep_season_totals_and_have_the_hypergeometric_mean(sp2005):
    rng = np.random.default_rng(8)
    sp, n = sp2005, 4000
    draws = np.array([reshuffle(sp, rng)[0] for _ in range(n)])
    h, N = sp.H1 + sp.H2, sp.N1 + sp.N2
    h1, h2 = reshuffle(sp, rng)
    assert np.array_equal(h1 + h2, h) and np.all(h1 <= sp.N1) and np.all(h2 <= sp.N2)
    expect = sp.N1 * h / N
    var = sp.N1 * (h / N) * (1 - h / N) * (N - sp.N1) / np.maximum(N - 1, 1)
    z = (draws.mean(axis=0) - expect) / np.sqrt(np.maximum(var, 1e-12) / n)
    assert np.max(np.abs(z[var > 0])) < 4.5
    assert np.all(draws.std(axis=0)[var == 0] == 0)


@pytest.mark.skipif(not BROWN.exists(), reason="Brown's file absent (place it in data/ by hand, URL in the README)")
def test_rebuild_matches_browns_file(df):
    import zipfile

    b = b_all = pd.read_csv(BROWN)
    b["name"] = b["First Name"].str.strip() + " " + b["Last Name"].str.strip()
    with zipfile.ZipFile(data.DATA / "allplayers.zip") as z, z.open("allplayers.csv") as f:
        ap = pd.read_csv(f, usecols=["id", "first", "last", "season"], dtype={"id": str})
    ap = ap[ap["season"] == 2005].drop_duplicates("id")
    ap["name"] = ap["first"].str.strip() + " " + ap["last"].str.strip()
    r = df[df["season"] == 2005].merge(ap[["id", "name"]], on="id")
    r = r[~r["name"].duplicated(keep=False)]
    b = b[~b["name"].duplicated(keep=False)]
    m = r.merge(b, on="name")
    cells = [(f"AB{k}", f"AB({k})") for k in (4, 5, 6, 7, 8)] + [("AB9", "AB(9-10)")]
    cells += [(f"H{k}", f"H({k})") for k in (4, 5, 6, 7, 8)] + [("H9", "H(9-10)")]
    equal = np.all([m[a].to_numpy() == m[c].to_numpy() for a, c in cells], axis=0)
    assert len(m) >= 821 and equal.sum() >= len(m) - 1  # one batter (Sal Fasano) differs by one July at-bat
    assert np.all(m["pitcher"].to_numpy() == m["Pitcher?"].to_numpy())
    rebuilt = {tuple(v) for v in df[df["season"] == 2005][[a for a, _ in cells]].to_numpy()}
    assert sum(tuple(v) in rebuilt for v in b_all[[c for _, c in cells]].to_numpy()) >= 928  # of Brown's 929 rows

    sp = data.split(df, 2005)
    counts = [len(sp), sp.V.sum(), (~sp.pitcher).sum(), (sp.V & ~sp.pitcher).sum(), sp.pitcher.sum(),
              (sp.V & sp.pitcher).sum()]
    assert counts == [567, 499, 486, 435, 81, 64]
    d = df[df["season"] == 2005]
    n1, h1 = d[["AB4", "AB5", "AB6"]].sum(axis=1), d[["H4", "H5", "H6"]].sum(axis=1)
    n2, h2 = d[["AB7", "AB8", "AB9"]].sum(axis=1), d[["H7", "H8", "H9"]].sum(axis=1)
    pit = d["pitcher"] == 1
    table1 = {"nonpitchers": (0.255, 0.252, ~pit), "pitchers": (0.153, 0.145, pit), "all": (0.240, 0.237, pit | ~pit)}
    for first, second, g in table1.values():
        assert abs((h1 / n1)[g & (n1 >= 11)].mean() - first) <= 0.002
        assert abs((h2 / n2)[g & (n2 >= 11)].mean() - second) <= 0.002
    table6 = {None: (1.800, 1.766, 3.255), False: (1.154, 1.189, 1.569), True: (0.646, 0.577, 0.672)}
    for k, (a, b_, c) in table6.items():
        m_ = sp.V if k is None else sp.V & (sp.pitcher == k)
        assert abs(np.sum(sp.s2[m_]) - a) <= 0.002
        assert abs(np.sum(1 / (4 * sp.N2[m_])) - b_) <= 0.002
        assert abs(np.sum((sp.X2[m_] - sp.X2[m_].mean()) ** 2) - c) <= 0.002


def test_efron_morris_transcription():
    assert analyse()["x_max_abs_error_vs_column4"] <= 0.005
