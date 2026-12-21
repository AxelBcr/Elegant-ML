"""Abrams-law models vs gradient-boosted trees on UCI Concrete Compressive Strength.

Run:  uv run python fetch.py && uv run python run.py
Writes everything to results/. Choices are frozen in the constants below (before the first run).
"""
import json, time, warnings
from pathlib import Path
import numpy as np, pandas as pd
from scipy.optimize import least_squares
import lightgbm as lgb

warnings.filterwarnings("ignore")
ROOT = Path(__file__).parent
RES = ROOT / "results"
RES.mkdir(exist_ok=True)

# ---- frozen choices ---------------------------------------------------------------------------
N_FOLDS, N_REPEATS, N_BOOT = 10, 3, 2000
TOLERANCE = 1.10          # "about as well": upper 95% bound of RMSE(Abrams)/RMSE(GBM) must be <= 1.10
ALPHA = 0.10              # conformal miscoverage (90% intervals)
GRID = [dict(num_leaves=l, n_estimators=n, learning_rate=0.05) for l in (4, 8, 16) for n in (300, 800)]
COLS = ["cement", "slag", "flyash", "water", "superplast", "coarse", "fine", "age", "strength"]
FEATS = COLS[:-1]

def load():
    df = pd.read_excel(ROOT / "data" / "Concrete_Data.xls")
    df.columns = COLS
    df["mix"] = df[FEATS[:-1]].round(3).astype(str).agg("|".join, axis=1)   # same 7 components = same mix
    df["group"] = df["mix"].factorize()[0]
    return df

# ---- Abrams-family models (parameters are positive, fitted in log space) ----------------------
# A0: f = A exp(-b w/c) (age/28)^k                       3 params, cement-only w/c  (the claim, literally)
# A1: f = A exp(-b w/c) age/(age+tau)                    3 params, saturating age
# A2: A0 with binder = c + s*slag + g*flyash             5 params  (SCMs counted as partial cement)
# A3: A1 with the same binder                            5 params
class Abrams:
    def __init__(self, binder=False, age="power"):
        self.binder, self.age = binder, age
        self.npar = 3 + 2 * binder

    def _f(self, p, X):
        A, b, a = np.exp(p[:3])
        c = X["cement"].values
        if self.binder:
            c = c + np.exp(p[3]) * X["slag"].values + np.exp(p[4]) * X["flyash"].values
        wc = X["water"].values / c
        t = X["age"].values
        g = (t / 28.0) ** a if self.age == "power" else t / (t + a)
        return A * np.exp(-b * wc) * g

    def fit(self, X, y):
        starts = [np.log([60, 1.5, 0.2] if self.age == "power" else [90, 1.5, 10])]
        starts.append(np.log([100, 2.5, 0.3] if self.age == "power" else [150, 2.5, 20]))
        best = None
        for s in starts:
            p0 = np.concatenate([s, np.log([0.5, 0.3])[: 2 * self.binder]])
            r = least_squares(lambda p: self._f(p, X) - y, p0, method="trf")
            if best is None or r.cost < best.cost:
                best = r
        self.p = best.x
        return self

    def predict(self, X):
        return self._f(self.p, X)

    def params(self):
        n = ["A", "b", "k" if self.age == "power" else "tau"] + (["s_slag", "s_flyash"] if self.binder else [])
        return dict(zip(n, np.exp(self.p).round(4).tolist()))

def mk_abrams(name):
    return {"abrams_A0": lambda: Abrams(False, "power"), "abrams_A1": lambda: Abrams(False, "hyper"),
            "abrams_A2": lambda: Abrams(True, "power"), "abrams_A3": lambda: Abrams(True, "hyper")}[name]()

# ---- LightGBM with inner-CV tuning (nested: tuning sees only the outer-training mixes) ---------
class Gbm:
    def __init__(self, feats, seed=0):
        self.feats, self.seed = feats, seed
        self.npar = None

    def _m(self, cfg):
        return lgb.LGBMRegressor(**cfg, min_child_samples=5, subsample=0.8, subsample_freq=1, colsample_bytree=0.9,
                                 n_jobs=1, random_state=self.seed, verbose=-1)

    def fit(self, X, y, groups):
        rng = np.random.RandomState(self.seed)
        ug = np.unique(groups)
        fold_of = dict(zip(ug, rng.permutation(len(ug)) % 3))
        f = np.array([fold_of[g] for g in groups])
        scores = []
        for cfg in GRID:
            sse = 0.0
            for k in range(3):
                m = self._m(cfg).fit(X.loc[f != k, self.feats], y[f != k])
                sse += ((m.predict(X.loc[f == k, self.feats]) - y[f == k]) ** 2).sum()
            scores.append(sse)
        self.cfg = GRID[int(np.argmin(scores))]
        self.m = self._m(self.cfg).fit(X[self.feats], y)
        return self

    def predict(self, X):
        return self.m.predict(X[self.feats])

class Linear:  # naive sanity baseline: strength ~ w/c + log(age) (+ intercept), OLS
    def fit(self, X, y, groups=None):
        self.b = np.linalg.lstsq(self._d(X), y, rcond=None)[0]
        return self
    def _d(self, X):
        return np.c_[np.ones(len(X)), X["water"] / X["cement"], np.log(X["age"])]
    def predict(self, X):
        return self._d(X) @ self.b

MODELS = ["linear_wc_logage", "abrams_A0", "abrams_A1", "abrams_A2", "abrams_A3",
          "lgbm_all", "lgbm_wc_age"]

def make(name, seed):
    if name == "linear_wc_logage": return Linear()
    if name.startswith("abrams"): return mk_abrams(name)
    if name == "lgbm_all": return Gbm(FEATS, seed)
    if name == "lgbm_wc_age": return Gbm(["wc", "age"], seed)

def fit(m, X, y, g):
    return m.fit(X, y, g) if isinstance(m, (Gbm, Linear)) else m.fit(X, y)

def folds(df, scheme, seed):
    rng = np.random.RandomState(seed)
    if scheme == "grouped":
        ug = df["group"].unique()
        assign = dict(zip(rng.permutation(ug), np.arange(len(ug)) % N_FOLDS))
        return df["group"].map(assign).values
    return rng.permutation(len(df)) % N_FOLDS

def main():
    t0 = time.time()
    df = load()
    df["wc"] = df["water"] / df["cement"]
    y = df["strength"].values
    n = len(df)
    info = dict(n_rows=n, n_unique_mixes=int(df["group"].nunique()),
                n_exact_duplicate_rows=int(df.duplicated(FEATS + ["strength"]).sum()))
    oof, conf = [], []
    for scheme in ("grouped", "random"):
        for rep in range(N_REPEATS):
            fid = folds(df, scheme, rep)
            P = {m: np.zeros(n) for m in MODELS}
            for k in range(N_FOLDS):
                tr, te = np.where(fid != k)[0], np.where(fid == k)[0]
                Xtr, ytr, gtr = df.iloc[tr].reset_index(drop=True), y[tr], df["group"].values[tr]
                for name in MODELS:
                    P[name][te] = fit(make(name, rep), Xtr, ytr, gtr).predict(df.iloc[te])
                if scheme == "grouped":  # split-conformal on a 25% calibration split of training mixes
                    rng = np.random.RandomState(1000 * rep + k)
                    ug = np.unique(gtr)
                    cal_g = set(rng.choice(ug, size=len(ug) // 4, replace=False))
                    cal = np.array([g in cal_g for g in gtr])
                    for name in ("abrams_A2", "lgbm_all"):
                        m = fit(make(name, rep), Xtr[~cal].reset_index(drop=True), ytr[~cal], gtr[~cal])
                        r = np.abs(ytr[cal] - m.predict(Xtr[cal]))
                        q = np.quantile(r, min(1, np.ceil((len(r) + 1) * (1 - ALPHA)) / len(r)))
                        pr = m.predict(df.iloc[te])
                        conf.append(dict(model=name, rep=rep, fold=k, cover=float(np.mean(np.abs(y[te] - pr) <= q)),
                                         width=float(2 * q), n=len(te)))
            for name in MODELS:
                oof.append(pd.DataFrame(dict(scheme=scheme, rep=rep, model=name, row=np.arange(n),
                                             group=df["group"].values, y=y, pred=P[name])))
            print(f"{scheme} rep {rep} done  {time.time() - t0:.0f}s", flush=True)
    oof = pd.concat(oof, ignore_index=True)
    oof.to_csv(RES / "oof_predictions.csv.gz", index=False)
    pd.DataFrame(conf).to_csv(RES / "conformal_folds.csv", index=False)

    # ---- metrics with uncertainty ----------------------------------------------------------
    oof["se"] = (oof.y - oof.pred) ** 2
    oof["ae"] = (oof.y - oof.pred).abs()
    rng = np.random.RandomState(123)
    groups = df["group"].values
    ug = np.unique(groups)
    idx_by_g = {g: np.where(groups == g)[0] for g in ug}
    boots = [np.concatenate([idx_by_g[g] for g in rng.choice(ug, len(ug))]) for _ in range(N_BOOT)]
    rows, ratios = [], []
    for scheme in ("grouped", "random"):
        d = oof[oof.scheme == scheme]
        se = d.pivot_table(index="row", columns="model", values="se", aggfunc="mean")   # mean over repeats
        ae = d.pivot_table(index="row", columns="model", values="ae", aggfunc="mean")
        per_rep = d.groupby(["model", "rep"]).se.mean().pow(0.5).groupby("model").agg(["min", "max"])
        ss_tot = ((y - y.mean()) ** 2).mean()
        for m in MODELS:
            b = np.array([np.sqrt(se[m].values[i].mean()) for i in boots])
            rows.append(dict(scheme=scheme, model=m, rmse=float(np.sqrt(se[m].mean())), rmse_lo=float(np.quantile(b, .025)),
                             rmse_hi=float(np.quantile(b, .975)), mae=float(ae[m].mean()),
                             r2=float(1 - se[m].mean() / ss_tot), rmse_rep_min=float(per_rep.loc[m, "min"]),
                             rmse_rep_max=float(per_rep.loc[m, "max"])))
        for m in MODELS:
            if m == "lgbm_all": continue
            r = np.array([np.sqrt(se[m].values[i].mean() / se["lgbm_all"].values[i].mean()) for i in boots])
            ratios.append(dict(scheme=scheme, model=m, rmse_ratio_vs_lgbm=float(np.sqrt(se[m].mean() / se["lgbm_all"].mean())),
                               lo=float(np.quantile(r, .025)), hi=float(np.quantile(r, .975)),
                               within_tolerance=bool(np.quantile(r, .975) <= TOLERANCE)))
    pd.DataFrame(rows).to_csv(RES / "metrics.csv", index=False)
    pd.DataFrame(ratios).to_csv(RES / "ratios_vs_lgbm.csv", index=False)

    # error by age band (grouped scheme), to see where the law fails
    d = oof[(oof.scheme == "grouped")].copy()
    d["age_band"] = pd.cut(df["age"].values[d.row], [0, 3, 7, 14, 28, 56, 400], labels=["1-3", "7", "14", "28", "56", "90-365"][:6])
    d["age_band"] = pd.cut(df["age"].values[d.row], [0, 3, 7, 14, 28, 56, 400])
    d.groupby(["age_band", "model"], observed=True).se.mean().pow(0.5).unstack().round(2).to_csv(RES / "rmse_by_age.csv")
    d["slag_flyash"] = np.where((df["slag"].values[d.row] + df["flyash"].values[d.row]) > 0, "has_SCM", "cement_only")
    d.groupby(["slag_flyash", "model"]).se.mean().pow(0.5).unstack().round(2).to_csv(RES / "rmse_by_scm.csv")

    cf = pd.DataFrame(conf)
    cf["cw"], cf["ww"] = cf.cover * cf.n, cf.width * cf.n
    cs = cf.groupby("model").agg(cw=("cw", "sum"), ww=("ww", "sum"), n=("n", "sum"))
    cs["coverage"], cs["mean_width_MPa"] = cs.cw / cs.n, cs.ww / cs.n
    cs[["coverage", "mean_width_MPa"]].to_csv(RES / "conformal_summary.csv")

    # ---- full-data fits (for reading parameters, not for scoring) --------------------------
    full = {}
    for nme in ("abrams_A0", "abrams_A1", "abrams_A2", "abrams_A3"):
        m = mk_abrams(nme).fit(df, y)
        full[nme] = dict(n_params=m.npar, params=m.params(), in_sample_rmse=float(np.sqrt(np.mean((m.predict(df) - y) ** 2))))
    g = Gbm(FEATS, 0).fit(df, y, df["group"].values)
    full["lgbm_all"] = dict(chosen_config=g.cfg, approx_n_leaves_total=int(g.cfg["num_leaves"] * g.cfg["n_estimators"]))
    info["full_fits"] = full
    info["compute_seconds"] = round(time.time() - t0, 1)
    info["constants"] = dict(N_FOLDS=N_FOLDS, N_REPEATS=N_REPEATS, N_BOOT=N_BOOT, TOLERANCE=TOLERANCE, ALPHA=ALPHA)
    (RES / "summary.json").write_text(json.dumps(info, indent=2))
    print(pd.DataFrame(rows).round(3).to_string()); print(pd.DataFrame(ratios).round(3).to_string())
    print(cs[["coverage", "mean_width_MPa"]]); print(json.dumps(info, indent=1))

if __name__ == "__main__":
    main()
