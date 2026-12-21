"""Run all models per PLAN.md (+ review amendments). Usage: uv run python src/02_run.py [grouped|random]"""
import json, sys, time, warnings
import numpy as np, pandas as pd
from scipy.optimize import least_squares
from sklearn.linear_model import LinearRegression, Ridge
import lightgbm as lgb

warnings.filterwarnings("ignore")
SPLIT = sys.argv[1] if len(sys.argv) > 1 else "grouped"
N_CFG, N_INNER, K, REPS = 20, 3, 5, 5
df = pd.read_csv("data/concrete.csv")
X8 = ["cement", "slag", "flyash", "water", "superplast", "coarse", "fine", "age"]
y = df.strength.values
df["wc"] = df.water / df.cement
df["lnage"] = np.log(df.age)
grp = df.groupby(X8[:7]).ngroup().values  # identical 7-column mix
n = len(df)


def folds(seed, k, groups=None):
    r = np.random.default_rng(seed)
    if groups is None:
        f = np.empty(len(groups) if groups is not None else n, int)
        f[r.permutation(n)] = np.arange(n) % k
        return f
    ug = np.unique(groups)
    fg = np.empty(len(ug), int)
    fg[r.permutation(len(ug))] = np.arange(len(ug)) % k
    return fg[np.searchsorted(ug, groups)]


def inner_folds(seed, g):
    """inner folds over the training part; grouped when SPLIT == grouped"""
    if SPLIT == "grouped":
        return folds(seed, N_INNER, g)
    r = np.random.default_rng(seed); f = np.empty(len(g), int)
    f[r.permutation(len(g))] = np.arange(len(g)) % N_INNER
    return f


# ---- parametric models -------------------------------------------------
def sat(t_k, t_m, d): return 1 - np.exp(-t_k * d.age ** t_m)
def p1(t, d):  return t[0] * np.exp(-t[1] * d.wc) * d.age ** t[2]
def p2(t, d):  return t[0] * np.exp(-t[1] * d.wc) * (1 + t[2] * np.log(d.age))
def p1s(t, d): return t[0] * np.exp(-t[1] * d.wc) * sat(t[2], t[3], d)
def p3(t, d):  return t[0] * np.exp(-t[1] * d.water / (d.cement + t[3] * d.slag + t[4] * d.flyash)) * d.age ** t[2]
def p3s(t, d): return t[0] * np.exp(-t[1] * d.water / (d.cement + t[4] * d.slag + t[5] * d.flyash)) * sat(t[2], t[3], d)

PAR = {  # f, lower, upper, names
    "P1": (p1, [1, 0, 0], [500, 6, 1], ["A", "B", "D"]),
    "P2": (p2, [1, 0, 0], [500, 6, 1], ["A", "B", "D"]),
    "P1s": (p1s, [1, 0, 1e-3, .05], [500, 6, 5, 2], ["A", "B", "k", "m"]),
    "P3": (p3, [1, 0, 0, 0, 0], [500, 6, 1, 3, 3], ["A", "B", "D", "ks", "kf"]),
    "P3s": (p3s, [1, 0, 1e-3, .05, 0, 0], [500, 6, 5, 2, 3, 3], ["A", "B", "k", "m", "ks", "kf"]),
}


def fit_par(name, d, yy):
    f, lo, hi, _ = PAR[name]
    lo, hi = np.array(lo, float), np.array(hi, float)
    r = np.random.default_rng(0)
    best = None
    for _ in range(8):
        t0 = lo + (hi - lo) * r.uniform(0.1, 0.6, len(lo))
        s = least_squares(lambda t: f(t, d) - yy, t0, bounds=(lo, hi))
        if best is None or s.cost < best.cost:
            best = s
    return best.x


# ---- LightGBM and ridge, both with a 20-value random/grid search ----------
def draw_cfg(r):
    return dict(n_estimators=int(r.integers(100, 601)), learning_rate=float(np.exp(r.uniform(np.log(.02), np.log(.2)))),
                num_leaves=int(r.integers(4, 32)), min_child_samples=int(r.integers(3, 31)),
                subsample=float(r.uniform(.6, 1)), subsample_freq=1, colsample_bytree=float(r.uniform(.6, 1)),
                reg_lambda=float(r.uniform(0, 10)))

def mk(cfg): return lgb.LGBMRegressor(**cfg, random_state=0, n_jobs=1, verbose=-1)

RIDGE_COLS = X8[:7] + ["wc", "lnage", "age"]
ALPHAS = np.logspace(-3, 3, N_CFG)

def tune(fitpred, cfgs, dtr, ytr, gtr, seed):
    inner = inner_folds(seed, gtr); sc = []
    for c in cfgs:
        e = 0.0
        for k in range(N_INNER):
            tr, va = inner != k, inner == k
            e += np.mean((fitpred(c, dtr.iloc[tr], ytr[tr], dtr.iloc[va]) - ytr[va]) ** 2)
        sc.append(e)
    return cfgs[int(np.argmin(sc))]

def fp_lgb(cols): return lambda c, a, ya, b: mk(c).fit(a[cols].values, ya).predict(b[cols].values)
def fp_ridge(c, a, ya, b):
    mu, sd = a[RIDGE_COLS].mean(), a[RIDGE_COLS].std()
    return Ridge(alpha=c).fit((a[RIDGE_COLS] - mu) / sd, ya).predict((b[RIDGE_COLS] - mu) / sd)


MODELS = ["M0", "M0b", "R1", "P1", "P2", "P1s", "P3", "P3s", "G1", "G2"]
oof = {m: np.full((REPS, n), np.nan) for m in MODELS}
hw = {m: np.full((REPS, n), np.nan) for m in MODELS}  # half-width of 90% interval
params, chosen = [], []
t0 = time.time()
for rep in range(REPS):
    fid = folds(rep, K, grp if SPLIT == "grouped" else None)
    for k in range(K):
        tr, te = np.where(fid != k)[0], np.where(fid == k)[0]
        dtr, dte, ytr = df.iloc[tr], df.iloc[te], y[tr]
        seed = rep * 10 + k
        rc = np.random.default_rng(1000 + seed)
        lcfgs = [draw_cfg(rc) for _ in range(N_CFG)]  # same 20 configs for G1 and G2
        # each entry: function (a, ya, b) -> predictions of b trained on a
        fits = {"M0": lambda a, ya, b: np.full(len(b), ya.mean()),
                "M0b": lambda a, ya, b: LinearRegression().fit(a[X8], ya).predict(b[X8])}
        c = tune(fp_ridge, list(ALPHAS), dtr, ytr, grp[tr], seed); chosen.append(dict(rep=rep, fold=k, model="R1", alpha=c))
        fits["R1"] = lambda a, ya, b, c=c: fp_ridge(c, a, ya, b)
        for nm in PAR:
            fits[nm] = lambda a, ya, b, nm=nm: PAR[nm][0](fit_par(nm, a, ya), b)
        for nm, cols in (("G1", X8), ("G2", X8 + ["wc"])):
            c = tune(fp_lgb(cols), lcfgs, dtr, ytr, grp[tr], seed); chosen.append(dict(rep=rep, fold=k, model=nm, **c))
            fits[nm] = lambda a, ya, b, c=c, cols=cols: fp_lgb(cols)(c, a, ya, b)
        inner = inner_folds(seed + 500, grp[tr])
        for nm in MODELS:
            pte = fits[nm](dtr, ytr, dte)
            oof[nm][rep, te] = pte
            res_in = np.empty(len(tr))  # inner out-of-fold residuals on the training part
            for j in range(N_INNER):
                a, b = inner != j, inner == j
                res_in[b] = ytr[b] - fits[nm](dtr.iloc[a], ytr[a], dtr.iloc[b])
            hw[nm][rep, te] = np.quantile(np.abs(res_in), 0.9)
        for nm in PAR:
            t = fit_par(nm, dtr, ytr)
            params.append(dict(rep=rep, fold=k, model=nm, **dict(zip(PAR[nm][3], map(float, t)))))
    print(f"rep {rep} done, {time.time()-t0:.0f}s", flush=True)

np.savez_compressed(f"results/oof_{SPLIT}.npz", y=y, grp=grp, **{f"oof_{m}": oof[m] for m in MODELS},
                    **{f"hw_{m}": hw[m] for m in MODELS})
pd.DataFrame(params).to_csv(f"results/params_{SPLIT}.csv", index=False)
pd.DataFrame(chosen).to_csv(f"results/tuned_configs_{SPLIT}.csv", index=False)

# ---- metrics and cluster bootstrap over mixes ------------------------------
se = {m: ((oof[m] - y) ** 2).mean(0) for m in MODELS}             # per-row MSE averaged over repeats
ae = {m: np.abs(oof[m] - y).mean(0) for m in MODELS}
cov = {m: float((np.abs(oof[m] - y) <= hw[m]).mean()) for m in MODELS}
ug, inv = np.unique(grp, return_inverse=True)
S = np.zeros((len(ug), len(MODELS))); A = np.zeros_like(S); cnt = np.bincount(inv).astype(float)
for j, m in enumerate(MODELS):
    S[:, j] = np.bincount(inv, se[m]); A[:, j] = np.bincount(inv, ae[m])
r = np.random.default_rng(0)
B = 2000
bs_rmse = np.empty((B, len(MODELS))); bs_mae = np.empty_like(bs_rmse)
for b in range(B):
    ix = r.integers(0, len(ug), len(ug))
    bs_rmse[b] = np.sqrt(S[ix].sum(0) / cnt[ix].sum()); bs_mae[b] = A[ix].sum(0) / cnt[ix].sum()
pt_rmse = np.sqrt(S.sum(0) / n); pt_mae = A.sum(0) / n
res = {"split": SPLIT, "n_rows": n, "n_mixes": int(len(ug)), "models": {}, "ratio_vs_G1": {}, "decisions": {}}
for j, m in enumerate(MODELS):
    q = np.percentile(bs_rmse[:, j], [2.5, 97.5]); qa = np.percentile(bs_mae[:, j], [2.5, 97.5])
    assert q[0] <= pt_rmse[j] <= q[1] and qa[0] <= pt_mae[j] <= qa[1], f"interval misses point for {m}"
    rep_rmse = [float(np.sqrt(((oof[m][i] - y) ** 2).mean())) for i in range(REPS)]
    res["models"][m] = dict(rmse=pt_rmse[j], rmse_lo=q[0], rmse_hi=q[1], mae=pt_mae[j], mae_lo=qa[0], mae_hi=qa[1],
                            r2=1 - pt_rmse[j] ** 2 / y.var(), cov90=cov[m],
                            rmse_per_repeat=rep_rmse, rmse_repeat_sd=float(np.std(rep_rmse, ddof=1)))
g = MODELS.index("G1")
for j, m in enumerate(MODELS):
    if m == "G1": continue
    d = bs_rmse[:, j] - bs_rmse[:, g]; dp = pt_rmse[j] - pt_rmse[g]
    q = np.percentile(d, [2.5, 97.5]); assert q[0] <= dp <= q[1], f"diff interval misses point for {m}"
    rq = np.percentile(bs_rmse[:, j] / bs_rmse[:, g], [2.5, 97.5]); rp = pt_rmse[j] / pt_rmse[g]
    assert rq[0] <= rp <= rq[1]
    res["ratio_vs_G1"][m] = dict(diff=dp, diff_lo=q[0], diff_hi=q[1], ratio=rp, ratio_lo=rq[0], ratio_hi=rq[1])
    res["decisions"][m] = {f"margin_{int(mg*100)}pct": ("equivalent" if rq[1] < 1 + mg else
                           "clearly_worse" if rq[0] > 1 + mg else "not_established") for mg in (.05, .10, .25)}
    res["decisions"][m]["diff_ci_excludes_zero"] = bool(q[0] > 0 or q[1] < 0)
pdf = pd.DataFrame(params); stab = {}
for nm in PAR:
    s = pdf[pdf.model == nm]; lo, hi = np.array(PAR[nm][1], float), np.array(PAR[nm][2], float)
    stab[nm] = {p: dict(mean=float(s[p].mean()), sd=float(s[p].std()),
                        rel_sd=float(s[p].std() / abs(s[p].mean())) if abs(s[p].mean()) > 1e-6 else None,
                        frac_at_bound=float(((s[p] - lo[i]).abs() < 1e-6 * (hi[i] - lo[i])).mean() +
                                            ((s[p] - hi[i]).abs() < 1e-6 * (hi[i] - lo[i])).mean()))
                for i, p in enumerate(PAR[nm][3])}
res["param_stability"] = stab
# replicate noise floor: exact-duplicate rows (same 7 columns AND age) -> pooled within-group SD of strength
dd = df.groupby(X8).strength.agg(["count", "var"]); dd = dd[dd["count"] > 1]
res["noise_floor"] = dict(n_dup_groups=int(len(dd)), pooled_sd=float(np.sqrt(((dd["count"] - 1) * dd["var"]).sum() / (dd["count"] - 1).sum())))
json.dump(res, open(f"results/summary_{SPLIT}.json", "w"), indent=1)
print(json.dumps(res, indent=1)); print(f"total {time.time()-t0:.0f}s")
