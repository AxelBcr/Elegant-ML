"""Run the reproduction and write results/ (README > Reproduction > Protocol, Checks, Ablations).

    uv run python -m james_stein_batting_averages.run --part all
    uv run python -m james_stein_batting_averages.run --part base       # 2005: C1 to C6, U1, U2, boosted model
    uv run python -m james_stein_batting_averages.run --part seasons    # 1996 to 2019: C7, C8, U3, THEORY, UNC
    uv run python -m james_stein_batting_averages.run --part ablation3  # one ablation (1 to 10); --part ablations

Parts write into results/metrics.json (merged), results/targets.csv and small CSV and PNG files. `--smoke` runs a
short version into data/smoke/ to check the code.
"""

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")  # parallel work goes through processes; set before numpy and sklearn

import argparse  # noqa: E402
import json  # noqa: E402
import platform  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from importlib.metadata import version  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402
from sklearn.model_selection import KFold  # noqa: E402

from . import arms, checks, data, efron_morris, gbm, metrics  # noqa: E402
from . import estimators as est  # noqa: E402
from . import uncertainty as unc  # noqa: E402
from .transform import arcsine  # noqa: E402

SEED = 0
TRAIN = tuple(range(1996, 2005))
TEST = tuple(range(2005, 2020))
C8_CANDIDATES = ("gmean", "ebmm_g", "ebml_g", "hb_g", "npeb_g", "fh", "gbm")
PARTS = ("base", "seasons", *(f"ablation{k}" for k in range(1, 11)), "judge_checks")

# Tolerance classes (README > Results): D determined, C closed form, N numerical integration, K kernel.
TOL = {"D": 0.002, "C": 0.015, "N": 0.015, "K": 0.030}
CLASS = {"mean": "D", "wmean": "D", "gmean": "D", "gwmean": "D", "ebmm": "C", "ebml": "C", "js": "C", "hb": "N",
         "npeb": "K"}
LABEL = {"naive": "naive", "mean": "overall mean", "wmean": "weighted mean", "gmean": "group mean",
         "gwmean": "group weighted mean", "ebmm": "EB(MM)", "ebmm1": "EB(MM) one-step", "ebml": "EB(ML)",
         "npeb": "NPEB", "hb": "harmonic prior", "js": "James-Stein", "ebmm_g": "EB(MM)-G", "ebml_g": "EB(ML)-G",
         "npeb_g": "NPEB-G", "hb_g": "HB-G", "js_g": "JS-G", "fh": "Fay-Herriot", "gbm": "boosted trees"}


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def tclass(rule):
    return CLASS[rule.removesuffix("_g")]


class Run:
    def __init__(self, smoke: bool, jobs: int):
        self.smoke, self.jobs = smoke, jobs
        self.out = data.DATA / "smoke" if smoke else data.CASE / "results"
        self.cache = data.DATA / ("smoke_cache" if smoke else "cache")
        self.out.mkdir(parents=True, exist_ok=True)
        self.cache.mkdir(parents=True, exist_ok=True)
        self.mfile = self.out / "metrics.json"
        self.m = json.loads(self.mfile.read_text()) if self.mfile.exists() else {}
        self.df = data.load()
        self.sp = {s: data.split(self.df, s) for s in data.SEASONS}
        self.reps = {"u1": 20, "u2": 10, "half": 20, "configs": 3, "mc": 50} if smoke else \
            {"u1": 2000, "u2": 1000, "half": 2000, "configs": 40, "mc": 1000}

    def save(self):
        self.mfile.write_text(json.dumps(self.m, indent=1, default=float) + "\n")

    def pmap(self, fn, tasks):
        if self.jobs <= 1:
            return [fn(t) for t in tasks]
        with ProcessPoolExecutor(self.jobs) as ex:
            return list(ex.map(fn, tasks))

    def gbm_search(self) -> dict:
        f = self.cache / "gbm_search.json"
        if f.exists():
            return json.loads(f.read_text())
        configs = gbm.sample_configs(self.reps["configs"], SEED)
        train = [self.sp[s] for s in TRAIN]
        log(f"boosted model: {len(configs)} configurations x {len(train)} leave-one-season-out folds")
        loso = self.pmap(_loso_task, [(c, train) for c in configs])
        means = [float(np.mean(x)) for x in loso]
        best = int(np.argmin(means))
        res = {"configs": configs, "loso": loso, "loso_mean": means, "best": best, "best_params": configs[best],
               "best_loso_mean": means[best], "best_loso_per_season": dict(zip(map(str, TRAIN), loso[best]))}
        f.write_text(json.dumps(res, indent=1))
        return res

    def gbm_season(self, params, s, **kw):
        return _gbm_season_task((params, [self.sp[t] for t in range(s - 9, s + 1)], kw))

    def base(self):
        sp = self.sp[2005]
        pr, rp, par = arms.predict(sp)
        g = self.gbm_search()
        gb = self.gbm_season(g["best_params"], 2005)
        pr["gbm"] = gb["pred"]
        res = {"params": par}
        res["all"] = metrics.table(sp, pr, rp, sp.V)
        res["nonpitchers"] = metrics.table(sp, pr, rp, sp.V & ~sp.pitcher)
        res["pitchers"] = metrics.table(sp, pr, rp, sp.V & sp.pitcher)
        res["naive_tse_hat"] = {lab: metrics.tse(sp, sp.X1, m) for lab, m in
                                (("all", sp.V), ("nonpitchers", sp.V & ~sp.pitcher), ("pitchers", sp.V & sp.pitcher))}
        err = {k: np.abs(sp.X2 - d)[sp.V] for k, d in pr.items()}
        res["sspe"] = {k: float(np.sum(e ** 2)) for k, e in err.items()}
        res["closer_than_naive"] = {k: int(np.sum(e < err["naive"])) for k, e in err.items()}
        res["gbm"] = {"best_params": g["best_params"], "best_loso_mean": g["best_loso_mean"],
                      "best_loso_per_season": g["best_loso_per_season"],
                      "loso_mean_all_configs": [min(g["loso_mean"]), float(np.median(g["loso_mean"])),
                                                max(g["loso_mean"])],
                      "tse_2005": res["all"]["gbm"]["tse"], "seed_tse_2005": gb["seed_tse"],
                      "conformal_2005": gb["coverage"]}
        log("2005 table: " + ", ".join(f"{k} {v['tse']:.3f}" for k, v in res["all"].items()))
        self.m["base_2005"] = res
        self.m["c4"] = self.c4()
        self.m["c5"] = efron_morris.analyse()
        self.m["theory_2005"] = {"binomial": checks.binomial_tests(self.df, 2005), "sure": checks.sure(sp),
                                 "bock": {"pooled": checks.bock(sp.s2), "nonpitchers": checks.bock(sp.s2[~sp.pitcher]),
                                          "pitchers": checks.bock(sp.s2[sp.pitcher])}}
        self.m["unc_2005"] = {**checks.rule_intervals(sp), "gbm": gb["coverage"]}
        self.save()

        log(f"U1: paired batter bootstrap, {self.reps['u1']} resamples")
        b = pd.DataFrame(unc.bootstrap(sp, self.reps["u1"], SEED, self.jobs, fixed={"gbm": pr["gbm"]}))
        b.to_csv(self.cache / "u1_draws.csv", index=False)
        self.m["u1"] = self.summarise_draws(b)
        self.m["params_check"] = self.params_check(b)
        log(f"half-sampling check: {self.reps['half']} half-samples of {len(sp) // 2}")
        h = pd.DataFrame(unc.bootstrap(sp, self.reps["half"], SEED + 1, self.jobs, fixed={"gbm": pr["gbm"]},
                                       size=len(sp) // 2, replace_=False))
        hs = self.summarise_draws(h)
        self.m["half_sampling"] = {"tse": hs["tse"], "diff": hs["diff"]}
        log(f"U2: hypergeometric reshuffles, {self.reps['u2']} rounds")
        r = pd.DataFrame(unc.reshuffles(sp, self.reps["u2"], SEED, self.jobs))
        r.to_csv(self.cache / "u2_draws.csv", index=False)
        self.m["u2"] = {"mean": r.mean().to_dict(), "sd": r.std(ddof=1).to_dict(),
                        "diff": {k: {"mean": float(v.mean()), "sd": float(v.std(ddof=1))}
                                 for k, v in self.pairs(r).items()}}
        self.save()
        self.figure_2005(sp, pr)

    @staticmethod
    def pairs(t: pd.DataFrame) -> dict:
        """Paired differences, positive when the second rule is better."""
        out = {"naive-js": t["naive"] - t["js"], "mean-js": t["mean"] - t["js"], "npeb-js": t["npeb"] - t["js"],
               "js-js_g": t["js"] - t["js_g"], "ebmm-js": t["ebmm"] - t["js"]}
        for c in C8_CANDIDATES:
            if c in t:
                out[f"{c}-js_g"] = t[c] - t["js_g"]
        return out

    def summarise_draws(self, b: pd.DataFrame) -> dict:
        rules = [c for c in b.columns if not c.startswith("js_mu") and not c.startswith("js_B")
                 and not c.startswith("js_g_mu") and not c.startswith("js_g_B")]
        return {"tse": {c: unc.interval(b[c]) for c in rules},
                "diff": {k: {"interval": unc.interval(v), "mean": float(v.mean())} for k, v in self.pairs(b).items()},
                "params": {c: unc.interval(b[c]) for c in b.columns if c not in rules}}

    def params_check(self, b: pd.DataFrame) -> dict:
        out = {}
        for lab in ("nonpitchers", "pitchers"):
            mu, B = unc.interval(b[f"js_g_mu_{lab}"]), unc.interval(b[f"js_g_B_{lab}"])
            out[lab] = {"mu_interval": mu, "mu_width": mu[1] - mu[0], "B_interval": B, "B_width": B[1] - B[0]}
        mu, B = unc.interval(b["js_mu"]), unc.interval(b["js_B"])
        out["pooled"] = {"mu_interval": mu, "mu_width": mu[1] - mu[0], "B_interval": B, "B_width": B[1] - B[0]}
        out["stable_js_g"] = all(out[g]["B_width"] < 0.10 and out[g]["mu_width"] < 0.02
                                 for g in ("nonpitchers", "pitchers"))
        return out

    def c4(self) -> dict:
        out = {}
        for key, sp in (("table4", data.split(self.df, 2005, "month1")),
                        ("table5", data.split(self.df, 2005, "five", min1=26, nonpitchers=True))):
            pr, rp, _ = arms.predict(sp, ("naive", "mean", "ebmm", "npeb", "js"))
            out[key] = {"P1": len(sp), "V": int(sp.V.sum()), "pitchers_S1": int(sp.pitcher.sum()),
                        "tse": {k: v["tse"] for k, v in metrics.table(sp, pr, rp, sp.V).items()}}
        return out

    def figure_2005(self, sp, pr):
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(7, 4.5))
        o = np.argsort(sp.X1)
        for k, mk in (("npeb", "x"), ("js", "o"), ("ebml", "d"), ("ebmm", "+"), ("js_g", ".")):
            ax.plot(sp.X1[o], pr[k][o], mk, ms=3, label=LABEL[k])
        ax.plot(sp.X1[o], sp.X1[o], "k-", lw=0.5, label="naive")
        ax.set_xlabel("first-half X1 (radians)")
        ax.set_ylabel("prediction (radians)")
        ax.set_title("2005, 567 batters (Brown Fig. 5 with JS-G added)")
        ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(self.out / "fig_2005_predictions.png", dpi=110)
        plt.close(fig)

    def seasons(self):
        g = self.gbm_search()
        log("closed-form arms in 24 seasons")
        rows, theory, unc_rows, params = [], {}, {}, {}
        for s in data.SEASONS:
            sp = self.sp[s]
            pr, rp, par = arms.predict(sp)
            t = metrics.table(sp, pr, rp, sp.V)
            row = {"season": s, "P1": len(sp), "V": int(sp.V.sum()), **{k: v["tse"] for k, v in t.items()}}
            rows.append(row)
            params[s] = par
            theory[s] = {"binomial": checks.binomial_tests(self.df, s), "sure": checks.sure(sp),
                         "bock": {"pooled": checks.bock(sp.s2), "nonpitchers": checks.bock(sp.s2[~sp.pitcher]),
                                  "pitchers": checks.bock(sp.s2[sp.pitcher])}}
            unc_rows[s] = checks.rule_intervals(sp)
        log("boosted model in 15 test seasons (nine previous seasons each)")
        gb = self.pmap(_gbm_season_task, [(g["best_params"], [self.sp[t] for t in range(s - 9, s + 1)], {})
                                          for s in TEST])
        for s, r in zip(TEST, gb):
            row = next(x for x in rows if x["season"] == s)
            row["gbm"] = gbm._tse_star(self.sp[s], r["pred"])
            unc_rows[s]["gbm"] = r["coverage"]
        for s, v in g["best_loso_per_season"].items():
            next(x for x in rows if x["season"] == int(s))["gbm_loso"] = v
        T = pd.DataFrame(rows).set_index("season")
        T.to_csv(self.out / "seasons.csv", float_format="%.4f")
        res = {"c7": self.c7(T), "c8": self.c8(T), "u3": self.u3(T)}
        res["theory"] = self.theory_summary(theory)
        res["unc"] = self.unc_summary(unc_rows)
        res["params_spread"] = {lab: {q: float(np.std([params[s]["js_g"][lab][q] for s in data.SEASONS], ddof=1))
                                      for q in ("mu", "B")} for lab in ("nonpitchers", "pitchers")}
        res["per_season"] = {str(s): {"theory": theory[s], "unc": unc_rows[s],
                                      "params": {k: params[s][k] for k in ("js", "js_g", "ebmm")}}
                             for s in data.SEASONS}
        self.m["seasons"] = res
        self.save()
        self.figure_seasons(T, res["c8"]["B"])

    def c7(self, T) -> dict:
        others = [c for c in arms.SEVEN if c != "naive"]
        worst = T["naive"] > T[others].max(axis=1)
        return {"naive_worst_seasons": int(worst.sum()), "mean_below_1_seasons": int((T["mean"] < 1).sum()),
                "n_seasons": len(T), "naive_not_worst": [int(s) for s in T.index[~worst]],
                "mean_not_below_1": [int(s) for s in T.index[T["mean"] >= 1]],
                "naive_worst_all": bool(worst.all()), "mean_below_1_all": bool((T["mean"] < 1).all())}

    def c8(self, T) -> dict:
        pre = {c: float(T.loc[list(TRAIN), c].mean()) for c in C8_CANDIDATES if c != "gbm"}
        pre["gbm"] = float(T.loc[list(TRAIN), "gbm_loso"].mean())
        B = min(pre, key=pre.get)
        test = T.loc[list(TEST)]
        out = {"pre_period_mean_tse": pre, "B": B, "candidates": {}}
        for c in C8_CANDIDATES:
            d = test[c] - test["js_g"]
            out["candidates"][c] = self.t_interval(d)
        out["decision"] = out["candidates"][B]
        lo, hi = out["decision"]["interval"]
        out["reading"] = "JS-G beats" if lo > 0 else ("JS-G loses" if hi < 0 else "tie")
        out["verified_base"] = 2 if lo > 0 else (0 if hi < 0 else 1)
        sec = test["npeb"] - test["js"]
        out["secondary_npeb_minus_js_pooled"] = self.t_interval(sec)
        u1 = self.m.get("u1", {}).get("diff", {})
        out["2005_u1"] = {c: u1.get(f"{c}-js_g") for c in C8_CANDIDATES}
        return out

    @staticmethod
    def t_interval(d, level=0.90) -> dict:
        d = np.asarray(d, float)
        n = len(d)
        half = stats.t.ppf(0.5 + level / 2, n - 1) * d.std(ddof=1) / np.sqrt(n)
        return {"mean": float(d.mean()), "interval": [float(d.mean() - half), float(d.mean() + half)], "n": n,
                "wins_js_g_or_js": int((d > 0).sum())}

    def u3(self, T) -> dict:
        out = {}
        for k, v in self.pairs(T).items():
            out[k] = {"all_24": self.t_interval(v.dropna()), "2005_2019": self.t_interval(v.loc[list(TEST)])}
        seven = T[list(arms.SEVEN)]
        out["wins_among_seven"] = seven.idxmin(axis=1).value_counts().to_dict()
        allarms = T.loc[list(TEST), [*arms.POOLED, *arms.GROUPED, *arms.OTHER, "gbm"]]
        out["wins_among_all_2005_2019"] = allarms.idxmin(axis=1).value_counts().to_dict()
        out["mean_tse_2005_2019"] = allarms.mean().to_dict()
        out["mean_tse_1996_2019"] = T[[*arms.POOLED, *arms.GROUPED, *arms.OTHER]].mean().to_dict()
        return out

    @staticmethod
    def theory_summary(th) -> dict:
        n = len(th)
        clean = [s for s, v in th.items() if v["binomial"]["halves_bh_discoveries"] == 0
                 and v["binomial"]["monthly_bh_discoveries"] == 0]
        sure_js = all(v["sure"]["js"] < v["sure"]["mle"] for v in th.values())
        sure_jsg = all(v["sure"]["js_g"] < v["sure"]["mle"] for v in th.values())
        out = {"seasons": n, "no_bh_discovery_seasons": len(clean),
               "share_no_bh_discovery": len(clean) / n,
               "seasons_with_discoveries": {str(s): [v["binomial"]["halves_bh_discoveries"],
                                                     v["binomial"]["monthly_bh_discoveries"]]
                                            for s, v in th.items() if s not in clean},
               "ks_p_below_0.05": int(sum(v["binomial"]["halves_ks_p"] < 0.05 for v in th.values())),
               "bock_holds": {g: int(sum(v["bock"][g]["holds"] for v in th.values()))
                              for g in ("pooled", "nonpitchers", "pitchers")},
               "sure_js_below_mle_all": sure_js, "sure_js_g_below_mle_all": sure_jsg,
               "sure_ratio_js_g_range": [min(v["sure"]["js_g"] / v["sure"]["mle"] for v in th.values()),
                                         max(v["sure"]["js_g"] / v["sure"]["mle"] for v in th.values())],
               "sure_ratio_js_range": [min(v["sure"]["js"] / v["sure"]["mle"] for v in th.values()),
                                       max(v["sure"]["js"] / v["sure"]["mle"] for v in th.values())]}
        out["theory_2"] = bool(out["share_no_bh_discovery"] >= 0.9 and sure_js and sure_jsg)
        return out

    @staticmethod
    def unc_summary(u) -> dict:
        out = {}
        for rule in ("js_g", "js", "ebmm", "gbm"):
            for lv in ("0.80", "0.90"):
                vals = [u[s][rule][lv] for s in TEST if rule in u[s]]
                out[f"{rule}_{lv}"] = {"2005": u[2005][rule][lv], "mean_2005_2019": float(np.mean(vals)),
                                       "min": float(np.min(vals)), "max": float(np.max(vals))}
        band = {"0.80": 0.035, "0.90": 0.026}
        out["unc_2"] = all(abs(out[f"js_g_{lv}"]["2005"] - float(lv)) <= band[lv] and
                           abs(out[f"js_g_{lv}"]["mean_2005_2019"] - float(lv)) <= 0.02 for lv in band)
        return out

    def figure_seasons(self, T, B):
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(8, 4.5))
        cols = ["mean", "js", "npeb", "gmean", "js_g", "fh", "gbm"]
        for c in cols:
            ax.plot(T.index, T[c], "-o" if c in ("js_g", B) else "-", ms=3, lw=1.2 if c in ("js_g", B) else 0.8,
                    label=LABEL[c] + (" (B)" if c == B else ""))
        ax.axhline(1, color="k", lw=0.5)
        ax.set_ylabel("TSE* (naive = 1)")
        ax.set_title("Half-season prediction, all batters, 1996 to 2019")
        ax.legend(fontsize=7, ncol=2)
        fig.tight_layout()
        fig.savefig(self.out / "fig_seasons.png", dpi=110)
        plt.close(fig)

    def ablation(self, k: int):
        sp = self.sp[2005]
        g = self.gbm_search()["best_params"]
        ref = self.m.get("base_2005", {}).get("all", {})
        res = {}
        if k == 1:
            Z = np.column_stack([~sp.pitcher, sp.pitcher]).astype(float)
            d, beta, B = est.js_reg(sp.X1, sp.s2, Z)
            res["js_two_means_one_fit"] = {"tse": self._star(sp, d), "B": B}
            p = self.gbm_season(g, 2005, drop=gbm.NO_PITCHER)
            res["gbm_without_pitcher_flag"] = {"tse": self._star(sp, p["pred"]), "dropped": list(gbm.NO_PITCHER)}
            res["pooled_vs_grouped"] = {a: [ref.get(a, {}).get("tse"), ref.get(b, {}).get("tse")] for a, b in
                                        (("mean", "gmean"), ("wmean", "gwmean"), ("ebmm", "ebmm_g"),
                                         ("ebml", "ebml_g"), ("npeb", "npeb_g"), ("hb", "hb_g"), ("js", "js_g"))}
            res["gbm_with_flag"] = ref.get("gbm", {}).get("tse")
        elif k == 2:
            Z = arms.fh_design(sp)
            d, beta, B = est.js_reg(sp.X1, sp.s2, Z)
            res["js_toward_regression"] = {"tse": self._star(sp, d), "B": B, "beta": list(beta)}
            res["fay_herriot"] = ref.get("fh", {}).get("tse")
            p = self.gbm_season(g, 2005, drop=gbm.NO_ATBATS)
            res["gbm_without_atbats"] = {"tse": self._star(sp, p["pred"]), "dropped": list(gbm.NO_ATBATS)}
            res["published_with_atbats"] = {"weighted GMLE (at-bats)": 0.301, "group-linear": 0.302,
                                            "group-linear dynamic": 0.288}
            res["per_season_fh_minus_js_g"] = self.m.get("seasons", {}).get("c8", {}).get("candidates", {}).get("fh")
        elif k == 3:
            for h in (0.20, 0.25, 0.30):
                res[f"npeb_h{h:.2f}"] = self._star(sp, est.npeb(sp.X1, sp.s2, h))
                res[f"npeb_g_h{h:.2f}"] = self._star(sp, est.grouped(est.npeb, sp.X1, sp.s2, sp.pitcher, h=h))
            d, it = est.npmle(sp.X1, sp.s2)
            res["npmle"] = {"tse": self._star(sp, d), "em_steps": it}
            dg = np.empty(len(sp))
            steps = []
            for kk in (False, True):
                m = sp.pitcher == kk
                dg[m], st = est.npmle(sp.X1[m], sp.s2[m])
                steps.append(st)
            res["npmle_g"] = {"tse": self._star(sp, dg), "em_steps": steps}
            res["ebmm"], res["ebmm_g"] = ref.get("ebmm", {}).get("tse"), ref.get("ebmm_g", {}).get("tse")
        elif k == 4:
            Rbar = sp.R1.mean()
            s2r = Rbar * (1 - Rbar) / sp.N1
            base_r = metrics.tse_r(sp, sp.R1, sp.V)
            for name, fn in (("js", est.js), ("ebmm", est.eb_mm)):
                d = fn(sp.R1, s2r)[0]
                res[f"raw_{name}"] = {"tse_r": metrics.tse_r(sp, d, sp.V) / base_r}
            for c in (0.0, 0.25, 0.375):
                X = arcsine(sp.H1, sp.N1, c)
                s2 = 1 / (4 * sp.N1 + 2) if c == 0.375 else sp.s2
                for name, fn in (("js", est.js), ("ebmm", est.eb_mm)):
                    d = fn(X, s2)[0]
                    res[f"c{c}_{name}"] = {"tse": self._star(sp, d),
                                           "tse_r": metrics.tse_r(sp, np.sin(d) ** 2, sp.V) / base_r}
        elif k == 5:
            res["table4_table5"] = {}
            for key, s in (("first_month", data.split(self.df, 2005, "month1")),
                           ("five_months_nonpitchers", data.split(self.df, 2005, "five", min1=26, nonpitchers=True)),
                           ("allstar_break", data.split(self.df, 2005, "allstar"))):
                names = arms.POOLED if key.startswith("five") else arms.POOLED + arms.GROUPED + arms.OTHER
                pr, rp, _ = arms.predict(s, names)
                res[key] = {"P1": len(s), "V": int(s.V.sum()),
                            "tse": {n: v["tse"] for n, v in metrics.table(s, pr, rp, s.V).items()}}
        elif k == 6:
            pr, rp, _ = arms.predict(sp)
            for t in (11, 30, 60):
                m = sp.N2 >= t
                res[f"N2>={t}"] = {"V": int(m.sum()), "tse": {n: v["tse"] for n, v in
                                                               metrics.table(sp, pr, rp, m).items()}}
            m = (sp.N2 >= 2) & (sp.N2 < 11)
            base = _tse_r_unbiased(sp, sp.R1, m)
            res["excluded_2_to_10"] = {"n": int(m.sum()), "tse_r_unbiased": {
                n: _tse_r_unbiased(sp, rp.get(n, np.sin(d) ** 2), m) / base for n, d in pr.items()}}
        elif k == 7:
            b = self.m.get("base_2005", {})
            res = {grp: {n: v["twse"] for n, v in b.get(grp, {}).items()} for grp in ("all", "nonpitchers", "pitchers")}
        elif k == 8:
            prevs = [_prev_map(self.df, s - 1) for s in TRAIN]
            p = _gbm_fit((g, [self.sp[s] for s in TRAIN], self.sp[2005], dict(prevs=prevs,
                                                                               test_prev=_prev_map(self.df, 2004))))
            res["gbm_with_previous_season"] = {"tse": self._star(sp, p)}
            ests = {lab: np.array([est.eb_mm(self.sp[s].X1[self.sp[s].pitcher == kk],
                                             self.sp[s].s2[self.sp[s].pitcher == kk])[1:] for s in TRAIN])
                    for lab, kk in (("nonpitchers", False), ("pitchers", True))}
            d = np.empty(len(sp))
            for lab, kk in (("nonpitchers", False), ("pitchers", True)):
                mu, t2 = ests[lab].mean(axis=0)
                m = sp.pitcher == kk
                d[m] = mu + t2 / (t2 + sp.s2[m]) * (sp.X1[m] - mu)
                res[f"ebmm_g_history_{lab}"] = {"mu": float(mu), "tau2": float(t2)}
            res["ebmm_g_history"] = {"tse": self._star(sp, d)}
            p3 = _gbm_fit((g, [self.sp[s] for s in (2002, 2003, 2004)], sp, {}))
            res["gbm_3_seasons"] = {"tse": self._star(sp, p3)}
            res["gbm_9_seasons"] = ref.get("gbm", {}).get("tse")
            res["ebmm_g_2005_only"] = ref.get("ebmm_g", {}).get("tse")
        elif k == 9:
            a, loso = self.ridge_alpha()
            res["ridge"] = {"alpha": a, "loso_mean": loso,
                            "tse": self._star(sp, gbm.ridge_fit_predict(a, [self.sp[s] for s in TRAIN], sp))}
            F = gbm.features(sp)[0]
            vidx = np.nonzero(sp.V)[0]
            pred = sp.X1.copy()
            for tr, te in KFold(10, shuffle=True, random_state=SEED).split(vidx):
                fit = [gbm.model(g, s).fit(F[vidx[tr]], sp.X2[vidx[tr]]) for s in range(5)]
                pred[vidx[te]] = np.mean([f.predict(F[vidx[te]]) for f in fit], axis=0)
            res["gbm_crossfit_within_2005"] = {"tse": self._star(sp, pred),
                                               "note": "uses other batters' 2005 second-half results"}
            res["gbm_nine_previous_seasons"] = ref.get("gbm", {}).get("tse")
        elif k == 10:
            for lab, m in (("all", np.ones(len(sp), bool)), ("nonpitchers", ~sp.pitcher), ("pitchers", sp.pitcher)):
                s = sp.take(np.nonzero(m)[0])
                p2, r2, q2 = arms.predict(s, ("naive", "ebmm", "ebmm1"))
                t = metrics.table(s, p2, r2, s.V)
                res[lab] = {n: {**t[n], **q2.get(n, {})} for n in ("ebmm", "ebmm1")}
                _, _, t1 = est.eb_mm(s.X1, s.s2, one_step=True)
                mu_w = est.wmean(s.X1, s.s2)
                d = mu_w + t1 / (t1 + s.s2) * (s.X1 - mu_w)
                res[lab]["post_hoc_one_step_tau2_weighted_centre"] = metrics.table(s, {"naive": s.X1, "x": d}, {},
                                                                                   s.V)["x"]
            for key, s in (("table4", data.split(self.df, 2005, "month1")),
                           ("table5", data.split(self.df, 2005, "five", min1=26, nonpitchers=True))):
                p2, r2, _ = arms.predict(s, ("naive", "ebmm", "ebmm1"))
                res[key] = {n: v["tse"] for n, v in metrics.table(s, p2, r2, s.V).items() if n != "naive"}
        self.m.setdefault("ablations", {})[str(k)] = res
        self.save()
        log(f"ablation {k}: done")

    @staticmethod
    def _star(sp, d):
        return gbm._tse_star(sp, d)

    def ridge_alpha(self) -> tuple[float, float]:
        """Ridge penalty chosen by leave-one-season-out TSE* on 1996 to 2004, and its score."""
        train = [self.sp[s] for s in TRAIN]
        alphas = np.logspace(-3, 3, 20)
        scores = [float(np.mean([gbm._tse_star(t, gbm.ridge_fit_predict(a, train[:i] + train[i + 1:], t))
                                 for i, t in enumerate(train)])) for a in alphas]
        i = int(np.argmin(scores))
        return float(alphas[i]), scores[i]

    def judge_checks(self):
        """Open checks of the verified pass (README > Checks after the verified pass): ridge against the boosted model
        in the 15 test seasons (nine previous seasons each), and the Monte Carlo unweighted risk of JS-G and pooled
        James-Stein against the MLE at each season's N1."""
        a, loso = self.ridge_alpha()
        T = pd.read_csv(self.out / "seasons.csv", index_col="season").loc[list(TEST)]
        ridge = pd.Series({s: self._star(self.sp[s], gbm.ridge_fit_predict(a, [self.sp[t] for t in range(s - 9, s)],
                                                                            self.sp[s])) for s in TEST})
        res = {"ridge": {"alpha": a, "loso_mean": loso, "tse": {str(s): float(v) for s, v in ridge.items()},
                         "mean_2005_2019": float(ridge.mean()), "gbm_mean_2005_2019": float(T["gbm"].mean())}}
        for other in ("gbm", "js_g", "ebmm_g"):
            d = ridge - T[other]
            t = self.t_interval(d)
            t.pop("wins_js_g_or_js")
            res["ridge"][f"ridge_minus_{other}"] = {**t, "ridge_better_seasons": int((d < 0).sum())}
        log(f"Monte Carlo risk: {self.reps['mc']} draws in each of {len(data.SEASONS)} seasons")
        mc = {str(s): checks.mc_risk(self.sp[s], self.reps["mc"], SEED + s) for s in data.SEASONS}
        summ = {}
        for noise in ("binomial", "normal"):
            for rule in ("js_g", "js"):
                v = [mc[str(s)][noise][rule] for s in data.SEASONS]
                summ[f"{noise}_{rule}"] = {"ratio_range": [min(x["ratio"] for x in v), max(x["ratio"] for x in v)],
                                           "min_gain_over_se": min(x["gain_mean"] / x["gain_se"] for x in v),
                                           "max_share_draws_losing": max(x["share_draws_losing"] for x in v),
                                           "below_mle_all_seasons": all(x["gain_mean"] > 3 * x["gain_se"] for x in v)}
        res["mc_risk"] = {"draws": self.reps["mc"], "summary": summ, "per_season": mc}
        self.m["judge_checks"] = res
        self.save()
        log("ridge minus boosted model, 2005 to 2019: {:.4f}; Monte Carlo ratio JS-G / MLE (binomial) {:.3f} to {:.3f}"
            .format(res["ridge"]["ridge_minus_gbm"]["mean"], *summ["binomial_js_g"]["ratio_range"]))


def _tse_r_unbiased(sp, rt, m):
    return float(np.sum((sp.R2[m] - rt[m]) ** 2) - np.sum(sp.R2[m] * (1 - sp.R2[m]) / (sp.N2[m] - 1)))


def _prev_map(df, season) -> dict:
    d = df[df["season"] == season]
    ab = d[[f"AB{b}" for b in data.BINS]].sum(axis=1).to_numpy()
    h = d[[f"H{b}" for b in data.BINS]].sum(axis=1).to_numpy()
    return dict(zip(d["id"], zip(ab, h)))


def _loso_task(args):
    params, train = args
    return gbm.loso(params, train, seed=SEED)


def _gbm_fit(args):
    params, train, test, kw = args
    return gbm.fit_predict(params, train, test, **kw)[0]


def _gbm_season_task(args):
    """Fit on the nine previous seasons (5 seeds) and the conformal calibration: fit on the first eight, residuals on
    the ninth held out of that fit."""
    params, sp10, kw = args
    train, test = sp10[:9], sp10[9]
    pred, per = gbm.fit_predict(params, train, test, **kw)
    cal, _ = gbm.fit_predict(params, train[:8], train[8], **kw)
    res = (train[8].X2 - cal)[train[8].V]
    cov = {}
    for lv in (0.8, 0.9):
        q = gbm.conformal_halfwidth(res, lv)
        cov[f"{lv:.2f}"] = float(np.mean(np.abs(test.X2 - pred)[test.V] <= q))
    return {"pred": pred, "seed_tse": [gbm._tse_star(test, p) for p in per], "coverage": cov}


def targets(m: dict) -> pd.DataFrame:
    rows = []

    def add(claim, metric, rule, target, rep, tol, match=None):
        if match is None:
            match = None if rep is None else bool(abs(rep - target) <= tol + 1e-12)
        rows.append({"claim": claim, "metric": metric, "rule": rule, "target": target, "reproduced": rep,
                     "tolerance": tol, "match": match})

    b = m.get("base_2005")
    if b:
        A = b["all"]
        for r, t in (("mean", 0.852), ("ebmm", 0.593), ("ebml", 0.902), ("npeb", 0.508), ("hb", 0.884), ("js", 0.525)):
            add("C1", "TSE*", r, t, A[r]["tse"], TOL[tclass(r)])
        for r, t in zip(("mean", "ebmm", "ebml", "npeb", "hb", "js"), (0.887, 0.606, 0.925, 0.509, 0.905, 0.540)):
            add("C2", "TSE*_R", r, t, A[r]["tse_r"], TOL[tclass(r)])
        for r, t in zip(("mean", "wmean", "ebmm", "ebml", "npeb", "hb", "js"),
                        (1.120, 0.741, 0.626, 0.607, 0.560, 0.600, 0.502)):
            add("C2", "TWSE*", r, t, A[r]["twse"], TOL[tclass(r)])
        tw = {r: A[r]["twse"] for r in ("mean", "wmean", "ebmm", "ebml", "npeb", "hb", "js")}
        add("C2", "TWSE* lowest", "js", 1, float(min(tw, key=tw.get) == "js"), 0)
        seven = {r: A[r]["tse"] for r in arms.SEVEN}
        order = sorted(seven, key=seven.get)
        ok = order[-1] == "naive" and set(order[:3]) == {"npeb", "js", "ebmm"}
        add("C1", "ranking", ">".join(order), 1, float(ok), 0, ok)
        c3 = {"nonpitchers": {"tse": (0.378, 0.387, 0.398, 0.372, 0.391, 0.359),
                              "twse": (0.607, 0.561, 0.494, 0.477, 0.527, 0.473, 0.469)},
              "pitchers": {"tse": (0.127, 0.129, 0.117, 0.212, 0.128, 0.164),
                           "twse": (0.262, 0.262, 0.191, 0.180, 0.266, 0.190, 0.226)}}
        for grp, cols in c3.items():
            G = b[grp]
            for r, t in zip(("gmean", "ebmm_g", "ebml_g", "npeb_g", "hb_g", "js_g"), cols["tse"]):
                add(f"C3 {grp}", "TSE*", r, t, G[r]["tse"], TOL[tclass(r)])
            for r, t in zip(("gmean", "gwmean", "ebmm_g", "ebml_g", "npeb_g", "hb_g", "js_g"), cols["twse"]):
                add(f"C3 {grp}", "TWSE*", r, t, G[r]["twse"], TOL[tclass(r)])
        w = b["naive_tse_hat"]
        for i, r in enumerate(("gmean", "ebmm_g", "ebml_g", "npeb_g", "hb_g", "js_g")):
            der = (c3["nonpitchers"]["tse"][i] * w["nonpitchers"] + c3["pitchers"]["tse"][i] * w["pitchers"]) / \
                  (w["nonpitchers"] + w["pitchers"])
            add("C3 all (derived)", "TSE*", r, round(der, 4), A[r]["tse"], TOL[tclass(r)])
    if "u1" in m:
        d = m["u1"]["diff"]
        js = m["base_2005"]["all"]["js"]["tse"]
        key_ok = d["naive-js"]["interval"][0] > 0 and d["mean-js"]["interval"][0] > 0
        add("C1 key", "D_naive 90% interval", "js", 0.475, d["naive-js"]["mean"], 0,
            d["naive-js"]["interval"][0] > 0)
        add("C1 key", "D_mean 90% interval", "js", 0.327, d["mean-js"]["mean"], 0, d["mean-js"]["interval"][0] > 0)
        add("C1 key", "key claim (value and intervals)", "js", 0.525, js, 0.015, key_ok and abs(js - 0.525) <= 0.015)
    if "c4" in m:
        for key, tg in (("table4", (0.250, 0.240, 0.169, 0.218)), ("table5", (0.955, 0.904, 0.944, 0.808))):
            for r, t in zip(("mean", "ebmm", "npeb", "js"), tg):
                add(f"C4 {key}", "TSE*", r, t, m["c4"][key]["tse"][r], TOL[tclass(r)])
    if "c5" in m:
        c = m["c5"]
        add("C5", "TSE MLE", "naive", 17.56, c["tse_mle"], 0.05)
        add("C5", "TSE JS", "js", 5.01, c["tse_js"], 0.05)
        add("C5", "efficiency", "js", 3.50, c["efficiency"], 0.05)
        add("C5", "closer under JS", "js", 15, c["closer_under_js"], 0,
            c["closer_under_js"] == 15 and c["worse_under_js"] == ["Clemente", "Swoboda", "E. Rodriguez"])
        add("C5", "grand mean", "-", -3.275, c["xbar"], 0.005)
        add("C5", "(k-3)/V", "-", 0.791, c["shrinkage_factor"], 0.003)
    if "u2" in m:
        u = m["u2"]["mean"]
        for r, t in (("js", 0.543), ("js_g@p", 0.239), ("js_g@np", 0.234)):
            add("C6", "TSE* mean over reshuffles", r, t, u[r], 0.020)
    if "seasons" in m:
        c7 = m["seasons"]["c7"]
        add("C7", "naive worst of seven", "naive", 24, c7["naive_worst_seasons"], 0, c7["naive_worst_all"])
        add("C7", "TSE*[mean] < 1", "mean", 24, c7["mean_below_1_seasons"], 0, c7["mean_below_1_all"])
        c8 = m["seasons"]["c8"]
        add("C8", f"mean TSE*[B] - TSE*[JS-G], B = {c8['B']}", c8["B"], 0, c8["decision"]["mean"], 0,
            c8["reading"])
    return pd.DataFrame(rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--part", default="all", choices=["all", "ablations", *PARTS])
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args(argv)
    run = Run(a.smoke, a.jobs)
    run.m["environment"] = {"python": sys.version.split()[0], "platform": platform.platform(),
                            "processor": platform.processor(), "cpu_count": os.cpu_count(), "jobs": a.jobs,
                            **{p: version(p) for p in ("numpy", "pandas", "scipy", "scikit-learn")}}
    run.m["data"] = {"derived_sha256": json.loads((data.CASE / "results" / "derived_sha256.json").read_text())
                     if (data.CASE / "results" / "derived_sha256.json").exists() else None}
    parts = PARTS if a.part == "all" else [p for p in PARTS if p.startswith("ablation")] \
        if a.part == "ablations" else [a.part]
    for p in parts:
        t0 = time.time()
        log(f"part {p}")
        if p == "base":
            run.base()
        elif p == "seasons":
            run.seasons()
        elif p == "judge_checks":
            run.judge_checks()
        else:
            run.ablation(int(p.removeprefix("ablation")))
        run.m.setdefault("timing_s", {})[p] = round(time.time() - t0, 1)
        run.save()
        log(f"part {p}: {time.time() - t0:.0f} s")
    t = targets(run.m)
    t.to_csv(run.out / "targets.csv", index=False, float_format="%.4f")
    print(t.to_string(index=False))


if __name__ == "__main__":
    main()
