"""The full experiment: python -m inventory_sde_vs_xgboost_cqr.run [--part PART] [--smoke].

PART: base (the comparison, C1 to C3, ablations 0 and 2; writes results/metrics.json), ablation1, ablation3 ..
ablation7, variants, added (the arms added after the results at Axel's request; writes results/added.json and
needs the base part), or all (the default: base, every ablation, the variants, then added).  Expensive steps (tuning,
XGBoost fits, base arms) are cached in data/ so later parts reuse them.  --smoke runs 2 trials and 2 seeds into
data/smoke/ to check the code end to end.
"""

import argparse
import json
import os
import platform
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from .data import extend_calendar, load
from .env import L
from .fetch import CASE, DATA

PARTS = ["base", "ablation1", "ablation3", "ablation4", "ablation5", "ablation6", "ablation7", "variants", "added"]
BASE = dict(h=1.0, b=19.0, K=0.0, constant_yield=False)
VARIANTS = {"b=4": dict(BASE, b=4.0), "b=99": dict(BASE, b=99.0), "K=10": dict(BASE, K=10.0),
            "K=50": dict(BASE, K=50.0), "constant yield": dict(BASE, constant_yield=True)}
ARM_A = {"kind": "scen", "demand": "A", "yield": "A"}
ARM_B = {"kind": "scen", "demand": "B", "yield": "B"}
BASE_ARMS = {"seasonal naive": {"kind": "sn"}, "base-stock": {"kind": "bs"}, "quantile at tau*": {"kind": "qt"},
             "A": ARM_A, "B": ARM_B, "A+Y": dict(ARM_A, **{"yield": "B"}, metrics=False)}
ABLATIONS = {
    1: {"A copula": dict(ARM_A, copula=True), "A Schaake": dict(ARM_A, schaake=True),
        "B shuffled": dict(ARM_B, shuffle=True), "A path decision": dict(ARM_A, decision="path"),
        "B path decision": dict(ARM_B, decision="path")},
    3: {"A 9 levels": dict(ARM_A, grid="A9"), "A 99 levels": dict(ARM_A, grid="A99"),
        "A clamped tail": dict(ARM_A, tail="clamp"), "A no rearrangement": dict(ARM_A, grid="A_norearr")},
    4: {"A no CQR": dict(ARM_A, grid="A_nocqr"), "A two-sided CQR": dict(ARM_A, grid="A_2s"),
        "A ACI": dict(ARM_A, grid="A_aci")},
    5: {"B diagonal": dict(ARM_B, diagonal=True), "B3": dict(ARM_B, b3=True)},
    6: {"B h=1": dict(ARM_B, scheme="em1"), "B exact": dict(ARM_B, scheme="exact"),
        "A scaled": dict(ARM_A, scale_a=True)},
    7: {"A S=100": dict(ARM_A, S=100), "A S=10000": dict(ARM_A, S=10000), "B S=100": dict(ARM_B, S=100),
        "B S=10000": dict(ARM_B, S=10000)},
}
ADDED = {"base-stock wide": {"kind": "bs", "grid": "wide"},
         "base-stock wide monthly": {"kind": "bs", "grid": "wide", "monthly": True},
         "B-hurdle": {"kind": "scen", "demand": "hurdle", "yield": "hurdle"}}
LEVELS9 = np.round(np.arange(0.1, 0.91, 0.1), 2)
LEVELS99 = np.round(np.arange(0.01, 0.995, 0.01), 2)
T0 = time.time()


def log(msg):
    print(f"[{time.time() - T0:7.0f} s] {msg}", flush=True)


class Run:
    def __init__(self, smoke: bool):
        self.smoke = smoke
        self.work = DATA / "smoke" if smoke else DATA
        self.work.mkdir(parents=True, exist_ok=True)
        os.environ["INVENTORY_WORK"] = str(self.work)  # read by the worker processes
        self.results = self.work / "results" if smoke else CASE / "results"
        self.results.mkdir(parents=True, exist_ok=True)
        self.n_seeds = 2 if smoke else 20
        self.n_trials = 2 if smoke else 30
        self.n_boot_c3 = 20 if smoke else 200
        from . import arms, pipeline_a, stats  # after INVENTORY_WORK is set
        self.arms, self.pa, self.st = arms, pipeline_a, stats
        self.metrics_file = self.results / "metrics.json"
        self.metrics = json.loads(self.metrics_file.read_text()) if self.metrics_file.exists() else {}

    def cached(self, name, make):
        path = self.work / name
        if path.exists():
            return pd.read_pickle(path)
        obj = make()
        pd.to_pickle(obj, path)
        return obj

    def save_metrics(self):
        self.metrics_file.write_text(json.dumps(self.metrics, indent=1, default=float))

    def prepare(self):
        from .baselines import same_weekday_sums
        from .supply import disruption_probability, simulate_yield

        s = load()
        self.sales = s
        self.n_days, self.J = s.demand.shape
        cal = extend_calendar(s.dates, self.pa.HL)
        month = pd.Series(np.arange(self.n_days), index=s.dates)
        self.starts = [int(v) for v in month[s.dates > "2011-05-31"].groupby(lambda d: (d.year, d.month)).first()]
        self.scale = s.demand[:s.n_train].mean(0)
        p = disruption_probability(s.dates, s.demand.sum(1), s.n_train)
        rho, regime = zip(*(simulate_yield(seed, p) for seed in range(20)))
        self.rho, self.regime = np.array(rho)[:self.n_seeds], np.array(regime)[:self.n_seeds]
        ctx_file = self.work / "context.pkl"
        self.ctx = pd.read_pickle(ctx_file) if ctx_file.exists() else self.arms.Context(
            s.demand, cal, s.n_train, self.starts, self.scale, self.rho, same_weekday_sums(s.demand, s.dates),
            b_config={})
        self.save_context()
        self.metrics.setdefault("data", {}).update(
            cleaning=s.log, skus=s.skus, n_trading_days=self.n_days, n_train=s.n_train,
            test=[str(s.dates[s.n_train].date()), str(s.dates[-1].date())], month_origins=self.starts,
            training_mean_demand=self.scale.round(2).tolist(),
            disrupted_share_train=float(self.regime[:, :s.n_train].mean()),
            disrupted_share_test=float(self.regime[:, s.n_train:].mean()),
            mean_yield_train=float(self.rho[:, :s.n_train].mean()), mean_yield_test=float(self.rho[:, s.n_train:].mean()))

    def save_context(self):
        pd.to_pickle(self.ctx, self.work / "context.pkl")

    def tune_b(self):
        path = self.work / "tune_B.json"
        if not path.exists():
            configs = [dict(n_harm=k, weekday=w) for k in (1, 2, 3) for w in (True, False)]
            jobs = [dict(cfg, seed=s) for cfg in configs for s in range(self.n_seeds)]
            with ProcessPoolExecutor(self.pa.WORKERS) as ex:
                losses = np.array(list(ex.map(self.arms.b_cv_job, jobs))).reshape(len(configs), self.n_seeds).mean(1)
            best = configs[int(np.argmin(losses))]
            path.write_text(json.dumps(dict(best=best, trials=[dict(c, cv_loss=float(l))
                                                               for c, l in zip(configs, losses)]), indent=1))
            log(f"B design chosen by CV: {best}")
        self.metrics.setdefault("tuning", {})["B"] = json.loads(path.read_text())
        self.ctx.b_config = self.metrics["tuning"]["B"]["best"]
        self.save_context()

    def xgb(self, tune_specs, fit_specs):
        """Tune (random search, CV) then fit monthly, for several XGBoost models in one process pool.

        tune_specs: name -> dict(kind, levels, tau); fit_specs: name -> dict(tuned=name, kind, levels, cal)."""
        todo_t = {n: sp for n, sp in tune_specs.items() if not (self.work / f"tune_{n}.json").exists()}
        todo_f = {n: sp for n, sp in fit_specs.items() if not (self.work / f"fits_{n}.pkl").exists()}
        if not todo_t and not todo_f:
            return
        trials = self.pa.random_trials(self.n_trials)
        if self.smoke:
            trials = [dict(p, n_estimators=20) for p in trials]
        with self.pa.pool() as ex:
            futs = {n: [ex.submit(self.pa._cv_job, dict(kind=sp["kind"], params=p, levels=sp["levels"], tau=sp.get("tau")))
                        for p in trials] for n, sp in todo_t.items()}
            for n, fs in futs.items():
                losses = [f.result() for f in fs]
                best = trials[int(np.argmin(losses))]
                (self.work / f"tune_{n}.json").write_text(json.dumps(dict(
                    best=best, trials=[dict(p, cv_loss=l) for p, l in zip(trials, losses)]), indent=1))
                log(f"tuned {n}: {best}, CV loss {min(losses):.4f}")
            futs = {}
            for n, sp in todo_f.items():
                params = json.loads((self.work / f"tune_{sp['tuned']}.json").read_text())["best"]
                jobs = self.pa.monthly_jobs(sp["kind"], params, sp["levels"], self.starts, self.n_days, sp["cal"])
                futs[n] = [ex.submit(self.pa._fit_job, j) for j in jobs]
            for n, fs in futs.items():
                pd.to_pickle([f.result() for f in fs], self.work / f"fits_{n}.pkl")
                log(f"fitted {n}")
        for n in tune_specs:
            self.metrics.setdefault("tuning", {})[n] = json.loads((self.work / f"tune_{n}.json").read_text())

    def qt_levels(self, taus):
        specs_t = {f"QT{tau}": dict(kind="cum", levels=[tau], tau=tau) for tau in taus}
        specs_f = {f"QT{tau}": dict(tuned=f"QT{tau}", kind="cum", levels=[tau], cal=False) for tau in taus}
        return specs_t, specs_f

    def set_qt(self, taus):
        for tau in taus:
            fits = pd.read_pickle(self.work / f"fits_QT{tau}.pkl")
            self.ctx.qt[round(tau, 4)] = np.concatenate([f["test"][:, :, 0, 0] for f in fits])
        self.save_context()

    def set_grids(self, names):
        from .quantiles import LEVELS

        fits = pd.read_pickle(self.work / "fits_A.pkl")
        d = self.sales.demand
        for name in names:
            if name in self.ctx.grids:
                continue
            if name == "A":
                g, corr = self.pa.calibrate(fits, self.starts, d, self.scale, LEVELS)
                self.ctx.corr = corr
                levels = LEVELS
            elif name == "A9":
                idx = np.searchsorted(LEVELS, LEVELS9)
                sub = [{k: v[..., idx] for k, v in f.items()} for f in fits]
                g, _ = self.pa.calibrate(sub, self.starts, d, self.scale, LEVELS9)
                levels = LEVELS9
            elif name == "A99":
                g, _ = self.pa.calibrate(pd.read_pickle(self.work / "fits_A99.pkl"), self.starts, d, self.scale, LEVELS99)
                levels = LEVELS99
            elif name == "A_norearr":
                g, _ = self.pa.calibrate(fits, self.starts, d, self.scale, LEVELS, rearr=False)
                levels = LEVELS
            elif name == "A_nocqr":
                g, _ = self.pa.calibrate(fits, self.starts, d, self.scale, LEVELS, mode="none")
                levels = LEVELS
            elif name == "A_2s":
                g, _ = self.pa.calibrate(fits, self.starts, d, self.scale, LEVELS, mode="two_sided")
                levels = LEVELS
            elif name == "A_aci":
                g = self.pa.adaptive_grids(fits, self.starts, d, self.scale, LEVELS)
                levels = LEVELS
            np.save(self.work / f"grid_{name}.npy", g)
            self.ctx.grids[name] = (f"grid_{name}.npy", list(map(float, levels)))
            log(f"grid {name} ready")
        self.save_context()

    def run_arms(self, specs, setting, tag):
        def make():
            jobs = [dict(name=n, seed=s, setting=setting, spec=sp) for n, sp in specs.items() for s in range(self.n_seeds)]
            out = {n: {"cost": [None] * self.n_seeds, "metrics": [None] * self.n_seeds, "info": [None] * self.n_seeds}
                   for n in specs}
            t = time.time()
            with ProcessPoolExecutor(self.pa.WORKERS) as ex:
                for r in ex.map(self.arms.run_job, jobs):
                    o = out[r["name"]]
                    o["cost"][r["seed"]] = r["cost"]
                    o["metrics"][r["seed"]] = r.get("metrics")
                    o["info"][r["seed"]] = r["info"]
            for o in out.values():
                o["cost"] = np.array(o["cost"])
                if o["metrics"][0] is not None:
                    o["metrics"] = {k: np.array([m[k] for m in o["metrics"]]) for k in o["metrics"][0]}
                else:
                    o["metrics"] = None
            log(f"arms {tag}: {len(jobs)} jobs in {time.time() - t:.0f} s")
            return out
        return self.cached(f"arms_{tag}.pkl", make)

    def summarize(self, res, sn_cost):
        st = self.st
        cost = res["cost"][:, L:]
        out = {"J_total": st.total_cost(cost), "gm_ratio_to_seasonal_naive": st.gm_ratio(cost, sn_cost)}
        m = res["metrics"]
        if m is not None:
            for k in ("c1", "pin_tau", "pin_tau_cum", "crps", "es"):
                out[k] = float(np.nanmean(m[k]))
            for k in ("cov80", "cov90"):
                out[k] = float(np.nanmean(m[k]))
                out[f"{k}_by_horizon"] = np.nanmean(m[k], axis=(0, 1, 2)).round(4).tolist()
            pit = m["pit_cum"][np.isfinite(m["pit_cum"])]
            out["pit_cum_hist"] = (np.histogram(pit, bins=10, range=(0, 1))[0] / len(pit)).round(4).tolist()
        return out

    def compare(self, x, y, idx):
        """J(x) - J(y) summed over SKUs (positive: y cheaper), with the gm ratio J(y)/J(x)."""
        return self.st.cost_difference(x["cost"][:, L:], y["cost"][:, L:], idx)

    def base(self):
        from .quantiles import C1_LEVELS, LEVELS

        self.tune_b()
        ts, fs = self.qt_levels([0.95])
        self.xgb({"A": dict(kind="multi", levels=list(C1_LEVELS)), **ts},
                 {"A": dict(tuned="A", kind="multi", levels=list(LEVELS), cal=True), **fs})
        self.set_qt([0.95])
        self.set_grids(["A"])
        res = self.run_arms(BASE_ARMS, BASE, "base")
        c3 = self.cached("c3.pkl", lambda: self.c3())
        self.base_stats(res, c3)
        self.save_metrics()
        self.base_outputs(res, c3)

    def c3(self):
        t = time.time()
        with ProcessPoolExecutor(self.pa.WORKERS) as ex:
            out = list(ex.map(self.arms.c3_job, [dict(sku=j, n_boot=self.n_boot_c3) for j in range(self.J)]))
        log(f"C3 bootstrap in {time.time() - t:.0f} s")
        return out

    def base_stats(self, res, c3):
        st = self.st
        n_test = res["A"]["cost"].shape[1]
        idx_cost = st.resample_indices(self.J, n_test - L)
        idx_fc = st.resample_indices(self.J, n_test, seed=1)
        sn = res["seasonal naive"]["cost"][:, L:]
        arms_out = {n: self.summarize(r, sn) for n, r in res.items()}
        c1 = st.mean_difference(res["A"]["metrics"]["c1"], res["B"]["metrics"]["c1"], idx_fc)
        c2 = self.compare(res["A"], res["B"], idx_cost)
        per_seed = (res["A"]["cost"][:, L:] - res["B"]["cost"][:, L:]).sum(axis=(1, 2))
        share_a = float(np.mean([r["c3a"] for r in c3]))
        share_b = float(np.mean([r["c3b"] for r in c3]))
        claims = {
            "C1": dict(loss_A=arms_out["A"]["c1"], loss_B=arms_out["B"]["c1"], diff_B_minus_A=c1["diff"],
                       ci90=c1["diff_ci"], match=c1["diff_ci"][0] > 0),
            "C2": dict(J_A=arms_out["A"]["J_total"], J_B=arms_out["B"]["J_total"], diff_A_minus_B=c2["diff"],
                       ci90=c2["diff_ci"], gm_ratio_B_over_A=c2["gm_ratio"], gm_ratio_ci90=c2["gm_ratio_ci"],
                       match=c2["diff_ci"][0] > 0, contradicted=c2["diff_ci"][1] < 0),
            "C3a": dict(share=share_a, match=share_a >= 0.8),
            "C3b": dict(share=share_b, match=share_b >= 0.8,
                        no_real_log=int(sum(not r["real_log"] for r in c3)),
                        median_half_life_slow=float(np.nanmedian([r["half_life"][0] for r in c3])),
                        median_half_life_fast=float(np.nanmedian([r["half_life"][-1] for r in c3])),
                        median_eig_slow=float(np.median([r["eig"][0] for r in c3])),
                        median_eig_fast=float(np.median([r["eig"][-1] for r in c3]))),
        }
        pairs = {}
        for x, y in [("A", "base-stock"), ("B", "base-stock"), ("A", "A+Y"), ("A+Y", "B"), ("A", "quantile at tau*"),
                     ("B", "quantile at tau*"), ("seasonal naive", "A"), ("seasonal naive", "B"),
                     ("seasonal naive", "base-stock")]:
            pairs[f"J({x}) - J({y})"] = self.compare(res[x], res[y], idx_cost)
        a, b = res["A"]["metrics"], res["B"]["metrics"]
        self.metrics["base"] = dict(
            setting=BASE, seeds=self.n_seeds, scenarios=1000, arms=arms_out, claims=claims, pairs=pairs,
            base_stock_seed0=res["base-stock"]["info"][0], b_fits_seed0=res["B"]["info"][0].get("b_fits"))
        self.metrics.setdefault("ablations", {})["0"] = dict(
            explanation="noise on small data", C2_ci90=c2["diff_ci"],
            C2_per_seed=dict(min=float(per_seed.min()), max=float(per_seed.max()),
                             positive_seeds=int((per_seed > 0).sum()), seeds=self.n_seeds))
        self.metrics["ablations"]["2"] = dict(
            explanation="loss at the wrong level",
            pinball_tau_step=dict(A=arms_out["A"]["pin_tau"], B=arms_out["B"]["pin_tau"],
                                  diff_B_minus_A=st.mean_difference(a["pin_tau"], b["pin_tau"], idx_fc)),
            pinball_tau_cum=dict(A=arms_out["A"]["pin_tau_cum"], B=arms_out["B"]["pin_tau_cum"],
                                 diff_B_minus_A=st.mean_difference(a["pin_tau_cum"], b["pin_tau_cum"], idx_fc)),
            quantile_at_tau=dict(J=arms_out["quantile at tau*"]["J_total"],
                                 vs_A=pairs["J(A) - J(quantile at tau*)"], vs_B=pairs["J(B) - J(quantile at tau*)"]))
        self.metrics["c3_summary"] = dict(n_boot=self.n_boot_c3, seed=0)
        for k, v in claims.items():
            log(f"{k}: {v}")

    def base_outputs(self, res, c3):
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        arms_out = self.metrics["base"]["arms"]
        rows = [dict(arm=n, **{k: v for k, v in a.items() if not isinstance(v, list)}) for n, a in arms_out.items()]
        pd.DataFrame(rows).to_csv(self.results / "base_arms.csv", index=False, float_format="%.5g")
        per_sku = pd.DataFrame({n: r["cost"][:, L:].sum(1).mean(0) for n, r in res.items()}, index=self.sales.skus)
        per_sku.index.name = "sku"
        per_sku.to_csv(self.results / "base_cost_per_sku.csv", float_format="%.1f")
        pd.DataFrame([dict(sku=self.sales.skus[r["sku"]], amplitude=r["amplitude"], amplitude_lo=r["amplitude_ci"][0],
                           amplitude_hi=r["amplitude_ci"][1], c3a=r["c3a"], eig1=r["eig"][0], eig2=r["eig"][1],
                           eig1_lo=r["eig_ci"][0][0], eig1_hi=r["eig_ci"][0][1], eig2_lo=r["eig_ci"][1][0],
                           eig2_hi=r["eig_ci"][1][1], real_log=r["real_log"], c3b=r["c3b"],
                           half_life1=r["half_life"][0], half_life2=r["half_life"][1]) for r in c3]
                     ).to_csv(self.results / "c3_per_sku.csv", index=False, float_format="%.4g")
        cov = {f"{n} {k}": arms_out[n][f"{k}_by_horizon"] for n in ("A", "B") for k in ("cov80", "cov90")}
        pd.DataFrame(cov, index=pd.Index(range(1, len(cov["A cov80"]) + 1), name="horizon")).to_csv(
            self.results / "coverage_by_horizon.csv", float_format="%.4f")
        fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
        names = list(arms_out)
        ax[0].barh(names, [arms_out[n]["gm_ratio_to_seasonal_naive"] for n in names], color="0.5")
        ax[0].axvline(1, color="k", lw=0.8)
        ax[0].set_xlabel("geometric-mean cost ratio to seasonal naive")
        ax[0].invert_yaxis()
        ax[1].hist([r["eig"][-1] for r in c3], bins=20, color="0.5")
        ax[1].set_xlabel("smaller eigenvalue of A (demand), training fit")
        for n in ("A", "B"):
            ax[2].plot(np.linspace(0.05, 0.95, 10), arms_out[n]["pit_cum_hist"], marker="o", label=n)
        ax[2].axhline(0.1, color="k", lw=0.8)
        ax[2].set_xlabel("PIT of (L + 1)-day demand (10 bins)")
        ax[2].legend()
        fig.tight_layout()
        fig.savefig(self.results / "base_summary.png", dpi=110)
        plt.close(fig)

    def ablation(self, k):
        from .quantiles import LEVELS

        t = time.time()
        base = pd.read_pickle(self.work / "arms_base.pkl")
        if k == 3:
            self.xgb({}, {"A99": dict(tuned="A", kind="multi", levels=list(LEVELS99), cal=True)})
            self.set_grids(["A9", "A99", "A_norearr"])
        if k == 4:
            self.set_grids(["A_nocqr", "A_2s", "A_aci"])
        res = self.run_arms(ABLATIONS[k], BASE, f"ablation{k}")
        st = self.st
        n_test = base["A"]["cost"].shape[1]
        idx_cost = st.resample_indices(self.J, n_test - L)
        idx_fc = st.resample_indices(self.J, n_test, seed=1)
        sn = base["seasonal naive"]["cost"][:, L:]
        out = {}
        for name, r in res.items():
            own, other = ("A", "B") if ABLATIONS[k][name]["demand"] == "A" else ("B", "A")
            row = self.summarize(r, sn)
            row[f"J({own}) - J(arm)"] = self.compare(base[own], r, idx_cost)
            if own == "A":
                row["J(arm) - J(B)"] = self.compare(r, base["B"], idx_cost)
            else:
                row["J(A) - J(arm)"] = self.compare(base["A"], r, idx_cost)
            if r["metrics"] is not None:
                row["es_arm_minus_" + own] = st.mean_difference(base[own]["metrics"]["es"], r["metrics"]["es"], idx_fc)
            if r["info"][0].get("b_fits"):
                row["b_fits_seed0"] = [{k: v for k, v in f.items() if k != "unstable_skus"} for f in r["info"][0]["b_fits"]]
                bad = sorted({j for inf in r["info"] for f in inf["b_fits"] for j in f["unstable_skus"]})
                if bad:
                    keep = [j for j in range(self.J) if j not in bad]
                    sub = st.resample_indices(len(keep), n_test - L)
                    row["unstable_skus"] = [self.sales.skus[j] for j in bad]
                    row[f"stable SKUs: J({own}) - J(arm)"] = st.cost_difference(
                        base[own]["cost"][:, L:, keep], r["cost"][:, L:, keep], sub)
            out[name] = row
        self.metrics.setdefault("ablations", {})[str(k)] = dict(arms=out, seconds=round(time.time() - t))
        self.save_metrics()
        pd.DataFrame([dict(arm=n, **{c: v for c, v in r.items() if not isinstance(v, (list, dict))},
                           **{c: v["diff"] for c, v in r.items() if isinstance(v, dict) and "diff" in v},
                           **{c + " ci90": v["diff_ci"] for c, v in r.items() if isinstance(v, dict) and "diff_ci" in v})
                      for n, r in out.items()]).to_csv(self.results / f"ablation{k}.csv", index=False,
                                                       float_format="%.5g")

    def added(self):
        """Arms added after the results (2026-12-17): the base-stock arm on a wide grid, tuned once and refit
        monthly, and B-hurdle; compared with the base arms on the same seeds and bootstrap draws."""
        from .baselines import BS_SAFETY_WIDE, BS_SLOPE_WIDE

        t = time.time()
        base = pd.read_pickle(self.work / "arms_base.pkl")
        res = self.run_arms(ADDED, BASE, "added")
        st = self.st
        n_test = base["A"]["cost"].shape[1]
        idx_cost = st.resample_indices(self.J, n_test - L)
        idx_fc = st.resample_indices(self.J, n_test, seed=1)
        sn = base["seasonal naive"]["cost"][:, L:]
        exact_file = self.work / "arms_ablation6.pkl"
        exact = pd.read_pickle(exact_file)["B exact"] if exact_file.exists() else None
        out = {}
        for name, r in res.items():
            row = self.summarize(r, sn)
            for ref in ("A", "B", "base-stock"):
                row[f"J({ref}) - J(arm)"] = self.compare(base[ref], r, idx_cost)
            if name.startswith("base-stock"):
                a = np.array([[v["a_over_mean"] for v in inf["bs_tuned"].values()] for inf in r["info"]])
                c = np.array([[v["c"] for v in inf["bs_tuned"].values()] for inf in r["info"]])  # (seeds, refits, J)
                edge = ((np.isclose(a, BS_SAFETY_WIDE[0]) | np.isclose(a, BS_SAFETY_WIDE[-1])
                         | np.isclose(c, BS_SLOPE_WIDE[0]) | np.isclose(c, BS_SLOPE_WIDE[-1])))
                row["grid"] = dict(a=[BS_SAFETY_WIDE[0], BS_SAFETY_WIDE[-1], 0.25],
                                   c=[BS_SLOPE_WIDE[0], BS_SLOPE_WIDE[-1], 0.125], pairs=len(BS_SAFETY_WIDE) * len(BS_SLOPE_WIDE))
                row["picks"] = int(edge.size)
                row["edge_picks"] = int(edge.sum())
                row["skus_with_an_edge_pick"] = int(edge.any(axis=(0, 1)).sum())
                row["negative_c_picks"] = int((c < 0).sum())
                row["a_quantiles_5_50_95"] = np.percentile(a, [5, 50, 95]).tolist()
                row["c_quantiles_5_50_95"] = np.percentile(c, [5, 50, 95]).tolist()
                row["seed0"] = r["info"][0]["bs_tuned"]
            else:
                if exact is not None:
                    row["J(B exact) - J(arm)"] = self.compare(exact, r, idx_cost)
                for k in ("c1", "pin_tau", "pin_tau_cum"):
                    for ref in ("A", "B"):
                        row[f"{k}: arm minus {ref}"] = st.mean_difference(base[ref]["metrics"][k], r["metrics"][k], idx_fc)
                fits = r["info"][0]["hurdle_fits"]
                f0 = fits[0]
                summary = {}
                for k in ("phi_occ", "phi_size"):
                    v = np.array(f0[k])
                    summary[k] = dict(median=float(np.median(v)), q10_q90=np.percentile(v, [10, 90]).tolist(),
                                      at_lower_bound=int((v < 0.0011).sum()), at_upper_bound=int((v > 0.9899).sum()),
                                      median_half_life_days=float(np.median(np.log(2) / -np.log(v))))
                summary["v_size"] = dict(median=float(np.median(f0["v_size"])),
                                         q10_q90=np.percentile(f0["v_size"], [10, 90]).tolist())
                row["training_fit_seed0"] = dict(origin=f0["origin"], **summary, yield_ar=f0["yield_ar"])
                row["fits_seed0"] = fits
            out[name] = row
            log(f"{name}: J {row['J_total']:.0f}, J(A) - J(arm) {row['J(A) - J(arm)']['diff']:.0f} "
                f"{row['J(A) - J(arm)']['diff_ci']}")
        added = dict(note="arms added after the results at Axel's request (2026-12-17); targets, tolerances and the "
                          "verdict of results/metrics.json are unchanged", setting=BASE, seeds=self.n_seeds, arms=out,
                     seconds=round(time.time() - t))
        (self.results / "added.json").write_text(json.dumps(added, indent=1, default=float))
        pd.DataFrame([dict(arm=n, **{c: v for c, v in r.items() if not isinstance(v, (list, dict))},
                           **{c: v["diff"] for c, v in r.items() if isinstance(v, dict) and "diff" in v},
                           **{c + " ci90": v["diff_ci"] for c, v in r.items() if isinstance(v, dict) and "diff_ci" in v})
                      for n, r in out.items()]).to_csv(self.results / "added_arms.csv", index=False, float_format="%.5g")

    def variants(self):
        from .baselines import oracle_cost

        t = time.time()
        taus = sorted({round(v["b"] / (v["b"] + v["h"]), 4) for v in VARIANTS.values()} - {0.95})
        ts, fs = self.qt_levels(taus)
        self.xgb(ts, fs)
        self.set_qt(taus)
        out = {}
        for name, setting in VARIANTS.items():
            specs = dict(BASE_ARMS)
            if setting["constant_yield"]:
                specs.pop("A+Y")
            res = self.run_arms(specs, setting, f"variant_{name.replace(' ', '_').replace('=', '')}")
            n_test = res["A"]["cost"].shape[1]
            idx = self.st.resample_indices(self.J, n_test - L)
            sn = res["seasonal naive"]["cost"][:, L:]
            arms_out = {n: {k: v for k, v in self.summarize(r, sn).items() if k in ("J_total",
                        "gm_ratio_to_seasonal_naive")} for n, r in res.items()}
            v = dict(setting=setting, arms=arms_out, C2=self.compare(res["A"], res["B"], idx),
                     base_stock_vs_A=self.compare(res["A"], res["base-stock"], idx),
                     base_stock_vs_B=self.compare(res["B"], res["base-stock"], idx))
            if setting["K"] > 0:
                d = self.sales.demand[self.sales.n_train:]
                tau = setting["b"] / (setting["b"] + setting["h"])
                net0 = np.quantile(self.ctx.sums[self.sales.n_train], tau, axis=0)
                oracle = sum(oracle_cost(d[:, j], net0[j], setting["h"], setting["b"], setting["K"])
                             for j in range(self.J))
                v["arms"]["oracle"] = {"J_total": oracle}
            out[name] = v
            log(f"variant {name}: C2 {v['C2']['diff']:.0f} {v['C2']['diff_ci']}")
        self.metrics["variants"] = dict(settings=out, seconds=round(time.time() - t))
        self.save_metrics()
        rows = []
        for name, v in out.items():
            for arm, a in v["arms"].items():
                rows.append(dict(variant=name, arm=arm, **a))
        pd.DataFrame(rows).to_csv(self.results / "variants.csv", index=False, float_format="%.5g")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--part", default="all", choices=["all", *PARTS])
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args(argv)
    run = Run(args.smoke)
    import xgboost

    run.metrics["environment"] = dict(python=sys.version.split()[0], platform=platform.platform(),
                                      processor=platform.processor(), cpu_count=os.cpu_count(),
                                      numpy=np.__version__, pandas=pd.__version__, xgboost=xgboost.__version__)
    run.prepare()
    parts = PARTS if args.part == "all" else [args.part]
    for part in parts:
        log(f"part {part}")
        t = time.time()
        if part == "added":  # leaves results/metrics.json as the pre-registered run wrote it
            run.added()
            log(f"part {part} done in {time.time() - t:.0f} s")
            continue
        if part == "base":
            run.base()
        elif part == "variants":
            run.variants()
        else:
            run.ablation(int(part.removeprefix("ablation")))
        run.metrics.setdefault("timing_s", {})[part] = round(time.time() - t)
        run.save_metrics()
        log(f"part {part} done in {time.time() - t:.0f} s")


if __name__ == "__main__":
    main()
