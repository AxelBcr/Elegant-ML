"""Look-ahead guard: everything an arm uses at forecast origin o is unchanged when demand (and price) from day o
onwards is replaced by other values."""

import numpy as np
import pandas as pd

from inventory_sde_vs_xgboost_cqr import pipeline_a
from inventory_sde_vs_xgboost_cqr.arms import BModel, Context
from inventory_sde_vs_xgboost_cqr.baselines import BS_SAFETY_WIDE, BS_SLOPE_WIDE, same_weekday_sums, tune_base_stock
from inventory_sde_vs_xgboost_cqr.data import extend_calendar
from inventory_sde_vs_xgboost_cqr.env import order_up_to, simulate
from inventory_sde_vs_xgboost_cqr.features import Features
from inventory_sde_vs_xgboost_cqr.hurdle import HurdleModel
from inventory_sde_vs_xgboost_cqr.quantiles import LEVELS
from inventory_sde_vs_xgboost_cqr.sde import seasonal_design

N_DAYS, J, O = 200, 4, 150


def histories():
    days = pd.date_range("2010-01-04", periods=2 * N_DAYS)
    dates = days[days.day_of_week != 5][:N_DAYS]
    rng = np.random.default_rng(0)
    demand = np.where(rng.random((N_DAYS, J)) < 0.6, rng.lognormal(3, 1, (N_DAYS, J)).round(), 0.0)
    price = np.where(demand > 0, rng.uniform(1, 3, (N_DAYS, J)), np.nan)
    future = demand.copy()
    future[O:] = rng.integers(1000, 5000, (N_DAYS - O, J))
    price_future = price.copy()
    price_future[O:] = 99.0
    return dates, (demand, price), (future, price_future)


def outputs(dates, demand, price, monkeypatch):
    """Every quantity a policy reads at origin O, for one demand history."""
    cal = extend_calendar(dates, pipeline_a.HL)
    rho = np.random.default_rng(1).beta(38, 2, N_DAYS)
    sums = same_weekday_sums(demand, dates)
    scale = demand[:120].mean(0)
    out = {"sums": sums[O]}
    out["base_stock"] = np.array(tune_base_stock(demand, sums, rho[None], 120, rho[None, :120].mean(1), 1.0, 19.0, 0.0,
                                                 BS_SAFETY_WIDE[::4], BS_SLOPE_WIDE[::8], end=O))
    feats = Features(demand, price, cal)
    out["features"] = feats.design(np.array([O]), pipeline_a.HORIZONS)[0]
    c = Context(demand, cal, 120, [O], scale, rho[None], sums, dict(n_harm=1, weekday=True))
    z = np.random.default_rng(2).standard_normal((J, 50, pipeline_a.HL, 3))
    bm = BModel(c, rho, "em")
    bm.update(O)
    out["B_paths"] = bm.paths(O, z)
    out["B_quantiles"] = bm.demand_quantiles(O, LEVELS)
    hm = HurdleModel(demand, rho, seasonal_design(cal, 1, True), [O], 50, 3)
    hm.update(O)
    out["hurdle_paths"] = np.stack(hm.paths(O, z, pipeline_a.HL))
    out["hurdle_quantiles"] = hm.demand_quantiles(O, LEVELS, pipeline_a.H)
    monkeypatch.setattr(pipeline_a, "_F", feats)
    monkeypatch.setattr(pipeline_a, "_SCALE", scale)
    params = dict(max_depth=2, learning_rate=0.3, n_estimators=3, min_child_weight=1.0)
    fit = pipeline_a._fit_job(pipeline_a.monthly_jobs("multi", params, list(LEVELS), [O], N_DAYS)[0])
    grid, _ = pipeline_a.calibrate([fit], [O], demand, scale, LEVELS)
    out["A_grid"] = grid[0]
    qt = pipeline_a._fit_job(pipeline_a.monthly_jobs("cum", params, [0.95], [O], N_DAYS, cal=False)[0])
    out["quantile_at_tau"] = qt["test"][0]
    env = simulate(lambda t, net, tr: order_up_to(np.full(J, 300.0), net, tr, 0.9), demand, np.full((N_DAYS, J), 0.9),
                   np.full(J, 300.0), 1.0, 19.0, 0.0)
    out["orders"] = env.orders[:O + 1]
    return out


def test_no_arm_reads_demand_at_or_after_the_origin(monkeypatch):
    dates, past, future = histories()
    a, b = outputs(dates, *past, monkeypatch), outputs(dates, *future, monkeypatch)
    for k in a:
        np.testing.assert_array_equal(a[k], b[k], err_msg=k)
    assert not np.array_equal(past[0][O:], future[0][O:])
