"""The experiment, part by part: `python -m bin_packing_two_thresholds.run --part <part>`.

Each part writes results/<part>.json; `main` also writes the bins of every instance, results/bins_<law>.csv.
"""

import argparse
import json
import os

os.environ.setdefault("NUMBA_NUM_THREADS", "4")

import numpy as np  # noqa: E402

from . import draws, pack, rules  # noqa: E402
from .fetch import CASE, DATA  # noqa: E402

RESULTS = CASE / "results"
# a, the last banned hole, the order past the band. The listings of the source ban a < hole <= b for worst fit (b = 21)
# and a < hole < b for first fit (b = 24): the last banned hole is 21 and 23.
PUBLISHED = {"weibull": (1, 21, "worst"), "uniform": (5, 23, "first")}
FALLBACKS = ("first", "best", "worst")
GAMMAS, PENALTIES = (0, 0.5, 1, 2, 4), (0, 1, 4, 16, 64)


def two(instances, capacity, a, last, then, open_new=False):
    b = last if then == "worst" else last + 1

    def priority(item, rooms):
        return rules.two_thresholds(item, rooms, capacity, a, b, then)

    chosen = rules.open_new_when_all_banned(priority, capacity) if open_new else priority
    return pack.scan(instances, capacity, rules.table(chosen, capacity))


def weighted_squares(law, instances, capacity, gamma, penalty):
    weight = np.maximum(draws.share_up_to(law)[::-1], 1e-4) ** -float(gamma)
    return pack.squares(instances, capacity, weight, float(penalty))


def choose_weights(law):
    """The reviewer's baseline: the pair with the fewest bins on the development instances."""
    _, capacity, _ = draws.LAWS[law]
    instances = draws.draw(law, 100, split="development")
    return min(((g, p) for g in GAMMAS for p in PENALTIES),
               key=lambda pair: weighted_squares(law, instances, capacity, *pair).mean())


def rivals(law, instances, capacity, weights=None):
    """Every rival of the sheet, with the bins it uses on each instance; `weights` adds the reviewer's baseline."""
    out = {
        "BestFit": pack.scan(instances, capacity, rules.table(rules.best_fit, capacity)),
        "FirstFit": pack.scan(instances, capacity, rules.table(rules.first_fit, capacity)),
        "WorstFit": pack.scan(instances, capacity, rules.table(lambda i, r: rules.worst_fit(i, r, capacity), capacity)),
        "SumOfSquares": pack.squares(instances, capacity, np.ones(capacity + 1)),
    }
    if dead := draws.dead_ends(law):
        weight = np.ones(capacity + 1)
        weight[dead] = 1e18
        out["SumOfSquaresPrime"] = pack.squares(instances, capacity, weight)
    if weights:
        out["WeightedSquares"] = weighted_squares(law, instances, capacity, *weights)
    if law in draws.WEIBULL:
        own = rules.table(lambda i, r: rules.c14_own(i, r, capacity), capacity)
        out["c14"] = pack.scan(instances, capacity, own, minus_previous=True)
        out["EoH"] = pack.scan(instances, capacity, rules.table(rules.eoh, capacity))
    else:
        out["c12"] = pack.scan(instances, capacity, rules.table(rules.c12, capacity))
    return out


def gap(rule, rival, resamples=10_000):
    """100 x (1 - mean bins of the rule / mean bins of the rival), 95 % paired bootstrap over instances."""
    rng = np.random.default_rng(draws.SEED)
    n = len(rule)
    ratios = np.empty(resamples)
    for i in range(resamples):
        pick = rng.integers(0, n, n)
        ratios[i] = rule[pick].sum() / rival[pick].sum()
    low, high = np.percentile(100 * (1 - ratios), [2.5, 97.5])
    return {"gap": round(100 * (1 - rule.sum() / rival.sum()), 4), "low": round(low, 4), "high": round(high, 4),
            "fewer": round(float((rule < rival).mean()), 4), "equal": round(float((rule == rival).mean()), 4)}


def excess(bins, instances, capacity):
    """Per cent of bins above the lower bound, total size / capacity rounded up."""
    return round(100 * float(bins.mean() / np.ceil(instances.sum(1) / capacity).mean() - 1), 4)


def to_best_fit(bins, best_fit):
    """The source's summaries: per cent of bins saved against BestFit, mean and median over instances."""
    ratio = 100 * (1 - bins / best_fit)
    return {"mean_saved": round(float(ratio.mean()), 4), "median_saved": round(float(np.median(ratio)), 4)}


def summary(rule, others, instances, capacity, against=None):
    against = others["BestFit"] if against is None else against
    return {"rule": {"bins": float(rule.mean()), "excess": excess(rule, instances, capacity), **to_best_fit(rule, against)},
            "rivals": {k: {"bins": float(v.mean()), "excess": excess(v, instances, capacity), **to_best_fit(v, against),
                           **gap(rule, v)} for k, v in others.items()}}


def choose(law):
    """The setting with the fewest bins on 100 development instances, the grid, and the choice on 200 resamples of them."""
    _, capacity, _ = draws.LAWS[law]
    instances = draws.draw(law, 100, split="development")
    grid = [(a, last, then) for then in FALLBACKS for a in range(11) for last in range(a, 41)]
    bins = np.array([two(instances, capacity, *setting) for setting in grid])
    rng = np.random.default_rng(draws.SEED)
    again = [grid[bins[:, rng.integers(0, 100, 100)].mean(1).argmin()] for _ in range(200)]
    return grid[bins.mean(1).argmin()], [[*s, float(m)] for s, m in zip(grid, bins.mean(1))], again


def part_setup():
    sets = json.loads((DATA / "instances.json").read_text(encoding="utf-8"))
    out = {}
    for name, law, want in (("Weibull 5k", "weibull", {"BestFit": 2067.0, "c14": 2001.4}),
                            ("OR3", "uniform", {"BestFit": 212.0, "c12": 207.45})):
        instances = np.array([x["items"] for x in sets[name]])
        capacity = sets[name][0]["capacity"]
        got = {k: float(v.mean()) for k, v in rivals(law, instances, capacity).items()}
        for rule, bins in want.items():
            if got[rule] != bins:
                raise SystemExit(f"{name}: {rule} gives {got[rule]}, DeepMind's notebook prints {bins}")
        got["TwoThresholds"] = float(two(instances, capacity, *PUBLISHED[law]).mean())
        out[name] = {"mean_bins": got, "lower_bound": float(np.ceil(instances.sum(1) / capacity).mean()), "checked": want}
    return out


def part_main():
    out = {}
    for law, published in PUBLISHED.items():
        _, capacity, items = draws.LAWS[law]
        instances = draws.draw(law, 1000)
        rule = two(instances, capacity, *published)
        weights = choose_weights(law)
        others = rivals(law, instances, capacity, weights)
        before = two(draws.draw(law, 200, split="development"), capacity, *published)
        low, high = before.mean() - 1.96 * before.std(ddof=1), before.mean() + 1.96 * before.std(ddof=1)
        strongest = min(others, key=lambda k: others[k].mean())
        out[law] = {"integers": published, "items": items, "weights": weights, "strongest_rival": strongest,
                    "forecast": {"low": round(low, 1), "high": round(high, 1),
                                 "covered": float(((rule >= low) & (rule <= high)).mean())},
                    **summary(rule, others, instances, capacity)}
        table = np.column_stack([rule, *others.values()])
        np.savetxt(RESULTS / f"bins_{law}.csv", table, fmt="%d", delimiter=",", comments="",
                   header=",".join(["TwoThresholds", *others]))
    return out


def part_choices():
    """One rerun per alternative of the sheet that changes the bins themselves."""
    out = {}
    for law, published in PUBLISHED.items():
        _, capacity, _ = draws.LAWS[law]
        instances = draws.draw(law, 1000)
        others = rivals(law, instances, capacity)
        best, grid, again = choose(law)
        out[law] = {
            "chosen_again": {"integers": best, **summary(two(instances, capacity, *best), others, instances, capacity)},
            "open_new": summary(two(instances, capacity, *published, open_new=True), others, instances, capacity),
            "chosen_on_resamples": sorted(([*s, again.count(s)] for s in set(again)), key=lambda s: -s[-1]),
            "grid": grid,
        }
    nearest = draws.draw("weibull", 1000, nearest=True)
    out["weibull"]["nearest"] = summary(two(nearest, 100, *PUBLISHED["weibull"]), rivals("weibull", nearest, 100), nearest, 100)
    return out


def part_ablations():
    out = {}
    for law, (a, last, then) in PUBLISHED.items():
        _, capacity, _ = draws.LAWS[law]
        instances = draws.draw(law, 1000)
        full = two(instances, capacity, a, last, then)
        arms = {"no_band": (a, a, then), "exact_fit_only": (0, last, then),
                **{f"then_{t}": (a, last, t) for t in FALLBACKS if t != then}}
        bins = {k: two(instances, capacity, *v) for k, v in arms.items()}
        best_fit = pack.scan(instances, capacity, rules.table(rules.best_fit, capacity))
        out[law] = {"integers": (a, last, then), "arms": arms, **summary(full, bins, instances, capacity, best_fit)}
    return out


def part_transfer():
    out = {}
    for law, source in (("uniform_1_100", "uniform"), ("uniform_40_120", "uniform"), ("weibull_5_60", "weibull")):
        _, capacity, _ = draws.LAWS[law]
        instances = draws.draw(law, 1000)
        others = rivals(law, instances, capacity, choose_weights(law))
        best, _, _ = choose(law)
        out[law] = {"unchanged": {"integers": PUBLISHED[source],
                                  **summary(two(instances, capacity, *PUBLISHED[source]), others, instances, capacity)},
                    "chosen_again": {"integers": best,
                                     **summary(two(instances, capacity, *best), others, instances, capacity)}}
    return out


def part_size():
    out = {}
    for law, published in PUBLISHED.items():
        _, capacity, _ = draws.LAWS[law]
        weights = choose_weights(law)
        out[law] = {}
        for items in (100, 200, 500, 1000, 2000, 5000, 10_000, 20_000, 100_000):
            instances = draws.draw(law, 10 if items == 100_000 else 200, items)
            out[law][items] = summary(two(instances, capacity, *published), rivals(law, instances, capacity, weights),
                                      instances, capacity)
    return out


def with_hindsight(law, instances):
    """The two integers picked for every instance after seeing it, against every rival."""
    _, capacity, _ = draws.LAWS[law]
    then = PUBLISHED[law][2]
    rule = np.min([two(instances, capacity, a, last, then) for a in range(11) for last in range(a, 41)], axis=0)
    return summary(rule, rivals(law, instances, capacity), instances, capacity)


def part_hindsight():
    """Run because targets were missed (sheet, key claim)."""
    return {law: with_hindsight(law, draws.draw(law, 1000)) for law in PUBLISHED}


def part_post_hoc():
    """After the results: Sum-of-Squares against c14, on the test draws and on DeepMind's own five; and, asked by the
    judge, the choice with hindsight on sizes rounded to the nearest integer."""
    _, capacity, _ = draws.LAWS["weibull"]
    public = json.loads((DATA / "instances.json").read_text(encoding="utf-8"))["Weibull 5k"]
    public = np.array([x["items"] for x in public])
    drawn = rivals("weibull", draws.draw("weibull", 1000), capacity)
    own = rivals("weibull", public, capacity)
    return {"squares_against_c14": gap(drawn["SumOfSquares"], drawn["c14"]),
            "squares_against_best_fit": gap(drawn["SumOfSquares"], drawn["BestFit"]),
            "deepmind_instances": {k: own[k].tolist() for k in ("SumOfSquares", "c14", "BestFit")},
            "deepmind_lower_bounds": np.ceil(public.sum(1) / capacity).astype(int).tolist(),
            "hindsight_nearest": with_hindsight("weibull", draws.draw("weibull", 1000, nearest=True))}


PARTS = {k.removeprefix("part_"): v for k, v in globals().items() if k.startswith("part_")}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", choices=PARTS, required=True)
    part = parser.parse_args().part
    RESULTS.mkdir(exist_ok=True)
    out = PARTS[part]()
    (RESULTS / f"{part}.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(f"results/{part}.json written")


if __name__ == "__main__":
    main()
