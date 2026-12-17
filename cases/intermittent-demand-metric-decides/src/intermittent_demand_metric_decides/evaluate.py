"""Scores, selections on validation, and the pre-registered claims of E2 (C2c, C3, C4, C5, C6) with their bootstrap."""

import numpy as np

from . import bootstrap as bs
from .e2 import Scorer, diff, rel, val_pinball, val_point

MARGIN = 0.05
C2C_SET = ("SES", "Theta", "ETS", "Croston", "SBA", "TSB", "ADIDA", "PR", "PQR-0.5", "LGBM-Tweedie")


def above(iv):
    return iv[0] > 0


def below(iv):
    return iv[1] < 0


def c3_state(ivs):
    n_above = sum(above(iv) for iv in ivs)
    if any(below(iv) for iv in ivs):
        return "contradicted"
    return {3: "match", 2: "partial"}.get(n_above, "inconclusive")


def base_score(iv):
    """Verified BASE from the interval of Delta = (J(method) - J(comparator)) / J(comparator)."""
    return 2 if iv[1] < 0 else 0 if iv[0] > 0 else 1


def item(iv, point, **kw):
    return {"point": float(point), "lo": float(iv[0]), "hi": float(iv[1]), **kw}


def tables(y, point, decisions, sc: Scorer, s1, s2, lead=1, part_weight=None, round_up=False):
    """Validation and test tables of every arm and rule, plus the cost arrays needed by the claims."""
    parts = sc.parts
    val = {a: {"mse": val_point(y, F, parts), "mase": val_point(y, F, sc.scaled, s1, "mase"),
               "mase_H": val_point(y, F, sc.H, s1, "mase"), "rmsse": val_point(y, F, sc.scaled, s2, "rmsse")}
           for a, (F, _) in point.items()}
    test = {a: sc.point_summary(F) for a, (F, _) in point.items()}
    dec, arrays = {}, {}
    for tau in decisions:
        dec[tau], arrays[tau] = {}, {}
        for r, S in decisions[tau].items():
            S = np.ceil(S - 1e-9) if round_up else S
            C, rho, over = sc.cost_arrays(S, tau, lead)
            if part_weight is not None:
                C, rho = C / part_weight[parts, None], rho / part_weight[parts, None]
            arrays[tau][r] = C
            J = float(C.sum())
            dec[tau][r] = {"val_pinball": val_pinball(y, S, tau, parts, lead + 1),
                           "test_pinball": float(rho.mean() / (1 + tau / (1 - tau))), "J": J,
                           "overshoot": float(over.mean()), "cost_pinball_gap": abs(J - float(rho.sum())) / J}
    return val, test, dec, arrays


def select(val, dec):
    def pick(arms, key):
        return min(arms, key=lambda a: val[a][key])

    sel = {"C2c": pick(C2C_SET, "mase_H"), "C2c_without_PQR-0.5": pick([a for a in C2C_SET if a != "PQR-0.5"], "mase_H"),
           "C5": pick(("SES", "Theta", "ETS"), "mase"), "C6": pick(("Croston", "SBA", "TSB", "ADIDA"), "rmsse")}
    for tau, rules in dec.items():
        ranked = sorted((r for r in rules if r not in ("Zero", "PQR")), key=lambda r: rules[r]["val_pinball"])
        sel[f"C_{tau}"] = ranked[0]
        sel[f"C_{tau}_PR_card"] = ranked[1] if ranked[0] == "PR+NB" else ranked[0]
    return sel


def claims(y, point, decisions, sc: Scorer, s1, s2, lead=1, part_weight=None, round_up=False, which=None):
    """All E2 claims. `which` limits the work to a subset of {"C2c", "C3", "C4", "C5", "C6"}."""
    which = set(which or ("C2c", "C3", "C4", "C5", "C6"))
    val, test, dec, arrays = tables(y, point, decisions, sc, s1, s2, lead, part_weight, round_up)
    sel = select(val, dec)
    out = {"selection": sel}
    cache = {}

    def bp(arm, parts_key, kind):
        k = (arm, parts_key, kind)
        if k not in cache:
            parts = {"scaled": sc.scaled, "H": sc.H}[parts_key]
            cache[k] = sc.boot_point(point[arm][0], parts, kind)
        return cache[k]

    def bt(tau, rule):
        k = (tau, rule)
        if k not in cache:
            cache[k] = sc.boot_total(arrays[tau][rule])
        return cache[k]

    if "C2c" in which:
        for key in ("C2c", "C2c_without_PQR-0.5"):
            c = sel[key]
            (zb, z), (cb, cv) = bp("Zero", "H", "mase"), bp(c, "H", "mase")
            iv, pt = rel(zb, cb, z, cv)
            out[key] = item(iv, pt, comparator=c, reading=bs.reading(*iv, MARGIN),
                            match=bs.reading(*iv, MARGIN) in ("superior", "non-inferior"))
    if "C3" in which:
        (prb, pr), (qb, q) = bp("PR", "scaled", "mase"), bp("PQR-0.5", "scaled", "mase")
        a = item(*diff(prb, qb, pr, q))
        (prb2, pr2), (qb2, q2) = bp("PR", "scaled", "rmsse"), bp("PQR-0.5", "scaled", "rmsse")
        b = item(*diff(qb2, prb2, q2, pr2))
        cs = {}
        for tau in [t for t in (0.9, 0.8, 0.95) if t in decisions]:
            (jb, j), (pb, p) = bt(tau, "PR+NB"), bt(tau, "PQR")
            r = (jb - pb) / jb
            cs[tau] = item(bs.interval(r), (j - p) / j)
        main_c = cs.get(0.9, next(iter(cs.values())))
        ivs = [(a["lo"], a["hi"]), (b["lo"], b["hi"]), (main_c["lo"], main_c["hi"])]
        (zb, z) = bp("Zero", "scaled", "mase")
        out["C3"] = {"a": a, "b": b, "c": main_c, "c_other_levels": {t: v for t, v in cs.items() if t != 0.9},
                     "a_with_zero": item(*diff(prb, zb, pr, z)), "state": c3_state(ivs),
                     "match": c3_state(ivs) == "match"}
    if "C4" in which:
        c4, prcard = {}, {}
        for tau in decisions:
            (qb, q) = bt(tau, "PQR")
            c = sel[f"C_{tau}"]
            iv, pt = rel(qb, bt(tau, c)[0], q, bt(tau, c)[1])
            rd = bs.reading(*iv, MARGIN)
            c4[tau] = item(iv, pt, comparator=c, reading=rd, base=base_score(iv))
            c2 = sel[f"C_{tau}_PR_card"]
            (jb, j) = bt(tau, "PR+NB")
            iv2, pt2 = rel(jb, bt(tau, c2)[0], j, bt(tau, c2)[1])
            prcard[tau] = item(iv2, pt2, comparator=c2, base=base_score(iv2))
        out["C4"] = {"levels": c4, "match": all(v["reading"] in ("superior", "non-inferior") for v in c4.values()),
                     "verified_base_PQR": min(v["base"] for v in c4.values())}
        out["PR_card_BASE"] = {"levels": prcard, "verified_base_PR": min(v["base"] for v in prcard.values())}
    for key, arm_key, kinds in (("C5", "C5", ("mase", "rmsse")), ("C6", "C6", ("rmsse", "mase"))):
        if key not in which:
            continue
        c = sel[arm_key]
        res = {}
        for kind in kinds:
            (cb, cv), (prb, pr) = bp(c, "scaled", kind), bp("PR", "scaled", kind)
            res[kind] = item(*diff(cb, prb, cv, pr))
        ivs = [(v["lo"], v["hi"]) for v in res.values()]
        state = ("match" if all(above(i) for i in ivs) else "contradicted" if any(below(i) for i in ivs)
                 else "inconclusive")
        out[key] = {"comparator": c, **res, "state": state}
    return out, {"validation": val, "test": test, "decisions": dec}


def calibration(y, S, tau, parts, origins, cells=None):
    """F_< and F_<= of the windows (part, origin) against two-month demand, overall and per cell."""
    D = y[np.ix_(parts, origins)] + y[np.ix_(parts, origins + 1)]
    Sv = S[parts][:, origins - 20]
    lt, le = (D < Sv), (D <= Sv)
    res = {"F_lt": float(lt.mean()), "F_le": float(le.mean())}
    res["pass"] = bool(res["F_lt"] - 0.01 <= tau <= res["F_le"] + 0.01)
    if cells is not None:
        res["cells"] = {}
        for c in sorted(set(cells[parts])):
            m = cells[parts] == c
            f1, f2 = float(lt[m].mean()), float(le[m].mean())
            res["cells"][c] = {"n_parts": int(m.sum()), "F_lt": f1, "F_le": f2, "pass": bool(f1 - 0.03 <= tau <= f2 + 0.03)}
    return res
