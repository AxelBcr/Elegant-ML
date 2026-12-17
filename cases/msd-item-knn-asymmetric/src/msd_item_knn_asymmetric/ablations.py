"""Ablations A2, A3, A4 (a), A5, A7, A8, A9, A10 of the README (A1 runs in E1; A4 (b) and A6 with --full-test).

    python -m msd_item_knn_asymmetric.ablations              # all of them, after run.py
    python -m msd_item_knn_asymmetric.ablations --only A2 A3

Each reports paired differences on the E1 test sample: the arm minus the arm it modifies, and minus the best
baseline (the better of EASE-20K and the main iALS on the validation users, or the full pool once it exists).
"""

import argparse

import numpy as np

from . import aggregate, data, ease, ials, knn, metrics
from .run import (CACHE, DELTA, PUB_IS, PUB_P, PUB_US, Timer, blend, ease_songs, ensure_e1, key, load_ap,
                  load_metrics, part_calib, pool, save_ap, save_metrics, seed_var, test_users)

A2_A = [0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5]
A2_B = [0.5, 0.7, 0.85, 0.95, 1.0, 1.15, 1.3]
A3_K = [20, 50, 100, 200, 500, 1000]


def _e1(d):
    u = test_users(False)
    return u, d.test_vis[u], d.test_hid[u]


def _best_baseline(m):
    p = pool(m)["members"] if "e3" in m else {
        "ease20k": m["val"]["ease20k"][f"{m['chosen']['ease20k_lambda']:g}"],
        m["chosen"]["ials"]["name"]: m["chosen"]["ials"]["map"]}
    return max(p, key=p.get)


def _report(m, name, ap, ref_name):
    base = _best_baseline(m)
    return {"map": float(ap.mean()),
            f"minus_{ref_name}": metrics.paired(ap, load_ap("e1", ref_name), n_boot=500),
            f"minus_{base}": metrics.paired(ap, load_ap("e1", base), n_boot=500)}


def a2(d, tr, m):
    q = int(m["chosen"]["is"][1])
    side = [(q, b * q) for b in A2_B]
    final = [(h, a * q) for h in range(len(A2_B)) for a in A2_A]
    names = [(a, b) for b in A2_B for a in A2_A]
    r = knn.item_scores(tr, d.valid_vis, d.valid_hid, side=side, final=final)
    means = r["ap"].mean(0)
    best = names[int(means.argmax())]
    fam = [(i, n) for i, n in enumerate(names) if abs(n[0] + n[1] - 1) < 1e-9]
    fbest = max(fam, key=lambda x: means[x[0]])[1]
    u, V, H = _e1(d)
    g = names.index(best)
    ap = knn.item_scores(tr, V, H, side=[side[A2_B.index(best[1])]], final=[(0, best[0] * q)])["ap"][:, 0]
    save_ap("e1", "a2_best", ap)
    isb = f"is_{key(tuple(m['chosen']['is']))}"
    out = {"q": q, "val": {f"{a:g},{b:g}": float(x) for (a, b), x in zip(names, means)}, "best": best,
           "best_alpha_family": fbest, "val_gain_over_family": float(means[g] - means[names.index(fbest)])}
    out.update(_report(m, "a2", ap, isb))
    out["theory_ii_pass"] = bool(out[f"minus_{isb}"]["delta"] < 0.001)
    return out


def a3(d, tr, m):
    alphas = [0.5, float(m["chosen"]["is"][0])]
    r = knn.neighbour_scores(tr, d.valid_vis, d.valid_hid, alphas, A3_K)
    means = r.mean(0)
    val = {f"{a:g},k{k}": float(means[i * len(A3_K) + j]) for i, a in enumerate(alphas) for j, k in enumerate(A3_K)}
    out = {"val": val}
    u, V, H = _e1(d)
    isb = f"is_{key(tuple(m['chosen']['is']))}"
    for i, a in enumerate(alphas):
        j = int(means[i * len(A3_K) : (i + 1) * len(A3_K)].argmax())
        ap = knn.neighbour_scores(tr, V, H, [a], [A3_K[j]])[:, 0]
        save_ap("e1", f"a3_{a:g}", ap)
        out[f"alpha_{a:g}"] = {"k": A3_K[j], **_report(m, "a3", ap, isb)}
    val_is = m["val"]["is_grid"][key(tuple(m["chosen"]["is"]))]
    out["best_val_topk"] = float(means.max())
    out["val_is_star"] = val_is
    out["soft_neighbourhood_supported"] = bool(means.max() >= val_is - DELTA)
    return out


def a4a(d, tr, m):
    songs = ease_songs("ease20k", tr)
    mask = np.zeros(d.n_songs, np.bool_)
    mask[songs] = True
    u, V, H = _e1(d)
    best = tuple(m["chosen"]["is"])
    ap = knn.item_scores(tr, V, H, [best], input_mask=mask, cand_mask=mask)["ap"][:, 0]
    save_ap("e1", "a4a", ap)
    out = _report(m, "a4a", ap, f"is_{key(best)}")
    out["minus_ease20k"] = metrics.paired(ap, load_ap("e1", "ease20k"), n_boot=500)
    return out


def a5(d, tr, m):
    if not (CACHE / "h_cal.npy").exists():
        part_calib(d, tr, m)
    h = np.load(CACHE / "h_cal.npy")
    out = {}
    for split, (users, V, H) in {"val": (np.arange(d.valid_vis.shape[0]), d.valid_vis, d.valid_hid),
                                 "e1": _e1(d)}.items():
        rc = knn.item_scores(tr, V, H, [PUB_IS], K=1000, mode=3, h_cal=h)
        cal = metrics.list_metrics(rc["lists"][:, 0], H)
        usl = knn.user_scores(tr, V, H, [PUB_US], K=1000, mode=1)["lists"][:, 0]
        per, maps = blend(rc["lists"][:, 0], usl, PUB_P, users, H, d.n_songs)
        out[split] = {"is_calibrated": float(cal[:, 0].mean()), "blend_calibrated": float(per[:, 0].mean()),
                      "seed_maps": maps, "fill_users": int((rc["nfill"][:, 0] > 500).sum())}
        if split == "e1":
            save_ap("e1", "is_calibrated", cal[:, 0])
            save_ap("e1", "blend_calibrated", per[:, 0])
            out["e1"]["cal_minus_uncal_is"] = metrics.paired(cal[:, 0], load_ap("e1", f"is_{key(PUB_IS)}"))
            out["e1"]["cal_blend_minus_blend"] = metrics.paired(
                per[:, 0], load_ap("e1", "blend_published"),
                seed_var=seed_var(maps, m["e1"]["arms"]["blend_published"]["seed_maps"]))
    out["references"] = {"val_calibrated_is_public": 0.17712, "val_after_blend_public": 0.178,
                         "test_private": 0.17909}
    return out


def a7(d, tr, m):
    u, V, H = _e1(d)
    isl = knn.item_scores(tr, V, H, [PUB_IS], K=1000, mode=1)["lists"][:, 0]
    usl = knn.user_scores(tr, V, H, [PUB_US], K=1000, mode=1)["lists"][:, 0]
    bo = metrics.list_metrics(aggregate.borda(isl, usl, PUB_P, tr.poprank, d.n_songs), H)[:, 0]
    li = knn.linear_blend(tr, V, H, PUB_IS[0], PUB_IS[1], PUB_US[0], PUB_US[1], PUB_P)
    save_ap("e1", "borda", bo)
    save_ap("e1", "linear", li)
    st = load_ap("e1", "blend_published")
    sv = seed_var(m["e1"]["arms"]["blend_published"]["seed_maps"])
    return {"borda": float(bo.mean()), "linear": float(li.mean()), "stochastic": float(st.mean()),
            "stochastic_seed_maps": m["e1"]["arms"]["blend_published"]["seed_maps"],
            "borda_minus_stochastic": metrics.paired(bo, st, n_boot=500, seed_var=sv),
            "linear_minus_stochastic": metrics.paired(li, st, n_boot=500, seed_var=sv)}


def _arms_on(train_csr, d, m, tag):
    """Popularity, IS*, EASE-20K and the chosen iALS rebuilt on another training matrix, scored on E1."""
    tr = data.make_train(train_csr)
    u, V, H = _e1(d)
    best = tuple(m["chosen"]["is"])
    out = {"popularity": float(knn.popularity(tr, V, H)["ap"].mean())}
    ap = knn.item_scores(tr, V, H, [best])["ap"][:, 0]
    save_ap("e1", f"{tag}_is", ap)
    out["is"] = float(ap.mean())
    songs = ease_songs("ease20k", tr)
    P = ease.inverse(ease.gram(train_csr, songs), m["chosen"]["ease20k_lambda"])
    ea = metrics.list_metrics(ease.ease_lists(P, songs, V, tr.poprank), H)[:, 0]
    del P
    save_ap("e1", f"{tag}_ease20k", ea)
    out["ease20k"] = float(ea.mean())
    c = m["chosen"]["ials"]
    mod = ials.fit(train_csr, c["factors"], c["reg"], c["alpha"], c["logcount"])
    ia = metrics.list_metrics(ials.ials_lists(mod, ials.fold_in(mod, V, c["logcount"]), V, tr.n > 0, tr.poprank),
                              H)[:, 0]
    save_ap("e1", f"{tag}_ials", ia)
    out["ials"] = float(ia.mean())
    out["order"] = sorted(["popularity", "is", "ease20k", "ials"], key=lambda k: -out[k])
    out["is_minus_ease20k"] = metrics.paired(ap, ea, n_boot=500)
    out["is_minus_ials"] = metrics.paired(ap, ia, n_boot=500)
    return out


def a8(d, tr, m):
    out = {}
    for frac in (0.25, 0.5):
        rows = data.subsample_users(d.train.shape[0], frac)
        out[f"{frac:g}"] = _arms_on(d.train[rows], d, m, f"a8_{frac:g}")
    return out


def a9(d, tr, m):
    import scipy.sparse as sp

    train = sp.vstack([d.train, d.valid_vis, d.test_vis]).tocsr()
    out = _arms_on(train, d, m, "a9")
    isb = load_ap("e1", f"is_{key(tuple(m['chosen']['is']))}")
    out["is_with_minus_without"] = metrics.paired(load_ap("e1", "a9_is"), isb, n_boot=500)
    return out


def a10(d, tr, m):
    e1, e2 = m["e1"]["arms"], m["e2"]["arms"]
    shared = [n for n in e2 if n in e1]
    return {"e2_minus_e1": {n: e2[n] - e1[n]["map500"] for n in shared},
            "e2_short_minus_e1": {n: m["e2"]["arms_short"][n] - e1[n]["map500"] for n in shared},
            "e2_short_users": m["e2"]["short_users"]}


ALL = {"A2": a2, "A3": a3, "A4a": a4a, "A5": a5, "A7": a7, "A8": a8, "A9": a9, "A10": a10}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", choices=list(ALL))
    a = ap.parse_args()
    m = load_metrics()
    d = data.load()
    tr = data.make_train(d.train)
    ensure_e1(d, tr, m)
    for name in a.only or ALL:
        with Timer(m, f"ablation_{name}"):
            m.setdefault("ablations", {})[name] = ALL[name](d, tr, m)
        save_metrics(m)


if __name__ == "__main__":
    main()
