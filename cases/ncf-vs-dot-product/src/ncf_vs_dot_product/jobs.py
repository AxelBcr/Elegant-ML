"""Worker jobs: one trained model per call, scored on the sampled candidates and the full ranking, per-user values
saved under <out>/per_user/. Seeds: SeedSequence([2026, a_id, d, s]) for NumPy, its first 32-bit word for torch."""

import json
import time
from pathlib import Path

import numpy as np
import torch

from . import data as D
from . import ease, ials, mf, ncf, synth
from .evaluate import evaluate, evaluate_pairs

A_ID = {"ItemPop": 0, "MF": 1, "iALS": 2, "EASE": 3, "NCF": 4, "MF-ncfrecipe": 5, "MF-nobias": 6, "A7": 7,
        "A8": 8, "A9": 9, "A1": 10}
HOLDOUT_SEED = 100  # seed index of the runs that choose epochs or configurations on the holdout
_G: dict = {}


def init_worker(out: str, threads: int = 1) -> None:
    torch.set_num_threads(threads)
    _G["out"] = Path(out)


def _split():
    if "split" not in _G:
        s = D.load_split(log=lambda *a: None)
        _G["split"], _G["mask"] = s, s.train_mask()
    return _G["split"], _G["mask"]


def _holdout():
    if "hold" not in _G:
        h = D.build_holdout(_split()[0], log=lambda *a: None, write=False)
        _G["hold"], _G["hold_mask"] = h, h.train_mask()
    return _G["hold"], _G["hold_mask"]


def seeds(a_id, d, s):
    ss = np.random.SeedSequence([2026, a_id, d, s])
    torch.manual_seed(int(ss.generate_state(1)[0]))
    return np.random.Generator(np.random.PCG64(ss))


def _record(arm, seed, res, loss, t0, n_params, **extra):
    out = _G["out"] / "per_user"
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / f"{arm}_s{seed}.npz", **{k: res[k].astype(np.float32) for k in ("h", "n", "hf", "nf")})
    return {"arm": arm, "seed": seed, "hr": float(res["h"].mean()), "ndcg": float(res["n"].mean()),
            "hr_full": float(res["hf"].mean()), "ndcg_full": float(res["nf"].mean()), "auc": res["auc"],
            "loss": loss, "seconds": round(time.time() - t0, 1), "n_params": int(n_params), **extra}


def _curve(arm, seed, rows):
    out = _G["out"] / "test_curves"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{arm}_s{seed}.json").write_text(json.dumps(rows))


def itempop():
    split, mask = _split()
    t0 = time.time()
    pop = np.bincount(split.train[:, 1], minlength=split.n_items).astype(np.float64)
    res = evaluate(lambda us: np.broadcast_to(pop, (len(us), len(pop))), split, train_mask=mask)
    return [_record("ItemPop", 0, res, float("nan"), t0, 0)]


def mf_run(d, s, epochs=256, use_bias=True, arm=None, a_id=A_ID["MF"], log_every=16):
    split, mask = _split()
    t0 = time.time()
    rng = seeds(a_id, d, s)
    arm = arm or f"MF-{d}"
    curve = []

    def on_log(ep, m):
        r = evaluate(m.score_rows, split, full=False)
        curve.append({"epoch": ep, "hr": float(r["h"].mean()), "ndcg": float(r["n"].mean())})

    model, loss = mf.train_mf(split.train, split.n_users, split.n_items, d, epochs, rng, use_bias=use_bias,
                              log_every=log_every, on_log=on_log)
    res = evaluate(model.score_rows, split, train_mask=mask)
    if log_every:
        _curve(arm, s, curve)
    return [_record(arm, s, res, loss, t0, model.n_params())]


def ials_run(d, s, sweeps=12):
    split, mask = _split()
    t0 = time.time()
    model, loss = ials.train_ials(split.train, split.n_users, split.n_items, d, sweeps, seeds(A_ID["iALS"], d, s))
    res = evaluate(model.score_rows, split, train_mask=mask)
    return [_record(f"iALS-{d}", s, res, loss, t0, model.n_params())]


def ease_run(grid):
    """Lambda chosen on the holdout by HR@10 (NDCG@10 breaks ties), then fits on the full train file for the chosen
    value and for Dacrema's 1,320."""
    split, mask = _split()
    hold, _ = _holdout()
    t0 = time.time()
    Xh = ease.interaction_matrix(hold.train, hold.n_users, hold.n_items)
    sel = []
    for lam in grid:
        B = ease.fit_ease(Xh, lam)
        r = evaluate(lambda us: np.asarray(Xh[us] @ B), hold, full=False)
        sel.append({"lambda": lam, "hr": float(r["h"].mean()), "ndcg": float(r["n"].mean())})
    best = max(sel, key=lambda r: (r["hr"], r["ndcg"]))["lambda"]
    recs = []
    for arm, lam in (("EASE-holdout", best), ("EASE-1320", 1320.0)):
        t1 = time.time()
        model = ease.EASE(split.train, split.n_users, split.n_items, lam)
        res = evaluate(model.score_rows, split, train_mask=mask)
        recs.append(_record(arm, 0, res, float("nan"), t1, model.n_params(), **{"lambda": lam}))
    recs[0]["holdout_grid"] = sel
    recs[0]["seconds_with_grid"] = round(time.time() - t0, 1)
    return recs


def _stage(arm, s, model, opt, lr, epochs, rng, negatives=4):
    """Train one NCF-style model on the full train file with the fixed epoch count, logging test metrics per epoch
    for ablation A6 only (no choice reads them)."""
    split, mask = _split()
    t0 = time.time()
    curve = []

    def on_epoch(ep, m, loss):
        hr, nd = evaluate_pairs(lambda u, i: ncf.score_pairs(m, u, i), split)
        curve.append({"epoch": ep, "hr": hr, "ndcg": nd, "loss": loss})

    loss = ncf.train(model, split, mask, rng, epochs, opt, lr, negatives, on_epoch=on_epoch)
    res = evaluate(ncf.score_rows_fn(model, split.n_items), split, train_mask=mask)
    _curve(arm, s, curve)
    return _record(arm, s, res, loss, t0, ncf.n_params(model), epochs=epochs, lr=lr, optimizer=opt,
                   negatives=negatives)


def ncf_pipeline(s, epochs=(10, 10, 10), threads=1):
    """GMF-64 and MLP-128 (Adam 0.001), then NeuMF-pre-192 initialised from both (SGD 0.001); Dacrema's
    configuration."""
    torch.set_num_threads(threads)
    split, _ = _split()
    rng = seeds(A_ID["NCF"], 192, s)
    U, I = split.n_users, split.n_items
    g, m = ncf.gmf(U, I, 64), ncf.mlp(U, I, (256, 128, 64))
    recs = [_stage("GMF-64", s, g, "adam", 1e-3, epochs[0], rng), _stage("MLP-128", s, m, "adam", 1e-3, epochs[1], rng)]
    recs.append(_stage("NeuMF-pre-192", s, ncf.neumf_from_pretrained(g, m), "sgd", 1e-3, epochs[2], rng))
    return recs


def timing(kind):
    """One epoch (one sweep for iALS) of a job type, for the projection of E1's wall time."""
    split, mask = _split()
    rng = seeds(99, 0, 0)
    U, I = split.n_users, split.n_items
    t0 = time.time()
    if kind.startswith("MF-"):
        model = mf.MF(U, I, int(kind[3:]), rng)
        model.epoch(split.train[:, 0].astype(np.int32), split.train[:, 1].astype(np.int32), I, 8, 0.002, 0.005, rng)
    elif kind == "iALS-192":
        model = ials.IALS(U, I, 192, rng)
        model.sweep(*ials.csr_pair(split.train, U, I))
    else:
        net = {"GMF-64": lambda: ncf.gmf(U, I, 64), "MLP-128": lambda: ncf.mlp(U, I),
               "NeuMF-pre-192": lambda: ncf.neumf(U, I)}[kind]()
        ncf.train(net, split, mask, rng, 1, "sgd" if kind == "NeuMF-pre-192" else "adam", 1e-3)
    return kind, time.time() - t0


def gmf_sgd(s, penalise_w, epochs=128):
    """Ablation A9: GMF-64 with MF's SGD settings, w free or penalised; same initialisation for both variants."""
    split, _ = _split()
    t0 = time.time()
    r = mf.train_gmf_sgd(split.train, split.n_users, split.n_items, 64, epochs, seeds(A_ID["A9"], 64, s),
                         penalise_w=penalise_w)
    hr, nd = evaluate_pairs(lambda u, i: (r["P"][u] * r["Q"][i]) @ r["w"] + r["b"][0], split)
    return [{"arm": f"GMF-SGD-{'penalised' if penalise_w else 'free'}", "seed": s, "hr": hr, "ndcg": nd,
             "w_norm": r["w_norm"], "emb_sq": r["emb_sq"], "loss": r["loss"][-1], "seconds": round(time.time() - t0, 1)}]


def synth_cell(d, M, w, r, epochs=32, model="mlp"):
    """One repeat of one synthetic cell; the bilinear control (A10) uses w = 0 in its seed."""
    t0 = time.time()
    ss = np.random.SeedSequence([2026, 7, d, M, w if model == "mlp" else 0, r])
    out = synth.run_cell(d, M, w, ss, epochs=epochs, model=model)
    return {"model": model, "d": d, "M": M, "w": w, "repeat": r, **out, "seconds": round(time.time() - t0, 1)}


def _final(arm, s, make, opt, lr, epochs, a_id, d, negatives=4):
    rng = seeds(a_id, d, s)
    return _stage(arm, s, make(), opt, lr, epochs, rng, negatives)


def _builder(kind):
    split, _ = _split()
    U, I = split.n_users, split.n_items
    return {"GMF-64": lambda: ncf.gmf(U, I, 64), "MLP-128": lambda: ncf.mlp(U, I, (256, 128, 64)),
            "NeuMF-192": lambda: ncf.neumf(U, I), "MF-192": lambda: ncf.MFTorch(U, I, 192),
            "MLP-64-w1": lambda: ncf.mlp(U, I, (128, 128, 64, 32)),
            "MLP-64-w4": lambda: ncf.mlp(U, I, (128, 512, 256, 128))}[kind]


def select_job(kind, opt, lr, negatives, a_id, d, k, max_epochs=20, state_dir=None):
    """Epoch (and configuration) selection on the holdout; optionally saves the state at the best epoch."""
    hold, hmask = _holdout()
    t0 = time.time()
    rng = seeds(a_id, d, HOLDOUT_SEED + k)
    best, curve = ncf.select_epochs(_builder(kind)(), hold, hmask, rng, max_epochs, opt, lr, negatives)
    state = best.pop("state")
    if state_dir is not None:
        Path(state_dir).mkdir(parents=True, exist_ok=True)
        torch.save(state, Path(state_dir) / f"{kind}_{opt}_{lr}_{negatives}.pt")
    return {"kind": kind, "opt": opt, "lr": lr, "negatives": negatives, **best, "curve": curve,
            "seconds": round(time.time() - t0, 1)}


def select_neumf_pretrained(lr, gmf_state, mlp_state, a_id, k, max_epochs=20):
    """A1: NeuMF stage on the holdout, initialised from the holdout-trained GMF and MLP states."""
    hold, hmask = _holdout()
    t0 = time.time()
    g, m = _builder("GMF-64")(), _builder("MLP-128")()
    g.load_state_dict(torch.load(gmf_state))
    m.load_state_dict(torch.load(mlp_state))
    rng = seeds(a_id, 192, HOLDOUT_SEED + k)
    best, curve = ncf.select_epochs(ncf.neumf_from_pretrained(g, m), hold, hmask, rng, max_epochs, "sgd", lr)
    best.pop("state")
    return {"kind": "NeuMF-pre-192", "opt": "sgd", "lr": lr, "negatives": 4, **best, "curve": curve,
            "seconds": round(time.time() - t0, 1)}


def final_job(arm, kind, s, opt, lr, epochs, a_id, d, negatives=4):
    return [_final(arm, s, _builder(kind), opt, lr, epochs, a_id, d, negatives)]


def a1_final(s, gmf_cfg, mlp_cfg, neumf_cfg):
    """A1 final pipeline on the full train file with the holdout-chosen configurations and epochs."""
    rng = seeds(A_ID["A1"], 192, s)
    g, m = _builder("GMF-64")(), _builder("MLP-128")()
    recs = [_stage("GMF-64-A1", s, g, "adam", gmf_cfg["lr"], gmf_cfg["epoch"], rng, gmf_cfg["negatives"]),
            _stage("MLP-128-A1", s, m, "adam", mlp_cfg["lr"], mlp_cfg["epoch"], rng, mlp_cfg["negatives"])]
    recs.append(_stage("NeuMF-A1", s, ncf.neumf_from_pretrained(g, m), "sgd", neumf_cfg["lr"], neumf_cfg["epoch"],
                       rng, 4))
    return recs
