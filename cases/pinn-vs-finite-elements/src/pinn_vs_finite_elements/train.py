"""One PINN training run: Adam, then a quasi-Newton phase, under a wall-clock cap, with anytime checkpoints scored on
the judged error while the clock is paused."""

import math
import warnings

import numpy as np
import torch
from scipy.optimize import line_search

from . import optim, pinn
from .timing import Clock, median_call_time

F32_EPS = float(np.finfo(np.float32).eps)


class Recorder:
    """Checkpoints at elapsed solve times 0.25 * 2^k s and at the end of each phase; the clock pauses meanwhile."""

    def __init__(self, setup, clock):
        self.setup, self.clock = setup, clock
        self.states, self.next, self.prepared = [], 0.25, None

    def due(self):
        return self.clock.elapsed() >= self.next

    def record(self, theta, phase, it):
        t = self.clock.elapsed()
        self.clock.pause()
        if self.prepared is None:
            self.prepared = self.setup.prepare_eval(self.setup.eval_coords())
        e, e_src = self.setup.error(self.setup.predict(theta.detach(), self.prepared))
        self.states.append({"t": t, "e": e, "e_src": e_src, "phase": phase, "it": it})
        while self.next <= t:
            self.next *= 2
        self.clock.resume()


def _adam(cfg, setup, theta, batch, clock, rec, steps, until_cap=False, opt=None):
    P2 = cfg.arm == "P2"
    opt = opt or torch.optim.Adam([theta], lr=cfg.lr0, betas=(0.99, 0.999) if P2 else (0.9, 0.999), eps=1e-20 if P2 else 1e-8)
    step = 0
    while until_cap or step < steps:
        if clock.elapsed() >= cfg.cap:
            return batch, step, True, opt
        if cfg.resample_adam and step and step % cfg.resample_adam == 0:
            batch = setup.sample()
        if P2:  # exponential decay, 0.98 per 1000 steps (Urban et al.'s AC_hparams.py)
            opt.param_groups[0]["lr"] = cfg.lr0 * 0.98 ** (step / 1000)
        opt.zero_grad()
        setup.loss(theta, batch).backward()
        opt.step()
        step += 1
        if rec.due():
            rec.record(theta, "adam", step)
    return batch, step, False, opt


def _dense_qn(cfg, setup, theta, batch, clock, rec):
    """BFGS or self-scaled Broyden with a dense inverse Hessian and scipy.optimize.line_search (strong Wolfe)."""
    st = {"batch": batch, "x": None, "fg": None}

    def fg(x):
        if st["x"] is not None and np.array_equal(x, st["x"]):
            return st["fg"]
        with torch.no_grad():
            theta.copy_(torch.from_numpy(x))
        L = setup.loss(theta, st["batch"])
        if cfg.sqrt_loss:
            L = torch.sqrt(L)
        (g,) = torch.autograd.grad(L, theta)
        st["x"], st["fg"] = x.copy(), (L.item(), g.double().numpy())
        return st["fg"]

    x = theta.detach().double().numpy().copy()
    H = optim.new_inverse_hessian(len(x))
    fx, gx = fg(x)
    old_old = fx + np.linalg.norm(gx) / 2
    it, reason = 0, "cap"
    while clock.elapsed() < cfg.cap:
        if cfg.resample2 and it and it % 500 == 0:
            st["batch"], st["x"] = setup.sample(), None
            fx, gx = fg(x)
            old_old = fx + np.linalg.norm(gx) / 2
        p = -(H @ gx)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            alpha = line_search(lambda z: fg(z)[0], lambda z: fg(z)[1], x, p, gx, fx, old_old, c1=1e-4, c2=0.9)[0]
        if alpha is None:
            reason = "line search failed"
            break
        s = alpha * p
        xn = x + s
        fn, gn = fg(xn)
        if cfg.qn == "ssbroyden":
            optim.ssbroyden2_update(H, s, gn - gx, alpha, gx)
        else:
            optim.bfgs_update(H, s, gn - gx)
        old_old, fx, gx, x = fx, fn, gn, xn
        it += 1
        if not math.isfinite(fx):
            reason = "nan"
            break
        if rec.due():
            with torch.no_grad():
                theta.copy_(torch.from_numpy(x))
            rec.record(theta, cfg.qn, it)
    with torch.no_grad():
        theta.copy_(torch.from_numpy(x))
    return st["batch"], it, reason


def _lbfgs(cfg, setup, theta, batch, clock, rec, max_total=None, tol_grad=0.0, rel_tol=None, chunk=25):
    """PyTorch L-BFGS (history 50, strong Wolfe), run in chunks so the cap and checkpoints are checked."""
    st = {"batch": batch}
    opt = torch.optim.LBFGS([theta], lr=1, max_iter=chunk, history_size=50, line_search_fn="strong_wolfe",
                            tolerance_grad=tol_grad, tolerance_change=0.0)

    def closure():
        opt.zero_grad()
        L = setup.loss(theta, st["batch"])
        if cfg.sqrt_loss:
            L = torch.sqrt(L)
        L.backward()
        return L

    it, reason, next_resample, loss = 0, "cap", 500, None
    while clock.elapsed() < cfg.cap:
        if max_total is not None and it >= max_total:
            reason = "max iterations"
            break
        if cfg.arm == "P2" and cfg.resample2 and it >= next_resample:
            st["batch"] = setup.sample()
            next_resample += 500
        if rel_tol is not None and loss is not None:  # the source's relative tolerance on the loss change
            opt.param_groups[0]["tolerance_change"] = rel_tol * abs(loss)
        s = opt.state[theta]
        n0, fe0 = s.get("n_iter", 0), s.get("func_evals", 0)
        loss = opt.step(closure).detach().item()
        s = opt.state[theta]
        dn, dfe = s["n_iter"] - n0, s["func_evals"] - fe0
        it += dn
        if not math.isfinite(loss):
            reason = "nan"
            break
        if dn < chunk and dfe < int(chunk * 1.25):
            reason = "converged or line search failed"
            break
        if rec.due():
            rec.record(theta, "lbfgs", it)
    return st["batch"], it, reason


def run(cfg: pinn.Config, seed: int, n_adam_ini: int = 0, measure_eval=True) -> dict:
    clock = Clock()
    rng = np.random.default_rng(seed)
    setup = pinn.Setup(cfg, rng)
    theta = pinn.init_params(cfg, setup.sizes, torch.Generator().manual_seed(seed), setup.dtype).requires_grad_()
    rec = Recorder(setup, clock)
    info = {"config": cfg.asdict(), "seed": seed, "n_params": int(theta.numel())}
    batch = setup.sample()
    capped, opt = False, None
    if n_adam_ini:  # AC P0: the initial-condition loss alone first
        setup.phase = "ini"
        batch, n_ini, capped, opt = _adam(cfg, setup, theta, batch, clock, rec, n_adam_ini)
        setup.phase = "main"
        info["adam_ini_steps"] = n_ini
    if not capped:
        batch, info["adam_steps"], capped, _ = _adam(cfg, setup, theta, batch, clock, rec, cfg.n_adam,
                                                     until_cap=cfg.qn == "adam", opt=opt)
    info["t_adam"] = clock.elapsed()
    rec.record(theta, "adam end", info.get("adam_steps", 0))
    reason = "cap" if capped else "done"
    it = 0
    if not capped and cfg.qn != "adam" and cfg.qn != "none":
        if cfg.arm == "P0":  # the source's L-BFGS on a new sample
            sizes = {"p1d": (256,), "p2d": (1000, 25), "ac": (20000, 250, 500)}[cfg.problem]
            batch = setup.sample(*sizes)
            batch, it, reason = _lbfgs(cfg, setup, theta, batch, clock, rec, max_total=50_000, tol_grad=1e-8,
                                       rel_tol=F32_EPS)
        elif cfg.qn == "lbfgs":
            batch, it, reason = _lbfgs(cfg, setup, theta, batch, clock, rec)
        else:
            batch, it, reason = _dense_qn(cfg, setup, theta, batch, clock, rec)
        capped = reason == "cap"
    info.update(t_total=clock.elapsed(), qn_iterations=it, stop_reason=reason, capped=capped)
    rec.record(theta, "end", it)
    clock.pause()
    with torch.no_grad():
        info["final_loss"] = float(setup.loss(theta, batch).detach())
    info["states"] = rec.states
    if measure_eval and cfg.problem in ("p1d", "p2d"):
        coords, th = setup.eval_coords(), theta.detach()
        info["eval_time"] = median_call_time(lambda: setup.predict(th, setup.prepare_eval(coords)))[1]
    return info
