"""The experiment's fixed design: FEM ladders, the P0 recipe, the P2 grid, configuration 1 and the stage-1 draw."""

import itertools

import numpy as np

from .pinn import Config

PROBLEMS = ("p1d", "p2d", "ac")
CAPS = {"p1d": 120.0, "p2d": 300.0, "ac": 450.0}  # P2 caps; stage 1 runs at a quarter
P0_CAPS = {"p1d": 120.0, "p2d": 480.0, "ac": 3600.0}


def pow2(a, b):
    return [2**k for k in range(int(np.log2(a)), int(np.log2(b)) + 1)]


def fem_ladder(problem):
    """Jobs of F1 (the source's meshes) and F2 (the theory-guided ladder); shared meshes are run once."""
    if problem == "p1d":
        f1 = set(pow2(64, 4096))
        jobs = [{"element": "P1", "n": n, "arm": "F1+F2" if n in f1 else "F2"} for n in pow2(4, 16384)]
        jobs += [{"element": "P2", "n": n, "arm": "F2"} for n in pow2(4, 1024)]
    elif problem == "p2d":
        jobs = [{"element": "P1", "n": n, "arm": "F1", "eval_calls": 10} for n in range(100, 1001, 100)]
        jobs += [{"element": "P1", "n": n, "arm": "F2"} for n in pow2(4, 64)]
        jobs += [{"element": "P2", "n": n, "arm": "F2"} for n in pow2(4, 512)]
    elif problem == "ac":
        jobs = [{"element": "IE", "n": n, "dt": 1e-3, "arm": "F1"} for n in (32, 128, 512, 2048)]
        jobs += [{"element": "BDF2", "n": n, "dt": 1e-3 * 32 / n, "arm": "F2"} for n in pow2(16, 4096)]
    else:
        raise ValueError(problem)
    return [{"problem": problem, **j} for j in jobs]


EXTENSION = {"p1d": {"element": "P2", "n": 2048}, "p2d": {"element": "P2", "n": 1024},
             "ac": {"element": "BDF2", "n": 8192, "dt": 1e-3 * 32 / 8192}}


def fem_cost(job):
    """Rough relative cost, to start the longest solves first."""
    n = job["n"]
    if job["problem"] in ("ac", "ac_eps"):
        return n * 0.05 / job["dt"]
    return (2 * n if job["element"] == "P2" else n) ** {"p1d": 1, "p2d": 2, "p3d": 3}[job["problem"]] * 30


P0_ARCHS = {"p1d": [(40,), (20, 20), (40, 40), (20, 20, 20)], "p2d": [(20, 20), (60, 60), (60, 60, 60)]}


def p0_config(problem, widths) -> Config:
    if problem == "p1d":
        return Config("p1d", arm="P0", widths=widths, lr0=1e-4, n_adam=15000, qn="lbfgs", N_f=256,
                      resample_adam=0, dtype="float32", cap=P0_CAPS["p1d"])
    if problem == "p2d":
        return Config("p2d", arm="P0", widths=widths, lr0=1e-3, n_adam=20000, qn="lbfgs", N_f=2000,
                      resample_adam=0, dtype="float32", cap=P0_CAPS["p2d"])
    if problem == "ac":  # A11; the first 7000 Adam steps on the initial-condition loss (n_adam_ini)
        return Config("ac", arm="P0", widths=widths, lr0=1e-4, n_adam=50000, qn="lbfgs", N_f=20000,
                      resample_adam=0, dtype="float32", cap=P0_CAPS["ac"])
    raise ValueError(problem)


COMMON = {"width": (20, 30, 40), "depth": (2, 3, 4), "lr0": (1e-3, 5e-3), "n_adam": (1000, 5000),
          "qn": ("bfgs", "lbfgs"), "sqrt_loss": (False, True), "resample2": (False, True)}
SPECIFIC = {
    "p1d": {"inputs": (("x", 1.0, 8), ("fourier", 1.0, 8), ("fourier", 3.0, 8)), "N_f": (256, 1024)},
    "p2d": {"inputs": (("a", 1.0, 8), ("fourier", 1.0, 8), ("fourier", 3.0, 8), ("exact", 1.0, 4), ("exact", 1.0, 8)),
            "w_N": (1.0, 100.0), "N_f": (1000, 4000)},
    "ac": {"K_f": (8, 16), "ic": ("soft100", "soft1000", "hard"), "N_f": (4000, 8000)},
}


def make_config(problem, cap=None, **k) -> Config:
    widths = (k.pop("width"),) * k.pop("depth")
    if "inputs" in k:
        k["inputs"], k["sigma"], k["K_f"] = k["inputs"]
    if problem == "ac":
        k["inputs"] = "periodic"
    return Config(problem, widths=widths, cap=CAPS[problem] if cap is None else cap, **k)


def config1_knobs(problem):
    k = {"width": 30, "depth": 3, "lr0": 5e-3, "n_adam": 5000, "qn": "bfgs", "sqrt_loss": False, "resample2": True}
    k.update({"p1d": {"inputs": ("x", 1.0, 8), "N_f": 1024},
              "p2d": {"inputs": ("a", 1.0, 8), "w_N": 1.0, "N_f": 4000},
              "ac": {"K_f": 8, "ic": "soft100", "N_f": 8000}}[problem])
    return k


def grid(problem):
    space = {**COMMON, **SPECIFIC[problem]}
    keys = list(space)
    return [dict(zip(keys, v)) for v in itertools.product(*space.values())]


def stage1_knobs(problem, n_draw=15, seed=2026):
    """Configuration 1, then n_draw configurations drawn uniformly without replacement from the rest of the grid."""
    c1 = config1_knobs(problem)
    rest = [k for k in grid(problem) if k != c1]
    idx = np.random.default_rng(seed).choice(len(rest), n_draw, replace=False)
    return [c1] + [rest[i] for i in idx]
