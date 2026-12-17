"""Fourier pseudo-spectral reference for Allen-Cahn with ETDRK4 (Kassam and Trefethen 2005)."""

import numpy as np

from . import problems as pb


def etdrk4(Ns, steps_per_unit, eps=pb.EPS, u0=pb.u0_ac, reaction_on=True, M_contour=32):
    """Fourier coefficients (rfft of the Ns grid values) at the output times t_k; dt = 1 / steps_per_unit.

    steps_per_unit is a multiple of 30000, so that every t_k = AC_TSTEPS[k] / 30000 is a step boundary."""
    assert steps_per_unit % 30000 == 0
    out_steps = pb.AC_TSTEPS * (steps_per_unit // 30000)
    dt = 1.0 / steps_per_unit
    x = np.arange(Ns) / Ns
    k = np.arange(Ns // 2 + 1)
    L = -eps * (2 * np.pi * k) ** 2
    E, E2 = np.exp(dt * L), np.exp(dt * L / 2)
    r = np.exp(1j * np.pi * (np.arange(1, M_contour + 1) - 0.5) / M_contour)
    LR = dt * L[:, None] + r[None, :]
    Q = dt * np.real(np.mean((np.exp(LR / 2) - 1) / LR, axis=1))
    f1 = dt * np.real(np.mean((-4 - LR + np.exp(LR) * (4 - 3 * LR + LR**2)) / LR**3, axis=1))
    f2 = dt * np.real(np.mean((2 + LR + np.exp(LR) * (LR - 2)) / LR**3, axis=1))
    f3 = dt * np.real(np.mean((-4 - 3 * LR - LR**2 + np.exp(LR) * (4 - LR)) / LR**3, axis=1))

    def N(v):
        if not reaction_on:
            return np.zeros_like(v)
        return np.fft.rfft(-(2 / eps) * pb.g_ac(np.fft.irfft(v, n=Ns)))

    v = np.fft.rfft(u0(x))
    out = np.empty((len(out_steps), len(k)), complex)
    j, step = 0, 0
    while j < len(out_steps) and out_steps[j] == 0:
        out[j], j = v, j + 1
    while j < len(out_steps):
        Nv = N(v)
        a = E2 * v + Q * Nv
        Na = N(a)
        b = E2 * v + Q * Na
        Nb = N(b)
        c = E2 * a + Q * (2 * Nb - Nv)
        Nc = N(c)
        v = E * v + Nv * f1 + 2 * (Na + Nb) * f2 + Nc * f3
        step += 1
        while j < len(out_steps) and out_steps[j] == step:
            out[j], j = v, j + 1
    return out


def to_grid(coeffs, Ns, M=7993):
    """Values of the trigonometric interpolant (Nyquist mode dropped) on the periodic grid j/M, j = 0..M-1, plus
    x = 1 = x = 0: zero padding to P = c M >= Ns points, then every c-th value, so any Ns works against any M."""
    c = -(-Ns // M)
    P = c * M
    padded = np.zeros((coeffs.shape[0], P // 2 + 1), complex)
    keep = (Ns + 1) // 2
    padded[:, :keep] = coeffs[:, :keep]
    vals = np.fft.irfft(padded, n=P, axis=1)[:, ::c] * (P / Ns)
    return np.concatenate([vals, vals[:, :1]], axis=1)


def reference(Ns=2048, steps_per_unit=1_200_000, eps=pb.EPS, **kw):
    return to_grid(etdrk4(Ns, steps_per_unit, eps=eps, **kw), Ns)
