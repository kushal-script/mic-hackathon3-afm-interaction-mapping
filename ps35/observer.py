"""Recover the equilibrium frequency shift from ordinary FM-AFM readouts without waiting for the PLL.

Model (TipVoxel docs/Probe_Dynamics.md), with u = r exp(i phi) the normalised complex envelope:

    du/dt    = [-g + i 2 pi (df_eq - df_drive)] u + g,        g = pi f0 / Q
    df_drive = b + Kp phi,        db/dt = Ki phi

Imaginary part of (du/dt) / u:

    2 pi df_eq = 2 pi df_drive + dphi/dt + g sin(phi) / r                                   (1)

Integrated once in time:

    phi(t) + int_0^t [2 pi df_drive + g sin(phi) / r] dt' = 2 pi int_0^t df_eq dt' + phi(0)  (2)

(1) differentiates the measured phase, which amplifies phase noise as dwell^(-3/2).
(2) only integrates measured quantities and is linear in the unknown curve df_eq(z), so a
smooth curve can be fitted to a whole glide by linear least squares.
"""
import math

import numpy as np
from scipy.interpolate import BSpline


def stage_path(z_start, commands, dwells, tau_z, substeps=20):
    """First-order stage response to a sequence of held commands.

    Returns (t_fine, z_fine, sample_index): the stage height on a fine time grid and the
    fine-grid index of the end of each dwell (index 0 is the start).
    """
    t, z, idx = [0.0], [float(z_start)], [0]
    for cmd, dwell in zip(commands, dwells):
        h = dwell / substeps
        decay = math.exp(-h / tau_z)
        for _ in range(substeps):
            z.append(cmd + (z[-1] - cmd) * decay)
            t.append(t[-1] + h)
        idx.append(len(z) - 1)
    return np.array(t), np.array(z), np.array(idx)


def pointwise(t, drive, phi, r, gamma):
    """Equation (1) by finite differences; one estimate per dwell, at the dwell midpoint."""
    dphi = np.angle(np.exp(1j * np.diff(phi)))
    s = np.sin(phi) / r
    return 0.5 * (drive[1:] + drive[:-1]) + (dphi / np.diff(t) + gamma * 0.5 * (s[1:] + s[:-1])) / math.tau


def accumulated_phase(t, drive, phi, r, gamma):
    """Left-hand side of equation (2) at every sample (trapezoid rule on the sample grid)."""
    g = math.tau * drive + gamma * np.sin(phi) / r
    integral = np.concatenate([[0.0], np.cumsum(0.5 * (g[1:] + g[:-1]) * np.diff(t))])
    return np.unwrap(phi) + integral


def _basis(z, z_max, n_basis, z0):
    s_max = math.log1p(z_max / z0)
    knots = np.concatenate([[0.0] * 3, np.linspace(0.0, s_max, n_basis - 2), [s_max] * 3])
    s = np.clip(np.log1p(np.maximum(z, 0.0) / z0), 0.0, s_max)
    return BSpline.design_matrix(s, knots, 3).toarray()


def fit_curve(t, drive, phi, r, gamma, t_fine, z_fine, sample_index, z_max,
              phase_gain=None, n_basis=24, z0=0.5):
    """Fit df_eq(z) to one glide through equation (2). Returns a function z -> df_eq (Hz).

    df_eq(z) is a cubic B-spline in log(1 + z / z0), which puts resolution near the surface.
    `phase_gain[j]` is the sensitivity of the integrand of (2) to phase noise at sample j
    (2 pi Kp + g cos(phi)/r when the PLL readout carries the phase noise, g cos(phi)/r when it
    does not); it sets the noise correlation used to whiten the fit. The smoothness weight is
    chosen by generalised cross-validation.
    """
    y = accumulated_phase(t, drive, phi, r, gamma)
    b_fine = _basis(z_fine, z_max, n_basis, z0)
    dt_fine = np.diff(t_fine)[:, None]
    cum = np.vstack([np.zeros(n_basis), np.cumsum(0.5 * (b_fine[1:] + b_fine[:-1]) * dt_fine, axis=0)])
    design = np.hstack([math.tau * cum[sample_index], np.ones((len(t), 1))])  # last column: phi(0)

    n = len(t)
    if phase_gain is None:
        phase_gain = gamma * np.cos(phi) / r
    w = np.zeros((n, n))
    dts = np.diff(t)
    for k in range(1, n):
        w[k, :k] += 0.5 * dts[:k]
        w[k, 1:k + 1] += 0.5 * dts[:k]
    mix = np.eye(n) + w * phase_gain[None, :]  # noise on y = mix @ (white phase noise)
    a = np.linalg.solve(mix, design)
    yw = np.linalg.solve(mix, y)

    d2 = np.diff(np.eye(n_basis), n=2, axis=0)
    pen = np.zeros((n_basis + 1, n_basis + 1))
    pen[:n_basis, :n_basis] = d2.T @ d2
    ata, aty = a.T @ a, a.T @ yw
    scale = np.trace(ata[:n_basis, :n_basis]) / np.trace(pen)
    best = None
    for lam in scale * np.logspace(-9, 1, 31):
        m = ata + lam * pen
        theta = np.linalg.solve(m, aty)
        dof = np.trace(np.linalg.solve(m, ata))
        rss = float(np.sum((a @ theta - yw) ** 2))
        gcv = n * rss / max(n - dof, 1e-9) ** 2
        if best is None or gcv < best[0]:
            best = (gcv, theta)
    coef = best[1][:n_basis]
    return lambda zq: _basis(np.atleast_1d(np.asarray(zq, dtype=float)), z_max, n_basis, z0) @ coef
