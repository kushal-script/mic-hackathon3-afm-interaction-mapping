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

Rule for callers: keep each simulator call to about 2.5 ms or less. The integral in (2) is
taken by the trapezoid rule on the sample grid, and after a lateral jump the integrand bends
on the PLL's 25 ms time scale. Splitting a long dwell into several calls costs no simulated time.
"""
import math

import numpy as np
from scipy.interpolate import BSpline


def detector_phase_sigma(dwell_s, sigma_ref_hz, b_ref_hz):
    """Phase noise (rad) of one reading averaged over `dwell_s`, for white detector noise.

    White displacement noise of density n_q gives a single-sided phase-noise density
    2 (n_q / A)^2, because both sidebands fold into the demodulated phase. A PLL of bandwidth
    B then shows sqrt(2/3) (n_q / A) B^1.5 of frequency noise; setting that equal to
    `sigma_ref_hz` at `b_ref_hz` fixes c = n_q / A. A boxcar average over the dwell has noise
    bandwidth 1 / (2 dwell), so sigma_phi = c / sqrt(dwell).
    """
    c = sigma_ref_hz / (math.sqrt(2.0 / 3.0) * b_ref_hz ** 1.5)
    return c / np.sqrt(np.asarray(dwell_s, dtype=float))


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


def glide_commands(z_hi, duration, n, tau_z, z_end=0.01, direction="down", hold_s=0.0, max_call_s=2.5e-3):
    """Commands and dwells for one glide between z_hi and the bottom of the range.

    "down": from z_hi towards 0, followed by an optional hold at 0. The hold pins the curve at
            the closest plane, which a bare glide never quite reaches.
    "up":   an optional hold at 0, then up to z_hi. Alternating down and up removes the dead
            time of retracting between columns.
    Slow glides use a staircase of commands that follows an exponential in time, which keeps
    the samples clustered near the surface in both directions.
    """
    dwell = duration / n
    tau_c = duration / math.log(z_hi / z_end)
    n_hold = int(math.ceil(hold_s / max_call_s)) if hold_s > 0 else 0
    hold_cmds, hold_dwells = [0.0] * n_hold, [hold_s / n_hold] * n_hold if n_hold else []
    if direction == "down":
        if tau_c <= 1.2 * tau_z:  # fastest possible: one command to the bottom
            cmds = [0.0] * n
        else:
            cmds = [z_hi * math.exp(-(k + 1) * dwell / tau_c) for k in range(n)]
        return cmds + hold_cmds, [dwell] * n + hold_dwells
    if direction == "up":
        cmds = [min(z_hi, z_end * math.exp((k + 1) * dwell / tau_c)) for k in range(n)]
        return hold_cmds + cmds, hold_dwells + [dwell] * n
    raise ValueError("direction must be 'down' or 'up'")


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


def pixel_estimates(t, drive, phi, r, gamma, pixel_end_index):
    """Constant-height pass: mean true shift over each pixel, from the change in accumulated phase."""
    y = accumulated_phase(t, drive, phi, r, gamma)
    edges = np.concatenate([[0], np.asarray(pixel_end_index)])
    return np.diff(y[edges]) / (math.tau * np.diff(t[edges]))


def solve_mix(b, dts, gain, sigma=None):
    """Solve (I + W diag(gain)) diag(sigma) x = b in O(N), W being the cumulative-trapezoid matrix.

    The noise on the accumulated phase is (I + W diag(gain)) applied to independent phase noise of
    standard deviation sigma[k]; this solve turns it back into unit white noise. Differencing
    consecutive rows gives the two-term recurrence used here.
    """
    b = np.asarray(b, dtype=float)
    x = np.empty_like(b)
    x[0] = b[0]
    db = np.diff(b, axis=0)
    lo = 1.0 - 0.5 * dts * gain[:-1]
    hi = 1.0 + 0.5 * dts * gain[1:]
    for k in range(len(dts)):
        x[k + 1] = (db[k] + lo[k] * x[k]) / hi[k]
    if sigma is not None:
        x = x / (sigma[:, None] if x.ndim == 2 else sigma)
    return x


def _basis(z, z_max, n_basis, z0):
    s_max = math.log1p(z_max / z0)
    knots = np.concatenate([[0.0] * 3, np.linspace(0.0, s_max, n_basis - 2), [s_max] * 3])
    s = np.clip(np.log1p(np.maximum(z, 0.0) / z0), 0.0, s_max)
    return BSpline.design_matrix(s, knots, 3).toarray()


class CurveFit:
    """Fitted df_eq(z) in Hz: call it for the value, `.std(z)` for its standard deviation."""

    def __init__(self, coef, cov, z_max, n_basis, z0):
        self.coef, self.cov, self._args = coef, cov, (z_max, n_basis, z0)

    def __call__(self, z):
        return _basis(np.atleast_1d(np.asarray(z, dtype=float)), *self._args) @ self.coef

    def std(self, z):
        b = _basis(np.atleast_1d(np.asarray(z, dtype=float)), *self._args)
        return np.sqrt(np.einsum("ij,jk,ik->i", b, self.cov, b))


def fit_curve(t, drive, phi, r, gamma, t_fine, z_fine, sample_index, z_max,
              phase_gain=None, sigma_phi=None, n_basis=24, z0=0.5):
    """Fit df_eq(z) to one glide through equation (2). Returns a CurveFit.

    df_eq(z) is a cubic B-spline in log(1 + z / z0), which puts resolution near the surface.
    `phase_gain[j]` is the sensitivity of the integrand of (2) to phase noise at sample j
    (2 pi Kp + g cos(phi)/r when the PLL readout carries the phase noise, g cos(phi)/r when it
    does not). `sigma_phi` is the phase noise of each sample (scalar or array, so dwells may
    differ); with it the fit is properly weighted and the returned covariance is absolute.
    The smoothness weight is chosen by generalised cross-validation, restricted to weights that
    do not fit the noise when the noise level is known.
    """
    y = accumulated_phase(t, drive, phi, r, gamma)
    b_fine = _basis(z_fine, z_max, n_basis, z0)
    dt_fine = np.diff(t_fine)[:, None]
    cum = np.vstack([np.zeros(n_basis), np.cumsum(0.5 * (b_fine[1:] + b_fine[:-1]) * dt_fine, axis=0)])
    design = np.hstack([math.tau * cum[sample_index], np.ones((len(t), 1))])  # last column: phi(0)

    n = len(t)
    dts = np.diff(t)
    if phase_gain is None:
        phase_gain = gamma * np.cos(phi) / r
    sig = None if sigma_phi is None else np.broadcast_to(np.asarray(sigma_phi, dtype=float), (n,)).copy()
    a = solve_mix(design, dts, phase_gain, sig)
    yw = solve_mix(y, dts, phase_gain, sig)

    d2 = np.diff(np.eye(n_basis), n=2, axis=0)
    pen = np.zeros((n_basis + 1, n_basis + 1))
    pen[:n_basis, :n_basis] = d2.T @ d2
    ata, aty = a.T @ a, a.T @ yw
    scale = np.trace(ata[:n_basis, :n_basis]) / np.trace(pen)
    candidates = []
    for lam in scale * np.logspace(-9, 1, 31):
        m = ata + lam * pen
        theta = np.linalg.solve(m, aty)
        dof = np.trace(np.linalg.solve(m, ata))
        rss = float(np.sum((a @ theta - yw) ** 2))
        resvar = rss / max(n - dof, 1e-9)
        candidates.append((n * rss / max(n - dof, 1e-9) ** 2, lam, theta, resvar))
    pool = candidates
    if sig is not None:  # whitened residual variance should be about 1; well below 1 means fitting noise
        pool = [c for c in candidates if c[3] >= 0.7] or [max(candidates, key=lambda c: c[3])]
    _, lam, theta, resvar = min(pool, key=lambda c: c[0])
    cov = np.linalg.inv(ata + lam * pen)[:n_basis, :n_basis]
    if sig is None:
        cov = cov * resvar
    return CurveFit(theta[:n_basis], cov, z_max, n_basis, z0)
