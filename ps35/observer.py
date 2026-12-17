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
from scipy.linalg import cholesky_banded, solve_banded
from scipy.optimize import minimize, minimize_scalar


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


def glide_profile(z_hi, z_end, top_share):
    """Height of a descent as a function of the fraction of its time gone.

    Two ways of spending time are mixed. The exponential descent spends equal time per
    logarithm of height, which serves the frequency shift near the surface. The energy at the
    closest plane is a double integral that weights the noise at each height by the height
    itself, and the time allocation that minimises its variance is proportional to that
    weight. `top_share` is the fraction of the time allocated that second way.
    """
    z = np.concatenate([np.geomspace(z_hi, z_end, 4000), [0.0]])
    gone_log = np.minimum(np.log(z_hi / np.maximum(z, z_end)) / math.log(z_hi / z_end), 1.0)
    gone_lever = 1.0 - (z / z_hi) ** 2
    gone = (1.0 - top_share) * gone_log + top_share * gone_lever
    return lambda fraction: np.interp(fraction, gone, z)


def glide_commands(z_hi, duration, n, tau_z, z_end=0.01, direction="down", hold_s=0.0, max_call_s=2.5e-3,
                   top_hold_s=0.0, top_share=0.0, arrive=0.05):
    """Commands and dwells for one glide between z_hi and the bottom of the range.

    "down": an optional hold at z_hi (`top_hold_s`), then from z_hi towards 0, followed by an
            optional hold at 0. The holds pin the curve at its two ends: a bare glide leaves
            the top at once and never quite reaches the closest plane.
    "up":   an optional hold at 0, then up to z_hi, then an optional hold at z_hi (`top_hold_s`).
            Alternating down and up removes the dead time of retracting between columns. The
            top hold does for the upper end of an ascent what the bottom hold does for a
            descent: a fit is weakest where its readings stop.
    Slow glides use a staircase of commands that follows an exponential in time, which keeps
    the samples clustered near the surface in both directions. With `top_share` > 0 that
    fraction of the time is instead spent in proportion to height (see glide_profile).
    The stage follows its commands with a lag of tau_z. At the end of a fast ascent it can be
    angstroms below z_hi, and heights it never reaches would be extrapolated by the fit. The top
    hold is therefore lengthened, if need be, until the stage is within `arrive` of z_hi.
    """
    dwell = duration / n
    tau_c = duration / math.log(z_hi / z_end)
    n_hold = int(math.ceil(hold_s / max_call_s)) if hold_s > 0 else 0
    hold_cmds, hold_dwells = [0.0] * n_hold, [hold_s / n_hold] * n_hold if n_hold else []
    profile = glide_profile(z_hi, z_end, top_share) if top_share > 0.0 else None
    if direction == "down":
        if profile is not None:
            cmds = [float(v) for v in profile((np.arange(n) + 1.0) / n)]
        elif tau_c <= 1.2 * tau_z:  # fastest possible: one command to the bottom
            cmds = [0.0] * n
        else:
            cmds = [z_hi * math.exp(-(k + 1) * dwell / tau_c) for k in range(n)]
        n_top = int(math.ceil(top_hold_s / max_call_s)) if top_hold_s > 0 else 0
        return [z_hi] * n_top + cmds + hold_cmds, ([top_hold_s / n_top] * n_top if n_top else []) + [dwell] * n + hold_dwells
    if direction == "up":
        if profile is not None:
            cmds = [float(v) for v in profile(1.0 - (np.arange(n) + 1.0) / n)]
        else:
            cmds = [min(z_hi, z_end * math.exp((k + 1) * dwell / tau_c)) for k in range(n)]
        stage = 0.0   # the ascent starts from rest at the closest plane
        for cmd in cmds:
            stage = cmd + (stage - cmd) * math.exp(-dwell / tau_z)
        if z_hi - stage > arrive:
            top_hold_s = max(top_hold_s, tau_z * math.log((z_hi - stage) / arrive))
        n_top = int(math.ceil(top_hold_s / max_call_s)) if top_hold_s > 0 else 0
        return (hold_cmds + cmds + [z_hi] * n_top,
                hold_dwells + [dwell] * n + ([top_hold_s / n_top] * n_top if n_top else []))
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


def fit_pixels(t, drive, phi, r, gamma, pixel_end_index, phase_gain=None, sigma_phi=None, sigma_f=None):
    """Constant-height pass: least-squares true shift of every pixel, using all readings.

    The shift is constant within a pixel (lateral jumps are instantaneous), so equation (2)
    becomes y_k = 2 pi * sum_p shift_p * (time spent in pixel p up to t_k) + phi(0).
    Returns (shift, std); std is absolute only when `sigma_phi` is given. `sigma_f` is the
    thermal noise of the frequency reading (see `whiten`).
    """
    y = accumulated_phase(t, drive, phi, r, gamma)
    ends = np.asarray(pixel_end_index)
    starts = np.concatenate([[0], ends[:-1]])
    n = len(t)
    design = np.ones((n, len(ends) + 1))
    for p_, (a_, b_) in enumerate(zip(starts, ends)):
        design[:, p_] = math.tau * np.clip(t - t[a_], 0.0, t[b_] - t[a_])
    if phase_gain is None:
        phase_gain = gamma * np.cos(phi) / r
    sig = None if sigma_phi is None else np.broadcast_to(np.asarray(sigma_phi, dtype=float), (n,)).copy()
    a = _weight(design, np.diff(t), phase_gain, sig, sigma_f)
    yw = _weight(y, np.diff(t), phase_gain, sig, sigma_f)
    cov = np.linalg.inv(a.T @ a)
    theta = cov @ (a.T @ yw)
    if sig is None:
        cov = cov * float(np.sum((a @ theta - yw) ** 2)) / max(n - design.shape[1], 1)
    return theta[:-1], np.sqrt(np.diag(cov)[:-1])


def solve_mix(b, dts, gain, sigma=None):
    """Solve (I + W diag(gain)) diag(sigma) x = b in O(N), W being the cumulative-trapezoid matrix.

    Phase noise alone reaches the accumulated phase as (I + W diag(gain)) applied to independent
    noise of standard deviation sigma[k]; this solve undoes that. It is used when no noise level
    is given. With known noise, including thermal noise, use `whiten`.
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


def whiten(b, dts, gain, sigma_phi, sigma_f=None):
    """Turn the noise on the accumulated phase into unit white noise, in O(N).

    Noise model (noise.py): reading k carries independent phase noise eps_k (sigma_phi[k]) and
    independent frequency-readout noise n_k (sigma_f[k], thermal). On the accumulated phase y,
    eps enters directly and through the integrand (weight `gain`), and n enters through the
    integral, which makes it a random walk. Differencing consecutive rows leaves each difference
    depending on two neighbouring readings only, so the covariance of [y_0, y_1 - y_0, ...] is
    tridiagonal; its banded Cholesky factor does the whitening. `b` is a vector or a matrix
    whose rows are readings.
    """
    b = np.asarray(b, dtype=float)
    n = b.shape[0]
    s2 = np.broadcast_to(np.asarray(sigma_phi, dtype=float), (n,)) ** 2
    f2 = np.zeros(n) if sigma_f is None else np.broadcast_to(np.asarray(sigma_f, dtype=float), (n,)) ** 2
    up = 1.0 + 0.5 * dts * gain[1:]      # weight of eps_k in difference k
    lo = 1.0 - 0.5 * dts * gain[:-1]     # minus the weight of eps_(k-1) in difference k
    w = math.pi * dts                    # weight of n_k and n_(k-1) in difference k (2 pi times half a step)
    diag = np.empty(n)
    diag[0] = s2[0]
    diag[1:] = up ** 2 * s2[1:] + lo ** 2 * s2[:-1] + w ** 2 * (f2[1:] + f2[:-1])
    off = np.empty(n - 1)
    off[0] = -lo[0] * s2[0]
    off[1:] = -up[:-1] * lo[1:] * s2[1:-1] + w[:-1] * w[1:] * f2[1:-1]
    band = np.zeros((2, n))
    band[0], band[1, :-1] = diag, off
    chol = cholesky_banded(band, lower=True)
    v = np.concatenate([b[:1], np.diff(b, axis=0)], axis=0)
    return solve_banded((1, 0), chol, v)


def _weight(x, dts, gain, sig, sig_f):
    """Weighted rows when the noise level is known, the plain noise-shape transform otherwise."""
    return solve_mix(x, dts, gain) if sig is None else whiten(x, dts, gain, sig, sig_f)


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

    @property
    def z_max(self):
        """Top of the height range the curve was fitted on."""
        return self._args[0]

    def std(self, z):
        b = _basis(np.atleast_1d(np.asarray(z, dtype=float)), *self._args)
        return np.sqrt(np.einsum("ij,jk,ik->i", b, self.cov, b))

    def covariance(self, z):
        """Full covariance of the fitted values at heights z (they share the curve's coefficients)."""
        b = _basis(np.atleast_1d(np.asarray(z, dtype=float)), *self._args)
        return b @ self.cov @ b.T


def fit_curve(t, drive, phi, r, gamma, t_fine, z_fine, sample_index, z_max,
              phase_gain=None, sigma_phi=None, sigma_f=None, n_basis=24, z0=0.5):
    """Fit df_eq(z) to one glide through equation (2). Returns a CurveFit.

    df_eq(z) is a cubic B-spline in log(1 + z / z0), which puts resolution near the surface.
    `phase_gain[j]` is the sensitivity of the integrand of (2) to phase noise at sample j; the
    default g cos(phi)/r is right for the noise model in noise.py, where the frequency readout
    carries no detector noise. `sigma_phi` is the phase noise of each sample and `sigma_f` the
    thermal noise of each frequency reading (scalars or arrays, so dwells may differ); with
    `sigma_phi` the fit is properly weighted and the returned covariance is absolute.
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
    a = _weight(design, dts, phase_gain, sig, sigma_f)
    yw = _weight(y, dts, phase_gain, sig, sigma_f)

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


def calibrate_gamma(t, drive, phi, r, segment_ends, sigma_phi=None, sigma_f=None, gamma0=0.0, return_shifts=False):
    """Estimate g = pi f0 / Q from steps of the true shift at a fixed height.

    The readings come from visiting several lateral positions while the stage height is
    settled, so df_eq is constant within each visit (segment) and steps between visits.
    With g unknown, equation (2) reads

        phi + 2 pi int df_drive dt = 2 pi sum_p shift_p (time spent in segment p) - g int sin(phi)/r dt + constant

    which is linear in the segment shifts and in g. Each step leaves a phase transient whose
    integral is what multiplies g, while the unknown shifts only add straight-line pieces, so g
    is well separated. Returns (g, standard error); absolute when sigma_phi is given. With
    `return_shifts`, also the fitted shift of every segment (Hz), whose steps say how strong the
    excitation was: g is poorly fixed when they are small (instrument.Instrument.calibrate).
    """
    t = np.asarray(t, dtype=float)
    n = len(t)
    dts = np.diff(t)
    y0 = accumulated_phase(t, drive, phi, r, 0.0)
    s = np.sin(phi) / r
    s_int = np.concatenate([[0.0], np.cumsum(0.5 * (s[1:] + s[:-1]) * dts)])
    ends = np.asarray(segment_ends)
    starts = np.concatenate([[0], ends[:-1]])
    design = np.ones((n, len(ends) + 2))
    for p_, (a_, b_) in enumerate(zip(starts, ends)):
        design[:, p_] = math.tau * np.clip(t - t[a_], 0.0, t[b_] - t[a_])
    design[:, -2] = -s_int
    sig = None if sigma_phi is None else np.broadcast_to(np.asarray(sigma_phi, dtype=float), (n,)).copy()
    g = float(gamma0)
    for _ in range(2):  # the weights depend weakly on g
        gain = g * np.cos(phi) / r
        a = _weight(design, dts, gain, sig, sigma_f)
        yw = _weight(y0, dts, gain, sig, sigma_f)
        cov = np.linalg.inv(a.T @ a)
        theta = cov @ (a.T @ yw)
        g = max(float(theta[-2]), 0.0)
    if sig is None:
        cov = cov * float(np.sum((a @ theta - yw) ** 2)) / max(n - design.shape[1], 1)
    if return_shifts:
        return g, float(np.sqrt(cov[-2, -2])), theta[:-2].copy()
    return g, float(np.sqrt(cov[-2, -2]))


class DynamicsFit:
    """Result of calibrate_dynamics."""

    def __init__(self, gamma, tau, gamma_se, drift_z, drift_z_se, curve):
        self.gamma, self.tau, self.gamma_se = gamma, tau, gamma_se
        self.drift_z, self.drift_z_se = drift_z, drift_z_se   # vertical drift velocity, A/s
        self.curve = curve                                      # CurveFit: df(z) at the calibration position


def calibrate_dynamics(t, drive, phi, r, z_start, commands, dwells, z_max, sigma_phi=None, sigma_f=None,
                       gamma=None, fit_drift=False, tau_bounds=(0.002, 0.08), drift_bound=0.05, n_basis=24, z0=0.5):
    """Estimate the stage time constant from readings alone; optionally also g = pi f0 / Q and vertical drift.

    The readings must come from height moves that cross the same heights in both directions
    (down and up legs from a known starting height `z_start`; `commands[k]`, `dwells[k]` produced
    reading k + 1; `t` is time since the approach). Equation (2) reads

        phi + 2 pi int df_drive dt = 2 pi int df_eq(z(t)) dt - g int sin(phi)/r dt + constant

    which is linear in g and in the coefficients of df_eq(z) once the true height z(t) is known.
    - z(t) depends on the stage time constant, and a wrong value makes down and up legs disagree
      about df_eq(z), so the time constant is the one that minimises the misfit.
    - With `fit_drift`, z(t) = stage(t) + v t. Drift makes successive legs in the SAME direction
      disagree, which separates it from the time constant; needs at least three legs.
    - One leg alone cannot fix g, because any function of time can be absorbed into the unknown
      curve. Two directions can, but only loosely, so pass `gamma` from `calibrate_gamma` when
      it is available. Repeated height steps at the closest plane followed by a few legs fix g
      well even where there is no lateral contrast: the legs pin the time constant, and once the
      stage has settled after a step only g can account for the rest of the loop's transient
      (Instrument.calibrate, damping fallback).
    Returns a DynamicsFit. Its curve is df_eq against true height, in the frame of the approach.
    """
    t = np.asarray(t, dtype=float)
    n = len(t)
    dts = np.diff(t)
    y0 = accumulated_phase(t, drive, phi, r, 0.0)
    s = np.sin(phi) / r
    s_int = np.concatenate([[0.0], np.cumsum(0.5 * (s[1:] + s[:-1]) * dts)])
    sig = None if sigma_phi is None else np.broadcast_to(np.asarray(sigma_phi, dtype=float), (n,)).copy()
    fixed = gamma is not None
    n_par = n_basis + (1 if fixed else 2)
    d2 = np.diff(np.eye(n_basis), n=2, axis=0)
    pen = np.zeros((n_par, n_par))
    pen[:n_basis, :n_basis] = d2.T @ d2
    target = y0 + gamma * s_int if fixed else y0

    def solve(tau, g_weights, drift=0.0):
        t_fine, z_fine, idx = stage_path(z_start, commands, dwells, tau, substeps=4)
        z_true = z_fine + drift * (t[0] + t_fine)
        b_fine = _basis(z_true, z_max, n_basis, z0)
        cum = np.vstack([np.zeros(n_basis),
                         np.cumsum(0.5 * (b_fine[1:] + b_fine[:-1]) * np.diff(t_fine)[:, None], axis=0)])
        columns = [math.tau * cum[idx]] + ([] if fixed else [-s_int[:, None]]) + [np.ones((n, 1))]
        design = np.hstack(columns)
        gain = g_weights * np.cos(phi) / r
        a = _weight(design, dts, gain, sig, sigma_f)
        yw = _weight(target, dts, gain, sig, sigma_f)
        ata = a.T @ a
        lam = 1e-6 * np.trace(ata[:n_basis, :n_basis]) / np.trace(pen)
        m = ata + lam * pen
        theta = np.linalg.solve(m, a.T @ yw)
        res = a @ theta - yw
        return float(res @ res + lam * theta @ pen @ theta), theta, m, float(res @ res)

    g = float(gamma) if fixed else 0.0
    drift, drift_se = 0.0, float("inf")
    for _ in range(1 if fixed else 2):  # the weights depend weakly on g, so one refinement is enough
        grid = np.geomspace(tau_bounds[0], tau_bounds[1], 16)
        cost = [solve(tau, g)[0] for tau in grid]
        k = int(np.argmin(cost))
        lo, hi = grid[max(k - 1, 0)], grid[min(k + 1, len(grid) - 1)]
        tau = float(minimize_scalar(lambda v: solve(v, g)[0], bounds=(lo, hi), method="bounded",
                                    options={"xatol": 1e-7}).x)
        if fit_drift:
            def joint(p):
                return solve(float(np.exp(np.clip(p[0], np.log(tau_bounds[0]), np.log(tau_bounds[1])))), g,
                             float(np.clip(p[1], -drift_bound, drift_bound)))[0]
            x0 = np.array([math.log(tau), 0.0])
            best = minimize(joint, x0, method="Nelder-Mead",
                            options=dict(initial_simplex=[x0, x0 + [0.05, 0.0], x0 + [0.0, 2e-3]], xatol=1e-5, fatol=1e-6,
                                         maxiter=400))
            tau = float(np.exp(np.clip(best.x[0], np.log(tau_bounds[0]), np.log(tau_bounds[1]))))
            drift = float(np.clip(best.x[1], -drift_bound, drift_bound))
            h = 5e-4
            curvature = (solve(tau, g, drift + h)[0] + solve(tau, g, drift - h)[0] - 2.0 * solve(tau, g, drift)[0]) / h ** 2
            if curvature > 0:
                scale = 1.0 if sig is not None else solve(tau, g, drift)[3] / max(n - n_par, 1)
                drift_se = math.sqrt(2.0 * scale / curvature)
        _, theta, m, rss = solve(tau, g, drift)
        if not fixed:
            g = max(float(theta[n_basis]), 0.0)
    cov = np.linalg.inv(m)
    if sig is None:
        cov = cov * rss / max(n - n_par, 1)
    curve = CurveFit(theta[:n_basis], cov[:n_basis, :n_basis], z_max, n_basis, z0)
    return DynamicsFit(g, tau, 0.0 if fixed else float(np.sqrt(cov[n_basis, n_basis])), drift, drift_se, curve)
