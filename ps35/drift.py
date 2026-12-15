"""Drift estimation from a small reference patch of the tunneling-current image.

The tunneling current is a sharp position gauge: laterally it carries the image of the molecule,
and vertically it falls about tenfold per angstrom. A patch of the current image recorded once
(the reference), together with a second patch slightly higher (which gives the vertical
sensitivity of every pixel directly, with no model of the decay), lets any later patch at the
same nominal position be registered in three dimensions:

    ln I_new(x, y) = ln I_ref(x + rx, y + ry) + (d ln I / dz)(x, y) * rz

(rx, ry, rz) is how far the tip really is from where it is believed to be. Pixels are weighted
by current squared, which is the right weight for ln I when the current noise is the same on
every pixel, and the covariance is scaled by the scatter of the residuals, so no noise level
has to be supplied.

`DriftTracker` turns such displacements into a drift velocity. Drift is modelled as a constant
velocity, as in the simulator, so displacement grows linearly from the time of the reference.
"""
from dataclasses import dataclass

import numpy as np
from scipy.interpolate import RectBivariateSpline


@dataclass(frozen=True)
class Registration:
    shift: np.ndarray       # (rx, ry, rz) in angstrom
    cov: np.ndarray         # 3 x 3
    rms_residual: float     # of ln I, weighted
    clipped: bool           # the lateral shift ran into the limit the patch can register: not to be trusted


class PatchReference:
    """A reference patch on a regular grid: ln I at the patch height and its vertical sensitivity."""

    def __init__(self, xs, ys, current_low, current_high, dz, margin=1):
        """xs, ys: pixel coordinates (ascending). current_*: arrays [y, x] at the patch height and dz above it.
        margin: rim, in pixels, left out of the comparison; it is the largest lateral shift that can be registered."""
        self.xs, self.ys = np.asarray(xs, dtype=float), np.asarray(ys, dtype=float)
        self.margin = int(margin)
        self._inner = (slice(self.margin, -self.margin), slice(self.margin, -self.margin))
        self.max_shift = self.margin * float(self.xs[1] - self.xs[0])
        floor = 1e-3 * float(np.max(current_low))
        low = np.maximum(np.asarray(current_low, dtype=float), floor)
        high = np.maximum(np.asarray(current_high, dtype=float), floor)
        self._log = RectBivariateSpline(self.ys, self.xs, np.log(low), kx=3, ky=3, s=0.0)
        self.sensitivity = (np.log(high) - np.log(low)) / dz   # d ln I / dz per pixel, 1/angstrom
        self._floor = floor
        self.information = self._information(low)

    # The spline is built on (y, x), and scipy names derivative orders after ITS first and second
    # argument: its "dx" is along our y, its "dy" along our x.
    def _d_dx(self, y, x):
        return self._log.ev(y, x, dx=0, dy=1)

    def _d_dy(self, y, x):
        return self._log.ev(y, x, dx=1, dy=0)

    def _information(self, current):
        """Smallest eigenvalue of the information matrix per unit ln-noise: how well this patch pins the shift."""
        yy, xx = np.meshgrid(self.ys, self.xs, indexing="ij")
        inner = self._inner
        jac = np.stack([self._d_dx(yy, xx)[inner].ravel(), self._d_dy(yy, xx)[inner].ravel(),
                        self.sensitivity[inner].ravel()], axis=1)
        w = (current[inner].ravel() / current.max()) ** 2
        return float(np.linalg.eigvalsh(jac.T @ (jac * w[:, None]))[0])

    def predicted_se(self, current_se):
        """Standard errors of (rx, ry, rz) expected from this patch, given the standard error of each pixel's
        current (array like the patch, or one number). Tells, before any time has passed, whether the patch can
        serve as a reference at all."""
        yy, xx = np.meshgrid(self.ys, self.xs, indexing="ij")
        inner = self._inner
        jac = np.stack([self._d_dx(yy, xx)[inner].ravel(), self._d_dy(yy, xx)[inner].ravel(),
                        self.sensitivity[inner].ravel()], axis=1)
        current = np.exp(self._log.ev(yy, xx))[inner].ravel()
        noise = np.broadcast_to(np.asarray(current_se, dtype=float), yy.shape)[inner].ravel()
        w = (current / np.maximum(noise, 1e-12)) ** 2 / 2.0   # the reference and the new patch are both noisy
        normal = jac.T @ (jac * w[:, None])
        if np.linalg.cond(normal) > 1e12:
            return np.full(3, np.inf)
        return np.sqrt(np.diag(np.linalg.inv(normal)))

    def register(self, current_new):
        """Displacement of a new patch recorded at the same nominal pixels. Uses the inner pixels only,
        so the reference is never extrapolated for shifts up to `max_shift`."""
        new = np.maximum(np.asarray(current_new, dtype=float), self._floor)
        yy, xx = np.meshgrid(self.ys, self.xs, indexing="ij")
        inner = self._inner
        y, x, target = yy[inner].ravel(), xx[inner].ravel(), np.log(new[inner]).ravel()
        sens = self.sensitivity[inner].ravel()
        w = (new[inner].ravel() / new.max()) ** 2
        limit = self.max_shift
        r = np.zeros(3)
        for _ in range(8):  # Gauss-Newton; the problem is nearly linear for sub-pixel shifts
            xs_, ys_ = x + r[0], y + r[1]
            model = self._log.ev(ys_, xs_) + sens * r[2]
            jac = np.stack([self._d_dx(ys_, xs_), self._d_dy(ys_, xs_), sens], axis=1)
            normal = jac.T @ (jac * w[:, None])
            step = np.linalg.solve(normal, jac.T @ (w * (target - model)))
            r = r + step
            r[:2] = np.clip(r[:2], -limit, limit)
        res = target - (self._log.ev(y + r[1], x + r[0]) + sens * r[2])
        var = float(np.sum(w * res ** 2) / max(len(res) - 3, 1))
        clipped = bool(np.any(np.abs(r[:2]) >= limit * (1.0 - 1e-9)))
        return Registration(r, np.linalg.inv(normal) * var, float(np.sqrt(var)), clipped)


class DriftTracker:
    """Constant-velocity drift from displacements measured at later times, per axis.

    Each observation is the total displacement D since its reference was recorded, with its
    standard deviation; the velocity is the weighted least-squares slope of D against elapsed
    time through the origin. An independent prior on a velocity (for instance the vertical
    drift seen during calibration) can be added.

    Every displacement is measured against the same reference patch, whose own error is therefore
    common to all of them and does not average out. It is allowed for by a floor on the standard
    error: (error of the reference) / (longest elapsed time). `rebase` starts afresh when a new
    reference is recorded, keeping what was learned so far as a prior.
    """

    def __init__(self):
        self._num = np.zeros(3)
        self._den = np.zeros(3)
        self._prior_num = np.zeros(3)
        self._prior_den = np.zeros(3)
        self._t_max = 0.0
        self._reference_se = np.zeros(3)
        self.velocity = np.zeros(3)                 # angstrom per second
        self.velocity_se = np.full(3, np.inf)
        self.n_observations = 0

    def add_prior(self, axis, velocity, se):
        if np.isfinite(se) and se > 0:
            self._prior_num[axis] += velocity / se ** 2
            self._prior_den[axis] += 1.0 / se ** 2
            self._update()

    def add(self, elapsed_s, displacement, displacement_se):
        """displacement, displacement_se: length-3 arrays; elapsed_s: time since the reference was recorded."""
        w = 1.0 / np.maximum(np.asarray(displacement_se, dtype=float), 1e-12) ** 2
        self._num += w * elapsed_s * np.asarray(displacement, dtype=float)
        self._den += w * elapsed_s ** 2
        self._t_max = max(self._t_max, float(elapsed_s))
        self.n_observations += 1
        self._update()

    def set_reference_error(self, se):
        """Error of the reference patch's own position, per axis (its noise and any smearing by drift while it was recorded)."""
        self._reference_se = np.broadcast_to(np.asarray(se, dtype=float), (3,)).copy()
        self._update()

    def rebase(self, extra_se=0.0):
        """A new reference has been recorded: keep the present estimate as a prior (its error enlarged by
        `extra_se`, per axis) and forget the observations made against the old reference."""
        known = np.isfinite(self.velocity_se)
        se = np.sqrt(np.where(known, self.velocity_se, 1.0) ** 2 + np.asarray(extra_se, dtype=float) ** 2)
        self._prior_num = np.where(known, self.velocity / se ** 2, 0.0)
        self._prior_den = np.where(known, 1.0 / se ** 2, 0.0)
        self._num, self._den, self._t_max = np.zeros(3), np.zeros(3), 0.0
        self._update()

    def _update(self):
        # the patch observations, with the floor for the shared reference, then combined with any prior
        num, den = self._prior_num.copy(), self._prior_den.copy()
        if self._t_max > 0.0:
            var = 1.0 / self._den + (self._reference_se / self._t_max) ** 2
            num += (self._num / self._den) / var
            den += 1.0 / var
        known = den > 0
        self.velocity = np.where(known, num / np.where(known, den, 1.0), 0.0)
        self.velocity_se = np.where(known, 1.0 / np.sqrt(np.where(known, den, 1.0)), np.inf)
