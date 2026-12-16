"""A model across the surface: nested grids of columns, and a Gaussian process at every height.

Why. Lateral structure in the frequency shift is fine near the surface and smooth higher up.
A uniform grid of full columns therefore measures the upper heights far more densely than
they need, and, because every column there is treated alone, carries each column's noise
(and the stored volume's pixel noise) straight into the energy, which weights the upper
heights most.

What this module provides.

1. Nested grids (`nested_axes`). A coarse grid, and finer grids that contain it. Full-height
   columns go on the coarse grid; shorter columns on the finer ones.

2. Tier heights from the data (`unresolved_variance`, `tier_height`). Every measured column is
   predicted from its neighbours on the same grid, height by height. Where what is left over
   is no larger than about twice the column's own noise, the grid is fine enough at that
   height; the finer grid is needed only below the highest height where it is larger.

3. Where to refine (`local_unresolved`). The same leave-one-out residuals, kept as a map across
   the surface: positions are refined in order of how badly their neighbourhood was predicted.

4. The estimate (`SurfaceStack`). At each height, a Gaussian process across the surface on the
   finest grid that reaches that height: a Matern 5/2 kernel whose length, amplitude and an
   extra white term (structure and noise finer than the grid) are fitted at that height by
   maximum likelihood. Where the signal dwarfs the noise it interpolates; where the noise
   dominates it averages over neighbours. On a rectangular grid with one noise level per
   height the algebra factorises (Kronecker), so the fit and the prediction with its variance
   on 40,000 lattice positions cost milliseconds per height.

Simplifications, stated: one noise level per height on a grid (columns of different length on
the same grid are given their mean variance); the kernel is a product of one along x and one
along y; hyperparameters are fitted height by height and then smoothed over height.
"""
import math

import numpy as np
from scipy.linalg import eigh
from scipy.ndimage import median_filter, uniform_filter
from scipy.optimize import minimize

_LEAVE_OUT = np.array([-1.0 / 6.0, 2.0 / 3.0, 2.0 / 3.0, -1.0 / 6.0])  # cubic through the neighbours at -2, -1, +1, +2
_LEAVE_OUT_GAIN = 1.0 + float(np.sum(_LEAVE_OUT ** 2))                 # variance of the residual for a field of pure unit noise


# --- grids ------------------------------------------------------------------------------------
def nested_axes(lo, hi, pitches):
    """Axes for nested grids, coarse to fine. pitches: decreasing, each half the one before.

    The finest axis is centred between lo and hi. Each coarser axis is every other position of
    the next finer one, starting at its first, plus its last position if that was skipped, so
    that every grid reaches both edges of the frame.
    """
    pitches = [float(p) for p in pitches]
    if any(abs(a / b - 2.0) > 1e-9 for a, b in zip(pitches[:-1], pitches[1:])):
        raise ValueError("each pitch must be half the one before")
    fine = pitches[-1]
    n = int(math.floor((hi - lo) / fine + 1e-9)) + 1
    axes = [lo + 0.5 * ((hi - lo) - (n - 1) * fine) + fine * np.arange(n)]
    for _ in pitches[:-1]:
        finer = axes[0]
        coarse = finer[::2]
        if (len(finer) - 1) % 2:
            coarse = np.append(coarse, finer[-1])
        axes.insert(0, coarse)
    return axes


def _uniform_part(axis):
    """Number of leading positions that are evenly spaced (an appended edge position is left out)."""
    steps = np.diff(axis)
    n = len(axis)
    while n > 2 and abs(steps[n - 2] - steps[0]) > 1e-6 * abs(steps[0]):
        n -= 1
    return n


# --- how well do neighbours predict a column --------------------------------------------------
def leave_out_residuals(values):
    """Each interior column minus the cubic through its four neighbours, along x and along y.
    values: [ys, xs, z] on an evenly spaced grid. Returns (along x: [ys, xs-4, z], along y: [ys-4, xs, z]); either may be None."""
    w = _LEAVE_OUT
    rx = ry = None
    if values.shape[1] >= 5:
        rx = values[:, 2:-2] - (w[0] * values[:, :-4] + w[1] * values[:, 1:-3] + w[2] * values[:, 3:-1] + w[3] * values[:, 4:])
    if values.shape[0] >= 5:
        ry = values[2:-2] - (w[0] * values[:-4] + w[1] * values[1:-3] + w[2] * values[3:-1] + w[3] * values[4:])
    return rx, ry


def unresolved_variance(values, stds):
    """Per height: the variance of what a column's neighbours cannot predict about it, beyond its measurement noise.

    values, stds: [ys, xs, z] on an evenly spaced grid. For a field that is pure noise the
    leave-one-out residual has 1 + sum(weights^2) times the noise variance, so that factor is
    divided out before the measurement noise is subtracted. Needs five positions along an axis.
    """
    residuals = [r for r in leave_out_residuals(values) if r is not None]
    if not residuals:
        return np.zeros(values.shape[2])
    mean_square = np.mean([np.mean(r ** 2, axis=(0, 1)) for r in residuals], axis=0)
    return np.maximum(mean_square / _LEAVE_OUT_GAIN - np.mean(np.asarray(stds) ** 2, axis=(0, 1)), 0.0)


def tier_height(z, unresolved_var, noise_var, factor=2.0, run=3):
    """The height below which this grid is too coarse: the top of the lowest range where what
    neighbours cannot predict exceeds `factor` times the column's own noise (in standard
    deviations) at `run` consecutive heights. 0 if the grid is fine enough everywhere."""
    above = np.asarray(unresolved_var) > factor ** 2 * np.asarray(noise_var)
    needed = np.array([above[k:k + run].all() for k in range(len(z) - run + 1)])
    if not needed.any():
        return 0.0
    return float(z[np.where(needed)[0][-1] + run - 1])


def local_unresolved(values, stds):
    """A map [ys, xs] of how badly each position's neighbourhood was predicted: the leave-one-out
    residual variance (measurement noise removed), averaged over the heights given and over a
    3 x 3 neighbourhood. Edge positions, which have no residual of their own, take their neighbours'."""
    rx, ry = leave_out_residuals(values)
    total, count = np.zeros(values.shape[:2]), np.zeros(values.shape[:2])
    if rx is not None:
        total[:, 2:-2] += np.mean(rx ** 2, axis=2)
        count[:, 2:-2] += 1
    if ry is not None:
        total[2:-2] += np.mean(ry ** 2, axis=2)
        count[2:-2] += 1
    known = count > 0
    local = np.where(known, total / np.maximum(count, 1), 0.0) / _LEAVE_OUT_GAIN - np.mean(np.asarray(stds) ** 2, axis=2)
    local = np.where(known, np.maximum(local, 0.0), np.nan)
    filled = np.where(known, local, 0.0)
    weight = uniform_filter(known.astype(float), size=5, mode="nearest")
    spread = uniform_filter(filled, size=5, mode="nearest") / np.maximum(weight, 1e-12)   # for positions with no residual
    local = np.where(known, local, spread)
    return uniform_filter(local, size=3, mode="nearest")


# --- the Gaussian process at one height -------------------------------------------------------
def matern52(distance, length):
    r = math.sqrt(5.0) * np.abs(distance) / length
    return (1.0 + r + r * r / 3.0) * np.exp(-r)


class SurfaceGP:
    """A Gaussian process across the surface at one height, on a rectangular grid with one noise level.

    Model: value = mean + smooth field (variance `signal`, Matern 5/2 of length `length` along
    x times the same along y) + white part (variance `white`: structure and stored noise finer
    than the grid) + measurement noise (variance given).
    """

    def __init__(self, xs, ys, values, noise_var, length, signal, white):
        self.xs, self.ys = np.asarray(xs, dtype=float), np.asarray(ys, dtype=float)
        self.length, self.signal, self.white, self.noise_var = float(length), float(signal), float(white), float(noise_var)
        self.mean = float(np.mean(values))
        self._lx, self._ux = self._eigen(self.xs, self.length)
        self._ly, self._uy = self._eigen(self.ys, self.length)
        self._spectrum = self.signal * np.outer(self._ly, self._lx) + self.noise_var + self.white
        rotated = self._uy.T @ (values - self.mean) @ self._ux
        self._alpha = self._uy @ (rotated / self._spectrum) @ self._ux.T   # (K + noise)^-1 (values - mean), on the grid

    @staticmethod
    def _eigen(axis, length):
        lam, u = eigh(matern52(axis[:, None] - axis[None, :], length))
        return np.maximum(lam, 0.0), u

    def predict(self, x, y):
        """Mean and variance of the smooth field at every (y, x) of the given axes. The variance of a
        stored value at a position not measured is this plus `white`."""
        kx, ky = matern52(np.asarray(x)[:, None] - self.xs[None, :], self.length), matern52(np.asarray(y)[:, None] - self.ys[None, :], self.length)
        mean = self.mean + self.signal * ky @ self._alpha @ kx.T
        bx, by = (kx @ self._ux) ** 2, (ky @ self._uy) ** 2
        var = self.signal - self.signal ** 2 * by @ (1.0 / self._spectrum) @ bx.T
        return mean, np.maximum(var, 0.0)

    def at_samples(self):
        """The smooth field at the grid's own positions."""
        return self.predict(self.xs, self.ys)[0]


def _likelihood_fit(xs, ys, values, noise_var, lengths):
    """Maximum-likelihood length, signal variance and white variance at one height. Returns (length, signal, white)."""
    centred = values - np.mean(values)
    total = max(float(np.var(centred)), 1e-30)
    best = (np.inf, lengths[0], total, 0.0)
    for length in lengths:
        lx, ux = SurfaceGP._eigen(xs, length)
        ly, uy = SurfaceGP._eigen(ys, length)
        spectrum, power = np.outer(ly, lx), (uy.T @ centred @ ux) ** 2

        def cost(p):
            variance = math.exp(p[0]) * spectrum + noise_var + math.exp(p[1])
            return 0.5 * float(np.sum(power / variance + np.log(variance)))

        for start in ((math.log(total), math.log(0.05 * total + 1e-30)), (math.log(0.2 * total), math.log(0.5 * total + 1e-30))):
            result = minimize(cost, start, method="Nelder-Mead", options=dict(xatol=1e-2, fatol=1e-4, maxiter=150))
            if result.fun < best[0]:
                best = (float(result.fun), float(length), math.exp(result.x[0]), math.exp(result.x[1]))
    return best[1:]


class SurfaceStack:
    """Gaussian processes at a stack of heights on one grid, with hyperparameters fitted at each height and smoothed over height."""

    def __init__(self, xs, ys, values, noise_var, n_lengths=9, smooth=5):
        """values: [ys, xs, z]. noise_var: measurement variance, per height [z] or per sample [ys, xs, z] (its mean per height is used)."""
        self.xs, self.ys = np.asarray(xs, dtype=float), np.asarray(ys, dtype=float)
        values = np.asarray(values, dtype=float)
        noise = np.asarray(noise_var, dtype=float)
        self.noise_var = noise if noise.ndim == 1 else noise.mean(axis=(0, 1))
        pitch = float(min(np.min(np.diff(self.xs)), np.min(np.diff(self.ys))))
        span = float(max(self.xs[-1] - self.xs[0], self.ys[-1] - self.ys[0]))
        lengths = np.geomspace(0.75 * pitch, max(0.6 * span, 3.0 * pitch), n_lengths)
        fitted = np.array([_likelihood_fit(self.xs, self.ys, values[:, :, k], self.noise_var[k], lengths) for k in range(values.shape[2])])
        logs = np.log(np.maximum(fitted, 1e-30))
        if smooth > 1 and values.shape[2] >= smooth:
            logs = median_filter(logs, size=(smooth, 1), mode="nearest")
        self.length, self.signal, self.white = np.exp(logs).T
        self.layers = [SurfaceGP(self.xs, self.ys, values[:, :, k], self.noise_var[k], self.length[k], self.signal[k], self.white[k])
                       for k in range(values.shape[2])]
        self.values = values

    def predict(self, x, y):
        """Mean [y, x, z] and variance [y, x, z] of the smooth field on the given axes."""
        out = [layer.predict(x, y) for layer in self.layers]
        return np.stack([m for m, _ in out], axis=2), np.stack([v for _, v in out], axis=2)

    def residuals(self):
        """Measured values minus the smooth field at the samples, [ys, xs, z]: what the model calls noise."""
        return self.values - np.stack([layer.at_samples() for layer in self.layers], axis=2)


def fine_structure(stack, x, y, z, upper_fraction=0.5):
    """The part of the model's scatter that is real structure finer than the grid, recovered near the columns. [y, x, z].

    Why. The smooth field cannot follow structure finer than the grid, so near the surface on a
    coarse grid the fit puts much of it in the scatter (`white`: on a 1 A grid at the closest
    plane about 0.19 Hz, against 0.03-0.06 Hz of column noise). Discarding it everywhere loses
    information exactly where it is best known: a position 0.1 A from a measured column shares
    most of that column's fine structure. Plain interpolation keeps it, which is why it beat the
    model on the 1 A grid below 1 A (16 Dec benchmark, 0.074 against 0.091 Hz).

    How. A residual (column minus smooth field) is structure finer than the grid, plus scatter
    that no neighbour shares (the volume's own pixel noise, or a real instrument's repeatability),
    plus measurement noise. High up the field is fully resolved, so the scatter left there is the
    second kind alone: its median over the upper heights is taken as its level at every height
    (`floor`). The expected structure in a residual is then the share (white - floor) / (white +
    noise) of it, and that share of the residuals is interpolated across the surface with a cubic
    spline, which reproduces it at the columns and lets it fade between them.

    Measured offline on the stored volume with column noise (16 Dec): on a 1 A grid the frequency
    shift error falls from 0.058 to 0.050 Hz (0.5 s columns) and from 0.056 to 0.048 Hz (1 s),
    below interpolation's 0.056 and 0.052, with the energy unchanged; on a 0.5 A grid it gains
    little, as it should. Recovering the whole residual instead, without the floor, gains as much
    in frequency shift but raises the energy error by 40-90%, because it adds back the scatter
    high up, which the energy weights most and which no position shares with its neighbours.
    The error bars are left as they are (smooth field's variance plus the whole white part): the
    recovered part is not taken off them, so they stay on the wide side near the columns.
    """
    from scipy.interpolate import RectBivariateSpline
    z = np.asarray(z, dtype=float)
    upper = z >= upper_fraction * float(np.max(z))
    floor = float(np.median(stack.white[upper])) if upper.any() else 0.0
    share = np.maximum(stack.white - floor, 0.0) / np.maximum(stack.white + stack.noise_var, 1e-30)
    residuals = stack.residuals()
    lx, ly = np.clip(np.asarray(x, dtype=float), stack.xs[0], stack.xs[-1]), np.clip(np.asarray(y, dtype=float), stack.ys[0], stack.ys[-1])
    kx, ky = min(3, len(stack.xs) - 1), min(3, len(stack.ys) - 1)
    out = np.zeros((len(ly), len(lx), len(z)))
    for k in np.nonzero(share > 0.0)[0]:
        out[:, :, k] = RectBivariateSpline(stack.ys, stack.xs, share[k] * residuals[:, :, k], kx=kx, ky=ky)(ly, lx)
    return out, share, floor


def height_correlation(residuals):
    """Correlation between heights of what the model calls noise, estimated across positions. [z, z]."""
    flat = residuals.reshape(-1, residuals.shape[-1])
    flat = flat - flat.mean(axis=0)
    cov = flat.T @ flat / max(len(flat) - 1, 1)
    scale = np.sqrt(np.maximum(np.diag(cov), 1e-30))
    return cov / np.outer(scale, scale)
