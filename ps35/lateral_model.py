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

5. Fine structure (`fine_structure`). What the smooth field leaves out at a column is partly real
   structure finer than the grid; that part is interpolated back near the columns. Without it the
   model lost to plain interpolation below 1 A on a 1 A grid.

6. Any substrate region (17 Dec; `substrate_regions`, `corner_blocks`, `region_weights`). The
   substrate curve is the mean over the lattice's substrate region, by default four corner
   squares. Any boolean region works: its connected parts are taken in the order of their first
   pixel, row by row; a rectangular part is one block, any other is cut into rectangles. Where
   the parts differ in size, or hold different numbers of the curves averaged, the mean over the
   region weights each curve by its part's pixels over the part's number of curves (the extra
   columns' mean; the model's variance of that mean weights the blocks by their pixels). For the
   default corner squares everything is computed exactly as before (the plain mean). Every part
   gets its own extra columns (strategies.corner_points), up to a fixed number for a region of
   many parts.

Simplifications, stated: one noise level per height on a grid; the kernel is a product of one
along x and one along y; hyperparameters are fitted height by height, smoothed over height,
and the length is not allowed to decrease with height.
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
    x times the same along y) + scatter that is independent from one position to the next
    (variance `nugget`: the columns' measurement noise, and structure and stored noise finer
    than the grid, together).
    (A quadratic surface in place of the constant mean was tried and rejected: near the surface
    it misbehaves at the corners, exactly where the substrate curve is read. Where a height has
    no signal the model is the constant mean, the frame's mean; see estimate_volume on why the
    substrate curve is no longer read from the model.)
    """

    def __init__(self, xs, ys, values, length, signal, nugget):
        self.xs, self.ys = np.asarray(xs, dtype=float), np.asarray(ys, dtype=float)
        self.length, self.signal, self.nugget = float(length), float(signal), float(nugget)
        self.mean = float(np.mean(values))
        self._lx, self._ux = self._eigen(self.xs, self.length)
        self._ly, self._uy = self._eigen(self.ys, self.length)
        self._spectrum = self.signal * np.outer(self._ly, self._lx) + self.nugget
        rotated = self._uy.T @ (values - self.mean) @ self._ux
        self._alpha = self._uy @ (rotated / self._spectrum) @ self._ux.T   # (K + noise)^-1 (values - mean), on the grid

    @staticmethod
    def _eigen(axis, length):
        lam, u = eigh(matern52(axis[:, None] - axis[None, :], length))
        return np.maximum(lam, 0.0), u

    def predict(self, x, y):
        """Mean and variance of the smooth field at every (y, x) of the given axes."""
        kx, ky = matern52(np.asarray(x)[:, None] - self.xs[None, :], self.length), matern52(np.asarray(y)[:, None] - self.ys[None, :], self.length)
        mean = self.mean + self.signal * ky @ self._alpha @ kx.T
        bx, by = (kx @ self._ux) ** 2, (ky @ self._uy) ** 2
        var = self.signal - self.signal ** 2 * by @ (1.0 / self._spectrum) @ bx.T
        return mean, np.maximum(var, 0.0)

    def at_samples(self):
        """The smooth field at the grid's own positions."""
        return self.predict(self.xs, self.ys)[0]

    def mean_variance(self, blocks, weights=None):
        """Variance of the smooth field's mean over a union of equally large rectangular blocks, each given as (x positions, y positions).
        Unlike the variance at one position, this needs the covariance between positions; on a grid it still factorises.
        weights: for blocks of different sizes, each block's share of the mean (its number of positions); None is equal shares."""
        ax = [matern52(np.asarray(bx)[:, None] - self.xs[None, :], self.length).mean(axis=0) for bx, _ in blocks]
        ay = [matern52(np.asarray(by)[:, None] - self.ys[None, :], self.length).mean(axis=0) for _, by in blocks]
        if weights is None:
            rotated = sum(np.outer(self._uy.T @ y, self._ux.T @ x) for x, y in zip(ax, ay)) / len(blocks)
            prior = np.mean([[matern52(np.asarray(b1[0])[:, None] - np.asarray(b2[0])[None, :], self.length).mean()
                              * matern52(np.asarray(b1[1])[:, None] - np.asarray(b2[1])[None, :], self.length).mean() for b2 in blocks] for b1 in blocks])
        else:
            w = np.asarray(weights, dtype=float) / float(np.sum(weights))
            rotated = sum(wb * np.outer(self._uy.T @ y, self._ux.T @ x) for wb, x, y in zip(w, ax, ay))
            prior = sum(w1 * w2 * matern52(np.asarray(b1[0])[:, None] - np.asarray(b2[0])[None, :], self.length).mean()
                        * matern52(np.asarray(b1[1])[:, None] - np.asarray(b2[1])[None, :], self.length).mean()
                        for w1, b1 in zip(w, blocks) for w2, b2 in zip(w, blocks))
        return max(self.signal * float(prior) - self.signal ** 2 * float(np.sum(rotated ** 2 / self._spectrum)), 0.0)


def _likelihood_fit(xs, ys, values, lengths):
    """Maximum-likelihood length, signal variance and nugget at one height. Returns (length, signal, nugget)."""
    centred = values - np.mean(values)
    total = max(float(np.var(centred)), 1e-30)
    best = (np.inf, lengths[0], total, total)
    for length in lengths:
        lx, ux = SurfaceGP._eigen(xs, length)
        ly, uy = SurfaceGP._eigen(ys, length)
        spectrum, power = np.outer(ly, lx), (uy.T @ centred @ ux) ** 2

        def cost(p):
            variance = math.exp(p[0]) * spectrum + math.exp(p[1])
            return 0.5 * float(np.sum(power / variance + np.log(variance)))

        for start in ((math.log(total), math.log(0.05 * total)), (math.log(0.2 * total), math.log(0.5 * total))):
            result = minimize(cost, start, method="Nelder-Mead", options=dict(xatol=1e-2, fatol=1e-4, maxiter=150))
            if result.fun < best[0]:
                best = (float(result.fun), float(length), math.exp(result.x[0]), math.exp(result.x[1]))
    return best[1:]


class SurfaceStack:
    """Gaussian processes at a stack of heights on one grid, with hyperparameters fitted at each height and smoothed over height.

    The scatter between neighbouring positions (`nugget`) is fitted, not taken from the columns'
    own error bars, so the estimate itself does not depend on how well those bars are calibrated.
    The bars are needed for one thing: to say how much of that scatter is the stored volume's own
    (`white`: what a position not measured will also show) and how much is measurement noise
    (which it will not). white = nugget - reported noise. This is right only as far as the
    reported noise is: it holds for the standard column fit, whose bars cover 92-97%
    (check_instrument.py); a more flexible fit over-states its noise and would need its own
    calibration. Calibrating at the top heights was tried and rejected: the scatter there is
    10-40% above the reported noise because of the stored volume's pixel noise, not because the
    bars are wrong.
    """

    def __init__(self, xs, ys, values, noise_var, n_lengths=9, smooth=5):
        """values: [ys, xs, z]. noise_var: the columns' reported measurement variance, per height [z] or per sample [ys, xs, z] (its mean per height is used)."""
        self.xs, self.ys = np.asarray(xs, dtype=float), np.asarray(ys, dtype=float)
        values = np.asarray(values, dtype=float)
        noise = np.asarray(noise_var, dtype=float)
        self.noise_var = noise if noise.ndim == 1 else noise.mean(axis=(0, 1))
        pitch = float(min(np.min(np.diff(self.xs)), np.min(np.diff(self.ys))))
        span = float(max(self.xs[-1] - self.xs[0], self.ys[-1] - self.ys[0]))
        lengths = np.geomspace(0.75 * pitch, max(0.6 * span, 3.0 * pitch), n_lengths)
        n_z = values.shape[2]
        fitted = np.array([_likelihood_fit(self.xs, self.ys, values[:, :, k], lengths) for k in range(n_z)])
        log_length = np.log(fitted[:, 0])
        if smooth > 1 and n_z >= smooth:
            log_length = median_filter(log_length, size=smooth, mode="nearest")
        # A field can only get smoother with height. Left free, the fit at the top heights, where little signal is left,
        # sometimes picks a short length with a tiny amplitude; that flattens the field there and pulls bare gold
        # towards the frame's mean. So the length is not allowed to fall with height, and the amplitudes are refitted.
        length = np.exp(np.maximum.accumulate(log_length))
        refitted = np.array([_likelihood_fit(self.xs, self.ys, values[:, :, k], [length[k]]) for k in range(n_z)])
        logs = np.log(np.maximum(refitted[:, 1:], 1e-30))
        if smooth > 1 and n_z >= smooth:
            logs = median_filter(logs, size=(smooth, 1), mode="nearest")
        self.length = length
        self.signal, self.nugget = np.exp(logs).T
        self.white = np.maximum(self.nugget - self.noise_var, 0.0)
        self.layers = [SurfaceGP(self.xs, self.ys, values[:, :, k], self.length[k], self.signal[k], self.nugget[k]) for k in range(n_z)]
        self.values = values

    def predict(self, x, y):
        """Mean [y, x, z] and variance [y, x, z] of the smooth field on the given axes."""
        out = [layer.predict(x, y) for layer in self.layers]
        return np.stack([m for m, _ in out], axis=2), np.stack([v for _, v in out], axis=2)

    def residuals(self):
        """Measured values minus the smooth field at the samples, [ys, xs, z]: what the model calls noise."""
        return self.values - np.stack([layer.at_samples() for layer in self.layers], axis=2)

    def mean_variance(self, blocks, weights=None):
        """Per height, the variance of the smooth field's mean over a union of rectangular blocks (see SurfaceGP.mean_variance)."""
        return np.array([layer.mean_variance(blocks, weights) for layer in self.layers])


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


# --- the substrate region ---------------------------------------------------------------------
def substrate_regions(mask):
    """The connected parts of a substrate region [y, x] (pixels that touch at a side or a corner), each as (rows, columns)
    index arrays in raster order, the parts in the order of their first pixel, row by row (for the four corner squares:
    low y before high y, low x before high x)."""
    from scipy.ndimage import label
    labels, n = label(np.asarray(mask, dtype=bool), structure=np.ones((3, 3), dtype=int))
    parts = [np.nonzero(labels == k) for k in range(1, n + 1)]
    parts.sort(key=lambda part: (int(part[0][0]), int(part[1][0])))
    return parts


def _rectangles(rows, cols):
    """One part as rectangles of index ranges (r0, r1, c0, c1), inclusive: the part itself if it is a rectangle; otherwise the
    runs of consecutive columns in each row, with consecutive rows of identical runs merged, in order of row, then column."""
    r0, r1, c0, c1 = int(rows.min()), int(rows.max()), int(cols.min()), int(cols.max())
    if len(rows) == (r1 - r0 + 1) * (c1 - c0 + 1):
        return [(r0, r1, c0, c1)]
    runs = {}
    for r in range(r0, r1 + 1):
        c = np.sort(cols[rows == r])
        breaks = np.nonzero(np.diff(c) > 1)[0]
        runs[r] = tuple(zip(np.r_[c[0], c[breaks + 1]].tolist(), np.r_[c[breaks], c[-1]].tolist()))
    out, start = [], r0
    for r in range(r0 + 1, r1 + 2):
        if r > r1 or runs[r] != runs[start]:
            out += [(start, r - 1, a, b) for a, b in runs[start]]
            start = r
    return out


def corner_blocks(x, y, corner_mask):
    """The substrate region of a lattice (by default its corner squares) as rectangular blocks (x positions, y positions), in the
    order of substrate_regions; a part that is not a rectangle gives several blocks."""
    x, y = np.asarray(x), np.asarray(y)
    return [(x[np.arange(c0, c1 + 1)], y[np.arange(r0, r1 + 1)])
            for rows, cols in substrate_regions(corner_mask) for r0, r1, c0, c1 in _rectangles(rows, cols)]


def block_weights(blocks):
    """None if the blocks are equally large (mean_variance's equal shares are then exact), else each block's number of positions."""
    sizes = [len(bx) * len(by) for bx, by in blocks]
    return None if len(set(sizes)) <= 1 else np.array(sizes, dtype=float)


def default_corners(mask):
    """Whether a substrate region is the default one: the four corner squares of reference.CORNER pixels."""
    from reference import CORNER, corner_mask
    mask = np.asarray(mask, dtype=bool)
    return mask.ndim == 2 and bool(np.array_equal(mask, corner_mask(mask.shape, CORNER)))


def region_weights(x, y, mask, points):
    """Weights that make a mean of curves measured at `points` (x, y) the mean over the substrate region [y, x]: each curve gets its
    part's number of pixels divided by the number of curves in that part (a part without a curve drops out; a point whose nearest
    pixel is outside the region gets 0). None, the plain mean, for the default corner squares (as before 17 Dec) and wherever
    the weights all come out equal."""
    if default_corners(mask):
        return None
    parts = substrate_regions(mask)
    sizes = [len(rows) for rows, _ in parts]
    label = np.zeros(np.shape(mask), dtype=int)
    for k, (rows, cols) in enumerate(parts, 1):
        label[rows, cols] = k
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    which = [int(label[int(np.argmin(np.abs(y - py))), int(np.argmin(np.abs(x - px)))]) for px, py in points]
    counts = {k: which.count(k) for k in set(which)}
    weights = np.array([sizes[k - 1] / counts[k] if k else 0.0 for k in which])
    if not weights.size or weights.sum() <= 0 or np.ptp(weights) <= 1e-12 * weights.max():
        return None
    return weights / weights.sum()


# --- from a grid of columns to the volume -------------------------------------------------------
SUBSTRATE_OPTIONS = ("extra", "model+extra")


def estimate_volume(xs, ys, values, stds, x, y, z, corner_mask, to_energy_row=None, pitch=None, corner_values=None, corner_stds=None,
                    substrate="extra", corner_weights=None):
    """The volume from a regular grid of full columns.

    xs, ys: grid axes. values, stds: [ys, xs, z] columns and their error bars at heights z.
    x, y: lattice axes; corner_mask [y, x]: the squares whose mean is the substrate curve (any substrate region, section 6).
    to_energy_row: the row of the conversion that gives the energy at the closest plane (meV per Hz at each height), for energy error bars.
    corner_values, corner_stds: [n, z] extra columns measured inside the corner squares, if any. The substrate curve is then the
    plain mean of these columns; without them, the model's mean over the corner squares.
    corner_weights: [n] weights of the extra columns in their mean (region_weights), for a region whose parts differ in size;
    None, the default, is the plain mean.
    substrate: "extra" (since 16 Dec) as just said, or "model+extra", the behaviour before, kept only to reproduce runs scored
    before 16 Dec: the model's corner mean and the extra columns' mean, weighted by their variances.
    Returns (df [y, x, z], std [y, x, z], substrate_df [z], energy_std [y, x] or None, info).

    std is that of a stored value at a position not measured: the smooth field's uncertainty plus
    the white part. energy_std is that of the molecule-specific energy at the closest plane: the
    same uncertainty at the position, and that of the substrate curve, each carried through the
    conversion with the correlation over height that the model's residuals show. It is on the
    wide side by construction: the white part is counted in full, as if all of it were real
    structure, although some of it is pixel noise that a smoothed reference does not contain.
    Counting only the smooth field's uncertainty covered too little (about half).

    The substrate curve from the extra columns alone (16 Dec). Above about 7 A the smooth field between the corner squares
    and the rest of the frame is weaker than the columns' noise there, so at most of those heights the per-height fit finds
    no signal (45-67% of them in the benchmark runs) and the model is its constant mean: the frame's mean, which holds the
    molecule's long-range attraction, and whose stated variance is almost nothing. The weighting then gave the extra columns
    6-13% of the weight there, and the substrate curve carried +2.1 meV (real volume) and +3.1 meV (generated volumes) into
    every molecule-specific energy at the closest plane, where the energy weighs these heights most. Weighting by variance
    cannot see a bias. Column noise alone causes it (the stored volume at the grid's positions plus noise drawn from the
    columns' own error bars loses the signal at 18-100% of those heights); the columns' fitted values add to it, reading
    bare gold about 10 mHz lower than the molecule at 8.5 A on the real volume, which alone loses the signal at 55%.
    The extra columns are measured where the curve is defined, so neither matters to them. Their own offset is +0.6 meV on
    average, against a stated error of about 1 meV.
    Tested on the benchmark runs, rebuilt from their saved columns (energy error at the closest plane, means; runs that share
    a seed and setting share their column noise, so they are also counted as groups): seed 1 of the generated volumes,
    not looked at before the choice, 3.63 -> 1.83 meV, lower in 9 of 9 runs; the real volume's seeds 2-3 2.49 -> 2.19,
    lower in 6 of 6 groups; seeds 2-3 of the generated volumes 2.66 -> 1.67, lower in 6 of 6 groups. The real volume's seed 1
    (2.71 -> 2.12) is where it was chosen among the five options tried (extra; model+extra; every corner column; model+extra
    with a bias term; the model's corner mean with its constant mean replaced by the extras' mean). It does not help with
    1 A grids of 0.25 s columns (simulator default at 163 s: 2.45 -> 2.58 meV over three seeds, 2.11 / 2.37 / 3.26). There the
    grid's columns read the upper heights low by an amount common to all of them, which the old curve, made from the same
    columns, cancelled; it leaves the frequency shift an offset of its own (-0.9 meV at that setting), so even the
    reference's own substrate curve would give 2.54 meV there. The curve now rests on the 36 extra columns, measured last,
    so drift tracking matters for it too (60x drift without tracking: 30.8 -> 38.6 meV, a case every method fails).
    """
    values, stds = np.array(values, dtype=float), np.array(stds, dtype=float)
    # a column whose own error bar at a height is far above its neighbours' is not trusted there
    typical = np.median(stds, axis=(0, 1))
    doubtful = stds > 5.0 * typical
    if doubtful.any():
        padded = np.pad(values, ((1, 1), (1, 1), (0, 0)), mode="edge")
        around = np.median(np.stack([padded[1 + dj:padded.shape[0] - 1 + dj, 1 + di:padded.shape[1] - 1 + di]
                                     for dj in (-1, 0, 1) for di in (-1, 0, 1) if (dj, di) != (0, 0)]), axis=0)
        values[doubtful] = around[doubtful]
        stds[doubtful] = np.broadcast_to(typical, stds.shape)[doubtful]
    noise_var = np.median(stds ** 2, axis=(0, 1))
    stack = SurfaceStack(xs, ys, values, noise_var)
    df, var = stack.predict(x, y)
    fine, fine_share, white_floor = fine_structure(stack, x, y, z)
    df = df + fine
    std = np.sqrt(var + stack.white)
    if substrate not in SUBSTRATE_OPTIONS:
        raise ValueError(f"substrate must be one of {SUBSTRATE_OPTIONS}, not {substrate!r}")
    n_corner = 0 if corner_values is None else len(corner_values)
    if n_corner and corner_weights is None:
        own = np.mean(corner_values, axis=0)
        own_var = (np.median(np.asarray(corner_stds) ** 2, axis=0) + stack.white) / n_corner   # each column: its noise and its position's white part
    elif n_corner:
        w = np.asarray(corner_weights, dtype=float) / float(np.sum(corner_weights))
        own = w @ np.asarray(corner_values, dtype=float)
        own_var = (np.median(np.asarray(corner_stds) ** 2, axis=0) + stack.white) * float(np.sum(w ** 2))
    if n_corner and substrate == "extra":
        substrate_df, substrate_var = own, own_var
    else:
        substrate_df = df[corner_mask].mean(axis=0)
        blocks = corner_blocks(np.asarray(x), np.asarray(y), corner_mask)
        substrate_var = stack.mean_variance(blocks, block_weights(blocks))
        if n_corner:                                                                           # "model+extra"
            weight = substrate_var / np.maximum(substrate_var + own_var, 1e-30)               # the weight of the extra columns' mean
            substrate_df = (1.0 - weight) * substrate_df + weight * own
            substrate_var = substrate_var * own_var / np.maximum(substrate_var + own_var, 1e-30)
    energy_std = None
    if to_energy_row is not None:
        rho = height_correlation(stack.residuals())
        field = np.sqrt(var + stack.white) * to_energy_row
        offset = np.sqrt(substrate_var) * to_energy_row
        energy_std = np.sqrt(np.maximum(np.einsum("yxi,ij,yxj->yx", field, rho, field), 0.0) + max(float(offset @ rho @ offset), 0.0))
    # which pitch would be too coarse below which height, judged from the columns alone
    too_coarse, step = {}, 1
    pitch = float(np.median(np.diff(xs))) if pitch is None else float(pitch)
    while len(xs[::step]) >= 5 and len(ys[::step]) >= 5:
        coarse, coarse_std = values[::step, ::step], stds[::step, ::step]
        too_coarse[f"{pitch * step:g}"] = tier_height(z, unresolved_variance(coarse, coarse_std), np.mean(coarse_std ** 2, axis=(0, 1)))
        step *= 2
    at = lambda h: int(np.argmin(np.abs(np.asarray(z) - h)))  # noqa: E731
    info = dict(too_coarse_below=too_coarse, n_doubtful=int(doubtful.sum()), n_corner_columns=int(n_corner),
                length_a={f"{h:g}": float(stack.length[at(h)]) for h in (0.0, 1.0, 3.0, 5.0)},
                white_hz={f"{h:g}": float(np.sqrt(stack.white[at(h)])) for h in (0.0, 1.0, 3.0, 5.0)},
                white_floor_hz=float(np.sqrt(white_floor)),
                fine_share={f"{h:g}": float(fine_share[at(h)]) for h in (0.0, 1.0, 3.0, 5.0)},
                noise_hz={f"{h:g}": float(np.sqrt(noise_var[at(h)])) for h in (0.0, 1.0, 3.0, 5.0)},
                substrate_std_hz={f"{h:g}": float(np.sqrt(substrate_var[at(h)])) for h in (0.0, 1.0, 3.0, 5.0)},
                substrate=substrate if n_corner else "model")
    return df, std, substrate_df, energy_std, info

