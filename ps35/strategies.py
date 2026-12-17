"""Acquisition methods as interchangeable policies.

A policy is handed an Instrument (not yet approached) and a Lattice (where the answer is wanted)
and returns an Estimate: the frequency shift on that lattice with error bars, the lateral
positions it measured, and what the acquisition cost. It sees nothing of the truth; the
benchmark scores the Estimate afterwards (reference.py).

Policies here, all on a regular lateral grid:

    StepAndWait     the conventional way. At every grid position and every height: step, wait
                    for stage and loop to settle, read the PLL's frequency. Run on a fine grid
                    it is the dense raster, on a coarse grid the sparse one.
    FittedColumns   one fitted descent or ascent per grid position, no waiting
                    (Instrument.column).

What they share, so that only the way of measuring differs between them:
- The same approach and self-calibration (about 3.5 s, counted in the time).
- The same grid, centred in the frame and visited in serpentine order.
- A few extra columns inside the corner squares, because the substrate curve is defined as the
  mean over those squares and a sparse grid puts at most one position in each. The squares are
  the lattice's substrate region, which may be any region (17 Dec): the extra columns are then
  spread over each of its connected parts (a region of more than four parts shares the four
  squares' number of them by size; corner_points), and where the parts differ in size or in
  their number of curves the curves are averaged with weights (lateral_model.region_weights).
  For the four corner squares positions, order and mean are what they always were.
- The lattice's heights: a policy refuses a lattice that reaches above the heights it measures
  (10 A by default; a reference built with a higher z_top_molecule).
- The same way from grid to lattice: cubic interpolation across the surface.
- The same error bars: the measurement noise carried to the lattice, plus what the grid cannot
  resolve. The second part is found by cross-validation: every measured column is predicted
  from its neighbours in the same row and in the same column, and what is left over, beyond
  the measurement noise, is taken as the error of predicting any unmeasured position at that
  height. It covers structure finer than the grid and the pixel noise of the stored volume
  alike, and it is one number per height, the same over molecule and bare gold.
"""
import math
import os
import sys
from dataclasses import dataclass, field

import numpy as np
from scipy.interpolate import Akima1DInterpolator, RectBivariateSpline

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lateral_model import default_corners, estimate_volume, region_weights, substrate_regions, unresolved_variance  # noqa: E402

# The heights the experimenters measured, up to 10 A: 0.1 A apart below 1 A, coarser above.
EXPERIMENT_HEIGHTS = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0, 2.25, 2.5, 3.0, 3.25, 3.5, 3.75,
                      4.0, 4.5, 5.0, 5.5, 6.0, 6.5, 7.0, 7.5, 9.0, 10.0)
CALIBRATION_S = 3.47  # what Instrument.calibrate() costs with its defaults when its damping test passes (the height-step fallback adds 5.0 s, not counted here)
MAX_PARTS = 4         # a substrate region of more connected parts shares MAX_PARTS x per_side^2 extra columns (corner_points)


@dataclass(frozen=True)
class Lattice:
    """Where the estimate is wanted: axes in angstrom, and the corner squares that define the substrate (any substrate region)."""
    x: np.ndarray
    y: np.ndarray
    z: np.ndarray
    corner_mask: np.ndarray   # [y, x] boolean


@dataclass(frozen=True)
class Estimate:
    name: str
    df: np.ndarray            # frequency shift (Hz), [y, x, z] on the lattice
    std: np.ndarray           # its standard deviation, same shape
    substrate_df: np.ndarray  # substrate curve (Hz) at the lattice heights: mean of the columns measured in the corner squares
    measured_xy: np.ndarray   # (n, 2) lateral positions measured
    time_s: float             # acquisition time on the simulator's clock, calibration included
    settle_s: float           # the part of it charged for lateral settling
    n_calls: int
    settings: dict = field(default_factory=dict)
    energy_std: np.ndarray = None   # standard deviation (meV) of the molecule-specific energy at the closest plane, [y, x], if the policy has one
    info: dict = field(default_factory=dict)   # what the policy learned on the way (for reports, not for scoring)

    @property
    def free_jump_time_s(self):
        """Acquisition time under the simulator's own rule that lateral jumps are free."""
        return self.time_s - self.settle_s


# --- geometry -------------------------------------------------------------------------------
def grid_axis(lo, hi, pitch):
    """Positions `pitch` apart, as many as fit between lo and hi, centred."""
    n = int(math.floor((hi - lo) / pitch + 1e-9)) + 1
    return lo + 0.5 * ((hi - lo) - (n - 1) * pitch) + pitch * np.arange(n)


def serpentine(xs, ys):
    """Grid indices (j, i) row by row, every other row reversed, so neighbours follow each other."""
    return [(j, i) for j in range(len(ys)) for i in (range(len(xs)) if j % 2 == 0 else range(len(xs) - 1, -1, -1))]


def corner_points(lattice, per_side=2):
    """per_side x per_side positions inside each corner square, taken from the lattice's own pixels.

    Any substrate region: the same per_side x per_side pattern over the bounding box of each connected part, the parts in the
    order of their first pixel, row by row (lateral_model.substrate_regions). A position that falls outside its part (a part that
    is not a rectangle), or on a pixel already taken (a part thinner than per_side), is moved to the part's nearest pixel not yet
    taken; a part with fewer pixels than per_side^2 gets one position at each. A region of more than MAX_PARTS parts (a speckled
    mask) shares MAX_PARTS x per_side^2 positions instead: each part gets a number in proportion to its pixels (largest
    remainders; the smallest parts may get none and then drop out of the substrate mean, lateral_model.region_weights), spread
    over its pixels in raster order. For the four corner squares: the positions and order they always had."""
    def inside(first, n):
        return np.round(first + (np.arange(per_side) + 0.5) / per_side * (n - 1)).astype(int)

    x, y = np.asarray(lattice.x), np.asarray(lattice.y)
    parts = substrate_regions(lattice.corner_mask)
    points = []
    if len(parts) > MAX_PARTS:
        budget = MAX_PARTS * per_side ** 2
        sizes = np.array([len(rows) for rows, _ in parts], dtype=float)
        share = budget * sizes / sizes.sum()
        counts = np.floor(share).astype(int)
        for k in np.argsort(-(share - counts), kind="stable")[:budget - int(counts.sum())]:
            counts[k] += 1
        for (rows, cols), m in zip(parts, counts):
            m = min(int(m), len(rows))
            if m:
                picks = np.round((np.arange(m) + 0.5) / m * len(rows) - 0.5).astype(int)
                points += [(float(x[cols[k]]), float(y[rows[k]])) for k in picks]
        return points
    for rows, cols in parts:
        r0, c0 = rows.min(), cols.min()
        part = set(zip(rows.tolist(), cols.tolist()))
        taken = set()
        for iy in inside(r0, rows.max() - r0 + 1):
            for ix in inside(c0, cols.max() - c0 + 1):
                if (int(iy), int(ix)) not in part or (int(iy), int(ix)) in taken:
                    free = [k for k in range(len(rows)) if (int(rows[k]), int(cols[k])) not in taken]
                    if not free:   # every pixel of the part already has a position
                        continue
                    gap = [np.hypot(x[cols[k]] - x[ix], y[rows[k]] - y[iy]) for k in free]
                    k = free[int(np.argmin(gap))]
                    iy, ix = rows[k], cols[k]
                taken.add((int(iy), int(ix)))
                points.append((float(x[ix]), float(y[iy])))
    return points


def in_corner(lattice, x, y):
    """Whether the lattice pixel nearest to (x, y) belongs to a corner square (to the substrate region)."""
    return bool(lattice.corner_mask[int(np.argmin(np.abs(lattice.y - y))), int(np.argmin(np.abs(lattice.x - x)))])


# --- from grid to lattice -------------------------------------------------------------------
def to_lattice(xs, ys, values, lattice, order=3):
    """Interpolate grid values [ys, xs, z] across the surface onto the lattice. Outside the grid the edge value is kept."""
    lx, ly = np.clip(lattice.x, xs[0], xs[-1]), np.clip(lattice.y, ys[0], ys[-1])
    kx, ky = min(order, len(xs) - 1), min(order, len(ys) - 1)
    out = np.empty((len(ly), len(lx), values.shape[2]))
    for k in range(values.shape[2]):
        out[:, :, k] = RectBivariateSpline(ys, xs, values[:, :, k], kx=kx, ky=ky)(ly, lx)
    return out


def lattice_estimate(xs, ys, values, stds, lattice):
    """Frequency shift and its standard deviation on the lattice, from values and noise on a regular grid."""
    df = to_lattice(xs, ys, values, lattice, 3)
    noise = to_lattice(xs, ys, stds, lattice, 1)
    return df, np.sqrt(noise ** 2 + unresolved_variance(values, stds))


# --- policies -------------------------------------------------------------------------------
class GridPolicy:
    """A regular lateral grid of columns. Subclasses say how one column is measured."""

    name = "grid"

    def __init__(self, pitch, corner_columns=2):
        self.pitch, self.corner_columns = float(pitch), int(corner_columns)

    # what a subclass provides
    def column(self, instrument, x, y, heights):
        """Measure at (x, y); return (frequency shift, standard deviation) at `heights`."""
        raise NotImplementedError

    def column_time_s(self, settle_s):
        raise NotImplementedError

    def extra_column(self, instrument, x, y, heights):
        """A column in a corner square, for the substrate curve. By default like any other."""
        return self.column(instrument, x, y, heights)

    def extra_time_s(self, settle_s):
        return self.column_time_s(settle_s)

    def top_height(self):
        """The highest height this policy measures; a lattice above it is refused (run)."""
        return math.inf

    def settings(self):
        return dict(pitch=self.pitch, corner_columns=self.corner_columns)

    # shared
    def positions(self, bounds, lattice):
        xs, ys = grid_axis(*bounds["x"], self.pitch), grid_axis(*bounds["y"], self.pitch)
        extra = corner_points(lattice, self.corner_columns) if self.corner_columns else []
        return xs, ys, extra

    def expected_time_s(self, bounds, lattice, settle_s=0.045):
        xs, ys, extra = self.positions(bounds, lattice)
        return CALIBRATION_S + len(xs) * len(ys) * self.column_time_s(settle_s) + len(extra) * self.extra_time_s(settle_s)

    def run(self, instrument, lattice):
        heights = np.asarray(lattice.z, dtype=float)
        if heights[-1] > self.top_height() + 1e-9:
            raise ValueError(f"the lattice reaches {heights[-1]:g} A, above the {self.top_height():g} A that {self.name} measures to "
                             "(a reference built with a higher z_top_molecule)")
        xs, ys, extra = self.positions(instrument.bounds, lattice)
        instrument.start(float(xs[0]), float(ys[0]))
        instrument.calibrate()
        values, stds = np.empty((len(ys), len(xs), len(heights))), np.empty((len(ys), len(xs), len(heights)))
        corner_curves, measured = [], []
        self.extra_curves, self.extra_stds = [], []
        for j, i in serpentine(xs, ys):
            values[j, i], stds[j, i] = self.column(instrument, float(xs[i]), float(ys[j]), heights)
            measured.append((float(xs[i]), float(ys[j])))
            if in_corner(lattice, xs[i], ys[j]):
                corner_curves.append(values[j, i])
        for x, y in extra:
            curve, curve_std = self.extra_column(instrument, x, y, heights)
            measured.append((x, y))
            corner_curves.append(curve)
            self.extra_curves.append(curve)
            self.extra_stds.append(curve_std)
        # what was measured, kept so that a run can be scored again with a changed estimate and no simulator (benchmark.rescore)
        self.last_columns = dict(xs=np.asarray(xs), ys=np.asarray(ys), values=values, stds=stds, corner_curves=np.array(corner_curves),
                                 extra_curves=np.array(self.extra_curves), extra_stds=np.array(self.extra_stds), measured_xy=np.array(measured),
                                 sensor=np.array([instrument.f0_hz, instrument.stiffness_n_per_m, instrument.amplitude_pm]))
        df, std, substrate, energy_std, info = self.estimate(instrument, xs, ys, values, stds, lattice, corner_curves)
        return Estimate(self.name, df, std, substrate, np.array(measured), instrument.elapsed_s, instrument.settle_s, instrument.n_calls,
                        dict(self.settings(), n_positions=len(measured), grid=(len(xs), len(ys))), energy_std, info)

    def corner_weights(self, xs, ys, lattice, n_curves):
        """Weights of the curves measured in the substrate region (grid columns in serpentine order, then the extra columns), for
        a region whose parts differ in size or in their number of curves (lateral_model.region_weights); None for the plain mean,
        as for the four corners."""
        if default_corners(lattice.corner_mask):
            return None
        at = [(float(xs[i]), float(ys[j])) for j, i in serpentine(xs, ys) if in_corner(lattice, xs[i], ys[j])]
        at += corner_points(lattice, self.corner_columns) if self.corner_columns else []
        return region_weights(lattice.x, lattice.y, lattice.corner_mask, at) if len(at) == n_curves else None

    def estimate(self, instrument, xs, ys, values, stds, lattice, corner_curves):
        """From the grid of columns to the lattice: (frequency shift, its standard deviation, substrate curve, energy std or None, info)."""
        df, std = lattice_estimate(xs, ys, values, stds, lattice)
        weights = self.corner_weights(xs, ys, lattice, len(corner_curves)) if corner_curves else None
        if corner_curves and weights is None:
            substrate = np.mean(corner_curves, axis=0)
        elif corner_curves:
            substrate = weights @ np.asarray(corner_curves, dtype=float)
        else:  # no column in any corner square: fall back on the interpolated values there
            substrate = df[lattice.corner_mask].mean(axis=0)
        return df, std, substrate, None, {}


class StepAndWait(GridPolicy):
    """At every grid position, step through the heights; at each, wait and then read the PLL's frequency.

    heights: where to read (default: the experimenters' own planes up to 10 A). wait_s: time
    given to stage and loop after each step. read_s: averaging time of the reading, on average
    over the heights. Between the heights read, the curve is the experimenters' interpolation
    (modified Akima).
    top_share: the fraction of the total read time given to the heights in proportion to their
    weight in the energy integral (height times the spacing of the heights around it); the
    rest is shared equally. The same idea as FittedColumns' top_share, so that the two methods
    can be compared with the same allocation.
    """

    name = "step and wait"

    def __init__(self, pitch, heights=EXPERIMENT_HEIGHTS, wait_s=0.1, read_s=0.03, top_share=0.0, corner_columns=2):
        super().__init__(pitch, corner_columns)
        self.heights, self.wait_s, self.read_s = np.sort(np.asarray(heights, dtype=float)), float(wait_s), float(read_s)
        self.top_share = float(top_share)
        n = len(self.heights)
        weight = self.heights * np.gradient(self.heights)
        self.reads = np.maximum(self.read_s * n * ((1.0 - self.top_share) / n + self.top_share * weight / weight.sum()), 1e-3)
        self._descend = False  # the tip is at the closest plane after calibration, so the first column goes up

    def settings(self):
        return dict(super().settings(), n_heights=len(self.heights), wait_s=self.wait_s, read_s=self.read_s, top_share=self.top_share)

    def column_time_s(self, settle_s):
        return settle_s + len(self.heights) * self.wait_s + float(self.reads.sum())

    def top_height(self):
        return float(self.heights[-1])

    def column(self, instrument, x, y, heights):
        order = range(len(self.heights) - 1, -1, -1) if self._descend else range(len(self.heights))
        self._descend = not self._descend
        readings = {float(self.heights[k]): instrument.point(x, y, float(self.heights[k]), self.wait_s, float(self.reads[k])) for k in order}
        shift = np.array([readings[float(z)].shift_hz for z in self.heights])
        std = np.array([readings[float(z)].std_hz for z in self.heights])
        inside = np.clip(heights, self.heights[0], self.heights[-1])
        return Akima1DInterpolator(self.heights, shift, method="makima")(inside), np.interp(inside, self.heights, std)


class FittedColumns(GridPolicy):
    """At every grid position, one fitted descent or ascent over 0..z_hi in `duration` seconds (Instrument.column).

    top_share: the fraction of each column's time spent in proportion to height, for the energy;
    0 is the plain exponential descent, which serves the frequency shift near the surface.
    """

    name = "fitted columns"

    def __init__(self, pitch, duration=0.5, z_hi=10.0, hold_s=0.02, top_share=0.0, corner_columns=2, n_basis=24):
        super().__init__(pitch, corner_columns)
        self.duration, self.z_hi, self.hold_s, self.top_share = float(duration), float(z_hi), float(hold_s), float(top_share)
        self.n_basis = int(n_basis)

    def settings(self):
        return dict(super().settings(), duration=self.duration, z_hi=self.z_hi, hold_s=self.hold_s, top_share=self.top_share)

    def top_height(self):
        return self.z_hi

    def column_time_s(self, settle_s):
        """Mean of a descent and an ascent, which alternate; the ascent's top hold depends on how far the stage lags."""
        from observer import glide_commands
        tau = settle_s / 3.0   # the settling charge is three stage time constants
        total = sum(sum(glide_commands(self.z_hi, self.duration, 100, tau, direction=d, hold_s=self.hold_s, top_hold_s=self.hold_s,
                                       top_share=self.top_share)[1]) for d in ("down", "up"))
        return settle_s + 0.5 * total

    def column(self, instrument, x, y, heights):
        result = instrument.column(x, y, z_hi=self.z_hi, duration=self.duration, hold_s=self.hold_s, top_share=self.top_share,
                                   n_basis=self.n_basis)
        inside = np.clip(heights, 0.0, self.z_hi)
        return result.fit(inside), result.fit.std(inside)



class ModelledColumns(FittedColumns):
    """Fitted columns on a regular grid, combined by a model across the surface instead of interpolation.

    The acquisition is that of FittedColumns. The difference is what is done with the columns:
    at every height a Gaussian process across the surface (lateral_model.SurfaceStack) learns
    from the columns themselves how smooth the field is at that height and how noisy the
    columns are. Near the surface, where structure dwarfs noise, it interpolates. Higher up,
    where the field is smooth, it averages over neighbouring columns, and that is what the
    energy needs: it weights the upper heights most, and no single short column measures them
    well. Short columns on a fine grid therefore do better than long columns on a coarse one.

    Also reported, from the columns alone: for each pitch from the grid's own up, the height
    below which a grid of that pitch would be too coarse (`info["too_coarse_below"]`). They are
    not used to steer the acquisition: columns of different heights were tried and gain nothing.
    """

    name = "columns with lateral model"

    def __init__(self, pitch, duration=0.25, z_hi=10.0, hold_s=0.02, top_share=0.25, n_basis=24, corner_columns=3, corner_duration=0.5):
        """n_basis: functions per column curve. A more flexible fit (40 to 64) halves the columns' bias near
        1-2 A, but it costs more noise than the model recovers at these durations and over-states its own
        error bars, so the standard 24 is kept.
        corner_columns: per side of each corner square, extra columns for the substrate curve (3 gives 36),
        measured for corner_duration seconds each with half of the time weighted to the upper heights. The
        substrate curve shifts every energy by the same amount, so it is worth a few seconds of its own."""
        super().__init__(pitch, duration, z_hi, hold_s, top_share, corner_columns=corner_columns, n_basis=n_basis)
        self.corner_duration = float(corner_duration)

    def settings(self):
        return dict(super().settings(), n_basis=self.n_basis, corner_duration=self.corner_duration)

    def extra_column(self, instrument, x, y, heights):
        result = instrument.column(x, y, z_hi=self.z_hi, duration=self.corner_duration, hold_s=self.hold_s, top_share=0.5, n_basis=self.n_basis)
        inside = np.clip(heights, 0.0, self.z_hi)
        return result.fit(inside), result.fit.std(inside)

    def extra_time_s(self, settle_s):
        from observer import glide_commands
        total = sum(sum(glide_commands(self.z_hi, self.corner_duration, 100, settle_s / 3.0, direction=d, hold_s=self.hold_s, top_hold_s=self.hold_s,
                                       top_share=0.5)[1]) for d in ("down", "up"))
        return settle_s + 0.5 * total

    def positions(self, bounds, lattice):
        """The grid of FittedColumns, moved onto the lattice's own positions. Between them the simulator
        interpolates the stored volume, which hides part of its pixel noise from the model."""
        xs, ys, extra = super().positions(bounds, lattice)
        snap = lambda axis, grid: np.unique(grid[np.argmin(np.abs(grid[None, :] - axis[:, None]), axis=1)])  # noqa: E731
        return snap(xs, np.asarray(lattice.x)), snap(ys, np.asarray(lattice.y)), extra

    def estimate(self, instrument, xs, ys, values, stds, lattice, corner_curves):
        from pes import Sensor, conversion_matrices
        sensor = Sensor(instrument.f0_hz, instrument.stiffness_n_per_m, instrument.amplitude_pm / 100.0)
        heights, to_energy, _, _ = conversion_matrices(sensor, float(lattice.z[-1]))
        row = to_energy[0] if len(heights) == len(lattice.z) and np.allclose(heights, lattice.z) else None
        extra = dict(corner_values=np.array(self.extra_curves), corner_stds=np.array(self.extra_stds)) if self.extra_curves else {}
        if self.extra_curves and not default_corners(lattice.corner_mask):   # any other region: weights where parts differ (region_weights)
            weights = region_weights(lattice.x, lattice.y, lattice.corner_mask, corner_points(lattice, self.corner_columns))
            if weights is not None and len(weights) == len(self.extra_curves):
                extra["corner_weights"] = weights
        return estimate_volume(xs, ys, values, stds, lattice.x, lattice.y, lattice.z, lattice.corner_mask, row, self.pitch, **extra)
