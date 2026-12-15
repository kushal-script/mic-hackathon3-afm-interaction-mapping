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
  mean over those squares and a sparse grid puts at most one position in each.
- The same way from grid to lattice: cubic interpolation across the surface.
- The same error bars: the measurement noise carried to the lattice, plus the difference
  between cubic and linear interpolation as a measure of what the grid cannot resolve. They
  do not include the pixel noise of the stored volume, which no grid can predict.
"""
import math
import os
import sys
from dataclasses import dataclass, field

import numpy as np
from scipy.interpolate import Akima1DInterpolator, RectBivariateSpline

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# The heights the experimenters measured, up to 10 A: 0.1 A apart below 1 A, coarser above.
EXPERIMENT_HEIGHTS = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0, 2.25, 2.5, 3.0, 3.25, 3.5, 3.75,
                      4.0, 4.5, 5.0, 5.5, 6.0, 6.5, 7.0, 7.5, 9.0, 10.0)
CALIBRATION_S = 3.47  # what Instrument.calibrate() costs with its defaults


@dataclass(frozen=True)
class Lattice:
    """Where the estimate is wanted: axes in angstrom, and the corner squares that define the substrate."""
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
    """per_side x per_side positions inside each corner square, taken from the lattice's own pixels."""
    rows, cols = np.where(lattice.corner_mask.any(axis=1))[0], np.where(lattice.corner_mask.any(axis=0))[0]

    def blocks(indices):
        cut = int(np.argmax(np.diff(indices))) + 1
        return indices[:cut], indices[cut:]

    def inside(block, axis):
        picks = np.round(block[0] + (np.arange(per_side) + 0.5) / per_side * (len(block) - 1)).astype(int)
        return axis[picks]

    points = []
    for row_block in blocks(rows):
        for col_block in blocks(cols):
            points += [(float(x), float(y)) for y in inside(row_block, lattice.y) for x in inside(col_block, lattice.x)]
    return points


def in_corner(lattice, x, y):
    """Whether the lattice pixel nearest to (x, y) belongs to a corner square."""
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
    cubic, linear = to_lattice(xs, ys, values, lattice, 3), to_lattice(xs, ys, values, lattice, 1)
    noise = to_lattice(xs, ys, stds, lattice, 1)
    return cubic, np.sqrt(noise ** 2 + (cubic - linear) ** 2)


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

    def settings(self):
        return dict(pitch=self.pitch, corner_columns=self.corner_columns)

    # shared
    def positions(self, bounds, lattice):
        xs, ys = grid_axis(*bounds["x"], self.pitch), grid_axis(*bounds["y"], self.pitch)
        extra = corner_points(lattice, self.corner_columns) if self.corner_columns else []
        return xs, ys, extra

    def expected_time_s(self, bounds, lattice, settle_s=0.045):
        xs, ys, extra = self.positions(bounds, lattice)
        return CALIBRATION_S + (len(xs) * len(ys) + len(extra)) * self.column_time_s(settle_s)

    def run(self, instrument, lattice):
        xs, ys, extra = self.positions(instrument.bounds, lattice)
        heights = np.asarray(lattice.z, dtype=float)
        instrument.start(float(xs[0]), float(ys[0]))
        instrument.calibrate()
        values, stds = np.empty((len(ys), len(xs), len(heights))), np.empty((len(ys), len(xs), len(heights)))
        corner_curves, measured = [], []
        for j, i in serpentine(xs, ys):
            values[j, i], stds[j, i] = self.column(instrument, float(xs[i]), float(ys[j]), heights)
            measured.append((float(xs[i]), float(ys[j])))
            if in_corner(lattice, xs[i], ys[j]):
                corner_curves.append(values[j, i])
        for x, y in extra:
            curve, _ = self.column(instrument, x, y, heights)
            measured.append((x, y))
            corner_curves.append(curve)
        df, std = lattice_estimate(xs, ys, values, stds, lattice)
        if corner_curves:
            substrate = np.mean(corner_curves, axis=0)
        else:  # no column in any corner square: fall back on the interpolated values there
            substrate = df[lattice.corner_mask].mean(axis=0)
        return Estimate(self.name, df, std, substrate, np.array(measured), instrument.elapsed_s, instrument.settle_s, instrument.n_calls,
                        dict(self.settings(), n_positions=len(measured), grid=(len(xs), len(ys))))


class StepAndWait(GridPolicy):
    """At every grid position, step through the heights; at each, wait and then read the PLL's frequency.

    heights: where to read (default: the experimenters' own planes up to 10 A). wait_s: time
    given to stage and loop after each step. read_s: averaging time of the reading. Between the
    heights read, the curve is the experimenters' interpolation (modified Akima).
    """

    name = "step and wait"

    def __init__(self, pitch, heights=EXPERIMENT_HEIGHTS, wait_s=0.1, read_s=0.03, corner_columns=2):
        super().__init__(pitch, corner_columns)
        self.heights, self.wait_s, self.read_s = np.sort(np.asarray(heights, dtype=float)), float(wait_s), float(read_s)
        self._descend = False  # the tip is at the closest plane after calibration, so the first column goes up

    def settings(self):
        return dict(super().settings(), n_heights=len(self.heights), wait_s=self.wait_s, read_s=self.read_s)

    def column_time_s(self, settle_s):
        return settle_s + len(self.heights) * (self.wait_s + self.read_s)

    def column(self, instrument, x, y, heights):
        order = self.heights[::-1] if self._descend else self.heights
        self._descend = not self._descend
        readings = {float(z): instrument.point(x, y, float(z), self.wait_s, self.read_s) for z in order}
        shift = np.array([readings[float(z)].shift_hz for z in self.heights])
        std = np.array([readings[float(z)].std_hz for z in self.heights])
        inside = np.clip(heights, self.heights[0], self.heights[-1])
        return Akima1DInterpolator(self.heights, shift, method="makima")(inside), np.interp(inside, self.heights, std)


class FittedColumns(GridPolicy):
    """At every grid position, one fitted descent or ascent over 0..z_hi in `duration` seconds (Instrument.column)."""

    name = "fitted columns"

    def __init__(self, pitch, duration=0.5, z_hi=10.0, hold_s=0.02, corner_columns=2):
        super().__init__(pitch, corner_columns)
        self.duration, self.z_hi, self.hold_s = float(duration), float(z_hi), float(hold_s)

    def settings(self):
        return dict(super().settings(), duration=self.duration, z_hi=self.z_hi, hold_s=self.hold_s)

    def column_time_s(self, settle_s):
        return settle_s + self.duration + 1.5 * self.hold_s  # a hold at the bottom of every column, and at the top of every ascent

    def column(self, instrument, x, y, heights):
        result = instrument.column(x, y, z_hi=self.z_hi, duration=self.duration, hold_s=self.hold_s)
        inside = np.clip(heights, 0.0, self.z_hi)
        return result.fit(inside), result.fit.std(inside)
