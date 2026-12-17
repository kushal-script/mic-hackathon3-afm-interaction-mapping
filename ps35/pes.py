"""Frequency shift to force and potential energy.

The measurement. With the tip swinging between z and z + 2A, first-order theory (Giessibl) gives

    df(z) = -(f0 / (pi k A)) * int_-1^1 F(z + A(1 + u)) u / sqrt(1 - u^2) du

and one integration by parts turns it into a weighted mean of the force gradient
k_ts = -dF/dz = d2U/dz2 over the swing, with a semicircle weight:

    df(z) = (f0 / 2k) * (2 / pi) * int_-1^1 k_ts(z + A(1 + u)) sqrt(1 - u^2) du

The conversion. The force gradient is what the data see, so it is the unknown: a cubic
B-spline in log(1 + z / z0), which puts resolution near the surface, reaching 2A above the
top of the data because the swing does. Force and energy follow by integrating downward from
the top of the data, where both are set to zero:

    F(z) = int_z^ztop k_ts dt,        U(z) = int_z^ztop F dt

That choice of zero is the plan's assumption 5. The data cannot see a constant force, so a
constant plus a term linear in height is free in U; this fixes it.

Regularisation. The swing average is blind to variations of wavelength 2 pi A / 3.83 (0.66 A
for A = 0.4 A) and shorter harmonics, so the data cannot fix them. `solve` returns the
smoothest force gradient whose predicted frequency shift agrees with the data to within a
stated fraction of their error bars. Error bars on force and energy come from propagating the
data covariance through the (linear) solution; they do not include the smoothing bias.

Units: heights in angstrom, frequency in Hz, force gradient in N/m, force in pN, energy in meV.

The sensor constants come from the data file. TipVoxel's format does not require the stiffness,
so `Sensor.from_file` takes it as an optional argument (file_stiffness). A file without the
resonance frequency or the oscillation amplitude is refused with a message naming the attribute
(file_attribute).
"""
import math
from dataclasses import dataclass

import numpy as np
from scipy.interpolate import BSpline

EV = 1.602176634e-19
PN_PER_NM_A = 100.0             # (N/m) * A      = 1e-10 N = 100 pN
MEV_PER_NM_A2 = 1e-20 / EV * 1e3  # (N/m) * A^2  = 1e-20 J = 62.4 meV


@dataclass(frozen=True)
class Sensor:
    f0_hz: float
    stiffness_n_per_m: float
    amplitude_a: float

    @classmethod
    def from_file(cls, h5_path, stiffness_n_per_m=None):
        """Sensor constants of a TipVoxel-format file. The stiffness is the file's unless given (see file_stiffness)."""
        import h5py
        with h5py.File(h5_path, "r") as h:
            return cls(file_attribute(h.attrs, "resonance_frequency", h5_path), file_stiffness(h.attrs, stiffness_n_per_m, h5_path),
                       file_attribute(h.attrs, "oscillation_amplitude", h5_path) / 100.0)


def file_attribute(attrs, name, source="the data file"):
    """A numeric attribute TipVoxel's format requires ('resonance_frequency' in Hz, 'oscillation_amplitude' in pm), as a float;
    a ValueError naming it if the file lacks it."""
    if name not in attrs:
        raise ValueError(f"{source} has no {name!r} attribute, which TipVoxel's format requires")
    return float(attrs[name])


def file_stiffness(attrs, stiffness_n_per_m=None, source="the data file"):
    """Cantilever stiffness in N/m: `stiffness_n_per_m` if given, else the file's 'spring_constant' attribute.

    TipVoxel's documented format requires the resonance frequency and the oscillation amplitude
    but not the stiffness, so a valid file may lack it; it must then be passed in.
    """
    if stiffness_n_per_m is None:
        if "spring_constant" not in attrs:
            raise ValueError(f"{source} has no 'spring_constant' attribute (the cantilever stiffness, N/m), which "
                             "TipVoxel's format does not require: pass stiffness_n_per_m")
        stiffness_n_per_m = attrs["spring_constant"]
    value = float(stiffness_n_per_m)
    if not (math.isfinite(value) and value > 0.0):
        raise ValueError(f"the cantilever stiffness must be a positive number of N/m, not {stiffness_n_per_m!r}")
    return value


def _semicircle_nodes(n):
    theta = np.arange(1, n + 1) * math.pi / (n + 1)
    return np.cos(theta), 2.0 / (n + 1) * np.sin(theta) ** 2  # nodes u, weights of (2/pi) int g sqrt(1-u^2) du


def frequency_shift_from_gradient(gradient, z, sensor, n_nodes=64):
    """df (Hz) at heights z for a callable force gradient k_ts(z) in N/m."""
    u, w = _semicircle_nodes(n_nodes)
    zz = np.atleast_1d(np.asarray(z, dtype=float))[:, None] + sensor.amplitude_a * (1.0 + u)[None, :]
    return sensor.f0_hz / (2.0 * sensor.stiffness_n_per_m) * (gradient(zz) * w).sum(axis=1)


def frequency_shift_from_force(force, z, sensor, n_nodes=64):
    """df (Hz) at heights z for a callable force F(z) in pN (Giessibl's original form)."""
    j = np.arange(1, n_nodes + 1)
    u = np.cos((2 * j - 1) * math.pi / (2 * n_nodes))
    zz = np.atleast_1d(np.asarray(z, dtype=float))[:, None] + sensor.amplitude_a * (1.0 + u)[None, :]
    newton = force(zz) * 1e-12
    return -sensor.f0_hz / (sensor.stiffness_n_per_m * sensor.amplitude_a * 1e-10 * n_nodes) * (newton * u).sum(axis=1)


class Conversion:
    """The linear map between force-gradient coefficients and df, force and energy, for one height range."""

    def __init__(self, sensor, z_top, n_basis=40, z0=0.5, n_eval=100, n_nodes=32):
        self.sensor, self.z_top, self.z0, self.n_basis = sensor, float(z_top), float(z0), int(n_basis)
        self._n_nodes = n_nodes
        s_max = math.log1p((self.z_top + 2.0 * sensor.amplitude_a) / z0)
        self._s_max = s_max
        self._knots = np.concatenate([[0.0] * 3, np.linspace(0.0, s_max, n_basis - 2), [s_max] * 3])
        self.z_eval = z0 * np.expm1(np.linspace(0.0, math.log1p(self.z_top / z0), n_eval))  # where df is compared
        self.K = self.shift_matrix(self.z_eval)
        # running integrals of the basis from the top of the data: Phi = int_z^ztop B, Psi = int_z^ztop Phi
        grid = z0 * np.expm1(np.linspace(0.0, math.log1p(self.z_top / z0), 4000))
        b = self.gradient_matrix(grid)
        dz = np.diff(grid)[:, None]
        phi = np.vstack([np.cumsum((0.5 * (b[1:] + b[:-1]) * dz)[::-1], axis=0)[::-1], np.zeros(n_basis)])
        psi = np.vstack([np.cumsum((0.5 * (phi[1:] + phi[:-1]) * dz)[::-1], axis=0)[::-1], np.zeros(n_basis)])
        self._grid, self._phi, self._psi = grid, phi, psi
        d2 = np.diff(np.eye(n_basis), n=2, axis=0)
        self._penalty = d2.T @ d2

    # --- matrices: (heights, coefficients) ---------------------------------------------
    def gradient_matrix(self, z):
        """Force gradient (N/m) at heights z per unit coefficient."""
        s = np.clip(np.log1p(np.maximum(np.asarray(z, dtype=float), 0.0) / self.z0), 0.0, self._s_max)
        return BSpline.design_matrix(s.ravel(), self._knots, 3).toarray().reshape(s.shape + (self.n_basis,))

    def shift_matrix(self, z):
        """Frequency shift (Hz) at heights z per unit coefficient."""
        u, w = _semicircle_nodes(self._n_nodes)
        zz = np.atleast_1d(np.asarray(z, dtype=float))[:, None] + self.sensor.amplitude_a * (1.0 + u)[None, :]
        return self.sensor.f0_hz / (2.0 * self.sensor.stiffness_n_per_m) * np.einsum("ijm,j->im", self.gradient_matrix(zz), w)

    def _table(self, table, z):
        z = np.clip(np.atleast_1d(np.asarray(z, dtype=float)), 0.0, self.z_top)
        i = np.clip(np.searchsorted(self._grid, z) - 1, 0, len(self._grid) - 2)
        t = ((z - self._grid[i]) / (self._grid[i + 1] - self._grid[i]))[:, None]
        return table[i] * (1.0 - t) + table[i + 1] * t

    def force_matrix(self, z):
        """Force (pN) at heights z per unit coefficient; zero at the top of the data."""
        return PN_PER_NM_A * self._table(self._phi, z)

    def energy_matrix(self, z):
        """Energy (meV) at heights z per unit coefficient; zero, with zero slope, at the top of the data."""
        return MEV_PER_NM_A2 * self._table(self._psi, z)

    # --- solving -----------------------------------------------------------------------
    def operator(self, sigma, lam):
        """The linear solution: coefficients = operator @ df, for per-height standard deviations and a smoothing weight."""
        w = 1.0 / np.maximum(np.asarray(sigma, dtype=float), 1e-300) ** 2
        kw = self.K.T * w
        return np.linalg.solve(kw @ self.K + lam * self._penalty, kw)

    def solve(self, df, sigma=None, cov=None, misfit=None):
        """Smoothest force gradient consistent with df (given at `self.z_eval`).

        sigma: standard deviation of each value, used as weights. cov: full covariance of df,
        used for the error bars (sigma defaults to its diagonal). misfit: the accepted RMS
        disagreement between predicted and given df in units of sigma; by default 1 for
        independent values and 0.3 when a covariance is given, because values taken from a
        fitted curve are already smoothed. With no sigma at all the values are taken as exact:
        misfit is then a fraction of the RMS of df (default 0.00001).
        """
        d = np.asarray(df, dtype=float)
        if sigma is None and cov is not None:
            sigma = np.sqrt(np.maximum(np.diag(cov), 0.0))
        relative = sigma is None
        if relative:
            sigma = np.full(len(d), max(float(np.sqrt(np.mean(d ** 2))), 1e-300))
            target = 1e-5 if misfit is None else misfit
        else:
            sigma = np.maximum(np.asarray(sigma, dtype=float), 1e-12)
            target = (0.3 if cov is not None else 1.0) if misfit is None else misfit
        w = 1.0 / sigma ** 2
        kw = self.K.T * w
        ktk, rhs = kw @ self.K, kw @ d
        scale = np.trace(ktk) / np.trace(self._penalty)
        for lam in scale * np.logspace(4, -14, 73):  # from very smooth towards rough: stop at the first that fits
            coef = np.linalg.solve(ktk + lam * self._penalty, rhs)
            achieved = float(np.sqrt(np.mean(w * (self.K @ coef - d) ** 2)))
            if achieved <= target:
                break
        g = np.linalg.solve(ktk + lam * self._penalty, kw)
        if cov is None and not relative:
            cov = np.diag(sigma ** 2)
        coef_cov = None if cov is None else g @ np.asarray(cov, dtype=float) @ g.T
        return PotentialFit(self, coef, coef_cov, float(lam), achieved)


class PotentialFit:
    """Force gradient, force and energy of one column, with error bars where the data had them."""

    def __init__(self, conversion, coef, cov, lam, misfit):
        self.conversion, self.coef, self.cov, self.lam, self.misfit = conversion, coef, cov, lam, misfit

    def _std(self, matrix):
        if self.cov is None:
            return np.full(matrix.shape[0], np.nan)
        return np.sqrt(np.maximum(np.einsum("ij,jk,ik->i", matrix, self.cov, matrix), 0.0))

    def energy_mev(self, z):
        return self.conversion.energy_matrix(z) @ self.coef

    def energy_std_mev(self, z):
        return self._std(self.conversion.energy_matrix(z))

    def force_pn(self, z):
        return self.conversion.force_matrix(z) @ self.coef

    def force_std_pn(self, z):
        return self._std(self.conversion.force_matrix(z))

    def gradient_n_per_m(self, z):
        return self.conversion.gradient_matrix(np.atleast_1d(np.asarray(z, dtype=float))) @ self.coef

    def frequency_shift_hz(self, z):
        return self.conversion.shift_matrix(z) @ self.coef


def convert_curve(curve_fit, sensor, z_top=None, **kwargs):
    """Convert a fitted df(z) curve (observer.CurveFit) to a PotentialFit, carrying its covariance through."""
    z_top = curve_fit.z_max if z_top is None else z_top
    conversion = Conversion(sensor, z_top, **kwargs)
    return conversion.solve(curve_fit(conversion.z_eval), cov=curve_fit.covariance(conversion.z_eval))


def sader_jarvis(z, df, sensor):
    """Sader-Jarvis energy (meV) and force (pN) on a uniform height grid, integrating to the top of the grid.

    The baseline method (Appl. Phys. Lett. 84, 1801 (2004)); the organizers use it. At this
    amplitude it is intrinsically several percent shallow for decay lengths of 0.5-0.8 A.
    `df` may carry leading axes; heights run along the last one.
    """
    z = np.asarray(z, dtype=float)
    om = np.asarray(df, dtype=float) / sensor.f0_hz
    a, h, n = sensor.amplitude_a, z[1] - z[0], len(z)
    dom = np.gradient(om, h, axis=-1)
    energy, force = np.zeros(om.shape), np.zeros(om.shape)
    for i in range(n - 1):
        t = z[i + 1:] - z[i]
        mid, slope = 0.5 * (om[..., i] + om[..., i + 1]), (om[..., i + 1] - om[..., i]) / h
        w_u = t + (math.sqrt(a) / 4.0) * np.sqrt(t / math.pi) + a ** 1.5 / np.sqrt(2.0 * t)
        body_u = np.trapezoid(om[..., i + 1:] * w_u, dx=h, axis=-1) if len(t) > 1 else 0.0
        first_u = mid * (h * h / 2 + (math.sqrt(a) / 4) * (2 / 3) * h ** 1.5 / math.sqrt(math.pi) + a ** 1.5 * math.sqrt(2 * h))
        energy[..., i] = body_u + first_u
        f_int = (1.0 + math.sqrt(a) / (8.0 * np.sqrt(math.pi * t))) * om[..., i + 1:] - a ** 1.5 / np.sqrt(2.0 * t) * dom[..., i + 1:]
        body_f = np.trapezoid(f_int, dx=h, axis=-1) if len(t) > 1 else 0.0
        first_f = mid * h + mid * (math.sqrt(a) / (8.0 * math.sqrt(math.pi))) * 2 * math.sqrt(h) - slope * (a ** 1.5 / math.sqrt(2.0)) * 2 * math.sqrt(h)
        force[..., i] = body_f + first_f
    k2 = 2.0 * sensor.stiffness_n_per_m
    return k2 * energy * MEV_PER_NM_A2, k2 * force * PN_PER_NM_A


def sader_jarvis_matrices(z, sensor):
    """Sader-Jarvis as two matrices, for converting many columns at once: with df of shape (..., n),
    energy (meV) = df @ M_energy and force (pN) = df @ M_force."""
    return sader_jarvis(z, np.eye(len(z)), sensor)


def conversion_matrices(sensor, z_top, n_basis=40, smoothing=1e-6):
    """The conversion as one fixed linear map for a height range.

    Returns (heights, to_energy, to_force, to_shift): with df given at `heights`,
    energy (meV) = to_energy @ df, force (pN) = to_force @ df, and to_shift @ df is the
    frequency shift the solution predicts, for checking that it reproduces its input.
    `smoothing` is relative; the result does not depend on it (check_reference.py, part 2).
    """
    conv = Conversion(sensor, z_top, n_basis=n_basis)
    scale = np.trace(conv.K.T @ conv.K) / np.trace(conv._penalty)
    solve = conv.operator(np.ones(len(conv.z_eval)), smoothing * scale)
    return conv.z_eval, conv.energy_matrix(conv.z_eval) @ solve, conv.force_matrix(conv.z_eval) @ solve, conv.K @ solve
