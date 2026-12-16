"""How far the plan's three-part split breaks when the apex has a dispersion tail, and what piece 9 should do about it.

(Findings and the recommendation are in FINDINGS below; the script prints them after its own numbers.)

Usage:  python -I ps35/study_apex_tail.py                       the whole study: Q1, then the sweep in 4 worker processes
                                                                (measured: 41-49 min wall; workers 0.85-1.0 GB, Q1's child 1.1 GB)
        python -I ps35/study_apex_tail.py --part q1            only Q1 (twin_pyramid_tail: load checks, realism, exact split)
        python -I ps35/study_apex_tail.py --part sweep --seeds 0 1 --levels real    a quick look
        --figure PATH (default figures/apex_tail_study.png), --save/--load PATH (pickle of the sweep's results; --part all --load
                                                                re-reports a saved sweep with the current text, Q1 rerun)
        python -I ps35/study_apex_tail.py --part null           the tail-free twins on more seeds (20 pyramid, 40 sphere; NULL below)
        python -I ps35/study_apex_tail.py --part real --twins SWEEP.pkl   the real volume (R0-R4 below), figures/apex_tail_real.png;
                                                                (measured: about 8 min wall alone, 1.1 GB peak); --save PATH pickles its numbers

What it does.
  Q1  twin_pyramid_tail (preset pyramid_tail: the Gate 3 pyramid with plain Lennard-Jones, its r^-6 tail on): TipVoxel
      validation, FastSimulator and Instrument (check_twin.py part 1, copied, in a child process); realism numbers
      (check_twin part 5); the plan's split exactly as check_twin.plan_split does it (copied: twin.Model, finite differences).
  Q2  An in-memory sweep of the tail fraction alpha: every apex pair is LJ (S + alpha (1 - S)), S the twins' switch, so
      alpha = 0 is twin_pyramid and alpha = 1 plain LJ. The pair energy is linear in that factor, so the apex of any alpha is
      exactly (1 - alpha) apex_switched + alpha apex_plain, both computed by twin.Plan's own machinery (pyramid: the two truth
      files; sphere body: twin_sphere's truth plus its plain apex computed here, not written). No twin.py change was needed.
      Two bodies: the pyramid (Gate 3 target) and twin_sphere's sphere (exactly the fit form, so any error is the tail's).
      Plus a "matched" case: alpha = 0.5 with the tip body scaled so the rms molecule-specific contrast over the frame in
      3-7.5 A equals alpha = 0's.
  Q3  The band (Part C step 6, made concrete in band() below), under noise: 'real' = the real file's pixel noise per lattice
      height (reference.npz pixel_noise_hz), white; '0.04' = check_twin's level; five seeds each.
  Q4  Three diagnostics (and one variant) under the same noise, and under 'planes' noise: the real file's own noise drawn at
      its 38 measured planes and splined in z as the file is (twin.real_plane_noise, twin.Plan's construction), so it is
      correlated between lattice heights as the real data are; diagnostics and main-window errors only.
  Q5  The split with an explicit apex tail: U_tail = -C6 sum_atoms r^-6 from a point at z + g over the molecule plane above
      each pixel (unit weights, C6 >= 0, g in 2-5 A free, or tied at 3.3 A), fitted with the sphere and the per-height
      constants. The apex estimate stays molecule-specific energy minus the sphere's energy (the tail stays in the apex).
  REAL (--part real, real_part() and the section above main()): the same split, bands and diagnostics on the real volume:
      reference.npz df_raw minus its substrate curve at the fit's columns, weighted by its pixel_noise_hz (the twins' 'real'
      level), the molecule-specific energy reference.npz energy, the atoms placed from the current by locate_molecule.locate
      and the split repeated at the placement's extremes; read against the twins' calibration (--twins). R0 placement, R1
      the plain split, R2 the bands, R3 the tail diagnostics and the tail-term split, R4 the misfit, R5 what the tail-term
      apex depends on (the label of the r^-6 point, a CO of free-atom strength with metal behind it, the body's freedom, the
      point's element weights, 16 disjoint pixel sub-grids, the pattern). Findings: REAL_FINDINGS.
  NULL (--part null, null_part()): the tail-free twins on 20 (pyramid) and 40 (sphere) seeds per noise level: false-positive
      rates of the diagnostics, the 'planes' threshold A_PLANES of (a), and the bands' coverage without a tail.

The fit. check_twin.plan_split's problem (sphere form, unit weights, free lateral offset, a free constant per height; fit to
the molecule-specific frequency shift every 8th pixel, 625 columns; residual scaled by the noise), solved faster: analytic
sums over the 57 atoms with an analytic Jacobian (Geometry), the free constants eliminated exactly by removing the column mean
at each height, the same forward operator (twin.Plan.ops[1] through Plan.to_lattice[1]). One change of variables: the sphere
is fitted in K = C R^3 (the strength of its far field) instead of C, with K <= 1e10 instead of check_twin's C <= 1e7, because
a sphere shrinking towards a point at fixed K is a smooth path the C form can only crawl along its bound; C = K / R^3 is
reported. Noise-free the fast fit reproduces check_twin.plan_split (printed in Q1).

Scoring. Apex estimate = true molecule-specific energy - the fitted sphere's energy, both in reference.py's convention (zero
energy and force at 10 A, minus the corner-square mean), against the true apex + dipole (Truth 'apex_total') in the same
convention, over the molecule (true molecule-specific energy at the closest plane below -20 meV), at the closest plane and at
each pixel's true force minimum (the plan scores the apex only down to it). Noise enters through the fit only: the molecule-
specific energy is taken as known, so the numbers isolate the split (on real data its own error adds).

Units: angstrom, Hz, meV, pN; arrays [y, x, z].
"""
import argparse
import dataclasses
import math
import os
import pickle
import resource
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.optimize import least_squares, nnls

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from reference import REFERENCE_PATH, corner_mask, sample_heights  # noqa: E402
from twin import (MEV_A2_TO_N_PER_M, MEV_A_TO_PN, MOLECULE_PARTS, REAL_DATA_PATH, UFF, Model, Plan, TipBodySpec,  # noqa: E402
                  TwinSpec, load_truth, place_molecule, twin_paths)

PROJECT_DIR = Path(__file__).resolve().parents[1]
FIGURE_PATH = PROJECT_DIR / "figures" / "apex_tail_study.png"
NOISE_HZ = 0.04                      # check_twin's noise per sample: scales chi^2 when noise-free
FIT_STEP = 8                         # every 8th pixel, as check_twin.plan_split
MAIN = (3.0, 7.5)                    # the plan's tip-body window
COMMON = (5.0, 7.5)                  # the heights every band window contains
BAND_WINDOWS = ((2.0, 7.5), (2.5, 7.5), (3.0, 7.5), (4.0, 7.5), (5.0, 7.5), (5.0, 10.0))
ALPHAS = (0.0, 0.25, 0.5, 0.75, 1.0)
MATCHED_ALPHA = 0.5
OVER_MEV = -20.0                     # "over the molecule": true molecule-specific energy at the closest plane below this
OP_CUT = 1e-12                       # swing-operator nodes below this fraction of the largest entry are dropped
G_TIED = 3.3                         # tied apex point: the twins' apex height above the molecule plane at z = 0
G_PROFILE = (2.0, 2.5, 3.0, 3.3, 3.5, 4.0, 4.5, 5.0)   # noise-free profile of the tied fit over the apex height
G_BRACKET = (2.8, 3.3, 3.8)          # apex heights for the bracketing fits with a fixed tail
C6_FRACTIONS = (0.5, 1.0)            # ... of C6_MAX = UFF x2, O only: the twins' own generating tail, about one CO's own tail (R5 / FINDINGS)
# parameters: K = C R^3 (meV A^3 x A^3), R, h0 (A), offset x, y (A) [, C6 (meV A^6) [, g (A)]]
SPHERE_LO = np.array([0.0, 0.2, 0.5, -5.0, -5.0])
SPHERE_HI = np.array([1e10, 40.0, 20.0, 5.0, 5.0])
TAIL_LO, TAIL_HI = np.array([0.0, 2.0]), np.array([1e7, 5.0])
SPHERE_STARTS_C = ((1.0e4, 8.0, 7.0, 0.0, 0.0), (3.0e4, 4.0, 5.0, 0.0, 0.0))   # check_twin.plan_split's two starts (C form)
SPHERE_STARTS = tuple((c * r ** 3, r, h, x, y) for c, r, h, x, y in SPHERE_STARTS_C)
DELTA = {5: 11.0705, 6: 12.5916, 7: 14.0671}   # chi^2 0.95 quantile for p parameters: a fit's joint 95% region
SEEDS = (0, 1, 2, 3, 4)
LEVELS = ("real", "0.04")
DIAG_LEVELS = ("planes",)            # noise levels run for the diagnostics and the main window only
MAX_NFEV = 300


def rms(v):
    v = np.asarray(v, float)
    return float(np.sqrt(np.mean(np.square(v)))) if v.size else float("nan")


def ref_energy(u, f, lat, cm):
    """reference.py's convention, copied from check_twin.reference_convention: zero energy and force at 10 A, minus the
    corner-square mean. u in meV, f in pN, [y, x, z]."""
    e = u - u[..., -1:] - f[..., -1:] * (lat[-1] - lat) / MEV_A_TO_PN
    return e - e[cm].mean(axis=0)


def ref_force(f, cm):
    """The molecule-specific force in the same convention (pN): zero at 10 A, minus the corner mean."""
    g = f - f[..., -1:]
    return g - g[cm].mean(axis=0)


def peak_mb():
    """Peak resident memory of this process and of its largest finished child (macOS reports bytes)."""
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1e6


# --- the forward model: sphere body plus an optional apex r^-6 point, analytic in every parameter --------------------
class Geometry:
    """The molecule's atoms (flat, as copc.xyz is) and a set of columns, for the analytic sphere and tail sums.

    Sphere (the plan's form, unit weights; twin.Model's tip body of kind "sphere" with K = C R^3):
        U = -K sum_a q^-3,  q = rho_a^2 + t^2 - R^2,  t = z + h0 + R - za,  rho_a from the column shifted by (ox, oy)
    Tail (a point directly above the column at z + g over the molecule plane):
        U = -C6 sum_a r_a^-6,  r_a^2 = rho_a^2 + h^2,  h = z + g - za
    Force gradient of either: 6 K sum_a (q^-4 - 8 s^2 q^-5), K = C R^3 or C6, s = t or h. A sphere with R -> 0 at fixed K is
    the tail point at z + h0: the two terms are degenerate there."""

    def __init__(self, atoms_xyz, xs, ys):
        za = atoms_xyz[:, 2]
        if np.ptp(za) > 1e-9:
            raise ValueError("the analytic sums assume a flat molecule")
        self.za0 = float(za[0])
        self.ax, self.ay = atoms_xyz[:, 0].astype(float), atoms_xyz[:, 1].astype(float)
        self.xs, self.ys = np.asarray(xs, float).ravel(), np.asarray(ys, float).ravel()
        self.dx0 = self.xs[None, :] - self.ax[:, None]          # (atoms, columns)
        self.dy0 = self.ys[None, :] - self.ay[:, None]
        self.rho2_0 = self.dx0 ** 2 + self.dy0 ** 2

    @staticmethod
    def _sums(rho2, a, dx=None, dy=None, deriv=False):
        """Sums over atoms of q^-p (p = 4, 5, and 6 with deriv) for q = rho2 + a(height), and of q^-5 dx, q^-6 dx, ..."""
        q = rho2[:, :, None] + a[None, None, :]
        iq = 1.0 / q
        iq2 = iq * iq
        iq4 = iq2 * iq2
        iq5 = iq4 * iq
        out = {4: iq4.sum(axis=0), 5: iq5.sum(axis=0)}
        if deriv:
            iq6 = iq5 * iq
            out[6] = iq6.sum(axis=0)
            if dx is not None:
                out["5x"], out["6x"] = np.einsum("acn,ac->cn", iq5, dx), np.einsum("acn,ac->cn", iq6, dx)
                out["5y"], out["6y"] = np.einsum("acn,ac->cn", iq5, dy), np.einsum("acn,ac->cn", iq6, dy)
        return out

    def sphere_k(self, p, z, deriv=False):
        """Force gradient (meV/A^2) of the sphere at the columns and heights z; with deriv, its derivatives in (K, R, h0, ox, oy)."""
        k_, r, h0, ox, oy = p
        t = z + h0 + r - self.za0
        dx, dy = self.dx0 + ox, self.dy0 + oy
        s = self._sums(dx * dx + dy * dy, t * t - r * r, dx, dy, deriv)
        t2 = t * t
        phi = s[4] - 8.0 * t2 * s[5]
        if not deriv:
            return 6.0 * k_ * phi
        a = 6.0 * k_
        phi_q = -4.0 * s[5] + 40.0 * t2 * s[6]          # d phi / dq, summed with the atoms' own q
        phi_t = -16.0 * t * s[5]                         # d phi / dt at fixed q
        return a * phi, (6.0 * phi,
                         a * ((2.0 * t - 2.0 * r) * phi_q + phi_t),      # dq/dR = 2t - 2R, dt/dR = 1
                         a * (2.0 * t * phi_q + phi_t),
                         a * 2.0 * (-4.0 * s["5x"] + 40.0 * t2 * s["6x"]),
                         a * 2.0 * (-4.0 * s["5y"] + 40.0 * t2 * s["6y"]))

    def tail_k(self, c6, g, z, deriv=False):
        """Force gradient (meV/A^2) of the tail; with deriv, its derivatives in (C6, g)."""
        h = z + g - self.za0
        s = self._sums(self.rho2_0, h * h, deriv=deriv)
        h2 = h * h
        psi = s[4] - 8.0 * h2 * s[5]
        if not deriv:
            return 6.0 * c6 * psi
        return 6.0 * c6 * psi, (6.0 * psi, 6.0 * c6 * (-24.0 * h * s[5] + 80.0 * h2 * h * s[6]))

    def sphere_energy_points(self, p, z):
        """U (meV) and F = -dU/dz (meV/A) of the sphere at one height per column (z: (columns,)), and their derivatives
        in (K, R, h0, ox, oy). Returns U, F, dU (5, columns), dF (5, columns)."""
        k_, r, h0, ox, oy = p
        t = np.asarray(z, float) + h0 + r - self.za0
        dx, dy = self.dx0 + ox, self.dy0 + oy
        q = dx * dx + dy * dy + (t * t - r * r)[None, :]
        iq = 1.0 / q
        iq3 = iq * iq * iq
        iq4 = iq3 * iq
        iq5 = iq4 * iq
        s3, s4, s5 = iq3.sum(0), iq4.sum(0), iq5.sum(0)
        s4x, s4y, s5x, s5y = (iq4 * dx).sum(0), (iq4 * dy).sum(0), (iq5 * dx).sum(0), (iq5 * dy).sum(0)
        u = -k_ * s3
        f = -6.0 * k_ * t * s4
        du = np.stack([-s3, 3.0 * k_ * (2.0 * t - 2.0 * r) * s4, 6.0 * k_ * t * s4, 6.0 * k_ * s4x, 6.0 * k_ * s4y])
        dfz = np.stack([-6.0 * t * s4,
                        -6.0 * k_ * (s4 - 4.0 * t * (2.0 * t - 2.0 * r) * s5),
                        -6.0 * k_ * (s4 - 8.0 * t * t * s5),
                        48.0 * k_ * t * s5x,
                        48.0 * k_ * t * s5y])
        return u, f, du, dfz


def c_form(p):
    """(C, R, h0, ox, oy, ...) from (K, R, h0, ox, oy, ...): C = K / R^3, the plan's strength."""
    q = np.array(p, float)
    q[0] = q[0] / q[1] ** 3
    return q


# --- the fit in one window ---------------------------------------------------------------------------------------------
def bounds(n_par):
    lo, hi = np.r_[SPHERE_LO, TAIL_LO], np.r_[SPHERE_HI, TAIL_HI]
    return lo[:n_par], hi[:n_par]


class WindowProblem:
    """The plan's split in one height window: the sphere (5 parameters), the sphere plus the apex point with g free (7) or
    tied at g_fixed (6), plus a free constant per height, fitted to the molecule-specific frequency shift at the columns of
    `geom`. data: (columns, lattice heights) in Hz; sigma: noise per lattice height (Hz), the residual's scale."""

    def __init__(self, geom, nodes, op_lattice, lat, window, data, sigma, g_fixed=None, c6_fixed=None):
        self.geom, self.window, self.g_fixed, self.c6_fixed = geom, tuple(window), g_fixed, c6_fixed
        self.win = (lat >= window[0]) & (lat <= window[1])
        o = op_lattice[self.win]
        mag = np.max(np.abs(o), axis=0)
        live = mag > OP_CUT * mag.max()
        self.z, self.op = nodes[live], o[:, live] * MEV_A2_TO_N_PER_M      # meV/A^2 at the nodes -> Hz at the window heights
        self.sigma = np.asarray(sigma, float)[self.win]
        d = np.asarray(data, float)[:, self.win]
        self.d = (d - d.mean(axis=0)) / self.sigma
        self.n, self.n_heights = d.size, int(self.win.sum())
        self._tail = {}
        if c6_fixed is not None:          # a known tail at g_fixed: subtracted from the data, the sphere fitted to the rest
            self.d = self.d - self._shift(c6_fixed * self._tail_unit(g_fixed)[0])

    def dof(self, n_par):
        return self.n - self.n_heights - n_par

    def _shift(self, k):
        m = k @ self.op.T
        return (m - m.mean(axis=0)) / self.sigma

    def _tail_unit(self, g):
        if g not in self._tail:
            if len(self._tail) > 8:
                self._tail.clear()
            self._tail[g] = self.geom.tail_k(1.0, g, self.z, deriv=True)
        return self._tail[g]

    def _g(self, p):
        return self.g_fixed if len(p) == 6 else p[6]

    def model(self, p):
        k = self.geom.sphere_k(p[:5], self.z)
        if len(p) > 5:
            k = k + p[5] * self._tail_unit(self._g(p))[0]
        return self._shift(k)

    def fun(self, p):
        return (self.model(p) - self.d).ravel()

    def chi2(self, p):
        r = self.fun(p)
        return float(r @ r)

    def jac(self, p):
        _, ds = self.geom.sphere_k(p[:5], self.z, deriv=True)
        cols = list(ds)
        if len(p) > 5:
            k1, (_, dg1) = self._tail_unit(self._g(p))
            cols.append(k1)
            if len(p) == 7:
                cols.append(p[5] * dg1)
        return np.stack([self._shift(c).ravel() for c in cols], axis=1)

    def linear_start(self, p):
        """The best non-negative K (and C6) for the other parameters of p: a start never far off in scale."""
        p = np.array(p, float)
        cols = [self._shift(self.geom.sphere_k(np.r_[1.0, p[1:5]], self.z)).ravel()]
        if len(p) > 5:
            cols.append(self._shift(self._tail_unit(self._g(p))[0]).ravel())
        coef, _ = nnls(np.stack(cols, axis=1), self.d.ravel())
        p[0] = coef[0]
        if len(p) > 5:
            p[5] = coef[1]
        lo, hi = bounds(len(p))
        return np.clip(p, lo + 1e-9 * (hi - lo), hi - 1e-9 * (hi - lo))


@dataclass(eq=False)
class Fit:
    window: tuple
    p: np.ndarray            # K, R, h0, ox, oy [, C6 [, g]]
    chi2: float
    n: int
    dof: int
    cov: np.ndarray          # linearised covariance of p, noise as scaled (pinv of J'J at the optimum)
    nfev: int
    start: int
    common: float = float("nan")    # chi^2 on the common heights (5-7.5 A) above the best fit there
    accept: bool = True
    est: dict = None                # apex estimate, filled by the scorer

    @property
    def form(self):
        return {5: "plain", 6: "tied", 7: "tail"}[len(self.p)]

    @property
    def red(self):
        return self.chi2 / self.dof


def run_fit(prob, x0, start_index=0, linear_init=True, max_nfev=MAX_NFEV):
    x0 = prob.linear_start(x0) if linear_init else np.array(x0, float)
    lo, hi = bounds(len(x0))
    x0 = np.clip(x0, lo, hi)
    res = least_squares(prob.fun, x0, jac=prob.jac, bounds=(lo, hi), x_scale="jac", max_nfev=max_nfev)
    j = res.jac
    return Fit(prob.window, res.x, float(2.0 * res.cost), prob.n, prob.dof(len(x0)), np.linalg.pinv(j.T @ j), int(res.nfev), start_index)


def tail_starts(plain_p, g_fixed=None):
    """Starts for the sphere + tail fit: the plain optimum with the apex point at 2.5 and 4.5 A, and check_twin's second
    sphere start with the point at 3.5 A (K and C6 then set by a non-negative linear solve). Tied: the point at g_fixed.
    (Two more, the point at 3.5 A and the first sphere start, found no other optimum on the pyramid at alpha 1.)"""
    if g_fixed is not None:
        return [np.r_[plain_p, 0.0], np.r_[np.array(SPHERE_STARTS[1], float), 0.0]]
    return [np.r_[plain_p, 0.0, 2.5], np.r_[plain_p, 0.0, 4.5], np.r_[np.array(SPHERE_STARTS[1], float), 0.0, 3.5]]


def distinct(fits, tol=2e-3):
    """Fits sorted by chi^2 with duplicates (the same optimum from different starts) removed."""
    out = []
    floor = np.array([1e2, 0.05, 0.05, 0.05, 0.05, 1e2, 0.05])
    for f in sorted(fits, key=lambda f: f.chi2):
        scale = np.maximum(np.abs(f.p), floor[:len(f.p)])
        if not any(np.all(np.abs(f.p - g.p) <= tol * scale) for g in out):
            out.append(f)
    return out


# --- the volumes: one tip body, its molecule, and the parts a tail fraction combines ----------------------------------
COMPONENTS = ("body", "apex_sw", "apex_plain", "dipole")


def lattice_part(plan, part, xs, ys, chunk=2000):
    """Energy (meV), force (pN) and frequency shift (Hz) of one non-body part on the reference lattice, exactly as
    twin.Plan.columns computes them (fine nodes, Plan.to_lattice[0]), without the file's 3001 heights."""
    m, n_lat = plan.model, len(plan.lattice)
    fine_z = np.concatenate([plan.lattice, [plan.z_top], plan.ops[0].z_nodes])
    e, f, d = (np.empty((len(xs), n_lat)) for _ in range(3))
    for i in range(0, len(xs), chunk):
        u, ff, k = getattr(m, part)(xs[i:i + chunk], ys[i:i + chunk], fine_z)
        e[i:i + chunk], f[i:i + chunk] = u[:, :n_lat], ff[:, :n_lat]
        d[i:i + chunk] = k[:, n_lat + 1:] @ plan.to_lattice[0].T
    return e, f, d


def tail_spec(spec):
    """The same twin with the apex's switch removed: plain Lennard-Jones (preset 'pyramid_tail' for the pyramid)."""
    return spec.replace(apex=dataclasses.replace(spec.apex, switch_off_a=None))


def true_c6(spec):
    """The apex tail's true dispersion coefficients: 2 eps rm^6 per O-element pair (UFF, Lorentz-Berthelot, eps x scale),
    and their mean over the molecule's atoms (what a unit-weight point term stands in for)."""
    a = spec.apex
    eps_o, rm_o = a.params[a.atom]
    per = {e: 2.0 * math.sqrt(eps_o * a.params[e][0]) * a.scale * (0.5 * (rm_o + a.params[e][1])) ** 6 for e in UFF if e != "O"}
    elements = place_molecule(spec).elements
    return per, float(np.mean([per[e] for e in elements]))


@dataclass(eq=False)
class Body:
    """One tip body and molecule placement. comps[name]: e, f = energy, force in reference.py's convention on the full
    lattice (float32 [y, x, z]); d = frequency shift at the fit's columns (every FIT_STEP-th pixel, float64 [cols, z]).
    The apex with tail fraction alpha is (1 - alpha) apex_sw + alpha apex_plain: every pair LJ (S + alpha (1 - S))."""
    name: str
    spec: TwinSpec
    x: np.ndarray
    y: np.ndarray
    lat: np.ndarray
    cm: np.ndarray
    atoms: np.ndarray
    comps: dict
    gram: np.ndarray                 # <contrast_i, contrast_j> over the frame in 3-7.5 A (contrast: df minus corner mean)
    contrast: dict                   # comp -> largest |df - corner mean| at each lattice height
    sub: tuple
    load_seconds: float = 0.0

    def case(self, alpha, scale=1.0, label=None):
        return Case(self, float(alpha), float(scale), label or f"{self.name} a={alpha:g}" + (f" matched (body x{scale:.3f})" if scale != 1.0 else ""))

    def matched_scale(self, alpha):
        """Body factor s making the rms molecule-specific contrast over the frame in 3-7.5 A equal to alpha = 0's."""
        g = self.gram
        w0 = np.array([1.0, 1.0, 0.0, 1.0])
        rest = np.array([0.0, 1.0 - alpha, alpha, 1.0])
        a, b, c = g[0, 0], 2.0 * rest @ g[:, 0], rest @ g @ rest - w0 @ g @ w0
        return float((-b + math.sqrt(b * b - 4.0 * a * c)) / (2.0 * a))


def _truth_arrays(name, parts):
    """Only the arrays the study needs from a truth file (energy, force, frequency shift of the named parts), and its spec
    and axes: twin.load_truth reads every array, the substrate's included, which doubles the peak memory."""
    from twin import truth_path
    with np.load(truth_path(name), allow_pickle=False) as f:
        out = {k: f[k] for k in ("x", "y", "z")}
        out["spec"] = TwinSpec.from_json(str(f["spec"]))
        for part in parts:
            for k in ("energy", "force", "df"):
                out[f"{k}_{part}"] = f[f"{k}_{part}"]
    return out


def load_body(kind):
    """kind 'pyramid': twin_pyramid (switched apex) and twin_pyramid_tail (plain apex) truth files, whose tip body and dipole
    must be identical. kind 'sphere': twin_sphere's truth, its plain apex computed here with twin.Plan's machinery."""
    t0 = time.time()
    keys = ("energy", "force", "df")
    if kind == "pyramid":
        sw = _truth_arrays("twin_pyramid", MOLECULE_PARTS)
        tl = _truth_arrays("twin_pyramid_tail", MOLECULE_PARTS)
        if tail_spec(sw["spec"]).replace(name="twin_pyramid_tail") != tl["spec"]:
            raise RuntimeError("twin_pyramid_tail's spec is not twin_pyramid's with the switch off")
        for k in keys:
            if not (np.array_equal(sw[f"{k}_tip_body"], tl[f"{k}_tip_body"]) and np.array_equal(sw[f"{k}_apex_dipole"], tl[f"{k}_apex_dipole"])):
                raise RuntimeError("twin_pyramid_tail's tip body or dipole differs from twin_pyramid's")
        raw = {"body": [sw.pop(f"{k}_tip_body") for k in keys], "apex_sw": [sw.pop(f"{k}_apex") for k in keys],
               "apex_plain": [tl.pop(f"{k}_apex") for k in keys], "dipole": [sw.pop(f"{k}_apex_dipole") for k in keys]}
        spec, x, y, lat = sw["spec"], sw["x"], sw["y"], sw["z"]
        del sw, tl
    else:
        tr = _truth_arrays("twin_sphere", MOLECULE_PARTS)
        spec, x, y, lat = tr["spec"], tr["x"], tr["y"], tr["z"]
        raw = {"body": [tr.pop(f"{k}_tip_body") for k in keys], "apex_sw": [tr.pop(f"{k}_apex") for k in keys],
               "dipole": [tr.pop(f"{k}_apex_dipole") for k in keys]}
        del tr
        plan = Plan(tail_spec(spec))
        xx, yy = np.meshgrid(x, y)
        e, f, d = lattice_part(plan, "apex", xx.ravel(), yy.ravel())
        shape = xx.shape + (len(lat),)
        raw["apex_plain"] = [a.reshape(shape).astype(np.float32) for a in (e, f, d)]
        del plan, e, f, d
    cm = corner_mask((len(y), len(x)))
    win = (lat >= MAIN[0]) & (lat <= MAIN[1])
    comps, contrast, flat = {}, {}, {}
    for name in COMPONENTS:
        u, f, d = (a.astype(float) for a in raw.pop(name))
        comps[name] = dict(e=ref_energy(u, f, lat, cm).astype(np.float32), f=ref_force(f, cm).astype(np.float32),
                           d=d[::FIT_STEP, ::FIT_STEP].reshape(-1, len(lat)).copy())
        c = d - d[cm].mean(axis=0)
        contrast[name] = np.max(np.abs(c), axis=(0, 1))
        flat[name] = c[:, :, win].ravel()
        del u, f, d, c
    gram = np.array([[flat[a] @ flat[b] for b in COMPONENTS] for a in COMPONENTS])
    del flat
    iy, ix = np.meshgrid(np.arange(0, len(y), FIT_STEP), np.arange(0, len(x), FIT_STEP), indexing="ij")
    return Body(kind, spec, x, y, lat, cm, place_molecule(spec).xyz, comps, gram, contrast, (iy.ravel(), ix.ravel()), time.time() - t0)


class Case:
    """A tip body with tail fraction alpha and body factor `scale`: the truth the split is scored against."""

    def __init__(self, body, alpha, scale, label):
        self.body, self.alpha, self.scale, self.label = body, alpha, scale, label
        w = dict(body=scale, apex_sw=1.0 - alpha, apex_plain=alpha, dipole=1.0)
        wa = dict(body=0.0, apex_sw=1.0 - alpha, apex_plain=alpha, dipole=1.0)
        comb = lambda key, ww: sum(ww[n] * body.comps[n][key].astype(float) for n in COMPONENTS if ww[n] != 0.0)  # noqa: E731
        mol_f = comb("f", w)
        self.kmin = np.argmin(mol_f, axis=2)                      # per pixel: the true molecule-specific force minimum
        del mol_f
        mol_e, apex = comb("e", w), comb("e", wa)
        self.mol_e0, self.apex0 = mol_e[:, :, 0], apex[:, :, 0]
        self.mol_ef = np.take_along_axis(mol_e, self.kmin[:, :, None], 2)[:, :, 0]
        self.apexf = np.take_along_axis(apex, self.kmin[:, :, None], 2)[:, :, 0]
        del mol_e, apex
        self.over = self.mol_e0 < OVER_MEV
        self.data = sum(w[n] * body.comps[n]["d"] for n in COMPONENTS if w[n] != 0.0)   # fit columns x lattice heights
        cm, win = body.cm, (body.lat >= MAIN[0]) & (body.lat <= MAIN[1])
        tot = {}
        for key, ww in (("body", dict(body=scale)), ("apex", dict(apex_sw=1.0 - alpha, apex_plain=alpha)), ("dipole", dict(dipole=1.0))):
            dd = sum(v * body.comps[n]["d"] for n, v in ww.items() if v != 0.0)
            tot[key] = dd if np.ndim(dd) else np.zeros_like(self.data)
        self.window_contrast = {k: float(np.max(np.abs(v[:, win] - v[:, win].mean(axis=0)))) for k, v in tot.items()}
        tb = body.spec.tip_body
        self.true_sphere = (np.array([tb.strength_mev_a3 * scale, tb.radius_a, tb.gap0_a, tb.offset_x, tb.offset_y])
                            if tb.kind == "sphere" and set(tb.element_weights.values()) == {1.0} else None)


# --- scoring: apex estimate = molecule-specific energy - the fitted sphere's, both in reference.py's convention -------
class Scorer:
    """The fitted sphere's energy in reference.py's convention over the molecule, at the closest plane and at each pixel's
    true force minimum, with its derivatives in the sphere's parameters (for the band's statistical part)."""

    def __init__(self, case):
        b = case.body
        self.case = case
        self.iy, self.ix = np.nonzero(case.over)
        self.kf = case.kmin[self.iy, self.ix]
        self.g = Geometry(b.atoms, b.x[self.ix], b.y[self.iy])
        cy, cx = np.nonzero(b.cm)
        self.levels = np.unique(np.r_[0, self.kf])
        nl = len(self.levels)
        self.gc = Geometry(b.atoms, np.tile(b.x[cx], nl), np.tile(b.y[cy], nl))   # corners x needed heights
        self.zc = np.repeat(b.lat[self.levels], len(cx))
        self.gc10 = Geometry(b.atoms, b.x[cx], b.y[cy])
        self.lat = b.lat
        self.mol0, self.molf = case.mol_e0[self.iy, self.ix], case.mol_ef[self.iy, self.ix]
        self.apex0, self.apexf = case.apex0[self.iy, self.ix], case.apexf[self.iy, self.ix]
        self.zf = b.lat[self.kf]

    def _e(self, geom, p, z, u10, f10, du10, df10):
        u, _, du, _ = geom.sphere_energy_points(p, z)
        zt = self.lat[-1]
        return u - u10 - f10 * (zt - z), du - du10 - df10 * (zt - z)

    def sphere(self, p):
        """Sphere energy (meV) at the closest plane and at the force minimum over the molecule, and derivatives (5, n)."""
        zt, n = self.lat[-1], len(self.iy)
        u10, f10, du10, df10 = self.g.sphere_energy_points(p, np.full(n, zt))
        e0, d0 = self._e(self.g, p, np.zeros(n), u10, f10, du10, df10)
        ef, dfm = self._e(self.g, p, self.zf, u10, f10, du10, df10)
        nc, nl = len(self.gc10.xs), len(self.levels)
        cu10, cf10, cdu10, cdf10 = self.gc10.sphere_energy_points(p, np.full(nc, zt))
        ec, dc = self._e(self.gc, p, self.zc, np.tile(cu10, nl), np.tile(cf10, nl), np.tile(cdu10, nl), np.tile(cdf10, nl))
        cmean, dcmean = ec.reshape(nl, nc).mean(axis=1), dc.reshape(5, nl, nc).mean(axis=2)
        pos = np.searchsorted(self.levels, self.kf)
        return e0 - cmean[0], d0 - dcmean[:, :1], ef - cmean[pos], dfm - dcmean[:, pos]

    def estimate(self, fit, inflate=1.0):
        """Apex estimate at the closest plane (a0) and the force minimum (af), their linearised standard deviations (s0,
        sf; covariance times `inflate`), the mean over the molecule and its standard deviation. Cached on the fit."""
        if fit.est is not None and fit.est["inflate"] == inflate:
            return fit.est
        e0, d0, ef, df = self.sphere(fit.p[:5])
        cov = fit.cov[:5, :5] * inflate
        g = -d0.mean(axis=1)
        fit.est = dict(a0=self.mol0 - e0, af=self.molf - ef, inflate=inflate,
                       s0=np.sqrt(np.maximum(np.einsum("in,ij,jn->n", d0, cov, d0), 0.0)),
                       sf=np.sqrt(np.maximum(np.einsum("in,ij,jn->n", df, cov, df), 0.0)),
                       mean0=float((self.mol0 - e0).mean()), mean0_sd=float(math.sqrt(max(g @ cov @ g, 0.0))))
        return fit.est

    def score(self, est, key="a0"):
        truth = self.apex0 if key == "a0" else self.apexf
        err = est[key] - truth
        return dict(rms=rms(err), max=float(np.max(np.abs(err))), bias=float(err.mean()), deepest=float(est[key].min()),
                    median=float(np.median(est[key])), true_deepest=float(truth.min()), true_median=float(np.median(truth)))


# --- noise -------------------------------------------------------------------------------------------------------------
_PLANES = {}


def noise_sigma(level, lat):
    """Noise standard deviation (Hz) per lattice height that the fit weights by. 'real' and 'planes': reference.npz's
    pixel_noise_hz (the real file's own pixel noise at the lattice heights, Reference.build's estimator); '0.04':
    check_twin's level; None: noise-free, scaled as 0.04."""
    if level in ("real", "planes"):
        with np.load(REFERENCE_PATH) as f:
            z, s = f["z"], f["pixel_noise_hz"]
        if not np.allclose(z, lat):
            raise ValueError("reference lattice differs from the twin's")
        return np.asarray(s, float)
    return np.full(len(lat), NOISE_HZ)


def plane_noise_operator(lat):
    """'planes' noise: standard deviation at the real file's 38 measured planes (twin.real_plane_noise: Reference.build's
    estimator at the planes, corrected for the 5 x 5 kernel) and the matrix taking plane values to the lattice heights:
    the not-a-knot cubic spline in z the real file uses (twin.Plan.plane_to_file), sampled linearly at the lattice."""
    if "op" not in _PLANES:
        from scipy.interpolate import make_interp_spline
        from twin import real_plane_noise
        import h5py
        planes, sig = real_plane_noise()
        with h5py.File(REAL_DATA_PATH, "r") as h:
            z_file = h["z"][...]
        to_file = make_interp_spline(planes, np.eye(len(planes)), k=3)(z_file)           # (3001, 38)
        _PLANES["op"] = (np.asarray(sig, float), sample_heights(to_file.T, z_file, lat).T)   # (38,), (lattice, 38)
    return _PLANES["op"]


def noise_draw(level, seed, n_cols, sigma, lat):
    """Noise at the fit's columns (every FIT_STEP-th pixel), the same as adding it to the whole lattice and sampling those
    pixels. One draw per (level, seed), used for every case (common random numbers)."""
    rng = np.random.default_rng([20261216, int(seed), ("real", "0.04", "planes").index(level)])
    if level == "planes":
        sig, op = plane_noise_operator(lat)
        return (rng.standard_normal((n_cols, len(sig))) * sig) @ op.T
    return rng.standard_normal((n_cols, len(sigma))) * sigma[None, :]


# --- one realization: every window, both forms, several starts --------------------------------------------------------
class Fitter:
    """The fit's columns and swing operator for one body; runs the plain, tail and tied-tail split in the windows."""

    def __init__(self, body, c6_max=None):
        self.body, self.c6_max = body, c6_max
        self.geom = Geometry(body.atoms, body.x[body.sub[1]], body.y[body.sub[0]])
        plan = Plan(body.spec)
        self.nodes, self.op = plan.ops[1].z_nodes.copy(), plan.to_lattice[1].copy()
        del plan

    def problem(self, data, sigma, window, g_fixed=None, c6_fixed=None):
        return WindowProblem(self.geom, self.nodes, self.op, self.body.lat, window, data, sigma, g_fixed, c6_fixed)

    def realization(self, data, sigma, warm=None, windows=BAND_WINDOWS):
        """{(form, window): distinct fits, best first} for forms plain and tail in every window and tied in MAIN, plus the
        plain main fit's scaled residual. Noise-free (warm None): check_twin's two sphere starts, then tail_starts().
        With noise: check_twin's second sphere start plus the noise-free optima of that window (warm); for the tail and tied
        forms the plain optimum with C6 from a linear solve plus the noise-free optima. Each fit is then tested on the
        common heights (COMMON): Fit.common, Fit.accept (see band())."""
        fits, probs = {}, {}
        for w in windows:
            prob = probs[w] = self.problem(data, sigma, w)
            starts = [np.array(s, float) for s in (SPHERE_STARTS if not warm else SPHERE_STARTS[1:])] + ([f.p for f in warm[("plain", w)]] if warm else [])
            plain = distinct([run_fit(prob, s, i) for i, s in enumerate(starts)])
            tstarts = ([np.r_[plain[0].p, 0.0, 3.5]] + [f.p for f in warm[("tail", w)]]) if warm else tail_starts(plain[0].p)
            tail = [run_fit(prob, s, i) for i, s in enumerate(tstarts)]
            if min(f.chi2 for f in tail) > plain[0].chi2 + 1e-6:
                # nested models: the tail form can always do as well as the plain one; start exactly there
                tail.append(run_fit(prob, np.r_[plain[0].p, 0.0, 3.5], len(tail), linear_init=False))
            fits[("plain", w)], fits[("tail", w)] = plain, distinct(tail)
        if MAIN in windows:
            prob_t = self.problem(data, sigma, MAIN, g_fixed=G_TIED)
            starts = tail_starts(fits[("plain", MAIN)][0].p, G_TIED) + ([f.p for f in warm[("tied", MAIN)]] if warm else [])
            fits[("tied", MAIN)] = distinct([run_fit(prob_t, s, i) for i, s in enumerate(starts)])
            if self.c6_max and set(BAND_WINDOWS) <= set(windows):
                # the bracketing fits: the strongest plausible tail (C6_MAX) at each apex height of G_BRACKET, subtracted
                for frac in C6_FRACTIONS:
                    for g in G_BRACKET:
                        pf = self.problem(data, sigma, MAIN, g_fixed=g, c6_fixed=frac * self.c6_max)
                        starts = [f.p for f in warm[("fixed", frac, g)]] if warm else [fits[("plain", MAIN)][0].p, np.array(SPHERE_STARTS[1], float)]
                        fits[("fixed", frac, g)] = distinct([run_fit(pf, s, i) for i, s in enumerate(starts)])
            if warm is None:
                # the noise-free profile of the tied fit over the apex height: how well do the data fix g?
                fits["profile"] = []
                for g in G_PROFILE:
                    pg = self.problem(data, sigma, MAIN, g_fixed=g)
                    fits["profile"].append((g, distinct([run_fit(pg, st, i) for i, st in enumerate(tail_starts(fits[("plain", MAIN)][0].p, g))])[0]))
        if COMMON in windows:
            pc = probs[COMMON]
            for form in ("plain", "tail"):
                allf = [f for w in windows for f in fits[(form, w)]]
                c2 = {id(f): pc.chi2(f.p) for f in allf}
                best = min(c2.values())
                p = 5 if form == "plain" else 7
                thr = DELTA[p] * max(1.0, best / pc.dof(p))
                for f in allf:
                    f.common = c2[id(f)] - best
                    f.accept = f.common <= thr
        resid = None
        if MAIN in windows:
            prob = probs[MAIN]
            resid = dict(r=prob.fun(fits[("plain", MAIN)][0].p).reshape(len(self.geom.xs), -1), z=self.body.lat[prob.win])
        return fits, resid


# --- the band (Part C step 6), made concrete --------------------------------------------------------------------------
BANDS = ("plan", "accepted")


def band(scorer, fits, form, which):
    """The band of the apex estimate at every molecule pixel, from the fits of one form:
      candidates  every distinct optimum (several starts) in every window of BAND_WINDOWS (starts 2, 2.5, 3, 4, 5 A to
                  7.5 A, and 5-10 A) whose chi^2 is within DELTA[p] x max(1, chi^2/dof) of the best in the same window:
                  "fits that match the data equally well" within a window (the 95% joint region, widened by the misfit);
      'plan'      all of them (Part C step 6 read literally: windows starting at 2 A included);
      'accepted'  only those that also match the data where every window overlaps, 5-7.5 A: their chi^2 there exceeds the
                  best on those heights by at most DELTA[p] x max(1, chi^2/dof there). A deeper window whose fit has been
                  pulled by signal the higher heights contradict is dropped. The best 5-7.5 fit always stays.
    Envelope 'E': per pixel the lowest and highest estimate; 'S': each estimate widened by +-sqrt(DELTA[p]) times its
    linearised standard deviation (covariance times max(1, chi^2/dof)), i.e. the envelope of the fits' 95% joint regions.
    Returns ({'a0', 'af'}: {'E': (lo, hi), 'S': (lo, hi)}, number of fits, windows used)."""
    ests, used = [], []
    for w in BAND_WINDOWS:
        fl = fits[(form, w)]
        best = fl[0]
        p = len(best.p)
        infl = max(1.0, best.red)
        for f in fl:
            if f.chi2 > best.chi2 + DELTA[p] * infl or (which == "accepted" and not f.accept):
                continue
            ests.append((scorer.estimate(f, infl), math.sqrt(DELTA[p])))
            if w not in used:
                used.append(w)
    out = {}
    for h, s in (("a0", "s0"), ("af", "sf")):
        a = np.stack([e[h] for e, _ in ests])
        wide = np.stack([k * e[s] for e, k in ests])
        out[h] = dict(E=(a.min(axis=0), a.max(axis=0)), S=((a - wide).min(axis=0), (a + wide).max(axis=0)))
    return out, len(ests), used


def band_stats(lo, hi, truth):
    inside = (truth >= lo) & (truth <= hi)
    return dict(width=float(np.median(hi - lo)), coverage=float(inside.mean()), centre_rms=rms(0.5 * (lo + hi) - truth))


# --- diagnostics: can the data tell a tail from no tail? ---------------------------------------------------------------
Z_WINDOW = 3.0                         # (a'): |z| above this
DCHI2_TAIL = 11.8                      # (b): chi^2 drop of the free-g tail above this (chi^2_2 at p = 0.0027)
DCHI2_TIED = 9.0                       # (b'): chi^2 drop of the tied-g tail above this (chi^2_1 at p = 0.0027)
Z_LATERAL = 3.0                        # (c): z above this
LATERAL_TOP = 3.6                      # (c): the bottom of the window used, 3.0 to this height
LATERAL_SIGMA_PX = 2.0                 # (c): Gaussian high-pass width in fit columns (2 x 0.8 A)


def diag_window_start(est_lo, est_hi):
    """(a') Hausman-type test of the window start on the mean apex over the molecule: 3-7.5 A against 4-7.5 A. Under no
    tail and an exact body both estimate the same thing and the wider window is the efficient one, so the difference has
    variance var(4-7.5) - var(3-7.5). Returns (difference meV, z)."""
    d = est_lo["mean0"] - est_hi["mean0"]
    var = est_hi["mean0_sd"] ** 2 - est_lo["mean0_sd"] ** 2
    if var <= 0.0:
        var = est_hi["mean0_sd"] ** 2 + est_lo["mean0_sd"] ** 2
    return d, d / math.sqrt(var)


_LATERAL_NULL = {}


def diag_lateral(resid, n_side):
    """(c) Lateral sharpness of the plain fit's residual at the bottom of the window: the scaled residual averaged over
    3.0-3.6 A on the fit's columns, high-passed (minus its Gaussian blur of 1.6 A), its sum of squares against what white
    noise gives through the same filter (exact mean and variance). A point r^-6 source is sharper than the blurred sphere.
    Returns the z-score."""
    use = resid["z"] <= LATERAL_TOP
    m = resid["r"][:, use].mean(axis=1).reshape(n_side, n_side)
    h = m - gaussian_filter(m, LATERAL_SIGMA_PX, mode="nearest")
    key = (n_side, int(use.sum()))
    if key not in _LATERAL_NULL:
        eye = np.eye(n_side * n_side).reshape(-1, n_side, n_side)
        mm = np.stack([e - gaussian_filter(e, LATERAL_SIGMA_PX, mode="nearest") for e in eye]).reshape(n_side * n_side, -1)
        a = mm.T @ mm
        v = 1.0 / key[1]
        _LATERAL_NULL[key] = (v * np.trace(a), math.sqrt(2.0 * v * v * np.sum(a * a)))
    mean0, sd0 = _LATERAL_NULL[key]
    return float((np.sum(h * h) - mean0) / sd0)


# --- one realization of one case, summarised ---------------------------------------------------------------------------
def summarize(scorer, fits, resid, n_side, full=True):
    """Scores, bands and diagnostics of one realization (all small numbers). full=False: main window and diagnostics only."""
    truth = dict(a0=scorer.apex0, af=scorer.apexf)
    out = {}
    forms = ("plain", "tail", "tied") if ("tied", MAIN) in fits else ("plain", "tail")
    for form in forms:
        fl = fits[(form, MAIN)]
        main = fl[0]
        infl = max(1.0, main.red)
        e = scorer.estimate(main, infl)
        k = DELTA[len(main.p)] * infl
        near = [f for f in fl if f.chi2 <= main.chi2 + k]
        o = dict(p=main.p.copy(), c=c_form(main.p), chi2=main.chi2, red=main.red, nfev=main.nfev, accept=main.accept, common=main.common,
                 score0=scorer.score(e, "a0"), scoref=scorer.score(e, "af"), sd0=float(np.median(e["s0"])),
                 n_near=len(near), near_mean0=[scorer.estimate(f, infl)["mean0"] for f in near], near_p=[f.p.copy() for f in near])
        if form != "tied":
            o["windows"] = {w: dict(p=fits[(form, w)][0].p.copy(), red=fits[(form, w)][0].red, accept=fits[(form, w)][0].accept,
                                    common=fits[(form, w)][0].common, n_distinct=len(fits[(form, w)]),
                                    score0=scorer.score(scorer.estimate(fits[(form, w)][0], max(1.0, fits[(form, w)][0].red)), "a0"),
                                    mean0=fits[(form, w)][0].est["mean0"], mean0_sd=fits[(form, w)][0].est["mean0_sd"])
                            for w in BAND_WINDOWS if (form, w) in fits}
        if full and form != "tied":
            o["band"], o["band_n"], o["band_windows"] = {}, {}, {}
            for which in BANDS:
                b, n, used = band(scorer, fits, form, which)
                o["band"][which] = {h: {kk: band_stats(lo, hi, truth[h]) for kk, (lo, hi) in v.items()} for h, v in b.items()}
                o["band_n"][which], o["band_windows"][which] = n, used
        out[form] = o
    if full and ("fixed", C6_FRACTIONS[0], G_BRACKET[0]) in fits:
        # the 'bracket' band: the plain form's 'accepted' S band joined with the S bands of the plain form fitted after
        # subtracting a fixed tail (C6_FRACTIONS x C6_MAX at each height of G_BRACKET), for every such tail the data do not
        # exclude: chi^2 above the plain fit's by at most T = max(DELTA_5 x max(1, chi2/dof), chi2 - dof of the plain fit).
        # The second term is the plain fit's own misfit beyond noise: with a body that is not a sphere, a tail that costs
        # less than the misfit the sphere already leaves cannot be ruled out by the fit.
        b, _, _ = band(scorer, fits, "plain", "accepted")
        pm = fits[("plain", MAIN)][0]
        thr = max(DELTA[5] * max(1.0, pm.red), pm.chi2 - pm.dof)
        o = dict(fixed={}, threshold=thr)
        lohi = {h: list(b[h]["S"]) for h in ("a0", "af")}
        k = math.sqrt(DELTA[5])
        for frac in C6_FRACTIONS:
            for g in G_BRACKET:
                f = fits[("fixed", frac, g)][0]
                infl = max(1.0, f.red)
                e = scorer.estimate(f, infl)
                ok = f.chi2 - pm.chi2 <= thr
                o["fixed"][(frac, g)] = dict(p=f.p.copy(), chi2=f.chi2, dchi2=f.chi2 - pm.chi2, accept=ok, score0=scorer.score(e, "a0"))
                if ok:
                    for h, sk in (("a0", "s0"), ("af", "sf")):
                        lohi[h][0] = np.minimum(lohi[h][0], e[h] - k * e[sk])
                        lohi[h][1] = np.maximum(lohi[h][1], e[h] + k * e[sk])
        o["band"] = {h: band_stats(lohi[h][0], lohi[h][1], truth[h]) for h in ("a0", "af")}
        o["n_accept"] = int(sum(v["accept"] for v in o["fixed"].values()))
        out["bracket"] = o
    if "profile" in fits:
        out["profile"] = []
        for g, f in fits["profile"]:
            e = scorer.estimate(f, 1.0)
            out["profile"].append(dict(g=g, chi2=f.chi2, c6=float(f.p[5]), rms=scorer.score(e, "a0")["rms"], bias=scorer.score(e, "a0")["bias"]))
    d = dict(dchi2=out["plain"]["chi2"] - out["tail"]["chi2"], common=out["plain"]["common"], common_accept=out["plain"]["accept"])
    if "tied" in out:
        d["dchi2_tied"] = out["plain"]["chi2"] - out["tied"]["chi2"]
    if (4.0, 7.5) in out["plain"].get("windows", {}):
        d["window_d"], d["window_z"] = diag_window_start(out["plain"]["windows"][MAIN], out["plain"]["windows"][(4.0, 7.5)])
    if resid is not None:
        d["lateral_z"] = diag_lateral(resid, n_side)
    out["diag"] = d
    return out


def run_case(fitter, case, levels=LEVELS, diag_levels=DIAG_LEVELS, seeds=SEEDS, log=print):
    """The case noise-free (scaled as 0.04 Hz) and under every noise level and seed. Returns a dict of small numbers."""
    t0 = time.time()
    lat = case.body.lat
    scorer = Scorer(case)
    n_side = len(np.unique(case.body.sub[0]))
    zf = lat[case.kmin[case.over]]
    res = dict(label=case.label, body=case.body.name, alpha=case.alpha, scale=case.scale, over=float(case.over.mean()),
               true_sphere=case.true_sphere, window_contrast=case.window_contrast,
               zf=dict(above=float(np.mean(zf > 0.0)), median=float(np.median(zf)), max=float(zf.max()), p90=float(np.percentile(zf, 90))),
               true_apex0=(float(scorer.apex0.min()), float(np.median(scorer.apex0))), levels={})
    free, resid = fitter.realization(case.data, noise_sigma(None, lat))
    res["free"] = summarize(scorer, free, resid, n_side)
    for level in levels + diag_levels:
        sig = noise_sigma(level, lat)
        windows = BAND_WINDOWS if level in levels else (MAIN, (4.0, 7.5), COMMON)
        for seed in seeds:
            data = case.data + noise_draw(level, seed, case.data.shape[0], sig, lat)
            fits, resid = fitter.realization(data, sig, warm=free, windows=windows)
            res["levels"][(level, seed)] = summarize(scorer, fits, resid, n_side, full=level in levels)
    res["seconds"] = time.time() - t0
    if log:
        log(f"   ({case.label}: {res['seconds']:.0f} s)")
    return res


def effective_c6(body, fitter):
    """The unit-weight C6 that best represents the plain apex's tail in the main window: the switched-off part of the
    apex (apex_plain - apex_sw), whose frequency shift at the fit's columns is projected (column means removed, uniform
    weights) on the point term at g = G_TIED. That is alpha = 1's tail; alpha scales it."""
    tail = body.comps["apex_plain"]["d"] - body.comps["apex_sw"]["d"]
    prob = fitter.problem(tail, noise_sigma(None, body.lat), MAIN)
    col = prob._shift(prob._tail_unit(G_TIED)[0]).ravel()
    return float(col @ prob.d.ravel() / (col @ col)), rms(prob.d.ravel() - col * (col @ prob.d.ravel() / (col @ col))) / rms(prob.d.ravel())


# --- Q1: the generated twin_pyramid_tail ------------------------------------------------------------------------------
def load_checks(name):
    """check_twin.py part 1 (simulator_checks), copied: TipVoxel's validation and the real file's layout, FastSimulator
    readings and bounds, Instrument's column. Run in a child process (the simulator holds the volume). Prints lines."""
    import h5py
    from fast_reader import FastSimulator
    from instrument import Instrument
    from TipVoxel_1_1 import CleanDataReader, _open_validate
    h5_path, truth_path = twin_paths(name)
    h, axes = _open_validate(Path(h5_path))
    try:
        attrs = dict(h.attrs)
        with h5py.File(REAL_DATA_PATH, "r") as real:
            filters = {c: (real[c].dtype, real[c].chunks, real[c].compression, real[c].shuffle) for c in ("Current", "FrequencyShift")}
        layout = all((h[c].dtype, h[c].chunks, h[c].compression, h[c].shuffle) == filters[c] for c in filters)
    finally:
        h.close()
    spec = TwinSpec.from_json(attrs["twin_spec"])
    with np.load(truth_path) as f:
        same_spec = TwinSpec.from_json(str(f["spec"])) == spec
    with CleanDataReader(h5_path) as reader:
        profiles = reader.noise_profiles()
    desc = str(attrs["data_description"]).lower()
    good = (layout and same_spec and "clean" in desc and "synthetic twin" in desc and float(attrs["oscillation_amplitude"]) == spec.amplitude_pm
            and len(profiles["FrequencyShift"][0]) == 38)
    print(f"   {'ok  ' if good else 'FAIL'} {name}: TipVoxel's _open_validate passes; float32, chunks (40, 40, 64), lzf with shuffle as the real file: "
          f"{layout}; spec in the file equals the truth's: {same_spec}; switch_off_a {spec.apex.switch_off_a} (plain Lennard-Jones); "
          f"noise profiles present; {os.path.getsize(h5_path) / 1e6:.0f} MB + truth {os.path.getsize(truth_path) / 1e6:.0f} MB")
    t0 = time.time()
    readings = []
    with FastSimulator(h5_path) as sim:
        sim.reset(spec.molecule_x, spec.molecule_y, 10.0)
        for (px, py) in ((spec.molecule_x, spec.molecule_y), (3.17, 15.02), (0.0, 19.9), (12.345, 6.789)):
            for pz in (0.0, 0.37, 2.5, 9.99, 30.0):
                r = sim.measure(px, py, pz, 0.002)
                readings.append((r.frequency_shift_hz, r.current_na, r.amplitude_pm, r.phase_error_rad))
        bounds_ = sim.get_bounds()
    readings = np.array(readings)
    with h5py.File(REAL_DATA_PATH, "r") as real:
        real_bounds = {k: (float(real[k][0]), float(real[k][-1])) for k in "xyz"}
    good = bool(np.all(np.isfinite(readings))) and bounds_ == real_bounds
    print(f"   {'ok  ' if good else 'FAIL'} {name}: FastSimulator loads ({time.time() - t0:.1f} s); {len(readings)} readings at 4 positions x 5 heights finite "
          f"(over the molecule centre at the closest plane {readings[0, 0]:+.3f} Hz); bounds identical to the real file's "
          f"(x {bounds_['x'][0]:g}-{bounds_['x'][1]:g}, y {bounds_['y'][0]:g}-{bounds_['y'][1]:g}, z {bounds_['z'][0]:g}-{bounds_['z'][1]:g} A)")
    t0 = time.time()
    x, y = axes["x"], axes["y"]
    ix, iy = int(np.argmin(np.abs(x - spec.molecule_x))), int(np.argmin(np.abs(y - spec.molecule_y)))
    with Instrument(data_path=h5_path, seed=1) as inst:
        inst.start(0.5, 0.5)
        inst.calibrate()
        col = inst.column(float(x[ix]), float(y[iy]), z_hi=10.0, duration=0.5)
    zs = np.linspace(0.0, 10.0, 201)
    with h5py.File(h5_path, "r") as hh:
        stored = hh["FrequencyShift"][iy, ix, :].astype(float)
    err = col.fit(zs) - np.interp(zs, axes["z"], stored)
    good = rms(err) < 0.1 and bool(np.all(np.isfinite(col.fit(zs))))
    print(f"   {'ok  ' if good else 'FAIL'} {name}: Instrument(data_path=twin, seed=1) calibrates and runs a 0.5 s column over the molecule centre: "
          f"{rms(err):.3f} Hz rms from the stored values (check_twin accepts 0.1; the real file gives 0.03-0.04), {time.time() - t0:.0f} s")
    print(f"   peak memory of this child process {peak_mb()[0]:.0f} MB")


def lattice_volume(path, heights, rows=40):
    """check_twin.lattice_volume, copied: the stored frequency shift at the lattice heights, [y, x, z], in row blocks."""
    import h5py
    with h5py.File(path, "r") as h:
        z = h["z"][...]
        d = h["FrequencyShift"]
        return np.concatenate([sample_heights(d[r:r + rows], z, heights) for r in range(0, d.shape[0], rows)])


def realism(df, z, corners, heights=(0.0, 1.0, 3.0, 5.0, 7.5)):
    """check_twin part 5's realism(), copied."""
    out = dict(range0=(float(df[:, :, 0].min()), float(df[:, :, 0].max())))
    squares = [(a, b) for a in (0, df.shape[0] - 10) for b in (0, df.shape[1] - 10)]
    for zz in (0.0, 3.0):
        i = int(np.argmin(np.abs(z - zz)))
        out[f"corner spread {zz:g}"] = float(np.ptp([df[a:a + 10, b:b + 10, i].mean() for a, b in squares]))
    for zz in heights:
        i = int(np.argmin(np.abs(z - zz)))
        c = df[:, :, i] - df[:, :, i][corners].mean()
        out[zz] = (float(c.min()), float(c.max()))
    return out


def sphere_model(spec, p):
    """check_twin.sphere_model, copied: the plan's fit form as a twin.Model (one sphere, unit weights)."""
    c, r, h0, ox, oy = p
    return Model(spec.replace(tip_body=TipBodySpec(kind="sphere", strength_mev_a3=c, radius_a=r, gap0_a=h0, offset_x=ox, offset_y=oy)))


def plan_split_exact(truth, plan, target, window=MAIN, fit_step=FIT_STEP):
    """check_twin.plan_split, copied (check_twin.py lines ~340-358): sphere form plus a free constant per height, fitted to
    the frequency-shift contrast `target` in the window every 8th pixel, residual / 0.04 Hz, finite differences, two starts."""
    lat = truth.z
    win = (lat >= window[0]) & (lat <= window[1])
    op = plan.to_lattice[1][win]
    live = np.flatnonzero(np.any(op != 0.0, axis=0))
    nodes, op = plan.ops[1].z_nodes[live], op[:, live]
    xx, yy = np.meshgrid(truth.x[::fit_step], truth.y[::fit_step])
    data = target[::fit_step, ::fit_step][:, :, win].reshape(-1, win.sum()).astype(float)

    def resid(p):
        _, _, k = sphere_model(truth.spec, p).tip_body(xx.ravel(), yy.ravel(), nodes)
        d = k @ op.T - data
        return (d - d.mean(axis=0)).ravel() / NOISE_HZ

    fits = [least_squares(resid, p0, x_scale=[1000.0, 1.0, 1.0, 1.0, 1.0], bounds=([0.0, 0.2, 0.5, -5.0, -5.0], [1e7, 40.0, 20.0, 5.0, 5.0]),
                          max_nfev=300) for p0 in ([1.0e4, 8.0, 7.0, 0.0, 0.0], [3.0e4, 4.0, 5.0, 0.0, 0.0])]
    return min(fits, key=lambda r: r.cost)


def q1(log):
    name = "twin_pyramid_tail"
    log("Q1. twin_pyramid_tail: generated with  python -I ps35/twin.py --name twin_pyramid_tail --preset pyramid_tail  (noise-free; 37 s, "
        "1.47 GB peak; files below)")
    log("   load checks (check_twin.py part 1, copied; in a child process):")
    t0 = time.time()
    done = subprocess.run([sys.executable, "-I", os.path.abspath(__file__), "--child-load", name], capture_output=True, text=True)
    log(done.stdout.rstrip("\n") + (f"\n   FAIL child ended with code {done.returncode}:\n{done.stderr[-2000:]}" if done.returncode else "")
        + f"\n   ({time.time() - t0:.0f} s)")
    # realism, as check_twin part 5, plus the per-part window contrast of part 4
    t0 = time.time()
    truth = load_truth(name)
    lat = truth.z
    cm = corner_mask((len(truth.y), len(truth.x)))
    vol = lattice_volume(twin_paths(name)[0], lat)
    r = realism(vol, lat, cm)
    del vol
    with np.load(REFERENCE_PATH) as f:
        r_real = realism(f["df_raw"].astype(float), f["z"], f["corner_mask"])
        real_deepest = float(f["energy"][:, :, 0].min())
    mol = truth.molecule_energy()[:, :, 0]
    apex_min, apex_total_min = float(truth.energy("apex").min()), float(truth.energy("apex_total").min())
    hs = (0.0, 1.0, 3.0, 5.0, 7.5)
    log(f"   realism (check_twin part 5): closest plane {r['range0'][0]:.2f} to {r['range0'][1]:+.2f} Hz; contrast with the corners "
        + ", ".join(f"{zz:g} A {r[zz][0]:+.2f}..{r[zz][1]:+.2f}" for zz in hs) + " Hz")
    log(f"      real volume:                         closest plane {r_real['range0'][0]:.2f} to {r_real['range0'][1]:+.2f} Hz; contrast "
        + ", ".join(f"{zz:g} A {r_real[zz][0]:+.2f}..{r_real[zz][1]:+.2f}" for zz in hs) + " Hz")
    log(f"      molecule-specific energy (reference.py's definition, Truth.molecule_energy) {mol.min():.1f} meV at its deepest (real {real_deepest:.1f}, "
        f"twin_pyramid -133); apex well {apex_min:.1f} meV ({apex_total_min:.1f} with the dipole; twin_pyramid -63/-71); corner squares differ by "
        f"{r['corner spread 0']:.3f} Hz at the closest plane (real {r_real['corner spread 0']:.3f})")
    log("      largest frequency-shift contrast with the corners per part (Hz), as check_twin part 4:")
    contrast = {}
    for p in MOLECULE_PARTS:
        d = truth[f"df_{p}"]
        contrast[p] = np.array([float(np.max(np.abs(d[:, :, i] - d[:, :, i][cm].mean()))) for i in range(len(lat))])
    for zz in (2.0, 3.0, 4.0, 5.0, 7.5):
        i = int(np.argmin(np.abs(lat - zz)))
        log(f"        {lat[i]:5.2f} A  apex (LJ) {contrast['apex'][i]:.3f}   tip body {contrast['tip_body'][i]:.3f}   dipole {contrast['apex_dipole'][i]:.3f}"
            f"   apex/body {contrast['apex'][i] / contrast['tip_body'][i]:.2f}")
    win = (lat >= MAIN[0]) & (lat <= MAIN[1])
    above = lat[win][contrast["apex"][win] > contrast["tip_body"][win]]
    log(f"        the apex's tail outweighs the tip body in the window up to {above.max() if above.size else float('nan'):.2f} A "
        f"(first version of the twins: 0.34 against 0.16 Hz at 3 A, 0.064 against 0.050 at 5 A) ({time.time() - t0:.0f} s)")
    # the plan's split, exactly as check_twin.plan_split does it
    t0 = time.time()
    plan = Plan(truth.spec)
    xx, yy = np.meshgrid(truth.x, truth.y)
    energy = {p: ref_energy(truth[f"energy_{p}"].astype(float), truth[f"force_{p}"].astype(float), lat, cm)[:, :, 0] for p in MOLECULE_PARTS}
    mol_e = sum(energy.values())
    apex_true = energy["apex"] + energy["apex_dipole"]
    over = mol_e < OVER_MEV
    fit = plan_split_exact(truth, plan, sum(truth[f"df_{p}"] for p in MOLECULE_PARTS))
    p = fit.x
    u, f, _ = sphere_model(truth.spec, p).tip_body(xx.ravel(), yy.ravel(), lat[[0, -1]])
    u, f = u.reshape(xx.shape + (2,)), f.reshape(xx.shape + (2,))
    e = u[:, :, 0] - u[:, :, 1] - f[:, :, 1] * (lat[-1] - lat[0]) / MEV_A_TO_PN
    est = mol_e - (e - e[cm].mean())
    err = est - apex_true
    log(f"   the plan's split exactly as check_twin.plan_split (twin.Model, finite differences, two starts; noise-free, chi^2 at 0.04 Hz; "
        f"{time.time() - t0:.0f} s):")
    log(f"      recovered C {p[0]:.0f} meV A^3, R {p[1]:.2f} A, h0 {p[2]:.2f} A, offset ({p[3]:+.2f}, {p[4]:+.2f}) A; chi^2 {2 * fit.cost:.0f} over "
        f"{fit.fun.size} values (twin_pyramid, no tail: 1267)")
    log(f"      apex error at the closest plane over the molecule ({over.mean():.0%} of the frame): {rms(err[over]):.2f} meV rms, "
        f"{np.max(np.abs(err[over])):.2f} max, {err[over].mean():+.2f} mean bias (twin_pyramid: 4.93 rms, 9.41 max)")
    log(f"      recovered apex (apex + dipole) deepest {est[over].min():.1f} meV, median {np.median(est[over]):.1f}; true deepest "
        f"{apex_true[over].min():.1f}, median {np.median(apex_true[over]):.1f}; true molecule-specific energy deepest {mol_e[over].min():.1f}")
    del truth, plan, energy
    return dict(p=p, chi2=2 * fit.cost, rms=rms(err[over]), max=float(np.max(np.abs(err[over]))), bias=float(err[over].mean()))


# --- report ------------------------------------------------------------------------------------------------------------
def fmt_p(p, tail=True):
    c = c_form(p)
    s = f"C {c[0]:8.0f} R {c[1]:5.2f} h0 {c[2]:5.2f} off ({c[3]:+.2f},{c[4]:+.2f})"
    if tail and len(p) > 5:
        s += f" C6 {p[5]:7.0f}" + (f" g {p[6]:.2f}" if len(p) == 7 else f" g={G_TIED:g}")
    return s


def noisy(res, level, fn):
    vals = [fn(v) for (lv, _), v in res["levels"].items() if lv == level]
    return np.array(vals, float)


def report_sweep(results, c6, q1res, log):
    cases = [r for b in ("pyramid", "sphere") for r in results if r["body"] == b]
    log("\nQ2. Tail-fraction sweep, noise-free (chi^2 scaled as 0.04 Hz). Apex error at the closest plane over the molecule (meV): rms / max / "
        "mean bias; recovered and true apex deepest and median")
    for b in ("pyramid", "sphere"):
        per, mean = c6[b]["per"], c6[b]["mean"]
        log(f"   {b}: true C6 per O-element pair (UFF x2) " + ", ".join(f"O-{e} {v / 1e3:.1f}" for e, v in per.items())
            + f" eV A^6; mean over the 57 atoms {mean / 1e3:.1f}; best unit-weight point at g = {G_TIED:g} A for alpha = 1: "
            f"{c6[b]['eff'] / 1e3:.1f} eV A^6 (leaves {c6[b]['eff_resid']:.0%} of the tail's window signal)")
    log("   case                          window contrast (Hz)    form   fit                                                          chi2    "
        "err rms   max   bias  | deepest est/true  median est/true")
    for r in cases:
        wc = r["window_contrast"]
        for i, form in enumerate(("plain", "tail", "tied")):
            o = r["free"][form]
            s = o["score0"]
            head = f"   {r['label']:<30s}body {wc['body']:.3f} apex {wc['apex']:.3f} dip {wc['dipole']:.3f}" if i == 0 else " " * 72
            log(f"{head}  {form:5s}  {fmt_p(o['p']):<60s} {o['chi2']:7.0f}  {s['rms']:6.2f} {s['max']:6.2f} {s['bias']:+6.2f}  | "
                f"{s['deepest']:6.1f} / {s['true_deepest']:6.1f}   {s['median']:6.1f} / {s['true_median']:6.1f}")
    log("   at each pixel's force minimum instead of the closest plane (rms meV, plain / tail): "
        + "; ".join(f"{r['label']} {r['free']['plain']['scoref']['rms']:.2f} / {r['free']['tail']['scoref']['rms']:.2f}" for r in cases))
    log("   true force minimum (molecule-specific force) over the molecule: share of pixels above the closest plane, median, 90th percentile, "
        "highest (A): " + "; ".join(f"{r['label']} {r['zf']['above']:.0%}, {r['zf']['median']:.2f}, {r['zf']['p90']:.2f}, {r['zf']['max']:.2f}" for r in cases))
    log("   sphere body: plain fit's sphere against the true (C, R, h0): " + "; ".join(
        f"a={r['alpha']:g}{' m' if r['scale'] != 1 else ''} C {c_form(r['free']['plain']['p'])[0]:.0f}/{r['true_sphere'][0]:.0f} "
        f"R {r['free']['plain']['p'][1]:.2f} h0 {r['free']['plain']['p'][2]:.2f}" for r in cases if r["body"] == "sphere"))

    log("\nQ3. The band under noise. 'real' = reference.npz pixel_noise_hz per lattice height (0.014-0.031 Hz, white), '0.04' = check_twin's level; "
        f"seeds {', '.join(map(str, SEEDS))}.")
    log("   Definition (band() in the script): candidates = every distinct optimum, in every window of " + ", ".join(f"{a:g}-{b:g}" for a, b in BAND_WINDOWS)
        + " A, within DELTA_p x max(1, chi2/dof) of its window's best (DELTA_5 11.07, DELTA_7 14.07). 'plan' = all candidates; 'accepted' = only")
    log("   those whose chi^2 on 5-7.5 A (heights every window holds) is within DELTA_p x max(1, chi2/dof) of the best there. E = envelope of the "
        "estimates; S = envelope of estimate +- sqrt(DELTA_p) x linearised sd (covariance x max(1, chi2/dof)).")
    log("   Per case: band width (median over pixels, meV), coverage of the true apex + dipole at the closest plane (share of molecule pixels; mean "
        "and lowest over seeds), rms error of the band centre; windows kept by 'accepted' (noise-free; and how often over seeds).")
    for level in (None,) + LEVELS:
        log(f"   --- {'noise-free' if level is None else level} ---")
        log("   case                           form   | plan E: width cover  centre | plan S: width cover | accepted E: width cover centre | "
            "accepted S: width cover (lowest) centre | at force min | bracket: width cover (lowest) centre | at force min")
        for r in cases:
            for form in ("plain", "tail"):
                def g(which, kind, key, h="a0", fn=np.mean):
                    if level is None:
                        return r["free"][form]["band"][which][h][kind][key]
                    return float(fn(noisy(r, level, lambda v: v[form]["band"][which][h][kind][key])))
                def gb(key, h="a0", fn=np.mean):
                    if level is None:
                        return r["free"]["bracket"]["band"][h][key]
                    return float(fn(noisy(r, level, lambda v: v["bracket"]["band"][h][key])))
                low = "" if level is None else f"({g('accepted', 'S', 'coverage', fn=np.min):4.0%})"
                blow = "" if level is None else f"({gb('coverage', fn=np.min):4.0%})"
                br = (f" {gb('width'):7.1f} {gb('coverage'):5.0%} {blow:6s} {gb('centre_rms'):6.1f} | {gb('coverage', 'af'):5.0%}") if form == "plain" else ""
                log(f"   {r['label']:<30s} {form:5s}  | {g('plan', 'E', 'width'):7.1f} {g('plan', 'E', 'coverage'):5.0%} {g('plan', 'E', 'centre_rms'):6.1f} |"
                    f" {g('plan', 'S', 'width'):7.1f} {g('plan', 'S', 'coverage'):5.0%} |"
                    f" {g('accepted', 'E', 'width'):7.1f} {g('accepted', 'E', 'coverage'):5.0%} {g('accepted', 'E', 'centre_rms'):6.1f} |"
                    f" {g('accepted', 'S', 'width'):7.1f} {g('accepted', 'S', 'coverage'):5.0%} {low:6s} {g('accepted', 'S', 'centre_rms'):6.1f} |"
                    f" {g('accepted', 'S', 'coverage', 'af'):5.0%}        |" + br)
    log(f"   'bracket' = the plain form's 'accepted' S band joined with the S bands of the plain form fitted after subtracting a fixed apex tail, "
        f"C6 = {' and '.join(f'{x:g}' for x in C6_FRACTIONS)} x C6_MAX at g = {', '.join(f'{g:g}' for g in G_BRACKET)} A, C6_MAX = "
        f"{c6['pyramid']['mean'] / 1e3:.1f} eV A^6 (UFF x2: the mean of 2 eps rm^6 over the atoms, the twins' own generating tail, and 3.3 A is their")
    log("   apex height: on the twins this grid holds the truth, so its tail coverage is in-sample), for each tail the data do not exclude: chi^2 above "
        "the plain fit's by at most max(DELTA_5 x max(1, chi2/dof), chi2 - dof of the plain fit) (the second term: the plain fit's own misfit beyond noise).")
    log("   the fixed-tail fits, noise-free: apex error rms (bias) meV, chi^2 above the plain fit's, kept (+) or excluded (-); then how many of the six "
        "were kept over the 'real' seeds (mean)")
    for r in cases:
        fx = r["free"]["bracket"]["fixed"]
        nk = noisy(r, "real", lambda v: v["bracket"]["n_accept"])
        log(f"     {r['label']:<30s} " + "; ".join(f"{fr:g}xC6 g {g:g}: {fx[(fr, g)]['score0']['rms']:4.1f} ({fx[(fr, g)]['score0']['bias']:+5.1f}) "
                                                  f"{fx[(fr, g)]['dchi2']:+7.0f}{'+' if fx[(fr, g)]['accept'] else '-'}" for fr in C6_FRACTIONS for g in G_BRACKET)
            + f" | kept, real: {nk.mean():.1f}")
    log("   windows kept by 'accepted' (noise-free; count over the 'real' seeds):")
    for r in cases:
        for form in ("plain", "tail"):
            used = r["free"][form]["band_windows"]["accepted"]
            counts = {w: int(sum(w in v[form]["band_windows"]["accepted"] for (lv, _), v in r["levels"].items() if lv == "real")) for w in BAND_WINDOWS}
            log(f"     {r['label']:<30s} {form:5s} noise-free " + ",".join(f"{a:g}-{b:g}" for a, b in used) + "; real: "
                + " ".join(f"{a:g}-{b:g}:{counts[(a, b)]}" for a, b in BAND_WINDOWS))
    log("   the main window's apex error under noise (rms meV at the closest plane, mean over seeds, [min-max]), plain / tail / tied:")
    for r in cases:
        parts = []
        for level in LEVELS + DIAG_LEVELS:
            vals = [noisy(r, level, lambda v, f=f: v[f]["score0"]["rms"]) for f in ("plain", "tail", "tied")]
            parts.append(f"{level} " + " / ".join(f"{v.mean():.1f} [{v.min():.1f}-{v.max():.1f}]" for v in vals))
        log(f"     {r['label']:<30s} free {r['free']['plain']['score0']['rms']:.1f} / {r['free']['tail']['score0']['rms']:.1f} / "
            f"{r['free']['tied']['score0']['rms']:.1f};  " + ";  ".join(parts))
    log("   per-window apex error (rms meV, closest plane) and reduced chi^2 of the plain fit, noise-free and real seed 0:")
    for r in cases:
        for key in ("free", ("real", 0)):
            v = r["free"] if key == "free" else r["levels"][key]
            log(f"     {r['label']:<30s} {'free' if key == 'free' else 'real0':5s} " + "  ".join(
                f"{a:g}-{b:g}: {v['plain']['windows'][(a, b)]['score0']['rms']:6.1f} ({v['plain']['windows'][(a, b)]['red']:.3f}"
                f"{'' if v['plain']['windows'][(a, b)]['accept'] else ' x'})" for a, b in BAND_WINDOWS))

    log("\nQ4. Diagnostics: rate of firing over seeds (fired/seeds) per noise level; noise-free value of the statistic in brackets.")
    log(f"   (a)  window start: chi^2 on 5-7.5 A of the 3-7.5 fit above the best there; fires above DELTA_5 x max(1, chi2/dof) (= the plan window "
        f"dropped from the 'accepted' band)")
    log(f"   (a') Hausman z of the mean apex, 3-7.5 against 4-7.5 A; fires at |z| > {Z_WINDOW:g}")
    log(f"   (b)  chi^2 drop from adding the apex point (g free, 2-5 A) in 3-7.5 A; fires above {DCHI2_TAIL:g}.  (b') the same with g tied at "
        f"{G_TIED:g} A; fires above {DCHI2_TIED:g}")
    log(f"   (c)  lateral sharpness z of the plain fit's residual at 3.0-{LATERAL_TOP:g} A (high-pass {LATERAL_SIGMA_PX * 0.8:g} A); fires above {Z_LATERAL:g}")
    tests = (("a", lambda d: d["common"], lambda d: not d["common_accept"]),
             ("a'", lambda d: d["window_z"], lambda d: abs(d["window_z"]) > Z_WINDOW),
             ("b", lambda d: d["dchi2"], lambda d: d["dchi2"] > DCHI2_TAIL),
             ("b'", lambda d: d["dchi2_tied"], lambda d: d["dchi2_tied"] > DCHI2_TIED),
             ("c", lambda d: d["lateral_z"], lambda d: d["lateral_z"] > Z_LATERAL))
    log("   case                           " + "".join(f"| {name:<34s}" for name, _, _ in tests))
    log("                                  " + "".join(f"| {'free':>8s} " + " ".join(f"{lv:>7s}" for lv in LEVELS + DIAG_LEVELS) + "  " for _ in tests))
    for r in cases:
        row = f"   {r['label']:<30s} "
        for name, stat, fire in tests:
            row += f"| {stat(r['free']['diag']):8.1f} "
            for level in LEVELS + DIAG_LEVELS:
                vals = [fire(v["diag"]) for (lv, _), v in r["levels"].items() if lv == level]
                row += f"{sum(vals):>4d}/{len(vals):<2d} "
            row += " "
        log(row)
    log("   median of each statistic over seeds, per level (" + " / ".join(LEVELS + DIAG_LEVELS) + "):")
    for r in cases:
        log(f"     {r['label']:<30s} " + "; ".join(
            f"{name} " + "/".join(f"{np.median(noisy(r, lv, lambda v, s=stat: s(v['diag']))):.1f}" for lv in LEVELS + DIAG_LEVELS) for name, stat, _ in tests))
    log(f"   (a) / max(1, chi2/dof on 5-7.5 A) above A_PLANES = {A_PLANES:g} (the height-correlated threshold the null calibration, --part null, "
        "sets after this run; fired/seeds, " + " / ".join(LEVELS + DIAG_LEVELS) + "):")
    log("     " + "; ".join(f"{r['label']} " + " / ".join(
        f"{int(sum(v['diag']['common'] / max(1.0, v['plain']['windows'][COMMON]['red']) > A_PLANES for (lv, _), v in r['levels'].items() if lv == level))}"
        f"/{sum(1 for (lv, _) in r['levels'] if lv == level)}" for level in LEVELS + DIAG_LEVELS) for r in cases))

    log("\nQ5. The split with an explicit apex tail (U_tail = -C6 sum r^-6 from a point at z + g): C6 recovered, false C6, degeneracy")
    log(f"   true unit-weight C6 for the case = alpha x {c6['pyramid']['eff'] / 1e3:.1f} (pyramid placement) / {c6['sphere']['eff'] / 1e3:.1f} (sphere) eV A^6 "
        f"at g = {G_TIED:g}; atom mean of 2 eps rm^6 x alpha = {c6['pyramid']['mean'] / 1e3:.1f} x alpha")
    log("   case                           true C6 | free g: C6 (noise-free; real median [min-max]) g (free; real median) | tied g: C6 (free; real median [min-max]) | "
        "distinct optima within DELTA in 3-7.5 (free/real max) and their mean-apex spread (meV)")
    for r in cases:
        b = r["body"]
        tc = r["alpha"] * c6[b]["eff"]
        o, t = r["free"]["tail"], r["free"]["tied"]
        c6r, gr, c6t = (noisy(r, "real", fn) for fn in (lambda v: v["tail"]["p"][5], lambda v: v["tail"]["p"][6], lambda v: v["tied"]["p"][5]))
        nnear = noisy(r, "real", lambda v: v["tail"]["n_near"])
        spread = noisy(r, "real", lambda v: np.ptp(v["tail"]["near_mean0"]))
        log(f"   {r['label']:<30s} {tc / 1e3:7.1f} | {o['p'][5] / 1e3:7.1f}; {np.median(c6r) / 1e3:7.1f} [{c6r.min() / 1e3:.1f}-{c6r.max() / 1e3:.1f}]  "
            f"g {o['p'][6]:.2f}; {np.median(gr):.2f} | {t['p'][5] / 1e3:7.1f}; {np.median(c6t) / 1e3:7.1f} [{c6t.min() / 1e3:.1f}-{c6t.max() / 1e3:.1f}] | "
            f"{o['n_near']}/{int(nnear.max())}  {np.ptp(o['near_mean0']):.1f}/{spread.max():.1f}")
    log("   the tied fit's profile over the apex height g (noise-free, chi^2 at 0.04 Hz; multiply by about 3 for the real noise): chi^2 above the "
        "profile's minimum / C6 (eV A^6) / apex error rms (meV)")
    log("   case                           " + "".join(f"| g {g:<17g}" for g in G_PROFILE))
    for r in cases:
        pr = r["free"]["profile"]
        m = min(q["chi2"] for q in pr)
        log(f"   {r['label']:<30s} " + "".join(f"| {q['chi2'] - m:5.1f} {q['c6'] / 1e3:5.1f} {q['rms']:5.1f} " for q in pr))
    log("   plain against tail, main window, closest plane (rms meV): noise-free and real-noise mean; band 'accepted S' coverage real-noise mean "
        "(lowest seed); better = tail lower error and coverage not lower")
    for r in cases:
        ep, et = r["free"]["plain"]["score0"]["rms"], r["free"]["tail"]["score0"]["rms"]
        rp, rt = (noisy(r, "real", lambda v, f=f: v[f]["score0"]["rms"]).mean() for f in ("plain", "tail"))
        cp, ct = (noisy(r, "real", lambda v, f=f: v[f]["band"]["accepted"]["a0"]["S"]["coverage"]) for f in ("plain", "tail"))
        verdict = "tail better" if (et < ep - 0.2 and rt < rp - 0.2 and ct.mean() >= cp.mean() - 0.02) else (
            "about equal" if abs(et - ep) <= 0.2 and abs(rt - rp) <= 0.5 else "tail worse" if (et > ep + 0.2 or rt > rp + 0.5) else "mixed")
        log(f"     {r['label']:<30s} free {ep:6.2f} -> {et:6.2f};  real {rp:6.2f} -> {rt:6.2f};  coverage {cp.mean():4.0%} ({cp.min():4.0%}) -> "
            f"{ct.mean():4.0%} ({ct.min():4.0%})   {verdict}")
    if q1res is not None:
        pyr1 = [r for r in cases if r["body"] == "pyramid" and r["alpha"] == 1.0 and r["scale"] == 1.0][0]
        log(f"\n   fast fit against check_twin.plan_split on twin_pyramid_tail (noise-free): apex error {pyr1['free']['plain']['score0']['rms']:.3f} / "
            f"{q1res['rms']:.3f} meV rms, {pyr1['free']['plain']['score0']['max']:.3f} / {q1res['max']:.3f} max; chi^2 {pyr1['free']['plain']['chi2']:.1f} / "
            f"{q1res['chi2']:.1f}; C {c_form(pyr1['free']['plain']['p'])[0]:.0f} / {q1res['p'][0]:.0f}")


def figure(results, path, log):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    colors = {"pyramid": "#257de0", "sphere": "#f47230"}      # two categorical colours
    ink, ink2, grid = "#191919", "#666666", "#e6e6e6"
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2), constrained_layout=True)
    err = (("plain", "-", "o", "plain split"), ("tail", "--", "s", "split + apex tail term, g free"), ("tied", "-.", "^", f"split + tail term, g tied at {G_TIED:g} A"))
    bands = (("plain", "-", "o", "plain split, 'accepted S' band", lambda v: v["plain"]["band"]["accepted"]["a0"]["S"]),
             ("tail", "--", "s", "split + tail term (g free), 'accepted S' band", lambda v: v["tail"]["band"]["accepted"]["a0"]["S"]),
             ("bracket", ":", "D", "'bracket' band (plain split + fixed tails up to the twins' own, in-sample)", lambda v: v["bracket"]["band"]["a0"]))
    panels = ((axes[0], "rms apex error at the closest plane (meV)", [(f, ls, mk, lab, lambda v, f=f: v[f]["score0"]["rms"]) for f, ls, mk, lab in err]),
              (axes[1], "share of molecule pixels whose true apex is inside the band", [(f, ls, mk, lab, lambda v, fn=fn: fn(v)["coverage"]) for f, ls, mk, lab, fn in bands]),
              (axes[2], "band width (median over the molecule, meV; log scale)", [(f, ls, mk, lab, lambda v, fn=fn: fn(v)["width"]) for f, ls, mk, lab, fn in bands]))
    for ax, title, series in panels:
        for body in ("pyramid", "sphere"):
            rs = sorted([r for r in results if r["body"] == body and r["scale"] == 1.0], key=lambda r: r["alpha"])
            ms = [r for r in results if r["body"] == body and r["scale"] != 1.0]
            a = np.array([r["alpha"] for r in rs])
            for _, ls, mk, _, fn in series:
                real = [noisy(r, "real", fn) for r in rs]
                mean = np.array([v.mean() for v in real])
                ax.plot(a, mean, ls=ls, color=colors[body], lw=2, marker=mk, ms=7, mec="white", mew=1.2)
                ax.fill_between(a, [v.min() for v in real], [v.max() for v in real], color=colors[body], alpha=0.10, lw=0)
                for m in ms:
                    ax.plot([m["alpha"] + 0.03], [noisy(m, "real", fn).mean()], marker=mk, ms=9, mfc="white", mec=colors[body], mew=1.8, ls="none")
        ax.set_title(title, color=ink, fontsize=10.5, loc="left")
        ax.set_xlabel("tail fraction alpha (0: apex switched off by 3.2 A; 1: plain Lennard-Jones, UFF x2)", color=ink2, fontsize=9)
        ax.grid(True, color=grid, lw=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(ink2)
        ax.tick_params(colors=ink2, labelsize=9)
    axes[0].set_ylim(bottom=0.0)
    axes[1].axhline(0.95, color=ink2, lw=1, ls="--")
    axes[1].text(1.0, 0.93, "95%", color=ink2, fontsize=9, va="top", ha="right")
    axes[1].set_ylim(-0.02, 1.05)
    axes[2].set_yscale("log")
    h = [Line2D([], [], color=colors["pyramid"], lw=6), Line2D([], [], color=colors["sphere"], lw=6)]
    lab = ["pyramid body (Gate 3 target)", "sphere body (exactly the fit form)"]
    for _, ls, mk, l1 in err:
        h.append(Line2D([], [], color=ink2, ls=ls, marker=mk, lw=2))
        lab.append(f"left: {l1}")
    for _, ls, mk, l1, _ in bands:
        h.append(Line2D([], [], color=ink2, ls=ls, marker=mk, lw=2))
        lab.append(f"middle, right: {l1}")
    h.append(Line2D([], [], color=ink2, marker="o", mfc="white", ls="none", ms=8))
    lab.append("open marker: matched case (alpha 0.5, body weakened to alpha 0's contrast)")
    fig.legend(h, lab, loc="outside lower center", ncol=3, frameon=False, fontsize=8.5, labelcolor=ink)
    fig.suptitle(f"The plan's split against an apex r$^{{-6}}$ tail: twins with the real file's pixel noise, mean of {len(SEEDS)} seeds "
                 "(shade: lowest to highest seed)", color=ink, fontsize=11, x=0.01, ha="left")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)
    log(f"\nfigure: {path}")


FINDINGS = """FINDINGS (twins; seeds fixed, so the numbers above are reproducible. "Null" numbers are from --part null: the tail-free twins
on 20 (pyramid) and 40 (sphere) seeds per noise level, seeds 0-4 being this run's own draws. The real volume is in REAL_FINDINGS;
where the two differ, REAL_FINDINGS' MEANING FOR PIECE 9 supersedes the recommendation below.)

Q1  twin_pyramid_tail loads: TipVoxel's validation, FastSimulator (bounds identical to the real file's), Instrument (0.025 Hz rms).
    Its tail outweighs the tip body only at the bottom of the window (0.340 against 0.302 Hz at 2.97 A; 0.146 against 0.182 at 3.94 A;
    0.064 against 0.109 at 5 A), yet the plan's split, exactly as check_twin.plan_split, noise-free, misses the apex by 49.65 meV rms
    (88.68 max, mean bias +41.65: too shallow). Recovered apex -8.1 meV at its deepest (median +7.6) against the true -85.6 (median
    -33.6). The sphere shrinks and moves in (C 10102 meV A^3, R 4.21 A, h0 3.66 A, offset +0.25/+0.20 A; without the tail 9247, 14.83,
    6.68) and fits BETTER than without the tail (chi^2 1229 against 1267): on this body goodness of fit cannot see the failure. (On the
    sphere body it can: chi^2 25 at alpha 0.5 and 73 at alpha 1 against 0, noise-free at 0.04 Hz.)

Q2  The plain split's error grows linearly with the tail fraction, the same on both bodies: 4.9 / 11.3 / 23.4 / 36.2 / 49.7 meV rms
    (pyramid) and 0.0 / 11.2 / 23.3 / 37.2 / 51.9 (sphere, exactly the fit form) at alpha 0 / 0.25 / 0.5 / 0.75 / 1; always too
    shallow (bias +9 to +44 meV). Matched contrast (body x0.62 and x0.57 at alpha 0.5) is worse, 27.4 and 27.8.
    Where a real CO sits on this scale: alpha = 1 is UFF x2 for the O alone (25.1 eV A^6 per atom, mean over the molecule). The free-
    atom (Tkatchenko-Scheffler) O gives 12.7, alpha 0.52 in window signal, but a CO tip also has its carbon, the stronger partner
    (22.7), 1.15 A behind the O: O + C is alpha 0.86, the CO molecule's own C6 at the bond centre 0.72 (REAL_FINDINGS R5, measured on
    the real placement). So a CO's own tail is about alpha 0.7-0.9, more with metal behind it, where the plain split is about 35-45
    meV rms too shallow (36-37 at alpha 0.75, 50-52 at 1). The true force minimum lies 0-0.55 A above the closest plane (48-63% of
    molecule pixels above it; on the real volume 0.72 A at the median, 73% above); scored there the errors are 7-25% smaller, same
    pattern.

Q3  The plan's band read literally ('plan': every window, 2 A starts included) is useless where the plan's premise holds: at alpha
    0-0.25 every fit whose window starts at 2 A collapses (h0 on its 0.5 A bound) and misses the apex by 300-370 meV, because the apex
    is still strong at 2-3 A, and the band is 200-270 meV wide (E; S 260-340). With a strong tail the 2 A start no longer collapses
    (79-87 meV rms at alpha 0.5, 52-56 at alpha 1, about the main window's 50-52) and 'plan' S narrows to 43-99 meV, but it no longer
    covers the truth (13-55% of the pyramid's pixels at alpha 0.5-1 under real noise; 16-87% on the sphere).
    The 'accepted' band drops fits that disagree on 5-7.5 A (for the plain split the 2 and 2.5 A starts were never accepted under
    real noise).
    Without a tail its S form, under the real pixel noise, covers on average 87% of the pyramid's molecule pixels in this run (69% in
    the worst of 5 seeds; median width 23 meV), 95% (86%) at 0.04 Hz. Null, 20 seeds: 89.7% on average (lowest 68.9%; 1 of 20 seeds
    at or above 95%, none with every pixel covered); under 'planes' noise 89.2% (lowest 63.1%; 1 of 20). The misses lie mostly on
    the rim (pixels above -40 meV of molecule-specific energy are 28% of the molecule but hold a median 71-78% of the misses; the core
    is 94-95% covered) and only a few meV outside: widening the band by 0.9 meV (median seed; at most 5.9, 7.7 under 'planes') covers
    95% of the pixels, by 8.1 (9.4) every pixel; the same at the force minimum (5.8-7.6 and 8.1-9.4). The S band's nominal per-pixel
    coverage is about 99.9% (+-sqrt(11.07) sd): the shortfall is the pyramid's shape error (4.9 meV rms, 9.4 max), which every window
    shares, so neither window variation nor the noise covers it. With a tail the band fails outright: 54 / 24 / 12% at alpha 0.5 /
    0.75 / 1 (pyramid), 87 / 41 / 16% (sphere).
    Gate 3 (plan: "the true apex term lies inside the band", piece 9 scored to the force minimum; no pixel share is stated, so read
    literally every pixel) is NOT met at the real noise level, even without a tail: the 'accepted' S band covered every pixel in no
    seed of 40 and 95% in 2 of 40; the 'bracket' (below) in 6 and 22 of 40. A model-error floor of about 8-10 meV added to the band
    would pass this twin, but it could only be calibrated on this same twin (the sphere twin has no shape error), so it would not be
    a validation. A second family of tip bodies was not tried.
    The 'bracket' band (the accepted S band joined with fits after subtracting a fixed tail of 0.5 or 1 x C6_MAX at g 2.8-3.8 A,
    each kept unless the data exclude it) covers 91% (worst seed 69%) at alpha 0 in this run, 93.1% (68.9%) and 94.0% (63.1%) on 20
    null seeds ('real', 'planes'; 11 of 20 at or above 95%, 1 and 5 of 20 every pixel), 94-100% (69-99%) for the pyramid's tails and
    the matched case, 100% for sphere alpha <= 0.5 and 84-85% (27-71%) at 0.75-1, at median widths of 28-112 meV. Its tail coverage
    is in-sample: C6_MAX is the twins' own generating tail (UFF x2, 25.1 eV A^6) and 3.3 A, in its height grid, is the twins' apex
    height, so the grid holds the truth (noise-free, the matching grid point is within 0.6-4.9 meV rms of the true apex). It is not
    validated for a tail off its grid: on the real data the r^-6 source is about twice C6_MAX and the bracket is 246 meV wide.

Q4  (b), the chi^2 drop from adding the free-g tail term in 3-7.5 A, threshold 11.8: no false positive at alpha 0. This run's 30
    tries were 15 independent draws (one draw per level and seed serves both bodies), and on the pyramid (b) was exactly 0 in all
    (C6 stayed 0), so they bound the rate only below 18-26% (one-sided 95%). Null, 80 sphere draws (their seeds 0-4 are this run's):
    0/40 under 'real' (largest 3.6), 0/40 under 'planes' (largest 11.1, 90th percentile 7.3: little margin); with this run's five at
    0.04 Hz, 0 of 85 independent draws, below 3.5%. (b') at 9: 0/40 and 1/40 (largest 9.2).
    Power: it detects the sphere's tail at alpha 0.25 in 4/5 seeds (real noise) and at >= 0.5 in 5/5, but on the pyramid only at
    alpha >= 0.75 (0/5 at 0.25 and 0.5, 0/5 for the matched case): a body that is not a sphere hides a moderate tail.
    (a), the window-start test (chi^2 on 5-7.5 A of the 3-7.5 fit above the best there), threshold DELTA_5 x max(1, chi2/dof): under
    white real noise 2/60 null false positives (pyramid 1/20, sphere 1/40; largest 11.9) and 5/5 detections at alpha >= 0.5 on both
    bodies, 4/5 on the matched pyramid where (b) is blind; under the real file's height-correlated noise ('planes') it fires on 8/20
    and 17/40 tail-free null draws: thresholds from white noise do not hold. On the 60 pooled 'planes' null draws (a) / max(1,
    chi2/dof on 5-7.5 A) reaches 19.8 at the 95th percentile and 22.1 at most; A_PLANES = 22 (1 of 60 above) is the threshold used on
    the real data. Its power under 'planes' noise: 4/5, 5/5, 5/5 at pyramid alpha 0.5, 0.75, 1 (2/5 matched), 2/5, 4/5, 4/5 on the
    sphere; 0/10 tail-free. (This run's text proposed "about 20 from 5 seeds": 3 of 40 null sphere draws exceed 20.)
    (a') the Hausman z fired on 1 of 150 tail draws (sphere alpha 0.25, 'planes') and on 2 of 10 tail-free 'planes' draws, and (c)
    the lateral test fires 5/5 on the pyramid without any tail and on every case under 'planes': both are useless.

Q5  The tail term does not separate from the sphere. With g free it ends on a bound in every case with a tail (5 A on the pyramid,
    2 A on the sphere) and C6 is wrong: 0 / 17 / 70 / 125 eV A^6 on the pyramid at alpha 0.25-1 against 6.7 / 13.4 / 20.2 / 26.9, and
    0.8-3.0 on the sphere. The chi^2 profile over g changes by only 1-18 (noise-free at 0.04 Hz; about 3 times that at the real
    noise) while the apex error swings between 4 and 30 meV, and its minimum is at the wrong height: the unit-weight point cannot copy
    the per-element C6 (O-H 9.4 to O-C 33.9 eV A^6) and the r^-12 part, and on the pyramid the 'tail' soaks up the body's misfit.
    Errors: it roughly halves the error on most tail cases (noise-free pyramid 16.4 / 7.6 / 7.4 against 23.4 / 36.2 / 49.7 at alpha
    0.5 / 0.75 / 1; sphere 5.3-24.9 against 11.2-51.9), does nothing at pyramid alpha 0.25 and on the matched pyramid (C6 stays 0;
    11.3 and 27.4 meV), and without a tail adds noise on the sphere (0.52 -> 1.18 meV rms, a false C6 of 8.7 eV A^6 in one of five
    seeds; none on the pyramid). Its own model error on the tail cases is 5-27 meV rms (noise-free or under real noise, e.g. pyramid
    alpha 0.5 17.5 [12.4-23.5], sphere alpha 1 26.0 [23.8-28.3]), up to 46 meV at single pixels. Two distinct optima within the 95%
    region at pyramid alpha 0.75 and 1, their mean apex 20-35 meV apart. Tied at the true 3.3 A it recovers 0.80 of C6 on the sphere
    and the best errors there (1.7-7.8 meV), but on the pyramid only 0-0.44 of C6 and 22-25 meV. Its bands cover 99-100% because they
    are 57-650 meV wide. It trades one failure for another; it is not the fix.

RECOMMENDATION FOR PIECE 9 (from the twins, amended after the real data; REAL_FINDINGS' MEANING FOR PIECE 9 is the operative one)
  Fit:        the plain split (sphere, unit weights, free offset, 3-7.5 A) is the hypothesis "the apex is gone by 3 A", which no real
              CO satisfies: a CO's own dispersion tail is about alpha 0.7-0.9 (Q2), where the split is about 35-45 meV rms too shallow.
              Use it only as the shallow end of a range, never as the central estimate; on the real data it leaves no attraction
              (REAL_FINDINGS R1). The tail term is no validated fix (Q5: 5-27 meV rms model error, C6 wrong by up to 4.6 times),
              and chi^2 cannot say how much of an on-axis r^-6 source is apex (REAL_FINDINGS R5a): report labelled hypotheses.
  Band:       none of the bands here is validated. 'accepted' S and 'bracket' miss Gate 3 on the tail-free pyramid by a few meV on
              the rim (Q3); the bracket's tail coverage is in-sample; on the real data both are 246 meV wide. Say plainly that Gate 3
              is not met; a model-error floor (about 8-10 meV) would need an independent twin to calibrate it.
  Diagnostic: report (b), the chi^2 drop of the free-g tail term in 3-7.5 A, threshold 11.8 (no false positive in 85 independent
              tail-free draws; blind to a moderate tail on a body that is not a sphere; on the real data its size depends on the
              point's element weights, so it says that a tail-like term is there, not how strong), and (a) / max(1, chi2/dof on
              5-7.5 A) against A_PLANES = 22, calibrated on height-correlated noise (60 draws, 1 above).

NOT DONE / LIMITS
  - No twin.py change: alpha enters linearly ((1 - alpha) switched + alpha plain apex, exact by linearity), so check_twin.py was not
    re-run (twin.py untouched since 11:19).
  - No second body family (two spheres, element weights) for the shape error; the bracket's fixed tails are on a coarse grid
    (2 strengths x 3 heights) with C6_MAX from UFF x2 (25.1 eV A^6), below the twins' effective 26.9 at alpha 1.
  - Noise: both noise models are laterally white. The real file's misfit is laterally correlated (lag-1 at 0.8 A about +0.1, more
    along y) and its noise is 1.2-1.3 times pixel_noise_hz above 6 A (REAL_FINDINGS R4). The band ran under 'planes' noise only in
    the null calibration (pyramid, alpha 0). Piece 9 will fit lateral-model columns (piece 7) with laterally correlated errors and a
    molecule-specific energy with its own error; this study adds noise to the fit's columns only and takes that energy as exact, so
    its rates, sds and coverages are optimistic for piece 9.
  - The noisy realizations start from the noise-free (truth) optima as well as check_twin's start, which flatters their local-minimum
    behaviour (on the real data 80 tail-term starts found no other optimum: a reviewer's separate check).
  - Run B's rates rest on 5 seeds per level; the null calibration adds 20 and 40 at alpha 0 only. The twins' true placement is used;
    placement error (0.42 A plane-to-plane drift on the real data) is not included.
  - The tail term has unit weights and g in 2-5 A as asked; on the real data its chi^2 drop depends on the weights (REAL_FINDINGS
    R5d)."""


GROUPS = (("pyramid", (0, 3, 5)), ("pyramid", (1, 2, 4)), ("sphere", (0, 3, 5)), ("sphere", (1, 2, 4)))   # case indices:
# 0-4 = ALPHAS, 5 = the matched case; four groups of similar cost, one worker process each


def run_group(kind, indices, log):
    """The cases `indices` of one body, in this process. Returns (results, c6 numbers of the body)."""
    t0 = time.time()
    body = load_body(kind)
    per, mean = true_c6(body.spec)
    fitter = Fitter(body, c6_max=mean)
    eff, eff_resid = effective_c6(body, fitter)
    s = body.matched_scale(MATCHED_ALPHA)
    log(f"   {kind} body loaded in {body.load_seconds:.0f} s; matched case: body x {s:.4f} at alpha {MATCHED_ALPHA:g}")
    cases = [body.case(al) for al in ALPHAS] + [body.case(MATCHED_ALPHA, s)]
    results = []
    for i in indices:
        r = run_case(fitter, cases[i], LEVELS, DIAG_LEVELS, SEEDS, log)
        r["index"] = i
        results.append(r)
    sig = _PLANES["op"][0] if "op" in _PLANES else None
    log(f"   {kind} cases {list(indices)}: {time.time() - t0:.0f} s; peak memory of this process {peak_mb()[0]:.0f} MB")
    return results, dict(per=per, mean=mean, eff=eff, eff_resid=eff_resid, matched_scale=s, plane_sigma=sig)


# --- the null calibration (--part null) --------------------------------------------------------------------------------
# Run B's Q3/Q4 rest on 5 seeds per noise level, and one draw per (level, seed) serves both bodies, so its "30 tries" are 15
# independent draws. This part repeats the tail-free (alpha = 0) cases on more seeds, with the same machinery, starts and
# rng keys (seeds 0-4 are run B's own draws): the pyramid's plain-form bands ('accepted' S and 'bracket') and (a) under
# 'real' and 'planes' noise (the band was never run under 'planes' in run B), and the sphere's (a), (b) and (b'). The
# pyramid's (b) and (b') are not repeated: in run B they were exactly 0 in all 15 draws (C6 stayed 0). Nothing else of
# the twin flow runs; its numbers are not changed.
NULL_SEEDS = {"pyramid": 20, "sphere": 40}
NULL_DIAG_WINDOWS = (MAIN, (4.0, 7.5), COMMON)
CORE_MEV = -40.0                        # the molecule's core: true molecule-specific energy at the closest plane below this
A_PLANES = 22.0                         # (a) / max(1, chi2/dof on 5-7.5 A) above this fires under 'planes' noise: from --part null, 60 pooled
                                        # tail-free draws (95th percentile 19.8, 99th 21.7, largest 22.1; 1 of 60 above)


def null_realization(fitter, data, sigma, warm=None, windows=BAND_WINDOWS, bracket=False, tail=False):
    """Fitter.realization's fits, restricted to what the null calibration needs: the plain form in `windows` (same starts),
    each tested on 5-7.5 A (Fit.common, Fit.accept); with `bracket` the fixed-tail fits; with `tail` the free-g and tied
    tail fits in the main window (same starts as Fitter.realization)."""
    fits, probs = {}, {}
    for w in windows:
        prob = probs[w] = fitter.problem(data, sigma, w)
        starts = [np.array(s, float) for s in (SPHERE_STARTS if not warm else SPHERE_STARTS[1:])] + ([f.p for f in warm[("plain", w)]] if warm else [])
        fits[("plain", w)] = distinct([run_fit(prob, s, i) for i, s in enumerate(starts)])
    pc = probs[COMMON]
    allf = [f for w in windows for f in fits[("plain", w)]]
    c2 = {id(f): pc.chi2(f.p) for f in allf}
    best = min(c2.values())
    thr = DELTA[5] * max(1.0, best / pc.dof(5))
    for f in allf:
        f.common, f.accept = c2[id(f)] - best, c2[id(f)] - best <= thr
    pm = fits[("plain", MAIN)][0]
    if bracket:
        for frac in C6_FRACTIONS:
            for g in G_BRACKET:
                pf = fitter.problem(data, sigma, MAIN, g_fixed=g, c6_fixed=frac * fitter.c6_max)
                starts = [f.p for f in warm[("fixed", frac, g)]] if warm else [pm.p, np.array(SPHERE_STARTS[1], float)]
                fits[("fixed", frac, g)] = distinct([run_fit(pf, s, i) for i, s in enumerate(starts)])
    if tail:
        prob = probs[MAIN]
        ts = ([np.r_[pm.p, 0.0, 3.5]] + [f.p for f in warm[("tail", MAIN)]]) if warm else tail_starts(pm.p)
        tl = [run_fit(prob, s, i) for i, s in enumerate(ts)]
        if min(f.chi2 for f in tl) > pm.chi2 + 1e-6:
            tl.append(run_fit(prob, np.r_[pm.p, 0.0, 3.5], len(tl), linear_init=False))
        fits[("tail", MAIN)] = distinct(tl)
        pt = fitter.problem(data, sigma, MAIN, g_fixed=G_TIED)
        st = tail_starts(pm.p, G_TIED) + ([f.p for f in warm[("tied", MAIN)]] if warm else [])
        fits[("tied", MAIN)] = distinct([run_fit(pt, s, i) for i, s in enumerate(st)])
    return fits, best / pc.dof(5)


def null_band_stats(lo, hi, truth, mol):
    """Coverage of the truth by the band, over the molecule and over its core (molecule-specific energy below CORE_MEV);
    the share of the misses on the rim; how far the misses lie outside: the extra half-width (meV) the band would need to
    cover 95% and 100% of the pixels."""
    inside = (truth >= lo) & (truth <= hi)
    excess = np.maximum(np.maximum(lo - truth, truth - hi), 0.0)
    core = mol < CORE_MEV
    miss = ~inside
    return dict(cov=float(inside.mean()), width=float(np.median(hi - lo)), cov_core=float(inside[core].mean()),
                miss_rim=float((miss & ~core).sum() / max(int(miss.sum()), 1)), rim=float((~core).mean()),
                d95=float(np.percentile(excess, 95)), d100=float(excess.max()))


def binom_upper(k, n, conf=0.95):
    """One-sided upper confidence limit (Clopper-Pearson) of a rate seen k times in n independent draws."""
    from scipy.stats import beta
    return 1.0 if k >= n else float(beta.ppf(conf, k + 1, n - k))


def null_part(log, seeds=None, save=None):
    t_start = time.time()
    seeds = dict(NULL_SEEDS, **(seeds or {}))
    log(f"NULL. The tail-free twins (alpha = 0) on more seeds: pyramid {seeds['pyramid']} seeds (plain-form bands and (a)), sphere "
        f"{seeds['sphere']} seeds ((a), (b), (b')), each under 'real' and 'planes' noise; seeds 0-4 are run B's own draws")
    out = {}
    for kind in ("pyramid", "sphere"):
        t0 = time.time()
        body = load_body(kind)
        fitter = Fitter(body, c6_max=true_c6(body.spec)[1])
        case = body.case(0.0)
        scorer = Scorer(case)
        lat = body.lat
        pyr = kind == "pyramid"
        windows = BAND_WINDOWS if pyr else NULL_DIAG_WINDOWS
        free, _ = null_realization(fitter, case.data, noise_sigma(None, lat), windows=windows, bracket=pyr, tail=not pyr)
        log(f"\n   {kind} a=0: loaded and fitted noise-free in {time.time() - t0:.0f} s; molecule pixels {case.over.sum()}, core (true "
            f"molecule-specific energy below {CORE_MEV:g} meV) {np.mean(scorer.mol0 < CORE_MEV):.0%} of them")
        rows = []
        for level in ("real", "planes"):
            sig = noise_sigma(level, lat)
            for seed in range(seeds[kind]):
                data = case.data + noise_draw(level, seed, case.data.shape[0], sig, lat)
                fits, red_c = null_realization(fitter, data, sig, warm=free, windows=windows, bracket=pyr, tail=not pyr)
                pm = fits[("plain", MAIN)][0]
                pc = fitter.problem(data, sig, COMMON)
                c3 = {w: pc.chi2(fits[("plain", w)][0].p) for w in NULL_DIAG_WINDOWS}
                r = dict(level=level, seed=seed, red=pm.red, red_c=red_c, a=pm.common, a_thr=DELTA[5] * max(1.0, red_c),
                         a3=c3[MAIN] - min(c3.values()))
                if pyr:
                    b, _, used = band(scorer, fits, "plain", "accepted")
                    thr = max(DELTA[5] * max(1.0, pm.red), pm.chi2 - pm.dof)
                    lohi = {h: list(b[h]["S"]) for h in ("a0", "af")}
                    kept = 0
                    for frac in C6_FRACTIONS:
                        for g in G_BRACKET:
                            f = fits[("fixed", frac, g)][0]
                            if f.chi2 - pm.chi2 <= thr:
                                kept += 1
                                e = scorer.estimate(f, max(1.0, f.red))
                                for h, sk in (("a0", "s0"), ("af", "sf")):
                                    lohi[h][0] = np.minimum(lohi[h][0], e[h] - math.sqrt(DELTA[5]) * e[sk])
                                    lohi[h][1] = np.maximum(lohi[h][1], e[h] + math.sqrt(DELTA[5]) * e[sk])
                    for h, truth, mol in (("a0", scorer.apex0, scorer.mol0), ("af", scorer.apexf, scorer.molf)):
                        r[f"acc_{h}"] = null_band_stats(*b[h]["S"], truth, mol)
                        r[f"br_{h}"] = null_band_stats(*lohi[h], truth, mol)
                    r["used"], r["kept"] = used, kept
                    log(f"   {level:6s} {seed:2d}: 'accepted' S covers {r['acc_a0']['cov']:4.0%} (core {r['acc_a0']['cov_core']:4.0%}; {r['acc_a0']['miss_rim']:4.0%} of the "
                        f"misses on the rim; extra half-width for 95% / 100% {r['acc_a0']['d95']:4.1f} / {r['acc_a0']['d100']:4.1f} meV; width {r['acc_a0']['width']:5.1f}); "
                        f"at the force minimum {r['acc_af']['cov']:4.0%} | 'bracket' {r['br_a0']['cov']:4.0%} (force min {r['br_af']['cov']:4.0%}), width "
                        f"{r['br_a0']['width']:5.1f}, {kept} fixed tails kept | windows {','.join(f'{a:g}' for a, _ in used)} | (a) {r['a']:5.1f} "
                        f"(threshold {r['a_thr']:.1f}; 3 windows {r['a3']:5.1f}) | chi2/dof {pm.red:.3f}")
                else:
                    tl, td = fits[("tail", MAIN)][0], fits[("tied", MAIN)][0]
                    r.update(b=pm.chi2 - tl.chi2, bt=pm.chi2 - td.chi2, c6=float(tl.p[5]), g=float(tl.p[6]))
                    log(f"   {level:6s} {seed:2d}: (b) {r['b']:6.2f}  (b') {r['bt']:6.2f}  (a) {r['a']:6.2f} (threshold {r['a_thr']:.1f})  C6 {r['c6'] / 1e3:5.1f} "
                        f"g {r['g']:.2f}  chi2/dof {pm.red:.3f}")
                rows.append(r)
        out[kind] = rows
        del body, fitter, case, scorer, free
        log(f"   ({kind}: {time.time() - t0:.0f} s; peak memory so far {peak_mb()[0]:.0f} MB)")

    log("\n   SUMMARY (rates over independent draws; 'upper' = one-sided 95% Clopper-Pearson limit)")
    for level in ("real", "planes"):
        rr = [r for r in out["pyramid"] if r["level"] == level]
        n = len(rr)
        for name, key in (("'accepted' S", "acc"), ("'bracket'", "br")):
            cov = np.array([r[f"{key}_a0"]["cov"] for r in rr])
            covf = np.array([r[f"{key}_af"]["cov"] for r in rr])
            d95 = np.array([r[f"{key}_a0"]["d95"] for r in rr])
            d100 = np.array([r[f"{key}_a0"]["d100"] for r in rr])
            d95f = np.array([r[f"{key}_af"]["d95"] for r in rr])
            d100f = np.array([r[f"{key}_af"]["d100"] for r in rr])
            core = np.array([r[f"{key}_a0"]["cov_core"] for r in rr])
            rim = np.array([r[f"{key}_a0"]["miss_rim"] for r in rr])
            log(f"   pyramid a=0, {level}, {n} seeds, {name}: coverage at the closest plane mean {cov.mean():.1%}, median {np.median(cov):.1%}, lowest "
                f"{cov.min():.1%} (seeds 0-4: mean {cov[:5].mean():.1%}); seeds at or above 95%: {int(np.sum(cov >= 0.95))}/{n}; every pixel covered: "
                f"{int(np.sum(cov >= 1.0))}/{n}; core {core.mean():.1%}; misses on the rim {np.median(rim):.0%} (median; the rim is "
                f"{rr[0][f'{key}_a0']['rim']:.0%} of the pixels); extra half-width for 95% median {np.median(d95):.1f}, largest {d95.max():.1f} meV, "
                f"for 100% median {np.median(d100):.1f}, largest {d100.max():.1f} meV; at the force minimum coverage mean {covf.mean():.1%}, lowest "
                f"{covf.min():.1%}, extra half-width for 95% / 100% largest {d95f.max():.1f} / {d100f.max():.1f} meV; width median "
                f"{np.median([r[f'{key}_a0']['width'] for r in rr]):.1f} meV")
    log("   (a) on the tail-free twins (chi^2 on 5-7.5 A of the 3-7.5 fit above the best there; pyramid: the six band windows, sphere: "
        "3-7.5, 4-7.5, 5-7.5), and (a) / max(1, chi2/dof on 5-7.5):")
    pooled = {}
    for level in ("real", "planes"):
        for kind in ("pyramid", "sphere"):
            rr = [r for r in out[kind] if r["level"] == level]
            a = np.array([r["a"] for r in rr])
            an = np.array([r["a"] / max(1.0, r["red_c"]) for r in rr])
            fires = int(sum(r["a"] > r["a_thr"] for r in rr))
            pooled.setdefault(level, []).extend(an.tolist())
            log(f"      {kind:8s} {level:6s} {len(rr):2d} seeds: median {np.median(a):5.1f}, 95th percentile {np.percentile(a, 95):5.1f}, largest {a.max():5.1f}; "
                f"above DELTA_5 x max(1, chi2/dof) {fires}/{len(rr)} (upper {binom_upper(fires, len(rr)):.0%}); above 20: {int(np.sum(a > 20))}/{len(rr)}")
    for level, v in pooled.items():
        v = np.array(v)
        log(f"      pooled {level}: {len(v)} draws (pyramid and sphere draws share seeds: correlated, not independent); (a) / max(1, chi2/dof) "
            f"95th percentile {np.percentile(v, 95):.1f}, 99th {np.percentile(v, 99):.1f}, largest {v.max():.1f}")
    log("   (b), (b') on the sphere a=0 (no tail):")
    for level in ("real", "planes"):
        rr = [r for r in out["sphere"] if r["level"] == level]
        b, bt = np.array([r["b"] for r in rr]), np.array([r["bt"] for r in rr])
        kb, kt = int(np.sum(b > DCHI2_TAIL)), int(np.sum(bt > DCHI2_TIED))
        log(f"      {level:6s} {len(rr)} seeds: (b) median {np.median(b):.2f}, 90th percentile {np.percentile(b, 90):.2f}, largest {b.max():.2f}, above "
            f"{DCHI2_TAIL:g}: {kb}/{len(rr)} (upper {binom_upper(kb, len(rr)):.0%}); (b') median {np.median(bt):.2f}, largest {bt.max():.2f}, above "
            f"{DCHI2_TIED:g}: {kt}/{len(rr)} (upper {binom_upper(kt, len(rr)):.0%}); false C6 above 5 eV A^6 in "
            f"{int(np.sum(np.array([r['c6'] for r in rr]) > 5e3))}/{len(rr)}")
    kb = sum(int(r["b"] > DCHI2_TAIL) for r in out["sphere"])
    log(f"      both levels: (b) fired {kb}/{len(out['sphere'])} (upper {binom_upper(kb, len(out['sphere'])):.0%}); run B alone: 0/10 independent sphere "
        f"draws (upper {binom_upper(0, 10):.0%}), 0/15 counting the pyramid's (upper {binom_upper(0, 15):.0%})")
    if save:
        with open(save, "wb") as f:
            pickle.dump(out, f)
    m = peak_mb()
    log(f"\nwall {time.time() - t_start:.0f} s; peak memory {m[0]:.0f} MB")


# --- the real volume (--part real) ------------------------------------------------------------------------------------
# The twins' methods applied to the real file, unchanged: the same fit (Fitter.realization: every window, plain / tail /
# tied forms, the fixed-tail bracket fits, the g profile), the same bands (band(), summarize()'s 'bracket') and the same
# diagnostics (summarize()'s diag), read against the thresholds the twins calibrated. Only the inputs differ:
#   data   reference.npz df_raw (the stored volume at the lattice heights, unsmoothed, as the twins' noisy columns were) minus
#          its substrate_df, every FIT_STEP-th pixel; weighted by reference.npz pixel_noise_hz (the twins' 'real' level).
#          (reference.py's 5 x 5-smoothed df is fitted once as a check, with the noise divided by 5.)
#   truth  none. The molecule-specific energy is reference.npz energy (reference.py's definition); the apex estimate is it
#          minus the fitted sphere's energy in the same convention, as for the twins. Scores against a true apex do not
#          exist; Scorer gets NaN for the apex, so only estimates, widths and chi^2 are reported.
#   atoms  placed from the current by locate_molecule.locate (plus its spread and per-plane fits); the split is repeated at
#          the placement's extremes (the closest plane alone, the 2 A plane: the 0.42 A plane-to-plane drift, the lowest and
#          highest angle of any variant).
REAL_FIGURE_PATH = PROJECT_DIR / "figures" / "apex_tail_real.png"
REAL_RADII = (0.2, 0.5, 1.0, 2.0, 4.0, 6.0, 10.0, 20.0)   # profile of the plain fit over the sphere radius (A)
REAL_EXTRA_STARTS = ((1.0, 3.0), (1.0, 9.0), (4.0, 3.0), (4.0, 9.0), (12.0, 3.0), (12.0, 9.0), (25.0, 3.0), (25.0, 9.0))  # (R, h0)
REAL_SMOOTH_NOISE = 0.2                 # the 5 x 5 mean divides white pixel noise by 5
REAL_SITE_PROFILE = (0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0)   # radii (A) of the arm / diagonal profiles
REAL_COMPARE = ("for comparison (plan sections 4 and 7): the group's paper (CoPc on silver) 'maximizes at less than 160 meV', and the "
                "organizers' 2024 pipeline on this volume fits an equilibrium energy of median 47, max 94 meV; both are well depths of the "
                "whole molecule-specific interaction with the tip body inside (the paper applies no tip-body correction; the pipeline "
                "subtracts only the corner force), so they compare with the molecule-specific energy above, not with an apex. Piece 8 "
                "predicted that the split would leave 30-45 meV for the apex")


class RealCase:
    """The real volume in the shape Scorer and Fitter read from a twin Case: fit columns, molecule-specific energy at the
    closest plane and at each pixel's force minimum, the pixels scored. The true apex is unknown (NaN)."""

    def __init__(self, body, vol, over, label):
        self.body, self.label, self.alpha, self.scale = body, label, float("nan"), 1.0
        self.kmin, self.over, self.data = vol["kmin"], over, vol["data"]
        self.mol_e0 = vol["energy"][:, :, 0]
        self.mol_ef = np.take_along_axis(vol["energy"], vol["kmin"][:, :, None], 2)[:, :, 0]
        self.apex0 = self.apexf = np.full(over.shape, np.nan)


def real_volume():
    """reference.npz's arrays the real part needs. data: df_raw minus substrate_df at the fit's columns (FIT_STEP), the
    twins' convention (molecule-specific, unsmoothed; the free constant per height removes any substrate curve anyway);
    data_smooth: the same from reference.py's smoothed df; kmin: per pixel the molecule-specific force minimum
    (reference.py's force, (df - substrate_df) @ to_force.T)."""
    with np.load(REFERENCE_PATH) as f:
        v = {k: f[k] for k in ("x", "y", "z", "corner_mask", "molecule_mask", "pixel_noise_hz", "substrate_df", "to_force")}
        df_raw, df = f["df_raw"].astype(float), f["df"].astype(float)
        v["energy"] = f["energy"].astype(float)
    sub = v.pop("substrate_df")
    v["kmin"] = np.argmin((df - sub) @ v.pop("to_force").T, axis=2)
    n = len(v["z"])
    v["data"] = (df_raw - sub)[::FIT_STEP, ::FIT_STEP].reshape(-1, n).copy()
    v["data_smooth"] = (df - sub)[::FIT_STEP, ::FIT_STEP].reshape(-1, n).copy()
    cm, win = v["corner_mask"], (v["z"] >= MAIN[0]) & (v["z"] <= MAIN[1])
    c = (df_raw - df_raw[cm].mean(axis=0))[:, :, win]
    v["window_contrast"] = float(np.max(np.abs(c)))
    v["contrast_by_height"] = {float(v["z"][i]): float(np.max(np.abs(df[:, :, i] - df[:, :, i][cm].mean()))) for i in np.flatnonzero(win)[::4]}
    # the corner squares against each other at the window heights (a lateral tilt the per-height constant cannot remove)
    ny, nx = cm.shape
    sq = [(a, b) for a in (0, ny - 10) for b in (0, nx - 10)]
    v["corner_spread"] = {float(v["z"][i]): float(np.ptp([df[a:a + 10, b:b + 10, i].mean() for a, b in sq])) for i in np.flatnonzero(win)[::6]}
    # reference.py's pixel-noise estimator (rms of df_raw minus its 5 x 5 mean, = df_raw - df above 1 A) over the 15-pixel
    # corners (= pixel_noise_hz), over the molecule and over the whole frame, at the window heights
    hp = (df_raw - df)[:, :, win]
    c15 = corner_mask(cm.shape, 15)
    v["noise_check"] = dict(z=v["z"][win], corners=np.sqrt(np.mean(hp[c15] ** 2, axis=0)), molecule=np.sqrt(np.mean(hp[v["molecule_mask"]] ** 2, axis=0)),
                            frame=np.sqrt(np.mean(hp ** 2, axis=(0, 1))))
    del df_raw, df, c, hp
    iy, ix = np.meshgrid(np.arange(0, ny, FIT_STEP), np.arange(0, nx, FIT_STEP), indexing="ij")
    v["sub"] = (iy.ravel(), ix.ravel())
    return v


def real_placements(log):
    """locate_molecule on the real file: the placement, its spread (template and plane variants) and the per-plane fits up
    to 2 A. Returns [(label, x, y, angle_deg)]: the placement, then its extremes."""
    import locate_molecule as lm
    t0 = time.time()
    base = lm.locate(REAL_DATA_PATH, spread=True)
    rows = lm.per_plane(REAL_DATA_PATH)
    table = base["spread"]["table"]
    log(f"   locate_molecule.locate (planes {base['heights']}, kappa {base['kappa']:g}, gap {base['gap']:g}, weights {base['weights']}): "
        f"x {base['x']:.3f}, y {base['y']:.3f} A, angle {base['angle_deg']:.2f} deg; {base['starts_at_best']}/{base['starts_total']} starts at the best; "
        f"half-ranges: template x {base['x_unc_template']:.3f} y {base['y_unc_template']:.3f} A angle {base['angle_unc_template']:.2f} deg, "
        f"planes 0-1 A x {base['x_unc_planes']:.3f} y {base['y_unc_planes']:.3f} A angle {base['angle_unc_planes']:.2f} deg")
    log("   per plane (template fit): " + "; ".join(f"z {r['z']:.1f}: ({r['x']:.2f}, {r['y']:.2f}) {r['angle_deg']:.2f}" for r in rows))
    z0 = next(t for t in table if t["name"] == "planes 0.0")
    top = max(rows, key=lambda r: r["z"])
    first = min(rows, key=lambda r: r["z"])
    angles = [t["angle_deg"] for t in table] + [r["angle_deg"] for r in rows] + [base["angle_deg"]]
    out = [("placement", base["x"], base["y"], base["angle_deg"]),
           ("closest plane alone", z0["x"], z0["y"], z0["angle_deg"]),
           (f"{top['z']:.1f} A plane ({math.hypot(top['x'] - first['x'], top['y'] - first['y']):.2f} A drift)", top["x"], top["y"], top["angle_deg"]),
           ("lowest angle of any variant", base["x"], base["y"], min(angles)),
           ("highest angle of any variant", base["x"], base["y"], max(angles))]
    log(f"   placements used ({time.time() - t0:.0f} s): " + "; ".join(f"{lab} ({x:.3f}, {y:.3f}) {a:.2f} deg" for lab, x, y, a in out))
    return out


def real_body(vol, x0, y0, angle):
    spec = TwinSpec(name="real", molecule_x=float(x0), molecule_y=float(y0), molecule_angle_deg=float(angle))
    mol = place_molecule(spec)
    body = Body("real", spec, vol["x"], vol["y"], vol["z"], vol["corner_mask"], mol.xyz, {}, None, {}, vol["sub"])
    return body, mol


def r_profile(prob, p_best, scorer, radii=REAL_RADII):
    """The plain fit with the sphere radius held at each value of `radii` (K, h0 and the offset free; K started by the
    non-negative linear solve): how strongly the data prefer the fitted radius, and what the apex would be otherwise."""
    lo, hi = bounds(5)
    keep = [0, 2, 3, 4]
    out = []
    for r in radii:
        best = None
        for s in (np.r_[p_best[0], r, p_best[2:5]], np.r_[SPHERE_STARTS[1][0], r, SPHERE_STARTS[1][2:]]):
            s = prob.linear_start(s)
            s[1] = r
            res = least_squares(lambda q: prob.fun(np.r_[q[0], r, q[1:]]), s[keep], jac=lambda q: prob.jac(np.r_[q[0], r, q[1:]])[:, keep],
                                bounds=(lo[keep], hi[keep]), x_scale="jac", max_nfev=MAX_NFEV)
            if best is None or res.cost < best.cost:
                best = res
        p = np.r_[best.x[0], r, best.x[1:]]
        cov = np.zeros((5, 5))
        cov[np.ix_(keep, keep)] = np.linalg.pinv(best.jac.T @ best.jac)
        f = Fit(prob.window, p, float(2.0 * best.cost), prob.n, prob.dof(4), cov, int(best.nfev), 0)
        e = scorer.estimate(f, max(1.0, f.red))
        out.append(dict(r=r, p=p, chi2=f.chi2, red=f.red, deepest=float(e["a0"].min()), median=float(np.median(e["a0"])), mean=e["mean0"]))
    return out


def real_sites(amap, mol, x, y, angle):
    """Apex energy (meV) at the molecule's sites, from a map [y, x] at the closest plane: each atom class (nearest pixel,
    mean over the class), the four 'pockets' on the diagonals 1.4 and 2.4 A from the cobalt, and the mean profile along
    the arms (through the pyrrole N) and the diagonals (through the aza N)."""
    def at(px, py):
        ix = np.clip(np.rint((np.asarray(px) - x[0]) / (x[1] - x[0])).astype(int), 0, len(x) - 1)
        iy = np.clip(np.rint((np.asarray(py) - y[0]) / (y[1] - y[0])).astype(int), 0, len(y) - 1)
        return amap[iy, ix]
    co = mol.xyz[list(mol.classes).index("Co"), :2]
    out = {}
    for c in ("Co", "N_pyrrole", "N_aza", "C_N", "C_C", "C_H", "H"):
        xy = mol.xyz[[i for i, k in enumerate(mol.classes) if k == c], :2]
        out[c] = float(at(xy[:, 0], xy[:, 1]).mean())
    prof = {}
    for name, off in (("arm", 0.0), ("diagonal", 45.0)):
        th = np.radians(angle + off + 90.0 * np.arange(4))
        prof[name] = [float(at(co[0] + r * np.cos(th), co[1] + r * np.sin(th)).mean()) for r in REAL_SITE_PROFILE]
        if name == "diagonal":
            for r in (1.4, 2.4):
                out[f"pocket r{r:g}"] = float(at(co[0] + r * np.cos(th), co[1] + r * np.sin(th)).mean())
    return out, prof


def deepest_site(amap, mask, mol, x, y, angle):
    """The deepest pixel over the molecule: value, distance from the cobalt and angle from the nearest arm (deg)."""
    m = np.where(mask, amap, np.inf)
    iy, ix = np.unravel_index(int(np.argmin(m)), m.shape)
    co = mol.xyz[list(mol.classes).index("Co"), :2]
    dx, dy = x[ix] - co[0], y[iy] - co[1]
    a = (math.degrees(math.atan2(dy, dx)) - angle + 45.0) % 90.0 - 45.0
    return float(amap[iy, ix]), float(math.hypot(dx, dy)), float(a), (float(x[ix]), float(y[iy]))


def residual_where(r, z, sub_mask, xs, ys, n_side):
    """Where the main window's misfit lives. r: scaled residual (columns, heights). Returns chi^2 per value at each height,
    per column (mean over heights), its split over / off the molecule, the lag-1 lateral correlation (0.8 A) per height
    (white noise: about 0), and the share of chi^2 a plane in (x, y) per height would remove (a lateral tilt)."""
    per_h = (r * r).mean(axis=0)
    per_c = (r * r).mean(axis=1)
    grid = r.reshape(n_side, n_side, -1)
    a, b = grid[:, 1:, :], grid[:, :-1, :]
    c, d = grid[1:, :, :], grid[:-1, :, :]
    num = (a * b).sum(axis=(0, 1)) + (c * d).sum(axis=(0, 1))
    den = np.sqrt(((a * a).sum(axis=(0, 1)) + (c * c).sum(axis=(0, 1))) * ((b * b).sum(axis=(0, 1)) + (d * d).sum(axis=(0, 1))))
    lag1 = num / den
    lag_x = (a * b).sum(axis=(0, 1)) / np.sqrt((a * a).sum(axis=(0, 1)) * (b * b).sum(axis=(0, 1)))
    lag_y = (c * d).sum(axis=(0, 1)) / np.sqrt((c * c).sum(axis=(0, 1)) * (d * d).sum(axis=(0, 1)))
    A = np.column_stack([xs - xs.mean(), ys - ys.mean()])
    coef, *_ = np.linalg.lstsq(A, r, rcond=None)
    tilt = float(np.sum((A @ coef) ** 2) / np.sum(r * r))
    return dict(per_h=per_h, per_c=per_c, on=float(per_c[sub_mask].mean()), off=float(per_c[~sub_mask].mean()),
                share_on=float(per_c[sub_mask].sum() / per_c.sum()), frac_on=float(sub_mask.mean()), lag1=lag1, lag_x=lag_x, lag_y=lag_y, tilt=tilt,
                pct=np.percentile(per_c, (10, 50, 90, 99)),
                top=[(float(xs[i]), float(ys[i]), float(per_c[i])) for i in np.argsort(per_c)[::-1][:5]])


def real_bracket(scorer, fits, summ):
    """The 'bracket' band's limits per pixel, built exactly as summarize() builds its statistics (lines under
    out['bracket']): the plain 'accepted' S band joined with the S band of every fixed-tail fit the data do not exclude."""
    b, _, _ = band(scorer, fits, "plain", "accepted")
    lohi = {h: list(b[h]["S"]) for h in ("a0", "af")}
    k = math.sqrt(DELTA[5])
    for (frac, g), v in summ["bracket"]["fixed"].items():
        if v["accept"]:
            f = fits[("fixed", frac, g)][0]
            e = scorer.estimate(f, max(1.0, f.red))
            for h, sk in (("a0", "s0"), ("af", "sf")):
                lohi[h][0] = np.minimum(lohi[h][0], e[h] - k * e[sk])
                lohi[h][1] = np.maximum(lohi[h][1], e[h] + k * e[sk])
    return lohi


def real_split(vol, placement, full, log):
    """The study's split at one placement: Fitter.realization (all BAND_WINDOWS with the bracket fits when `full`, else the
    main, 4-7.5 and 5-7.5 windows, which every diagnostic needs) and summarize(), over the molecule (reference.npz
    molecule_mask: molecule-specific energy at the closest plane below -20 meV, OVER_MEV)."""
    t0 = time.time()
    label, x0, y0, angle = placement
    body, mol = real_body(vol, x0, y0, angle)
    case = RealCase(body, vol, vol["molecule_mask"], f"real, {label}")
    scorer = Scorer(case)
    fitter = Fitter(body, c6_max=true_c6(body.spec)[1])
    sigma = np.asarray(vol["pixel_noise_hz"], float)
    windows = BAND_WINDOWS if full else (MAIN, (4.0, 7.5), COMMON)
    fits, resid = fitter.realization(case.data, sigma, windows=windows)
    n_side = len(np.unique(body.sub[0]))
    summ = summarize(scorer, fits, resid, n_side, full=full)
    out = dict(label=label, placement=(x0, y0, angle), body=body, mol=mol, case=case, scorer=scorer, fitter=fitter, fits=fits,
               resid=resid, summ=summ, sigma=sigma, n_side=n_side)
    out["seconds"] = time.time() - t0
    log(f"   ({label}: {len(windows)} windows, {out['seconds']:.0f} s)")
    return out


def tail_shift_scan(base, steps=(-0.4, -0.2, 0.0, 0.2, 0.4)):
    """The tail-term fit (g free, main window) with the molecule translated by (dx, dy) from the placement, started from the
    placement's optimum (the sphere moved with the molecule): where do the frequency-shift data put the tail point? (The
    plain split does not depend on a translation: its free offset absorbs it.) Returns [(dx, dy, Fit)]."""
    fitter, mol = base["fitter"], base["mol"]
    pt = base["fits"][("tail", MAIN)][0].p
    out = []
    for dy in steps:
        for dx in steps:
            geom = Geometry(mol.xyz + np.array([dx, dy, 0.0]), fitter.geom.xs, fitter.geom.ys)
            prob = WindowProblem(geom, fitter.nodes, fitter.op, base["body"].lat, MAIN, base["case"].data, base["sigma"])
            out.append((dx, dy, run_fit(prob, pt + np.array([0.0, 0.0, 0.0, dx, dy, 0.0, 0.0]), 0, linear_init=False)))
    return out


def fmt_sd(f, i, scale=1.0):
    """The linearised sd of parameter i (covariance x max(1, chi2/dof))."""
    return math.sqrt(max(f.cov[i, i] * max(1.0, f.red), 0.0)) * scale


# --- R5: what the tail-term apex depends on ------------------------------------------------------------------------
# The tail form is a second tip-body term with R -> 0 at zero offset (Geometry's docstring): chi^2 cannot say whether the
# on-axis r^-6 point is the apex or the tip body. R5 measures how much rests on that choice and on the other modelling
# choices behind the tail-term apex: the label (R5a), a CO held at a physical dispersion strength with metal behind it
# (R5b), how free the body term is (R5c), the point's element weights (R5d), and the fit's own spread over disjoint pixel
# sub-grids (R5e). C6 references: Tkatchenko-Scheffler free-atom (alpha0, C6) in atomic units (Phys. Rev. Lett. 102,
# 073005 (2009), their table; Co: its free-atom value), combined per pair by C6ab = 2 C6a C6b / (aB/aA C6a + aA/aB C6b);
# "CO" is the CO molecule's static polarizability (13.08 a.u.) and C6 (81.4 a.u.). UFF as twin.UFF (the twins use x2).
TS_FREE = {"H": (4.50, 6.50), "C": (12.0, 46.6), "N": (7.4, 24.2), "O": (5.4, 15.6), "Co": (50.6, 408.0), "CO": (13.08, 81.4)}
AU_C6_MEV = 27.211386 * 0.529177210903 ** 6 * 1e3          # 1 Hartree bohr^6 in meV A^6
CO_BOND = 1.15                                              # A: the CO's carbon above its oxygen
POINT_R = 1e-4                                              # a sphere this small at zero offset is the r^-6 point
CO_GRID = ((25e3, 30e3, 35e3), (2.8, 3.1, 3.4, 3.7))        # R5b: CO strength (per-atom mean C6, meV A^6) x its height g
METAL_GAP = (1.5, 5.0)                                      # R5b: the metal point between these distances behind the CO
OFFSET_BOUNDS = (1.0, 2.0, 5.0, 12.0)                       # R5c: the body's lateral offset box (5 = the study's)
WEIGHT_G = (2.6, 3.0, 3.4, 3.8, 4.2)                        # R5d: tied heights searched before the free-g polish
SUB_OFFSETS = (0, 2, 4, 6)                                  # R5e: sub-grids start at these pixels in x and y
SHARES = (0.0, 0.25, 0.5, 0.75, 1.0)                        # R5a: share of the point counted as tip body


def ts_c6(a, b):
    (aa, ca), (ab, cb) = TS_FREE[a], TS_FREE[b]
    return 2.0 * ca * cb / ((ab / aa) * ca + (aa / ab) * cb) * AU_C6_MEV


def uff_c6(a, b, scale):
    (ea, ra), (eb, rb) = UFF[a], UFF[b]
    return 2.0 * math.sqrt(ea * eb) * scale * (0.5 * (ra + rb)) ** 6


class WeightedGeometry(Geometry):
    """Geometry whose tail point has per-atom weights w (normalised to a mean of 1, so C6 stays the per-atom mean); the
    sphere keeps the plan's unit weights."""

    def __init__(self, atoms_xyz, xs, ys, w):
        super().__init__(atoms_xyz, xs, ys)
        self.w = np.asarray(w, float) / np.mean(w)

    def tail_k(self, c6, g, z, deriv=False):
        h = z + g - self.za0
        iq = 1.0 / (self.rho2_0[:, :, None] + (h * h)[None, None, :])
        iq4 = (iq * iq) ** 2
        iq5 = iq4 * iq
        s4, s5 = np.einsum("a,acn->cn", self.w, iq4), np.einsum("a,acn->cn", self.w, iq5)
        h2 = h * h
        psi = s4 - 8.0 * h2 * s5
        if not deriv:
            return 6.0 * c6 * psi
        s6 = np.einsum("a,acn->cn", self.w, iq5 * iq)
        return 6.0 * c6 * psi, (6.0 * psi, 6.0 * c6 * (-24.0 * h * s5 + 80.0 * h2 * h * s6))


class TwoSphereProblem(WindowProblem):
    """R5c: two free spheres (unit weights, offsets free) instead of the sphere plus the on-axis point."""

    def model(self, p):
        return self._shift(self.geom.sphere_k(p[:5], self.z) + self.geom.sphere_k(p[5:10], self.z))

    def jac(self, p):
        cols = list(self.geom.sphere_k(p[:5], self.z, deriv=True)[1]) + list(self.geom.sphere_k(p[5:10], self.z, deriv=True)[1])
        return np.stack([self._shift(c).ravel() for c in cols], axis=1)


def fit_bounded(prob, starts, lo, hi, linear=True):
    """The best of least-squares fits from `starts` inside the box (lo, hi); K and C6 of a start set by the non-negative
    linear solve (its offsets kept). Returns a Fit (covariance as run_fit)."""
    best = None
    for i, s in enumerate(starts):
        s = np.array(s, float)
        if linear and len(s) in (5, 6, 7):
            q = prob.linear_start(s)
            q[3:5] = s[3:5]
            if len(s) == 7:
                q[6] = s[6]
            s = q
        s = np.clip(s, lo + 1e-6 * (hi - lo), hi - 1e-6 * (hi - lo))
        r = least_squares(prob.fun, s, jac=prob.jac, bounds=(lo, hi), x_scale="jac", max_nfev=MAX_NFEV)
        if best is None or r.cost < best[0].cost:
            best = (r, i)
    r, i = best
    return Fit(prob.window, r.x, float(2.0 * r.cost), prob.n, prob.dof(len(r.x)), np.linalg.pinv(r.jac.T @ r.jac), int(r.nfev), i)


def point_energy(scorer, c6, g):
    """Energy (meV, reference convention) of a unit-weight r^-6 point C6 at height g on the apex axis, over the scored
    pixels at the closest plane and at each pixel's force minimum: the sphere of radius POINT_R at zero offset."""
    e0, _, ef, _ = scorer.sphere(np.array([c6, POINT_R, g - POINT_R, 0.0, 0.0]))
    return e0, ef


def apex_stats(a0, af):
    return dict(d0=float(a0.min()), m0=float(np.median(a0)), mean0=float(a0.mean()), df=float(af.min()), mf=float(np.median(af)))


def fmt_apex(s):
    return f"force min deepest {s['df']:6.1f}, median {s['mf']:6.1f} | closest plane deepest {s['d0']:6.1f}, median {s['m0']:6.1f}"


def c6_table(elements, log, prob=None):
    """Per-atom mean C6 (meV A^6) over the molecule's atoms for a tip atom or molecule, by UFF (x1, x2) and by the
    free-atom TS values; with `prob` (a main-window problem), each one's window signal in the twins' alpha units:
    the least-squares factor on the twins' tail (UFF x2, O only, at G_TIED) of the same point(s), O at G_TIED and the
    CO's C CO_BOND higher."""
    rows = {"UFF x1 O": [uff_c6("O", e, 1.0) for e in elements], "UFF x2 O (the twins' tail, alpha = 1)": [uff_c6("O", e, 2.0) for e in elements],
            "UFF x1 C": [uff_c6("C", e, 1.0) for e in elements], "free-atom O (TS)": [ts_c6("O", e) for e in elements],
            "free-atom C (TS)": [ts_c6("C", e) for e in elements], "CO molecule (TS combination)": [ts_c6("CO", e) for e in elements]}
    out = {k: np.array(v) for k, v in rows.items()}
    alpha = {}
    if prob is not None:
        def signal(w, g):
            geom = WeightedGeometry(np.c_[prob.geom.ax, prob.geom.ay, np.full(len(w), prob.geom.za0)], prob.geom.xs, prob.geom.ys, w)
            return prob._shift(geom.tail_k(float(np.mean(w)), g, prob.z)).ravel()
        ref = signal(out["UFF x2 O (the twins' tail, alpha = 1)"], G_TIED)
        proj = lambda v: float(v @ ref / (ref @ ref))   # noqa: E731
        alpha = {"free-atom O at the O": proj(signal(out["free-atom O (TS)"], G_TIED)),
                 "free-atom O + C, the C 1.15 A higher": proj(signal(out["free-atom O (TS)"], G_TIED) + signal(out["free-atom C (TS)"], G_TIED + CO_BOND)),
                 "free-atom O + C, both at the O": proj(signal(out["free-atom O (TS)"] + out["free-atom C (TS)"], G_TIED)),
                 "CO molecule at the bond centre": proj(signal(out["CO molecule (TS combination)"], G_TIED + 0.5 * CO_BOND))}
    log("   dispersion strengths, per-atom mean C6 over CoPc's 57 atoms (eV A^6): " + "; ".join(f"{k} {v.mean() / 1e3:.1f}" for k, v in out.items())
        + f"; free-atom O + C {(out['free-atom O (TS)'] + out['free-atom C (TS)']).mean() / 1e3:.1f}")
    if alpha:
        log("   the same in the twins' units (window signal as a multiple of the twins' tail, UFF x2 O only at g = "
            f"{G_TIED:g} A; the twins' alpha): " + "; ".join(f"{k} {v:.2f}" for k, v in alpha.items()))
    return {k: float(v.mean()) for k, v in out.items()}, alpha


def real_sensitivity(base, vol, log):
    """R5. Returns a dict of the variants' apex numbers (for the figure and the pickle)."""
    t0 = time.time()
    fits, scorer, fitter, mol = base["fits"], base["scorer"], base["fitter"], base["mol"]
    data, sigma, lat = base["case"].data, base["sigma"], base["body"].lat
    pm, pt = fits[("plain", MAIN)][0], fits[("tail", MAIN)][0]
    prob = fitter.problem(data, sigma, MAIN)
    out = dict(variants=[])

    def add(group, label, fit_chi2, a0, af, extra=None):
        s = apex_stats(a0, af)
        s.update(group=group, label=label, dchi2=fit_chi2 - pt.chi2, **(extra or {}))
        out["variants"].append(s)
        return s

    e_t = scorer.estimate(pt, max(1.0, pt.red))
    e_p = scorer.estimate(pm, max(1.0, pm.red))
    pt0, ptf = point_energy(scorer, pt.p[5], pt.p[6])
    out["base"] = dict(plain=apex_stats(e_p["a0"], e_p["af"]), tail=apex_stats(e_t["a0"], e_t["af"]))
    add("labels", "plain split (one sphere: all body)", pm.chi2, e_p["a0"], e_p["af"])

    log("\nR5. What the tail-term apex depends on (main window, placement; chi^2 relative to the tail-term fit's "
        f"{pt.chi2:.1f}; apex in meV over the molecule)")
    c6m, alpha = c6_table(list(mol.elements), log, prob)
    out["c6"], out["alpha"] = c6m, alpha

    # R5a: the label
    log(f"   R5a. The label. The tail form is the sphere plus a second body term with R -> 0 at zero offset: the same model whichever part the "
        f"point is assigned to (max |difference| of the two models {np.max(np.abs(prob.model(pt.p) - prob._shift(fitter.geom.sphere_k(pt.p[:5], prob.z) + fitter.geom.sphere_k(np.array([pt.p[5], POINT_R, pt.p[6] - POINT_R, 0.0, 0.0]), prob.z)))):.1e} in noise units).")
    log(f"      the point's own energy (C6 {pt.p[5] / 1e3:.1f} eV A^6 at g {pt.p[6]:.2f} A): force min median {np.median(ptf):.1f}, closest plane median "
        f"{np.median(pt0):.1f}, deepest {pt0.min():.1f}; the broad sphere beside it: force min median {np.median(scorer.molf - e_t['af']):.1f}, "
        f"closest plane median {np.median(scorer.mol0 - e_t['a0']):.1f}")
    for s_ in SHARES:
        st = add("labels", f"tail form, {s_:.0%} of the point counted as body", pt.chi2, e_t["a0"] - s_ * pt0, e_t["af"] - s_ * ptf, dict(share=s_))
        log(f"      share of the point counted as tip body {s_:4.0%}: apex {fmt_apex(st)}")

    # R5b: a CO of physical strength, metal behind it
    log(f"   R5b. The CO held at a physical strength: a unit-weight on-axis point of per-atom C6 = C6_CO at g_CO, kept in the apex (subtracted "
        f"as a fixed tail), plus a free on-axis point {METAL_GAP[0]:g}-{METAL_GAP[1]:g} A behind it (metal: tip body), plus the sphere. Free-atom "
        f"references: CO molecule {c6m['CO molecule (TS combination)'] / 1e3:.1f}, O + C {(c6m['free-atom O (TS)'] + c6m['free-atom C (TS)']) / 1e3:.1f}, "
        f"O alone {c6m['free-atom O (TS)'] / 1e3:.1f} eV A^6.")
    out["co"] = []
    for c6co in CO_GRID[0]:
        for gco in CO_GRID[1]:
            pr = fitter.problem(data, sigma, MAIN, g_fixed=gco, c6_fixed=c6co)
            lo, hi = np.r_[SPHERE_LO, 0.0, gco + METAL_GAP[0]], np.r_[SPHERE_HI, TAIL_HI[0], gco + METAL_GAP[1]]
            f = fit_bounded(pr, [np.r_[pt.p[:5], 2e4, gco + 3.0], np.r_[pm.p, 2e4, gco + 2.0], np.r_[pt.p[:5], 5e4, gco + 1.6], np.r_[pm.p, 1e3, gco + 4.0]],
                            lo, hi, linear=False)
            e = scorer.estimate(Fit(MAIN, f.p[:5], f.chi2, f.n, f.dof, f.cov[:5, :5], 0, 0), 1.0)
            m0, mf = point_energy(scorer, f.p[5], f.p[6])
            st = add("co", f"CO {c6co / 1e3:g} eV A^6 at g {gco:g} A", f.chi2, e["a0"] - m0, e["af"] - mf,
                     dict(c6co=c6co, gco=gco, p=f.p.copy(), metal=(float(f.p[5]), float(f.p[6]))))
            out["co"].append(st)
            if "co_best" not in out or f.chi2 < out["co_best"]["chi2"]:
                out["co_best"] = dict(chi2=f.chi2, stats=st, a0=e["a0"] - m0)
            log(f"      C6_CO {c6co / 1e3:4.0f} g_CO {gco:.1f}: chi^2 {f.chi2 - pt.chi2:+8.1f}; metal C6 {f.p[5] / 1e3:6.1f} at g {f.p[6]:.2f}; sphere K "
                f"{f.p[0] / 1e3:5.1f} R {f.p[1]:.2f} h0 {f.p[2]:.2f} off ({f.p[3]:+.2f},{f.p[4]:+.2f}) | apex {fmt_apex(st)}")

    # R5c: how free the body term is
    log("   R5c. How free the body term is: the tail form with the sphere's lateral offset limited to a box of +-b A (the study: 5), and two "
        "free spheres (offsets +-12 A) instead of the sphere and the on-axis point")
    out["offset"] = []
    for b in OFFSET_BOUNDS:
        lo, hi = bounds(7)
        lo, hi = lo.copy(), hi.copy()
        lo[3:5], hi[3:5] = -b, b
        starts = [np.r_[np.clip(pt.p[:5], lo[:5], hi[:5]), pt.p[5:]], np.r_[pm.p, 0.0, 3.5], np.r_[SPHERE_STARTS[1], 0.0, 3.5]]
        starts += [np.r_[3e4, 3.0, 2.5, ox, oy, 4e4, 3.5] for ox, oy in ((-1.5, b), (0.0, -b), (b, 0.0), (-b, 0.0), (-0.3 * b, 0.6 * b))]
        f = fit_bounded(prob, starts, lo, hi)
        e = scorer.estimate(f, max(1.0, f.red))
        st = add("offset", f"offset box +-{b:g} A", f.chi2, e["a0"], e["af"], dict(b=b, p=f.p.copy()))
        out["offset"].append(st)
        log(f"      +-{b:4.1f} A: chi^2 {f.chi2 - pt.chi2:+8.1f} (drop from the plain fit {pm.chi2 - f.chi2:7.1f}); {fmt_p(f.p)}; C6 {f.p[5] / 1e3:.1f} eV A^6, "
            f"g {f.p[6]:.2f}{' (on a bound)' if f.p[6] <= TAIL_LO[1] + 1e-3 or f.p[6] >= TAIL_HI[1] - 1e-3 else ''}; sphere lateral "
            f"{math.hypot(f.p[3], f.p[4]):.2f} A from the axis | apex {fmt_apex(st)}")
    f12 = out["offset"][-1]["p"]
    tp = TwoSphereProblem(fitter.geom, fitter.nodes, fitter.op, lat, MAIN, data, sigma)
    lo2 = np.r_[SPHERE_LO, SPHERE_LO]
    hi2 = np.r_[SPHERE_HI, SPHERE_HI]
    lo2[[3, 4, 8, 9]], hi2[[3, 4, 8, 9]] = -12.0, 12.0
    starts = [np.r_[f12[:5], f12[5], SPHERE_LO[1], g - SPHERE_LO[1], ox, oy] for g in (f12[6], f12[6] + 0.4) for ox, oy in ((0.0, 0.0), (1.0, -1.0), (-1.0, 1.0))]
    f2 = fit_bounded(tp, starts, lo2, hi2, linear=False)
    small, broad = (f2.p[5:10], f2.p[:5]) if f2.p[6] <= f2.p[1] else (f2.p[:5], f2.p[5:10])
    eb0, _, ebf, _ = scorer.sphere(broad)
    es0, _, esf, _ = scorer.sphere(small)
    st = add("offset", "two free spheres, the small one = apex", f2.chi2, scorer.mol0 - eb0, scorer.molf - ebf)
    st_all = add("offset", "two free spheres, both = body", f2.chi2, scorer.mol0 - eb0 - es0, scorer.molf - ebf - esf)
    out["two_spheres"] = dict(p=f2.p.copy(), apex_small=st, apex_none=st_all)
    log(f"      two free spheres: chi^2 {f2.chi2 - pt.chi2:+8.1f} (drop from the plain fit {pm.chi2 - f2.chi2:.1f}); small: K {small[0] / 1e3:.1f} eV A^6 R {small[1]:.2f} "
        f"h0 {small[2]:.2f} off ({small[3]:+.2f},{small[4]:+.2f}), centre {small[1] + small[2]:.2f} A above the molecule plane at the closest plane; broad: K "
        f"{broad[0] / 1e3:.1f} R {broad[1]:.2f} h0 {broad[2]:.2f} off ({broad[3]:+.2f},{broad[4]:+.2f})")
    log(f"         the small sphere kept in the apex: {fmt_apex(st)};  both counted as body: {fmt_apex(st_all)}")

    # R5d: the point's element weights
    els = np.array(mol.elements)
    co_w = np.array([ts_c6("CO", e) for e in els])
    c_like = ts_c6("CO", "C")
    weights = {"unit (the study's)": np.ones(len(els)),
               "free-atom CO ratios, Co as C": np.where(els == "Co", c_like, co_w),
               "free-atom CO ratios, Co 0": np.where(els == "Co", 1e-9, co_w),
               "free-atom CO ratios (free-atom Co)": co_w,
               "UFF x2 O ratios (the twins' tail)": np.array([uff_c6("O", e, 2.0) for e in els]),
               "H 0.5, the others 1": np.where(els == "H", 0.5, 1.0)}
    log("   R5d. The point's element weights (per-atom C6 in these ratios, normalised to a mean of 1; free-atom ratios H : C : N "
        f"{ts_c6('CO', 'H') / c_like:.2f} : 1 : {ts_c6('CO', 'N') / c_like:.2f}, Co {ts_c6('CO', 'Co') / c_like:.2f}): best of tied fits at g = "
        + ", ".join(f"{g:g}" for g in WEIGHT_G) + " A from four starts each, then g freed. (b) = chi^2 drop from the plain fit")
    out["weights"] = []
    for name, w in weights.items():
        if name.startswith("unit"):
            f = pt
        else:
            geom = WeightedGeometry(mol.xyz, fitter.geom.xs, fitter.geom.ys, w)
            best = None
            for g in WEIGHT_G:
                pg = WindowProblem(geom, fitter.nodes, fitter.op, lat, MAIN, data, sigma, g_fixed=g)
                for s in (np.r_[pt.p[:5], 5e4], np.r_[pm.p, 2e4], np.r_[SPHERE_STARTS[1], 3e4], np.r_[3e4, 3.0, 4.5, -1.5, 5.0, 3e4]):
                    for lin in (False, True):
                        f = run_fit(pg, s.copy(), 0, linear_init=lin)
                        if best is None or f.chi2 < best[0].chi2:
                            best = (f, g)
            pf = WindowProblem(geom, fitter.nodes, fitter.op, lat, MAIN, data, sigma)
            f = run_fit(pf, np.r_[best[0].p, best[1]], 0, linear_init=False)
            if f.chi2 > best[0].chi2:
                f = Fit(MAIN, np.r_[best[0].p, best[1]], best[0].chi2, pf.n, pf.dof(7), np.zeros((7, 7)), 0, 0)
        e = scorer.estimate(f, max(1.0, f.red))
        st = add("weights", name, f.chi2, e["a0"], e["af"], dict(b=pm.chi2 - f.chi2, c6=f.p[5], g=f.p[6]))
        out["weights"].append(st)
        log(f"      {name:<36s} (b) {pm.chi2 - f.chi2:7.1f}; C6 {f.p[5] / 1e3:5.1f} eV A^6, g {f.p[6]:.2f}; sphere K {f.p[0] / 1e3:5.1f} R {f.p[1]:.2f} "
            f"off ({f.p[3]:+.2f},{f.p[4]:+.2f}) | apex {fmt_apex(st)}")

    # R5e: sub-grids
    with np.load(REFERENCE_PATH) as f_:
        full = f_["df_raw"].astype(float) - f_["substrate_df"]
    ny, nx = full.shape[:2]
    rows = []
    for oy in SUB_OFFSETS:
        for ox in SUB_OFFSETS:
            iy, ix = np.meshgrid(np.arange(oy, ny, FIT_STEP), np.arange(ox, nx, FIT_STEP), indexing="ij")
            iy, ix = iy.ravel(), ix.ravel()
            geom = Geometry(mol.xyz, vol["x"][ix], vol["y"][iy])
            ps = WindowProblem(geom, fitter.nodes, fitter.op, lat, MAIN, full[iy, ix, :], sigma)
            fp = distinct([run_fit(ps, np.array(s, float), i) for i, s in enumerate(SPHERE_STARTS + (tuple(pm.p),))])[0]
            ft = distinct([run_fit(ps, s, i) for i, s in enumerate(tail_starts(fp.p))] + [run_fit(ps, pt.p, 9, linear_init=False)])[0]
            ep, et = scorer.estimate(fp, max(1.0, fp.red)), scorer.estimate(ft, max(1.0, ft.red))
            q0, qf = point_energy(scorer, ft.p[5], ft.p[6])
            rows.append([fp.p[0], fp.p[1], fp.p[2], fp.p[3], fp.p[4], fp.red, ft.p[5], ft.p[6], fp.chi2 - ft.chi2,
                         np.median(ep["af"]), np.median(ep["a0"]), np.median(et["af"]), np.median(et["a0"]), et["af"].min(), et["a0"].min(),
                         np.median(et["af"] - qf), np.median(et["a0"] - q0), ep["mean0"], et["mean0"]])
    del full
    rows = np.array(rows)
    names = ("K (eV A^6)", "R", "h0", "offset x", "offset y", "chi2/dof", "C6 (eV A^6)", "g", "(b)", "plain apex median, force min",
             "plain apex median, closest", "tail apex median, force min", "tail apex median, closest", "tail apex deepest, force min",
             "tail apex deepest, closest", "point as body: median, force min", "point as body: median, closest", "plain mean apex", "tail mean apex")
    scale = {0: 1e-3, 6: 1e-3}
    lin = {"K (eV A^6)": fmt_sd(pm, 0) / 1e3, "offset x": fmt_sd(pm, 3), "offset y": fmt_sd(pm, 4), "C6 (eV A^6)": fmt_sd(pt, 5) / 1e3, "g": fmt_sd(pt, 6),
           "plain mean apex": e_p["mean0_sd"], "tail mean apex": e_t["mean0_sd"]}
    log(f"   R5e. The same plain and tail fits on the {len(rows)} disjoint sub-grids of every 8th pixel starting at pixels {SUB_OFFSETS} in x and y "
        "(different pixels, so independent pixel noise; scored on the same molecule pixels): mean, sd [lowest, highest]; linearised sd at the "
        "placement's sub-grid in brackets")
    sub = {}
    for i, n in enumerate(names):
        v = rows[:, i] * scale.get(i, 1.0)
        sub[n] = dict(mean=float(v.mean()), sd=float(v.std(ddof=1)), lo=float(v.min()), hi=float(v.max()))
        log(f"      {n:<34s} {v.mean():8.2f}, sd {v.std(ddof=1):6.2f} [{v.min():8.2f}, {v.max():8.2f}]" + (f"   (linearised {lin[n]:.2f}; ratio "
                                                                                                         f"{v.std(ddof=1) / lin[n]:.1f})" if n in lin else ""))
    log(f"      R on its {SPHERE_LO[1]:g} A bound in {int(np.sum(rows[:, 1] <= SPHERE_LO[1] + 1e-3))} of {len(rows)} sub-grids")
    out["sub"], out["sub_rows"] = sub, rows

    # R5f: the pattern
    mol0 = scorer.mol0
    log("   R5f. The pattern: each apex map over the molecule (closest plane) against the molecule-specific energy, least squares and correlation")
    out["pattern"] = {}
    for label, a0 in (("plain split", e_p["a0"]), ("tail term (point = apex)", e_t["a0"]), ("tail form, point = body", e_t["a0"] - pt0),
                      (f"physical CO ({out['co_best']['stats']['label']})", out["co_best"]["a0"])):
        k, c = np.polyfit(mol0, a0, 1)
        r = float(np.corrcoef(mol0, a0)[0, 1])
        out["pattern"][label] = (float(k), float(c), r)
        log(f"      {label:<36s} apex = {k:+.3f} x molecule-specific {c:+.1f} meV, r = {r:+.2f}, scatter {rms(a0 - (k * mol0 + c)):.1f} meV rms")
    out["co_best"].pop("a0")
    log(f"   (R5: {time.time() - t0:.0f} s)")
    return out


def twin_table(saved, real_vals, log):
    """The twins' calibration (a sweep pickle) against the real values: per case and noise level, median [min-max] over
    seeds of each statistic; then which cases' ranges hold the real value."""
    stats = (("red chi2 (3-7.5)", lambda v: v["plain"]["red"]),
             ("R (A)", lambda v: v["plain"]["p"][1]),
             ("centre h0 + R (A)", lambda v: v["plain"]["p"][2] + v["plain"]["p"][1]),
             ("(a) 5-7.5 excess", lambda v: v["diag"]["common"]),
             ("(a') z", lambda v: v["diag"]["window_z"]),
             ("(b) dchi2", lambda v: v["diag"]["dchi2"]),
             ("(b') dchi2", lambda v: v["diag"]["dchi2_tied"]),
             ("(c) z", lambda v: v["diag"]["lateral_z"]))
    cases = sorted(saved["results"], key=lambda r: ({"pyramid": 0, "sphere": 1}[r["body"]], r["index"]))
    log("   descriptive only: the twins do not reach the real regime and the statistics' dependence on alpha differs between the two bodies, so no "
        "alpha is read off")
    log("   statistic          real      | twins, median [min-max] over seeds under 'real' (white) and 'planes' (height-correlated) noise")
    hold = {}
    for name, fn in stats:
        rv = real_vals[name]
        log(f"   {name:<17s} {rv:9.2f}")
        hold[name] = []
        for r in cases:
            parts = []
            inside = False
            for level in ("real", "planes"):
                vals = noisy(r, level, fn)
                if vals.size:
                    parts.append(f"{level} {np.median(vals):8.2f} [{vals.min():8.2f} {vals.max():8.2f}]")
                    inside |= bool(vals.min() <= rv <= vals.max())
            log(f"      {r['label']:<36s} " + "   ".join(parts) + ("   <- holds the real value" if inside else ""))
            if inside:
                hold[name].append(r["label"])
    log("   cases whose 'real' or 'planes' range (5 seeds) holds the real value:")
    for name, _ in stats:
        log(f"      {name:<17s} " + (", ".join(hold[name]) if hold[name] else "none"))
    return hold


def window_curves(saved):
    """Mean apex estimate over the molecule against the window (plain form), relative to the plan's window 3-7.5 A: per twin
    case, noise-free and under 'real' noise (mean, min, max over seeds)."""
    out = {}
    for r in saved["results"]:
        if r["scale"] != 1.0:
            continue
        free = r["free"]["plain"]["windows"]
        f = np.array([free[w]["mean0"] - free[MAIN]["mean0"] for w in BAND_WINDOWS])
        nz = np.array([[v["plain"]["windows"][w]["mean0"] - v["plain"]["windows"][MAIN]["mean0"] for w in BAND_WINDOWS]
                       for (lv, _), v in r["levels"].items() if lv == "real"])
        out[(r["body"], r["alpha"])] = dict(free=f, mean=nz.mean(axis=0), lo=nz.min(axis=0), hi=nz.max(axis=0),
                                            true_mean=free[MAIN]["mean0"] - r["free"]["plain"]["windows"][MAIN]["score0"]["bias"],
                                            est_main=free[MAIN]["mean0"])
    return out


def real_figure(base, maps, curves, real_curve, real_sd, misfit, sens, path, log):
    """Top: apex maps at each pixel's force minimum under three labels of the same data; bottom: the window-start curves
    against the twins, the misfit by height, and the apex under every variant of R5 (median over the molecule)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
    from matplotlib.lines import Line2D
    ink, ink2, grid = "#191919", "#666666", "#e6e6e6"
    # diverging pair: blue (attractive) <-> red (repulsive), gray midpoint
    cmap = LinearSegmentedColormap.from_list("div", ["#0e3d7e", "#257de0", "#9dc8f7", "#efefef", "#f5b3b3", "#ec4647", "#a32a2b"])
    x, y = base["body"].x, base["body"].y
    mol, mask = base["mol"], base["case"].over
    fig, axes = plt.subplots(2, 3, figsize=(20, 12.5), constrained_layout=True)
    vals = np.concatenate([m[mask] for _, m, _ in maps])
    norm = TwoSlopeNorm(vcenter=0.0, vmin=min(-1.0, float(vals.min())), vmax=max(1.0, float(vals.max())))
    ext = [x[0] - 0.05, x[-1] + 0.05, y[0] - 0.05, y[-1] + 0.05]
    el_size = {"Co": 46, "N": 22, "C": 14, "H": 8}
    for ax, (title, m, deep) in zip(axes[0], maps):
        im = ax.imshow(np.where(mask, m, np.nan), origin="lower", extent=ext, cmap=cmap, norm=norm, interpolation="nearest")
        ax.contour(x, y, mask.astype(float), levels=[0.5], colors=ink2, linewidths=0.8)
        for e in ("H", "C", "N", "Co"):
            sel = [i for i, k in enumerate(mol.elements) if k == e]
            ax.scatter(mol.xyz[sel, 0], mol.xyz[sel, 1], s=el_size[e], facecolors="none" if e in ("H", "C") else ink, edgecolors=ink, linewidths=0.8)
        ax.plot(*deep[3], marker="x", color="#f2a600", ms=11, mew=2.5)
        ax.set_title(title, color=ink, fontsize=10, loc="left")
        ax.set_xlabel("x (A)", color=ink2, fontsize=9)
        ax.set_ylabel("y (A)", color=ink2, fontsize=9)
        ax.tick_params(colors=ink2, labelsize=8)
    cb = fig.colorbar(im, ax=list(axes[0]), shrink=0.85)
    cb.set_label("apex estimate at each pixel's force minimum (meV)", color=ink2, fontsize=9)
    cb.ax.tick_params(colors=ink2, labelsize=8)
    # window start
    ax = axes[1, 0]
    xs = np.array([w[0] for w in BAND_WINDOWS[:-1]])
    blues = {0.0: "#84b9f3", 0.5: "#257de0", 1.0: "#0f4a96"}
    oranges = {0.0: "#f9b48c", 0.5: "#f47230", 1.0: "#a8470f"}
    handles, labels = [], []
    for (body, alpha), c in sorted(curves.items()):
        if alpha not in blues:
            continue
        col = (blues if body == "pyramid" else oranges)[alpha]
        ls = "-" if body == "pyramid" else "--"
        ax.plot(xs, c["mean"][:-1], color=col, ls=ls, lw=2, marker="o", ms=6, mec="white", mew=1)
        ax.fill_between(xs, c["lo"][:-1], c["hi"][:-1], color=col, alpha=0.12, lw=0)
        ax.plot([5.25], [c["mean"][-1]], color=col, marker="s", ms=7, mec="white", mew=1, ls="none")
        handles.append(Line2D([], [], color=col, ls=ls, lw=2, marker="o"))
        labels.append(f"twin {body}, alpha {alpha:g} (real noise, 5 seeds)")
    ax.errorbar(xs, real_curve[:-1], yerr=real_sd[:-1], color=ink, lw=2.5, marker="D", ms=7, capsize=3, zorder=5)
    ax.errorbar([5.25], [real_curve[-1]], yerr=[real_sd[-1]], color=ink, marker="s", ms=8, capsize=3, ls="none", zorder=5)
    handles.append(Line2D([], [], color=ink, lw=2.5, marker="D"))
    labels.append("real volume (bars: the two windows' linearised sds in quadrature; rough)")
    shown = [np.asarray(real_curve[2:])] + [c["mean"][2:] for c in curves.values()]
    lim = float(np.nanmax(np.abs(np.concatenate(shown)))) * 1.6 + 5.0 if shown else 50.0
    ax.set_ylim(-lim, lim)
    for xv, yv in zip(xs, real_curve[:-1]):
        if abs(yv) > lim:
            ax.annotate(f"real {yv:+.0f}", (xv, np.sign(yv) * lim * 0.92), color=ink, fontsize=8, ha="center")
    ax.axhline(0.0, color=ink2, lw=1)
    ax.set_xticks(list(xs) + [5.25])
    ax.set_xticklabels([f"{a:g}-7.5" for a in xs] + ["5-10"], fontsize=8)
    ax.set_xlabel("tip-body window (A); twins' 2 A start collapses at alpha 0-0.25 (off scale)", color=ink2, fontsize=9)
    ax.set_ylabel("mean apex over the molecule minus the 3-7.5 A window's (meV, closest plane)", color=ink2, fontsize=9)
    ax.set_title("plain split against window start: a tail makes later windows deeper", color=ink, fontsize=10, loc="left")
    ax.legend(handles, labels, fontsize=7.5, frameon=False, loc="lower left")
    # misfit by height
    ax = axes[1, 1]
    for name, (z, v, ls) in misfit.items():
        ax.plot(z, v, color=ink if ls == "-" else "#257de0", ls=ls, lw=2, marker="o", ms=4, label=name)
    ax.axhline(1.0, color=ink2, lw=1, ls=":")
    ax.text(MAIN[1], 1.02, "noise only", color=ink2, fontsize=8, ha="right", va="bottom")
    ax.set_xlabel("height z (A)", color=ink2, fontsize=9)
    ax.set_ylabel("chi^2 per value (residual / pixel noise, squared, mean over columns)", color=ink2, fontsize=9)
    ax.set_title("real volume: where in the 3-7.5 A window the fit misses", color=ink, fontsize=10, loc="left")
    ax.legend(fontsize=8, frameon=False)
    # the apex under every variant
    ax = axes[1, 2]
    yard = sens["sub"]["(b)"]["sd"]
    group_col = {"labels": ink, "co": "#257de0", "offset": "#f47230", "weights": "#2a9d5c"}
    group_name = {"labels": "label of the r^-6 point (R5a)", "co": "CO at a free-atom strength + metal behind (R5b)",
                  "offset": "body freedom (R5c)", "weights": "point's element weights (R5d)"}
    rows = [v for v in sens["variants"] if not (v["group"] == "weights" and v["label"].startswith("unit"))]
    xlo, xhi = -105.0, 65.0
    clip = lambda q: min(max(q, xlo + 2.0), xhi - 2.0)   # noqa: E731
    for i, v in enumerate(rows):
        yy = len(rows) - 1 - i
        good = v["dchi2"] <= yard
        c = group_col[v["group"]]
        al = 1.0 if good else 0.35
        ax.plot([clip(v["df"]), clip(v["mf"])], [yy, yy], color=c, lw=1.2, alpha=al)
        ax.plot(clip(v["mf"]), yy, marker="o", ms=7, color=c, mec="white", ls="none", alpha=al)
        ax.plot(clip(v["df"]), yy, marker="|" if v["df"] > xlo else "<", ms=10 if v["df"] > xlo else 6, mew=2, color=c, ls="none", alpha=al)
        ax.plot(clip(v["m0"]), yy, marker="o" if xlo < v["m0"] < xhi else "<", ms=6, mfc="white", mec=c, ls="none", alpha=al)
        ax.text(1.01, yy, f"{v['dchi2']:+.0f}", transform=ax.get_yaxis_transform(), fontsize=7, color=ink2 if good else "#aaaaaa", va="center")
    ax.set_xlim(xlo, xhi)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([v["label"] for v in rows][::-1], fontsize=7)
    for t, v in zip(ax.get_yticklabels(), rows[::-1]):
        t.set_color(group_col[v["group"]])
    mf = float(np.median(base["scorer"].molf))
    ax.axvline(mf, color=ink2, lw=1, ls="--")
    ax.text(mf, -0.9, " molecule-specific energy (median)", color=ink2, fontsize=7, va="top")
    ax.axvline(0.0, color=ink2, lw=1)
    ax.set_ylim(-1.6, len(rows) + 2.6)
    ax.set_xlabel("apex over the molecule (meV): filled = median at the force minimum, bar = deepest there,\nopen = median at the closest "
                  "plane (< = beyond the axis)", color=ink2, fontsize=8)
    ax.set_title(f"one data set, many readings (R5); right: chi^2 above the tail-term fit\n(faded: more than {yard:.0f} above it, the sub-grid sd of (b))",
                 color=ink, fontsize=9.5, loc="left")
    ax.legend([Line2D([], [], color=c, lw=6) for c in group_col.values()], list(group_name.values()), fontsize=7, frameon=False, ncol=2,
              loc="upper left")
    for a in axes[1]:
        a.grid(True, color=grid, lw=0.8)
        a.set_axisbelow(True)
        for side in ("top", "right"):
            a.spines[side].set_visible(False)
        a.tick_params(colors=ink2, labelsize=8)
    fig.suptitle("The plan's split on the real CoPc volume: the 3-7.5 A signal is an on-axis r^-6 point plus a weak off-axis term, and chi^2 "
                 "cannot say how much of the point is apex.\nMaps: molecule outlined by the -20 meV contour, atoms placed from the current, "
                 "x = deepest pixel at the force minimum", color=ink, fontsize=11, x=0.01, ha="left")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110)
    plt.close(fig)
    log(f"\nfigure: {path}")


def real_part(log, twins=None, figure_path=REAL_FIGURE_PATH, save=None):
    t_start = time.time()
    log("REAL. The study's split on the real volume (reference.npz df_raw - substrate_df, every 8th pixel, weighted by its pixel_noise_hz), "
        "atoms placed from the current by locate_molecule")
    vol = real_volume()
    lat = vol["z"]
    win = (lat >= MAIN[0]) & (lat <= MAIN[1])
    log(f"   pixel noise in 3-7.5 A {vol['pixel_noise_hz'][win].min():.3f}-{vol['pixel_noise_hz'][win].max():.3f} Hz; largest |df_raw - corner mean| in the "
        f"window {vol['window_contrast']:.3f} Hz; contrast of the smoothed df by height " + ", ".join(f"{z:.2f} A {c:.3f}" for z, c in vol["contrast_by_height"].items())
        + " Hz (twins' tip body alone: 0.30 at 3 A)")
    log("   corner squares against each other (smoothed df; a tilt the per-height constant does not remove): " + ", ".join(f"{z:.2f} A {c:.4f}" for z, c in vol["corner_spread"].items()) + " Hz")
    log("\nR0. Placement")
    places = real_placements(log)

    log("\nR1. The plan's split at the placement (Fitter.realization, as the twins' noise-free case: both of check_twin's starts, all windows, "
        "tail and tied forms, fixed-tail bracket fits, g profile)")
    base = real_split(vol, places[0], True, log)
    fits, summ, scorer, fitter = base["fits"], base["summ"], base["scorer"], base["fitter"]
    sigma = base["sigma"]
    pm = fits[("plain", MAIN)][0]
    prob = fitter.problem(base["case"].data, sigma, MAIN)
    # more starts than the study's two: does any reach a lower optimum?
    extra = [run_fit(prob, np.r_[1e5, r, h, 0.0, 0.0], 10 + i) for i, (r, h) in enumerate(REAL_EXTRA_STARTS)]
    better = [f for f in extra if f.chi2 < pm.chi2 - 1e-3 * max(1.0, pm.red)]
    same = [f for f in extra if abs(f.chi2 - pm.chi2) <= 1e-3 * pm.chi2]
    log(f"   {len(REAL_EXTRA_STARTS)} more starts (R 1-25 A, h0 3 or 9 A): {len(same)} reach the same chi^2, {len(better)} a lower one"
        + (f" (best {min(f.chi2 for f in better):.1f})" if better else "") + f"; the others end at chi^2 " + ", ".join(f"{f.chi2:.0f}" for f in extra if f not in same))
    c = c_form(pm.p)
    e0 = scorer.estimate(pm, max(1.0, pm.red))
    mol0 = scorer.mol0
    mask_r = vol["molecule_mask"]
    log(f"   plain split, 3-7.5 A: C {c[0]:.4g} meV A^3 (K = C R^3 = {pm.p[0]:.4g} meV A^6 = {pm.p[0] / 1e3:.1f} eV A^6), R {pm.p[1]:.2f} A"
        f"{' (on its lower bound 0.2 A: the sphere has shrunk to a point r^-6 source)' if pm.p[1] <= SPHERE_LO[1] + 1e-3 else ''}, h0 {pm.p[2]:.2f} A "
        f"(the sphere's centre {pm.p[2] + pm.p[1]:.2f} A above the molecule plane at z = 0), offset ({pm.p[3]:+.2f}, {pm.p[4]:+.2f}) A")
    log(f"      sd (linearised, x max(1, chi2/dof)): K {fmt_sd(pm, 0) / 1e3:.1f} eV A^6, R {fmt_sd(pm, 1):.3f}, h0 {fmt_sd(pm, 2):.3f}, offset {fmt_sd(pm, 3):.3f} / {fmt_sd(pm, 4):.3f} A")
    log(f"      chi^2 {pm.chi2:.1f} over {pm.n} values, dof {pm.dof}: chi^2/dof {pm.red:.3f} (twins under the real pixel noise, 3-7.5 A, seed 0: sphere a=0 1.009, "
        f"pyramid a=0 1.264, pyramid a=1 1.254, sphere a=1 1.022); the data alone (column means removed) {float(prob.d.ravel() @ prob.d.ravel()):.0f}")
    s0 = summ["plain"]["score0"]
    log(f"      apex at the closest plane over the molecule ({base['case'].over.mean():.0%} of the frame): deepest {s0['deepest']:.1f} meV, median {s0['median']:.1f}, "
        f"mean {e0['mean0']:.1f} (sd {e0['mean0_sd']:.1f}); median pixel sd {np.median(e0['s0']):.1f} meV; at each pixel's force minimum: deepest "
        f"{summ['plain']['scoref']['deepest']:.1f}, median {summ['plain']['scoref']['median']:.1f}")
    log(f"      molecule-specific energy (reference.npz energy) over the same pixels: deepest {mol0.min():.1f}, median {np.median(mol0):.1f}, mean {mol0.mean():.1f} meV; "
        f"the sphere takes {np.mean(mol0 - e0['a0']) / mol0.mean():.0%} of the mean, the apex keeps {e0['mean0'] / mol0.mean():.0%}")
    zf = lat[vol["kmin"][mask_r]]
    log(f"      at each pixel's force minimum (where the plan scores the apex; below it the CO tilts): molecule-specific energy deepest "
        f"{scorer.molf.min():.1f}, median {np.median(scorer.molf):.1f} meV; the force minimum lies above the closest plane on {np.mean(zf > 0):.0%} of the "
        f"molecule's pixels (median {np.median(zf):.2f} A, 90th percentile {np.percentile(zf, 90):.2f}, highest {zf.max():.2f}; the twins: median 0.00-0.14 A), "
        f"so the closest plane lies below the force minimum, where the CO tilts")
    log("      " + REAL_COMPARE)
    # full-frame maps for the sites and the figure
    full_case = RealCase(base["body"], vol, np.ones_like(vol["molecule_mask"]), "real, full frame")
    fscorer = Scorer(full_case)
    shape = vol["molecule_mask"].shape
    amap_plain = (full_case.mol_e0.ravel() - fscorer.sphere(pm.p[:5])[0]).reshape(shape)
    pt = fits[("tail", MAIN)][0]
    amap_tail = (full_case.mol_e0.ravel() - fscorer.sphere(pt.p[:5])[0]).reshape(shape)
    x, y, (_, _, ang) = vol["x"], vol["y"], places[0][1:]
    mask = vol["molecule_mask"]
    sites, prof = real_sites(amap_plain, base["mol"], x, y, ang)
    sites_m, prof_m = real_sites(vol["energy"][:, :, 0], base["mol"], x, y, ang)
    deep = deepest_site(amap_plain, mask, base["mol"], x, y, ang)
    log(f"      deepest apex pixel at ({deep[3][0]:.1f}, {deep[3][1]:.1f}): {deep[0]:.1f} meV, {deep[1]:.2f} A from the cobalt, {deep[2]:+.0f} deg from the nearest arm "
        f"(0: along an arm through the pyrrole N; +-45: a diagonal through the aza N)")
    order = ("Co", "pocket r1.4", "N_pyrrole", "pocket r2.4", "C_N", "N_aza", "C_C", "C_H", "H")
    log("      apex at the sites (nearest pixel, class mean; meV), plain split | molecule-specific energy: " + "; ".join(f"{k} {sites[k]:.1f} | {sites_m[k]:.1f}" for k in order))
    log("      profile from the cobalt, r = " + "/".join(f"{r:g}" for r in REAL_SITE_PROFILE) + " A:  arms " + " ".join(f"{v:.1f}" for v in prof["arm"])
        + ";  diagonals " + " ".join(f"{v:.1f}" for v in prof["diagonal"]))
    log("      the same for the molecule-specific energy:      arms " + " ".join(f"{v:.1f}" for v in prof_m["arm"]) + ";  diagonals " + " ".join(f"{v:.1f}" for v in prof_m["diagonal"]))
    # the radius profile
    rp = r_profile(prob, pm.p, scorer)
    log("   the plain fit with R held (K, h0, offset free): R / chi^2 above the best / h0 / C / apex deepest, median, mean over the molecule (meV)")
    for q in rp:
        log(f"      R {q['r']:5.1f}  {q['chi2'] - pm.chi2:+9.1f}  h0 {q['p'][2]:5.2f}  C {q['p'][0] / q['r'] ** 3:10.4g}  apex {q['deepest']:7.1f} {q['median']:7.1f} {q['mean']:7.1f}")
    # the same fit on reference.py's smoothed df
    prob_s = fitter.problem(vol["data_smooth"], sigma * REAL_SMOOTH_NOISE, MAIN)
    fs = distinct([run_fit(prob_s, np.array(s, float), i) for i, s in enumerate((pm.p,) + SPHERE_STARTS)])[0]
    es = scorer.estimate(fs, max(1.0, fs.red))
    log(f"   check: the same fit on reference.py's 5 x 5-smoothed df (noise / 5): {fmt_p(fs.p)}, chi^2/dof {fs.red:.2f}; apex deepest "
        f"{es['a0'].min():.1f}, median {np.median(es['a0']):.1f} meV")

    log("\nR2. The bands across windows and starts (band(), summarize(); widths are medians over the molecule's pixels)")
    log("   window   fit (plain form, best of its starts)                        chi2/dof  distinct  accepted  5-7.5 excess  apex deepest  median   mean (sd)")
    for w in BAND_WINDOWS:
        o = summ["plain"]["windows"][w]
        log(f"   {w[0]:g}-{w[1]:g}{'':<5s}{fmt_p(o['p']):<60s} {o['red']:8.3f}  {o['n_distinct']:8d}  {str(o['accept']):>8s}  {o['common']:12.1f}  "
            f"{o['score0']['deepest']:12.1f} {o['score0']['median']:7.1f}  {o['mean0']:6.1f} ({o['mean0_sd']:.1f})")
    bands = {}
    for which in BANDS:
        b, n, used = band(scorer, fits, "plain", which)
        bands[which] = (b, n, used)
        for kind in ("E", "S"):
            lo, hi = b["a0"][kind]
            log(f"   '{which}' {kind}: {n} fits from windows {', '.join(f'{a:g}-{c:g}' for a, c in used)}; width median {np.median(hi - lo):.1f} meV "
                f"(10-90%: {np.percentile(hi - lo, 10):.1f}-{np.percentile(hi - lo, 90):.1f}); lower edge deepest {lo.min():.1f}, median {np.median(lo):.1f}; "
                f"upper edge deepest {hi.min():.1f}, median {np.median(hi):.1f}")
    br = summ["bracket"]
    blh = real_bracket(scorer, fits, summ)
    lo, hi = blh["a0"]
    log(f"   'bracket': threshold T = {br['threshold']:.1f}; fixed tails (C6 x C6_MAX = {true_c6(base['body'].spec)[1] / 1e3:.1f} eV A^6 at g): "
        + "; ".join(f"{fr:g}x g {g:g}: dchi2 {v['dchi2']:+.1f} {'kept' if v['accept'] else 'excluded'}" for (fr, g), v in br["fixed"].items()))
    log(f"      width median {np.median(hi - lo):.1f} meV (10-90%: {np.percentile(hi - lo, 10):.1f}-{np.percentile(hi - lo, 90):.1f}); lower edge deepest {lo.min():.1f}, "
        f"median {np.median(lo):.1f}; upper edge deepest {hi.min():.1f}, median {np.median(hi):.1f}")
    for (fr, g), v in br["fixed"].items():
        f = fits[("fixed", fr, g)][0]
        e = scorer.estimate(f, max(1.0, f.red))
        log(f"      fixed tail {fr:g}x g {g:g}: {fmt_p(f.p)}  chi2/dof {f.red:.3f}  apex deepest {e['a0'].min():.1f}, median {np.median(e['a0']):.1f}")
    log("   the tail form's bands: " + "; ".join(f"'{wh}' S width {summ['tail']['band'][wh]['a0']['S']['width']:.1f} meV" for wh in BANDS))

    log("\nR3. The tail diagnostics and the split with the tail term")
    d = summ["diag"]
    ot, oti = summ["tail"], summ["tied"]
    pt = fits[("tail", MAIN)][0]
    ptied = fits[("tied", MAIN)][0]
    et = scorer.estimate(pt, max(1.0, pt.red))
    log(f"   (a)  chi^2 on 5-7.5 A of the 3-7.5 fit above the best there: {d['common']:.1f} (fires above DELTA_5 x max(1, chi2/dof) = "
        f"{DELTA[5] * max(1.0, fits[('plain', COMMON)][0].red):.1f}; divided by max(1, chi2/dof on 5-7.5 A) {d['common'] / max(1.0, fits[('plain', COMMON)][0].red):.1f} "
        f"against {A_PLANES:g}, the height-correlated ('planes') threshold the null calibration (--part null) sets)")
    log(f"   (a') Hausman z, 3-7.5 against 4-7.5: {d['window_z']:+.2f} (difference {d['window_d']:+.1f} meV; fires at |z| > {Z_WINDOW:g}; fired on 1 of 150 twin tail draws)")
    log(f"   (b)  chi^2 drop from the free-g tail term: {d['dchi2']:.1f} (threshold {DCHI2_TAIL:g}); divided by chi2/dof {d['dchi2'] / max(1.0, pm.red):.1f}")
    log(f"   (b') the same with g tied at {G_TIED:g} A: {d['dchi2_tied']:.1f} (threshold {DCHI2_TIED:g})")
    log(f"   (c)  lateral sharpness z: {d['lateral_z']:+.1f} (threshold {Z_LATERAL:g}; fired on every twin under 'planes' noise and on the pyramid without a tail: useless)")
    log(f"   tail term, g free: {fmt_p(pt.p)}; C6 {pt.p[5] / 1e3:.2f} +- {fmt_sd(pt, 5) / 1e3:.2f} eV A^6, g {pt.p[6]:.2f} +- {fmt_sd(pt, 6):.2f} A"
        f"{' (on a bound)' if pt.p[6] <= TAIL_LO[1] + 1e-3 or pt.p[6] >= TAIL_HI[1] - 1e-3 else ''}; chi^2/dof {pt.red:.3f}; "
        f"{ot['n_near']} distinct optima within DELTA (mean apex {', '.join(f'{v:.1f}' for v in ot['near_mean0'])} meV)")
    log(f"      apex with the tail term (tail kept in the apex): deepest {ot['score0']['deepest']:.1f}, median {ot['score0']['median']:.1f}, mean {et['mean0']:.1f} "
        f"(sd {et['mean0_sd']:.1f}) meV; at the force minimum deepest {ot['scoref']['deepest']:.1f}, median {ot['scoref']['median']:.1f}")
    log(f"   tail term, g tied at {G_TIED:g} A: {fmt_p(ptied.p)}; C6 {ptied.p[5] / 1e3:.2f} +- {fmt_sd(ptied, 5) / 1e3:.2f} eV A^6; apex deepest "
        f"{oti['score0']['deepest']:.1f}, median {oti['score0']['median']:.1f} meV")
    log("   profile over the apex height g (tied fits, chi^2 above the profile's minimum / C6 eV A^6 / apex deepest, median meV):")
    prof_g = []
    for g, f in fits["profile"]:
        e = scorer.estimate(f, 1.0)
        prof_g.append((g, f.chi2, f.p[5], float(e["a0"].min()), float(np.median(e["a0"])), f.p[:5].copy()))
    m = min(q[1] for q in prof_g)
    log("      " + "; ".join(f"g {g:g}: {c2 - m:+.1f} / {c6 / 1e3:.1f} / {dp:.1f}, {md:.1f} (R {p[1]:.2f})" for g, c2, c6, dp, md, p in prof_g))
    sites_t, prof_t = real_sites(amap_tail, base["mol"], x, y, ang)
    deep_t = deepest_site(amap_tail, mask, base["mol"], x, y, ang)
    log(f"      tail-term apex map: deepest pixel {deep_t[0]:.1f} meV at {deep_t[1]:.2f} A from the cobalt, {deep_t[2]:+.0f} deg from an arm; sites: "
        + "; ".join(f"{k} {sites_t[k]:.1f}" for k in order))

    log("\n   the placement's spread: the split repeated at the extremes (main, 4-7.5 and 5-7.5 A windows; diagnostics as above)")
    log("   placement                                       x       y     angle | plain: chi2/dof  C        R     h0   offset         apex deepest median | "
        "tail: C6 eV A^6  g    dchi2 (b) (b')  apex deepest median | (a)   (a')")
    rows = [base]
    for pl in places[1:]:
        rows.append(real_split(vol, pl, False, log))
    for rr in rows:
        s, fp, ft = rr["summ"], rr["fits"][("plain", MAIN)][0], rr["fits"][("tail", MAIN)][0]
        cc = c_form(fp.p)
        log(f"   {rr['label']:<44s} {rr['placement'][0]:7.3f} {rr['placement'][1]:7.3f} {rr['placement'][2]:6.2f} | {fp.red:8.4f} {cc[0]:9.4g} {fp.p[1]:5.2f} {fp.p[2]:5.2f} "
            f"({fp.p[3]:+.2f},{fp.p[4]:+.2f})  {s['plain']['score0']['deepest']:7.1f} {s['plain']['score0']['median']:7.1f} | {ft.p[5] / 1e3:8.2f} {ft.p[6]:5.2f} "
            f"{s['diag']['dchi2']:9.1f} {s['diag']['dchi2_tied']:5.1f}  {s['tail']['score0']['deepest']:7.1f} {s['tail']['score0']['median']:7.1f} | "
            f"{s['diag']['common']:5.1f} {s['diag']['window_z']:+5.2f}")
    sp = np.array([[rr["summ"]["plain"]["score0"]["deepest"], rr["summ"]["plain"]["score0"]["median"], rr["summ"]["diag"]["dchi2"],
                    rr["summ"]["tail"]["score0"]["deepest"], rr["summ"]["tail"]["score0"]["median"]] for rr in rows])
    t0 = time.time()
    scan = tail_shift_scan(base)
    c2 = np.array([f.chi2 for _, _, f in scan])
    ib = int(np.argmin(c2))
    st = sorted({dx for dx, _, _ in scan})
    log(f"   the tail-term fit with the molecule moved by (dx, dy) from the placement ({time.time() - t0:.0f} s): chi^2 above the placement's "
        f"(rows dy = {', '.join(f'{v:+.1f}' for v in st)} A; columns dx the same):")
    for dy in st:
        log("      dy " + f"{dy:+.1f}: " + " ".join(f"{f.chi2 - pt.chi2:+8.1f}" for dx, dy_, f in scan if dy_ == dy))
    fb = scan[ib][2]
    log(f"      lowest at ({scan[ib][0]:+.1f}, {scan[ib][1]:+.1f}) A: chi^2 {fb.chi2 - pt.chi2:+.1f}, C6 {fb.p[5] / 1e3:.1f} eV A^6, g {fb.p[6]:.2f} A")
    log(f"   range over the placements: plain apex deepest {sp[:, 0].min():.1f} to {sp[:, 0].max():.1f}, median {sp[:, 1].min():.1f} to {sp[:, 1].max():.1f}; "
        f"(b) {sp[:, 2].min():.1f} to {sp[:, 2].max():.1f}; tail apex deepest {sp[:, 3].min():.1f} to {sp[:, 3].max():.1f}, median {sp[:, 4].min():.1f} to {sp[:, 4].max():.1f} meV")

    real_vals = {"red chi2 (3-7.5)": pm.red, "R (A)": pm.p[1], "centre h0 + R (A)": pm.p[2] + pm.p[1], "(a) 5-7.5 excess": d["common"], "(a') z": d["window_z"],
                 "(b) dchi2": d["dchi2"], "(b') dchi2": d["dchi2_tied"], "(c) z": d["lateral_z"]}
    rel = np.array([summ["plain"]["windows"][w]["mean0"] - summ["plain"]["windows"][MAIN]["mean0"] for w in BAND_WINDOWS])
    rel_sd = np.array([math.hypot(summ["plain"]["windows"][w]["mean0_sd"], summ["plain"]["windows"][MAIN]["mean0_sd"]) if w != MAIN else 0.0 for w in BAND_WINDOWS])
    curves = {}
    if twins:
        with open(twins, "rb") as f:
            saved = pickle.load(f)
        log(f"\n   the real values against the twins' calibration ({twins}):")
        twin_table(saved, real_vals, log)
        curves = window_curves(saved)
        log("   mean apex over the molecule, window minus 3-7.5 A (meV), plain form: windows " + ", ".join(f"{a:g}-{b:g}" for a, b in BAND_WINDOWS))
        log(f"      {'real':<22s} " + " ".join(f"{v:+8.1f}" for v in rel) + "   (sd " + " ".join(f"{v:.1f}" for v in rel_sd) + ")")
        for (b_, al), cv in sorted(curves.items()):
            log(f"      {b_ + ' a=' + format(al, 'g'):<22s} " + " ".join(f"{v:+8.1f}" for v in cv["mean"]) + "   noise-free " + " ".join(f"{v:+.1f}" for v in cv["free"])
                + f"   (3-7.5 estimate {cv['est_main']:.1f}, true mean apex {cv['true_mean']:.1f})")
    else:
        log("\n   (no twin pickle given (--twins): the twins' calibration is not printed and the figure shows the real curve only)")

    log("\nR4. Is the misfit noise? Where does it live? (main window, plain fit at the placement; residual in units of the pixel noise)")
    sub_mask = mask[base["body"].sub]
    xs_c, ys_c = vol["x"][base["body"].sub[1]], vol["y"][base["body"].sub[0]]
    w_plain = residual_where(base["resid"]["r"], base["resid"]["z"], sub_mask, xs_c, ys_c, base["n_side"])
    r_tail = prob.fun(pt.p).reshape(len(xs_c), -1)
    w_tail = residual_where(r_tail, base["resid"]["z"], sub_mask, xs_c, ys_c, base["n_side"])
    zr = base["resid"]["z"]
    nc = vol["noise_check"]
    log("   reference.py's pixel-noise estimator (df_raw minus its 5 x 5 mean) over the molecule and over the frame, relative to its value in the "
        "15-pixel corners (= pixel_noise_hz), by height: " + "; ".join(f"{z:.2f}: {m / c0:.2f} / {f / c0:.2f}" for z, c0, m, f in
                                                                       list(zip(nc["z"], nc["corners"], nc["molecule"], nc["frame"]))[::3]))
    sf = np.array(sigma, float)
    sf[win] = nc["frame"]
    pf = fitter.problem(base["case"].data, sf, MAIN)
    fpf = distinct([run_fit(pf, np.array(s_, float), i) for i, s_ in enumerate((pm.p,) + SPHERE_STARTS)])[0]
    ftf = distinct([run_fit(pf, pt.p, 0, linear_init=False), run_fit(pf, np.r_[fpf.p, 0.0, 3.5], 1)])[0]
    epf, etf = scorer.estimate(fpf, max(1.0, fpf.red)), scorer.estimate(ftf, max(1.0, ftf.red))
    log(f"   the main-window fits weighted by that frame-wide estimate (at the window's heights) instead of pixel_noise_hz: plain {fmt_p(fpf.p)}, "
        f"chi^2/dof {fpf.red:.3f}, apex deepest {epf['a0'].min():.1f}, median {np.median(epf['a0']):.1f}; tail term {fmt_p(ftf.p)}, chi^2/dof {ftf.red:.3f}, "
        f"chi^2 drop {fpf.chi2 - ftf.chi2:.1f}, apex deepest {etf['a0'].min():.1f}, median {np.median(etf['a0']):.1f} meV")
    rs = prob_s.fun(fs.p).reshape(len(xs_c), -1)
    log(f"   the smoothed-df fit (noise / 5): chi^2 per value {np.mean(rs * rs):.2f}; by height " + ", ".join(f"{z:.2f}: {v:.2f}" for z, v in list(zip(zr, (rs * rs).mean(axis=0)))[::3])
        + " (white noise through the 5 x 5 mean: 1)")
    for name, w in (("plain", w_plain), ("tail term", w_tail)):
        log(f"   {name}: chi^2 per value over the molecule's columns {w['on']:.2f}, off it {w['off']:.2f} (molecule {w['frac_on']:.0%} of the columns, "
            f"{w['share_on']:.0%} of chi^2); a plane in (x, y) per height would remove {w['tilt']:.1%} of chi^2; lag-1 lateral correlation (0.8 A) "
            f"median over heights {np.median(w['lag1']):+.2f} (white noise about 0)")
        log("      by height (z: chi^2 per value, lateral correlation): " + "; ".join(f"{z:.2f}: {v:.2f}, {c:+.2f}" for z, v, c in zip(zr, w["per_h"], w["lag1"])))
        log(f"      lag-1 correlation along x (rows: the fast scan) median {np.median(w['lag_x']):+.2f}, along y {np.median(w['lag_y']):+.2f}; per-column chi^2 per value "
            f"10/50/90/99th percentiles {' / '.join(f'{q:.2f}' for q in w['pct'])}")
        log("      worst columns (x, y, chi^2 per value): " + "; ".join(f"({a:.1f}, {b:.1f}) {v:.1f}" for a, b, v in w["top"]))

    sens = real_sensitivity(base, vol, log)
    # maps at each pixel's force minimum (full frame) for three labels of the same data
    cb = sens["co_best"]["stats"]
    pmap = lambda p5: (full_case.mol_ef.ravel() - fscorer.sphere(p5)[2]).reshape(shape)   # noqa: E731
    fmap_plain, fmap_tail = pmap(pm.p[:5]), pmap(pt.p[:5])
    fmap_co = pmap(cb["p"][:5]) - point_energy(fscorer, cb["metal"][0], cb["metal"][1])[1].reshape(shape)
    log("\n   R5g. Sites at each pixel's force minimum (nearest pixel, class mean; meV): plain split | physical CO (" + cb["label"] + ") | tail term (point = apex) "
        "| molecule-specific energy")
    fsites = [real_sites(mp, base["mol"], x, y, ang)[0] for mp in (fmap_plain, fmap_co, fmap_tail, full_case.mol_ef.reshape(shape))]
    log("      " + "; ".join(f"{k} " + " | ".join(f"{fs[k]:.1f}" for fs in fsites) for k in order))
    fdeep = [deepest_site(mp, mask, base["mol"], x, y, ang) for mp in (fmap_plain, fmap_co, fmap_tail)]
    log("      deepest pixel at the force minimum: " + "; ".join(f"{lab} {d_[0]:.1f} meV, {d_[1]:.2f} A from the cobalt" for lab, d_ in
                                                                zip(("plain", "physical CO", "tail term"), fdeep)))
    maps = ((f"plain split: all of the 3-7.5 A signal is tip body (chi^2 {pm.chi2 - pt.chi2:+.0f})", fmap_plain, fdeep[0]),
            (f"physical CO kept in the apex, metal point behind it is body ({cb['label']}; chi^2 {cb['dchi2']:+.0f})", fmap_co, fdeep[1]),
            ("tail term: the whole on-axis r^-6 point is apex (chi^2 0)", fmap_tail, fdeep[2]))
    real_figure(base, maps, curves, rel, rel_sd, {"plain split": (zr, w_plain["per_h"], "-"), "with the tail term": (zr, w_tail["per_h"], "--")}, sens,
                figure_path, log)
    if save:
        with open(save, "wb") as f:
            pickle.dump(dict(places=places, summ=[(rr["label"], rr["summ"]) for rr in rows], amap_plain=amap_plain.astype(np.float32),
                             amap_tail=amap_tail.astype(np.float32), fmap_plain=fmap_plain.astype(np.float32), fmap_tail=fmap_tail.astype(np.float32),
                             fmap_co=fmap_co.astype(np.float32), rel=rel, rel_sd=rel_sd, misfit=(w_plain, w_tail), rprofile=rp, sens=sens), f)
    log("\n" + REAL_FINDINGS)
    m = peak_mb()
    log(f"\nwall {time.time() - t_start:.0f} s; peak memory {m[0]:.0f} MB")


REAL_FINDINGS = """REAL_FINDINGS (the real volume: one data set, no seeds, so the numbers above are reproducible. Apex values are medians and
deepest pixels over reference.npz's molecule mask, at each pixel's force minimum first (where the plan scores the apex; below it the
CO tilts), at the closest plane second. On the real data the force minimum lies 0.72 A above the closest plane at the median pixel
(73% of pixels above; the twins 0.00-0.14 A), so closest-plane values lie below the force minimum, where the CO tilts.)

R1  The plan's split as written (sphere, unit weights, free offset, 3-7.5 A) finds no tip body on the real data. From every start
    (2 + 8) the sphere shrinks to its lower bound R = 0.2 A: a point r^-6 source, K = C R^3 = 81.6 eV A^6 (linearised sd 3.1; over 16
    disjoint pixel sub-grids sd 7.1, range 66.5-90.9, R on its bound in 13 of 16), centred 3.95 A above the molecule plane at the
    closest plane, offset (-0.20, +0.60) A. Holding R costs chi^2 +7 at 1 A, +53 at 2 A, +418 at 4 A, +1129 at 6 A: the real window
    signal falls faster than any sphere of R >= 2 A allows (contrast 0.53 Hz at 3.1 A, 0.105 at 5.4 A, 0.047 at 7 A; the twins' body
    alone 0.30, 0.10, 0.03-0.04). The point takes all the attraction (171% of the molecule-specific energy over the molecule at the
    closest plane) and leaves no attractive apex: at the force minimum median +6.0 meV, deepest -5.2 (sub-grids: median +5.1 to +7.5;
    sites +4..+11, flat); at the closest plane median +42.5, mean +41.0. The +42 comes from the point's own energy, which grows
    steeply below the force minimum (median -100.6 meV at the closest plane against -45.9 at the force minimum, R5a) while the
    molecule-specific energy deepens only from -43.2 to -54.0; its size rests on extrapolating an undamped r^-6 point down to 4 A (a
    reviewer's check, rerun here: Becke-Johnson damping of radius 3.5-4.3 A would make the point 17-38 meV weaker there), but no
    reading leaves attraction. Piece 8's prediction (30-45 meV
    left for the apex) fails: it assumed a sphere-like body (R 4-20 A, gap 5-10 A), which these data reject. The smoothed df gives the
    same point and apex; the placement extremes (closest plane alone; the 2 A plane, 0.42 A away; angles 26.39-27.07 deg) move the
    plain apex by 0.7 meV at most. A tip-body offset that drifts linearly with height (two more parameters, a reviewer's check rerun
    here) lowers chi^2 by only 37 and leaves the apex unchanged (+5.7 at the force minimum).

R2  The bands do not help. All six windows end on R = 0.2, and the 2 A window agrees with 3-7.5 (mean apex +44.6 against +41.0,
    closest plane), as on the alpha = 1 twins (+0.6..3.1 meV apart) and unlike alpha 0-0.5 (+46..285). 'accepted' keeps only the
    5-7.5 window (the 3-7.5 fit exceeds the best there by 37.8 against 15.8), whose own uncertainty is large (mean apex sd 36.5 meV),
    so 'accepted' S and 'bracket' are 246 meV wide (median; -78 to +167 at the median pixel). 'bracket' keeps all six fixed tails:
    its threshold chi^2 - dof = 6873 is the plain fit's own excess, and every fixed tail LOWERS chi^2 (by 48 to 807). 'plan' E (the
    six windows' estimates, no statistical width) is 34 meV wide and repulsive at the median pixel (+14 to +48, closest plane).

R3  The diagnostics fire. (a) 37.8, or 26.5 after dividing by chi2/dof on 5-7.5 A, above the height-correlated threshold A_PLANES = 22
    (null calibration: 1 of 60 tail-free 'planes' draws above it; the alpha >= 0.5 pyramid twins 4-5 of 5). (b), the study's chosen
    diagnostic: chi^2 drop 1258 (sub-grids 727-1343) against 11.8, but its size depends on the point's element weights (R5d), so it
    says that an on-axis r^-6 term is there, not how strong. (a') is silent (z +2.0), as on 149 of 150 tail draws of the twins; (c)
    gives 60.7 and is as useless as on the twins. chi^2/dof 1.41 is above every twin's (0.95-1.28; see R4).
    Against the twins' calibration (descriptive: the twins do not reach the real regime, and how a statistic depends on alpha
    differs between the two bodies, so no alpha is read off): the window statistics (a) and (a') fall inside the alpha 0.5-1 twins'
    ranges; R on its bound only happens on the sphere at alpha 1; the sphere's centre (3.95 A), (b), (b') and chi^2/dof lie beyond
    every twin. Window start: 2-7.5 differs from 3-7.5 by +3.6 meV (twins: alpha 0 +230..285, 0.5 +46..51, 0.75 +14..17, 1
    +0.6..3.1), and 4-7.5 and 5-10 are deeper by 15 +- 8 and 27 +- 16 meV (alpha 1: 3-6 and 6-9).
    The tail term (g free): C6 50.6 eV A^6 at g 3.52 A, inside its bounds, with a clear minimum in the g profile (chi^2 +36 at 3.3 A,
    +138 at 4.0, +221 at 3.0). The linearised sds (2.2 eV A^6, 0.05 A) are 2.5 times too small: over the 16 sub-grids C6 48.4 +- 5.4
    (41-61) and g 3.48 +- 0.12 (3.32-3.73) (R5e). The point sits where the current puts the molecule: moving the molecule 0.2 A costs
    chi^2 +5 to +226, and a second free sphere in its place settles on the apex axis by itself (0.1 A, R5c). The sphere beside it is
    weak (K 34 eV A^6) and 5.2 A off the axis, on its +5 A offset bound.

R4  The misfit is beyond noise, but not far: chi^2/dof 1.41 with pixel_noise_hz, 1.33 with the tail term, in two parts.
    (i) 6.1-7.5 A: chi^2 per value 1.44-1.76, laterally almost white (lag-1 +0.12), untouched by the tail term. Mostly the noise
    itself: reference.py's estimator over the frame gives 1.16-1.27 times pixel_noise_hz there (1.29-1.33 over the molecule; the
    corner squares are quieter). Weighted by the frame-wide estimate the plain fit has chi^2/dof 1.18, the tail fit 1.11 (drop 1180),
    with the same parameters and apex.
    (ii) 3-4.4 A: 1.66 at 3.1 A falling to 1.0 at 4.7 A, laterally correlated (lag-1 +0.32), a little more over the molecule than off
    it (1.46 against 1.29 over the window), no tilt (a plane per height removes 0.6%); on the smoothed df chi^2 per value is 14.6 at
    3.1 A. Structure the point cannot follow; the tail term halves the excess there (1.33 at 3.1 A).
    So no sphere of R >= 2 A comes close: the 3-7.5 A signal is not a sphere. It is dominated by an on-axis r^-6 source plus a weak,
    broad, off-axis term.

R5  What the tail-term apex depends on.
    (a) The label. The tail form is the sphere plus a second body term with R -> 0 at zero offset: the same model (to 1e-8) whichever
    part the point is assigned to, so the chi^2 drop, the well-defined g and C6 and the point's position say nothing about whether it
    is apex or tip body. The point's own energy is -45.9 meV at the force minimum (median; -100.6 at the closest plane). Counted as
    apex: -34.2 median, -66.5 deepest (closest plane -41.7 / -84.9); counted as tip body: +10.2 / -3.2 (+55.3 / -3.2); half and half:
    -12.2 / -28.4. Same chi^2. The only argument for the apex label is physical: g 3.5 A is where a CO's oxygen would sit; that is a
    prior (the absolute height is not known), not a test.
    (b) A physical CO. C6 = 50.6 per atom is 1.7 times the free-atom (Tkatchenko-Scheffler) CO molecule (29.4), 1.4 times O + C as
    separate atoms (35.4) and twice the twins' UFF x2 O-only tail (25.1); UFF x2 is itself about twice the free-atom O. Holding the CO
    at 25-35 eV A^6 at g_CO 2.8-3.7 A (kept in the apex) with a free on-axis metal point 1.5-5 A behind it (tip body): 5 of 12 fits
    come within 185 (the sub-grid sd of (b)) of the tail-term fit's chi^2, two of them below it (CO 25 and 30 at g 3.1: -29 and -56).
    Their apex: force minimum median -15.1 to -29.3, deepest -33.0 to -58.1 (closest plane median -3.1 to -34.7, deepest -31.7 to
    -72.6).
    (c) The body's freedom. The tail solution needs the second attractor 5-8 A off the axis (a double or one-sided tip): with the
    sphere's offset boxed to +-2 A chi^2 rises by 576 (C6 23.0, g 2.97; apex -26.8 / -51.5), to +-1 A by 831 (C6 4.8, g on its 2 A
    bound; -14.5 / -31.0). With more freedom the force-minimum median holds: +-12 A, chi^2 -91, C6 60.6, g 3.67: -35.3 / -70.2; two
    free spheres, chi^2 -121, the small one on the axis (K 65.5 eV A^6, centre 3.74 A up): -36.2 / -72.9. The closest-plane deepest
    pixel does not hold: -84.9 (study), -92.1 (+-12 A), -96.3 (two spheres).
    (d) The point's element weights. (b) is 1258 with unit weights, 356 with free-atom CO ratios (H : C : N 0.37 : 1 : 0.73) and a
    Co as weak as a C, 1035 with the Co at 0, 741 with the twins' UFF x2 ratios, 13 with H at half weight, and 0 with the free atom's
    Co (2.6 times C): then no two-source solution beats the plain split. When it does, the apex hardly moves (-33.3 to -34.2 force
    minimum median); whether it wins depends on these choices. The data prefer H about as strong as C and a light centre, which is
    not the footprint of free-atom dispersion.
    (e) Sub-grids (16 disjoint every-8th-pixel grids, independent pixel noise): the linearised sds of K, the offsets, C6 and g are
    1.7-2.6 times too small; those of the mean apex are right (ratio 1.0-1.1). Medians at the force minimum: plain +6.2 +- 0.6, tail
    term -34.8 +- 0.7 (-35.7 to -32.8), point as body +9.6 +- 0.9; (b) 1072 +- 185.
    (f) The pattern. Over the molecule the tail-term apex is 0.79 x the molecule-specific energy + 1 meV (r 0.90), the physical-CO
    apex 0.68 x (r 0.88): any split that removes a weak smooth term keeps the molecule-specific energy's own pattern (pockets around
    the cobalt strongest, outer H weakest). The plain split and the point-as-body reading are anti-correlated with it (r -0.71, -0.74).
    The pattern, the plan's "below 160 meV" check, the paper's numbers and the organizers' 47 / 94 meV cannot tell the hypotheses
    apart: the last three are well depths of the whole molecule-specific interaction, tip body included (the paper applies no tip-body
    correction; the pipeline subtracts only the corner force), so they compare with the molecule-specific energy (force minimum median
    -43.2, deepest -87.2; closest plane -54.0 / -105.8) and bound the apex depth from above, nothing more.
    (g) Sites at the force minimum (meV; plain | physical CO 30 at 3.1 A | tail term | molecule-specific): Co +11 | -49 | -58 | -69;
    pockets 1.4 A from the Co +10 | -54 | -62 | -73; pyrrole N +8 | -49 | -57 | -66; aza N +7 | -49 | -56 | -64; outer H +5 | -27 |
    -31 | -36.

MEANING FOR PIECE 9 AND THE SUMMARY
  - The plan's premise (the apex is gone by 3-4 A, so 3-7.5 A measures the tip body) fails on the real data: the window signal is not
    a sphere but an on-axis r^-6 source (about -46 meV at the force minimum, -100 at the closest plane) plus a weak off-axis term.
    Do not present the plain split's result as the apex: it leaves no attraction (+6 meV median at the force minimum). Say why (R1,
    R3), next to the twins' result that any tail makes the split too shallow and that a CO's own tail is about alpha 0.7-0.9.
  - Chi^2 cannot say how much of the on-axis source is apex (R5a). Present the apex as labelled hypotheses at the force minimum
    (median / deepest over the molecule), each with its assumption:
        on-axis source all tip body                         +10 / -3    (no CO dispersion above 3 A: no real CO does that)
        a CO of free-atom strength, metal behind it as body  -15 to -29 / -33 to -58   (what a free CO's dispersion suggests)
        on-axis source all apex                             -34 / -67   (-35 / -70 to -73 with freer bodies; the deep end: a CO
                                                                         1.4-1.7 times a free CO's dispersion)
    and, for scale, the molecule-specific energy itself -43 / -87 (the depth no apex can exceed). Lead with these; give closest-plane
    values only second, with the 0.72 A offset stated.
  - Do not use the paper's "below 160 meV", the organizers' 47 / 94 meV or the pocket pattern as support for any hypothesis (R5f).
    Withdraw piece 8's "30-45 meV left, below the paper's 50-160" from the summary: its premise (a sphere-like body) is rejected and
    its comparison mixed an apex with a molecule-specific well depth.
  - The study's bands ('accepted', 'bracket') are 246 meV wide here; do not show them as the error bar. Gate 3 is not met. The
    tail term's own model error on the twins is 5-27 meV rms (up to 46 at single pixels), on top of the range above.
  - The Gate 3 target that matters is a twin in the real regime: an on-axis r^-6 source of about 50 eV A^6 at about 3.5 A, split
    between a CO and metal behind it, a weak body 5-8 A off axis, and noise that is laterally correlated and grows above 6 A as the
    real file's does. Not built here.

NOT DONE / LIMITS
  - The fits weight by pixel_noise_hz, as the twins' did; it is 1.16-1.33 times too small at 6.1-7.5 A (R4). That inflates chi^2
    there, not the conclusions (the frame-weighted check). The real noise is height-correlated and laterally correlated; the twins'
    noise models are laterally white, so their calibrated rates are optimistic.
  - The 'bracket' threshold (chi^2 - dof) presumes the noise level is right; with the misfit and the noise error it keeps everything.
  - The CO and metal points are unit-weight points at one height each; the free-atom C6 of a CO, of a Co(II) inside a molecule and of
    a molecule on gold are approximations. Only spheres and points were tried for the body (a sphere, sphere + point, two spheres).
  - A drift of the placement that changes with height is represented only by the reviewer's linear-drift check (R1) and the rigid
    placement extremes.
  - The molecule-specific energy is reference.npz's; its own noise (about 1-2 meV after the 5 x 5 kernel) is not propagated. The
    true apex is unknown, so nothing here is a score."""


def main(argv=None):
    global SEEDS, LEVELS, DIAG_LEVELS
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--part", default="all", choices=("all", "q1", "sweep", "real", "null"))
    ap.add_argument("--seeds", type=int, nargs="*", default=list(SEEDS))
    ap.add_argument("--levels", nargs="*", default=list(LEVELS))
    ap.add_argument("--diag-levels", nargs="*", default=list(DIAG_LEVELS))
    ap.add_argument("--workers", type=int, default=len(GROUPS), help="worker processes for the sweep (1: all in this process)")
    ap.add_argument("--workdir", default=None, help="where workers leave their results (default: the system's temporary folder)")
    ap.add_argument("--figure", default=str(FIGURE_PATH))
    ap.add_argument("--save", default=None, help="pickle the sweep's results here")
    ap.add_argument("--load", default=None, help="report from a pickle instead of fitting")
    ap.add_argument("--child-load", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--group", type=int, default=None, help=argparse.SUPPRESS)
    ap.add_argument("--out", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--twins", default=None, help="--part real: a sweep's --save pickle, the twins' calibration the real values are read against")
    ap.add_argument("--real-figure", default=str(REAL_FIGURE_PATH), help="--part real: where its figure goes")
    ap.add_argument("--null-seeds", type=int, nargs=2, default=None, metavar=("PYRAMID", "SPHERE"),
                    help=f"--part null: seeds per noise level (default {NULL_SEEDS['pyramid']} {NULL_SEEDS['sphere']})")
    a = ap.parse_args(argv)
    SEEDS, LEVELS, DIAG_LEVELS = tuple(a.seeds), tuple(a.levels), tuple(a.diag_levels)
    if a.child_load:
        load_checks(a.child_load)
        return
    log = lambda s="": print(s, flush=True)  # noqa: E731
    if a.group is not None:                                   # a worker: one group of cases, results pickled to --out
        kind, idx = GROUPS[a.group]
        res, c6 = run_group(kind, idx, log)
        with open(a.out, "wb") as f:
            pickle.dump(dict(results=res, c6={kind: c6}), f)
        return
    if a.part == "real":                                      # the real volume (R0-R5): nothing of the twin flow runs
        real_part(log, twins=a.twins, figure_path=a.real_figure, save=a.save)
        return
    if a.part == "null":                                      # the tail-free twins on more seeds: nothing else runs
        null_part(log, seeds=dict(zip(("pyramid", "sphere"), a.null_seeds)) if a.null_seeds else None, save=a.save)
        return
    t_start = time.time()
    log(f"study_apex_tail.py  part {a.part}; seeds {list(SEEDS)}; noise levels {list(LEVELS)} + diagnostics-only {list(DIAG_LEVELS)}; "
        f"threads VECLIB {os.environ.get('VECLIB_MAXIMUM_THREADS', '-')}")
    q1res = q1(log) if a.part in ("all", "q1") else None
    if a.part == "q1":
        log(f"\nwall {time.time() - t_start:.0f} s; peak memory {peak_mb()[0]:.0f} MB (largest child {peak_mb()[1]:.0f} MB)")
        return
    if a.load:
        with open(a.load, "rb") as f:
            saved = pickle.load(f)
    else:
        log(f"\nThe sweep: {len(GROUPS)} groups of cases in {max(1, a.workers)} worker process(es) at a time")
        t0 = time.time()
        parts = []
        if a.workers <= 1:
            for g in range(len(GROUPS)):
                kind, idx = GROUPS[g]
                res, c6 = run_group(kind, idx, log)
                parts.append(dict(results=res, c6={kind: c6}))
        else:
            import tempfile
            with tempfile.TemporaryDirectory(dir=a.workdir) as tmp:
                common = ["--seeds", *map(str, SEEDS), "--levels", *LEVELS, "--diag-levels", *DIAG_LEVELS]
                running, logs = [], {}
                for g in range(len(GROUPS)):
                    while len([q for q in running if q[1].poll() is None]) >= a.workers:
                        time.sleep(2.0)
                    out = os.path.join(tmp, f"group{g}.pkl")
                    proc = subprocess.Popen([sys.executable, "-I", os.path.abspath(__file__), "--group", str(g), "--out", out, *common],
                                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
                    running.append((g, proc, out))
                for g, proc, out in running:
                    logs[g] = proc.communicate()[0]
                    if proc.returncode != 0:
                        raise RuntimeError(f"worker {g} failed:\n{logs[g][-3000:]}")
                    with open(out, "rb") as f:
                        parts.append(pickle.load(f))
                for g in range(len(GROUPS)):
                    log(f"  worker {g} ({GROUPS[g][0]}, cases {list(GROUPS[g][1])}):\n" + logs[g].rstrip("\n"))
        saved = dict(results=[], c6={})
        for part in parts:
            saved["results"] += part["results"]
            for k, v in part["c6"].items():
                saved["c6"].setdefault(k, v)
        order = {"pyramid": 0, "sphere": 1}
        saved["results"].sort(key=lambda r: (order[r["body"]], r["index"]))
        log(f"   sweep: {time.time() - t0:.0f} s wall")
        if a.save:
            with open(a.save, "wb") as f:
                pickle.dump(saved, f)
    results, c6 = saved["results"], saved["c6"]
    sig = next((v["plane_sigma"] for v in c6.values() if v.get("plane_sigma") is not None), None)
    if sig is not None:
        log(f"\n'planes' noise: the real file's noise at its 38 planes (twin.real_plane_noise) {sig[:30].min():.3f}-{sig[:30].max():.3f} Hz up to "
            "7.5 A, splined in z as the file is: 12 independent planes inside 3-7.5 A, against 27 lattice heights")
    report_sweep(results, c6, q1res, log)
    figure(results, a.figure, log)
    log("\n" + FINDINGS)
    m = peak_mb()
    log(f"\nwall {time.time() - t_start:.0f} s; peak memory {m[0]:.0f} MB in this process, {m[1]:.0f} MB in the largest child (Q1 load checks or a worker)")


if __name__ == "__main__":
    main()
