"""How far the plan's three-part split breaks when the apex has a dispersion tail, and what piece 9 should do about it.

(Findings and the recommendation are in FINDINGS below; the script prints them after its own numbers.)

Usage:  python -I ps35/study_apex_tail.py                       the whole study (twin parts, about 40 min, under 1.5 GB)
        python -I ps35/study_apex_tail.py --part q1            only Q1 (twin_pyramid_tail: load checks, realism, exact split)
        python -I ps35/study_apex_tail.py --part sweep --seeds 0 1 --levels real    a quick look
        --figure PATH (default figures/apex_tail_study.png), --save/--load PATH (pickle of the sweep's results)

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

    def __init__(self, geom, nodes, op_lattice, lat, window, data, sigma, g_fixed=None):
        self.geom, self.window, self.g_fixed = geom, tuple(window), g_fixed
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

    def dof(self, n_par):
        return self.n - self.n_heights - n_par

    def _shift(self, k):
        m = k @ self.op.T
        return (m - m.mean(axis=0)) / self.sigma

    def _tail_unit(self, g):
        if g not in self._tail:
            if len(self._tail) > 64:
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
    """Starts for the sphere + tail fit: the plain optimum with the apex point at 2.5, 3.5 and 4.5 A, and check_twin's two
    sphere starts with the point at 3.5 A (K and C6 then set by a non-negative linear solve). Tied: the point at g_fixed."""
    if g_fixed is not None:
        return [np.r_[plain_p, 0.0]] + [np.r_[np.array(s, float), 0.0] for s in SPHERE_STARTS]
    return [np.r_[plain_p, 0.0, g] for g in (2.5, 3.5, 4.5)] + [np.r_[np.array(s, float), 0.0, 3.5] for s in SPHERE_STARTS]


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


def load_body(kind):
    """kind 'pyramid': twin_pyramid (switched apex) and twin_pyramid_tail (plain apex) truth files, whose tip body and dipole
    must be identical. kind 'sphere': twin_sphere's truth, its plain apex computed here with twin.Plan's machinery."""
    t0 = time.time()
    if kind == "pyramid":
        sw, tl = load_truth("twin_pyramid"), load_truth("twin_pyramid_tail")
        if tail_spec(sw.spec).replace(name="twin_pyramid_tail") != tl.spec:
            raise RuntimeError("twin_pyramid_tail's spec is not twin_pyramid's with the switch off")
        for k in ("energy", "force", "df"):
            if not (np.array_equal(sw[f"{k}_tip_body"], tl[f"{k}_tip_body"]) and np.array_equal(sw[f"{k}_apex_dipole"], tl[f"{k}_apex_dipole"])):
                raise RuntimeError("twin_pyramid_tail's tip body or dipole differs from twin_pyramid's")
        raw = {"body": [sw[f"{k}_tip_body"] for k in ("energy", "force", "df")],
               "apex_sw": [sw[f"{k}_apex"] for k in ("energy", "force", "df")],
               "apex_plain": [tl[f"{k}_apex"] for k in ("energy", "force", "df")],
               "dipole": [sw[f"{k}_apex_dipole"] for k in ("energy", "force", "df")]}
        spec, x, y, lat = sw.spec, sw.x, sw.y, sw.z
        del sw, tl
    else:
        tr = load_truth("twin_sphere")
        spec, x, y, lat = tr.spec, tr.x, tr.y, tr.z
        raw = {"body": [tr[f"{k}_tip_body"] for k in ("energy", "force", "df")],
               "apex_sw": [tr[f"{k}_apex"] for k in ("energy", "force", "df")],
               "dipole": [tr[f"{k}_apex_dipole"] for k in ("energy", "force", "df")]}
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

    def __init__(self, body):
        self.body = body
        self.geom = Geometry(body.atoms, body.x[body.sub[1]], body.y[body.sub[0]])
        plan = Plan(body.spec)
        self.nodes, self.op = plan.ops[1].z_nodes.copy(), plan.to_lattice[1].copy()
        del plan

    def problem(self, data, sigma, window, g_fixed=None):
        return WindowProblem(self.geom, self.nodes, self.op, self.body.lat, window, data, sigma, g_fixed)

    def realization(self, data, sigma, warm=None, windows=BAND_WINDOWS):
        """{(form, window): distinct fits, best first} for forms plain and tail in every window and tied in MAIN, plus the
        plain main fit's scaled residual. Noise-free (warm None): check_twin's two sphere starts, then tail_starts().
        With noise: the same two sphere starts plus the noise-free optima of that window (warm); for the tail and tied
        forms the plain optimum with C6 from a linear solve plus the noise-free optima. Each fit is then tested on the
        common heights (COMMON): Fit.common, Fit.accept (see band())."""
        fits, probs = {}, {}
        for w in windows:
            prob = probs[w] = self.problem(data, sigma, w)
            starts = [np.array(s, float) for s in SPHERE_STARTS] + ([f.p for f in warm[("plain", w)]] if warm else [])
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
    log(f"      molecule-specific energy (reference.py's definition, Truth.molecule_energy) {mol.min():.1f} meV at its deepest (real -105.8, "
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
            "accepted S: width cover (lowest) centre | accepted at force min S: cover")
        for r in cases:
            for form in ("plain", "tail"):
                def g(which, kind, key, h="a0", fn=np.mean):
                    if level is None:
                        return r["free"][form]["band"][which][h][kind][key]
                    return float(fn(noisy(r, level, lambda v: v[form]["band"][which][h][kind][key])))
                low = "" if level is None else f"({g('accepted', 'S', 'coverage', fn=np.min):4.0%})"
                log(f"   {r['label']:<30s} {form:5s}  | {g('plan', 'E', 'width'):7.1f} {g('plan', 'E', 'coverage'):5.0%} {g('plan', 'E', 'centre_rms'):6.1f} |"
                    f" {g('plan', 'S', 'width'):7.1f} {g('plan', 'S', 'coverage'):5.0%} |"
                    f" {g('accepted', 'E', 'width'):7.1f} {g('accepted', 'E', 'coverage'):5.0%} {g('accepted', 'E', 'centre_rms'):6.1f} |"
                    f" {g('accepted', 'S', 'width'):7.1f} {g('accepted', 'S', 'coverage'):5.0%} {low:6s} {g('accepted', 'S', 'centre_rms'):6.1f} |"
                    f" {g('accepted', 'S', 'coverage', 'af'):5.0%}")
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
    log("   median of each statistic over seeds, per level (real / 0.04 / planes):")
    for r in cases:
        log(f"     {r['label']:<30s} " + "; ".join(
            f"{name} " + "/".join(f"{np.median(noisy(r, lv, lambda v, s=stat: s(v['diag']))):.1f}" for lv in LEVELS + DIAG_LEVELS) for name, stat, _ in tests))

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
    colors = {"pyramid": "#257de0", "sphere": "#f47230"}      # two categorical colours
    ink, ink2, grid = "#191919", "#666666", "#e6e6e6"
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), constrained_layout=True)
    panels = (("rms apex error at the closest plane (meV)", lambda v, f: v[f]["score0"]["rms"], False),
              ("band coverage of the true apex, 'accepted S'", lambda v, f: v[f]["band"]["accepted"]["a0"]["S"]["coverage"], True),
              ("band width, 'accepted S' (median, meV)", lambda v, f: v[f]["band"]["accepted"]["a0"]["S"]["width"], False))
    for ax, (title, fn, is_cov) in zip(axes, panels):
        for body in ("pyramid", "sphere"):
            rs = sorted([r for r in results if r["body"] == body and r["scale"] == 1.0], key=lambda r: r["alpha"])
            ms = [r for r in results if r["body"] == body and r["scale"] != 1.0]
            for form, ls, mk in (("plain", "-", "o"), ("tail", "--", "s")):
                a = np.array([r["alpha"] for r in rs])
                real = [noisy(r, "real", lambda v: fn(v, form)) for r in rs]
                mean = np.array([v.mean() for v in real])
                lo, hi = np.array([v.min() for v in real]), np.array([v.max() for v in real])
                ax.plot(a, mean, ls=ls, color=colors[body], lw=2, marker=mk, ms=8, mec="white", mew=1.5,
                        label=f"{body} body, {'plain split' if form == 'plain' else 'split + apex tail term'}")
                ax.fill_between(a, lo, hi, color=colors[body], alpha=0.12, lw=0)
                if not is_cov:
                    ax.plot(a, [fn(r["free"], form) for r in rs], ls=":", color=colors[body], lw=1)
                for m in ms:
                    v = noisy(m, "real", lambda vv: fn(vv, form))
                    ax.plot([m["alpha"]], [v.mean()], marker="*" if form == "plain" else "P", ms=13, color=colors[body], mec="white", mew=1.2, ls="none")
        ax.set_title(title, color=ink, fontsize=11, loc="left")
        ax.set_xlabel("tail fraction alpha (0 = switched apex, 1 = plain Lennard-Jones)", color=ink2)
        ax.grid(True, color=grid, lw=0.8)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(ink2)
        ax.tick_params(colors=ink2)
        if is_cov:
            ax.axhline(0.95, color=ink2, lw=1, ls="--")
            ax.text(0.0, 0.955, "95%", color=ink2, fontsize=9, va="bottom")
            ax.set_ylim(-0.02, 1.05)
    axes[0].set_yscale("log")
    h, lab = axes[0].get_legend_handles_labels()
    from matplotlib.lines import Line2D
    h += [Line2D([], [], marker="*", color=ink2, ls="none", ms=12), Line2D([], [], marker="P", color=ink2, ls="none", ms=10),
          Line2D([], [], ls=":", color=ink2)]
    lab += ["matched alpha 0.5 (body weakened), plain", "matched alpha 0.5, + tail term", "noise-free"]
    fig.legend(h, lab, loc="outside lower center", ncol=4, frameon=False, fontsize=9, labelcolor=ink)
    fig.suptitle("The plan's split against an apex r$^{-6}$ tail: real pixel noise, mean over 5 seeds (band: min to max)", color=ink, fontsize=12, x=0.01, ha="left")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)
    log(f"\nfigure: {path}")


FINDINGS = """(written after the run; see the report)"""


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--part", default="all", choices=("all", "q1", "sweep"))
    ap.add_argument("--seeds", type=int, nargs="*", default=list(SEEDS))
    ap.add_argument("--levels", nargs="*", default=list(LEVELS))
    ap.add_argument("--diag-levels", nargs="*", default=list(DIAG_LEVELS))
    ap.add_argument("--bodies", nargs="*", default=["pyramid", "sphere"])
    ap.add_argument("--figure", default=str(FIGURE_PATH))
    ap.add_argument("--save", default=None, help="pickle the sweep's results here")
    ap.add_argument("--load", default=None, help="report from a pickle instead of fitting")
    ap.add_argument("--child-load", default=None, help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    if a.child_load:
        load_checks(a.child_load)
        return
    t_start = time.time()
    log = lambda s="": print(s, flush=True)  # noqa: E731
    log(f"study_apex_tail.py  part {a.part}; seeds {a.seeds}; levels {a.levels} + diagnostics-only {a.diag_levels}; threads "
        f"VECLIB {os.environ.get('VECLIB_MAXIMUM_THREADS', '-')}")
    q1res = q1(log) if a.part in ("all", "q1") else None
    if a.part == "q1":
        log(f"\nwall {time.time() - t_start:.0f} s; peak memory {peak_mb()[0]:.0f} MB (largest child {peak_mb()[1]:.0f} MB)")
        return
    global SEEDS, LEVELS, DIAG_LEVELS
    SEEDS, LEVELS, DIAG_LEVELS = tuple(a.seeds), tuple(a.levels), tuple(a.diag_levels)
    if a.load:
        with open(a.load, "rb") as f:
            saved = pickle.load(f)
        results, c6 = saved["results"], saved["c6"]
    else:
        results, c6 = [], {}
        for kind in a.bodies:
            t0 = time.time()
            body = load_body(kind)
            fitter = Fitter(body)
            per, mean = true_c6(body.spec)
            eff, eff_resid = effective_c6(body, fitter)
            c6[kind] = dict(per=per, mean=mean, eff=eff, eff_resid=eff_resid)
            s = body.matched_scale(MATCHED_ALPHA)
            log(f"\n{kind} body loaded in {body.load_seconds:.0f} s; matched case: body x {s:.4f} at alpha {MATCHED_ALPHA:g}; peak memory {peak_mb()[0]:.0f} MB")
            cases = [body.case(al) for al in ALPHAS] + [body.case(MATCHED_ALPHA, s)]
            for case in cases:
                results.append(run_case(fitter, case, LEVELS, DIAG_LEVELS, SEEDS, log))
            log(f"   {kind}: {time.time() - t0:.0f} s; peak memory {peak_mb()[0]:.0f} MB")
            del body, fitter, cases
        if a.save:
            with open(a.save, "wb") as f:
                pickle.dump(dict(results=results, c6=c6), f)
    if "planes" in DIAG_LEVELS and "op" in _PLANES:
        sig, _ = _PLANES["op"]
        log(f"\n'planes' noise: the real file's noise at its 38 planes (twin.real_plane_noise) {sig[:30].min():.3f}-{sig[:30].max():.3f} Hz up to 7.5 A, "
            "splined in z: 12 independent planes inside 3-7.5 A against 27 lattice heights")
    report_sweep(results, c6, q1res, log)
    figure(results, a.figure, log)
    log("\n" + FINDINGS)
    m = peak_mb()
    log(f"\nwall {time.time() - t_start:.0f} s; peak memory {m[0]:.0f} MB (largest child {m[1]:.0f} MB)")


if __name__ == "__main__":
    main()
