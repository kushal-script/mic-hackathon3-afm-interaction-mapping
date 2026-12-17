"""Place the CoPc molecule (centre and in-plane rotation) from the current map alone (plan Part C, step 7).

Why. Piece 9's tip-body fit and the apex pattern need the 57 atoms of data/copc_geometry/copc.xyz placed on the
frame. The plan uses the current for this and for nothing else: it is never tied to the force pixel by pixel.

What is read. Only /Current, one plane at a time with h5py slices, at a few of the lowest measured planes
(default 0.0, 0.2 and 0.4 A). Never the whole volume.

Method.
1. Template-free start (`symmetry_placement`): the centre about which the image best repeats itself under 90, 180
   and 270 deg rotations (disc of 8 A, cubic interpolation, Nelder-Mead), and the angle from the phase of the
   image's 4th angular harmonic in the 4-8 A annulus about that centre. For any D4h pattern this is exactly a mirror
   axis: the brighter of the two mirror families, which in the current is the arms.
2. Template fit (`locate`): each plane is fitted as b + sum_e W_e T_e, where
   T_e = sum over the atoms of element e of exp(-2 kappa (sqrt(rho^2 + d^2) - d)) and d = z + gap. The placement
   (x, y, angle) is the only nonlinear parameter, plus kappa if asked. The per-plane background and non-negative
   element weights W_e are solved exactly at every step (variable projection with NNLS). With fixed weights, one
   amplitude and one background per plane are solved instead. The residual is 'linear' (each plane scaled by its
   maximum) or 'relative' (close to a fit of log I). The fit uses every 2nd pixel and runs from 8 starts: the
   template-free centre at the best angle of a 3 deg scan, the same centre at +22.5, 45 and 67.5 deg, and four
   starts 0.7 A away.
3. Uncertainty (`placement_spread`, or locate(spread=True)): the fit is rerun with one change at a time.
   Group 'template': kappa 0.7, 0.9, 1.4, 1.8 or fitted; gap 2.5 or 4.5 A; fixed weights (the twin's, unit,
   carbon-heavy); unit weights with kappa 0.8 and gap 4; the relative residual. Group 'planes': 0.0; 0.0-0.2;
   0.4-0.6; 0.6-1.0; 0.0-1.0 A. Each group's full range is reported. The formal Jacobian errors assume a white
   residual, so they are a lower bound only. `per_plane` fits each plane up to 2 A alone.

Convention. Same as twin.place_molecule: the molecule is rotated counter-clockwise about the Co, and the arms of
copc.xyz lie on +-x and +-y. So angle_deg is the direction of an arm, in [0, 90), and (x, y, angle_deg) can be used
directly as TwinSpec(molecule_x, molecule_y, molecule_angle_deg). check_locate_molecule.py checks this against the
twins' placed atoms (4e-15 A).

Measured (check_locate_molecule.py: 136 s, 163 MB peak; the CLI with --per-plane: 95 s, 147 MB):
- Twins. They are noise-free, and their current is the generator's own exponential sum (kappa 1.1, gap 3.3,
  Co 3, N 1.5, C 1, H 0.5).
  - The matched template and the free-weight default both return the true placement to 1e-9 A.
  - Two mismatched templates (unit weights, kappa 0.8, gap 4.0; and Co 1, N 0.5, C 1.5, H 1, kappa 1.6, gap 2.5)
    come within 0.004 A and 0.11 deg.
  - This test is easy by construction. The twins' current is exactly D4h about the true centre, so any D4h
    template is stationary there. Only the frame's edge breaks the symmetry: the relative residual, which weights
    the edges, gives 0.025 A and 0.14 deg.
  - Adding the real file's current noise (0.12 pA) and a 0.5-2.5 pA background ramp along x moves the mismatched
    fit 0.07 A along the ramp. The real gold background is flat to 0.04 pA (its corners at 0 A read 0.99-1.04 pA),
    so on the real file that bias is about 0.002 A.
- Real file: x 9.94 A, y 9.96 A, angle 26.90 deg (planes 0.0-0.4 A).
  - Template variants move it by at most 0.06 A in x, 0.03 A in y and 0.23 deg. With free weights, every kappa
    and gap stays within 0.01 A. Fixed weights fit 3-4 times worse and move x by 0.03-0.06 A.
  - The choice of planes moves it more: 0.09 A in x and 0.10 A in y over 0-1 A. That is because the pattern itself
    moves from plane to plane: (9.89, 9.98) at 0 A, (9.98, 9.92) at 0.6 A, (9.95, 9.86) at 1.0 A, then (9.53, 9.77)
    at 2.0 A, 0.42 A from where it is at 0 A. The angle stays within 26.4-26.9 deg. The cause could be lateral drift
    between the 38 separately recorded planes, or a tilted apex. The current cannot tell which, because it is zero
    from 2.5 A up.
  - The template-free estimate agrees with the fit in every plane to 0.05 A and 0.1 deg.
  - At 0 A the arms point +0.7, +0.4, -0.9 and -0.4 deg off the D4h directions, with radii 5.6-5.9 A.
- Cross-check with the frequency shift (reference.npz, template-free estimate):
  - df_raw at 0-0.5 A is centred 0.14-0.21 A from the current's centre, with its mirror axis at 26.6-26.7 deg.
    About the current's placement, its arms at 0 A point +0.6, +1.3, -3.4 and +0.6 deg off the D4h directions:
    one arm is bent, or the tip images it unevenly.
  - The blurred footprint at 3-5 A, and the energy at 0 A, are centred 0.6-0.8 A away, near (10.1-10.2, 9.2-9.4).
    Their mirror axes are at 70.3-72.0 deg: the diagonal family, within 1.6 deg of 26.9 + 45.
  - The molecule mask's centroid is (10.21, 9.43).
  - On twin_pyramid the same footprint at 3 A sits 0.53 A from the true centre (on the sphere twin, 0.16 A). So an
    off-axis tip body shifts the footprint by about this much; the real footprint's offset is not a placement
    error.
  - The audit's maximum-current pixel, (9.9, 10.0), is 0.06 A from the placement.

Other molecules (options; the defaults are CoPc's and give the placement above unchanged). locate(geometry=xyz,
symmetry=n) fits one template image per element of that geometry and treats the molecule as n-fold: the template-free
centre is the one about which the image repeats under rotations by 360 k / n, its angle is the phase of the n-th
angular harmonic, the angle scan and the four angle starts cover one period of 360 / n (adding the start at +180 / n),
and angles are reported modulo 360 / n. The symmetry is checked against the geometry before any fit (check_symmetry):
every atom rotated by 360 / n about the origin must land on an atom of its element within 0.05 A, otherwise locate
raises and names the n the geometry has. So a two-fold molecule such as pentacene needs symmetry=2; the default 4 is
refused (without the check a placement at 98 deg was reported at 8 deg, its atoms 6.4 A rms off; check_locate_molecule.py,
part 3). In placement_spread, the fixed-weight variants give an element they do not list (anything but Co, N, C, H)
twin.py's CURRENT_WEIGHTS_TABLE value in the twin's weights and 1.0 in the others. The disc and annulus of the
template-free estimate (SYMMETRY_RADIUS, HARMONIC_ANNULUS) stay sized for CoPc (8 A); pass radius and annulus to
symmetry_placement for a much smaller or larger molecule.

Usage: python -I ps35/locate_molecule.py [file.h5] [--heights 0 0.2 0.4] [--no-spread] [--per-plane] [--json out.json]
                                         [--geometry other.xyz --symmetry n]   (n checked against the geometry)
       from locate_molecule import locate; p = locate(path_or_maps)  # dict: x, y, angle_deg, ...
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import map_coordinates
from scipy.optimize import least_squares, minimize, nnls

PROJECT_DIR = Path(__file__).resolve().parents[1]
REAL_DATA_PATH = PROJECT_DIR / "data" / "zenodo_25105350" / "CoPc_Current_FrequencyShift_clean.h5"
GEOMETRY_PATH = PROJECT_DIR / "data" / "copc_geometry" / "copc.xyz"

ELEMENTS = ("Co", "N", "C", "H")
DEFAULT_HEIGHTS = (0.0, 0.2, 0.4)       # A: the lowest measured planes (0.1 A apart below 1 A)
DEFAULT_KAPPA = 1.1                     # 1/A: I ~ exp(-2 kappa r) per atom
DEFAULT_GAP = 3.3                       # A: apex-to-molecule-plane distance at z = 0 (sets each atom's lateral width)
RELATIVE_FLOOR = 0.01                   # "relative" fits divide by max(I, this x the plane's maximum)
SYMMETRY_RADIUS = 8.0                   # A: disc over which the template-free Cn centre is judged (C4 for CoPc)
HARMONIC_ANNULUS = (4.0, 8.0)           # A: annulus of the template-free n-th-harmonic angle (CoPc: benzo lobes and outer H)
SYMMETRY_TOLERANCE = 0.05               # A: how far a rotated atom may land from an atom of its element (check_symmetry)


# --- reading ------------------------------------------------------------------------------------
def read_current(path=REAL_DATA_PATH, heights=DEFAULT_HEIGHTS):
    """The /Current planes nearest to `heights`, read plane by plane with h5py slices (never the whole volume).

    Returns dict(x, y, z (the file heights actually read), current [ny, nx, nh] float64 in nA,
    noise [nh] (the file's Noise/Current sigma interpolated to those heights, nan if absent), path)."""
    import h5py
    heights = np.atleast_1d(np.asarray(heights, float))
    with h5py.File(path, "r") as h:
        x, y, z = h["x"][...].astype(float), h["y"][...].astype(float), h["z"][...].astype(float)
        idx = [int(np.argmin(np.abs(z - v))) for v in heights]
        dset = h["Current"]
        current = np.stack([dset[:, :, i] for i in idx], axis=-1).astype(float)
        noise = np.full(len(idx), np.nan)
        if "Noise/Current/zMeasured" in h:
            noise = np.interp(z[idx], h["Noise/Current/zMeasured"][...], h["Noise/Current/sigmaMeasured"][...])
    return dict(x=x, y=y, z=z[idx], current=current, noise=noise, path=str(path))


def _select(maps, heights):
    """Planes of an already-read map set at the requested heights (each within 0.006 A)."""
    z = np.asarray(maps["z"], float)
    idx = []
    for v in np.atleast_1d(heights):
        i = int(np.argmin(np.abs(z - v)))
        if abs(z[i] - v) > 0.006:
            raise ValueError(f"height {v} not among the maps' heights {np.round(z, 3).tolist()}")
        idx.append(i)
    return dict(maps, z=z[idx], current=maps["current"][:, :, idx], noise=np.asarray(maps["noise"])[idx])


def _as_maps(source, heights):
    if isinstance(source, (str, Path)):
        return read_current(source, heights)
    return _select(source, heights)


# --- the template ---------------------------------------------------------------------------------
def read_geometry(path=GEOMETRY_PATH):
    lines = Path(path).read_text().splitlines()
    n = int(lines[0])
    rows = [line.split() for line in lines[2:2 + n]]
    return [r[0] for r in rows], np.array([[float(v) for v in r[1:4]] for r in rows])


def place(xyz, x0, y0, angle_deg):
    """Atoms rotated counter-clockwise by angle_deg about the Co (the origin of copc.xyz; of any geometry) and moved to
    (x0, y0): the convention of twin.place_molecule. In copc.xyz the four arms (pyrrole N, benzo rings) lie along +-x and
    +-y, so angle_deg is the direction of an arm, defined modulo 90 for CoPc (modulo 360 / n for an n-fold molecule)."""
    a = math.radians(angle_deg)
    c, s = math.cos(a), math.sin(a)
    return np.column_stack([x0 + c * xyz[:, 0] - s * xyz[:, 1], y0 + s * xyz[:, 0] + c * xyz[:, 1]])


def _rotation_misfit(elements, xyz, n):
    """How far (A) the atom that lands farthest from any atom of its own element is after a rotation of 360 / n about the origin."""
    turned = place(xyz, 0.0, 0.0, 360.0 / n)
    return max(float(np.min(np.hypot(*(xyz[elements == e, :2] - p).T))) for e, p in zip(elements, turned))


def symmetries(geometry=GEOMETRY_PATH, tolerance=SYMMETRY_TOLERANCE, n_max=12):
    """The n (1 to n_max) for which the geometry is unchanged by a rotation of 360 / n about its origin: every atom then lands
    within `tolerance` of an atom of its own element."""
    elements, xyz = read_geometry(geometry)
    elements = np.asarray(elements)
    return [n for n in range(1, n_max + 1) if _rotation_misfit(elements, xyz, n) <= tolerance]


def check_symmetry(geometry=GEOMETRY_PATH, symmetry=4, tolerance=SYMMETRY_TOLERANCE):
    """Raise ValueError unless the geometry is unchanged by a rotation of 360 / symmetry (see symmetries). Pure geometry:
    no random draw, nothing read but the .xyz."""
    _period(symmetry)
    n = int(symmetry)
    elements, xyz = read_geometry(geometry)
    worst = _rotation_misfit(np.asarray(elements), xyz, n)
    if worst > tolerance:
        found = symmetries(geometry, tolerance)
        raise ValueError(f"the geometry {Path(geometry).name} is not {n}-fold: rotated by {360.0 / n:g} deg an atom lands {worst:.2f} A from "
                         f"any atom of its element (tolerance {tolerance:g} A). It is unchanged by rotations of 360 / n for n = "
                         f"{', '.join(map(str, found))}: pass symmetry={max(found)}")


def template_elements(elements):
    """The template's element order: those of ELEMENTS present (in that order, so CoPc's is Co, N, C, H), then any other
    element in order of first appearance."""
    present = list(dict.fromkeys(elements))
    return tuple(e for e in ELEMENTS if e in present) + tuple(e for e in present if e not in ELEMENTS)


class Template:
    """Per-element current images of the planar molecule: T_e = sum over atoms a of element e of
    exp(-2 kappa (sqrt(rho_a^2 + d^2) - d)), with d = z + gap the apex height above the molecule plane.
    One image per element of the geometry (`order`)."""

    def __init__(self, geometry=GEOMETRY_PATH):
        elements, xyz = read_geometry(geometry)
        self.elements, self.xyz = elements, xyz
        self.order = template_elements(elements)
        self.onehot = np.array([[1.0 if e == el else 0.0 for e in elements] for el in self.order])

    def images(self, p, X, Y, d, kappa):
        """(len(d), len(order), len(X)) per-element images at placement p = (x0, y0, angle_deg)."""
        at = place(self.xyz, *p)
        rho2 = (X[None, :] - at[:, 0:1]) ** 2 + (Y[None, :] - at[:, 1:2]) ** 2
        out = np.empty((len(d), len(self.order), len(X)))
        for k, dk in enumerate(d):
            out[k] = self.onehot @ np.exp(-2.0 * kappa * (np.sqrt(rho2 + dk * dk) - dk))
        return out


# --- the template fit (variable projection: linear amplitudes solved inside, placement outside) ------
class _Fit:
    def __init__(self, maps, template, step, kappa, gap, weights, space, fit_kappa):
        sub = (slice(None, None, step), slice(None, None, step))
        X, Y = np.meshgrid(maps["x"][sub[1]], maps["y"][sub[0]])
        self.X, self.Y = X.ravel(), Y.ravel()
        self.data = np.stack([maps["current"][:, :, k][sub].ravel() for k in range(len(maps["z"]))])  # (nh, N)
        peak = self.data.max(axis=1, keepdims=True)
        if space == "linear":
            self.scale = np.broadcast_to(1.0 / peak, self.data.shape)
        elif space == "relative":
            self.scale = 1.0 / np.maximum(self.data, RELATIVE_FLOOR * peak)
        else:
            raise ValueError(f"space must be 'linear' or 'relative', not {space!r}")
        self.d = np.asarray(maps["z"], float) + gap
        self.template, self.kappa, self.fit_kappa = template, kappa, fit_kappa
        if weights not in (None, "free") and any(e not in weights for e in template.order):
            raise ValueError(f"fixed weights need every element of the geometry {template.order}, not only {sorted(weights)}")
        self.weights = None if weights in (None, "free") else np.array([float(weights[e]) for e in template.order])
        self.n_linear = len(self.d) * (2 if self.weights is not None else len(template.order) + 1)
        self.coef = None

    def residual(self, q, keep=False):
        kappa = q[3] if self.fit_kappa else self.kappa
        imgs = self.template.images(q[:3], self.X, self.Y, self.d, kappa)
        out, coefs = [], []
        for k in range(len(self.d)):
            cols = [imgs[k].T @ self.weights] if self.weights is not None else list(imgs[k])
            A = np.column_stack(cols + [np.ones_like(self.X)]) * self.scale[k][:, None]
            b = self.data[k] * self.scale[k]
            if self.weights is None:
                c, _ = nnls(A, b)                     # non-negative element weights and background
            else:
                c = np.linalg.lstsq(A, b, rcond=None)[0]
            out.append(A @ c - b)
            coefs.append(c)
        if keep:
            self.coef = np.array(coefs)
        return np.concatenate(out)


def _wrap(a, period=90.0):
    return float(np.mod(a, period))


def _dangle(a, b, period=90.0):
    """Signed difference a - b modulo `period` (90 for CoPc; 360 / symmetry), in [-period / 2, period / 2)."""
    return float((a - b + 0.5 * period) % period - 0.5 * period)


def _period(symmetry):
    if int(symmetry) != symmetry or symmetry < 1:
        raise ValueError(f"symmetry must be a positive integer (the n of an n-fold rotation axis), not {symmetry!r}")
    return 360.0 / int(symmetry)


def _rotations(gx, gy, n):
    """(gx, gy) rotated by 360 k / n, k = 1 .. n - 1; quarter turns exactly (so n = 4 is 90, 180, 270 deg as swaps)."""
    exact = {90: (-gy, gx), 180: (-gx, -gy), 270: (gy, -gx)}
    out = []
    for k in range(1, n):
        deg = 360.0 * k / n
        if deg in exact:
            out.append(exact[int(deg)])
        else:
            c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
            out.append((c * gx - s * gy, s * gx + c * gy))
    return out


def _fit_from(fit, start, max_nfev=200):
    q0 = list(start) + ([fit.kappa] if fit.fit_kappa else [])
    lo = [-np.inf, -np.inf, -np.inf] + ([0.2] if fit.fit_kappa else [])
    hi = [np.inf, np.inf, np.inf] + ([5.0] if fit.fit_kappa else [])
    res = least_squares(fit.residual, q0, x_scale=[0.1, 0.1, 1.0] + ([0.1] if fit.fit_kappa else []),
                        bounds=(lo, hi), xtol=1e-10, ftol=1e-12, gtol=1e-12, max_nfev=max_nfev)
    return res


# --- template-free estimate: Cn centre and n-th-harmonic angle (n = 4 for CoPc) ---------------------
def _interp(image, x, y, px, py):
    """Cubic interpolation of image [y, x] at points (px, py) given in A."""
    return map_coordinates(image, [(py - y[0]) / (y[1] - y[0]), (px - x[0]) / (x[1] - x[0])], order=3, mode="nearest")


def symmetry_placement(image, x, y, start=None, radius=SYMMETRY_RADIUS, annulus=HARMONIC_ANNULUS, spacing=0.2, symmetry=4):
    """Template-free placement of an n-fold pattern (n = `symmetry`; 4 for D4h CoPc) in one image [y, x]: the centre
    about which the image best repeats itself under rotations by 360 k / n, k = 1 .. n - 1 (90, 180 and 270 deg for
    n = 4; disc of `radius`), and the mirror axis from the phase of the image's n-th angular harmonic in `annulus`
    about that centre: angle = arg(a_n) / n modulo 360 / n, which is the direction of the brighter of the two mirror
    families (for CoPc the arms, if the arms are brighter in the annulus; otherwise the diagonals, 45 deg away). With
    n = 1 the centre is the start (default: the intensity centroid). Returns dict(x, y, angle_deg, c4_misfit (the
    relative misfit under the n-fold rotations; the name is kept from n = 4), harmonic (|a_n| relative))."""
    period = _period(symmetry)
    n = int(symmetry)
    image = np.asarray(image, float)
    if start is None:
        w = np.clip(image - np.median(image), 0.0, None)
        X, Y = np.meshgrid(x, y)
        start = (float((w * X).sum() / w.sum()), float((w * Y).sum() / w.sum()))
    g = np.arange(-radius, radius + 1e-9, spacing)
    gx, gy = np.meshgrid(g, g)
    disc = gx ** 2 + gy ** 2 <= radius ** 2
    gx, gy = gx[disc], gy[disc]
    scale = float(np.var(image)) or 1.0
    turns = _rotations(gx, gy, n)

    def cost(c):
        ref = _interp(image, x, y, c[0] + gx, c[1] + gy)
        total = 0.0
        for rx, ry in turns:
            total += np.mean((ref - _interp(image, x, y, c[0] + rx, c[1] + ry)) ** 2)
        return total / ((n - 1) * scale)

    if n > 1:
        res = minimize(cost, np.asarray(start, float), method="Nelder-Mead", options=dict(xatol=1e-5, fatol=1e-14, maxiter=2000))
        (cx, cy), misfit = res.x, float(res.fun)
    else:
        (cx, cy), misfit = np.asarray(start, float), 0.0
    r = np.arange(annulus[0], annulus[1] + 1e-9, 0.05)
    phi = np.radians(np.arange(0.0, 360.0, 0.5))
    R, P = np.meshgrid(r, phi)
    vals = _interp(image, x, y, cx + R * np.cos(P), cy + R * np.sin(P))
    vals = vals - vals.mean()
    an = np.sum(R * vals * np.exp(-1j * n * P))     # vals ~ cos(n (phi - phi0)) gives arg(a_n) = -n phi0
    return dict(x=float(cx), y=float(cy), angle_deg=_wrap(-math.degrees(np.angle(an)) / n, period), c4_misfit=misfit,
                harmonic=float(abs(an) / max(np.sum(R * np.abs(vals)), 1e-300)))


def arm_positions(image, x, y, centre, angle_deg, annulus=(4.0, 8.0), half_width_deg=None, symmetry=4):
    """Each arm's own direction and radius in one image [y, x]: the intensity-weighted angular and radial centroid
    within +-half_width_deg (default 40, or 0.45 of the period if that is smaller) of the arm's nominal direction
    (angle_deg + 360 k / n, n = `symmetry`; + 90 k for CoPc) in `annulus`, after removing the annulus' 20th percentile.
    A D4h pattern gives four equal deviations; their scatter measures how far the image is from D4h. Returns
    [(deviation from angle_deg + 360 k / n in deg, radius in A)] for k = 0 .. n - 1."""
    period = _period(symmetry)
    half_width_deg = min(40.0, 0.45 * period) if half_width_deg is None else half_width_deg
    out = []
    r = np.arange(annulus[0], annulus[1], 0.05)
    for k in range(int(symmetry)):
        th = np.radians(angle_deg + period * k + np.arange(-half_width_deg, half_width_deg + 1e-9, 0.5))
        R, T = np.meshgrid(r, th)
        v = _interp(np.asarray(image, float), x, y, centre[0] + R * np.cos(T), centre[1] + R * np.sin(T))
        v = np.clip(v - np.percentile(v, 20), 0.0, None) * R
        out.append((float(math.degrees((v * T).sum() / v.sum()) - angle_deg - period * k), float((v * R).sum() / v.sum())))
    return out


# --- the public entry points ---------------------------------------------------------------------------
def locate(source=REAL_DATA_PATH, heights=DEFAULT_HEIGHTS, kappa=DEFAULT_KAPPA, gap=DEFAULT_GAP, weights="free",
           space="linear", fit_kappa=False, step=2, starts=None, geometry=GEOMETRY_PATH, angle_scan_deg=3.0, spread=False,
           symmetry=4):
    """Centre (x, y in A) and rotation (deg, modulo 360 / symmetry: 90 for CoPc, the direction of an arm) of the
    molecule from the current.

    source   path of a TipVoxel-format .h5 (only /Current is read, at `heights`, plane by plane), or a dict as
             read_current returns (then the planes at `heights` are taken from it).
    template kappa (1/A), gap (A), weights: 'free' (per-plane non-negative element weights and background, solved
             exactly at every step) or a dict of fixed weights for every element of the geometry ({Co, N, C, H} for
             CoPc; then one amplitude and one background per plane). fit_kappa: kappa is fitted too, starting from `kappa`.
    geometry the molecule's .xyz (default copc.xyz; the rotation centre at the origin); one template image per element.
    symmetry n of the molecule's n-fold rotation axis (4 for CoPc, 2 for pentacene): the template-free estimate uses
             n-fold rotations and the n-th angular harmonic, and angles are reported modulo 360 / n.
    space    'linear' (each plane's residual scaled by the plane's maximum) or 'relative' (residual divided by the
             current itself, floored at 1% of the plane's maximum; close to a fit of log I).
    step     use every step-th pixel in x and y (2: 10,000 of the 40,000 pixels).
    starts   list of (x, y, angle) starts. Default: the template-free estimate's centre with the best angle of a
             scan every `angle_scan_deg` over one period, the same centre with that angle + 1/4, 1/2 (180 / n) and 3/4
             of the period (22.5, 45 and 67.5 deg for CoPc), and four starts 0.7 A away along +-x and +-y.
    spread   also run placement_spread (the default variants; about a minute) and add its summary.

    Returns a dict: x, y, angle_deg (in [0, 360 / n)), kappa; residual_rms (rms of the scaled residual; 'linear': a
    fraction of each plane's maximum); formal 1-sigma errors from the Jacobian with the residual taken as white
    noise (a lower bound: the residual is mostly model error); the template-free estimate ('symmetry'); the arms'
    own directions and radii at the first plane ('arms'); every start's result and how many reached the best cost
    (within 1e-4 of it); with spread=True, 'spread' (see placement_spread) and x_unc, y_unc, angle_unc: half the
    range over the template variants, and over the plane sets, separately."""
    period = _period(symmetry)
    check_symmetry(geometry, symmetry)
    if spread:
        out = placement_spread(source, geometry=geometry, symmetry=symmetry)
        base = out.pop("base")
        base["spread"] = out
        for key in ("x", "y", "angle_deg"):
            name = key.split("_")[0]
            base[f"{name}_unc_template"] = out["groups_all"]["template"][key] / 2.0
            base[f"{name}_unc_planes"] = out["groups_all"]["planes"][key] / 2.0
        return base
    maps = _as_maps(source, heights)
    template = Template(geometry)
    fit = _Fit(maps, template, step, kappa, gap, weights, space, fit_kappa)
    sym = symmetry_placement(maps["current"][:, :, 0], maps["x"], maps["y"], symmetry=symmetry)
    if starts is None:
        scan = np.arange(0.0, period, angle_scan_deg)
        q = [sym["x"], sym["y"]]
        cost = [float(np.sum(fit.residual(q + [a] + ([kappa] if fit_kappa else [])) ** 2)) for a in scan]
        a0 = float(scan[int(np.argmin(cost))])
        offsets = (0.25 * period, 0.5 * period, 0.75 * period)      # 22.5, 45 and 67.5 deg for CoPc
        starts = [(sym["x"], sym["y"], a0)] + [(sym["x"], sym["y"], _wrap(a0 + o, period)) for o in offsets]
        starts += [(sym["x"] + dx, sym["y"] + dy, a0) for dx, dy in ((0.7, 0.0), (-0.7, 0.0), (0.0, 0.7), (0.0, -0.7))]
    runs, results = [], []
    for s in starts:
        res = _fit_from(fit, s)
        results.append(res)
        runs.append(dict(start=tuple(float(v) for v in s), x=float(res.x[0]), y=float(res.x[1]), angle_deg=_wrap(res.x[2], period),
                         kappa=float(res.x[3]) if fit_kappa else float(kappa), cost=float(2.0 * res.cost), nfev=int(res.nfev)))
    ib = int(np.argmin([r["cost"] for r in runs]))
    best, res = runs[ib], results[ib]
    fit.residual(res.x, keep=True)
    m, n = res.fun.size, res.x.size + fit.n_linear
    sigma2 = float(np.sum(res.fun ** 2)) / max(m - n, 1)
    try:
        formal = np.sqrt(np.clip(np.diag(np.linalg.inv(res.jac.T @ res.jac) * sigma2), 0.0, None))
    except np.linalg.LinAlgError:
        formal = np.full(res.x.size, np.nan)
    same = [r for r in runs if r["cost"] <= best["cost"] * (1.0 + 1e-4)]
    return dict(x=best["x"], y=best["y"], angle_deg=best["angle_deg"], kappa=best["kappa"], gap=float(gap),
                weights=weights if isinstance(weights, str) else {k: float(v) for k, v in weights.items()}, space=space,
                fit_kappa=bool(fit_kappa), heights=[float(v) for v in maps["z"]], step=int(step),
                residual_rms=float(np.sqrt(np.mean(res.fun ** 2))), cost=best["cost"],
                x_err_formal=float(formal[0]), y_err_formal=float(formal[1]), angle_err_formal=float(formal[2]),
                coefficients=fit.coef.tolist(), symmetry=sym,
                arms=arm_positions(maps["current"][:, :, 0], maps["x"], maps["y"], (best["x"], best["y"]), best["angle_deg"], symmetry=symmetry),
                starts=runs, starts_at_best=len(same), starts_total=len(runs),
                start_spread=dict(x=float(np.ptp([r["x"] for r in same])), y=float(np.ptp([r["y"] for r in same])),
                                  angle_deg=float(max(abs(_dangle(r["angle_deg"], best["angle_deg"], period)) for r in same))))


TWIN_WEIGHTS = {"Co": 3.0, "N": 1.5, "C": 1.0, "H": 0.5}    # twin.py's CurrentSpec default
UNIT_WEIGHTS = {"Co": 1.0, "N": 1.0, "C": 1.0, "H": 1.0}
CARBON_WEIGHTS = {"Co": 1.0, "N": 0.5, "C": 1.5, "H": 1.0}

# one change at a time from locate()'s defaults; group 'template' varies the template and the fit, group 'planes'
# the current planes used (which also measures how far the pattern moves from plane to plane)
DEFAULT_VARIANTS = (
    ("kappa 0.7", "template", dict(kappa=0.7)),
    ("kappa 0.9", "template", dict(kappa=0.9)),
    ("kappa 1.4", "template", dict(kappa=1.4)),
    ("kappa 1.8", "template", dict(kappa=1.8)),
    ("kappa fitted", "template", dict(fit_kappa=True)),
    ("gap 2.5", "template", dict(gap=2.5)),
    ("gap 4.5", "template", dict(gap=4.5)),
    ("weights twin (fixed)", "template", dict(weights=TWIN_WEIGHTS)),
    ("weights unit (fixed)", "template", dict(weights=UNIT_WEIGHTS)),
    ("weights C-heavy (fixed)", "template", dict(weights=CARBON_WEIGHTS)),
    ("unit weights, kappa 0.8, gap 4", "template", dict(weights=UNIT_WEIGHTS, kappa=0.8, gap=4.0)),
    ("relative residual", "template", dict(space="relative")),
    ("planes 0.0", "planes", dict(heights=(0.0,))),
    ("planes 0.0-0.2", "planes", dict(heights=(0.0, 0.1, 0.2))),
    ("planes 0.4-0.6", "planes", dict(heights=(0.4, 0.5, 0.6))),
    ("planes 0.6-1.0", "planes", dict(heights=(0.6, 0.8, 1.0))),
    ("planes 0.0-1.0", "planes", dict(heights=(0.0, 0.2, 0.4, 0.6, 0.8, 1.0))),
)


def _complete_weights(change, order):
    """A variant's fixed weights with every element of the geometry: an element missing from TWIN_WEIGHTS takes twin.py's
    CURRENT_WEIGHTS_TABLE value (1.0 if it has none), from the unit and carbon-heavy weights 1.0. The variant itself if it has
    no fixed weights or lists every element (CoPc)."""
    weights = change.get("weights")
    if not isinstance(weights, dict) or all(e in weights for e in order):
        return change
    table = {}
    if weights is TWIN_WEIGHTS:
        try:
            from twin import CURRENT_WEIGHTS_TABLE as table
        except ImportError:
            table = {}
    return dict(change, weights={**weights, **{e: float(table.get(e, 1.0)) for e in order if e not in weights}})


def placement_spread(source=REAL_DATA_PATH, variants=DEFAULT_VARIANTS, base=None, geometry=GEOMETRY_PATH, symmetry=4):
    """locate() with its defaults (or `base` keyword changes) and with each variant (one change at a time), for a
    molecule of the given geometry and n-fold `symmetry` (angle differences modulo 360 / n).

    Returns dict(base=<locate result>, table=[dict(name, group, x, y, angle_deg, dx, dy, dangle, kappa, residual_rms)],
    groups={group: dict(x, y, angle_deg)} the full range (max - min) over the group's variants and the base,
    groups_all with the same for 'template', 'planes' and 'all').
    A fixed-weight variant is completed for elements it does not list (other geometries; _complete_weights)."""
    check_symmetry(geometry, symmetry)
    base = dict(base or {})
    order = Template(geometry).order
    variants = [(name, group, _complete_weights(change, order)) for name, group, change in variants]
    heights = set(np.round(np.atleast_1d(base.get("heights", DEFAULT_HEIGHTS)), 3))
    for _, _, change in variants:
        heights |= set(np.round(np.atleast_1d(change.get("heights", base.get("heights", DEFAULT_HEIGHTS))), 3))
    maps = _as_maps(source, sorted(heights))
    ref = locate(maps, geometry=geometry, symmetry=symmetry, **base)
    table = []
    for name, group, change in variants:
        r = locate(maps, geometry=geometry, symmetry=symmetry, **{**base, **change})
        table.append(dict(name=name, group=group, x=r["x"], y=r["y"], angle_deg=r["angle_deg"], dx=r["x"] - ref["x"],
                          dy=r["y"] - ref["y"], dangle=_dangle(r["angle_deg"], ref["angle_deg"], _period(symmetry)), kappa=r["kappa"],
                          residual_rms=r["residual_rms"], starts=f"{r['starts_at_best']}/{r['starts_total']}"))

    def ranges(rows):
        return dict(x=float(np.ptp([0.0] + [t["dx"] for t in rows])), y=float(np.ptp([0.0] + [t["dy"] for t in rows])),
                    angle_deg=float(np.ptp([0.0] + [t["dangle"] for t in rows])))

    groups = sorted({t["group"] for t in table})
    out = dict(base=ref, table=table, groups={g: ranges([t for t in table if t["group"] == g]) for g in groups})
    out["groups_all"] = dict(out["groups"], all=ranges(table))
    for g in ("template", "planes"):
        out["groups_all"].setdefault(g, dict(x=0.0, y=0.0, angle_deg=0.0))
    return out


def per_plane(source=REAL_DATA_PATH, heights=(0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0), **kwargs):
    """Placement from each plane alone: the template fit (locate's defaults or kwargs) and the template-free estimate.
    Planes without current (zero from 3 A in the real file) are skipped. Returns a list of dicts."""
    maps = _as_maps(source, heights)
    rows = []
    for i, z in enumerate(maps["z"]):
        img = maps["current"][:, :, i]
        if not np.any(img > 0):
            continue
        r = locate(maps, heights=(z,), **kwargs)
        s = r["symmetry"]
        rows.append(dict(z=float(z), x=r["x"], y=r["y"], angle_deg=r["angle_deg"], residual_rms=r["residual_rms"],
                         sym_x=s["x"], sym_y=s["y"], sym_angle_deg=s["angle_deg"], c4_misfit=s["c4_misfit"],
                         peak_na=float(img.max()), noise_na=float(maps["noise"][i])))
    return rows


# --- command line ----------------------------------------------------------------------------------
def _print_result(r, symmetry=4):
    n, period = int(symmetry), _period(symmetry)
    print(f"placement: x {r['x']:.3f} A, y {r['y']:.3f} A, angle {r['angle_deg']:.2f} deg (modulo {period:g}; direction of an arm, "
          f"counter-clockwise from +x)")
    print(f"  template: kappa {r['kappa']:.3f} /A{' (fitted)' if r['fit_kappa'] else ''}, gap {r['gap']:g} A, weights {r['weights']}, "
          f"{r['space']} residual, planes {r['heights']}, pixel step {r['step']}; residual {r['residual_rms']:.4f} rms")
    print(f"  formal 1-sigma (white-residual assumption, a lower bound): x {r['x_err_formal']:.4f}, y {r['y_err_formal']:.4f} A, "
          f"angle {r['angle_err_formal']:.3f} deg")
    print(f"  starts: {r['starts_at_best']} of {r['starts_total']} reached the best cost; among them x within {r['start_spread']['x']:.1e}, "
          f"y within {r['start_spread']['y']:.1e} A, angle within {r['start_spread']['angle_deg']:.1e} deg")
    others = [s for s in r["starts"] if s["cost"] > r["cost"] * (1.0 + 1e-4)]
    for s in others:
        print(f"    other minimum from start {np.round(s['start'], 2).tolist()}: x {s['x']:.3f}, y {s['y']:.3f}, angle {s['angle_deg']:.2f}, "
              f"cost {s['cost'] / r['cost']:.3f} x the best")
    s = r["symmetry"]
    nth = f"{n}{ {1: 'st', 2: 'nd', 3: 'rd'}.get(n, 'th')}"
    print(f"  template-free (C{n} centre, {nth}-harmonic angle) at the first plane: x {s['x']:.3f}, y {s['y']:.3f}, angle {s['angle_deg']:.2f}; "
          f"C{n} misfit {s['c4_misfit']:.3f} of the image variance")
    print(f"  arms at the first plane (deviation from angle + {period:g} k, radius): "
          + ", ".join(f"{d:+.2f} deg / {rad:.2f} A" for d, rad in r["arms"]))


def _print_spread(sp):
    print("spread: one change at a time from the defaults (planes 0.0, 0.2, 0.4; kappa 1.1; gap 3.3; free weights; linear)")
    for t in sp["table"]:
        print(f"  {t['group']:8s} {t['name']:32s} x {t['x']:.3f} ({t['dx']:+.3f})  y {t['y']:.3f} ({t['dy']:+.3f})  angle {t['angle_deg']:.2f} "
              f"({t['dangle']:+.2f})  kappa {t['kappa']:.2f}  residual {t['residual_rms']:.4f}  starts {t['starts']}")
    for g, v in sp["groups_all"].items():
        print(f"  range over {g:8s}: x {v['x']:.3f} A, y {v['y']:.3f} A, angle {v['angle_deg']:.2f} deg (full range, base included)")


def main(argv=None):
    p = argparse.ArgumentParser(description="Locate and orient the CoPc molecule (or another, with --geometry and --symmetry) from the /Current channel of a TipVoxel-format file.")
    p.add_argument("path", nargs="?", default=str(REAL_DATA_PATH))
    p.add_argument("--heights", type=float, nargs="+", default=list(DEFAULT_HEIGHTS))
    p.add_argument("--kappa", type=float, default=DEFAULT_KAPPA)
    p.add_argument("--gap", type=float, default=DEFAULT_GAP)
    p.add_argument("--no-spread", action="store_true", help="skip the variants (about a minute)")
    p.add_argument("--per-plane", action="store_true", help="also fit each plane from 0 to 2 A alone")
    p.add_argument("--json", help="write the result as JSON to this path")
    p.add_argument("--geometry", default=str(GEOMETRY_PATH), help="the molecule's .xyz (default: CoPc)")
    p.add_argument("--symmetry", type=int, default=4, help="n of the molecule's n-fold rotation axis (4 for CoPc)")
    a = p.parse_args(argv)
    print(f"file: {a.path} (/Current only)")
    base = dict(heights=tuple(a.heights), kappa=a.kappa, gap=a.gap)
    if a.no_spread:
        r = locate(a.path, geometry=a.geometry, symmetry=a.symmetry, **base)
        _print_result(r, a.symmetry)
    else:
        sp = placement_spread(a.path, base=base, geometry=a.geometry, symmetry=a.symmetry)
        r = sp["base"]
        _print_result(r, a.symmetry)
        _print_spread(sp)
        t, pl = sp["groups_all"]["template"], sp["groups_all"]["planes"]
        print(f"RESULT: x {r['x']:.2f} +- {t['x'] / 2:.2f} (template) +- {pl['x'] / 2:.2f} (planes) A, "
              f"y {r['y']:.2f} +- {t['y'] / 2:.2f} +- {pl['y'] / 2:.2f} A, "
              f"angle {r['angle_deg']:.2f} +- {t['angle_deg'] / 2:.2f} +- {pl['angle_deg'] / 2:.2f} deg (half-ranges)")
        r = dict(r, spread=sp)
    if a.per_plane:
        print("per plane (template fit | template-free):")
        for row in per_plane(a.path, kappa=a.kappa, gap=a.gap, geometry=a.geometry, symmetry=a.symmetry):
            print(f"  z {row['z']:.2f}: x {row['x']:.3f} y {row['y']:.3f} angle {row['angle_deg']:.2f} | x {row['sym_x']:.3f} "
                  f"y {row['sym_y']:.3f} angle {row['sym_angle_deg']:.2f} (C{a.symmetry} misfit {row['c4_misfit']:.3f}); peak {row['peak_na'] * 1e3:.1f} pA, "
                  f"noise {row['noise_na'] * 1e3:.2f} pA")
    if a.json:
        Path(a.json).write_text(json.dumps(r, indent=1, default=float))


if __name__ == "__main__":
    main()
