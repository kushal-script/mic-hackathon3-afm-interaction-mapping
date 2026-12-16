"""Place the CoPc molecule (centre and in-plane rotation) from the current map alone (plan Part C, step 7).

DRAFT: docstring with measured numbers is filled in below once the checks have run.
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
SYMMETRY_RADIUS = 8.0                   # A: disc over which the template-free C4 centre is judged
HARMONIC_ANNULUS = (4.0, 8.0)           # A: annulus of the template-free 4th-harmonic angle (benzo lobes and outer H)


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
    """Atoms rotated counter-clockwise by angle_deg about the Co (the origin of copc.xyz) and moved to (x0, y0):
    the convention of twin.place_molecule. In copc.xyz the four arms (pyrrole N, benzo rings) lie along +-x and +-y,
    so angle_deg is the direction of an arm, defined modulo 90."""
    a = math.radians(angle_deg)
    c, s = math.cos(a), math.sin(a)
    return np.column_stack([x0 + c * xyz[:, 0] - s * xyz[:, 1], y0 + s * xyz[:, 0] + c * xyz[:, 1]])


class Template:
    """Per-element current images of the planar molecule: T_e = sum over atoms a of element e of
    exp(-2 kappa (sqrt(rho_a^2 + d^2) - d)), with d = z + gap the apex height above the molecule plane."""

    def __init__(self, geometry=GEOMETRY_PATH):
        elements, xyz = read_geometry(geometry)
        self.elements, self.xyz = elements, xyz
        self.onehot = np.array([[1.0 if e == el else 0.0 for e in elements] for el in ELEMENTS])

    def images(self, p, X, Y, d, kappa):
        """(len(d), 4, len(X)) per-element images at placement p = (x0, y0, angle_deg)."""
        at = place(self.xyz, *p)
        rho2 = (X[None, :] - at[:, 0:1]) ** 2 + (Y[None, :] - at[:, 1:2]) ** 2
        out = np.empty((len(d), len(ELEMENTS), len(X)))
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
        self.weights = None if weights in (None, "free") else np.array([float(weights[e]) for e in ELEMENTS])
        self.n_linear = len(self.d) * (2 if self.weights is not None else len(ELEMENTS) + 1)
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


def _wrap90(a):
    return float(np.mod(a, 90.0))


def _dangle(a, b):
    """Signed difference a - b modulo 90, in [-45, 45)."""
    return float((a - b + 45.0) % 90.0 - 45.0)


def _fit_from(fit, start, max_nfev=200):
    q0 = list(start) + ([fit.kappa] if fit.fit_kappa else [])
    lo = [-np.inf, -np.inf, -np.inf] + ([0.2] if fit.fit_kappa else [])
    hi = [np.inf, np.inf, np.inf] + ([5.0] if fit.fit_kappa else [])
    res = least_squares(fit.residual, q0, x_scale=[0.1, 0.1, 1.0] + ([0.1] if fit.fit_kappa else []),
                        bounds=(lo, hi), xtol=1e-10, ftol=1e-12, gtol=1e-12, max_nfev=max_nfev)
    return res


# --- template-free estimate: C4 centre and 4th-harmonic angle ------------------------------------
def _interp(image, x, y, px, py):
    """Cubic interpolation of image [y, x] at points (px, py) given in A."""
    return map_coordinates(image, [(py - y[0]) / (y[1] - y[0]), (px - x[0]) / (x[1] - x[0])], order=3, mode="nearest")


def symmetry_placement(image, x, y, start=None, radius=SYMMETRY_RADIUS, annulus=HARMONIC_ANNULUS, spacing=0.2):
    """Template-free placement of a D4h pattern in one image [y, x]: the centre about which the image best
    repeats itself under 90, 180 and 270 degree rotations (disc of `radius`), and the mirror axis from the phase of
    the image's 4th angular harmonic in `annulus` about that centre: angle = arg(a4) / 4 modulo 90, which is the
    direction of the brighter of the two mirror families (the arms, if the arms are brighter in the annulus;
    otherwise the diagonals, 45 deg away). Returns dict(x, y, angle_deg, c4_misfit (relative), harmonic (|a4| relative))."""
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

    def cost(c):
        ref = _interp(image, x, y, c[0] + gx, c[1] + gy)
        total = 0.0
        for rx, ry in ((-gy, gx), (-gx, -gy), (gy, -gx)):
            total += np.mean((ref - _interp(image, x, y, c[0] + rx, c[1] + ry)) ** 2)
        return total / (3.0 * scale)

    res = minimize(cost, np.asarray(start, float), method="Nelder-Mead", options=dict(xatol=1e-5, fatol=1e-14, maxiter=2000))
    cx, cy = res.x
    r = np.arange(annulus[0], annulus[1] + 1e-9, 0.05)
    phi = np.radians(np.arange(0.0, 360.0, 0.5))
    R, P = np.meshgrid(r, phi)
    vals = _interp(image, x, y, cx + R * np.cos(P), cy + R * np.sin(P))
    vals = vals - vals.mean()
    a4 = np.sum(R * vals * np.exp(-4j * P))
    return dict(x=float(cx), y=float(cy), angle_deg=_wrap90(math.degrees(np.angle(a4)) / 4.0), c4_misfit=float(res.fun),
                harmonic=float(abs(a4) / max(np.sum(R * np.abs(vals)), 1e-300)))


# --- the public entry point --------------------------------------------------------------------------
def locate(source=REAL_DATA_PATH, heights=DEFAULT_HEIGHTS, kappa=DEFAULT_KAPPA, gap=DEFAULT_GAP, weights="free",
           space="linear", fit_kappa=False, step=2, starts=None, geometry=GEOMETRY_PATH, angle_scan_deg=3.0):
    """Centre (x, y in A) and rotation (deg, modulo 90; the direction of an arm) of the molecule from the current.

    source   path of a TipVoxel-format .h5 (only /Current is read, at `heights`), or a dict as read_current returns
             (then the planes at `heights` are taken from it).
    template kappa (1/A), gap (A), weights: 'free' (per-plane non-negative element weights, solved exactly at every
             step) or a dict {Co, N, C, H} of fixed weights (then one amplitude per plane); a constant background
             per plane is always free. fit_kappa: also fit kappa.
    space    'linear' (each plane scaled by its maximum) or 'relative' (residual divided by the current itself,
             floored at 1% of the plane's maximum; close to a fit of log I).
    starts   list of (x, y, angle) starts; default: the template-free symmetry estimate, its best angle on a
             `angle_scan_deg` scan, and the four starts 22.5 deg apart at that centre, plus +-0.7 A shifts.

    Returns a dict: x, y, angle_deg, kappa, the fit's residual (rms, relative to each plane's maximum), formal
    1-sigma errors (from the Jacobian with the residual taken as white noise; a lower bound, the residual is model
    error), the template-free estimate, every start's result, and the spread over starts that reached the best cost."""
    maps = _as_maps(source, heights)
    template = Template(geometry)
    fit = _Fit(maps, template, step, kappa, gap, weights, space, fit_kappa)
    sym = symmetry_placement(maps["current"][:, :, 0], maps["x"], maps["y"])
    if starts is None:
        scan = np.arange(0.0, 90.0, angle_scan_deg)
        q = [sym["x"], sym["y"]]
        cost = [float(np.sum(fit.residual(q + [a] + ([kappa] if fit_kappa else [])) ** 2)) for a in scan]
        best = float(scan[int(np.argmin(cost))])
        starts = [(sym["x"], sym["y"], best)] + [(sym["x"], sym["y"], _wrap90(best + o)) for o in (22.5, 45.0, 67.5)]
        starts += [(sym["x"] + dx, sym["y"] + dy, best) for dx, dy in ((0.7, 0.0), (-0.7, 0.0), (0.0, 0.7), (0.0, -0.7))]
    runs = []
    for s in starts:
        res = _fit_from(fit, s)
        runs.append(dict(start=tuple(float(v) for v in s), x=float(res.x[0]), y=float(res.x[1]), angle_deg=_wrap90(res.x[2]),
                         kappa=float(res.x[3]) if fit_kappa else float(kappa), cost=float(2.0 * res.cost), nfev=int(res.nfev),
                         _res=res))
    best = min(runs, key=lambda r: r["cost"])
    res = best.pop("_res")
    for r in runs:
        r.pop("_res", None)
    fit.residual(res.x, keep=True)
    m, n = res.fun.size, res.x.size + fit.n_linear
    sigma2 = float(np.sum(res.fun ** 2)) / max(m - n, 1)
    try:
        cov = np.linalg.inv(res.jac.T @ res.jac) * sigma2
        formal = np.sqrt(np.clip(np.diag(cov), 0.0, None))
    except np.linalg.LinAlgError:
        formal = np.full(res.x.size, np.nan)
    same = [r for r in runs if r["cost"] <= best["cost"] * (1.0 + 1e-6) + 1e-15]
    out = dict(x=best["x"], y=best["y"], angle_deg=best["angle_deg"], kappa=best["kappa"], gap=float(gap),
               weights=weights if isinstance(weights, str) else dict(weights), space=space, heights=[float(v) for v in maps["z"]],
               step=int(step), residual_rms=float(np.sqrt(np.mean(res.fun ** 2))), cost=best["cost"],
               x_err_formal=float(formal[0]), y_err_formal=float(formal[1]), angle_err_formal=float(formal[2]),
               coefficients=fit.coef.tolist(), symmetry=sym, starts=runs,
               starts_at_best=len(same), starts_total=len(runs),
               start_spread=dict(x=float(np.ptp([r["x"] for r in same])), y=float(np.ptp([r["y"] for r in same])),
                                 angle_deg=float(max(abs(_dangle(r["angle_deg"], best["angle_deg"])) for r in same))))
    return out
