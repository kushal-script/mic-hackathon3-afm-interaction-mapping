"""The reference every acquisition method is scored against, and the organizers' pipeline as baseline.

Nothing here touches the simulator: it reads the full stored volume, which only the scoring
side may do.

What the reference is
---------------------
1. Frequency shift. The stored volume itself, sampled at 100 standard heights from 0 to 10 A
   (denser near the surface). This is the truth of the simulated world and the target of the
   model-free score.

2. Molecule-specific potential energy and force, on the same lattice:

       U_mol(x, y, z) = C10[ df(x, y, .) - df_substrate(.) ](z)

   - df_substrate is the mean of df over four 1 A squares in the corners of the frame, which
     are bare gold. An estimate is converted with its own mean over the same squares.
   - C10 is the exact conversion of pes.py (frequency shift is the force gradient averaged
     over the swing; the force gradient is the unknown), with energy and force set to zero
     at 10 A. It is one fixed linear map, so the same map converts anyone's estimate.
   - Above 1 A each constant-height image is first averaged with the organizers' own 5 x 5
     pixel kernel (Wang et al., ACS Nano 18, 4495 (2024)). The stored volume carries about
     0.02 Hz of pixel noise; integrated twice it puts 5 meV of scatter on every pixel, which
     is not the molecule. At and below 1 A the stored values are used as they are: there the
     kernel would remove real structure (up to 0.4 Hz) and the noise costs nothing in energy.
   - Why 10 A: above it the contrast between molecule and gold is below the noise, and what
     lateral differences the stored volume has there are too small to mean anything but, with
     the long lever arm of the double integral, large enough to move the energy by 3-15 meV.

3. Substrate potential: the conversion of df_substrate to 30 A, the top of the data, where
   energy and force are set to zero (the plan's assumption 5). A curve, the same everywhere.

   Total potential = substrate curve + molecule-specific part.

Scores
------
`score_frequency_shift` compares an estimated frequency-shift volume with the stored one at
positions the method did not measure. `score_energy` converts the estimate with the same map
as the reference and compares energies. Both are linear in the estimate's error.

The organizers' pipeline
------------------------
`organizers_pipeline` follows the 2024 paper on the full volume: 5 x 5 kernel at every height,
Sader-Jarvis to the top of the data, subtraction of the mean corner force, and a modified
Lennard-Jones (12, g) fit of every pixel's force curve from its minimum outward. Their step of
interpolating between measured planes is already in the file, whose 3001 heights are their
interpolation of 38 planes.

Options for other systems (17 Dec)
----------------------------------
Reference.build takes opt-in keywords; without them it builds exactly what it always built.
- molecule_fraction: "over the molecule" is where the closest-plane energy is below this
  fraction of its deepest value, for adsorbates too weak for the absolute -20 meV.
  molecule_mask: a boolean [y, x] mask given by the caller instead.
  molecule_fraction lies in (0, 1).
- kernel_a, corner_a: the kernel and the corner squares in angstrom (0.5 and 1.0 A are the
  5 and 10 pixels of the CoPc grid), for files with other pixel sizes, each axis with its own
  pixel size. A length becomes the nearest whole number of pixels, halves rounded up
  (to_pixels). The noise squares keep their ratio to the corner squares (1.5).
- substrate_mask: the substrate region, a [y, x] mask of the frame's shape (boolean, or 0/1)
  or rectangles (x_lo, x_hi, y_lo, y_hi) in angstrom, for frames without bare corners. It is
  stored as `corner_mask`, which the policies and scores already follow, and the noise is read
  there. Each connected part of it gets its own extra columns (strategies.corner_points), so a
  region of many small parts costs more acquisition time than four squares.
- z_top_molecule: where the molecule-specific energy and force are set to zero; at most the top
  of the data. The benchmark's policies measure up to 10 A (FittedColumns' z_hi, the step and
  wait heights) and refuse a lattice that goes higher, and the generated volumes' truth stops at
  10 A (twin.LATTICE_TOP).
- stiffness_n_per_m: the cantilever stiffness, for a file without the 'spring_constant'
  attribute, which TipVoxel's format does not require (pes.file_stiffness); meta records the
  stiffness used, as it always has.
An option that is used is recorded in `meta`; `settings` gives every one of them, with the
defaults for files saved before they existed. An empty molecule mask or substrate region
fails at build, and `check_masks` lets the benchmark refuse such a reference before it
acquires anything.

Units: angstrom, Hz, pN, meV. Arrays are indexed [y, x, z], like the file.
"""
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.ndimage import uniform_filter
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pes import MEV_PER_NM_A2, PN_PER_NM_A, Sensor, conversion_matrices, sader_jarvis_matrices  # noqa: E402

PROJECT_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_DIR / "data" / "zenodo_25105350" / "CoPc_Current_FrequencyShift_clean.h5"
REFERENCE_PATH = PROJECT_DIR / "data" / "derived" / "reference.npz"

Z_TOP_MOLECULE = 10.0     # the molecule-specific part is converted from data up to here
SMOOTH_ABOVE = 1.0        # the 5 x 5 kernel is applied above this height
KERNEL = 5                # pixels
CORNER = 10               # pixels: side of each corner square that defines the substrate
MOLECULE_BELOW_MEV = -20.0  # "over the molecule": reference energy at the closest plane below this
NOISE_CORNER = 15         # pixels: side of the squares the file's own noise figure was taken from
TIERS = {"0-1 A": (0.0, 1.0), "1-3 A": (1.0, 3.0), "3-10 A": (3.0, 10.0)}
MEV_PER_PN_A = MEV_PER_NM_A2 / PN_PER_NM_A


def load_volume(path=DATA_PATH, stiffness_n_per_m=None):
    """The full stored frequency-shift volume [y, x, z] with its axes and the sensor's constants (the stiffness given,
    or the file's 'spring_constant')."""
    import h5py
    with h5py.File(path, "r") as h:
        x, y, z = h["x"][...], h["y"][...], h["z"][...]
        df = h["FrequencyShift"][...]
    return x, y, z, df, Sensor.from_file(path, stiffness_n_per_m)


def corner_mask(shape, side=CORNER):
    """Four squares in the corners of a [y, x] frame; side in pixels, or (rows, columns) for rectangles."""
    sy, sx = (side, side) if np.isscalar(side) else (int(side[0]), int(side[1]))
    mask = np.zeros(shape, dtype=bool)
    mask[:sy, :sx] = mask[:sy, -sx:] = mask[-sy:, :sx] = mask[-sy:, -sx:] = True
    return mask


def pixel_size(axis):
    return float(np.median(np.diff(np.asarray(axis, dtype=float))))


def to_pixels(length_a, pixel_a, odd=False):
    """The whole number of pixels closest to a length (at least 1); with odd, the closest odd number (a centred kernel).
    A half is rounded up (to within 1e-9 pixel, so that 1.5 A in pixels of 0.12 A is 13, whatever the last bits of 0.12)."""
    n = length_a / pixel_a
    half_up = lambda v: int(math.floor(v + 0.5 + 1e-9))  # noqa: E731
    return max(1, 2 * half_up((n - 1.0) / 2.0) + 1) if odd else max(1, half_up(n))


def region_mask(x, y, region):
    """A region as a boolean [y, x] mask, from a mask of that shape (boolean, or of 0 and 1) or from rectangles
    (x_lo, x_hi, y_lo, y_hi) in angstrom."""
    region = np.asarray(region)
    shape = (len(y), len(x))
    if region.dtype != bool and region.shape == shape and region.size and np.isin(region, (0, 1)).all():
        region = region.astype(bool)
    if region.dtype == bool:
        if region.shape != shape:
            raise ValueError(f"a mask of shape {region.shape} was given for a frame of {shape} pixels [y, x]")
        return region.copy()
    try:
        boxes = np.atleast_2d(region.astype(float))
    except (TypeError, ValueError):
        boxes = np.zeros((0, 0))
    if boxes.ndim != 2 or boxes.shape[1] != 4:
        raise ValueError(f"a region is a [y, x] mask of the frame's shape {shape} (boolean, or of 0 and 1) or rectangles "
                         f"(x_lo, x_hi, y_lo, y_hi) in angstrom, not an array of shape {region.shape}")
    xx, yy = np.meshgrid(np.asarray(x, dtype=float), np.asarray(y, dtype=float))
    mask = np.zeros(xx.shape, dtype=bool)
    for x_lo, x_hi, y_lo, y_hi in boxes:
        mask |= (xx >= x_lo - 1e-9) & (xx <= x_hi + 1e-9) & (yy >= y_lo - 1e-9) & (yy <= y_hi + 1e-9)
    return mask


def sample_heights(volume, z, heights):
    """Linear interpolation of a [..., z] array at the given heights."""
    i = np.clip(np.searchsorted(z, heights), 1, len(z) - 1)
    t = (heights - z[i - 1]) / (z[i] - z[i - 1])
    return volume[..., i - 1] * (1.0 - t) + volume[..., i] * t


def _rms(values):
    values = np.asarray(values, dtype=float)
    return float(np.sqrt(np.mean(values ** 2))) if values.size else float("nan")


class Reference:
    """Reference frequency shift, energy and force on a fixed lattice, the conversion that made them, and the scores."""

    _ARRAYS = ("x", "y", "z", "z_substrate", "df_raw", "df", "substrate_df", "substrate_df_full", "to_energy", "to_force",
               "to_shift", "to_energy_full", "to_force_full", "energy", "substrate_energy", "substrate_force",
               "corner_mask", "molecule_mask", "pixel_noise_hz")

    def __init__(self, meta, **arrays):
        self.meta = meta
        for name in self._ARRAYS:
            setattr(self, name, arrays[name])
        self.sensor = Sensor(meta["f0_hz"], meta["stiffness_n_per_m"], meta["amplitude_a"])
        self._force = None

    # --- building, saving, loading -----------------------------------------------------
    @classmethod
    def build(cls, data_path=DATA_PATH, *, molecule_fraction=None, molecule_mask=None, kernel_a=None, corner_a=None,
              substrate_mask=None, z_top_molecule=None, stiffness_n_per_m=None):
        """The reference of a stored volume. The keywords are the options for other systems (module text); none of them
        is needed for CoPc or the generated twins, and without them the arrays and meta are what they always were."""
        if molecule_fraction is not None and molecule_mask is not None:
            raise ValueError("give molecule_fraction or molecule_mask, not both")
        if corner_a is not None and substrate_mask is not None:
            raise ValueError("give corner_a or substrate_mask, not both")
        if molecule_fraction is not None and not 0.0 < float(molecule_fraction) < 1.0:
            raise ValueError(f"molecule_fraction must lie in (0, 1) (a fraction of the deepest closest-plane energy), not {molecule_fraction}")
        x, y, z_file, volume, sensor = load_volume(data_path, stiffness_n_per_m)
        z_top = Z_TOP_MOLECULE if z_top_molecule is None else float(z_top_molecule)
        if z_top_molecule is not None and not (SMOOTH_ABOVE < z_top <= float(z_file[-1])):
            raise ValueError(f"z_top_molecule must lie above {SMOOTH_ABOVE:g} A and at most at the top of the data of {Path(data_path).name} "
                             f"({float(z_file[-1]):g} A), not {z_top_molecule!r}")
        z, to_energy, to_force, to_shift = conversion_matrices(sensor, z_top)
        z_sub, to_energy_full, to_force_full, _ = conversion_matrices(sensor, float(z_file[-1]))
        shape = (len(y), len(x))
        dy, dx = pixel_size(y), pixel_size(x)
        kernel = (KERNEL, KERNEL) if kernel_a is None else (to_pixels(kernel_a, dy, odd=True), to_pixels(kernel_a, dx, odd=True))
        if substrate_mask is not None:
            corners = region_mask(x, y, substrate_mask)
            noise_corners = corners
        elif corner_a is not None:
            corners = corner_mask(shape, (to_pixels(corner_a, dy), to_pixels(corner_a, dx)))
            noise_side = NOISE_CORNER / CORNER * corner_a   # the noise squares keep their size relative to the corner squares
            noise_corners = corner_mask(shape, (to_pixels(noise_side, dy), to_pixels(noise_side, dx)))
        else:
            corners = corner_mask(shape)
            noise_corners = corner_mask(shape, NOISE_CORNER)  # the squares the file's own noise figure was taken from
        if not corners.any():
            raise ValueError(f"the substrate region of {Path(data_path).name} holds no pixel of the {shape[1]} x {shape[0]} frame")
        df_raw = sample_heights(volume, z_file, z).astype(float)
        smoothed = uniform_filter(df_raw, size=(kernel[0], kernel[1], 1), mode="nearest")
        df = np.where(z > SMOOTH_ABOVE, smoothed, df_raw)
        # the substrate curve is the corner mean of the reference's own values: the rule every estimate is held to
        substrate_df = df[corners].mean(axis=0)
        full = sample_heights(volume, z_file, z_sub).astype(float)
        full = np.where(z_sub > SMOOTH_ABOVE, uniform_filter(full, size=(kernel[0], kernel[1], 1), mode="nearest"), full)
        substrate_df_full = full[corners].mean(axis=0)
        del full
        energy = (df - substrate_df) @ to_energy.T
        pixel_noise = np.sqrt(np.mean((df_raw - smoothed)[noise_corners] ** 2, axis=0))
        threshold = MOLECULE_BELOW_MEV
        if molecule_mask is not None:
            molecule, threshold = region_mask(x, y, np.asarray(molecule_mask, dtype=bool)), None
        else:
            if molecule_fraction is not None:   # a fraction of the deepest value; nothing is "over the molecule" if nothing attracts
                threshold = float(molecule_fraction) * min(float(np.min(energy[:, :, 0])), 0.0)
            molecule = energy[:, :, 0] < threshold
        iy, ix = np.unravel_index(int(np.argmin(energy[:, :, 0])), energy.shape[:2])
        meta = dict(f0_hz=sensor.f0_hz, stiffness_n_per_m=sensor.stiffness_n_per_m, amplitude_a=sensor.amplitude_a,
                    z_top_molecule=z_top, z_top_substrate=float(z_file[-1]), smooth_above=SMOOTH_ABOVE, kernel=KERNEL,
                    corner=CORNER, molecule_below_mev=threshold, data_file=Path(data_path).name,
                    deepest_site=[float(x[ix]), float(y[iy])])
        # the options used, and only those, are recorded (a default build keeps the meta it always had)
        if kernel_a is not None:
            meta.update(kernel=kernel[0] if kernel[0] == kernel[1] else list(kernel), kernel_a=float(kernel_a))
        if corner_a is not None:
            side = (to_pixels(corner_a, dy), to_pixels(corner_a, dx))
            meta.update(corner=side[0] if side[0] == side[1] else list(side), corner_a=float(corner_a))
        if substrate_mask is not None:
            region = np.asarray(substrate_mask)
            meta.update(corner=None, substrate_region="mask" if region.dtype == bool else np.atleast_2d(region.astype(float)).tolist(),
                        substrate_pixels=int(corners.sum()))
        if molecule_fraction is not None:
            meta["molecule_fraction"] = float(molecule_fraction)
        if molecule_mask is not None:
            meta["molecule_mask"] = "user"
        reference = cls(meta, x=x, y=y, z=z, z_substrate=z_sub, df_raw=df_raw, df=df, substrate_df=substrate_df,
                        substrate_df_full=substrate_df_full, to_energy=to_energy, to_force=to_force, to_shift=to_shift,
                        to_energy_full=to_energy_full, to_force_full=to_force_full, energy=energy,
                        substrate_energy=to_energy_full @ substrate_df_full, substrate_force=to_force_full @ substrate_df_full,
                        corner_mask=corners, molecule_mask=molecule, pixel_noise_hz=pixel_noise)
        reference.check_masks()
        return reference

    @property
    def settings(self):
        """How the reference was built: every option of `build`, with the defaults for what its meta does not record
        (files saved before 17 Dec record none of them)."""
        m = self.meta
        if m.get("molecule_mask") == "user":
            molecule = "user mask"
        elif "molecule_fraction" in m:
            molecule = f"below {m['molecule_fraction']:g} of the deepest closest-plane energy ({m['molecule_below_mev']:.2f} meV)"
        else:
            molecule = f"below {m.get('molecule_below_mev', MOLECULE_BELOW_MEV):g} meV at the closest plane"
        return dict(molecule=molecule, molecule_fraction=m.get("molecule_fraction"), molecule_below_mev=m.get("molecule_below_mev", MOLECULE_BELOW_MEV),
                    kernel=m.get("kernel", KERNEL), kernel_a=m.get("kernel_a"), corner=m.get("corner", CORNER), corner_a=m.get("corner_a"),
                    substrate_region=m.get("substrate_region", "corners"), substrate_pixels=int(np.sum(self.corner_mask)),
                    z_top_molecule=m.get("z_top_molecule", Z_TOP_MOLECULE))

    def check_masks(self):
        """Raise ValueError if the molecule mask or the substrate region is empty, so that nothing could be scored. Called by
        build, by score_energy, and by the benchmark when it sets up a run (benchmark.reference_for), before any acquisition."""
        name = self.meta.get("data_file", "the volume")
        if not np.any(self.corner_mask):
            raise ValueError(f"the substrate region of the reference of {name} is empty; build it with corner_a or substrate_mask")
        if not np.any(self.molecule_mask):
            raise ValueError(f"the molecule mask of the reference of {name} is empty ({self.settings['molecule']}; the deepest molecule-specific "
                             f"energy at the closest plane is {float(np.min(self.energy[:, :, 0])):.2f} meV): build it with molecule_fraction "
                             f"(for example 0.2) or molecule_mask")

    def save(self, path=REFERENCE_PATH):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        arrays = {name: getattr(self, name) for name in self._ARRAYS}
        for name in ("df_raw", "df", "energy"):
            arrays[name] = arrays[name].astype(np.float32)
        np.savez_compressed(path, meta=json.dumps(self.meta), **arrays)
        return path

    @classmethod
    def load(cls, path=REFERENCE_PATH):
        with np.load(path) as f:
            meta = json.loads(str(f["meta"]))
            arrays = {name: f[name] for name in cls._ARRAYS}
        for name in ("df_raw", "df", "energy"):
            arrays[name] = arrays[name].astype(float)
        return cls(meta, **arrays)

    @classmethod
    def get(cls, path=REFERENCE_PATH, data_path=DATA_PATH):
        """Load the saved reference, or build and save it if it is missing or older than the data file."""
        path = Path(path)
        if path.exists() and path.stat().st_mtime >= Path(data_path).stat().st_mtime:
            return cls.load(path)
        reference = cls.build(data_path)
        reference.save(path)
        return reference

    # --- the same conversion for the reference and for anyone's estimate -----------------
    def molecule_energy(self, df_volume, substrate_df=None):
        """Molecule-specific energy (meV) of a frequency-shift array [..., z] given at `self.z`.
        The substrate curve defaults to the array's own mean over the corner squares."""
        df_volume = np.asarray(df_volume, dtype=float)
        if substrate_df is None:
            substrate_df = df_volume[self.corner_mask].mean(axis=0)
        return (df_volume - substrate_df) @ self.to_energy.T

    def molecule_force(self, df_volume, substrate_df=None):
        df_volume = np.asarray(df_volume, dtype=float)
        if substrate_df is None:
            substrate_df = df_volume[self.corner_mask].mean(axis=0)
        return (df_volume - substrate_df) @ self.to_force.T

    @property
    def force(self):
        """Reference molecule-specific force (pN), [y, x, z]."""
        if self._force is None:
            self._force = (self.df - self.substrate_df) @ self.to_force.T
        return self._force

    def total_energy(self):
        """Reference total energy (meV), [y, x, z]: substrate curve plus molecule-specific part."""
        return self.energy + np.interp(self.z, self.z_substrate, self.substrate_energy)

    def site(self, x, y):
        """Index [iy, ix] of the lattice pixel nearest to (x, y)."""
        return int(np.argmin(np.abs(self.y - y))), int(np.argmin(np.abs(self.x - x)))

    # --- scores --------------------------------------------------------------------------
    def held_out(self, measured_xy=None, radius=0.05):
        """Pixels [y, x] farther than `radius` from every lateral position the method measured."""
        mask = np.ones(self.energy.shape[:2], dtype=bool)
        if measured_xy is not None and len(measured_xy):
            xx, yy = np.meshgrid(self.x, self.y)
            distance, _ = cKDTree(np.atleast_2d(np.asarray(measured_xy, dtype=float))).query(np.column_stack([xx.ravel(), yy.ravel()]))
            mask = (distance > radius).reshape(mask.shape)
        return mask

    def score_frequency_shift(self, df_hat, std_hat=None, measured_xy=None, radius=0.05):
        """Error of an estimated frequency-shift volume [y, x, z] (given at `self.z`) at positions not measured.

        The target is the stored volume. Its own pixel noise (`pixel_noise_hz`, about 0.02 Hz)
        cannot be predicted from neighbouring positions, so it is a floor for every method that
        does not visit every pixel; `rms_smooth_hz` is the error against the reference's
        smoothed values, which has no such floor above 1 A.
        """
        df_hat = np.asarray(df_hat, dtype=float)
        held = self.held_out(measured_xy, radius)
        error = (df_hat - self.df_raw)[held]
        in_molecule = self.molecule_mask[held]
        out = dict(n_held_out=int(held.sum()), rms_hz=_rms(error), rms_molecule_hz=_rms(error[in_molecule]),
                   rms_smooth_hz=_rms((df_hat - self.df)[held]), max_abs_hz=float(np.max(np.abs(error))) if error.size else float("nan"),
                   rms_by_tier_hz={name: _rms(error[:, (self.z >= lo) & (self.z <= hi)]) for name, (lo, hi) in TIERS.items()})
        if std_hat is not None:
            out["coverage_95"] = float(np.mean(np.abs(error) <= 1.96 * np.asarray(std_hat, dtype=float)[held]))
        return out

    def score_energy(self, df_hat, energy_std=None, substrate_df=None):
        """Error of the molecule-specific energy obtained from an estimated frequency-shift volume [y, x, z],
        converted exactly as the reference was. Over the molecule unless stated."""
        if not np.any(self.molecule_mask):
            self.check_masks()
        error = self.molecule_energy(df_hat, substrate_df) - self.energy
        mol = self.molecule_mask
        iy, ix = self.site(*self.meta["deepest_site"])
        offset = float(np.mean(error[mol][:, 0]))   # the part common to every position: an error of the substrate curve
        out = dict(rms_closest_plane_mev=_rms(error[mol][:, 0]), rms_below_3a_mev=_rms(error[mol][:, self.z <= 3.0]),
                   rms_frame_closest_plane_mev=_rms(error[:, :, 0]), max_abs_closest_plane_mev=float(np.max(np.abs(error[mol][:, 0]))),
                   deepest_site_error_mev=float(error[iy, ix, 0]), offset_mev=offset, rms_contrast_mev=_rms(error[mol][:, 0] - offset))
        if energy_std is not None:
            energy_std = np.asarray(energy_std, dtype=float)
            if energy_std.ndim == 2:   # given for the closest plane only
                out["coverage_95"] = float(np.mean(np.abs(error[mol][:, 0]) <= 1.96 * energy_std[mol]))
            else:
                out["coverage_95"] = float(np.mean(np.abs(error[mol]) <= 1.96 * energy_std[mol]))
        return out

    def score_substrate(self, substrate_df_full_hat):
        """Error (meV) of the substrate energy at the closest plane from an estimated substrate curve at `self.z_substrate`."""
        estimate = self.to_energy_full @ np.asarray(substrate_df_full_hat, dtype=float)
        return dict(closest_plane_error_mev=float(estimate[0] - self.substrate_energy[0]),
                    rms_mev=_rms(estimate - self.substrate_energy))


# --- the organizers' 2024 pipeline ----------------------------------------------------------
def mie_fit(z, force, d=3.2, z_max=Z_TOP_MOLECULE, g_grid=None):
    """Fit F(z) = A / (z + d)^13 - B / (z + d)^(g + 1) to every row of `force` (pN), from its minimum outward.

    This is the force of the paper's modified Lennard-Jones potential (their eq. 4, a Mie
    (12, g) potential in r = z + d), with d fixed as they do. For a given g the model is linear
    in A and B, so g is scanned and the two are solved exactly; g is then refined by a parabola
    through the best three. Returns a dict of arrays: epsilon_mev (well depth), g, z_eq
    (equilibrium height on the data's axis), rms_pn (misfit) and valid.
    """
    g_grid = np.arange(2.0, 9.0001, 0.05) if g_grid is None else np.asarray(g_grid, dtype=float)
    use = z <= z_max
    z, f = np.asarray(z, dtype=float)[use], np.asarray(force, dtype=float)[:, use]
    r = z + d
    weight = (np.arange(len(z))[None, :] >= np.argmin(f, axis=1)[:, None]).astype(float)
    wf = weight * f
    n = weight.sum(axis=1)
    p1 = r ** -13.0
    s11, s1f, sff = weight @ (p1 * p1), wf @ p1, (wf * f).sum(axis=1)

    def solve(p2):
        """p2: (heights,) or (rows, heights). Best A, B and residual sum of squares for each row."""
        if p2.ndim == 1:
            s22, s12, s2f = weight @ (p2 * p2), weight @ (p1 * p2), wf @ p2
        else:
            s22, s12, s2f = (weight * p2 * p2).sum(axis=1), (weight * p2 * p1).sum(axis=1), (wf * p2).sum(axis=1)
        det = s11 * s22 - s12 ** 2
        det = np.where(np.abs(det) > 0, det, np.nan)
        a, b = (s1f * s22 - s12 * s2f) / det, (s12 * s1f - s11 * s2f) / det
        return a, b, sff - a * s1f + b * s2f

    rss = np.stack([solve(r ** -(g + 1.0))[2] for g in g_grid], axis=1)
    rss = np.where(np.isfinite(rss), rss, np.inf)
    k = np.argmin(rss, axis=1)
    interior = (k > 0) & (k < len(g_grid) - 1)
    kc = np.clip(k, 1, len(g_grid) - 2)
    rows = np.arange(len(k))
    left, mid, right = rss[rows, kc - 1], rss[rows, kc], rss[rows, kc + 1]
    curvature = left - 2.0 * mid + right
    with np.errstate(divide="ignore", invalid="ignore"):
        shift = np.where(interior & (curvature > 0) & np.isfinite(curvature), 0.5 * (left - right) / curvature, 0.0)
    g = g_grid[kc] + np.clip(shift, -1.0, 1.0) * (g_grid[1] - g_grid[0])
    g = np.where(interior, g, g_grid[k])
    a, b, rss_best = solve(r[None, :] ** -(g[:, None] + 1.0))
    with np.errstate(divide="ignore", invalid="ignore"):
        r_eq = (a / b) ** (1.0 / (12.0 - g))
        epsilon = MEV_PER_PN_A * ((b / g) * r_eq ** -g - (a / 12.0) * r_eq ** -12.0)
    valid = interior & np.isfinite(epsilon) & (a > 0) & (b > 0) & (epsilon > 0)
    return dict(epsilon_mev=np.where(valid, epsilon, np.nan), g=np.where(valid, g, np.nan), z_eq=np.where(valid, r_eq - d, np.nan),
                rms_pn=np.sqrt(np.maximum(rss_best, 0.0) / np.maximum(n, 1.0)), valid=valid)


@dataclass(frozen=True)
class OrganizersResult:
    z: np.ndarray             # uniform heights kept (up to z_keep)
    energy: np.ndarray        # molecule-specific energy (meV), [y, x, z]
    force: np.ndarray         # molecule-specific force (pN), [y, x, z]
    substrate_energy: np.ndarray  # corner-mean energy (meV) on z
    min_force: np.ndarray     # most attractive molecule-specific force (pN), [y, x] (their Fig. 7a)
    epsilon_mev: np.ndarray   # equilibrium energy from the fit, [y, x] (their Fig. 7b)
    g: np.ndarray             # fitted exponent, [y, x]
    z_eq: np.ndarray          # equilibrium height, [y, x]
    valid: np.ndarray         # where the fit is meaningful, [y, x]
    settings: dict


def organizers_pipeline(volume, z_file, sensor, kernel=KERNEL, corner=5, z_step=5, z_top=None, z_keep=Z_TOP_MOLECULE, d=3.2, rows=25,
                        substrate_mask=None):
    """The 2024 paper's processing on the full volume [y, x, z].

    kernel: their averaging kernel, applied to every constant-height image. corner: side of the
    corner squares whose force curves are averaged (5 x 5 = their 25 curves per corner).
    z_step: every z_step-th stored height is used (5 gives 0.05 A). z_top: where the
    Sader-Jarvis integral stops; None is the top of the data, as in the paper. z_keep: heights
    up to here are returned and fitted. d: the fixed offset of the fit (they use 3.2 to 3.65 A).
    substrate_mask: a boolean [y, x] region averaged instead of the corner squares (17 Dec, for frames
    without bare corners; a reference's own `corner_mask` can be given). Rectangles in angstrom must first be
    made a mask with region_mask(x, y, rectangles), since this function is not given the axes.
    """
    z = np.asarray(z_file, dtype=float)[::z_step]
    if z_top is not None:
        z = z[z <= z_top + 1e-9]
    smoothed = uniform_filter(volume[:, :, ::z_step][:, :, :len(z)], size=(kernel, kernel, 1), mode="nearest")
    to_energy, to_force = sader_jarvis_matrices(z, sensor)
    keep = int(np.searchsorted(z, z_keep + 1e-9))
    energy = np.empty(smoothed.shape[:2] + (keep,))
    force = np.empty_like(energy)
    for r0 in range(0, smoothed.shape[0], rows):       # in blocks of rows, to keep memory small
        block = smoothed[r0:r0 + rows].astype(float)
        energy[r0:r0 + rows] = (block @ to_energy)[:, :, :keep]
        force[r0:r0 + rows] = (block @ to_force)[:, :, :keep]
    if substrate_mask is not None and np.shape(substrate_mask) != energy.shape[:2]:
        raise ValueError(f"substrate_mask must be a [y, x] mask of shape {energy.shape[:2]}; for rectangles use region_mask(x, y, ...) first")
    corners = corner_mask(energy.shape[:2], corner) if substrate_mask is None else np.asarray(substrate_mask, dtype=bool)
    substrate_energy = energy[corners].mean(axis=0)
    energy -= substrate_energy
    force -= force[corners].mean(axis=0)
    fit = mie_fit(z[:keep], force.reshape(-1, keep), d=d, z_max=z_keep)
    shape = energy.shape[:2]
    settings = dict(kernel=kernel, corner=corner, z_spacing=float(z[1] - z[0]), z_top=float(z[-1]), d=d)
    if substrate_mask is not None:
        settings.update(corner=None, substrate_pixels=int(corners.sum()))
    return OrganizersResult(z[:keep], energy, force, substrate_energy, force.min(axis=2), fit["epsilon_mev"].reshape(shape),
                            fit["g"].reshape(shape), fit["z_eq"].reshape(shape), fit["valid"].reshape(shape), settings)


if __name__ == "__main__":
    reference = Reference.build()
    saved = reference.save()
    iy, ix = reference.site(*reference.meta["deepest_site"])
    print(f"reference saved to {saved} ({saved.stat().st_size / 1e6:.1f} MB)")
    print(f"deepest molecule-specific energy at the closest plane: {reference.energy[iy, ix, 0]:.1f} meV at x = {reference.x[ix]:.1f}, y = {reference.y[iy]:.1f} A")
    print(f"substrate energy at the closest plane (zero at {reference.meta['z_top_substrate']:.0f} A): {reference.substrate_energy[0]:.1f} meV")
