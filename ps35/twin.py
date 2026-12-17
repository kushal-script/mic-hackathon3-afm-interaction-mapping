"""Synthetic twins of the CoPc volume: a known substrate, tip body and apex, written in TipVoxel's format.

Why. One frequency-shift channel cannot split additive terms, so the three-part split (piece 9,
Gate 3) can only be scored on a volume whose parts are known, and the benchmark (piece 10)
needs volumes other than the one real file. A twin is such a volume: it is generated from an
analytic potential, stored exactly like the real file (so FastSimulator, Instrument and
Reference.build use it unchanged), and its true parts are stored next to it.

What. A `TwinSpec` (a dataclass, stored as JSON in the file and in the truth file) fixes
everything; the same spec and seed give the same file. `generate(spec)` writes

    data/twins/<name>.h5           TipVoxel format: /x /y /z, /Current and /FrequencyShift [y, x, z]
                                   float32, chunks (40, 40, 64), lzf with shuffle (the real file's
                                   filters); the real file's attributes and Noise group, with
                                   amplitude, description and system updated
    data/twins/<name>_truth.npz    for each part (substrate, tip_body, apex, apex_dipole): energy (meV,
                                   zero at infinity), force (pN) and frequency shift (Hz) on the
                                   reference lattice (the file's x, y and the 100 heights of
                                   Reference.z), float32 [y, x, z]; energy and force at the top of the
                                   data per pixel; the substrate along the full z axis at the tilt
                                   centre; the placed molecule. `load_truth(name, .h5 or .npz path)`
                                   reads it; `Truth.rezeroed` and `Truth.molecule_energy` give the
                                   conversion's and reference.py's zero conventions.

The model. Heights z are the lower turning point of the swing (pes.py). The apex atom (the O of a
rigid CO tip) is at height d = z + apex_gap0 above the molecule plane. Energy U in meV; force
F = -dU/dz and force gradient k_ts = d2U/dz2 are analytic for every part:

  substrate    depends on height only, plus a slow tilt: z_eff = z + sx (x - xc) + sy (y - yc).
               Macroscopic tip sphere against the gold plane, U = -H R / (6 D) with D = z_eff + D0,
               plus the apex atom against the gold half-space, a 9-3 wall
               U = eps [(2/15)(s/Da)^9 - (s/Da)^3] with Da = z_eff + Da0.
  tip_body     the tip behind the apex attracting the 57 atoms by r^-6 dispersion. Each body sphere
               (radius R, surface gap h to an atom, lateral distance rho) gives the exact integral of
               r^-6 over a uniform sphere, U = -C w R^3 / [rho^2 + h (h + 2R)]^3, w a weight per element.
               "sphere": one sphere on the apex axis with unit weights, exactly the plan's fit form.
               "pyramid": spheres on a tilted axis: a bottom row (here two lobes 10 A apart, a blunt
               ridge), then levels whose rectangular cross-section grows with distance from the apex.
  apex         the apex atom against each molecule atom: Lennard-Jones U = eps [(rm/r)^12 - 2 (rm/r)^6]
               with UFF parameters mixed by Lorentz-Berthelot (eps = sqrt(eps_i eps_j),
               rm = (rm_i + rm_j) / 2), each pair multiplied by a smooth switch S(r) that is 1 below
               3.5 A and 0 beyond 6.5 A (degree-9 smoothstep in r^2, so k_ts stays twice differentiable).
  apex_dipole  a point dipole at the apex (along +z) in the field of neutral-summing partial charges
               on the molecule, screened by a constant factor for the metal: U = -s p E_z. Longer-ranged
               than the switched apex, it is the one apex signal in the tip-body window, on purpose.
               Piece 9 should count it as part of the apex term: score against Truth "apex_total".

Molecule-specific parts are tip_body + apex + apex_dipole; the substrate carries the background.

Why the apex is switched off. The plan (Part C, steps 3 and 5) fits the tip body in 3-7.5 A and
takes the apex as what remains, which assumes the apex has vanished there. Plain Lennard-Jones does
not: its r^-6 tail outweighed the tip body up to about 5 A (0.34 against 0.16 Hz of contrast at
3 A, 0.064 against 0.050 at 5 A, in the first version of these twins), and the plan's split, done
noise-free on that sphere twin, put 60 meV of the apex into the tip body. The switch makes the twin
obey the plan's premise: the apex is exactly zero for z >= 3.2 A and its contrast at 3 A is 0.001 Hz.
The switch's width matters for the columns' shape: 4.5-6.5 A made the centre column four times
rougher than plain Lennard-Jones (second difference of its 24-function B-spline fit, 1.5 against
0.36; the real volume's columns: 0.8-1.1) and the Instrument's 0.5 s column 0.05-0.07 Hz rms;
3.5-6.5 A gives 0.85 and 0.035-0.05 Hz (real file 0.030-0.045). Preset "pyramid_tail" keeps the
tail: a robustness case for the premise itself (not generated).

Frequency shift. df(z) = (f0/2k)(2/pi) int_-1^1 k_ts(z + A(1 + u)) sqrt(1 - u^2) du with the spec's
amplitude A (pes.py). For speed each part's k_ts is evaluated exactly at fixed nodes and the swing
average is applied to its cubic-spline interpolant, through a matrix built once (`_SwingOperator`,
256 quadrature nodes): nodes -> df at the file's 3001 heights. Substrate, apex and dipole use 304
nodes uniform in log(z + apex_gap0) (0.026 A apart at the closest plane); the tip body, smooth
on the scale of its 6 A gap, uses the 100 lattice heights continued to the top (136 nodes), so its
truth on the lattice is exact too. Against pes.frequency_shift_from_gradient on the analytic
gradient the stored values agree to 4e-7 of the column's range (3e-6 Hz; check_twin.py, part 2).

Current (needed by the format; used by piece 9 only to locate and orient the molecule):
I = I0 sum_a w_a exp(-2 kappa (r_a - apex_gap0)), scaled to `centre_na` over the cobalt at the
closest plane, tapered smoothly to exactly zero from 3 A up, like the real file.

Options, off by default: `plane_interpolation` computes only at the real file's 38 measured
heights and joins them with a cubic spline in z (not-a-knot), which is what the real file does: its
columns are within 2e-4 to 7e-4 Hz rms of such a spline through its planes and 4e-3 to 6e-3 Hz of
linear interpolation; the current is then clipped to exactly zero from 3 A, as in the real file.
`pixel_noise` adds seeded Gaussian noise drawn at the 38 planes and splined the same way. Its level
at each plane is the real file's own, measured at that plane with Reference.build's estimator
(`real_plane_noise`: 0.015-0.032 Hz up to 7.5 A, 0.009 Hz at 10 A, falling to 0 at the top plane,
which the real file holds constant); measured between the planes with the same estimator, the twin's noise is
0.92-0.98 of the real (check_twin.py, part 5). The truth file always describes the clean, exact
volume; with either option on, the stored volume differs from it by the spline and the noise.

Other molecules (option, off by default). `geometry_path` (CLI --geometry) names any planar .xyz (A; the origin is
the rotation centre and goes to (molecule_x, molecule_y)); the default is the CoPc geometry, data/copc_geometry/copc.xyz,
and a relative path is taken from the project folder. Elements missing from the spec's apex parameters, tip-body
weights or current weights are filled in from module tables (UFF_TABLE, BODY_WEIGHTS_TABLE, CURRENT_WEIGHTS_TABLE:
H, B, C, N, O, F, Si, P, S, Cl, Br, I, Fe, Co, Ni, Cu, Zn, Ag, Au, Pt, Pd) before anything is computed, so the spec
stored in the file lists every value used; unit tip-body weights stay unit. Atom classes (for the partial charges) are
N_pyrrole (N bonded to a metal atom), N_aza, C_N, C_H, C_C, and otherwise the element name. The dipole needs a
charge for every class present and charges that sum to zero; with the dipole off the charges are not checked
(and are all zero if a class has none). The file's 'system' attribute is the spec's `system`, by default "synthetic
CoPc twin" for the CoPc geometry and "synthetic <file stem> twin" otherwise. The spec's JSON leaves out
geometry_path and system at their defaults, so CoPc twins are bit-identical to those made before the option
existed, and their stored specs load with the default geometry. `Truth.molecule_energy(substrate_mask=...)` refers
the truth to a reference's own substrate region (Reference.build with corner_a or substrate_mask) instead of the
10-pixel corner squares. A frame with dx != dy records 'x_pixel_spacing' and 'y_pixel_spacing' in place of the real
file's 'xy_pixel_spacing' (which nothing reads; square frames keep it).

Simplifications, stated plainly: the molecule is rigid, flat and not tilted with the substrate;
the CO does not bend; the parts are additive (no many-body terms); the tip body's spheres overlap
and their contributions are summed; the apex's long-range dispersion is cut off by construction
(above); the dipole screening is one constant; the current is a tunnelling sum with no electronic
structure; the pixel noise is white within a plane.

Defaults and why (calibrated against the real volume, plan section 3; check_twin.py, part 5):
- apex_gap0 = 3.3 A and the UFF depths doubled (scale 2): UFF's O-C rm is 3.68 A, so with plain UFF
  at 3.0 A the closest plane reached +21 Hz over atoms (real +6.8) and the well was 47 meV. Now the
  apex well is 63 meV (71 with the dipole), and the contrast with the corners is -5.5..+5.5 Hz
  (sphere) and -6.1..+6.4 Hz (pyramid) at the closest plane (real -2.3..+6.8), -4.3 to -4.5 at 1 A
  (real -3.1). The negative side is stronger than the real because the tip body is stronger (next).
- tip body: C set so the body alone gives 0.30 Hz of contrast at 3 A, where the apex is gone (real
  total 0.25-0.55, plan section 3); then 0.10-0.11 at 5 A and 0.03-0.04 at 7.5 A. Sphere twin:
  C 14000 meV A^3, R 6 A, h0 6 A, unit weights. Pyramid twin: C 19500, weights Co 1.5, N 0.9, C 1,
  H 0.45, two bottom lobes of radius 2 A 10 A apart along x with their lowest points 6 A above the
  atoms at z = 0, three levels 3 A apart above them on an axis tilted 10 deg towards 35 deg (rectangle
  half-widths 2.5 + 0.4 t by 0.3 + 0.1 t, radii 2 + 0.3 t), 14 spheres. Whatever the body's R and h0
  (scanned 4-20 A and 5-10 A), 0.30-0.35 Hz at 3 A carries 60-76 meV of energy contrast at the
  closest plane, so with a 63 meV apex the molecule-specific energy is deeper than the real
  -106 meV: -125 meV (sphere twin) and -133 meV (pyramid twin) at the deepest site.
- the plan's split done noise-free (sphere form plus a free constant per height, fitted to the
  molecule-specific frequency shift in 3-7.5 A; check_twin.py, part 4): it recovers the sphere twin
  exactly; on the pyramid twin it misplaces 4.9 meV rms (9.4 max) of the apex at the closest plane,
  4.7 of it from the shape alone and 8 times the substrate tilt left in the reference's convention.
  The old pyramid (one sphere at the bottom) gave 1.5 meV: the asymmetry has to sit near the apex.
- substrate H R = 7.5e4 meV A, D0 = 9 A, wall 60 meV / 3.2 A at Da0 = 6.5 A: df -3.5 Hz at the closest
  plane, energy -829 meV there with zero at 30 A (real -862, which includes the tip body's pull).
  Tilt slopes (0.002, -0.001) for the sphere twin and (-0.0008, 0.0012) A per A for the pyramid
  twin: the real corner squares differ by only 0.067 Hz at the closest plane. The twins' corners
  differ by 0.075 Hz (sphere) and 0.19 Hz (pyramid, mostly its tip body pulling unevenly with the
  molecule moved off centre); the tilt left in the reference's molecule-specific energy is 0.6 meV
  rms on the pyramid twin.
- dipole 0.15 e A screened by 0.3; charges Co +0.60, N(pyrrole) -0.25, N(aza) -0.20, C bonded to N
  +0.15, C bonded to H -0.12, H +0.12, other C 0 (sum exactly 0): -7.8 to +7.5 meV at the closest
  plane; contrast 0.030 Hz at 3 A, 0.008 at 5 A, a tenth of the tip body's.
- current: kappa 1.1 per A, weights Co 3, N 1.5, C 1, H 0.5; 0.098 nA over Co at the closest plane,
  0.013 nA at 1 A, zero from 3 A.

Measured: generation 23 s (sphere) and 39 s (pyramid, 14 x 57 sphere-atom pairs), peak 1.37 and
1.50 GB, in blocks of 40 rows; 250 and 248 MB per file, 113 and 154 MB per truth file. Potential to
frequency shift and back (pes.conversion_matrices): energy within 4e-6 of its closest-plane value,
force within 3e-4 of its largest value, molecule-specific energy within 0.003 meV, at 40 and 60 pm.
Reference.build on the pyramid twin gives the truth's molecule-specific energy to 0.08 meV rms over
the molecule.

Units: angstrom, Hz, pN, meV, N/m, nA; arrays indexed [y, x, z] like the file.

Usage: python -I ps35/twin.py --name twin_pyramid --preset pyramid [--geometry other.xyz] [--out-dir DIR]
"""
import argparse
import dataclasses
import json
import math
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.interpolate import BSpline, make_interp_spline

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pes import MEV_PER_NM_A2, PN_PER_NM_A, Conversion, Sensor, _semicircle_nodes  # noqa: E402

PROJECT_DIR = Path(__file__).resolve().parents[1]
REAL_DATA_PATH = PROJECT_DIR / "data" / "zenodo_25105350" / "CoPc_Current_FrequencyShift_clean.h5"
DEFAULT_GEOMETRY = "data/copc_geometry/copc.xyz"     # TwinSpec.geometry_path's default, relative to the project
GEOMETRY_PATH = PROJECT_DIR / DEFAULT_GEOMETRY
TWIN_DIR = PROJECT_DIR / "data" / "twins"

PARTS = ("substrate", "tip_body", "apex", "apex_dipole")
MOLECULE_PARTS = ("tip_body", "apex", "apex_dipole")
LATTICE_TOP = 10.0                              # the reference lattice: 100 heights from 0 to 10 A
MEV_A_TO_PN = PN_PER_NM_A / MEV_PER_NM_A2       # 1 meV/A = 1.602 pN
MEV_A2_TO_N_PER_M = 1.0 / MEV_PER_NM_A2         # 1 meV/A^2 = 0.01602 N/m
COULOMB_MEV_A = 14399.645                       # e^2 / (4 pi eps0) in meV A
NODE_STEP_FINE = 0.008                          # node spacing in log(z + apex_gap0): substrate, apex, dipole
QUAD_NODES = 256                                # quadrature nodes when building the swing operator
BLOCK_ROWS = 40                                 # y rows per block: the file's chunk size
CHUNK_COLUMNS = 1024                            # columns per evaluation chunk (memory)
H5_CHUNKS = (40, 40, 64)

UFF = {"O": (2.602, 3.500), "C": (4.553, 3.851), "N": (2.992, 3.660), "H": (1.908, 2.886), "Co": (0.607, 2.872)}  # eps meV, rmin A
UNIT_WEIGHTS = {"Co": 1.0, "N": 1.0, "C": 1.0, "H": 1.0}           # the plan's sphere form has no element weights
PHYSICAL_WEIGHTS = {"Co": 1.5, "N": 0.9, "C": 1.0, "H": 0.45}       # rough dispersion strength per element (pyramid twin)

# fill-ins for elements a spec does not list (other geometries; never used for CoPc, whose four elements every spec lists).
# UFF (Rappe et al. 1992): D in kcal/mol x 43.364 meV, x in A, as UFF above. Tip-body and current weights are rough,
# relative to C and not fitted: PHYSICAL_WEIGHTS and CurrentSpec's defaults, extended by analogy (lighter, harder atoms
# below C, heavier p-block atoms and metals above; metal centres conduct like Co)
UFF_TABLE = dict(UFF, **{
    "B": (7.806, 4.083), "F": (2.168, 3.364), "Si": (17.432, 4.295), "P": (13.226, 4.147), "S": (11.882, 4.035),
    "Cl": (9.844, 3.947), "Br": (10.884, 4.189), "I": (14.700, 4.500), "Fe": (0.564, 2.912), "Ni": (0.650, 2.834),
    "Cu": (0.217, 3.495), "Zn": (5.377, 2.763), "Ag": (1.561, 3.148), "Au": (1.691, 3.293), "Pt": (3.469, 2.754),
    "Pd": (2.081, 2.899)})
BODY_WEIGHTS_TABLE = dict(PHYSICAL_WEIGHTS, B=1.0, O=0.8, F=0.6, Si=1.6, P=1.5, S=1.5, Cl=1.3, Br=1.7, I=2.2, Fe=1.5,
                          Ni=1.5, Cu=1.4, Zn=1.3, Ag=1.7, Au=1.8, Pt=1.8, Pd=1.6)
CURRENT_WEIGHTS_TABLE = {"Co": 3.0, "N": 1.5, "C": 1.0, "H": 0.5, "B": 0.8, "O": 1.2, "F": 0.5, "Si": 1.0, "P": 1.2,
                         "S": 1.5, "Cl": 0.8, "Br": 1.0, "I": 1.2, "Fe": 3.0, "Ni": 3.0, "Cu": 3.0, "Zn": 2.0, "Ag": 3.0,
                         "Au": 3.0, "Pt": 3.0, "Pd": 3.0}
METALS = ("Fe", "Co", "Ni", "Cu", "Zn", "Ag", "Au", "Pt", "Pd")


# --- the parameters ----------------------------------------------------------------------
@dataclass
class SubstrateSpec:
    hamaker_radius_mev_a: float = 7.5e4   # H R of the tip sphere against the gold plane
    sphere_gap0_a: float = 9.0            # D0: sphere-to-gold distance at z = 0
    wall_epsilon_mev: float = 60.0        # 9-3 wall of the apex atom against the gold half-space
    wall_sigma_a: float = 3.2
    wall_gap0_a: float = 6.5              # Da0: apex-to-gold distance at z = 0 (apex gap + molecule height)
    slope_x: float = 0.002                # tilt: z_eff = z + slope_x (x - tilt_x) + slope_y (y - tilt_y); the real
    slope_y: float = -0.001               # corners differ by 0.07 Hz at the closest plane, which bounds it
    tilt_x: float = 9.95
    tilt_y: float = 9.95


@dataclass
class TipBodySpec:
    kind: str = "pyramid"                 # "sphere" or "pyramid"
    strength_mev_a3: float = 1.4e4        # C: per body sphere, U = -C w R^3 / [rho^2 + h (h + 2R)]^3
    gap0_a: float = 6.0                   # h0: gap between the body's lowest point and the atom plane at z = 0
    radius_a: float = 6.0                 # sphere kind: R
    offset_x: float = 0.0                 # lateral offset of the whole body from the apex
    offset_y: float = 0.0
    element_weights: dict = field(default_factory=lambda: dict(UNIT_WEIGHTS))   # unit: the plan's fit form
    # pyramid kind: spheres on an axis tilted by axis_polar_deg towards axis_azimuth_deg; level 0 is a row of
    # bottom_count spheres at the bottom (one by default), levels 1.. are the four corners of a rectangle of
    # half-widths a, b (rotated by section_angle_deg) growing linearly with the distance t along the axis
    levels: int = 4
    level_spacing_a: float = 3.0
    axis_polar_deg: float = 15.0
    axis_azimuth_deg: float = 35.0
    section_angle_deg: float = 20.0
    half_width_a0: float = 2.5
    half_width_a_slope: float = 0.4
    half_width_b0: float = 0.3
    half_width_b_slope: float = 0.1
    sphere_radius0_a: float = 2.5
    sphere_radius_slope: float = 0.3
    bottom_count: int = 1                 # level 0: this many spheres in a row along the section's long direction
    bottom_spacing_a: float = 0.0         # (a blunt wedge when > 1), centred on the axis, all with their lowest point at gap0

    def spheres(self):
        """(lateral offset x, lateral offset y, centre height above the atom plane at z = 0, radius) per sphere."""
        if self.kind == "sphere":
            return np.array([[self.offset_x, self.offset_y, self.gap0_a + self.radius_a, self.radius_a]])
        if self.kind != "pyramid":
            raise ValueError(f"unknown tip body kind {self.kind!r}")
        th, ph, ps = (math.radians(v) for v in (self.axis_polar_deg, self.axis_azimuth_deg, self.section_angle_deg))
        axis = np.array([math.sin(th) * math.cos(ph), math.sin(th) * math.sin(ph), math.cos(th)])
        if self.sphere_radius_slope >= axis[2]:
            raise ValueError("sphere_radius_slope must be below cos(axis_polar) so the bottom spheres stay lowest")
        rot = np.array([[math.cos(ps), -math.sin(ps)], [math.sin(ps), math.cos(ps)]])
        r0 = self.sphere_radius0_a
        out = []
        for j in range(self.bottom_count):
            ox, oy = rot @ np.array([(j - 0.5 * (self.bottom_count - 1)) * self.bottom_spacing_a, 0.0])
            out.append([self.offset_x + ox, self.offset_y + oy, self.gap0_a + r0, r0])
        for k in range(1, self.levels):
            t = k * self.level_spacing_a
            centre = np.array([0.0, 0.0, self.gap0_a + r0]) + t * axis
            a = self.half_width_a0 + self.half_width_a_slope * t
            b = self.half_width_b0 + self.half_width_b_slope * t
            for sa, sb in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
                ox, oy = rot @ np.array([sa * a, sb * b])
                out.append([self.offset_x + centre[0] + ox, self.offset_y + centre[1] + oy, centre[2], r0 + self.sphere_radius_slope * t])
        return np.array(out)


@dataclass
class ApexSpec:
    atom: str = "O"
    params: dict = field(default_factory=lambda: {k: list(v) for k, v in UFF.items()})
    scale: float = 2.0                    # multiplies every pair's eps
    switch_on_a: float = 3.5              # each pair's energy is switched smoothly to zero between these distances
    switch_off_a: float = 6.5             # (None: plain Lennard-Jones with its r^-6 tail; see the module docstring)


@dataclass
class DipoleSpec:
    enabled: bool = False
    moment_e_a: float = 0.15              # along +z (negative end towards the sample, like the O of a CO tip)
    screening: float = 0.3
    charges: dict = field(default_factory=lambda: {"Co": 0.60, "N_pyrrole": -0.25, "N_aza": -0.20, "C_N": 0.15,
                                                   "C_C": 0.0, "C_H": -0.12, "H": 0.12})


@dataclass
class CurrentSpec:
    centre_na: float = 0.098              # current over the cobalt at the closest plane
    kappa_per_a: float = 1.1
    weights: dict = field(default_factory=lambda: {"Co": 3.0, "N": 1.5, "C": 1.0, "H": 0.5})
    full_below_a: float = 2.0             # smooth cos^2 taper from here ...
    zero_from_a: float = 3.0              # ... to exactly zero from here up


@dataclass
class TwinSpec:
    name: str = "twin"
    seed: int = 0
    f0_hz: float = 28520.0
    stiffness_n_per_m: float = 2080.0
    amplitude_pm: float = 40.0
    x0: float = 0.0
    nx: int = 200
    dx: float = 0.1
    y0: float = 0.0
    ny: int = 200
    dy: float = 0.1
    nz: int = 3001
    dz: float = 0.01
    molecule_x: float = 9.9
    molecule_y: float = 10.0
    molecule_angle_deg: float = 0.0
    apex_gap0_a: float = 3.3
    substrate: SubstrateSpec = field(default_factory=SubstrateSpec)
    tip_body: TipBodySpec = field(default_factory=TipBodySpec)
    apex: ApexSpec = field(default_factory=ApexSpec)
    dipole: DipoleSpec = field(default_factory=DipoleSpec)
    current: CurrentSpec = field(default_factory=CurrentSpec)
    pixel_noise: bool = False
    pixel_noise_hz: float = None          # None: the real volume's profile per height
    plane_interpolation: bool = False
    geometry_path: str = DEFAULT_GEOMETRY  # planar molecule (.xyz); relative paths are taken from the project folder
    system: str = None                    # the file's 'system' attribute; None: from the geometry (system_text)

    @property
    def sensor(self):
        return Sensor(self.f0_hz, self.stiffness_n_per_m, self.amplitude_pm / 100.0)

    @property
    def geometry_file(self):
        path = Path(self.geometry_path)
        return path if path.is_absolute() else PROJECT_DIR / path

    @property
    def system_text(self):
        if self.system is not None:
            return self.system
        if self.geometry_path == DEFAULT_GEOMETRY:
            return "synthetic CoPc twin"
        return f"synthetic {Path(self.geometry_path).stem} twin"

    def axes(self):
        """Built exactly as the real file's axes are (0.1 * arange, not rounded), so the default frame is bit-identical."""
        return self.x0 + self.dx * np.arange(self.nx), self.y0 + self.dy * np.arange(self.ny), self.dz * np.arange(self.nz)

    def to_json(self):
        """Optional keys at their defaults are left out, so a CoPc spec's JSON is the one stored before they existed."""
        d = dataclasses.asdict(self)
        for key, default in _OPTIONAL_KEYS.items():
            if d[key] == default:
                del d[key]
        return json.dumps(d, sort_keys=True)

    @classmethod
    def from_json(cls, text):
        d = json.loads(text)
        nested = dict(substrate=SubstrateSpec, tip_body=TipBodySpec, apex=ApexSpec, dipole=DipoleSpec, current=CurrentSpec)
        for key, sub in nested.items():
            d[key] = sub(**d[key])
        return cls(**d)

    def replace(self, **changes):
        return dataclasses.replace(self, **changes)

    def with_elements(self, elements):
        """This spec with every element of `elements` given apex parameters, tip-body and current weights, filled in from
        UFF_TABLE, BODY_WEIGHTS_TABLE (1.0 if the body's weights are all 1) and CURRENT_WEIGHTS_TABLE. The same object
        when nothing is missing (CoPc)."""
        def missing(table, extra=()):
            return [e for e in dict.fromkeys(list(elements) + list(extra)) if e not in table]
        body = self.tip_body.element_weights
        need = dict(apex=missing(self.apex.params, [self.apex.atom]), body=missing(body), current=missing(self.current.weights))
        if not any(need.values()):
            return self
        unit = set(body.values()) == {1.0}
        tables = dict(apex=UFF_TABLE, body=None if unit else BODY_WEIGHTS_TABLE, current=CURRENT_WEIGHTS_TABLE)
        unknown = sorted({e for key, table in tables.items() if table is not None for e in need[key] if e not in table})
        if unknown:
            raise ValueError(f"no parameters for element(s) {unknown}: add them to the spec (apex.params, tip_body.element_weights, "
                             "current.weights)")
        return self.replace(
            apex=dataclasses.replace(self.apex, params={**self.apex.params, **{e: list(UFF_TABLE[e]) for e in need["apex"]}}),
            tip_body=dataclasses.replace(self.tip_body, element_weights={**body, **{e: 1.0 if unit else BODY_WEIGHTS_TABLE[e] for e in need["body"]}}),
            current=dataclasses.replace(self.current, weights={**self.current.weights, **{e: CURRENT_WEIGHTS_TABLE[e] for e in need["current"]}}))


_OPTIONAL_KEYS = {"geometry_path": DEFAULT_GEOMETRY, "system": None}


def preset(name):
    """The twins check_twin.py and piece 9 use.

    'sphere'  exactly the plan's fit form (one sphere, no element weights), no dipole, molecule near the
              real one: the plan's split must recover it (check_twin.py, part 4).
    'pyramid' the Gate 3 target: a tip body no single sphere represents (two lobes at the ends of a 10 A
              blunt ridge under a tilted, asymmetric pyramid, element weights), apex dipole on, molecule
              moved and turned.
    'pyramid_tail' the pyramid twin with the apex's Lennard-Jones r^-6 tail left on (no switch): a
              robustness case outside the plan's premise that the apex vanishes by 4-5 A (not generated)."""
    if name == "sphere":
        return TwinSpec(name="twin_sphere", molecule_x=9.9, molecule_y=10.0, molecule_angle_deg=12.0,
                        tip_body=TipBodySpec(kind="sphere", strength_mev_a3=1.4e4, gap0_a=6.0, radius_a=6.0))
    if name == "pyramid":
        body = TipBodySpec(kind="pyramid", strength_mev_a3=1.95e4, element_weights=dict(PHYSICAL_WEIGHTS),
                           bottom_count=2, bottom_spacing_a=10.0, sphere_radius0_a=2.0,
                           axis_polar_deg=10.0, axis_azimuth_deg=35.0, section_angle_deg=0.0)
        return TwinSpec(name="twin_pyramid", molecule_x=10.4, molecule_y=9.5, molecule_angle_deg=17.0,
                        tip_body=body, dipole=DipoleSpec(enabled=True),
                        substrate=SubstrateSpec(slope_x=-0.0008, slope_y=0.0012))
    if name == "pyramid_tail":
        spec = preset("pyramid")
        return spec.replace(name="twin_pyramid_tail", apex=dataclasses.replace(spec.apex, switch_off_a=None))
    raise ValueError(f"unknown preset {name!r}")


# --- the molecule ----------------------------------------------------------------------------
def read_xyz(path=GEOMETRY_PATH):
    lines = Path(path).read_text().splitlines()
    n = int(lines[0])
    rows = [line.split() for line in lines[2:2 + n]]
    return [r[0] for r in rows], np.array([[float(v) for v in r[1:4]] for r in rows])


def atom_classes(elements, xyz):
    """Chemical class of each atom, for the partial charges: N_pyrrole (bonded to a metal atom, Co in CoPc), N_aza,
    C_N (bonded to N), C_H (bonded to H), C_C (the rest), and the element name for every other atom (Co, H, ...)."""
    dist = np.linalg.norm(xyz[:, None, :] - xyz[None, :, :], axis=-1)
    out = []
    for i, e in enumerate(elements):
        bonded = [elements[j] for j in np.flatnonzero((dist[i] < 1.6 if e not in METALS else dist[i] < 2.2) & (dist[i] > 0))]
        if e == "N":
            near_metal = any(elements[j] in METALS and dist[i, j] < 2.2 for j in range(len(elements)))
            out.append("N_pyrrole" if near_metal else "N_aza")
        elif e == "C":
            out.append("C_N" if "N" in bonded else "C_H" if "H" in bonded else "C_C")
        else:
            out.append(e)
    return out


@dataclass(frozen=True)
class Molecule:
    elements: tuple
    classes: tuple
    xyz: np.ndarray        # (n, 3): x, y in the frame; height above the molecule plane


def place_molecule(spec, path=None):
    """The spec's molecule (its geometry_path, or `path`), rotated by molecule_angle_deg about the file's origin, which goes
    to (molecule_x, molecule_y)."""
    elements, xyz = read_xyz(spec.geometry_file if path is None else path)
    classes = atom_classes(elements, xyz)
    a = math.radians(spec.molecule_angle_deg)
    rot = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
    placed = xyz.copy()
    placed[:, :2] = xyz[:, :2] @ rot.T + np.array([spec.molecule_x, spec.molecule_y])
    return Molecule(tuple(elements), tuple(classes), placed)


# --- the potential: energy (meV), force (pN) and force gradient (N/m) of each part -------------
def _switch(q, q_on, q_off):
    """S(q) = 1 - P(x), x = (q - q_on) / (q_off - q_on) clipped to [0, 1], with the degree-9 smoothstep
    P = 126 x^5 - 420 x^6 + 540 x^7 - 315 x^8 + 70 x^9, whose first four derivatives vanish at both ends:
    a pair energy times S keeps a continuous force gradient and its first two derivatives. Returns S, dS/dq, d2S/dq2."""
    dq = q_off - q_on
    x = np.clip((q - q_on) / dq, 0.0, 1.0)
    xm = 1.0 - x
    x3, xm3 = x * x * x, xm * xm * xm
    p = x3 * x * x * (126.0 + x * (-420.0 + x * (540.0 + x * (-315.0 + 70.0 * x))))
    return 1.0 - p, -630.0 * x3 * x * xm3 * xm / dq, -2520.0 * x3 * xm3 * (1.0 - 2.0 * x) / (dq * dq)


class Model:
    """Analytic U, F = -dU/dz and k_ts = d2U/dz2 of every part, for columns (xs, ys) at heights z.

    Each method returns three arrays (columns, heights), float64."""

    def __init__(self, spec):
        self.molecule = mol = place_molecule(spec)
        self.spec = spec = spec.with_elements(mol.elements)    # the same spec for CoPc
        eps_o, rm_o = spec.apex.params[spec.apex.atom]
        self.lj = [(math.sqrt(eps_o * spec.apex.params[e][0]) * spec.apex.scale, 0.5 * (rm_o + spec.apex.params[e][1]))
                   for e in mol.elements]
        missing = sorted({c for c in mol.classes if c not in spec.dipole.charges})
        if spec.dipole.enabled and missing:
            raise ValueError(f"the dipole needs a partial charge for atom class(es) {missing} (DipoleSpec.charges)")
        q = np.array([0.0 if missing else spec.dipole.charges[c] for c in mol.classes], dtype=float)   # unused with the dipole off
        if spec.dipole.enabled and abs(q.sum()) > 1e-9:
            raise ValueError(f"partial charges must sum to zero, not {q.sum():.3g}")
        self.charges = q - q.mean()   # exactly neutral up to rounding
        self.body_spheres = spec.tip_body.spheres()
        self.body_weights = np.array([spec.tip_body.element_weights[e] for e in mol.elements], dtype=float)
        self.current_weights = np.array([spec.current.weights[e] for e in mol.elements], dtype=float)
        centre = self._current_sum(np.array([spec.molecule_x]), np.array([spec.molecule_y]), np.array([0.0]))[0, 0]
        self.current_scale = spec.current.centre_na / centre

    # every term works on a chunk of columns at once; `_chunked` splits long column lists
    @staticmethod
    def _chunked(fn, xs, ys, z, n_out=3):
        xs, ys, z = np.atleast_1d(np.asarray(xs, float)), np.atleast_1d(np.asarray(ys, float)), np.atleast_1d(np.asarray(z, float))
        out = [np.empty((len(xs), len(z))) for _ in range(n_out)]
        for i in range(0, len(xs), CHUNK_COLUMNS):
            res = fn(xs[i:i + CHUNK_COLUMNS], ys[i:i + CHUNK_COLUMNS], z)
            for o, r in zip(out, res if n_out > 1 else (res,)):
                o[i:i + CHUNK_COLUMNS] = r
        return out if n_out > 1 else out[0]

    def substrate(self, xs, ys, z):
        return self._chunked(self._substrate, xs, ys, z)

    def _substrate(self, xs, ys, z):
        s = self.spec.substrate
        zeff = z[None, :] + (s.slope_x * (xs - s.tilt_x) + s.slope_y * (ys - s.tilt_y))[:, None]
        hr = s.hamaker_radius_mev_a
        d = zeff + s.sphere_gap0_a
        u, du, ddu = -hr / (6.0 * d), hr / (6.0 * d * d), -hr / (3.0 * d ** 3)
        r = s.wall_sigma_a / (zeff + s.wall_gap0_a)
        r3 = r ** 3
        r9 = r3 ** 3
        inv = 1.0 / (zeff + s.wall_gap0_a)
        eps = s.wall_epsilon_mev
        u = u + eps * ((2.0 / 15.0) * r9 - r3)
        du = du + eps * (-(18.0 / 15.0) * r9 + 3.0 * r3) * inv
        ddu = ddu + eps * (12.0 * r9 - 12.0 * r3) * inv * inv
        return u, -du * MEV_A_TO_PN, ddu * MEV_A2_TO_N_PER_M

    def apex(self, xs, ys, z):
        return self._chunked(self._apex, xs, ys, z)

    def _apex(self, xs, ys, z):
        a = self.spec.apex
        switched = a.switch_off_a is not None
        if switched:
            q_on, q_off = a.switch_on_a ** 2, a.switch_off_a ** 2
        u, f, k = (np.zeros((len(xs), len(z))) for _ in range(3))
        for (eps, rm), (xa, ya, za) in zip(self.lj, self.molecule.xyz):
            h = (z + self.spec.apex_gap0_a - za)[None, :]
            q = ((xs - xa) ** 2 + (ys - ya) ** 2)[:, None] + h * h
            iq = 1.0 / q
            a6 = rm ** 6 * iq * iq * iq
            a12 = a6 * a6
            g = eps * (a12 - 2.0 * a6)                     # U as a function of q = r^2
            g1 = 6.0 * eps * iq * (a6 - a12)               # dU/dq
            g2 = eps * iq * iq * (42.0 * a12 - 24.0 * a6)  # d2U/dq2
            if switched:
                s, s1, s2 = _switch(q, q_on, q_off)
                g, g1, g2 = g * s, g1 * s + g * s1, g2 * s + 2.0 * g1 * s1 + g * s2
            u += g
            f -= 2.0 * h * g1
            k += 4.0 * h * h * g2 + 2.0 * g1
        return u, f * MEV_A_TO_PN, k * MEV_A2_TO_N_PER_M

    def apex_dipole(self, xs, ys, z):
        if not self.spec.dipole.enabled:
            n, m = len(np.atleast_1d(xs)), len(np.atleast_1d(z))
            return np.zeros((n, m)), np.zeros((n, m)), np.zeros((n, m))
        return self._chunked(self._dipole, xs, ys, z)

    def _dipole(self, xs, ys, z):
        dp = self.spec.dipole
        amp = dp.screening * dp.moment_e_a * COULOMB_MEV_A
        u, f, k = (np.zeros((len(xs), len(z))) for _ in range(3))
        for qa, (xa, ya, za) in zip(self.charges, self.molecule.xyz):
            if qa == 0.0:
                continue
            h = (z + self.spec.apex_gap0_a - za)[None, :]
            rho2 = ((xs - xa) ** 2 + (ys - ya) ** 2)[:, None]
            iq = 1.0 / (rho2 + h * h)
            i15 = iq * np.sqrt(iq)
            i25 = i15 * iq
            u -= qa * h * i15                                   # U = -s p E_z, E_z = sum q h / r^3
            f += qa * (rho2 - 2.0 * h * h) * i25                # F = -dU/dz
            k -= qa * 3.0 * h * (2.0 * h * h - 3.0 * rho2) * i25 * iq
        return amp * u, amp * f * MEV_A_TO_PN, amp * k * MEV_A2_TO_N_PER_M

    def tip_body(self, xs, ys, z):
        return self._chunked(self._tip_body, xs, ys, z)

    def _tip_body(self, xs, ys, z):
        c = self.spec.tip_body.strength_mev_a3
        u, f, k = (np.zeros((len(xs), len(z))) for _ in range(3))
        for ox, oy, e, rad in self.body_spheres:
            for w, (xa, ya, za) in zip(self.body_weights, self.molecule.xyz):
                t = (z + e - za)[None, :]                        # sphere centre above the atom
                q = ((xs + ox - xa) ** 2 + (ys + oy - ya) ** 2)[:, None] + (t * t - rad * rad)
                iq = 1.0 / q
                i2 = iq * iq
                i4 = i2 * i2
                cw = c * w * rad ** 3
                u -= cw * i2 * iq
                f -= 6.0 * cw * t * i4
                k += 6.0 * cw * i4 * iq * (q - 8.0 * t * t)
        return u, f * MEV_A_TO_PN, k * MEV_A2_TO_N_PER_M

    def parts(self, xs, ys, z):
        """{part: (U, F, k_ts)} at every column and height."""
        return {p: getattr(self, p)(xs, ys, z) for p in PARTS}

    def gradient(self, xs, ys, z):
        """Total force gradient k_ts (N/m)."""
        return sum(v[2] for v in self.parts(xs, ys, z).values())

    def _current_sum(self, xs, ys, z):
        kap2 = 2.0 * self.spec.current.kappa_per_a
        s = np.zeros((len(xs), len(z)))
        for w, (xa, ya, za) in zip(self.current_weights, self.molecule.xyz):
            h = (z + self.spec.apex_gap0_a - za)[None, :]
            r = np.sqrt(((xs - xa) ** 2 + (ys - ya) ** 2)[:, None] + h * h)
            s += w * np.exp(-kap2 * (r - self.spec.apex_gap0_a))
        return s

    def current(self, xs, ys, z):
        """Tunnelling current (nA), tapered to exactly zero from `zero_from_a` up."""
        c = self.spec.current
        z = np.atleast_1d(np.asarray(z, float))
        taper = np.where(z <= c.full_below_a, 1.0,
                         np.where(z >= c.zero_from_a, 0.0, np.cos(0.5 * math.pi * (z - c.full_below_a) / (c.zero_from_a - c.full_below_a)) ** 2))
        out = np.zeros((len(np.atleast_1d(xs)), len(z)))
        live = taper > 0.0
        if live.any():
            out[:, live] = self.current_scale * self._chunked(self._current_sum, xs, ys, z[live], n_out=1) * taper[live]
        return out


# --- the swing average as a matrix ------------------------------------------------------------
class _SwingOperator:
    """Node values of a smooth function -> its cubic-spline interpolant (in s = log(z + c)) -> the
    frequency shift that force gradient produces, at any heights. All linear, so one matrix."""

    def __init__(self, z_nodes, c):
        self.z_nodes, self.c = np.asarray(z_nodes, float), float(c)
        s = np.log(self.z_nodes + self.c)
        spline = make_interp_spline(s, np.eye(len(s)), k=3)
        self._t, self._coef, self._lo, self._hi = spline.t, spline.c, s[0], s[-1]

    def interpolation(self, z):
        """(len(z), nodes): interpolated value at z per unit node value."""
        s = np.clip(np.log(np.asarray(z, float).ravel() + self.c), self._lo, self._hi)
        return BSpline.design_matrix(s, self._t, 3) @ self._coef

    def shift(self, z, sensor, n_quad=QUAD_NODES, rows=64):
        """(len(z), nodes): frequency shift (Hz) at z per unit node value of the force gradient (N/m)."""
        u, w = _semicircle_nodes(n_quad)
        z = np.atleast_1d(np.asarray(z, float))
        out = np.empty((len(z), len(self.z_nodes)))
        for i in range(0, len(z), rows):
            zz = z[i:i + rows, None] + sensor.amplitude_a * (1.0 + u)[None, :]
            v = self.interpolation(zz).reshape(zz.shape + (len(self.z_nodes),))
            out[i:i + rows] = np.einsum("hqn,q->hn", v, w)
        return sensor.f0_hz / (2.0 * sensor.stiffness_n_per_m) * out


def lattice_heights(spec):
    """The reference lattice's 100 heights (Reference.z): those of pes.conversion_matrices(sensor, 10)."""
    return Conversion(spec.sensor, LATTICE_TOP).z_eval


def measured_planes(path=REAL_DATA_PATH):
    import h5py
    with h5py.File(path, "r") as h:
        return h["Noise/FrequencyShift/zMeasured"][...]


def real_plane_noise(path=REAL_DATA_PATH, kernel=5, corner=15):
    """Pixel noise (Hz) of the real volume at each of its 38 measured planes, by Reference.build's own estimator
    (rms of image minus its 5 x 5 mean over four 15-pixel corner squares), divided by what that estimator
    returns for unit white noise, so it is the standard deviation to draw. Measured at the planes, not
    between them, where the file's interpolation has already averaged two planes' noise. Reads 38 images."""
    import h5py
    from scipy.ndimage import uniform_filter, uniform_filter1d
    with h5py.File(path, "r") as h:
        z, planes = h["z"][...], h["Noise/FrequencyShift/zMeasured"][...]
        idx = [int(np.argmin(np.abs(z - p))) for p in planes]
        images = np.stack([h["FrequencyShift"][:, :, i] for i in idx], axis=-1).astype(float)
    residual = images - uniform_filter(images, size=(kernel, kernel, 1), mode="nearest")
    mask = np.zeros(images.shape[:2], bool)
    mask[:corner, :corner] = mask[:corner, -corner:] = mask[-corner:, :corner] = mask[-corner:, -corner:] = True
    estimate = np.sqrt(np.mean(residual[mask] ** 2, axis=0))
    # the estimator on unit white noise: E r_p^2 = 1 - 2 K_pp + sum_q K_pq^2 with K = Ky (x) Kx (exact, edges included)
    factors = []
    for n in images.shape[:2]:
        k1 = uniform_filter1d(np.eye(n), size=kernel, axis=0, mode="nearest")
        factors.append((np.diag(k1), np.sum(k1 * k1, axis=1)))
    (dy, sy), (dx, sx) = factors
    white = 1.0 - 2.0 * np.outer(dy, dx) + np.outer(sy, sx)
    return planes, estimate / math.sqrt(float(white[mask].mean()))


class Plan:
    """Everything a spec fixes before any column is computed: the model, the node sets, the matrices."""

    def __init__(self, spec):
        self.model = Model(spec)
        self.spec = spec = self.model.spec       # with any element the spec lacked filled in
        self.sensor = spec.sensor
        self.x, self.y, self.z = spec.axes()
        if self.z[-1] < LATTICE_TOP:
            raise ValueError("the z axis must reach the reference lattice's top (10 A)")
        self.z_top = float(self.z[-1])
        self.lattice = lattice_heights(spec)
        z_end = self.z_top + 2.0 * self.sensor.amplitude_a
        # fine nodes (substrate, apex, dipole): uniform in log(z + apex_gap0)
        c1 = spec.apex_gap0_a
        n1 = int(math.ceil(math.log((z_end + c1) / c1) / NODE_STEP_FINE)) + 1
        nodes1 = np.exp(np.linspace(math.log(c1), math.log(z_end + c1), n1)) - c1
        nodes1[0], nodes1[-1] = 0.0, z_end
        # body nodes: the lattice itself (uniform in log(z + 0.5)), continued to the top of the swing
        c2 = 0.5
        s_lat = np.log(self.lattice + c2)
        m = int(math.ceil((math.log(z_end + c2) - s_lat[-1]) / (s_lat[1] - s_lat[0])))
        nodes2 = np.concatenate([self.lattice, np.exp(np.linspace(s_lat[-1], math.log(z_end + c2), m + 1)[1:]) - c2])
        nodes2[-1] = z_end
        self.ops = (_SwingOperator(nodes1, c1), _SwingOperator(nodes2, c2))
        self.planes = measured_planes() if spec.plane_interpolation or spec.pixel_noise else None
        self.z_shift = self.planes if spec.plane_interpolation else self.z        # where df is computed
        self.to_file = [op.shift(self.z_shift, self.sensor) for op in self.ops]   # (heights, nodes) each
        self.to_lattice = [op.shift(self.lattice, self.sensor) for op in self.ops]
        if self.planes is not None:
            # the real file's 3001 heights are a cubic spline (not-a-knot) through its 38 planes: rms 2e-4 to 7e-4 Hz from
            # it over the molecule and the corners, against 4e-3 to 6e-3 Hz from linear interpolation (measured)
            self.plane_to_file = make_interp_spline(self.planes, np.eye(len(self.planes)), k=3)(self.z)
        self.noise_sigma = None
        if spec.pixel_noise:
            if spec.pixel_noise_hz is not None:
                self.noise_sigma = np.full(len(self.planes), float(spec.pixel_noise_hz))
            else:
                planes, self.noise_sigma = real_plane_noise()
                if not np.allclose(planes, self.planes):
                    raise ValueError("the real file's measured planes changed")

    def row_noise(self, iy):
        """Pixel noise of one y row on the file's heights, seeded by (seed, row): the same whatever is computed."""
        rng = np.random.default_rng([self.spec.seed, int(iy)])
        draws = rng.standard_normal((self.spec.nx, len(self.planes))) * self.noise_sigma
        return draws @ self.plane_to_file.T

    def columns(self, xs, ys, truth=True):
        """Everything the generator stores, for a list of columns.

        Returns dict: df (columns, nz) and current (columns, nz) as written to the file (float64;
        without pixel noise), and with truth=True per part: energy, force and df on the lattice,
        energy and force at the top of the data."""
        m = self.model
        xs, ys = np.atleast_1d(np.asarray(xs, float)), np.atleast_1d(np.asarray(ys, float))
        n_lat = len(self.lattice)
        fine_z = np.concatenate([self.lattice, [self.z_top], self.ops[0].z_nodes])
        body_z = np.concatenate([self.ops[1].z_nodes, [self.z_top]])
        out = dict(parts={})
        df = np.zeros((len(xs), len(self.z_shift)))
        for part in PARTS:
            if part == "tip_body":
                u, f, k = m.tip_body(xs, ys, body_z)
                op_index, k_nodes = 1, k[:, :-1]
                u_lat, f_lat, u_top, f_top = u[:, :n_lat], f[:, :n_lat], u[:, -1], f[:, -1]
            else:
                if part == "apex_dipole" and not self.spec.dipole.enabled:
                    zero = np.zeros((len(xs), n_lat))
                    out["parts"][part] = dict(energy=zero, force=zero, df=zero, energy_top=zero[:, 0], force_top=zero[:, 0])
                    continue
                u, f, k = getattr(m, part)(xs, ys, fine_z)
                op_index, k_nodes = 0, k[:, n_lat + 1:]
                u_lat, f_lat, u_top, f_top = u[:, :n_lat], f[:, :n_lat], u[:, n_lat], f[:, n_lat]
            df += k_nodes @ self.to_file[op_index].T
            if truth:
                out["parts"][part] = dict(energy=u_lat, force=f_lat, df=k_nodes @ self.to_lattice[op_index].T,
                                          energy_top=u_top, force_top=f_top)
        current = np.zeros((len(xs), len(self.z_shift)))
        live = self.z_shift < self.spec.current.zero_from_a
        current[:, live] = m.current(xs, ys, self.z_shift[live])
        if self.spec.plane_interpolation:
            df, current = df @ self.plane_to_file.T, np.maximum(current @ self.plane_to_file.T, 0.0)
            current[:, self.z >= self.spec.current.zero_from_a] = 0.0     # exactly zero from 3 A up, like the real file
        out["df"], out["current"] = df, current
        return out

    def column_noise(self, xs, ys):
        """The pixel noise the generator added at these columns (zeros when the option is off)."""
        xs, ys = np.atleast_1d(xs), np.atleast_1d(ys)
        if not self.spec.pixel_noise:
            return np.zeros((len(xs), len(self.z)))
        iy = np.rint((ys - self.spec.y0) / self.spec.dy).astype(int)
        ix = np.rint((xs - self.spec.x0) / self.spec.dx).astype(int)
        rows = {r: self.row_noise(r) for r in np.unique(iy)}
        return np.stack([rows[r][c] for r, c in zip(iy, ix)])


# --- writing -----------------------------------------------------------------------------------
def twin_paths(name, out_dir=TWIN_DIR):
    out_dir = Path(out_dir)
    return out_dir / f"{name}.h5", out_dir / f"{name}_truth.npz"


_DROP_ATTRS = ("contact", "contact_email", "data_acquired_by", "data_processed_by", "scientific_supervision",
               "acquisition_software", "hardware_controller", "recorded_current_setting", "recorded_current_setting_unit")


def _write_attrs(h, spec, x, y, z, ranges):
    import h5py
    with h5py.File(REAL_DATA_PATH, "r") as real:
        for key, value in real.attrs.items():
            if key not in _DROP_ATTRS:
                h.attrs[key] = value
        real.copy(real["Noise"], h, name="Noise")
    h.attrs.update({
        "data_description": ("Clean continuous Current and Frequency Shift (synthetic twin generated by ps35/twin.py; "
                             + ("carries seeded pixel noise, see twin_spec" if spec.pixel_noise else "noise-free") + ")"),
        "system": spec.system_text,
        "axis_order": "y, x, z",
        "generator": "ps35/twin.py",
        "derived_from": f"{REAL_DATA_PATH.name} (instrument attributes and Noise group only)",
        "twin_spec": spec.to_json(),
        "resonance_frequency": float(spec.f0_hz), "resonance_frequency_unit": "Hz",
        "spring_constant": float(spec.stiffness_n_per_m), "spring_constant_unit": "N/m",
        "oscillation_amplitude": float(spec.amplitude_pm), "oscillation_amplitude_unit": "pm",
        "coordinate_unit": "Å", "current_unit": "nA", "frequency_shift_unit": "Hz",
        "dimensions": np.array([len(y), len(x), len(z)]),
        "x_range": np.array([x[0], x[-1]]), "y_range": np.array([y[0], y[-1]]), "z_range": np.array([z[0], z[-1]]),
        **({"xy_pixel_spacing": float(spec.dx)} if spec.dx == spec.dy else {"x_pixel_spacing": float(spec.dx), "y_pixel_spacing": float(spec.dy)}),
        "z_spacing": float(spec.dz),
        "current_min": ranges["current"][0], "current_max": ranges["current"][1],
        "frequency_shift_min": ranges["df"][0], "frequency_shift_max": ranges["df"][1],
        "noise_description": ("Copied from the real file's empirical corner noise; the stored volume carries no noise"
                              if not spec.pixel_noise else "Copied from the real file; the stored volume carries seeded pixel noise (twin_spec)"),
    })
    if spec.dx != spec.dy and "xy_pixel_spacing" in h.attrs:   # copied from the real file, which is square
        del h.attrs["xy_pixel_spacing"]


def generate(spec, out_dir=TWIN_DIR, verbose=True):
    """Write <name>.h5 and <name>_truth.npz. Returns (h5 path, truth path, seconds)."""
    import h5py
    t0 = time.time()
    h5_path, truth_path = twin_paths(spec.name, out_dir)
    h5_path.parent.mkdir(parents=True, exist_ok=True)
    plan = Plan(spec)
    spec = plan.spec
    x, y, z = plan.x, plan.y, plan.z
    nl = len(plan.lattice)
    truth = {f"{kind}_{p}": np.zeros((len(y), len(x), nl), np.float32) for p in PARTS for kind in ("energy", "force", "df")}
    truth.update({f"{kind}_top_{p}": np.zeros((len(y), len(x)), np.float32) for p in PARTS for kind in ("energy", "force")})
    ranges = dict(df=[np.inf, -np.inf], current=[np.inf, -np.inf])
    tmp = h5_path.with_suffix(".h5.part")
    with h5py.File(tmp, "w") as h:
        h.create_dataset("x", data=x)
        h.create_dataset("y", data=y)
        h.create_dataset("z", data=z)
        chunks = tuple(min(c, n) for c, n in zip(H5_CHUNKS, (len(y), len(x), len(z))))
        layout = dict(dtype=np.float32, chunks=chunks, compression="lzf", shuffle=True)   # the real file's filters
        d_cur = h.create_dataset("Current", shape=(len(y), len(x), len(z)), **layout)
        d_df = h.create_dataset("FrequencyShift", shape=(len(y), len(x), len(z)), **layout)
        for r0 in range(0, len(y), BLOCK_ROWS):
            rows = np.arange(r0, min(r0 + BLOCK_ROWS, len(y)))
            xx, yy = np.meshgrid(x, y[rows])
            res = plan.columns(xx.ravel(), yy.ravel())
            df = res["df"].reshape(len(rows), len(x), -1)
            if spec.pixel_noise:
                df = df + np.stack([plan.row_noise(r) for r in rows])
            cur = res["current"].reshape(len(rows), len(x), -1)
            d_df[rows[0]:rows[-1] + 1] = df.astype(np.float32)
            d_cur[rows[0]:rows[-1] + 1] = cur.astype(np.float32)
            for key, arr in (("df", df), ("current", cur)):
                ranges[key] = [min(ranges[key][0], float(arr.min())), max(ranges[key][1], float(arr.max()))]
            for p, v in res["parts"].items():
                for kind in ("energy", "force", "df"):
                    truth[f"{kind}_{p}"][rows[0]:rows[-1] + 1] = v[kind].reshape(len(rows), len(x), nl)
                for kind in ("energy_top", "force_top"):
                    truth[f"{kind}_{p}"][rows[0]:rows[-1] + 1] = v[kind].reshape(len(rows), len(x))
            del res, df, cur
            if verbose:
                print(f"  rows {rows[0]:3d}-{rows[-1]:3d} done, {time.time() - t0:6.1f} s", flush=True)
        _write_attrs(h, spec, x, y, z, ranges)
    tmp.replace(h5_path)
    # the substrate along the full z axis at the tilt centre (where z_eff = z)
    s = spec.substrate
    u, f, k = plan.model.substrate(np.array([s.tilt_x]), np.array([s.tilt_y]), np.concatenate([z, plan.ops[0].z_nodes]))
    line_df = k[:, len(z):] @ plan.ops[0].shift(z, plan.sensor).T
    mol = plan.model.molecule
    np.savez_compressed(truth_path, spec=spec.to_json(), x=x, y=y, z=plan.lattice, z_file=z, z_top=plan.z_top,
                        substrate_line_x=s.tilt_x, substrate_line_y=s.tilt_y, substrate_line_energy=u[0, :len(z)],
                        substrate_line_force=f[0, :len(z)], substrate_line_df=line_df[0],
                        substrate_slopes=np.array([s.slope_x, s.slope_y]), substrate_tilt_centre=np.array([s.tilt_x, s.tilt_y]),
                        atoms_xyz=mol.xyz, atoms_element=np.array(mol.elements), atoms_class=np.array(mol.classes),
                        atoms_charge=plan.model.charges, **truth)
    return h5_path, truth_path, time.time() - t0


# --- reading the truth -------------------------------------------------------------------------
class Truth:
    """The true parts of a twin on the reference lattice. Energies are zero at infinity as stored;
    `rezeroed` and `molecule_energy` give them under the conversion's convention."""

    def __init__(self, arrays):
        self.arrays = arrays
        self.spec = TwinSpec.from_json(str(arrays["spec"]))
        self.x, self.y, self.z = arrays["x"], arrays["y"], arrays["z"]
        self.z_top = float(arrays["z_top"])

    def __getitem__(self, key):
        return self.arrays[key]

    def _sum(self, kind, part):
        names = PARTS if part == "total" else MOLECULE_PARTS if part == "molecule" else \
            ("apex", "apex_dipole") if part == "apex_total" else (part,)
        return sum(self.arrays[f"{kind}_{p}"].astype(float) for p in names)

    def energy(self, part="total"):
        """meV, zero at infinity, [y, x, z]. part: one of PARTS, 'total', 'molecule' or 'apex_total' (apex + dipole)."""
        return self._sum("energy", part)

    def force(self, part="total"):
        return self._sum("force", part)

    def df(self, part="total"):
        return self._sum("df", part)

    def rezeroed(self, part="total", z_top=LATTICE_TOP):
        """Energy and force (meV, pN) with both zero at z_top, as the conversion gives them:
        U(z) - U(zt) - F(zt) (zt - z) and F(z) - F(zt). z_top: 10 (the lattice top) or the data's top."""
        u, f = self.energy(part), self.force(part)
        if abs(z_top - self.z[-1]) < 1e-9:
            ut, ft = u[:, :, -1], f[:, :, -1]
        elif abs(z_top - self.z_top) < 1e-9:
            ut, ft = self._sum("energy_top", part), self._sum("force_top", part)
        else:
            raise ValueError("z_top must be the lattice top (10 A) or the data's top")
        return (u - ut[:, :, None] - ft[:, :, None] * (z_top - self.z) / MEV_A_TO_PN, f - ft[:, :, None])

    def molecule_energy(self, corner=10, substrate_mask=None):
        """Molecule-specific energy exactly as ps35/reference.py defines it: the total with zero energy and
        force at 10 A, minus its mean over the four corner squares, or over `substrate_mask` [y, x] (a reference's own
        substrate region, Reference.corner_mask, for one built with corner_a or substrate_mask)."""
        from reference import corner_mask
        u, _ = self.rezeroed("total", LATTICE_TOP)
        if substrate_mask is None:
            return u - u[corner_mask(u.shape[:2], corner)].mean(axis=0)
        return u - u[np.asarray(substrate_mask, dtype=bool)].mean(axis=0)


def truth_path(name_or_path, out_dir=TWIN_DIR):
    """The truth file of a twin given its name, its .h5 path or the truth path itself."""
    path = Path(name_or_path)
    if path.suffix == ".npz":
        return path
    if path.suffix == ".h5":
        return path.with_name(path.stem + "_truth.npz")
    return twin_paths(str(name_or_path), out_dir)[1]


def load_truth(name_or_path, out_dir=TWIN_DIR):
    """Truth of a twin: load_truth("twin_pyramid"), or with the .h5 path or the _truth.npz path."""
    path = truth_path(name_or_path, out_dir)
    with np.load(path, allow_pickle=False) as f:
        arrays = {k: f[k] for k in f.files}
    return Truth(arrays)


def main(argv=None):
    p = argparse.ArgumentParser(description="Generate a synthetic twin of the CoPc volume (or of another planar molecule).")
    p.add_argument("--name", required=True)
    p.add_argument("--preset", default="pyramid", choices=("sphere", "pyramid", "pyramid_tail"))
    p.add_argument("--amplitude-pm", type=float, default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--pixel-noise", action="store_true")
    p.add_argument("--plane-interpolation", action="store_true")
    p.add_argument("--out-dir", default=str(TWIN_DIR))
    p.add_argument("--geometry", help="planar molecule (.xyz, A, rotation centre at the origin) in place of CoPc")
    p.add_argument("--system", help="the file's 'system' attribute (default: from the geometry)")
    a = p.parse_args(argv)
    spec = preset(a.preset).replace(name=a.name)
    geometry = Path(a.geometry).resolve() if a.geometry is not None else GEOMETRY_PATH.resolve()
    if geometry != GEOMETRY_PATH.resolve():     # stored relative to the project when inside it
        inside = geometry.is_relative_to(PROJECT_DIR.resolve())
        spec = spec.replace(geometry_path=str(geometry.relative_to(PROJECT_DIR.resolve()) if inside else geometry))
    for key, value in (("amplitude_pm", a.amplitude_pm), ("seed", a.seed), ("system", a.system)):
        if value is not None:
            spec = spec.replace(**{key: value})
    spec = spec.replace(pixel_noise=a.pixel_noise, plane_interpolation=a.plane_interpolation)
    print(f"generating {spec.name} (preset {a.preset}, tip body {spec.tip_body.kind}, dipole {'on' if spec.dipole.enabled else 'off'}, "
          f"amplitude {spec.amplitude_pm:g} pm" + ("" if spec.geometry_path == DEFAULT_GEOMETRY else f", geometry {spec.geometry_path}") + ")")
    h5_path, truth_path, seconds = generate(spec, a.out_dir)
    print(f"wrote {h5_path} ({h5_path.stat().st_size / 1e6:.0f} MB) and {truth_path} ({truth_path.stat().st_size / 1e6:.0f} MB) in {seconds:.0f} s")


if __name__ == "__main__":
    main()
