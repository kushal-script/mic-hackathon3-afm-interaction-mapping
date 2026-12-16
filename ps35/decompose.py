"""Piece 9: split a frequency-shift volume into substrate, tip body and apex, as the apex-tail study recommends.

Why the split is reported as labelled hypotheses (PS3.5_PLAN.md section 7, "What the apex-tail test showed"; the study is
ps35/study_apex_tail.py, whose code this module imports and never copies or changes):
  - On the real data the plan's one-sphere split finds no tip body: the sphere collapses to a point r^-6 source on the
    apex axis and leaves no attractive apex (+6 / -5 meV, median / deepest at the force minimum).
  - An on-axis r^-6 point at a free height g (the tail form) fits far better, but whether that point is apex or tip body
    is the same model to 1e-8: chi^2 cannot say. The split between them is set by an assumption only.
  - So the apex is reported as hypotheses (i)-(iv), each with its assumption in words, at each pixel's force minimum
    first and at the closest plane second, with (v) the molecule-specific energy for scale. No band is validated and
    Gate 3 as written is not met; nothing here presents the hypotheses' range as an error bar.

The hypotheses (HYPOTHESES below; apex = molecule-specific energy - tip body, both in reference.py's convention):
  (i)   plain split    one sphere (the plan's form) takes the whole 3-7.5 A signal as tip body; the shallow end
  (ii)  point = body   the tail form, its on-axis point counted as tip body (no CO dispersion above 3 A)
  (iii) physical CO    a CO of free-atom strength (25-35 eV A^6 per atom) at g 2.8-3.7 A kept in the apex, a free on-axis
                       metal point 1.5-5 A behind it counted as tip body (the study's R5b grid, 12 fits); the range over the
                       grid fits within a chi^2 tolerance of the tail fit: 185 (the real data's sub-grid sd of (b)) and
                       11.8 (DCHI2_TAIL)
  (iv)  point = apex   the tail form, the whole point counted as apex; the deep end
  (v)   molecule       the molecule-specific energy itself: the depth no apex can exceed

What a decomposition holds (decompose()): the plain and tail fits (Fitter.realization in 3-7.5, 4-7.5 and 5-7.5 A, as the
study's real part runs them), the CO grid fits, and for every hypothesis the apex and tip-body maps at each pixel's force
minimum (from the input's own molecule-specific force) and at the closest plane, their medians and deepest pixels over the
input's own molecule mask (its molecule-specific energy at the closest plane below -20 meV), site values (Co, the pockets
1.4 and 2.4 A from it, pyrrole N, aza N, the carbons, outer H); the substrate term (the corner-mean curve with zero energy
and force at 10 A, as the molecule-specific parts); the force-minimum offset (how far above the closest plane the force
minimum lies); and the study's two diagnostics: (b) the chi^2 drop from the free-g tail term against 11.8, and (a) the
window-start statistic divided by max(1, chi^2/dof on 5-7.5 A) against A_PLANES = 22 (an in-sample threshold).

Error components, kept apart and never merged:
  (a) statistical: statistical_errors(), refits on resampled inputs (a parametric bootstrap). A stored volume gets the real
      file's own pixel noise ('planes': drawn at its 38 measured planes and splined in z as the file is, so correlated
      between heights, white across the surface; twin.real_plane_noise through study_apex_tail.plane_noise_operator) added
      to the whole lattice, so it reaches both the fit and the molecule-specific energy. A cached acquisition gets its
      columns redrawn from their own error bars, with the correlation between heights that the lateral model measures in
      its residuals, and is rebuilt by the lateral model each time. Every draw refits the plain and tail forms (warm, as the
      study's noisy fits) and the CO grid points the base fit accepted, and recomputes mask-free maps and the force minimum.
  (b) acquisition: compare(fast, full), the apex of a fast run minus that of the full volume, per hypothesis, measured.
  (c) model error: not computable on the real data; MODEL_ERROR_TWINS cites the study (tail form on the twins) and the
      check measures each hypothesis on the three twins against their truth.
  (d) the spread between hypotheses: spread(), the largest of the four.

Placement. placement_from_current(): locate_molecule.locate on the stored current at 0, 0.2 and 0.4 A (the default; the
study's). current_survey(): the acquisition's own way, one constant-height pass at the closest plane on a coarse grid
(Instrument.scan_pass; default 0.5 A pitch, 30 ms per pixel, 16.7 A/s so no settling holds; its simulated time is counted),
then locate on that image (one plane).

Usage (piece 11's notebook):
    import decompose as dc
    inp = dc.input_from_volume()                          # the real stored volume, through data/derived/reference.npz
    place = dc.placement_from_current(inp.data_path)      # locate_molecule on the stored current, 0-0.4 A
    dec = dc.decompose(inp, place)                        # fits, hypotheses (i)-(v), diagnostics
    print(dc.report(dec))                                 # one line per hypothesis: median / deepest, sites
    stat = dc.statistical_errors(inp, dec, n_draws=8)     # (a) bootstrap
    fast = dc.decompose(dc.input_from_run(dc.find_run("simulator default", 1.0, 0.25)), place)
    acq = dc.compare(fast, dec)                           # (b) the 163 s acquisition against the full volume
    dc.save(dec, "real", errors=dict(statistical=stat, acquisition=acq))
    dc.figure(dec, fast, acq, stat)                       # figures/decomposition.png
    python -I ps35/decompose.py                           # the real-data deliverables (decomposition.npz/json, figure)

Units: angstrom, Hz, meV, pN; arrays [y, x, z]. Nothing here writes outside data/derived/decomposition/ and
figures/decomposition*.png; the benchmark cache, the references and the twins are only read.
"""
import argparse
import json
import math
import os
import sys
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.ndimage import uniform_filter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import study_apex_tail as st  # noqa: E402  (no side effects at import; its main() is guarded)
from reference import DATA_PATH, KERNEL, MOLECULE_BELOW_MEV, REFERENCE_PATH, SMOOTH_ABOVE, Reference, corner_mask  # noqa: E402
from twin import TwinSpec, lattice_heights  # noqa: E402

PROJECT_DIR = Path(__file__).resolve().parents[1]
OUT_DIR = PROJECT_DIR / "data" / "derived" / "decomposition"
FIGURE_PATH = PROJECT_DIR / "figures" / "decomposition.png"
TWIN_REF_DIR = PROJECT_DIR / "data" / "derived" / "twin_refs"
BENCHMARK_DIR = PROJECT_DIR / "data" / "derived" / "benchmark"

WINDOWS = (st.MAIN, (4.0, 7.5), st.COMMON)   # the study's real part at a placement: main window plus what (a) needs
TOL_WIDE = 185.0            # chi^2 above the tail fit's: the real data's sub-grid sd of (b) (study R5e, 185.4)
TOL_NARROW = st.DCHI2_TAIL  # 11.8: the threshold of (b), chi^2_2 at p = 0.0027
NOISE_FLOOR_HZ = 1e-3       # an input whose own pixel noise is below this everywhere is noise-free (a generated volume)
SURVEY_PITCH_A = 0.5        # the current survey's grid
SURVEY_DWELL_S = 0.03       # per pixel: 0.5 A / 30 ms = 16.7 A/s, under the instrument's 20 A/s, so no settling holds
SURVEY_SEED = 1
SITES = ("Co", "pocket r1.4", "pocket r2.4", "N_pyrrole", "N_aza", "C_N", "C_C", "C_H", "H")
KEY_SITES = ("Co", "pocket r1.4", "N_pyrrole", "N_aza", "H")
MODEL_ERROR_TWINS = ("study (point 7): the tail form's own error on the twins, 5-27 meV rms, up to 46 meV at single pixels; "
                     "C6 up to 4.6 times too large (pyramid) or 8-9 times too small (sphere). No twin in the real regime exists.")
HYPOTHESES = (
    ("plain", "(i) plain split",
     "the plan's original: one sphere takes the whole 3-7.5 A signal as tip body (on the real data it collapses to a point "
     "r^-6 source); the shallow end, never the central estimate"),
    ("point_body", "(ii) point = tip body",
     "the tail form (sphere plus an on-axis r^-6 point at free g) with the whole point counted as tip body: no CO dispersion "
     "above 3 A, which no real CO does"),
    ("co", "(iii) physical CO",
     "a CO of free-atom strength (25-35 eV A^6 per atom) at g 2.8-3.7 A kept in the apex, a free on-axis metal point "
     "1.5-5 A behind it counted as tip body, plus the sphere; the range over the grid fits within the chi^2 tolerance of "
     "the tail fit (185 and 11.8)"),
    ("point_apex", "(iv) point = apex",
     "the tail form with the whole on-axis point counted as apex (on the real data a CO 1.7 times a free CO molecule's "
     "dispersion); the deep end"),
    ("molecule", "(v) molecule-specific",
     "for scale: the whole molecule-specific energy, tip body zero; no apex can be deeper"),
)
LABELS = {k: lab for k, lab, _ in HYPOTHESES}
SPLIT_KEYS = ("plain", "point_body", "co", "point_apex")     # the hypotheses proper; "molecule" is the scale


def _log(log, text=""):
    if log is not None:
        log(text)


# --- inputs ---------------------------------------------------------------------------------------------------------------
@dataclass(eq=False)
class Input:
    """What a decomposition starts from, on the reference lattice ([y, x, z]).

    df            the frequency shift that is fitted (Hz): the stored values (unsmoothed) or an acquisition's estimate
    std           its standard deviation (Hz), same shape (broadcast for a stored volume), or None
    substrate_df  the substrate curve (Hz at z): the corner mean the molecule-specific parts are taken against
    energy, force the molecule-specific energy (meV) and force (pN) made from the input by the reference's fixed conversion
                  (zero at 10 A; minus the corner mean); the mask and each pixel's force minimum come from these
    sigma         the fit's noise per height (Hz): the residual's scale
    to_energy, to_force   the conversion (reference.py), used for resampled inputs and the substrate term
    sensor        (f0 Hz, stiffness N/m, amplitude pm)
    data_path     the world's file (its stored current gives the default placement)
    kind          'volume' (a stored volume), 'run' (an acquisition rebuilt from cached columns), 'truth' (a twin's stored
                  truth, the study's own noise-free convention)
    origin        what resampling needs (the noise model, a run's saved columns)"""
    name: str
    kind: str
    x: np.ndarray
    y: np.ndarray
    z: np.ndarray
    corner_mask: np.ndarray
    df: np.ndarray
    std: np.ndarray
    substrate_df: np.ndarray
    energy: np.ndarray
    force: np.ndarray
    sigma: np.ndarray
    to_energy: np.ndarray
    to_force: np.ndarray
    sensor: tuple
    data_path: Path = None
    substrate_energy_full: tuple = None     # (z, energy) of the substrate to the top of the data (30 A), if known
    origin: dict = field(default_factory=dict)
    notes: dict = field(default_factory=dict)

    @property
    def mask(self):
        """The input's own molecule mask: its molecule-specific energy at the closest plane below -20 meV."""
        return self.energy[:, :, 0] < MOLECULE_BELOW_MEV

    @property
    def kmin(self):
        """Per pixel, the lattice index of the input's own molecule-specific force minimum."""
        return np.argmin(self.force, axis=2)

    def fit_data(self, offset=(0, 0)):
        """The molecule-specific frequency shift at every FIT_STEP-th pixel (from `offset`), (columns, heights), and the
        columns' (iy, ix): the study's convention (df minus the substrate curve; the fit's free constant per height
        removes any lateral constant anyway)."""
        oy, ox = offset
        ny, nx = len(self.y), len(self.x)
        iy, ix = np.meshgrid(np.arange(oy, ny, st.FIT_STEP), np.arange(ox, nx, st.FIT_STEP), indexing="ij")
        iy, ix = iy.ravel(), ix.ravel()
        return (self.df[iy, ix, :] - self.substrate_df).astype(float), (iy, ix)


def reference_path_for(data_path):
    """The saved reference of a world's file: data/derived/reference.npz for the real file, data/derived/twin_refs/<stem>.npz
    for a twin. Read only: raises if it is missing or older than the file (it is never built or saved here)."""
    data_path = Path(data_path)
    if data_path.resolve() == Path(DATA_PATH).resolve():
        path = Path(REFERENCE_PATH)
    else:
        path = TWIN_REF_DIR / (data_path.stem + ".npz")
    if not path.exists() or path.stat().st_mtime < data_path.stat().st_mtime:
        raise FileNotFoundError(f"no saved reference for {data_path} newer than it ({path}); build it with benchmark.twin_reference")
    return path


def _real_pixel_noise():
    with np.load(REFERENCE_PATH) as f:
        return np.asarray(f["pixel_noise_hz"], float), np.asarray(f["z"], float)


def input_from_volume(data_path=DATA_PATH, name=None, sigma=None):
    """A stored volume (the real file or a twin) through its saved reference, in the study's real_volume convention:
    the fitted df is the stored volume sampled at the lattice (unsmoothed), minus the corner-mean substrate curve of the
    reference's smoothed df; the molecule-specific energy and force are the reference's; the fit is weighted by the
    per-height pixel noise. A noise-free volume (pixel noise below NOISE_FLOOR_HZ: the twins) is weighted by the real
    file's pixel noise instead, so that chi^2 differences mean what they mean on the real data (stated in notes)."""
    data_path = Path(data_path)
    ref = Reference.load(reference_path_for(data_path))
    notes = {}
    if sigma is None:
        sigma = np.asarray(ref.pixel_noise_hz, float)
        notes["sigma"] = "the volume's own pixel noise (reference.pixel_noise_hz)"
        if np.max(sigma) < NOISE_FLOOR_HZ:
            real, z = _real_pixel_noise()
            if not np.allclose(z, ref.z):
                raise ValueError("lattices differ")
            sigma = real
            notes["sigma"] = (f"noise-free volume (own pixel-noise estimate at most {np.max(ref.pixel_noise_hz):.1e} Hz): weighted by the real "
                              "file's pixel noise")
            notes["noise_free"] = True
    sigma = np.asarray(sigma, float)
    inp = Input(name=name or data_path.stem, kind="volume", x=ref.x, y=ref.y, z=ref.z, corner_mask=ref.corner_mask, df=ref.df_raw,
                std=np.broadcast_to(sigma, ref.df_raw.shape), substrate_df=np.asarray(ref.substrate_df, float), energy=ref.energy,
                force=ref.force, sigma=sigma, to_energy=ref.to_energy, to_force=ref.to_force,
                sensor=(ref.meta["f0_hz"], ref.meta["stiffness_n_per_m"], ref.meta["amplitude_a"] * 100.0), data_path=data_path,
                substrate_energy_full=(np.asarray(ref.z_substrate), np.asarray(ref.substrate_energy)),
                origin=dict(noise="planes", reference_path=str(reference_path_for(data_path))), notes=notes)
    return inp


def find_run(case, pitch, duration, top_share=0.25, seed=1, policy="ModelledColumns"):
    """The cache key of a lateral-model run (benchmark.load_records, read only), or None if it is not cached with its columns."""
    import benchmark as bm
    for r in bm.load_records():
        s = r["settings"]
        if (r["case"] == case and r["policy"] == policy and r["seed"] == seed and abs(s.get("pitch", -1) - pitch) < 1e-9
                and abs(s.get("duration", -1) - duration) < 1e-9 and abs(s.get("top_share", -1) - top_share) < 1e-9):
            key = bm.run_key(r["case"], (r["policy"], r["settings"]), r["seed"])
            if (BENCHMARK_DIR / f"{key}.npz").exists():
                return key
    return None


def _estimate_from_columns(policy, saved, lattice, values=None, extra=None):
    """benchmark.rescore's rebuild of an Estimate from saved columns (the same calls, nothing written)."""
    policy.extra_curves = list(saved["extra_curves"] if extra is None else extra)
    policy.extra_stds = list(saved["extra_stds"])
    f0, stiffness, amplitude = saved["sensor"]
    instrument = SimpleNamespace(f0_hz=float(f0), stiffness_n_per_m=float(stiffness), amplitude_pm=float(amplitude))
    return policy.estimate(instrument, saved["xs"], saved["ys"], saved["values"] if values is None else values, saved["stds"], lattice,
                           list(saved["corner_curves"]))


def input_from_run(key, name=None):
    """A cached benchmark run, rebuilt from its saved columns exactly as benchmark.rescore does (without calling it: rescore
    rewrites the cached record) and converted with its world's reference conversion. The fit is weighted by the estimate's
    own standard deviation, median per height; its errors are correlated across the surface (a Gaussian process), so chi^2
    and the thresholds of (a) and (b) are not calibrated on such an input."""
    import benchmark as bm
    from strategies import Lattice
    path = BENCHMARK_DIR / f"{key}.json"
    record = json.loads(path.read_text())
    spec = (record["policy"], record["settings"])
    if bm.run_key(record["case"], spec, record["seed"]) != key:
        raise ValueError(f"{key} is not a run of the present benchmark code")
    with np.load(path.with_suffix(".npz")) as f:
        saved = {k: f[k] for k in f.files}
    rel = bm.CASES[record["case"]].get("data_path")
    data_path = Path(DATA_PATH) if rel is None else PROJECT_DIR / rel
    with np.load(reference_path_for(data_path)) as f:
        x, y, z, cm = f["x"], f["y"], f["z"], f["corner_mask"]
        to_energy, to_force = f["to_energy"], f["to_force"]
    lattice = Lattice(x, y, z, cm)
    policy = bm.make_policy(spec)
    t0 = time.time()
    df, std, substrate, energy_std, info = _estimate_from_columns(policy, saved, lattice)
    seconds = time.time() - t0
    mol = df - substrate
    sigma = np.median(std, axis=(0, 1))
    pitch, duration = record["settings"]["pitch"], record["settings"]["duration"]
    label = name or f"{record['case']}, {pitch:g} A grid, {duration:g} s columns ({record['time_s']:.0f} s)"
    return Input(name=label, kind="run", x=x, y=y, z=z, corner_mask=cm, df=df, std=std, substrate_df=np.asarray(substrate, float),
                 energy=mol @ to_energy.T, force=mol @ to_force.T, sigma=sigma, to_energy=to_energy, to_force=to_force,
                 sensor=(float(saved["sensor"][0]), float(saved["sensor"][1]), float(saved["sensor"][2])), data_path=data_path,
                 origin=dict(noise="columns", key=key, record=record, spec=spec, saved=saved, lattice=lattice, energy_std=energy_std),
                 notes=dict(sigma="the estimate's own std, median per height (laterally correlated errors: chi^2 not calibrated)",
                            time_s=record["time_s"], free_jump_time_s=record["free_jump_time_s"], case=record["case"], key=key,
                            rebuild_seconds=seconds, recorded_energy_rms_mev=record["energy"]["rms_closest_plane_mev"]))


def _truth_parts(name, parts):
    """Per part, the twin's true energy and force in reference.py's convention, float32 as the study stores them
    (study_apex_tail.load_body: each component converted, then cast), and the true frequency shift on the lattice."""
    t = st._truth_arrays(name, parts)
    cm = corner_mask((len(t["y"]), len(t["x"])))
    out = {}
    for part in parts:
        u, f = t.pop(f"energy_{part}").astype(float), t.pop(f"force_{part}").astype(float)
        out[part] = dict(e=st.ref_energy(u, f, t["z"], cm).astype(np.float32), f=st.ref_force(f, cm).astype(np.float32),
                         d=t.pop(f"df_{part}"))
        del u, f
    return out, t["spec"], t["x"], t["y"], t["z"], cm


def twin_truth(name):
    """A twin's true apex (Truth part 'apex_total': apex + dipole) in reference.py's convention, [y, x, z] (meV), and its
    spec (true placement in molecule_x, molecule_y, molecule_angle_deg)."""
    parts, spec, *_ = _truth_parts(name, ("apex", "apex_dipole"))
    return parts["apex"]["e"].astype(float) + parts["apex_dipole"]["e"].astype(float), spec


def input_from_truth(name, sigma_hz=st.NOISE_HZ):
    """The study's own noise-free convention on a twin (study_apex_tail.Case at alpha 0 or 1): the true molecule-specific
    frequency shift on the lattice (tip body + apex + dipole, no substrate), the true molecule-specific energy and force,
    weighted as 0.04 Hz at every height. Only for reproducing the study's twin numbers."""
    parts, spec, x, y, z, cm = _truth_parts(name, ("tip_body", "apex", "apex_dipole"))
    order = ("tip_body", "apex", "apex_dipole")
    energy = sum(parts[p]["e"].astype(float) for p in order)
    force = sum(parts[p]["f"].astype(float) for p in order)
    df = sum(parts[p]["d"].astype(float) for p in order)
    sigma = np.full(len(z), float(sigma_hz))
    from pes import Sensor, conversion_matrices
    _, to_e, to_f, _ = conversion_matrices(Sensor(spec.f0_hz, spec.stiffness_n_per_m, spec.amplitude_pm / 100.0), 10.0)
    return Input(name=f"{name} (truth)", kind="truth", x=x, y=y, z=z, corner_mask=cm, df=df, std=None, substrate_df=np.zeros(len(z)),
                 energy=energy, force=force, sigma=sigma, to_energy=to_e, to_force=to_f,
                 sensor=(spec.f0_hz, spec.stiffness_n_per_m, spec.amplitude_pm), data_path=PROJECT_DIR / "data" / "twins" / f"{name}.h5",
                 origin=dict(noise=None, spec=spec), notes=dict(sigma=f"{sigma_hz:g} Hz at every height (the study's noise-free scaling)"))


# --- placement ------------------------------------------------------------------------------------------------------------
def placement(x, y, angle_deg, source, **extra):
    return dict(x=float(x), y=float(y), angle_deg=float(angle_deg), source=source, **extra)


def placement_from_current(data_path=DATA_PATH, heights=(0.0, 0.2, 0.4)):
    """The default: locate_molecule.locate on the stored current at `heights` (read plane by plane with h5py slices)."""
    import locate_molecule as lm
    t0 = time.time()
    r = lm.locate(data_path, heights=heights)
    return placement(r["x"], r["y"], r["angle_deg"], f"stored current {min(heights):g}-{max(heights):g} A (locate_molecule)",
                     seconds=time.time() - t0, starts=f"{r['starts_at_best']}/{r['starts_total']}")


def placement_from_spec(spec, source="true placement"):
    return placement(spec.molecule_x, spec.molecule_y, spec.molecule_angle_deg, source)


def current_survey(data_path=None, pitch=SURVEY_PITCH_A, pixel_dwell=SURVEY_DWELL_S, z=0.0, seed=SURVEY_SEED, settings=None):
    """The acquisition's own placement: start, self-calibrate, one constant-height pass at the closest plane over a regular
    grid of the whole frame (serpentine rows), then locate_molecule.locate on the pass's current image (that one plane).

    Simulated time is the instrument's clock: the calibration (also needed by any acquisition, so shared with it) and the
    pass itself, reported apart. Returns a placement dict with the times, the grid, the image and the locate details."""
    import locate_molecule as lm
    from instrument import Instrument
    from strategies import grid_axis, serpentine
    t0 = time.time()
    with Instrument(data_path=None if data_path is None else str(data_path), seed=seed, **(settings or {})) as inst:
        xs, ys = grid_axis(*inst.bounds["x"], pitch), grid_axis(*inst.bounds["y"], pitch)
        order = serpentine(xs, ys)
        pts = np.array([(xs[i], ys[j]) for j, i in order])
        inst.start(float(pts[0, 0]), float(pts[0, 1]))
        inst.calibrate()
        t_cal, settle0 = inst.elapsed_s, inst.settle_s
        res = inst.scan_pass(z, pts, pixel_dwell=pixel_dwell)
        total, settle, calls = inst.elapsed_s, inst.settle_s, inst.n_calls
    img = np.empty((len(ys), len(xs)))
    for k, (j, i) in enumerate(order):
        img[j, i] = res.current_na[k]
    sim_compute = time.time() - t0
    maps = dict(x=np.asarray(xs, float), y=np.asarray(ys, float), z=np.array([float(z)]), current=img[:, :, None], noise=np.array([np.nan]))
    r = lm.locate(maps, heights=(float(z),), step=1)
    return placement(r["x"], r["y"], r["angle_deg"], f"current survey ({pitch:g} A grid, {pixel_dwell * 1e3:g} ms per pixel, z {z:g} A)",
                     pass_s=float(total - t_cal), calibration_s=float(t_cal), total_s=float(total), settle_s=float(settle - settle0),
                     n_pixels=int(len(pts)), n_calls=int(calls), pitch=float(pitch), pixel_dwell=float(pixel_dwell), seed=int(seed),
                     compute_s=float(time.time() - t0), simulator_compute_s=float(sim_compute), starts=f"{r['starts_at_best']}/{r['starts_total']}",
                     residual_rms=float(r["residual_rms"]), image=img.astype(np.float32), xs=np.asarray(xs), ys=np.asarray(ys))


def placement_difference(a, b):
    """Distance (A) and angle difference (deg, modulo 90) of placement a from b."""
    import locate_molecule as lm
    return dict(dx=a["x"] - b["x"], dy=a["y"] - b["y"], distance=math.hypot(a["x"] - b["x"], a["y"] - b["y"]),
                dangle=lm._dangle(a["angle_deg"], b["angle_deg"]))


# --- the decomposition ----------------------------------------------------------------------------------------------------
@dataclass(eq=False)
class Hypothesis:
    key: str
    label: str
    assumption: str
    apex_f: np.ndarray        # apex energy (meV) at each pixel's force minimum, [y, x]
    apex_0: np.ndarray        # at the closest plane
    stats: dict               # medians, deepest pixels over the mask, sites, deepest site
    extra: dict = field(default_factory=dict)

    def body_f(self, dec):
        return dec.mol_f - self.apex_f

    def body_0(self, dec):
        return dec.mol_0 - self.apex_0


@dataclass(eq=False)
class Decomposition:
    name: str
    kind: str
    placement: dict
    mask: np.ndarray
    kmin: np.ndarray
    z: np.ndarray
    x: np.ndarray
    y: np.ndarray
    mol_0: np.ndarray
    mol_f: np.ndarray
    fits: dict                # the study's Fitter.realization output (plain, tail, tied in the windows)
    co: list                  # the CO grid fits: dict(c6co, gco, fit, dchi2, accept_wide, accept_narrow, apex_f, apex_0)
    hypotheses: dict
    diagnostics: dict
    offset: dict              # the force minimum above the closest plane over the mask
    substrate: dict
    converged: dict
    seconds: float
    notes: dict = field(default_factory=dict)
    _ctx: dict = field(default_factory=dict, repr=False)   # body, molecule, fitter, scorer (for refits)

    def release(self):
        """Drop the refit context (the full-frame scorer and the fitter, about 100 MB); maps and numbers stay."""
        self._ctx = {k: v for k, v in self._ctx.items() if k == "mol"}
        return self

    @property
    def plain(self):
        return self.fits[("plain", st.MAIN)][0]

    @property
    def tail(self):
        return self.fits[("tail", st.MAIN)][0]


def _vol(inp, data, sub):
    return dict(x=inp.x, y=inp.y, z=inp.z, corner_mask=inp.corner_mask, sub=sub, kmin=inp.kmin, data=data, energy=inp.energy)


def _body(inp, place, sub):
    """The study's tip-body geometry at a placement (study_apex_tail.real_body), after checking that the input's sensor and
    lattice are the ones the study's forward operator assumes."""
    spec = TwinSpec(name="real")
    if not np.allclose(inp.sensor, (spec.f0_hz, spec.stiffness_n_per_m, spec.amplitude_pm), rtol=1e-12):
        raise ValueError(f"sensor {inp.sensor} differs from the one the study's operator is built for")
    if len(inp.z) != len(lattice_heights(spec)) or not np.allclose(lattice_heights(spec), inp.z, atol=1e-9):
        raise ValueError("the input is not on the reference lattice")
    return st.real_body(dict(x=inp.x, y=inp.y, z=inp.z, corner_mask=inp.corner_mask, sub=sub), place["x"], place["y"], place["angle_deg"])


def _maps(scorer, shape, p5, point=None):
    """Tip-body energy (meV) at the closest plane and at each pixel's force minimum over the whole frame: the sphere p5,
    plus an on-axis r^-6 point (C6, g) if given."""
    e0, _, ef, _ = scorer.sphere(np.asarray(p5, float))
    if point is not None:
        q0, qf = st.point_energy(scorer, float(point[0]), float(point[1]))
        e0, ef = e0 + q0, ef + qf
    return e0.reshape(shape), ef.reshape(shape)


def _co_fit(fitter, data, sigma, pm, pt, c6co, gco, starts=None):
    """One R5b grid fit: a CO of per-atom C6 c6co at height gco subtracted as a fixed tail (kept in the apex), the sphere and
    a free on-axis metal point gco + 1.5 to gco + 5 A fitted (tip body); the study's four starts and bounds."""
    pr = fitter.problem(data, sigma, st.MAIN, g_fixed=gco, c6_fixed=c6co)
    lo = np.r_[st.SPHERE_LO, 0.0, gco + st.METAL_GAP[0]]
    hi = np.r_[st.SPHERE_HI, st.TAIL_HI[0], gco + st.METAL_GAP[1]]
    if starts is None:
        starts = [np.r_[pt.p[:5], 2e4, gco + 3.0], np.r_[pm.p, 2e4, gco + 2.0], np.r_[pt.p[:5], 5e4, gco + 1.6], np.r_[pm.p, 1e3, gco + 4.0]]
    return st.fit_bounded(pr, starts, lo, hi, linear=False)


def _hyp_stats(apex_f, apex_0, mask, mol, x, y, angle):
    """Medians, deepest pixels and means over the mask, sites (study_apex_tail.real_sites: nearest pixel, class mean) and the
    deepest pixel's place (deepest_site), at the force minimum and at the closest plane."""
    out = dict(median_f=float(np.median(apex_f[mask])), deepest_f=float(apex_f[mask].min()), mean_f=float(apex_f[mask].mean()),
               median_0=float(np.median(apex_0[mask])), deepest_0=float(apex_0[mask].min()), mean_0=float(apex_0[mask].mean()))
    sf, _ = st.real_sites(apex_f, mol, x, y, angle)
    s0, _ = st.real_sites(apex_0, mol, x, y, angle)
    out["sites_f"] = {k: float(sf[k]) for k in SITES}
    out["sites_0"] = {k: float(s0[k]) for k in SITES}
    d = st.deepest_site(apex_f, mask, mol, x, y, angle)
    out["deepest_site_f"] = dict(value=d[0], from_co_a=d[1], from_arm_deg=d[2], xy=d[3])
    return out


def _range(values):
    v = [float(a) for a in values]
    return [min(v), max(v)] if v else None


def _co_hypothesis(co, mask, mol, x, y, angle, assumption):
    """(iii): the map of the best-fitting CO grid point (lowest chi^2), and the range over the grid fits within each
    tolerance: of their medians and deepest pixels, and per pixel (the envelope over the wide set)."""
    best = min(co, key=lambda c: c["fit"].chi2)
    st_ = _hyp_stats(best["apex_f"], best["apex_0"], mask, mol, x, y, angle)
    extra = dict(best=dict(c6co=best["c6co"], gco=best["gco"], dchi2=best["dchi2"], accepted=best["accept_wide"]))
    for tol_name, key in (("wide", "accept_wide"), ("narrow", "accept_narrow")):
        acc = [c for c in co if c[key]]
        extra[tol_name] = dict(tolerance=TOL_WIDE if tol_name == "wide" else TOL_NARROW, n=len(acc), of=len(co),
                               points=[(c["c6co"], c["gco"]) for c in acc],
                               median_f=_range(np.median(c["apex_f"][mask]) for c in acc), deepest_f=_range(c["apex_f"][mask].min() for c in acc),
                               median_0=_range(np.median(c["apex_0"][mask]) for c in acc), deepest_0=_range(c["apex_0"][mask].min() for c in acc))
        if acc:
            extra[tol_name]["lo_f"] = np.min([c["apex_f"] for c in acc], axis=0).astype(np.float32)
            extra[tol_name]["hi_f"] = np.max([c["apex_f"] for c in acc], axis=0).astype(np.float32)
            extra[tol_name]["lo_0"] = np.min([c["apex_0"] for c in acc], axis=0).astype(np.float32)
            extra[tol_name]["hi_0"] = np.max([c["apex_0"] for c in acc], axis=0).astype(np.float32)
            extra[tol_name]["sites_f"] = {k: _range(st.real_sites(c["apex_f"], mol, x, y, angle)[0][k] for c in acc) for k in SITES}
    extra["grid"] = [dict(c6co=c["c6co"], gco=c["gco"], dchi2=c["dchi2"], accept_wide=c["accept_wide"], accept_narrow=c["accept_narrow"],
                          median_f=float(np.median(c["apex_f"][mask])), deepest_f=float(c["apex_f"][mask].min()),
                          median_0=float(np.median(c["apex_0"][mask])), deepest_0=float(c["apex_0"][mask].min()),
                          metal_c6=float(c["fit"].p[5]), metal_g=float(c["fit"].p[6]), nfev=int(c["fit"].nfev)) for c in co]
    return Hypothesis("co", LABELS["co"], assumption, best["apex_f"], best["apex_0"], st_, extra)


def _offset_stats(z, kmin, mask):
    zf = z[kmin][mask]
    return dict(median_a=float(np.median(zf)), above_share=float(np.mean(zf > 0.0)), p90_a=float(np.percentile(zf, 90)), max_a=float(zf.max()))


def decompose(inp, place, co_grid=st.CO_GRID, log=None, label=None):
    """The decomposition of `inp` at placement `place` (dict x, y, angle_deg). See the module text. Returns a Decomposition."""
    t0 = time.time()
    data, sub = inp.fit_data()
    body, mol = _body(inp, place, sub)
    vol = _vol(inp, data, sub)
    fitter = st.Fitter(body)
    sigma = np.asarray(inp.sigma, float)
    fits, _ = fitter.realization(data, sigma, windows=WINDOWS)
    pm, pt = fits[("plain", st.MAIN)][0], fits[("tail", st.MAIN)][0]
    t_fit = time.time() - t0
    # the whole frame, for maps and sites (the study's Scorer with every pixel scored)
    shape = inp.mask.shape
    fcase = st.RealCase(body, vol, np.ones(shape, bool), f"{inp.name}, full frame")
    scorer = st.Scorer(fcase)
    mol0, molf = fcase.mol_e0, fcase.mol_ef
    mask, kmin = inp.mask, inp.kmin
    x, y, ang = inp.x, inp.y, place["angle_deg"]
    hyps = {}
    texts = {k: t for k, _, t in HYPOTHESES}

    def hyp(key, body0, bodyf, extra=None):
        af, a0 = (molf - bodyf).astype(np.float32), (mol0 - body0).astype(np.float32)
        hyps[key] = Hypothesis(key, LABELS[key], texts[key], af, a0, _hyp_stats(af, a0, mask, mol, x, y, ang), extra or {})

    b0, bf = _maps(scorer, shape, pm.p[:5])
    hyp("plain", b0, bf, dict(fit="plain", p=pm.p.tolist(), c=st.c_form(pm.p).tolist(), chi2=pm.chi2, red=pm.red))
    s0, sf = _maps(scorer, shape, pt.p[:5])
    q0, qf = _maps(scorer, shape, [0.0, st.POINT_R, 1.0, 0.0, 0.0], point=(pt.p[5], pt.p[6]))   # the point alone (sphere K = 0)
    tail_extra = dict(fit="tail", p=pt.p.tolist(), chi2=pt.chi2, red=pt.red, c6=float(pt.p[5]), g=float(pt.p[6]),
                      point_median_f=float(np.median(qf[mask])), point_median_0=float(np.median(q0[mask])))
    hyp("point_body", s0 + q0, sf + qf, tail_extra)
    # the CO grid (R5b)
    co = []
    for c6co in co_grid[0]:
        for gco in co_grid[1]:
            f = _co_fit(fitter, data, sigma, pm, pt, c6co, gco)
            c0, cf = _maps(scorer, shape, f.p[:5], point=(f.p[5], f.p[6]))
            d = f.chi2 - pt.chi2
            co.append(dict(c6co=float(c6co), gco=float(gco), fit=f, dchi2=float(d), accept_wide=bool(d <= TOL_WIDE), accept_narrow=bool(d <= TOL_NARROW),
                           apex_f=(molf - cf).astype(np.float32), apex_0=(mol0 - c0).astype(np.float32)))
    hyps["co"] = _co_hypothesis(co, mask, mol, x, y, ang, texts["co"])
    hyp("point_apex", s0, sf, tail_extra)
    hyps["molecule"] = Hypothesis("molecule", LABELS["molecule"], texts["molecule"], molf.astype(np.float32), mol0.astype(np.float32),
                                  _hyp_stats(molf, mol0, mask, mol, x, y, ang))
    # diagnostics (the study's summarize(): (b) and (a))
    pc = fits[("plain", st.COMMON)][0]
    a_raw = float(pm.common)
    diag = dict(b=float(pm.chi2 - pt.chi2), b_threshold=TOL_NARROW, b_fires=bool(pm.chi2 - pt.chi2 > TOL_NARROW),
                a_raw=a_raw, a=a_raw / max(1.0, pc.red), a_threshold=st.A_PLANES, a_fires=bool(a_raw / max(1.0, pc.red) > st.A_PLANES),
                red_main=float(pm.red), red_tail=float(pt.red), red_common=float(pc.red), chi2_plain=float(pm.chi2), chi2_tail=float(pt.chi2),
                n_values=int(pm.n), dof_plain=int(pm.dof),
                g_profile=[(g, float(f.chi2), float(f.p[5])) for g, f in fits.get("profile", [])],
                caveat=("(b) fires when an on-axis r^-6 term fits better with unit weights; its size depends on the point's element "
                        "weights, so it says the term is there, not how strong (study R5d). (a)'s threshold 22 was set on the study's "
                        "own 60 tail-free 'planes' draws (in-sample; false-positive rate not measured out of sample)."
                        + (" On an acquisition's estimate the errors are correlated across the surface, so neither threshold is "
                           "calibrated there." if inp.kind == "run" else "")
                        + (" Noise-free input: chi^2 is misfit only." if inp.notes.get("noise_free") or inp.kind == "truth" else "")))
    sub_z = inp.to_energy @ np.asarray(inp.substrate_df, float)
    substrate = dict(curve_10=sub_z.astype(float), at_closest_plane_10=float(sub_z[0]),
                     at_force_min_10_median=float(np.median(sub_z[kmin][mask])),
                     convention="corner-mean curve converted with zero energy and force at 10 A (the molecule-specific parts' convention)")
    if inp.substrate_energy_full is not None:
        zs, es = inp.substrate_energy_full
        substrate["at_closest_plane_30"] = float(np.interp(0.0, zs, es))
        substrate["note_30"] = "zero at the top of the data (30 A), reference.py's substrate energy; differs by a constant plus a linear term"
    conv = dict(plain=bool(pm.nfev < st.MAX_NFEV and np.isfinite(pm.chi2)), tail=bool(pt.nfev < st.MAX_NFEV and np.isfinite(pt.chi2)),
                co=bool(all(c["fit"].nfev < st.MAX_NFEV and np.isfinite(c["fit"].chi2) for c in co)))
    conv["all"] = all(conv.values())
    dec = Decomposition(name=label or inp.name, kind=inp.kind, placement=dict(place), mask=mask, kmin=kmin, z=inp.z, x=inp.x, y=inp.y,
                        mol_0=mol0, mol_f=molf, fits=fits, co=co, hypotheses=hyps, diagnostics=diag, offset=_offset_stats(inp.z, kmin, mask),
                        substrate=substrate, converged=conv, seconds=time.time() - t0,
                        notes=dict(inp.notes, fit_seconds=t_fit, mask_share=float(mask.mean())),
                        _ctx=dict(body=body, mol=mol, fitter=fitter, sub=sub, sigma=sigma, scorer=scorer))
    _log(log, f"   decomposed {dec.name} at ({place['x']:.3f}, {place['y']:.3f}) {place['angle_deg']:.2f} deg in {dec.seconds:.0f} s")
    return dec


# --- reading a decomposition ----------------------------------------------------------------------------------------------
def hypothesis_rows(dec):
    """(key, label, median_f, deepest_f, median_0, deepest_0) per hypothesis; (iii) as its ranges over the wide and narrow
    tolerance sets (None when no grid fit is within the tolerance)."""
    rows = []
    for key, label, _ in HYPOTHESES:
        h = dec.hypotheses[key]
        if key == "co":
            for tol in ("wide", "narrow"):
                e = h.extra[tol]
                rows.append((f"co_{tol}", f"{label} (chi^2 within {e['tolerance']:g}: {e['n']} of {e['of']})", e["median_f"], e["deepest_f"],
                             e["median_0"], e["deepest_0"]))
        else:
            s = h.stats
            rows.append((key, label, s["median_f"], s["deepest_f"], s["median_0"], s["deepest_0"]))
    return rows


def _fmt(v, width=6):
    if v is None:
        return f"{'none':>{width * 2 + 4}s}"
    if isinstance(v, (list, tuple)):
        return f"{v[0]:{width}.1f} to {v[1]:{width}.1f}" if abs(v[0] - v[1]) > 0.05 else f"{v[0]:{width}.1f}{'':{width + 4}s}"
    return f"{v:{width}.1f}{'':{width + 4}s}"


def report(dec):
    """A few readable lines: per hypothesis the apex median / deepest at the force minimum and the closest plane, the sites
    at the force minimum, the diagnostics and the force-minimum offset."""
    d, o = dec.diagnostics, dec.offset
    lines = [f"{dec.name}: placement ({dec.placement['x']:.3f}, {dec.placement['y']:.3f}) A, {dec.placement['angle_deg']:.2f} deg "
             f"[{dec.placement.get('source', '')}]; mask {dec.mask.mean():.0%} of the frame",
             f"  force minimum above the closest plane over the mask: median {o['median_a']:.2f} A, above on {o['above_share']:.0%}, "
             f"90th percentile {o['p90_a']:.2f}, highest {o['max_a']:.2f}",
             f"  plain fit: {st.fmt_p(dec.plain.p, tail=False)}, chi2/dof {dec.plain.red:.3f}; tail fit: {st.fmt_p(dec.tail.p)}, C6 "
             f"{dec.tail.p[5] / 1e3:.1f} eV A^6 at g {dec.tail.p[6]:.2f} A, chi2/dof {dec.tail.red:.3f}",
             f"  diagnostics: (b) chi^2 drop {d['b']:.1f} against {d['b_threshold']:g} ({'fires' if d['b_fires'] else 'silent'}); "
             f"(a) {d['a_raw']:.1f} / max(1, {d['red_common']:.2f}) = {d['a']:.1f} against {d['a_threshold']:g} ({'fires' if d['a_fires'] else 'silent'})",
             f"  apex (meV)                                        force min: median          deepest     | closest plane: median        deepest"]
    for key, label, mf, df_, m0, d0 in hypothesis_rows(dec):
        lines.append(f"  {label:<48s} {_fmt(mf)} {_fmt(df_)} | {_fmt(m0)} {_fmt(d0)}")
    lines.append("  sites at the force minimum (meV): " + "; ".join(
        f"{s} " + " | ".join(f"{dec.hypotheses[k].stats['sites_f'][s]:.0f}" for k in ("plain", "point_body", "co", "point_apex", "molecule"))
        for s in KEY_SITES) + "   [(i) | (ii) | (iii) best | (iv) | (v)]")
    return "\n".join(lines)


def spread(dec, tol="wide"):
    """(d) The spread between hypotheses (i)-(iv): per pixel, the largest minus the smallest apex (with (iii)'s envelope
    over the grid fits within the tolerance), median and 90th percentile over the mask; and the range of the medians and
    deepest values over the hypotheses."""
    lo_f, hi_f = _envelope(dec, "f", tol)
    lo_0, hi_0 = _envelope(dec, "0", tol)
    rows = hypothesis_rows(dec)
    rows = [r for r in rows if r[0] in ("plain", "point_body", "point_apex", f"co_{tol}")]
    flat = lambda i: [v for r in rows for v in (r[i] if isinstance(r[i], (list, tuple)) else [r[i]]) if v is not None]  # noqa: E731
    m = dec.mask
    return dict(pixel_width_f_median=float(np.median((hi_f - lo_f)[m])), pixel_width_f_p90=float(np.percentile((hi_f - lo_f)[m], 90)),
                pixel_width_0_median=float(np.median((hi_0 - lo_0)[m])),
                median_f=_range(flat(2)), deepest_f=_range(flat(3)), median_0=_range(flat(4)), deepest_0=_range(flat(5)))


def _envelope(dec, where="f", tol="wide"):
    """Per pixel the lowest and highest apex over hypotheses (i), (ii), (iv) and the CO grid fits within the tolerance."""
    maps = [getattr(dec.hypotheses[k], f"apex_{where}") for k in ("plain", "point_body", "point_apex")]
    maps += [c[f"apex_{where}"] for c in dec.co if c["accept_wide" if tol == "wide" else "accept_narrow"]]
    a = np.stack(maps)
    return a.min(axis=0), a.max(axis=0)


def compare(a, b, mask=None):
    """(b) acquisition (or placement) difference: hypothesis by hypothesis, a's apex minus b's at each one's own force
    minimum and at the closest plane, over b's mask (or `mask`): rms, mean, largest |difference|; and the differences of
    the medians and deepest values (each over its own mask). (iii) by its best-fitting grid point and by its ranges."""
    m = b.mask if mask is None else mask
    out = {}
    for key, _, _ in HYPOTHESES:
        ha, hb = a.hypotheses[key], b.hypotheses[key]
        o = {}
        for w in ("f", "0"):
            d = (getattr(ha, f"apex_{w}") - getattr(hb, f"apex_{w}"))[m].astype(float)
            o[f"rms_{w}"], o[f"mean_{w}"], o[f"max_{w}"] = st.rms(d), float(d.mean()), float(np.max(np.abs(d)))
            o[f"d_median_{w}"] = ha.stats[f"median_{w}"] - hb.stats[f"median_{w}"]
            o[f"d_deepest_{w}"] = ha.stats[f"deepest_{w}"] - hb.stats[f"deepest_{w}"]
        if key == "co":
            o["best_a"], o["best_b"] = ha.extra["best"], hb.extra["best"]
            for tol in ("wide", "narrow"):
                o[f"range_{tol}"] = dict(a_median_f=ha.extra[tol]["median_f"], b_median_f=hb.extra[tol]["median_f"],
                                         a_deepest_f=ha.extra[tol]["deepest_f"], b_deepest_f=hb.extra[tol]["deepest_f"],
                                         a_n=ha.extra[tol]["n"], b_n=hb.extra[tol]["n"])
        out[key] = o
    out["fits"] = dict(a_tail_c6=float(a.tail.p[5]), b_tail_c6=float(b.tail.p[5]), a_tail_g=float(a.tail.p[6]), b_tail_g=float(b.tail.p[6]),
                       a_b=a.diagnostics["b"], b_b=b.diagnostics["b"], a_a=a.diagnostics["a"], b_a=b.diagnostics["a"])
    out["mask_agreement"] = float(np.mean(a.mask == b.mask))
    out["offset_median_a"], out["offset_median_b"] = a.offset["median_a"], b.offset["median_a"]
    return out


def truth_errors(dec, truth_apex):
    """On a twin: each hypothesis's apex against the true apex (Truth 'apex_total' in reference.py's convention, [y, x, z])
    at the decomposition's own force minimum and at the closest plane, over its mask: rms, bias (mean), largest |error|;
    and the share of the mask's pixels whose true apex lies inside the hypotheses' range: the envelope over (i), (ii), (iv)
    and the CO grid fits within each tolerance, and the literal interval between (iv) (deep end) and (i) (shallow end)."""
    tf = np.take_along_axis(truth_apex, dec.kmin[:, :, None], 2)[:, :, 0]
    t0 = truth_apex[:, :, 0]
    m = dec.mask
    out = dict(true_median_f=float(np.median(tf[m])), true_deepest_f=float(tf[m].min()), true_median_0=float(np.median(t0[m])),
               true_deepest_0=float(t0[m].min()))
    for key, _, _ in HYPOTHESES:
        h = dec.hypotheses[key]
        o = {}
        for w, t in (("f", tf), ("0", t0)):
            e = (getattr(h, f"apex_{w}") - t)[m].astype(float)
            o[f"rms_{w}"], o[f"bias_{w}"], o[f"max_{w}"] = st.rms(e), float(e.mean()), float(np.max(np.abs(e)))
        out[key] = o
    for tol in ("wide", "narrow"):
        for w, t in (("f", tf), ("0", t0)):
            lo, hi = _envelope(dec, w, tol)
            out[f"inside_envelope_{tol}_{w}"] = float(np.mean(((t >= lo - 1e-9) & (t <= hi + 1e-9))[m]))
    for w, t in (("f", tf), ("0", t0)):
        a, b = getattr(dec.hypotheses["point_apex"], f"apex_{w}"), getattr(dec.hypotheses["plain"], f"apex_{w}")
        lo, hi = np.minimum(a, b), np.maximum(a, b)
        out[f"inside_iv_i_{w}"] = float(np.mean(((t >= lo) & (t <= hi))[m]))
    return out


# --- (a) statistical errors: refits on resampled inputs ---------------------------------------------------------------------
def _resample_volume(inp, rng):
    """The real file's pixel noise ('planes': drawn at its 38 measured planes, splined in z as the file is) added to the
    whole lattice; the molecule-specific energy and force follow through the reference's own smoothing (5 x 5 above 1 A)
    and conversion, and the substrate curve through the corner mean."""
    sig, op = st.plane_noise_operator(inp.z)
    ny, nx, nz = inp.df.shape
    noise = ((rng.standard_normal((ny * nx, len(sig))) * sig) @ op.T).reshape(ny, nx, nz)
    smooth = np.where(inp.z > SMOOTH_ABOVE, uniform_filter(noise, size=(KERNEL, KERNEL, 1), mode="nearest"), noise)
    cmean = smooth[inp.corner_mask].mean(axis=0)
    rel = smooth - cmean
    out = replace(inp, df=inp.df + noise, substrate_df=inp.substrate_df + cmean, energy=inp.energy + rel @ inp.to_energy.T,
                  force=inp.force + rel @ inp.to_force.T)
    return out


def _column_correlation(inp):
    """The correlation between heights of the columns' noise that the lateral model itself measures (its residuals,
    lateral_model.height_correlation: what its own energy error bars assume), and its Cholesky factor."""
    if "chol" not in inp.origin:
        from lateral_model import SurfaceStack, height_correlation
        s = inp.origin["saved"]
        stack = SurfaceStack(s["xs"], s["ys"], s["values"], np.median(np.asarray(s["stds"], float) ** 2, axis=(0, 1)))
        rho = height_correlation(stack.residuals())
        inp.origin["rho"] = rho
        inp.origin["chol"] = np.linalg.cholesky(rho + 1e-9 * np.eye(len(rho)))
    return inp.origin["chol"]


def _resample_run(inp, rng):
    """Every saved column (and the extra corner columns) redrawn from its own error bars with the lateral model's correlation
    between heights, then the estimate rebuilt by the policy exactly as input_from_run does."""
    import benchmark as bm
    s = inp.origin["saved"]
    chol = _column_correlation(inp)
    values = s["values"] + s["stds"] * (rng.standard_normal(s["values"].shape) @ chol.T)
    extra = s["extra_curves"] + s["extra_stds"] * (rng.standard_normal(s["extra_curves"].shape) @ chol.T)
    policy = bm.make_policy(inp.origin["spec"])
    df, std, substrate, _, _ = _estimate_from_columns(policy, s, inp.origin["lattice"], values=values, extra=extra)
    mol = df - substrate
    return replace(inp, df=df, std=std, substrate_df=np.asarray(substrate, float), energy=mol @ inp.to_energy.T, force=mol @ inp.to_force.T)


def resample(inp, rng):
    if inp.origin.get("noise") == "planes":
        return _resample_volume(inp, rng)
    if inp.origin.get("noise") == "columns":
        return _resample_run(inp, rng)
    raise ValueError(f"no noise model for an input of kind {inp.kind}")


def refit(dec, inp):
    """The decomposition's fits redone on another input at the same placement (a resampled or noisy version): the plain and
    tail forms in the main window, warm-started from dec's optima as the study's noisy fits are (Fitter.realization with
    warm), and every CO grid point dec accepted within the wide tolerance from its optimum; maps over the whole frame with
    the new input's molecule-specific energy and force minimum, and the same body maps at dec's energy and force minimum
    ('fit only'). Returns {key: dict(apex_f, apex_0, fit_f, fit_0)} for the hypotheses (iii as its accepted grid points)."""
    ctx = dec._ctx
    data, sub = inp.fit_data()
    fitter, body, sigma, base = ctx["fitter"], ctx["body"], ctx["sigma"], ctx["scorer"]
    warm = {k: v for k, v in dec.fits.items() if k in (("plain", st.MAIN), ("tail", st.MAIN), ("tied", st.MAIN))}
    fits, _ = fitter.realization(data, sigma, warm=warm, windows=(st.MAIN,))
    pm, pt = fits[("plain", st.MAIN)][0], fits[("tail", st.MAIN)][0]
    shape = dec.mask.shape
    new = st.Scorer(st.RealCase(body, _vol(inp, data, sub), np.ones(shape, bool), "resampled"))
    mol0n, molfn = new.case.mol_e0.reshape(shape), new.case.mol_ef.reshape(shape)

    def put(p5, point=None):
        b0, bf = _maps(new, shape, p5, point)
        c0, cf = _maps(base, shape, p5, point)
        return dict(apex_f=molfn - bf, apex_0=mol0n - b0, fit_f=dec.mol_f - cf, fit_0=dec.mol_0 - c0)

    out = dict(plain=put(pm.p[:5]), point_body=put(pt.p[:5], point=(pt.p[5], pt.p[6])), point_apex=put(pt.p[:5]))
    co = []
    for c in dec.co:
        if c["accept_wide"]:
            f = _co_fit(fitter, data, sigma, pm, pt, c["c6co"], c["gco"], starts=[c["fit"].p])
            co.append(put(f.p[:5], point=(f.p[5], f.p[6])))
    out["co_points"] = co
    out["molecule"] = dict(apex_f=molfn, apex_0=mol0n, fit_f=dec.mol_f, fit_0=dec.mol_0)
    out["mask"] = inp.mask
    out["tail_p"], out["plain_p"] = pt.p.copy(), pm.p.copy()
    out["b"] = float(pm.chi2 - pt.chi2)
    return out


def _summarise_draw(dec, r):
    """Medians and deepest values over dec's mask (fixed, so draws compare like with like) of one refit's maps."""
    m = dec.mask
    out = {}
    for key in ("plain", "point_body", "point_apex", "molecule"):
        out[key] = {f"{s}_{w}": float(f(r[key][f"{kind}_{w}"][m])) for kind, pre in (("apex", ""), ("fit", "fit_"))
                    for w in ("f", "0") for s, f in ((pre + "median", np.median), (pre + "deepest", np.min))}
    if r["co_points"]:
        out["co"] = {}
        for kind, pre in (("apex", ""), ("fit", "fit_")):
            for w in ("f", "0"):
                meds = [float(np.median(c[f"{kind}_{w}"][m])) for c in r["co_points"]]
                deps = [float(c[f"{kind}_{w}"][m].min()) for c in r["co_points"]]
                out["co"].update({f"{pre}median_{w}_lo": min(meds), f"{pre}median_{w}_hi": max(meds),
                                  f"{pre}deepest_{w}_lo": min(deps), f"{pre}deepest_{w}_hi": max(deps)})
    return out


def statistical_errors(inp, dec, n_draws=8, seed=20261217, log=None, keep_draws=False):
    """(a) Statistical error by refits on resampled inputs (resample(), refit()). Per hypothesis, the standard deviation over
    the draws of the median and the deepest pixel over dec's mask, at the force minimum and the closest plane, both in full
    (the molecule-specific energy and force minimum resampled too) and for the fit alone (energy held: comparable with the
    study's sub-grid spread, R5e); and per pixel the standard deviation map's median over the mask. (iii): the sd of the
    edges of its range over the grid points dec accepted (fixed set)."""
    t0 = time.time()
    rng = np.random.default_rng(int(seed))
    draws, sums, sq = [], {}, {}
    for i in range(int(n_draws)):
        r = refit(dec, resample(inp, rng))
        draws.append(_summarise_draw(dec, r))
        for key in ("plain", "point_body", "point_apex", "molecule"):
            for w in ("f", "0"):
                for kind in ("apex", "fit"):
                    a = np.asarray(r[key][f"{kind}_{w}"], float)
                    k = (key, kind, w)
                    sums[k] = sums.get(k, 0.0) + a
                    sq[k] = sq.get(k, 0.0) + a * a
        _log(log, f"      draw {i + 1}/{n_draws}: tail C6 {r['tail_p'][5] / 1e3:.1f} g {r['tail_p'][6]:.2f}; (b) {r['b']:.0f}; "
                  f"(iv) median {draws[-1]['point_apex']['median_f']:.1f}; ({time.time() - t0:.0f} s)")
    n = len(draws)
    out = dict(n_draws=n, method=inp.origin.get("noise"), seconds=time.time() - t0)
    m = dec.mask
    for key in ("plain", "point_body", "point_apex", "molecule", "co"):
        rows = [d[key] for d in draws if key in d]
        if not rows:
            continue
        o = {name: float(np.std([r_[name] for r_ in rows], ddof=1)) for name in rows[0]}
        o.update({f"mean_{name}": float(np.mean([r_[name] for r_ in rows])) for name in rows[0]})
        if key != "co":
            for w in ("f", "0"):
                for kind in ("apex", "fit"):
                    k = (key, kind, w)
                    var = np.maximum(sq[k] / n - (sums[k] / n) ** 2, 0.0) * n / max(n - 1, 1)
                    sd = np.sqrt(var)
                    o[f"pixel_sd_{kind}_{w}_median"] = float(np.median(sd[m]))
                    if kind == "apex" and w == "f":
                        o["pixel_sd_f"] = sd.astype(np.float32)
        out[key] = o
    if keep_draws:
        out["draws"] = draws
    return out


# --- saving ---------------------------------------------------------------------------------------------------------------
def _jsonable(v):
    if isinstance(v, dict):
        return {str(k): _jsonable(x) for k, x in v.items() if not (isinstance(x, np.ndarray) and x.ndim >= 2)}
    if isinstance(v, (list, tuple)):
        return [_jsonable(x) for x in v]
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, (np.floating, np.integer, np.bool_)):
        return v.item()
    if isinstance(v, float) and not math.isfinite(v):
        return None
    return v


def summary(dec):
    """The decomposition as plain numbers (no maps): what save() writes to the .json."""
    hyps = {}
    for key, label, text in HYPOTHESES:
        h = dec.hypotheses[key]
        e = {k: v for k, v in h.extra.items() if k not in ("wide", "narrow")}
        if key == "co":
            e["wide"] = {k: v for k, v in h.extra["wide"].items() if not isinstance(v, np.ndarray)}
            e["narrow"] = {k: v for k, v in h.extra["narrow"].items() if not isinstance(v, np.ndarray)}
        hyps[key] = dict(label=label, assumption=text, **{k: v for k, v in h.stats.items()}, extra=e)
    return _jsonable(dict(name=dec.name, kind=dec.kind, placement={k: v for k, v in dec.placement.items() if not isinstance(v, np.ndarray)},
                          mask_share=float(dec.mask.mean()), force_minimum_offset=dec.offset, diagnostics=dec.diagnostics,
                          substrate={k: v for k, v in dec.substrate.items() if k != "curve_10"}, converged=dec.converged,
                          hypotheses=hyps, spread=spread(dec), model_error=MODEL_ERROR_TWINS, seconds=dec.seconds, notes=dec.notes,
                          validated_band=False,
                          warning=("No band is validated and Gate 3 as written is not met. The hypotheses' range is set by assumption, "
                                   "not by the data; do not present it, or the study's bands, as an error bar.")))


def save(dec, name, errors=None, extra_maps=None, out_dir=OUT_DIR):
    """data/derived/decomposition/<name>.npz (float32 maps: each hypothesis's apex at the force minimum and the closest
    plane, (iii)'s envelopes, the mask, the force-minimum heights, statistical sd maps) and <name>.json (summary() plus the
    errors given, without arrays). Returns the two paths."""
    out_dir = Path(out_dir)
    if out_dir.resolve() != OUT_DIR.resolve() and not str(out_dir.resolve()).startswith("/private/tmp"):
        raise ValueError("decompose.save writes only under data/derived/decomposition/ (or a temporary folder)")
    out_dir.mkdir(parents=True, exist_ok=True)
    maps = dict(x=dec.x.astype(np.float32), y=dec.y.astype(np.float32), mask=dec.mask, z_force_min=dec.z[dec.kmin].astype(np.float32),
                substrate_curve_10=dec.substrate["curve_10"].astype(np.float32), z=dec.z.astype(np.float32))
    for key, _, _ in HYPOTHESES:
        h = dec.hypotheses[key]
        maps[f"apex_f_{key}"], maps[f"apex_0_{key}"] = h.apex_f.astype(np.float32), h.apex_0.astype(np.float32)
        if key == "co":
            for tol in ("wide", "narrow"):
                for k in ("lo_f", "hi_f", "lo_0", "hi_0"):
                    if k in h.extra[tol]:
                        maps[f"co_{tol}_{k}"] = h.extra[tol][k]
    for k, v in (errors or {}).get("statistical", {}).items():
        if isinstance(v, dict) and "pixel_sd_f" in v:
            maps[f"stat_sd_f_{k}"] = v["pixel_sd_f"]
    for k, v in (extra_maps or {}).items():
        maps[k] = np.asarray(v, np.float32) if np.asarray(v).dtype != bool else np.asarray(v)
    npz, js = out_dir / f"{name}.npz", out_dir / f"{name}.json"
    np.savez_compressed(npz, **maps)
    doc = summary(dec)
    if errors:
        doc["errors"] = _jsonable(errors)
    js.write_text(json.dumps(doc, indent=1, allow_nan=False, default=str))
    return npz, js


# --- the figure ------------------------------------------------------------------------------------------------------------
def figure(full, fast=None, acquisition=None, statistical=None, path=FIGURE_PATH, fast_long=None, acquisition_long=None):
    """figures/decomposition.png: (top) the real apex at each pixel's force minimum under each hypothesis; (bottom left) the
    hypotheses at the sites and over the molecule, full volume against the fast acquisition; (bottom right) the error
    components side by side: statistical, acquisition, and the spread between hypotheses."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm
    path = Path(path)
    if path.parent.resolve() != FIGURE_PATH.parent.resolve() or not path.name.startswith("decomposition"):
        if not str(path.resolve()).startswith("/private/tmp"):
            raise ValueError("decompose.figure writes only figures/decomposition*.png (or a temporary folder)")
    ink, muted, grid_c = "#1f2328", "#59636e", "#d0d7de"
    colors = {"plain": "#8c6d1f", "point_body": "#b35c1e", "co": "#2b7a4b", "point_apex": "#3561a8", "molecule": "#5b5b5b"}
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": muted, "axes.labelcolor": ink, "xtick.color": muted, "ytick.color": muted,
                         "axes.titlesize": 9.5, "axes.titleweight": "normal"})
    fig = plt.figure(figsize=(15.5, 9.6))
    gs = fig.add_gridspec(2, 5, height_ratios=(1.0, 1.05), hspace=0.42, wspace=0.28, left=0.045, right=0.985, top=0.9, bottom=0.07)
    keys = ("plain", "point_body", "co", "point_apex", "molecule")
    lo = min(float(np.percentile(full.hypotheses[k].apex_f[full.mask], 0.5)) for k in keys)
    hi = max(float(np.percentile(full.hypotheses[k].apex_f[full.mask], 99.5)) for k in keys)
    norm = TwoSlopeNorm(vmin=min(lo, -1.0), vcenter=0.0, vmax=max(hi, 1.0))
    ext = (full.x[0], full.x[-1], full.y[0], full.y[-1])
    mol = full._ctx["mol"]
    for i, key in enumerate(keys):
        ax = fig.add_subplot(gs[0, i])
        h = full.hypotheses[key]
        img = np.where(full.mask, h.apex_f, np.nan)
        im = ax.imshow(img, origin="lower", extent=ext, cmap="RdBu_r", norm=norm, interpolation="nearest")
        ax.contour(full.x, full.y, full.mask.astype(float), levels=[0.5], colors=muted, linewidths=0.5)
        ax.scatter(mol.xyz[:, 0], mol.xyz[:, 1], s=1.5, c=ink, alpha=0.35, linewidths=0)
        s = h.stats
        if key == "co":
            e = h.extra["wide"]
            sub = (f"best grid fit: CO {h.extra['best']['c6co'] / 1e3:g} eV A$^6$ at g {h.extra['best']['gco']:g} A\n"
                   f"within 185: {e['n']}/12, median {_rng_txt(e['median_f'])}, deepest {_rng_txt(e['deepest_f'])}")
        else:
            sub = f"median {s['median_f']:+.0f}, deepest {s['deepest_f']:+.0f} meV"
        ax.set_title(f"{h.label}\n{sub}", color=ink, fontsize=8.6)
        ax.set_xticks([0, 10, 20]) if i == 0 else ax.set_xticks([])
        ax.set_yticks([0, 10, 20]) if i == 0 else ax.set_yticks([])
        if i == 0:
            ax.set_xlabel("x (A)")
            ax.set_ylabel("y (A)")
    cax = fig.add_axes([0.987, 0.55, 0.006, 0.33])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("apex at the force minimum (meV)", color=ink, fontsize=8)
    cb.outline.set_visible(False)
    fig.text(0.045, 0.955, "Real volume, full stored data: the apex under each labelled assumption (same data, same fit quality for (ii) and (iv))",
             fontsize=12, color=ink, weight="bold")
    fig.text(0.045, 0.928, f"Medians and deepest pixels over the molecule mask at each pixel's force minimum (median {full.offset['median_a']:.2f} A above the "
             "closest plane). No band is validated; the range between hypotheses is set by assumption, not by the data.", fontsize=9, color=muted)
    # bottom left: sites x hypotheses, full volume (filled) and fast acquisition (open)
    ax = fig.add_subplot(gs[1, :3])
    rows = [("median over mask", "median_f"), ("deepest pixel", "deepest_f")] + [(s if s != "H" else "outer H", s) for s in KEY_SITES]
    ypos = np.arange(len(rows))[::-1]
    offs = {k: o for k, o in zip(keys, np.linspace(-0.3, 0.3, len(keys)))}

    def vals(dec, key, item):
        h = dec.hypotheses[key]
        if key == "co":
            e = h.extra["wide"]
            if item in ("median_f", "deepest_f"):
                return e[item]
            return e.get("sites_f", {}).get(item)
        return h.stats[item] if item in ("median_f", "deepest_f") else h.stats["sites_f"][item]

    for key in keys:
        for (lab, item), yy in zip(rows, ypos):
            for dec, filled in ((full, True), (fast, False)):
                if dec is None:
                    continue
                v = vals(dec, key, item)
                if v is None:
                    continue
                yv = yy + offs[key] + (0.0 if filled else 0.06)
                if isinstance(v, (list, tuple)):
                    ax.plot(v, [yv, yv], color=colors[key], lw=3.2 if filled else 1.4, alpha=0.9 if filled else 0.8, solid_capstyle="butt")
                else:
                    ax.plot([v], [yv], marker="o", ms=5.5 if filled else 5, color=colors[key], mfc=colors[key] if filled else "white", mew=1.2, lw=0)
    ax.axvline(0.0, color=grid_c, lw=0.8, zorder=0)
    ax.set_yticks(ypos)
    ax.set_yticklabels([r[0] for r in rows])
    ax.set_xlabel("apex at the force minimum (meV)")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.grid(axis="x", color=grid_c, lw=0.5)
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color=colors[k], marker="o" if k != "co" else None, lw=0 if k != "co" else 3, label=full.hypotheses[k].label) for k in keys]
    handles += [Line2D([], [], color=muted, marker="o", lw=0, label="full stored volume"),
                Line2D([], [], color=muted, marker="o", mfc="white", lw=0, label=f"fast acquisition ({fast.notes.get('time_s', 0):.0f} s)" if fast else "")]
    ax.legend(handles=handles, loc="lower left", fontsize=7.5, frameon=False, ncol=2)
    ax.set_title("Each hypothesis at the sites, full volume (filled) and the lateral model's fast acquisition (open); (iii) as the range of "
                 "the CO fits within chi$^2$ 185 of the tail fit", color=ink, loc="left")
    # bottom right: error components
    ax = fig.add_subplot(gs[1, 3:])
    comp_keys = ("plain", "point_body", "point_apex", "molecule")
    xx = np.arange(len(comp_keys))
    width = 0.26
    series = []
    if statistical:
        series.append(("(a) statistical sd of the median (bootstrap)", [statistical.get(k, {}).get("median_f", np.nan) for k in comp_keys], "#8a8f98"))
    if acquisition:
        series.append((f"(b) acquisition, {fast.notes.get('time_s', 0):.0f} s run: rms per pixel" if fast else "(b) acquisition",
                       [acquisition[k]["rms_f"] for k in comp_keys], "#3561a8"))
    if acquisition_long and fast_long:
        series.append((f"(b) acquisition, {fast_long.notes.get('time_s', 0):.0f} s run: rms per pixel", [acquisition_long[k]["rms_f"] for k in comp_keys], "#86a7d8"))
    for j, (lab, v, c) in enumerate(series):
        ax.bar(xx + (j - (len(series) - 1) / 2) * width, v, width * 0.92, color=c, label=lab)
        for xi, vi in zip(xx, v):
            if np.isfinite(vi):
                ax.text(xi + (j - (len(series) - 1) / 2) * width, vi, f"{vi:.1f}", ha="center", va="bottom", fontsize=7, color=ink)
    sp = spread(full)
    ax.axhline(sp["pixel_width_f_median"], color="#b35c1e", lw=1.4, ls="--")
    ax.text(len(comp_keys) - 0.5, sp["pixel_width_f_median"], f"(d) spread between hypotheses (i)-(iv), median per pixel: {sp['pixel_width_f_median']:.0f} meV",
            ha="right", va="bottom", fontsize=7.8, color="#b35c1e")
    ax.text(len(comp_keys) - 0.5, sp["pixel_width_f_median"] * 0.82, "(c) model error on the twins (study): 5-27 meV rms, up to 46 at single pixels",
            ha="right", va="top", fontsize=7.8, color=muted)
    ax.set_xticks(xx)
    ax.set_xticklabels([full.hypotheses[k].label.replace(" = ", "\n= ") for k in comp_keys], fontsize=8)
    ax.set_ylabel("meV")
    ax.set_ylim(0, sp["pixel_width_f_median"] * 1.18)
    for s_ in ("top", "right"):
        ax.spines[s_].set_visible(False)
    ax.legend(loc="upper left", fontsize=7.5, frameon=False)
    ax.set_title("Error components, kept apart (force minimum)", color=ink, loc="left")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def _rng_txt(v):
    if v is None:
        return "none"
    return f"{v[0]:+.0f} to {v[1]:+.0f}" if abs(v[0] - v[1]) > 0.5 else f"{v[0]:+.0f}"


# --- the real-data deliverables -----------------------------------------------------------------------------------------------
def real_deliverables(log=print, n_draws=8, survey=True):
    """The real data: the full stored volume at the default placement, its statistical errors, the 163 s and 578 s lateral-
    model runs (cached) against it, the current survey's placement and its effect; saved as decomposition/real.* and the
    figure. Returns a dict of everything."""
    t0 = time.time()
    out = {}
    inp = input_from_volume()
    place = placement_from_current(inp.data_path)
    full = decompose(inp, place, log=log, label="real, full stored volume")
    log(report(full))
    stat = statistical_errors(inp, full, n_draws=n_draws, log=log)
    out.update(inp=inp, place=place, full=full, stat=stat)
    runs = {}
    for lab, (pitch, dur) in (("fast", (1.0, 0.25)), ("long", (0.5, 0.25))):
        key = find_run("simulator default", pitch, dur)
        if key is None:
            log(f"   {lab}: the lateral-model run ({pitch:g} A, {dur:g} s) is not cached; not run here")
            continue
        r_inp = input_from_run(key)
        dec = decompose(r_inp, place, log=log)
        log(report(dec))
        runs[lab] = (r_inp, dec, compare(dec, full))
    out["runs"] = runs
    if survey:
        sv = current_survey()
        diff = placement_difference(sv, place)
        dsv = decompose(inp, sv, log=log, label="real, full stored volume, survey placement")
        out["survey"] = dict(placement=sv, difference=diff, decomposition=dsv, compare=compare(dsv, full))
    errors = dict(statistical={k: v for k, v in stat.items()}, model_error=MODEL_ERROR_TWINS, spread=spread(full))
    if "fast" in runs:
        errors["acquisition_fast"] = runs["fast"][2]
    if "long" in runs:
        errors["acquisition_long"] = runs["long"][2]
    if "survey" in out:
        errors["placement_survey"] = dict(difference=out["survey"]["difference"], compare=out["survey"]["compare"],
                                          survey={k: v for k, v in out["survey"]["placement"].items() if not isinstance(v, np.ndarray)})
    extra = {}
    if "fast" in runs:
        for key, _, _ in HYPOTHESES:
            extra[f"fast_apex_f_{key}"] = runs["fast"][1].hypotheses[key].apex_f
    save(full, "real", errors=errors, extra_maps=extra)
    if "fast" in runs:
        save(runs["fast"][1], "real_fast_163s", errors=dict(acquisition=runs["fast"][2]))
    figure(full, runs["fast"][1] if "fast" in runs else None, runs["fast"][2] if "fast" in runs else None, stat,
           fast_long=runs["long"][1] if "long" in runs else None, acquisition_long=runs["long"][2] if "long" in runs else None)
    log(f"real deliverables: {time.time() - t0:.0f} s")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--draws", type=int, default=8, help="bootstrap draws for the statistical error")
    ap.add_argument("--no-survey", action="store_true")
    a = ap.parse_args(argv)
    real_deliverables(n_draws=a.draws, survey=not a.no_survey)


if __name__ == "__main__":
    main()
