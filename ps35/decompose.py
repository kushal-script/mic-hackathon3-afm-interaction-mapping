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
                       grid fits within a chi^2 tolerance of the tail fit: 185 (the real data's sub-grid sd of (b); chosen on
                       the real data, uncalibrated elsewhere) and 11.8 (DCHI2_TAIL). Where no grid fit is within 185, (iii) is
                       REJECTED by the data and reported as such (its best map only as a labelled aside). Most grid fits put
                       the metal point on a bound of its 1.5-5 A box (flagged; the 1.5 A lower bound is shorter than any
                       metal-C-O geometry, about 2.5-3 A): co_gap_sensitivity() redoes the grid with the bound at 2.5 / 3 A.
  (iv)  point = apex   the tail form, the whole point counted as apex; the deepest of the four labels as fitted here, not a
                       bound: with freer tip bodies the study's real values go 1-2 meV deeper at the force minimum (R5c)
  (v)   molecule       the molecule-specific energy itself: no hypothesis's median or deepest value can be deeper (per pixel
                       a tip-body term that is slightly positive after the corner-mean subtraction can make one deeper by
                       about a meV: (iv) on 12% of the real mask, by up to 1.35 meV)
Closest-plane values of (i), (ii) and (iv) rest on extrapolating an undamped r^-6 term below the force minimum (study R1:
damping would make the point 17-38 meV weaker at 4 A); lead with the force-minimum values (CLOSEST_PLANE_CAVEAT).

What a decomposition holds (decompose()): the plain and tail fits (Fitter.realization in 3-7.5, 4-7.5 and 5-7.5 A, as the
study's real part runs them), the CO grid fits, for every hypothesis the apex and tip-body maps at each pixel's force
minimum (from the input's own molecule-specific force) and at the closest plane, their medians and deepest pixels over the
input's own molecule mask (its molecule-specific energy at the closest plane below -20 meV), site values; the substrate
term; the force-minimum offset; every fit's parameters on a bound of their box (bounds: an optimizer that stops on a bound
is "converged" in the sense of nfev only, and the report says which); and the study's two diagnostics, (b) the chi^2 drop
from the free-g tail term against 11.8 and (a) the window-start statistic divided by max(1, chi^2/dof on 5-7.5 A) against
A_PLANES = 22 (both thresholds in-sample on the study's twins; neither calibrated on an acquisition).

Error components, kept apart and never merged:
  (a) statistical. Two estimates, neither validated on the real noise:
      - subgrid_spread(): the study's R5e, the same fits on the 16 disjoint every-8th-pixel sub-grids (data: independent
        pixel noise, plus aliasing of the structure); fit part only. On the real data it is about 1.8 times the bootstrap.
      - statistical_errors(): a parametric bootstrap. A stored volume gets the real file's pixel noise ('planes': correlated
        between heights, white across the surface) on the whole lattice, so it reaches the fit and the molecule-specific
        energy; the real noise is laterally correlated and 1.2-1.3 times larger above 6 A (study R4), so on the real data
        this is a lower bound. An acquisition gets its columns redrawn from their error bars (the lateral model's height
        correlation) and rebuilt: noise added to noisy columns, uncalibrated; its mean shift is reported with the sd.
      - On acquisitions the measured spread over repeated runs (seeds 1-3 of the benchmark cache) is the direct number.
  (b) acquisition: compare(fast, full), a fast run's apex minus the full volume's, per hypothesis, each at its own force
      minimum (which differ on about 60% of the mask), (iii) at fixed grid points. 'end to end': the run placed by its own
      current survey (its time is the run's plus the survey pass); 'acquisition only': both at the stored-current placement.
  (c) model error: not computable on the real data; MODEL_ERROR_TWINS cites the study; the check measures each hypothesis
      on the three twins against their truth, noise-free and (twin_pyramid_tail) under real-level noise.
  (d) the spread between hypotheses: spread(), by far the largest.
  (e) placement: placement_errors(), the tail and CO fits redone at each of locate_molecule's variant placements (its
      template and plane-set variants); the survey placement's effect is reported apart.

Placement. placement_from_current(): locate_molecule.locate on the stored current at 0, 0.2 and 0.4 A (the study's).
current_survey(): the acquisition's own way, one constant-height pass at the closest plane on a coarse grid
(Instrument.scan_pass; default 0.5 A pitch, 30 ms per pixel, 16.7 A/s so no settling holds; its simulated time is counted),
then locate on that image. survey_in_child() runs it in a child process (the simulator holds about 1 GB). On the twins both
are exact by construction (noise-free D4h current from the generator's own template): there they are sanity checks only.

Inputs on an acquisition (input_from_run): the estimate's errors are correlated across the surface, so chi^2 values, the
tolerances of (iii) and the thresholds of (a) and (b) are not calibrated there; they are reported, not trusted. On a noise-
free twin the fit is weighted by the real file's pixel noise and chi^2 is misfit only. When the tail fit's point vanishes
(C6 = 0, as on the tail-free twins), (i), (ii) and (iv) coincide and the hypotheses' range has zero width.

Usage (piece 11's notebook; from the project root):
    import sys; sys.path.insert(0, "ps35")
    import decompose as dc
    inp = dc.input_from_volume()                          # the real stored volume, through data/derived/reference.npz
    place = dc.placement_from_current(inp.data_path)      # locate_molecule on the stored current, 0-0.4 A
    dec = dc.decompose(inp, place)                        # fits, hypotheses (i)-(v), diagnostics, bounds
    print(dc.report(dec))                                 # per hypothesis: median / deepest, sites, bounds, caveats
    sub = dc.subgrid_spread(inp, dec)                     # (a) from 16 disjoint pixel sub-grids
    key = dc.find_run("simulator default", 1.0, 0.25)     # the 163 s lateral-model run (None if not cached)
    fast = dc.decompose(dc.input_from_run(key), place)    # (stored-current placement: the acquisition-only part of (b))
    print(dc.compare(fast, dec)["point_apex"]["rms_f"])   # (b), meV rms per pixel
    tmp = "/private/tmp/piece9_notebook"                  # save() and figure() write only there or to the deliverables
    dc.save(dec, "real", errors=dict(statistical_subgrid=sub), out_dir=tmp)
    dc.figure(dec, fast, path=tmp + "/decomposition.png")
    python -I ps35/decompose.py [--draws 8] [--out-dir D --figure F]   # every real-data deliverable (real_deliverables():
         data/derived/decomposition/real.{npz,json}, real_fast_163s.{npz,json}, survey_*.json, figures/decomposition.png;
         about 20 minutes, peak about 1.5 GB); ps35/check_decompose.py writes the same through the same save_real(), plus twins.json and its log.

Units: angstrom, Hz, meV, pN; arrays [y, x, z]. Nothing here writes outside data/derived/decomposition/,
figures/decomposition*.png or /private/tmp; the benchmark cache, the references and the twins are only read.
"""
import argparse
import gc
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
TEMP_ROOT = "/private/tmp"

WINDOWS = (st.MAIN, (4.0, 7.5), st.COMMON)   # the study's real part at a placement: main window plus what (a) needs
TOL_WIDE = 185.0            # chi^2 above the tail fit's: the real data's sub-grid sd of (b) (study R5e, 185.4); in-sample
TOL_NARROW = st.DCHI2_TAIL  # 11.8: the threshold of (b), chi^2_2 at p = 0.0027
NOISE_FLOOR_HZ = 1e-3       # an input whose own pixel noise has its median below this is noise-free (a generated volume)
SURVEY_PITCH_A = 0.5        # the current survey's grid
SURVEY_DWELL_S = 0.03       # per pixel: 0.5 A / 30 ms = 16.7 A/s, under the instrument's 20 A/s, so no settling holds
SURVEY_SEED = 1
SITES = ("Co", "pocket r1.4", "pocket r2.4", "N_pyrrole", "N_aza", "C_N", "C_C", "C_H", "H")
KEY_SITES = ("Co", "pocket r1.4", "N_pyrrole", "N_aza", "H")
PARAM_NAMES = ("K", "R", "h0", "offset x", "offset y", "C6", "g")
CO_PARAM_NAMES = ("K", "R", "h0", "offset x", "offset y", "metal C6", "metal g")
BOUND_TOL = (1.0, 1e-3, 1e-3, 1e-3, 1e-3, 1.0, 1e-3)        # meV A^6 for strengths, A for lengths
MODEL_ERROR_TWINS = ("study (point 7): the tail form's own error on the twins, 5-27 meV rms, up to 46 meV at single pixels; "
                     "C6 up to 4.6 times too large (pyramid) or 8-9 times too small (sphere). No twin in the real regime exists.")
FREER_BODIES = dict(source="study R5c (REAL_FINDINGS), the real full volume; cited, not recomputed here",
                    text=("(iv) with freer tip bodies: offset box +-12 A (chi^2 -91, C6 60.6 at g 3.67) -35.3 / -70.2, two free "
                          "spheres (chi^2 -121) -36.2 / -72.9 at the force minimum; the closest-plane deepest does not hold: "
                          "-84.9 here, -92.1 and -96.3 there"),
                    median_f=[-36.2, -35.3], deepest_f=[-72.9, -70.2], deepest_0=[-96.3, -92.1])
CLOSEST_PLANE_CAVEAT = ("closest-plane values lie below the force minimum, where the CO tilts; for (i), (ii) and (iv) they rest on "
                        "extrapolating an undamped r^-6 term down to the closest plane (study R1: Becke-Johnson damping of radius "
                        "3.5-4.3 A would make the point 17-38 meV weaker there). Lead with the force-minimum values.")
GATE3 = ("Gate 3 as written (the true apex inside a band on a generated volume) is not met and no band is validated: the "
         "hypotheses' range is set by assumption, not by the data; do not present it, or the study's bands, as an error bar.")
HYPOTHESES = (
    ("plain", "(i) plain split",
     "the plan's original: one sphere takes the whole 3-7.5 A signal as tip body (on the real data it collapses to a point "
     "r^-6 source); with (ii), the shallow end, never the central estimate"),
    ("point_body", "(ii) point = tip body",
     "the tail form (sphere plus an on-axis r^-6 point at free g) with the whole point counted as tip body: no CO dispersion "
     "above 3 A, which no real CO does"),
    ("co", "(iii) physical CO",
     "a CO of free-atom strength (25-35 eV A^6 per atom) at g 2.8-3.7 A kept in the apex, a free on-axis metal point "
     "1.5-5 A behind it counted as tip body, plus the sphere; the range over the grid fits within the chi^2 tolerance of "
     "the tail fit (185, in-sample on the real data, and 11.8); rejected where no grid fit is within 185. The metal point "
     "sits on a bound of its 1.5-5 A box in most grid fits, and 1.5 A is shorter than a metal-C-O geometry (about 2.5-3 A): "
     "the range is conditional on that box (see co_gap_sensitivity)"),
    ("point_apex", "(iv) point = apex",
     "the tail form with the whole on-axis point counted as apex (on the real data a CO 1.7 times a free CO molecule's "
     "dispersion); the deepest of the four labels as fitted, not a bound: with freer tip bodies the study's real values are "
     "-35 to -36 / -70 to -73 at the force minimum and -92 to -96 deepest at the closest plane (R5c)"),
    ("molecule", "(v) molecule-specific",
     "for scale: the whole molecule-specific energy, tip body zero; no hypothesis's median or deepest value can be deeper "
     "(per pixel one can be by about a meV where its tip-body term is slightly positive after the corner-mean subtraction)"),
)
LABELS = {k: lab for k, lab, _ in HYPOTHESES}
SPLIT_KEYS = ("plain", "point_body", "co", "point_apex")     # the hypotheses proper; "molecule" is the scale
STAT_KEYS = ("plain", "point_body", "point_apex", "molecule")
ERROR_KEYS = ("statistical", "statistical_subgrid", "acquisition_163s", "acquisition_578s", "repeated_acquisitions", "model_error",
              "spread", "placement", "placement_survey", "co_gap_sensitivity")
RUN_ERROR_KEYS = ("acquisition_end_to_end", "acquisition_only", "survey_vs_stored", "statistical", "repeated_acquisitions")
REAL_RUNS = (("163s", 1.0, 0.25), ("578s", 0.5, 0.25))
REAL_SEEDS = (1, 2, 3)


def _log(log, text=""):
    if log is not None:
        log(text)


def _allowed_dir(path, home):
    """True if `path` (a folder) is `home` or under the temporary root."""
    p = Path(path).resolve()
    return p == Path(home).resolve() or str(p).startswith(TEMP_ROOT)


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
    per-height pixel noise. A noise-free volume (median pixel noise below NOISE_FLOOR_HZ: the twins, 3.7-5.9e-4 Hz) is
    weighted by the real file's pixel noise instead, so that chi^2 differences mean what they mean on the real data."""
    data_path = Path(data_path)
    ref = Reference.load(reference_path_for(data_path))
    notes = {}
    if sigma is None:
        sigma = np.asarray(ref.pixel_noise_hz, float)
        notes["sigma"] = "the volume's own pixel noise (reference.pixel_noise_hz)"
        if np.median(sigma) < NOISE_FLOOR_HZ:
            real, z = _real_pixel_noise()
            if not np.allclose(z, ref.z):
                raise ValueError("lattices differ")
            sigma = real
            notes["sigma"] = (f"noise-free volume (own pixel-noise estimate median {np.median(ref.pixel_noise_hz):.1e} Hz): weighted by the real "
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
    if key is None:
        raise ValueError("input_from_run(None): the run is not cached with its columns (find_run returned None); run it with "
                         "benchmark.py first")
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
    label = name or f"{record['case']}, {pitch:g} A grid, {duration:g} s columns, seed {record['seed']} ({record['time_s']:.0f} s)"
    return Input(name=label, kind="run", x=x, y=y, z=z, corner_mask=cm, df=df, std=std, substrate_df=np.asarray(substrate, float),
                 energy=mol @ to_energy.T, force=mol @ to_force.T, sigma=sigma, to_energy=to_energy, to_force=to_force,
                 sensor=(float(saved["sensor"][0]), float(saved["sensor"][1]), float(saved["sensor"][2])), data_path=data_path,
                 origin=dict(noise="columns", key=key, record=record, spec=spec, saved=saved, lattice=lattice, energy_std=energy_std),
                 notes=dict(sigma="the estimate's own std, median per height (laterally correlated errors: chi^2 not calibrated)",
                            time_s=record["time_s"], free_jump_time_s=record["free_jump_time_s"], case=record["case"], key=key,
                            seed=record["seed"], rebuild_seconds=seconds, recorded_energy_rms_mev=record["energy"]["rms_closest_plane_mev"]))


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


def placement_variants(data_path=DATA_PATH):
    """locate_molecule.placement_spread on the stored current: the default placement and each of its variants (one change
    at a time: template kappa, gap and weights, the relative residual; plane sets 0.0 to 0.0-1.0 A), as placements."""
    import locate_molecule as lm
    t0 = time.time()
    sp = lm.placement_spread(data_path)
    b = sp["base"]
    out = [placement(t["x"], t["y"], t["angle_deg"], f"locate variant: {t['name']}", group=t["group"], name=t["name"]) for t in sp["table"]]
    return dict(base=placement(b["x"], b["y"], b["angle_deg"], "locate defaults"), variants=out, groups=sp["groups_all"], seconds=time.time() - t0)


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
    # FastSimulator keeps the last file's two volumes (about 1 GB) in a module cache for the next simulator; nothing here
    # needs them again, and a second survey would otherwise hold two files at once while it loads, so it is emptied
    import fast_reader
    fast_reader._VOLUME_CACHE.clear()
    del inst
    gc.collect()
    img = np.empty((len(ys), len(xs)))
    for k, (j, i) in enumerate(order):
        img[j, i] = res.current_na[k]
    sim_compute = time.time() - t0
    maps = dict(x=np.asarray(xs, float), y=np.asarray(ys, float), z=np.array([float(z)]), current=img[:, :, None], noise=np.array([np.nan]))
    r = lm.locate(maps, heights=(float(z),), step=1)
    return placement(r["x"], r["y"], r["angle_deg"], f"current survey ({pitch:g} A grid, {pixel_dwell * 1e3:g} ms per pixel, z {z:g} A, seed {seed})",
                     pass_s=float(total - t_cal), calibration_s=float(t_cal), total_s=float(total), settle_s=float(settle - settle0),
                     n_pixels=int(len(pts)), n_calls=int(calls), pitch=float(pitch), pixel_dwell=float(pixel_dwell), seed=int(seed),
                     compute_s=float(time.time() - t0), simulator_compute_s=float(sim_compute), starts=f"{r['starts_at_best']}/{r['starts_total']}",
                     residual_rms=float(r["residual_rms"]), image=img.astype(np.float32), xs=np.asarray(xs), ys=np.asarray(ys))


def survey_name(data_path=None, pitch=SURVEY_PITCH_A, seed=SURVEY_SEED):
    return f"{Path(data_path).stem if data_path else 'real'}_{pitch:g}A" + ("" if seed == SURVEY_SEED else f"_seed{seed}")


def survey_in_child(data_path=None, pitch=SURVEY_PITCH_A, pixel_dwell=SURVEY_DWELL_S, z=0.0, seed=SURVEY_SEED, name=None, out_dir=OUT_DIR):
    """current_survey() in a child process of the same interpreter (python -I), so that the simulator's two volumes (about
    1 GB, which the allocator does not hand back) never sit in the caller's memory; the caller waits, so only one heavy
    process runs at a time. The child writes <out_dir>/survey_<name>.json (placement, times, image; out_dir is
    data/derived/decomposition or a temporary folder) and this returns its contents (the image as an array)."""
    import subprocess
    if not _allowed_dir(out_dir, OUT_DIR):
        raise ValueError("survey_in_child writes only under data/derived/decomposition/ (or a temporary folder)")
    name = name or survey_name(data_path, pitch, seed)
    out = Path(out_dir) / f"survey_{name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, "-I", "-B", os.path.abspath(__file__), "--survey", str(data_path or ""), "--pitch", str(pitch), "--dwell", str(pixel_dwell),
           "--z", str(z), "--seed", str(seed), "--json", str(out)]
    run = subprocess.run(cmd, capture_output=True, text=True)
    if run.returncode != 0:
        raise RuntimeError(f"survey child failed:\n{run.stdout[-2000:]}\n{run.stderr[-3000:]}")
    sv = json.loads(out.read_text())
    sv["image"] = np.asarray(sv["image"], np.float32)
    return sv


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
    co: list                  # the CO grid fits: dict(c6co, gco, fit, dchi2, accept_wide, accept_narrow, apex_f, apex_0, bounds)
    hypotheses: dict
    diagnostics: dict
    offset: dict              # the force minimum above the closest plane over the mask
    substrate: dict
    converged: dict
    seconds: float
    notes: dict = field(default_factory=dict)
    bounds: dict = field(default_factory=dict)              # parameters on a bound of their box, per fit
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

    @property
    def co_status(self):
        """'accepted', 'rejected' (no grid fit within TOL_WIDE) or 'not run'."""
        h = self.hypotheses["co"]
        if h.extra.get("skipped"):
            return "not run"
        return "rejected" if h.extra.get("rejected") else "accepted"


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


def bound_flags(p, lo, hi, names=PARAM_NAMES):
    """The parameters of p within BOUND_TOL of a bound of the box (lo, hi): ['R lo', 'offset y hi', ...]."""
    p, lo, hi = (np.asarray(v, float) for v in (p, lo, hi))
    out = []
    for i in range(len(p)):
        if p[i] <= lo[i] + BOUND_TOL[i]:
            out.append(f"{names[i]} lo")
        elif p[i] >= hi[i] - BOUND_TOL[i]:
            out.append(f"{names[i]} hi")
    return out


def _co_box(gco, gap_lo=st.METAL_GAP[0]):
    return np.r_[st.SPHERE_LO, 0.0, gco + gap_lo], np.r_[st.SPHERE_HI, st.TAIL_HI[0], gco + st.METAL_GAP[1]]


def _co_fit(fitter, data, sigma, pm, pt, c6co, gco, starts=None, gap_lo=st.METAL_GAP[0]):
    """One R5b grid fit: a CO of per-atom C6 c6co at height gco subtracted as a fixed tail (kept in the apex), the sphere and
    a free on-axis metal point gco + gap_lo to gco + 5 A fitted (tip body); the study's four starts and bounds (with the
    gap's lower bound gap_lo = 1.5 A the study's; a start below a raised bound is moved 0.1 A above it)."""
    pr = fitter.problem(data, sigma, st.MAIN, g_fixed=gco, c6_fixed=c6co)
    lo, hi = _co_box(gco, gap_lo)
    if starts is None:
        g = lambda d: gco + max(d, gap_lo + 0.1) if gap_lo > st.METAL_GAP[0] else gco + d  # noqa: E731
        starts = [np.r_[pt.p[:5], 2e4, g(3.0)], np.r_[pm.p, 2e4, g(2.0)], np.r_[pt.p[:5], 5e4, g(1.6)], np.r_[pm.p, 1e3, g(4.0)]]
    return st.fit_bounded(pr, starts, lo, hi, linear=False)


def _co_entry(f, c6co, gco, pt_chi2, maps, gap_lo=st.METAL_GAP[0]):
    """A CO grid point's record: the fit, chi^2 above the tail fit, acceptance at both tolerances, apex maps, bound flags."""
    d = f.chi2 - pt_chi2
    lo, hi = _co_box(gco, gap_lo)
    flags = bound_flags(f.p, lo, hi, CO_PARAM_NAMES)
    metal = "lo" if "metal g lo" in flags else ("hi" if "metal g hi" in flags else None)
    return dict(c6co=float(c6co), gco=float(gco), fit=f, dchi2=float(d), accept_wide=bool(d <= TOL_WIDE), accept_narrow=bool(d <= TOL_NARROW),
                apex_f=maps[0], apex_0=maps[1], bounds=flags, metal_bound=metal, metal_zero=bool("metal C6 lo" in flags))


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


def _pt(c):
    return f"CO {c['c6co'] / 1e3:g} at g {c['gco']:g}"


def _co_ranges(acc, mask):
    """Ranges of the medians and deepest pixels over a set of grid points, and which point gives each edge (with its
    metal point's bound)."""
    out = dict(median_f=_range(np.median(c["apex_f"][mask]) for c in acc), deepest_f=_range(c["apex_f"][mask].min() for c in acc),
               median_0=_range(np.median(c["apex_0"][mask]) for c in acc), deepest_0=_range(c["apex_0"][mask].min() for c in acc))
    edges = {}
    for name, fn, w in (("median_f", np.median, "f"), ("deepest_f", np.min, "f"), ("median_0", np.median, "0"), ("deepest_0", np.min, "0")):
        if acc:
            vals = [(float(fn(c[f"apex_{w}"][mask])), c) for c in acc]
            dv, dc_ = min(vals, key=lambda t: t[0])
            sv, sc_ = max(vals, key=lambda t: t[0])
            edges[name] = dict(deep=dict(point=_pt(dc_), value=dv, metal_bound=dc_.get("metal_bound")),
                               shallow=dict(point=_pt(sc_), value=sv, metal_bound=sc_.get("metal_bound")))
    out["edges"] = edges
    return out


def _co_hypothesis(co, mask, mol, x, y, angle, assumption):
    """(iii): the map of the best-fitting CO grid point (lowest chi^2), and the range over the grid fits within each
    tolerance: of their medians and deepest pixels, and per pixel (the envelope over the wide set). When no grid fit is
    within TOL_WIDE the hypothesis is rejected (extra['rejected']); its best map stays only as a labelled aside."""
    best = min(co, key=lambda c: c["fit"].chi2)
    st_ = _hyp_stats(best["apex_f"], best["apex_0"], mask, mol, x, y, angle)
    extra = dict(best=dict(c6co=best["c6co"], gco=best["gco"], dchi2=best["dchi2"], accepted=best["accept_wide"], metal_bound=best["metal_bound"],
                           metal_c6=float(best["fit"].p[5]), metal_g=float(best["fit"].p[6])),
                 rejected=not best["accept_wide"])
    for tol_name, key in (("wide", "accept_wide"), ("narrow", "accept_narrow")):
        acc = [c for c in co if c[key]]
        extra[tol_name] = dict(tolerance=TOL_WIDE if tol_name == "wide" else TOL_NARROW, n=len(acc), of=len(co),
                               points=[(c["c6co"], c["gco"]) for c in acc], **_co_ranges(acc, mask))
        if acc:
            extra[tol_name]["lo_f"] = np.min([c["apex_f"] for c in acc], axis=0).astype(np.float32)
            extra[tol_name]["hi_f"] = np.max([c["apex_f"] for c in acc], axis=0).astype(np.float32)
            extra[tol_name]["lo_0"] = np.min([c["apex_0"] for c in acc], axis=0).astype(np.float32)
            extra[tol_name]["hi_0"] = np.max([c["apex_0"] for c in acc], axis=0).astype(np.float32)
            extra[tol_name]["sites_f"] = {k: _range(st.real_sites(c["apex_f"], mol, x, y, angle)[0][k] for c in acc) for k in SITES}
    acc = [c for c in co if c["accept_wide"]]
    on = [c for c in co if c["metal_bound"]]
    extra["bound_summary"] = dict(grid_on_bound=len(on), of=len(co), accepted_on_bound=sum(1 for c in acc if c["metal_bound"]), accepted=len(acc),
                                  metal_zero=sum(1 for c in co if c["metal_zero"]),
                                  text=(f"metal point on a bound of its {st.METAL_GAP[0]:g}-{st.METAL_GAP[1]:g} A box in {len(on)} of {len(co)} grid fits "
                                        f"({sum(1 for c in acc if c['metal_bound'])} of the {len(acc)} within {TOL_WIDE:g}); best map {_pt(best)} "
                                        f"{'on its ' + best['metal_bound'] + ' bound' if best['metal_bound'] else 'inside the box'}"))
    extra["grid"] = [dict(c6co=c["c6co"], gco=c["gco"], dchi2=c["dchi2"], accept_wide=c["accept_wide"], accept_narrow=c["accept_narrow"],
                          median_f=float(np.median(c["apex_f"][mask])), deepest_f=float(c["apex_f"][mask].min()),
                          median_0=float(np.median(c["apex_0"][mask])), deepest_0=float(c["apex_0"][mask].min()),
                          metal_c6=float(c["fit"].p[5]), metal_g=float(c["fit"].p[6]), metal_bound=c["metal_bound"], bounds=c["bounds"],
                          nfev=int(c["fit"].nfev)) for c in co]
    return Hypothesis("co", LABELS["co"], assumption, best["apex_f"], best["apex_0"], st_, extra)


def _skipped_co(shape, assumption):
    """(iii) when the CO grid is not run (decompose(co_grid=None)): NaN maps, no statistics."""
    nan = np.full(shape, np.nan, np.float32)
    keys = ("median_f", "deepest_f", "mean_f", "median_0", "deepest_0", "mean_0")
    empty = lambda tol: dict(tolerance=tol, n=0, of=0, points=[], median_f=None, deepest_f=None, median_0=None, deepest_0=None, edges={})  # noqa: E731
    stats = dict({k: None for k in keys}, sites_f={k: None for k in SITES}, sites_0={k: None for k in SITES}, deepest_site_f=None)
    return Hypothesis("co", LABELS["co"], assumption, nan, nan, stats,
                      dict(best=None, wide=empty(TOL_WIDE), narrow=empty(TOL_NARROW), grid=[], skipped=True, rejected=False, bound_summary=None))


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
    for c6co in (co_grid[0] if co_grid else ()):
        for gco in co_grid[1]:
            f = _co_fit(fitter, data, sigma, pm, pt, c6co, gco)
            c0, cf = _maps(scorer, shape, f.p[:5], point=(f.p[5], f.p[6]))
            co.append(_co_entry(f, c6co, gco, pt.chi2, ((molf - cf).astype(np.float32), (mol0 - c0).astype(np.float32))))
    hyps["co"] = _co_hypothesis(co, mask, mol, x, y, ang, texts["co"]) if co else _skipped_co(shape, texts["co"])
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
                        "weights, so it says the term is there, not how strong (study R5d); on 80 tail-free sphere draws it never "
                        "fired, but its largest null value under height-correlated noise was 11.1. (a)'s threshold 22 was set just "
                        "below the largest of the study's 60 tail-free 'planes' draws, about 40 independent ones (the twins share "
                        "seeds): in-sample, false-positive rate not measured out of sample."
                        + (" On an acquisition's estimate the errors are correlated across the surface, so neither threshold is "
                           "calibrated there." if inp.kind == "run" else "")
                        + (" Noise-free input: chi^2 is misfit only." if inp.notes.get("noise_free") or inp.kind == "truth" else "")))
    sub_z = inp.to_energy @ np.asarray(inp.substrate_df, float)
    substrate = dict(curve_10=sub_z.astype(float), at_closest_plane_10=float(sub_z[0]),
                     at_force_min_10_median=float(np.median(sub_z[kmin][mask])),
                     convention="corner-mean curve converted with zero energy and force at 10 A (the molecule-specific parts' convention); "
                                "not a physical well depth")
    if inp.substrate_energy_full is not None:
        zs, es = inp.substrate_energy_full
        substrate["at_closest_plane_30"] = float(np.interp(0.0, zs, es))
        substrate["note_30"] = "zero at the top of the data (30 A), reference.py's substrate energy; differs by a constant plus a linear term"
    conv = dict(plain=bool(pm.nfev < st.MAX_NFEV and np.isfinite(pm.chi2)), tail=bool(pt.nfev < st.MAX_NFEV and np.isfinite(pt.chi2)),
                co=bool(all(c["fit"].nfev < st.MAX_NFEV and np.isfinite(c["fit"].chi2) for c in co)))
    conv["all"] = all(conv.values())
    conv["meaning"] = "the optimizer stopped before its evaluation limit with a finite chi^2; a fit on a bound of its box counts (see bounds)"
    bnd = dict(plain=bound_flags(pm.p, *st.bounds(5)), tail=bound_flags(pt.p, *st.bounds(7)),
               co={_pt(c): c["bounds"] for c in co},
               tail_g_on_bound=bool(pt.p[6] <= st.TAIL_LO[1] + BOUND_TOL[6] or pt.p[6] >= st.TAIL_HI[1] - BOUND_TOL[6]),
               tail_point_vanished=bool(pt.p[5] <= BOUND_TOL[5]))
    dec = Decomposition(name=label or inp.name, kind=inp.kind, placement=dict(place), mask=mask, kmin=kmin, z=inp.z, x=inp.x, y=inp.y,
                        mol_0=mol0, mol_f=molf, fits=fits, co=co, hypotheses=hyps, diagnostics=diag, offset=_offset_stats(inp.z, kmin, mask),
                        substrate=substrate, converged=conv, seconds=time.time() - t0,
                        notes=dict(inp.notes, fit_seconds=t_fit, mask_share=float(mask.mean())), bounds=bnd,
                        _ctx=dict(body=body, mol=mol, fitter=fitter, sub=sub, sigma=sigma, scorer=scorer))
    _log(log, f"   decomposed {dec.name} at ({place['x']:.3f}, {place['y']:.3f}) {place['angle_deg']:.2f} deg in {dec.seconds:.0f} s")
    return dec


def co_point(dec, c6co, gco):
    """The CO grid entry of a decomposition at (c6co, gco), or None."""
    for c in dec.co:
        if abs(c["c6co"] - c6co) < 1e-6 and abs(c["gco"] - gco) < 1e-9:
            return c
    return None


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
    at the force minimum, the fits on a bound, the diagnostics, the force-minimum offset and the caveats."""
    d, o = dec.diagnostics, dec.offset
    co = dec.hypotheses["co"]
    lines = [f"{dec.name}: placement ({dec.placement['x']:.3f}, {dec.placement['y']:.3f}) A, {dec.placement['angle_deg']:.2f} deg "
             f"[{dec.placement.get('source', '')}]; mask {dec.mask.mean():.0%} of the frame",
             f"  force minimum above the closest plane over the mask: median {o['median_a']:.2f} A, above on {o['above_share']:.0%}, "
             f"90th percentile {o['p90_a']:.2f}, highest {o['max_a']:.2f}",
             f"  plain fit: {st.fmt_p(dec.plain.p, tail=False)}, chi2/dof {dec.plain.red:.3f}; tail fit: {st.fmt_p(dec.tail.p)}, C6 "
             f"{dec.tail.p[5] / 1e3:.1f} eV A^6 at g {dec.tail.p[6]:.2f} A, chi2/dof {dec.tail.red:.3f}",
             f"  on a bound of the box: plain {dec.bounds.get('plain') or 'none'}; tail {dec.bounds.get('tail') or 'none'}"
             + (f"; (iii) {co.extra['bound_summary']['text']}" if co.extra.get("bound_summary") else ""),
             f"  diagnostics: (b) chi^2 drop {d['b']:.1f} against {d['b_threshold']:g} ({'fires' if d['b_fires'] else 'silent'}); "
             f"(a) {d['a_raw']:.1f} / max(1, {d['red_common']:.2f}) = {d['a']:.1f} against {d['a_threshold']:g} ({'fires' if d['a_fires'] else 'silent'})",
             f"  apex (meV)                                        force min: median          deepest     | closest plane: median        deepest"]
    for key, label, mf, df_, m0, d0 in hypothesis_rows(dec):
        lines.append(f"  {label:<48s} {_fmt(mf)} {_fmt(df_)} | {_fmt(m0)} {_fmt(d0)}")
    if dec.co_status == "rejected":
        b = co.extra["best"]
        lines.append(f"  (iii) REJECTED: no CO grid fit within {TOL_WIDE:g} of the tail fit (best {_pt(b)}, chi^2 {b['dchi2']:+.1f}); its map is an aside, "
                     f"not a hypothesis")
    elif dec.co_status == "accepted":
        e = co.extra["wide"]["edges"].get("median_f")
        if e:
            mb = lambda b: f"metal on its {b} bound" if b else "metal inside its box"  # noqa: E731
            lines.append(f"  (iii) median range edges: deep {e['deep']['point']} ({mb(e['deep']['metal_bound'])}), shallow {e['shallow']['point']} "
                         f"({mb(e['shallow']['metal_bound'])}); best map {_pt(co.extra['best'])}")
    site = lambda k, s: dec.hypotheses[k].stats["sites_f"][s]  # noqa: E731
    lines.append("  sites at the force minimum (meV): " + "; ".join(
        f"{s} " + " | ".join("-" if site(k, s) is None or (k == "co" and dec.co_status != "accepted") else f"{site(k, s):.0f}"
                             for k in ("plain", "point_body", "co", "point_apex", "molecule"))
        for s in KEY_SITES) + "   [(i) | (ii) | (iii) best | (iv) | (v)]")
    lines.append(f"  caveat: {CLOSEST_PLANE_CAVEAT}")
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


def _view(d):
    """(kmin, mask, {key: (apex_f, apex_0)}, co entries) of a Decomposition or of a refit() result."""
    if isinstance(d, dict):
        return d["kmin"], d["mask"], {k: (d[k]["apex_f"], d[k]["apex_0"]) for k in STAT_KEYS}, d.get("co_points", [])
    return d.kmin, d.mask, {k: (d.hypotheses[k].apex_f, d.hypotheses[k].apex_0) for k in STAT_KEYS}, d.co


def _envelope(dec, where="f", tol="wide"):
    """Per pixel the lowest and highest apex over hypotheses (i), (ii), (iv) and the CO grid fits within the tolerance."""
    _, _, maps, co = _view(dec)
    i = 0 if where == "f" else 1
    a = [maps[k][i] for k in ("plain", "point_body", "point_apex")]
    a += [c[f"apex_{where}"] for c in co if c["accept_wide" if tol == "wide" else "accept_narrow"]]
    a = np.stack(a)
    return a.min(axis=0), a.max(axis=0)


def _diff(a_f, a_0, b_f, b_0, mask_a, mask_b, m):
    """a's maps minus b's over the mask m (rms, mean, largest |difference|), and the differences of the medians and deepest
    values, each over its own mask."""
    o = {}
    for w, aa, bb in (("f", a_f, b_f), ("0", a_0, b_0)):
        d = (np.asarray(aa, float) - np.asarray(bb, float))[m]
        o[f"rms_{w}"], o[f"mean_{w}"], o[f"max_{w}"] = st.rms(d), float(d.mean()), float(np.max(np.abs(d)))
        o[f"d_median_{w}"] = float(np.median(np.asarray(aa)[mask_a]) - np.median(np.asarray(bb)[mask_b]))
        o[f"d_deepest_{w}"] = float(np.asarray(aa)[mask_a].min() - np.asarray(bb)[mask_b].min())
    return o


def _compare_co(a, b, m):
    """(iii) of a against b at FIXED grid points: b's best point (the headline), every point accepted on either side, and
    apart from them the change of selection (best point and accepted sets), whose best-minus-best difference is not an
    acquisition error."""
    nan = dict(rms_f=float("nan"), mean_f=float("nan"), max_f=float("nan"), rms_0=float("nan"), mean_0=float("nan"), max_0=float("nan"),
               d_median_f=None, d_deepest_f=None, d_median_0=None, d_deepest_0=None)
    if not a.co or not b.co:
        return dict(nan, status="not run")
    bb = b.hypotheses["co"].extra["best"]
    ca, cb = co_point(a, bb["c6co"], bb["gco"]), co_point(b, bb["c6co"], bb["gco"])
    if ca is None or cb is None:
        return dict(nan, status="grids differ")
    o = _diff(ca["apex_f"], ca["apex_0"], cb["apex_f"], cb["apex_0"], a.mask, b.mask, m)
    o.update(status=f"at the reference's best grid point, {_pt(cb)} (the same point on both sides)", point=[cb["c6co"], cb["gco"]],
             rejected_a=a.co_status == "rejected", rejected_b=b.co_status == "rejected")
    pts = []
    for c in b.co:
        c2 = co_point(a, c["c6co"], c["gco"])
        if c2 is not None and (c["accept_wide"] or c2["accept_wide"]):
            pts.append(dict(point=[c["c6co"], c["gco"]], a_dchi2=c2["dchi2"], b_dchi2=c["dchi2"], a_accept=c2["accept_wide"], b_accept=c["accept_wide"],
                            **_diff(c2["apex_f"], c2["apex_0"], c["apex_f"], c["apex_0"], a.mask, b.mask, m)))
    o["per_point"] = pts
    ba = a.hypotheses["co"].extra["best"]
    best_a = co_point(a, ba["c6co"], ba["gco"])
    o["selection"] = dict(best_a=_pt(ba), best_b=_pt(bb), best_changed=_pt(ba) != _pt(bb),
                          a_accepted=[_pt(c) for c in a.co if c["accept_wide"]], b_accepted=[_pt(c) for c in b.co if c["accept_wide"]],
                          best_minus_best=_diff(best_a["apex_f"], best_a["apex_0"], cb["apex_f"], cb["apex_0"], a.mask, b.mask, m),
                          note="a change of the selected grid point, not an acquisition error (the tolerance is uncalibrated on an acquisition)")
    for tol in ("wide", "narrow"):
        ea, eb = a.hypotheses["co"].extra[tol], b.hypotheses["co"].extra[tol]
        o[f"range_{tol}"] = dict(a_median_f=ea["median_f"], b_median_f=eb["median_f"], a_deepest_f=ea["deepest_f"], b_deepest_f=eb["deepest_f"],
                                 a_n=ea["n"], b_n=eb["n"])
    return o


def compare(a, b, mask=None):
    """(b) acquisition (or placement) difference: hypothesis by hypothesis, a's apex minus b's at each one's OWN force
    minimum (they differ on about 60% of the mask between a fast run and the full volume: kmin_agreement) and at the
    closest plane, over b's mask (or `mask`): rms, mean, largest |difference|; and the differences of the medians and
    deepest values (each over its own mask). (iii) at fixed grid points (_compare_co), never best point against best point."""
    m = b.mask if mask is None else mask
    out = {}
    for key in STAT_KEYS:
        ha, hb = a.hypotheses[key], b.hypotheses[key]
        out[key] = _diff(ha.apex_f, ha.apex_0, hb.apex_f, hb.apex_0, a.mask, b.mask, m)
    out["co"] = _compare_co(a, b, m)
    out["fits"] = dict(a_tail_c6=float(a.tail.p[5]), b_tail_c6=float(b.tail.p[5]), a_tail_g=float(a.tail.p[6]), b_tail_g=float(b.tail.p[6]),
                       a_b=a.diagnostics["b"], b_b=b.diagnostics["b"], a_a=a.diagnostics["a"], b_a=b.diagnostics["a"],
                       a_tail_bounds=a.bounds.get("tail"), b_tail_bounds=b.bounds.get("tail"))
    out["mask_agreement"] = float(np.mean(a.mask == b.mask))
    out["kmin_agreement"] = float(np.mean((a.kmin == b.kmin)[m]))
    out["offset_median_a"], out["offset_median_b"] = a.offset["median_a"], b.offset["median_a"]
    return out


def truth_errors(dec, truth_apex):
    """On a twin: each hypothesis's apex against the true apex (Truth 'apex_total' in reference.py's convention, [y, x, z])
    at the input's own force minimum and at the closest plane, over its own mask: rms, bias (mean), largest |error|; and
    the share of the mask's pixels whose true apex lies inside the hypotheses' range: the envelope over (i), (ii), (iv)
    and the CO grid fits within each tolerance, and the literal interval between (iv) (deep end) and (i) (shallow end).
    (iii) is the best ACCEPTED grid fit; when no grid fit is within TOL_WIDE it is reported as rejected (NaN errors) and the
    best rejected map's error only as 'co_best_rejected'. `dec` is a Decomposition or a refit() result (a noisy draw)."""
    kmin, m, maps, co = _view(dec)
    tf = np.take_along_axis(truth_apex, kmin[:, :, None], 2)[:, :, 0]
    t0 = truth_apex[:, :, 0]
    out = dict(true_median_f=float(np.median(tf[m])), true_deepest_f=float(tf[m].min()), true_median_0=float(np.median(t0[m])),
               true_deepest_0=float(t0[m].min()))

    def err(af, a0):
        o = {}
        for w, a, t in (("f", af, tf), ("0", a0, t0)):
            e = (np.asarray(a, float) - t)[m]
            o[f"rms_{w}"], o[f"bias_{w}"], o[f"max_{w}"] = st.rms(e), float(e.mean()), float(np.max(np.abs(e)))
        return o

    for key in STAT_KEYS:
        out[key] = err(*maps[key])
    nan = dict(rms_f=float("nan"), bias_f=float("nan"), max_f=float("nan"), rms_0=float("nan"), bias_0=float("nan"), max_0=float("nan"))
    if not co:
        out["co"] = dict(nan, status="not run")
    else:
        best = min(co, key=lambda c: c["dchi2"])
        acc = [c for c in co if c["accept_wide"]]
        if best["accept_wide"]:
            out["co"] = dict(err(best["apex_f"], best["apex_0"]), status=f"accepted: {len(acc)} of {len(co)} grid fits within {TOL_WIDE:g}",
                             point=_pt(best))
            rr = [err(c["apex_f"], c["apex_0"])["rms_f"] for c in acc]
            out["co_accepted_rms_f"] = [min(rr), max(rr)]
        else:
            out["co"] = dict(nan, status=f"rejected: none of {len(co)} grid fits within {TOL_WIDE:g} of the tail fit (best {_pt(best)}, "
                                         f"chi^2 {best['dchi2']:+.1f})")
            out["co_best_rejected"] = dict(err(best["apex_f"], best["apex_0"]), point=_pt(best), dchi2=float(best["dchi2"]),
                                           note="an aside: the data reject this map")
    for tol in ("wide", "narrow"):
        for w, t in (("f", tf), ("0", t0)):
            lo, hi = _envelope(dec, w, tol)
            out[f"inside_envelope_{tol}_{w}"] = float(np.mean(((t >= lo - 1e-9) & (t <= hi + 1e-9))[m]))
    for w, t in (("f", tf), ("0", t0)):
        i = 0 if w == "f" else 1
        a, b = maps["point_apex"][i], maps["plain"][i]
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


def refit(dec, inp, co="all"):
    """The decomposition's fits redone on another input at the same placement (a resampled or noisy version): the plain and
    tail forms in the main window, warm-started from dec's optima as the study's noisy fits are (Fitter.realization with
    warm; a cold decompose() gives the same medians to 0.01 meV on noisy twins, including both tail modes), and the CO grid
    points (co='all': all 12, each from its own optimum, one start, with chi^2 and acceptance recomputed against this
    input's tail fit; 'accepted': only those dec accepted; 'none'); maps over the whole frame with the new input's
    molecule-specific energy and force minimum, and the same body maps at dec's energy and force minimum ('fit only')."""
    ctx = dec._ctx
    if "fitter" not in ctx:
        raise ValueError("refit needs an unreleased decomposition (its fitter and scorer)")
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
    pts = []
    for c in dec.co:
        if co == "all" or (co == "accepted" and c["accept_wide"]):
            f = _co_fit(fitter, data, sigma, pm, pt, c["c6co"], c["gco"], starts=[c["fit"].p])
            d = f.chi2 - pt.chi2
            pts.append(dict(put(f.p[:5], point=(f.p[5], f.p[6])), c6co=c["c6co"], gco=c["gco"], dchi2=float(d), accept_wide=bool(d <= TOL_WIDE),
                            accept_narrow=bool(d <= TOL_NARROW), base_accept_wide=c["accept_wide"], p=f.p.copy()))
    out["co_points"], out["co_mode"] = pts, co
    out["molecule"] = dict(apex_f=molfn, apex_0=mol0n, fit_f=dec.mol_f, fit_0=dec.mol_0)
    out["mask"], out["kmin"] = inp.mask, inp.kmin
    out["tail_p"], out["plain_p"] = pt.p.copy(), pm.p.copy()
    out["b"], out["chi2_tail"], out["chi2_plain"] = float(pm.chi2 - pt.chi2), float(pt.chi2), float(pm.chi2)
    return out


def _edges(points, m, kind, pre=""):
    out = {}
    for w in ("f", "0"):
        meds = [float(np.median(c[f"{kind}_{w}"][m])) for c in points]
        deps = [float(c[f"{kind}_{w}"][m].min()) for c in points]
        out.update({f"{pre}median_{w}_lo": min(meds), f"{pre}median_{w}_hi": max(meds), f"{pre}deepest_{w}_lo": min(deps), f"{pre}deepest_{w}_hi": max(deps)})
    return out


def _summarise_draw(dec, r):
    """Medians and deepest values over dec's mask (fixed, so draws compare like with like) of one refit's maps; (iii) over
    dec's accepted set (fixed), over the draw's own accepted set (recomputed; co='all' only) and at dec's best point."""
    m = dec.mask
    out = {}
    for key in STAT_KEYS:
        out[key] = {f"{pre}{s}_{w}": float(f(r[key][f"{kind}_{w}"][m])) for kind, pre in (("apex", ""), ("fit", "fit_"))
                    for w in ("f", "0") for s, f in (("median", np.median), ("deepest", np.min))}
    pts = r.get("co_points", [])
    fixed = [c for c in pts if c["base_accept_wide"]]
    if fixed:
        out["co"] = dict(_edges(fixed, m, "apex"), **_edges(fixed, m, "fit", "fit_"))
    own = [c for c in pts if c["accept_wide"]]
    if r.get("co_mode") == "all" and pts:
        out["co_recomputed"] = dict(n=len(own), **(_edges(own, m, "apex") if own else {}))
    bb = dec.hypotheses["co"].extra.get("best")
    bp = [c for c in pts if bb and abs(c["c6co"] - bb["c6co"]) < 1e-6 and abs(c["gco"] - bb["gco"]) < 1e-9]
    if bp:
        c = bp[0]
        out["co_best_point"] = {f"{pre}{s}_{w}": float(f(c[f"{kind}_{w}"][m])) for kind, pre in (("apex", ""), ("fit", "fit_"))
                                for w in ("f", "0") for s, f in (("median", np.median), ("deepest", np.min))}
    base_set = sorted(_pt(c) for c in dec.co if c["accept_wide"])
    out["params"] = dict(tail_c6=float(r["tail_p"][5]), tail_g=float(r["tail_p"][6]), b=float(r["b"]),
                         plain_k=float(r["plain_p"][0]), plain_r=float(r["plain_p"][1]),
                         co_set=sorted(_pt(c) for c in own) if r.get("co_mode") == "all" else None,
                         co_set_changed=(sorted(_pt(c) for c in own) != base_set) if r.get("co_mode") == "all" else None)
    return out


class Draws:
    """Accumulates refit() results (or any dict of the same shape) over draws: per hypothesis the sd, mean, shift from the
    base estimate (mean - base), rms about the base and range over the draws of the median and deepest values (over the
    base's mask), per pixel the sd map, and the tail parameters per draw."""

    def __init__(self, dec):
        self.dec, self.rows, self.sums, self.sq, self.n = dec, [], {}, {}, 0

    def add(self, r):
        row = _summarise_draw(self.dec, r)
        self.rows.append(row)
        maps = {key: r[key] for key in STAT_KEYS}
        bb = self.dec.hypotheses["co"].extra.get("best")
        for c in r.get("co_points", []):
            if bb and abs(c["c6co"] - bb["c6co"]) < 1e-6 and abs(c["gco"] - bb["gco"]) < 1e-9:
                maps["co_best_point"] = c
        for key, mp in maps.items():
            for w in ("f", "0"):
                for kind in ("apex", "fit"):
                    a = np.asarray(mp[f"{kind}_{w}"], float)
                    k = (key, kind, w)
                    self.sums[k] = self.sums.get(k, 0.0) + a
                    self.sq[k] = self.sq.get(k, 0.0) + a * a
        self.n += 1
        return row

    def _base(self):
        dec = self.dec
        base = {key: dict(dec.hypotheses[key].stats) for key in STAT_KEYS}
        h = dec.hypotheses["co"]
        if h.extra.get("best"):
            base["co_best_point"] = dict(h.stats)
        w = h.extra.get("wide", {})
        if w.get("median_f"):
            bc = {}
            for nm in ("median_f", "deepest_f", "median_0", "deepest_0"):
                bc[f"{nm}_lo"], bc[f"{nm}_hi"] = w[nm]
            base["co"] = base["co_recomputed"] = {f"{s}_{w_}_{e}": bc[f"{s}_{w_}_{e}"] for s in ("median", "deepest") for w_ in ("f", "0") for e in ("lo", "hi")}
        return base

    def result(self, **info):
        n, m = self.n, self.dec.mask
        out = dict(n_draws=n, **info)
        base = self._base()
        for key in (*STAT_KEYS, "co", "co_recomputed", "co_best_point"):
            rows = [d[key] for d in self.rows if key in d]
            if not rows:
                continue
            names = sorted({nm for r_ in rows for nm in r_ if nm != "n"})
            o = {}
            for nm in names:
                v = np.array([r_[nm] for r_ in rows if nm in r_], float)
                b0 = base.get(key, {}).get(nm[4:] if nm.startswith("fit_") else nm)
                o[nm] = float(np.std(v, ddof=1)) if len(v) > 1 else float("nan")
                o[f"mean_{nm}"], o[f"lo_{nm}"], o[f"hi_{nm}"] = float(v.mean()), float(v.min()), float(v.max())
                if b0 is not None:
                    o[f"shift_{nm}"] = float(v.mean() - b0)
                    o[f"rms_about_base_{nm}"] = float(np.sqrt(np.mean((v - b0) ** 2)))
            if key == "co_recomputed":
                o["n_accepted"] = [r_["n"] for r_ in rows]
            for w in ("f", "0"):
                for kind in ("apex", "fit"):
                    k = (key, kind, w)
                    if k in self.sums and n > 1:
                        var = np.maximum(self.sq[k] / n - (self.sums[k] / n) ** 2, 0.0) * n / (n - 1)
                        sd = np.sqrt(var)
                        o[f"pixel_sd_{kind}_{w}_median"] = float(np.median(sd[m]))
                        if kind == "apex" and w == "f":
                            o["pixel_sd_f"] = sd.astype(np.float32)
            out[key] = o
        P = [d["params"] for d in self.rows]
        g = np.array([p["tail_g"] for p in P])
        par = dict(tail_c6=[p["tail_c6"] for p in P], tail_g=g.tolist(), b=[p["b"] for p in P], plain_k=[p["plain_k"] for p in P],
                   plain_r=[p["plain_r"] for p in P],
                   g_on_lower_bound=int(np.sum(g <= st.TAIL_LO[1] + BOUND_TOL[6])), g_on_upper_bound=int(np.sum(g >= st.TAIL_HI[1] - BOUND_TOL[6])))
        for nm in ("tail_c6", "tail_g", "b", "plain_k", "plain_r"):
            v = np.array(par[nm], float)
            par[f"{nm}_mean"], par[f"{nm}_sd"] = float(v.mean()), (float(np.std(v, ddof=1)) if len(v) > 1 else float("nan"))
        if P and P[0]["co_set"] is not None:
            par["co_set_changed"] = int(sum(bool(p["co_set_changed"]) for p in P))
            par["co_sets"] = [p["co_set"] for p in P]
        out["params"] = par
        return out


def statistical_errors(inp, dec, n_draws=8, seed=20261217, log=None, co="all"):
    """(a) Statistical error by refits on resampled inputs (resample(), refit()); see Draws for what is returned. Medians and
    deepest values over dec's mask both in full (the molecule-specific energy and force minimum resampled too) and for the
    fit alone ('fit_': energy held, comparable with subgrid_spread). (iii): over dec's accepted set (fixed), and with all 12
    grid points refitted and the accepted set recomputed in every draw ('co_recomputed'; params.co_set_changed counts the
    draws whose set differs). Report the sd WITH its shift: on an acquisition the draws are not centred on the estimate."""
    t0 = time.time()
    rng = np.random.default_rng(int(seed))
    acc = Draws(dec)
    for i in range(int(n_draws)):
        r = refit(dec, resample(inp, rng), co=co)
        row = acc.add(r)
        _log(log, f"      draw {i + 1}/{n_draws}: tail C6 {r['tail_p'][5] / 1e3:.1f} g {r['tail_p'][6]:.2f}; (b) {r['b']:.0f}; "
                  f"(iv) median {row['point_apex']['median_f']:.1f}"
                  + (f"; (iii) within {TOL_WIDE:g}: {row['co_recomputed']['n']}" if "co_recomputed" in row else "") + f" ({time.time() - t0:.0f} s)")
        del r
    note = ("bootstrap: " + ("the real file's 'planes' pixel noise (white across the surface) added to the whole lattice; on the real data "
                             "a lower bound (the real noise is laterally correlated and 1.2-1.3x larger above 6 A)" if inp.origin.get("noise") == "planes"
                             else "columns redrawn from their own error bars and rebuilt: noise added to an already noisy estimate, uncalibrated; "
                                  "its draws need not centre on the estimate (see shift_*)"))
    return acc.result(method=inp.origin.get("noise"), seconds=time.time() - t0, co_mode=co, note=note)


def subgrid_spread(inp, dec, offsets=st.SUB_OFFSETS, log=None):
    """(a) from the data: the study's R5e. The plain and tail fits redone on the 16 disjoint every-8th-pixel sub-grids
    (starting at `offsets` in y and x; independent pixel noise, plus aliasing of the structure), each with the study's
    starts (the sphere starts and the base optimum; the tail starts and the base optimum), scored on dec's mask with the
    molecule-specific energy held (fit part only). Returns Draws' result (sd, shift, per-pixel sd; params: C6, g, (b),
    the sphere's K and R per sub-grid) and the (0, 0) sub-grid's chi^2 against the base fits'. Stored volumes only."""
    t0 = time.time()
    ctx = dec._ctx
    fitter, mol, base, sigma, lat = ctx["fitter"], ctx["mol"], ctx["scorer"], ctx["sigma"], ctx["body"].lat
    pm, pt = dec.plain, dec.tail
    shape = dec.mask.shape
    acc = Draws(dec)
    first = None
    for oy in offsets:
        for ox in offsets:
            data, (iy, ix) = inp.fit_data((oy, ox))
            geom = st.Geometry(mol.xyz, inp.x[ix], inp.y[iy])
            ps = st.WindowProblem(geom, fitter.nodes, fitter.op, lat, st.MAIN, data, sigma)
            fp = st.distinct([st.run_fit(ps, np.array(s, float), i) for i, s in enumerate(st.SPHERE_STARTS + (tuple(pm.p),))])[0]
            ft = st.distinct([st.run_fit(ps, s, i) for i, s in enumerate(st.tail_starts(fp.p))] + [st.run_fit(ps, pt.p, 9, linear_init=False)])[0]
            if first is None:
                first = dict(plain_chi2=fp.chi2, tail_chi2=ft.chi2)
            r = {}
            for key, p5, point in (("plain", fp.p[:5], None), ("point_body", ft.p[:5], (ft.p[5], ft.p[6])), ("point_apex", ft.p[:5], None)):
                b0, bf = _maps(base, shape, p5, point)
                r[key] = dict(apex_f=dec.mol_f - bf, apex_0=dec.mol_0 - b0, fit_f=dec.mol_f - bf, fit_0=dec.mol_0 - b0)
            r["molecule"] = dict(apex_f=dec.mol_f, apex_0=dec.mol_0, fit_f=dec.mol_f, fit_0=dec.mol_0)
            r.update(co_points=[], co_mode="none", mask=dec.mask, kmin=dec.kmin, tail_p=ft.p, plain_p=fp.p, b=float(fp.chi2 - ft.chi2))
            acc.add(r)
            del r
    out = acc.result(method="16 disjoint pixel sub-grids (study R5e)", seconds=time.time() - t0, offsets=list(offsets),
                     first_subgrid=dict(first, base_plain_chi2=float(pm.chi2), base_tail_chi2=float(pt.chi2)),
                     note="fit part only (the molecule-specific energy held); independent pixel noise plus aliasing of the structure")
    _log(log, f"   sub-grids: {len(offsets) ** 2} fits pairs in {out['seconds']:.0f} s")
    return out


def co_gap_sensitivity(inp, dec, gap_los=(2.5, 3.0), log=None):
    """(iii) redone with the metal point's lower gap bound raised from 1.5 A (the study's) to each of gap_los (closer to a
    metal-C-O geometry), the upper bound and everything else unchanged. Per bound: the grid (chi^2 above dec's tail fit,
    medians, deepest values, metal C6 and g, bounds) and the counts and ranges within both tolerances. A sensitivity of
    the reproduced definition, not a new band."""
    t0 = time.time()
    ctx = dec._ctx
    fitter, sigma, scorer = ctx["fitter"], ctx["sigma"], ctx["scorer"]
    data, _ = inp.fit_data()
    pm, pt = dec.plain, dec.tail
    shape, m = dec.mask.shape, dec.mask
    out = {}
    for gl in gap_los:
        rows = []
        for c6co in st.CO_GRID[0]:
            for gco in st.CO_GRID[1]:
                f = _co_fit(fitter, data, sigma, pm, pt, c6co, gco, gap_lo=gl)
                c0, cf = _maps(scorer, shape, f.p[:5], point=(f.p[5], f.p[6]))
                rows.append(_co_entry(f, c6co, gco, pt.chi2, ((dec.mol_f - cf).astype(np.float32), (dec.mol_0 - c0).astype(np.float32)), gap_lo=gl))
        o = dict(gap=[gl, st.METAL_GAP[1]])
        for tol, key in (("wide", "accept_wide"), ("narrow", "accept_narrow")):
            acc = [c for c in rows if c[key]]
            o[tol] = dict(tolerance=TOL_WIDE if tol == "wide" else TOL_NARROW, n=len(acc), of=len(rows), points=[_pt(c) for c in acc], **_co_ranges(acc, m))
        o["grid"] = [dict(point=_pt(c), dchi2=c["dchi2"], median_f=float(np.median(c["apex_f"][m])), deepest_f=float(c["apex_f"][m].min()),
                          metal_c6=float(c["fit"].p[5]), metal_g=float(c["fit"].p[6]), metal_bound=c["metal_bound"]) for c in rows]
        o["on_bound"] = sum(1 for c in rows if c["metal_bound"])
        out[f"{gl:g}"] = o
        _log(log, f"   (iii) with the metal gap {gl:g}-{st.METAL_GAP[1]:g} A: {o['wide']['n']} of 12 within {TOL_WIDE:g} ({time.time() - t0:.0f} s)")
        del rows
    out["note"] = ("sensitivity of (iii) to the metal point's lower gap bound (study R5b: 1.5 A); the upper bound 5 A and the CO grid unchanged; "
                   "not a new band")
    return out


def placement_errors(inp, dec, variants, log=None):
    """(e) placement: the plain, tail and accepted CO fits redone at each variant placement (warm from dec's optima, the
    sphere moved with the molecule, as study_apex_tail.tail_shift_scan does), maps with that placement's scorer. Per variant:
    its offset from dec's placement, chi^2 of the tail fit against dec's (the data's verdict on the placement), (b), C6, g,
    and per hypothesis the change of the apex (rms per pixel over dec's mask, median and deepest shifts); per group and over
    all, the largest of each. The plain split is invariant to a pure translation (its free offset absorbs it)."""
    t0 = time.time()
    ctx = dec._ctx
    fitter, sigma = ctx["fitter"], ctx["sigma"]
    data, sub = inp.fit_data()
    vol = _vol(inp, data, sub)
    pm, pt = dec.plain, dec.tail
    shape, m = dec.mask.shape, dec.mask
    acc_co = [c for c in dec.co if c["accept_wide"]]
    bb = dec.hypotheses["co"].extra.get("best")
    rows = []
    for v in variants:
        dx, dy = v["x"] - dec.placement["x"], v["y"] - dec.placement["y"]
        body2, _ = _body(inp, v, sub)
        geom = st.Geometry(body2.atoms, fitter.geom.xs, fitter.geom.ys)
        prob = lambda g=None, c6=None: st.WindowProblem(geom, fitter.nodes, fitter.op, body2.lat, st.MAIN, data, sigma, g, c6)  # noqa: E731
        pr = prob()
        shift = np.array([0.0, 0.0, 0.0, dx, dy])
        fp = st.distinct([st.run_fit(pr, pm.p + shift, 0, linear_init=False), st.run_fit(pr, np.array(st.SPHERE_STARTS[1], float), 1)])[0]
        ft = st.distinct([st.run_fit(pr, np.r_[pt.p[:5] + shift, pt.p[5:]], 0, linear_init=False), st.run_fit(pr, np.r_[fp.p, 0.0, 3.5], 1)])[0]
        sc = st.Scorer(st.RealCase(body2, vol, np.ones(shape, bool), "placement variant"))
        maps = {}
        for key, p5, point in (("plain", fp.p[:5], None), ("point_body", ft.p[:5], (ft.p[5], ft.p[6])), ("point_apex", ft.p[:5], None)):
            b0, bf = _maps(sc, shape, p5, point)
            maps[key] = (dec.mol_f - bf, dec.mol_0 - b0)
        row = dict(name=v.get("name", v.get("source")), group=v.get("group", "-"), dx=float(dx), dy=float(dy), distance=float(math.hypot(dx, dy)),
                   dangle=placement_difference(v, dec.placement)["dangle"], dchi2_tail=float(ft.chi2 - pt.chi2), dchi2_plain=float(fp.chi2 - pm.chi2),
                   b=float(fp.chi2 - ft.chi2), c6=float(ft.p[5]), g=float(ft.p[6]), tail_bounds=bound_flags(ft.p, *st.bounds(7)))
        for key, (af, a0) in maps.items():
            h = dec.hypotheses[key]
            row[key] = _diff(af, a0, h.apex_f, h.apex_0, m, m, m)
        cmaps = []
        for c in acc_co:
            f = st.fit_bounded(prob(c["gco"], c["c6co"]), [np.r_[c["fit"].p[:5] + shift, c["fit"].p[5:]]], *_co_box(c["gco"]), linear=False)
            c0, cf = _maps(sc, shape, f.p[:5], point=(f.p[5], f.p[6]))
            cmaps.append(dict(c6co=c["c6co"], gco=c["gco"], apex_f=dec.mol_f - cf, apex_0=dec.mol_0 - c0, dchi2=float(f.chi2 - ft.chi2)))
        if cmaps:
            new = _co_ranges(cmaps, m)
            old = dec.hypotheses["co"].extra["wide"]
            row["co_range_shift"] = {nm: [new[nm][0] - old[nm][0], new[nm][1] - old[nm][1]] for nm in ("median_f", "deepest_f", "median_0", "deepest_0")}
            row["co_dchi2"] = {_pt(c): c["dchi2"] for c in cmaps}
            b = [c for c in cmaps if bb and abs(c["c6co"] - bb["c6co"]) < 1e-6 and abs(c["gco"] - bb["gco"]) < 1e-9]
            if b:
                row["co"] = _diff(b[0]["apex_f"], b[0]["apex_0"], dec.hypotheses["co"].apex_f, dec.hypotheses["co"].apex_0, m, m, m)
        rows.append(row)
        _log(log, f"      {row['name']:<32s} {row['distance']:.3f} A {row['dangle']:+.2f} deg: tail chi^2 {row['dchi2_tail']:+7.1f}, (b) {row['b']:6.0f}; "
                  f"(iv) median {row['point_apex']['d_median_f']:+.2f}, rms {row['point_apex']['rms_f']:.2f}; (ii) {row['point_body']['d_median_f']:+.2f} "
                  f"({time.time() - t0:.0f} s)")
        del sc, maps, cmaps
    keys = [k for k in ("plain", "point_body", "co", "point_apex") if any(k in r for r in rows)]

    def summ(rs):
        return {k: dict(max_rms_f=max((r[k]["rms_f"] for r in rs if k in r), default=float("nan")),
                        max_abs_d_median_f=max((abs(r[k]["d_median_f"]) for r in rs if k in r), default=float("nan")),
                        max_abs_d_deepest_f=max((abs(r[k]["d_deepest_f"]) for r in rs if k in r), default=float("nan")),
                        max_abs_d_median_0=max((abs(r[k]["d_median_0"]) for r in rs if k in r), default=float("nan"))) for k in keys}

    groups = sorted({r["group"] for r in rows})
    out = dict(rows=rows, by_group={g: summ([r for r in rows if r["group"] == g]) for g in groups}, all=summ(rows),
               max_distance=max((r["distance"] for r in rows), default=0.0), max_dangle=max((abs(r["dangle"]) for r in rows), default=0.0),
               dchi2_tail_range=_range(r["dchi2_tail"] for r in rows), seconds=time.time() - t0,
               note=("the fits redone at locate_molecule's variant placements (template and plane-set variants of the stored current); "
                     "the tail fit's chi^2 against the base placement's says which placements the frequency shift itself prefers"))
    return out


# --- saving ---------------------------------------------------------------------------------------------------------------
def _jsonable(v):
    """Plain JSON values: maps (arrays of 2 or more dimensions) dropped, non-finite numbers as null."""
    if isinstance(v, dict):
        return {str(k): _jsonable(x) for k, x in v.items() if not (isinstance(x, np.ndarray) and x.ndim >= 2)}
    if isinstance(v, (list, tuple)):
        return [_jsonable(x) for x in v]
    if isinstance(v, np.ndarray):
        return _jsonable(v.tolist())
    if isinstance(v, (np.floating, np.integer, np.bool_)):
        return _jsonable(v.item())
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
            e["status"] = dec.co_status
        if key == "point_apex":
            e["freer_bodies"] = FREER_BODIES
        hyps[key] = dict(label=label, assumption=text, **{k: v for k, v in h.stats.items()}, extra=e)
    return _jsonable(dict(name=dec.name, kind=dec.kind, placement={k: v for k, v in dec.placement.items() if not isinstance(v, np.ndarray)},
                          mask_share=float(dec.mask.mean()), force_minimum_offset=dec.offset, diagnostics=dec.diagnostics,
                          substrate={k: v for k, v in dec.substrate.items() if k != "curve_10"}, converged=dec.converged, bounds=dec.bounds,
                          hypotheses=hyps, spread=spread(dec), model_error=MODEL_ERROR_TWINS, seconds=dec.seconds, notes=dec.notes,
                          closest_plane_caveat=CLOSEST_PLANE_CAVEAT, validated_band=False, gate3_met=False, warning=GATE3))


def save(dec, name, errors=None, extra_maps=None, out_dir=OUT_DIR):
    """<out_dir>/<name>.npz (float32 maps: each hypothesis's apex at the force minimum and the closest plane, (iii)'s
    envelopes, the mask, the force-minimum heights, statistical sd maps) and <name>.json (summary() plus the errors given,
    without arrays). out_dir: data/derived/decomposition (the deliverables) or a temporary folder. Returns the two paths."""
    if not _allowed_dir(out_dir, OUT_DIR):
        raise ValueError("decompose.save writes only under data/derived/decomposition/ (or a temporary folder)")
    out_dir = Path(out_dir)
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
    for group in ("statistical", "statistical_subgrid"):
        src = (errors or {}).get(group) or {}
        for k, v in src.items():
            if isinstance(v, dict) and "pixel_sd_f" in v:
                maps[f"{'stat' if group == 'statistical' else 'subgrid'}_sd_f_{k}"] = v["pixel_sd_f"]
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
def figure(full, fast=None, components=None, path=FIGURE_PATH, fast_label=None, spread_note=None):
    """figures/decomposition.png (or a temporary folder): (top) the apex at each pixel's force minimum under each hypothesis;
    (bottom left) the hypotheses at the sites and over the molecule, full volume (filled) against a fast acquisition (open;
    its (iii) tolerance is uncalibrated); (bottom right) the error components per pixel, like with like: `components` is a
    list of (label, {key: meV}, colour) with per-pixel numbers (sd or rms per pixel, median over the mask), drawn as bars
    per hypothesis; the spread between hypotheses (d) and the model error (c) as text, never merged.
    Colours: five categorical colours in a fixed order, one per hypothesis (each also has its own
    row offset and a direct label, as the low-contrast ones need); a blue - gray - red diverging map for the apex maps."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
    from matplotlib.lines import Line2D
    path = Path(path)
    if not ((path.parent.resolve() == FIGURE_PATH.parent.resolve() and path.name.startswith("decomposition")) or str(path.resolve()).startswith(TEMP_ROOT)):
        raise ValueError("decompose.figure writes only figures/decomposition*.png (or a temporary folder)")
    ink, muted, grid_c = "#191919", "#666666", "#dcdcdc"
    keys = ("plain", "point_body", "co", "point_apex", "molecule")
    colors = dict(zip(keys, ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac")))
    short = dict(zip(keys, ("(i)", "(ii)", "(iii)", "(iv)", "(v)")))
    co_ok = full.co_status == "accepted"
    cmap = LinearSegmentedColormap.from_list("blue_gray_red", ["#0e3d7e", "#257de0", "#9dc8f7", "#efefef", "#f6b0b0", "#ec4647", "#8f1d1e"])
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": muted, "axes.labelcolor": ink, "xtick.color": muted, "ytick.color": muted,
                         "axes.titlesize": 9.5, "axes.titleweight": "normal"})
    fig = plt.figure(figsize=(16, 11.8))
    gs = fig.add_gridspec(2, 5, height_ratios=(1.0, 1.15), hspace=0.3, wspace=0.12, left=0.075, right=0.955, top=0.86, bottom=0.185)
    shown = [k for k in keys if not (k == "co" and full.co_status == "not run")]
    lo = min(float(np.nanpercentile(full.hypotheses[k].apex_f[full.mask], 0.5)) for k in shown)
    hi = max(float(np.nanpercentile(full.hypotheses[k].apex_f[full.mask], 99.5)) for k in shown)
    lim = max(abs(lo), abs(hi), 1.0)
    norm = TwoSlopeNorm(vmin=-lim, vcenter=0.0, vmax=lim)
    ext = (full.x[0], full.x[-1], full.y[0], full.y[-1])
    mol = full._ctx.get("mol")
    im = None
    for i, key in enumerate(keys):
        ax = fig.add_subplot(gs[0, i])
        h = full.hypotheses[key]
        ax.set_facecolor("#f7f7f7")
        if key == "co" and full.co_status == "not run":
            ax.text(0.5, 0.5, "CO grid not run", ha="center", va="center", transform=ax.transAxes, color=muted)
            sub = ""
        else:
            im = ax.imshow(np.where(full.mask, h.apex_f, np.nan), origin="lower", extent=ext, cmap=cmap, norm=norm, interpolation="nearest")
            if mol is not None:
                ax.scatter(mol.xyz[:, 0], mol.xyz[:, 1], s=1.2, c=ink, alpha=0.3, linewidths=0)
            s = h.stats
            if key == "co":
                e, b = h.extra["wide"], h.extra["best"]
                if co_ok:
                    sub = (f"map: CO {b['c6co'] / 1e3:g} at g {b['gco']:g} A (best $\\chi^2$; metal "
                           f"{'on its ' + b['metal_bound'] + ' bound' if b['metal_bound'] else 'inside its box'})\n{e['n']} of 12 within $\\chi^2$ 185 of the tail fit:\n"
                           f"median {_rng_txt(e['median_f'])}, deepest {_rng_txt(e['deepest_f'])} meV")
                else:
                    sub = f"REJECTED: no grid fit within $\\chi^2$ 185\n(best CO {b['c6co'] / 1e3:g} at g {b['gco']:g}, +{b['dchi2']:.0f}); aside only"
            else:
                sub = f"median {s['median_f']:+.0f} meV, deepest {s['deepest_f']:+.0f} meV"
        ax.set_title(f"{h.label}\n{sub}", color=ink, fontsize=8.3)
        for sp in ax.spines.values():
            sp.set_color(colors[key])
            sp.set_linewidth(2.0)
        if i == 0:
            ax.set_xticks([0, 10, 20])
            ax.set_yticks([0, 10, 20])
            ax.set_xlabel("x (A)")
            ax.set_ylabel("y (A)")
        else:
            ax.set_xticks([])
            ax.set_yticks([])
    if im is not None:
        cax = fig.add_axes([0.962, 0.585, 0.007, 0.27])
        cb = fig.colorbar(im, cax=cax)
        cb.set_label("apex at the force minimum (meV); blue = attractive", color=ink, fontsize=8)
        cb.outline.set_visible(False)
    fig.text(0.05, 0.968, f"Piece 9: the apex under each labelled assumption ({full.name})", fontsize=13, color=ink, weight="bold")
    fig.text(0.05, 0.942, "(ii) and (iv) are the same fit, labelled two ways; chi$^2$ cannot tell them apart. Over the molecule mask at each pixel's "
             f"force minimum ({full.offset['median_a']:.2f} A above the closest plane at the median pixel). (iv) with freer tip bodies: 1-2 meV deeper (R5c).",
             fontsize=9.3, color=muted)
    fig.text(0.05, 0.921, "No band is validated and Gate 3 is not met: the range between hypotheses is set by assumption, not by the data. "
             "Gray outside the mask.", fontsize=9.3, color=muted)
    # bottom left: the hypotheses at the sites, full volume (filled) and fast acquisition (open)
    ax = fig.add_subplot(gs[1, :3])
    rows = [("median (mask)", "median_f"), ("deepest pixel", "deepest_f")] + [("outer H" if s == "H" else s.replace("_", " "), s) for s in KEY_SITES]
    ypos = np.arange(len(rows))[::-1].astype(float)
    offs = dict(zip(keys, np.linspace(0.28, -0.28, len(keys))))

    def vals(dec, key, item):
        h = dec.hypotheses[key]
        if key == "co":
            if dec.co_status != "accepted":
                return None
            e = h.extra["wide"]
            return e[item] if item in ("median_f", "deepest_f") else e.get("sites_f", {}).get(item)
        return h.stats[item] if item in ("median_f", "deepest_f") else h.stats["sites_f"][item]

    for key in keys:
        for (lab, item), yy in zip(rows, ypos):
            for dec, filled in ((full, True), (fast, False)):
                if dec is None:
                    continue
                v = vals(dec, key, item)
                if v is None:
                    continue
                yv = yy + offs[key] - (0.0 if filled else 0.045)
                if isinstance(v, (list, tuple)):
                    ax.plot(v, [yv, yv], color=colors[key], lw=4 if filled else 1.4, solid_capstyle="round", alpha=1.0 if filled else 0.9,
                            ls="-" if filled else (0, (2, 1.2)))
                    if not filled:
                        ax.plot(v, [yv, yv], ls="none", marker="|", ms=7, color=colors[key])
                else:
                    ax.plot([v], [yv], marker="o", ms=7 if filled else 6.5, color=colors[key], mfc=colors[key] if filled else "white",
                            mec=colors[key] if not filled else "white", mew=1.4 if not filled else 0.8, lw=0)
    ax.axvline(0.0, color="#a0a0a0", lw=0.8, zorder=0)
    for yy in ypos[:-1]:
        ax.axhline(yy - 0.5, color=grid_c, lw=0.5, zorder=0)
    ax.set_yticks(ypos)
    ax.set_yticklabels([r[0] for r in rows], color=ink)
    ax.set_ylim(ypos[-1] - 0.5, ypos[0] + 0.5)
    side = dict(plain="left", point_body="right", co="right", point_apex="left", molecule="left")
    for key in keys:   # direct labels in the first row; each hypothesis keeps its lane in every row
        v = vals(full, key, "median_f")
        if v is None:
            continue
        lo_, hi_ = (min(v), max(v)) if isinstance(v, (list, tuple)) else (v, v)
        right = side[key] == "right"
        ax.text(hi_ + 1.8 if right else lo_ - 1.8, ypos[0] + offs[key], short[key], va="center", ha="left" if right else "right", fontsize=8, color=ink)
    ax.set_xlabel("apex at the force minimum (meV)")
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(axis="y", length=0)
    handles = [Line2D([], [], color=colors[k], marker="o" if k != "co" else None, lw=0 if k != "co" else 4, ms=7, label=full.hypotheses[k].label) for k in keys]
    handles += [Line2D([], [], color=muted, marker="o", lw=0, ms=7, label="full stored volume (filled)")]
    if fast is not None:
        handles += [Line2D([], [], color=muted, marker="o", mfc="white", lw=0, ms=6.5, label=f"{fast_label or fast.name} (open)"),
                    Line2D([], [], color=muted, lw=1.4, ls=(0, (2, 1.2)), label="(iii) on the acquisition: tolerance uncalibrated there")]
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.0, -0.09), fontsize=7.6, frameon=False, ncol=3)
    ax.set_title("Each hypothesis over the molecule and at its sites; (iii) as the range of the CO fits within chi$^2$ 185 of the tail fit",
                 color=ink, loc="left")
    # bottom right: the error components per pixel, kept apart
    ax = fig.add_subplot(gs[1, 3:])
    comp = [k for k in keys if not (k == "co" and not co_ok)]
    xx = np.arange(len(comp), dtype=float)
    series = list(components or [])
    width = 0.86 / max(len(series), 1)
    top = 1.0
    for j, (lab, v, c) in enumerate(series):
        pos = xx + (j - (len(series) - 1) / 2) * width
        vv = [v.get(k, np.nan) if v.get(k) is not None else np.nan for k in comp]
        ax.bar(pos, vv, width * 0.9, color=c, label=lab)
        for xi, vi in zip(pos, vv):
            if np.isfinite(vi):
                ax.text(xi, vi + 0.08, f"{vi:.1f}", ha="center", va="bottom", fontsize=6.2, color=ink, rotation=90)
                top = max(top, vi)
    sp_ = spread(full)
    ax.set_ylim(0, top * 1.32)
    ax.text(0.99, 0.985, f"(d) spread between hypotheses (i)-(iv): {sp_['pixel_width_f_median']:.0f} meV per pixel (median) - off this scale"
            + (f"\n{spread_note}" if spread_note else ""), transform=ax.transAxes, ha="right", va="top", fontsize=8, color=ink)
    ax.text(0.99, 0.90, "(c) model error on the twins (study, tail form): 5-27 meV rms, up to 46 at single pixels", transform=ax.transAxes,
            ha="right", va="top", fontsize=8, color=muted)
    ax.set_xticks(xx)
    ax.set_xticklabels([full.hypotheses[k].label.replace(" = ", "\n= ").replace(" split", "\nsplit").replace("-specific", "-\nspecific")
                        .replace("physical CO", "physical CO\nat the best point") for k in comp], fontsize=7.6)
    ax.set_ylabel("meV per pixel (median over the mask)")
    ax.grid(axis="y", color=grid_c, lw=0.5)
    ax.set_axisbelow(True)
    for s_ in ("top", "right"):
        ax.spines[s_].set_visible(False)
    if series:
        ax.legend(loc="upper left", bbox_to_anchor=(-0.02, -0.15), fontsize=7.0, frameon=False, ncol=1, handlelength=1.2, labelspacing=0.3)
    ax.set_title("Error components at the force minimum, per pixel (never merged into a band)", color=ink, loc="left")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130, facecolor="white")
    plt.close(fig)
    return path


def _rng_txt(v):
    if v is None:
        return "none"
    return f"{v[0]:+.0f} to {v[1]:+.0f}" if abs(v[0] - v[1]) > 0.5 else f"{v[0]:+.0f}"


# --- the real-data pipeline (shared by real_deliverables() and check_decompose.py) -----------------------------------------
def run_surveys(jobs, out_dir=OUT_DIR, log=None):
    """survey_in_child for each job (data_path or None, seed, pitch, dwell), one after another. Returns {survey_name: survey}."""
    out = {}
    for data_path, seed, pitch, dwell in jobs:
        name = survey_name(data_path, pitch, seed)
        out[name] = survey_in_child(data_path, pitch=pitch, pixel_dwell=dwell, seed=seed, out_dir=out_dir)
        _log(log, f"   survey {name}: ({out[name]['x']:.4f}, {out[name]['y']:.4f}) {out[name]['angle_deg']:.3f} deg; pass {out[name]['pass_s']:.2f} s simulated "
                  f"(child peak {out[name]['child_peak_mb']:.0f} MB)")
    return out


def survey_effect(inp, full, survey, log=None):
    """The full volume decomposed at the survey placement against `full` (at the stored-current placement)."""
    dec = decompose(inp, survey, log=log, label=f"{full.name}, survey placement")
    c = compare(dec, full)
    out = dict(compare=c, difference=placement_difference(survey, full.placement), diagnostics=dec.diagnostics, tail_p=dec.tail.p.tolist(),
               tail_bounds=dec.bounds.get("tail"), survey={k: v for k, v in survey.items() if not isinstance(v, np.ndarray)})
    dec.release()
    return out, dec


def decompose_runs(case, full, stored_place, surveys, runs=REAL_RUNS, seeds=None, stored_too=(1,), truth=None, n_draws=0, inspect=None, log=None):
    """The cached lateral-model runs of `case` (for each (label, pitch, duration) in runs and each seed in seeds[label]),
    rebuilt and decomposed at their own current survey's placement (surveys: {seed: survey placement}; the end-to-end
    chain, time = run + survey pass, calibration counted once) and, for the seeds in stored_too, also at the stored-current
    placement (the acquisition-only part of (b)). Per run a record: key, times, the rebuilt and cached scores, 'end_to_end'
    = compare(run at its survey placement, full), 'acquisition_only' and 'survey_vs_stored', truth errors (twins), the
    statistical bootstrap (first run, first seed, if n_draws), and the released decompositions ('dec', 'dec_stored').
    inspect(label, seed, rin, dec, rec) is called while the run's input is alive (the check's independent recomputation)."""
    seeds = seeds or {lab: (1,) for lab, _, _ in runs}
    out = {}
    for lab, pitch, dur in runs:
        out[lab] = {}
        for seed in seeds.get(lab, ()):
            t0 = time.time()
            key = find_run(case, pitch, dur, seed=seed)
            if key is None:
                out[lab][seed] = None
                _log(log, f"   {case}, {lab}, seed {seed}: not cached with its columns; not run here")
                continue
            rin = input_from_run(key)
            ref = Reference.load(reference_path_for(rin.data_path))
            score = ref.score_energy(rin.df, substrate_df=rin.substrate_df)["rms_closest_plane_mev"]
            del ref
            sv = surveys.get(seed)
            place = sv if sv is not None else stored_place
            dec = decompose(rin, place, log=log, label=f"{case}, {lab} run, seed {seed}" + (", survey placement" if sv is not None else ", stored placement"))
            rec = dict(case=case, label=lab, seed=seed, key=key, time_s=rin.notes["time_s"], pitch=pitch, duration=dur,
                       survey_pass_s=float(sv["pass_s"]) if sv is not None else None, survey_calibration_s=float(sv["calibration_s"]) if sv is not None else None,
                       total_s=float(rin.notes["time_s"] + (sv["pass_s"] if sv is not None else 0.0)),
                       placement={k: v for k, v in place.items() if not isinstance(v, np.ndarray)}, rebuilt_score_mev=float(score),
                       recorded_score_mev=float(rin.notes["recorded_energy_rms_mev"]), mask_px=int(dec.mask.sum()),
                       end_to_end=compare(dec, full), summary=summary(dec))
            if seed in (stored_too or ()) and sv is not None:
                dst = decompose(rin, stored_place, log=log, label=f"{case}, {lab} run, seed {seed}, stored placement")
                rec["acquisition_only"] = compare(dst, full)
                rec["survey_vs_stored"] = compare(dec, dst)
                rec["dec_stored"] = dst.release()
            if truth is not None:
                rec["truth"] = truth_errors(dec, truth)
            if n_draws and lab == runs[0][0] and seed == seeds[lab][0]:
                _log(log, f"   (a) bootstrap of the {lab} run, seed {seed}: {n_draws} draws, columns redrawn and rebuilt, all 12 CO points refitted")
                rec["statistical"] = statistical_errors(rin, dec, n_draws=n_draws, log=log)
            if inspect is not None:
                inspect(lab, seed, rin, dec, rec)
            rec["dec"] = dec.release()
            rec["seconds"] = time.time() - t0
            out[lab][seed] = rec
            del rin
            gc.collect()
    return out


def repeated_summary(recs, full):
    """Repeated acquisitions (the same run, different seeds): per hypothesis the values per seed, their mean, sd and range
    (median and deepest at the force minimum and the closest plane; (iii) at the full volume's best grid point), the
    per-pixel sd over the seeds (median over the full volume's mask), the end-to-end rms per seed, and the tail fit per seed."""
    recs = [r for r in recs if r is not None]
    if len(recs) < 2:
        return None
    m = full.mask
    out = dict(seeds=[r["seed"] for r in recs], keys=[r["key"] for r in recs], time_s=[r["time_s"] for r in recs], total_s=[r["total_s"] for r in recs])
    bb = full.hypotheses["co"].extra.get("best")
    for key in (*STAT_KEYS, "co"):
        if key == "co":
            if not bb:
                continue
            cs = [co_point(r["dec"], bb["c6co"], bb["gco"]) for r in recs]
            if any(c is None for c in cs):
                continue
            mf = [(c["apex_f"], c["apex_0"], r["dec"].mask) for c, r in zip(cs, recs)]
        else:
            mf = [(r["dec"].hypotheses[key].apex_f, r["dec"].hypotheses[key].apex_0, r["dec"].mask) for r in recs]
        o = {}
        for nm, fn, i in (("median_f", np.median, 0), ("deepest_f", np.min, 0), ("median_0", np.median, 1), ("deepest_0", np.min, 1)):
            v = np.array([float(fn(t[i][t[2]])) for t in mf])
            o[nm] = v.tolist()
            o[f"{nm}_mean"], o[f"{nm}_sd"], o[f"{nm}_range"] = float(v.mean()), float(np.std(v, ddof=1)), [float(v.min()), float(v.max())]
        stack = np.stack([np.asarray(t[0], float) for t in mf])
        o["pixel_sd_f_median"] = float(np.median(np.std(stack, axis=0, ddof=1)[m]))
        o["end_to_end_rms_f"] = [r["end_to_end"][key]["rms_f"] for r in recs]
        out[key] = o
    out["tail"] = dict(c6=[r["dec"].tail.p[5] for r in recs], g=[r["dec"].tail.p[6] for r in recs], b=[r["dec"].diagnostics["b"] for r in recs],
                       bounds=[r["dec"].bounds.get("tail") for r in recs])
    out["co_status"] = [r["dec"].co_status for r in recs]
    out["co_n_within_185"] = [r["dec"].hypotheses["co"].extra["wide"]["n"] for r in recs]
    out["co_best"] = [_pt(r["dec"].hypotheses["co"].extra["best"]) if r["dec"].hypotheses["co"].extra.get("best") else None for r in recs]
    out["note"] = (f"{len(recs)} seeds of the same run (the benchmark cache's): the direct measure of an acquisition's statistical error; with "
                   f"{len(recs)} values each sd is known only to about +-{100 / math.sqrt(2 * (len(recs) - 1)):.0f}%")
    return out


def _strip(d):
    """A copy without maps (numpy arrays of 2 or more dimensions) and without decompositions."""
    if isinstance(d, dict):
        return {k: _strip(v) for k, v in d.items() if not (isinstance(v, np.ndarray) and v.ndim >= 2) and not isinstance(v, Decomposition)}
    if isinstance(d, (list, tuple)):
        return [_strip(v) for v in d]
    return d


def error_doc(**parts):
    """real.json's 'errors' block: every key of ERROR_KEYS (None where not given), nothing else."""
    unknown = set(parts) - set(ERROR_KEYS)
    if unknown:
        raise ValueError(f"unknown error components {sorted(unknown)}")
    return {k: _strip(parts.get(k)) for k in ERROR_KEYS}


def hypotheses_brief(doc):
    """Per hypothesis from a summary(): the medians and deepest values at the force minimum and the closest plane and the
    sites at the force minimum; (iii) with its status, best point and ranges at both tolerances."""
    out = {}
    for k, h in doc["hypotheses"].items():
        o = {n: h.get(n) for n in ("median_f", "deepest_f", "median_0", "deepest_0")}
        o["sites_f"] = h.get("sites_f")
        if k == "co":
            e = h["extra"]
            o.update(status=e.get("status"), best=e.get("best"),
                     wide={n: e["wide"].get(n) for n in ("n", "of", "median_f", "deepest_f", "median_0", "deepest_0")},
                     narrow={n: e["narrow"].get(n) for n in ("n", "of", "median_f", "deepest_f", "median_0", "deepest_0")},
                     note="(iii)'s tolerances are uncalibrated on an acquisition (its errors are correlated across the surface)")
        out[k] = o
    return out


def acquisition_block(rec):
    """real.json's acquisition_<label> entry for one run record (seed 1): times, the run's own values per hypothesis, and
    (b) end to end and acquisition only."""
    if rec is None:
        return None
    return dict(key=rec["key"], seed=rec["seed"], time_s=rec["time_s"], survey_pass_s=rec["survey_pass_s"], total_s=rec["total_s"],
                hypotheses=hypotheses_brief(rec["summary"]), tail=dict(c6=rec["summary"]["hypotheses"]["point_apex"]["extra"]["c6"],
                                                                       g=rec["summary"]["hypotheses"]["point_apex"]["extra"]["g"],
                                                                       bounds=rec["summary"]["bounds"]["tail"]),
                diagnostics={k: rec["summary"]["diagnostics"][k] for k in ("b", "a", "b_fires", "a_fires")},
                time_note="the run's own simulated time (its calibration included) plus the survey's constant-height pass; the survey's "
                          "calibration is the run's, counted once; the move from the survey's last pixel to the first column is not simulated",
                placement=rec["placement"], end_to_end=rec["end_to_end"], acquisition_only=rec.get("acquisition_only"),
                survey_vs_stored=rec.get("survey_vs_stored"), rebuilt_score_mev=rec["rebuilt_score_mev"], recorded_score_mev=rec["recorded_score_mev"])


def error_components(full, stat, subgrid, runs, repeated, place_comp=None):
    """The bars of the figure's error panel, per pixel (median over the mask) and like with like."""
    def at(d, k, name):
        return None if d is None or k not in d or not isinstance(d[k], dict) else d[k].get(name)
    keys = ("plain", "point_body", "co", "point_apex", "molecule")
    comp = []
    if subgrid:
        comp.append(("(a) full volume: sd over 16 disjoint pixel sub-grids (data; fit part)",
                     {k: at(subgrid, k, "pixel_sd_apex_f_median") for k in keys if k != "molecule"}, "#5c5c5c"))
    if stat:
        comp.append(("(a) full volume: bootstrap sd (planes noise; a lower bound)",
                     {k: at(stat, "co_best_point" if k == "co" else k, "pixel_sd_apex_f_median") for k in keys}, "#a8a8a8"))
    r163 = (repeated or {}).get("163s")
    if r163:
        comp.append((f"(a) 163 s run: sd over {len(r163['seeds'])} seeds (repeated acquisitions)",
                     {k: r163[k]["pixel_sd_f_median"] for k in keys if k in r163}, "#d9b26f"))
    for lab, colour in (("163s", "#257de0"), ("578s", "#0f4a96")):
        rec = (runs or {}).get(lab, {}).get(1)
        if rec is not None:
            sv = f" + {rec['survey_pass_s']:.0f} s survey ({rec['total_s']:.0f} s)" if rec.get("survey_pass_s") else ""
            comp.append((f"(b) {rec['time_s']:.0f} s run{sv} minus full volume, rms",
                         {k: rec["end_to_end"][k]["rms_f"] for k in keys}, colour))
    if place_comp and place_comp.get("all"):
        comp.append((f"(e) placement: largest over {len(place_comp['rows'])} locate variants, rms",
                     {k: v["max_rms_f"] for k, v in place_comp["all"].items()}, "#9b59b6"))
    return comp


def save_real(full, stat, subgrid, place_comp, gap, runs, repeated, survey_eff, model_error=None, out_dir=OUT_DIR, figure_path=FIGURE_PATH):
    """Write the real-data deliverables with ONE schema: <out_dir>/real.{npz,json} (errors: error_doc(), every ERROR_KEYS
    entry), real_fast_163s.{npz,json} (the 163 s run, seed 1, at its survey placement; errors: RUN_ERROR_KEYS) and the
    figure. runs: decompose_runs() output for 'simulator default'; repeated: {label: repeated_summary()}; place_comp:
    placement_errors(); gap: co_gap_sensitivity(); survey_eff: survey_effect()[0]. Returns the paths written."""
    r163 = runs.get("163s", {}).get(1)
    r578 = runs.get("578s", {}).get(1)
    errors = error_doc(statistical=stat, statistical_subgrid=subgrid, acquisition_163s=acquisition_block(r163), acquisition_578s=acquisition_block(r578),
                       repeated_acquisitions=repeated, model_error=model_error or dict(study=MODEL_ERROR_TWINS, twins="see twins.json (check_decompose.py)"),
                       spread=spread(full), placement=place_comp, placement_survey=survey_eff, co_gap_sensitivity=gap)
    def sd_maps(src, prefix):
        return {f"{prefix}_sd_f_{k}": v["pixel_sd_f"] for k, v in (src or {}).items() if isinstance(v, dict) and "pixel_sd_f" in v}

    extra = dict(sd_maps(stat, "stat"), **sd_maps(subgrid, "subgrid"))
    if r163 is not None:
        for key, _, _ in HYPOTHESES:
            extra[f"fast_163s_apex_f_{key}"] = r163["dec"].hypotheses[key].apex_f
    paths = list(save(full, "real", errors=errors, extra_maps=extra, out_dir=out_dir))
    if r163 is not None:
        rerr = dict(acquisition_end_to_end=r163["end_to_end"], acquisition_only=r163.get("acquisition_only"), survey_vs_stored=r163.get("survey_vs_stored"),
                    statistical=r163.get("statistical"), repeated_acquisitions=(repeated or {}).get("163s"))
        rerr = {k: _strip(rerr.get(k)) for k in RUN_ERROR_KEYS}
        rerr["time"] = dict(run_s=r163["time_s"], survey_pass_s=r163["survey_pass_s"], total_s=r163["total_s"])
        paths += list(save(r163["dec"], "real_fast_163s", errors=rerr, extra_maps=sd_maps(r163.get("statistical"), "stat"), out_dir=out_dir))
    comp = error_components(full, stat, subgrid, runs, repeated, place_comp)
    fl = None
    if r163 is not None:
        fl = f"{r163['time_s']:.0f} s run + {r163['survey_pass_s']:.0f} s survey ({r163['total_s']:.0f} s), seed 1"
    paths.append(figure(full, r163["dec"] if r163 is not None else None, comp, path=figure_path, fast_label=fl))
    return paths


def real_deliverables(log=print, n_draws=8, out_dir=OUT_DIR, figure_path=FIGURE_PATH, seeds=REAL_SEEDS):
    """The real data, end to end (the same steps and save_real() as check_decompose.py, without its checks): the current
    surveys first (child processes, while this process is small), the full stored volume at the stored-current placement
    with (a) (bootstrap and sub-grids), (e) placement and the (iii) gap sensitivity, the cached 163 s and 578 s runs of
    every seed at their own survey placement (seed 1 also at the stored placement, and its bootstrap), the survey's effect
    on the full volume; saved with save_real(). Returns a dict of everything. About 20 minutes, peak about 1.5 GB."""
    t0 = time.time()
    surveys = run_surveys([(None, s, SURVEY_PITCH_A, SURVEY_DWELL_S) for s in seeds], out_dir=out_dir, log=log)
    sv = {s: surveys[survey_name(None, SURVEY_PITCH_A, s)] for s in seeds}
    inp = input_from_volume()
    place = placement_from_current(inp.data_path)
    full = decompose(inp, place, log=log, label="real, full stored volume")
    log(report(full))
    stat = statistical_errors(inp, full, n_draws=n_draws, log=log)
    sub = subgrid_spread(inp, full, log=log)
    gap = co_gap_sensitivity(inp, full, log=log)
    variants = placement_variants(inp.data_path)
    pcomp = placement_errors(inp, full, variants["variants"], log=log)
    pcomp["groups_locate"] = variants["groups"]
    eff, _ = survey_effect(inp, full, sv[1], log=log)
    runs = decompose_runs("simulator default", full, place, sv, runs=REAL_RUNS, seeds={lab: seeds for lab, _, _ in REAL_RUNS}, stored_too=(1,),
                          n_draws=n_draws, log=log)
    repeated = {lab: repeated_summary(list(runs[lab].values()), full) for lab in runs}
    paths = save_real(full, stat, sub, pcomp, gap, runs, repeated, eff, out_dir=out_dir, figure_path=figure_path)
    log(f"real deliverables: {time.time() - t0:.0f} s; written {[str(p) for p in paths]}")
    return dict(inp=inp, place=place, full=full, stat=stat, subgrid=sub, gap=gap, placement=pcomp, survey_effect=eff, runs=runs,
                repeated=repeated, surveys=surveys, paths=paths)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--draws", type=int, default=8, help="bootstrap draws for the statistical error")
    ap.add_argument("--out-dir", default=str(OUT_DIR), help="where real.* and the surveys go (data/derived/decomposition, or a temporary folder)")
    ap.add_argument("--figure", default=str(FIGURE_PATH), help="figures/decomposition*.png, or a temporary folder")
    ap.add_argument("--survey", default=None, help=argparse.SUPPRESS)      # child of survey_in_child: '' is the real file
    ap.add_argument("--pitch", type=float, default=SURVEY_PITCH_A, help=argparse.SUPPRESS)
    ap.add_argument("--dwell", type=float, default=SURVEY_DWELL_S, help=argparse.SUPPRESS)
    ap.add_argument("--z", type=float, default=0.0, help=argparse.SUPPRESS)
    ap.add_argument("--seed", type=int, default=SURVEY_SEED, help=argparse.SUPPRESS)
    ap.add_argument("--json", default=None, help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    if a.survey is not None:
        sys.dont_write_bytecode = True
        written = set()

        def audit(event, args):   # every file this child opens for writing, reported to the parent (check_decompose's audit)
            if event == "open" and args and args[0] is not None and not isinstance(args[0], int):
                mode, flags = (args[1] if len(args) > 1 else None), (args[2] if len(args) > 2 else 0)
                if (isinstance(mode, str) and any(c in mode for c in "wax+")) or (isinstance(flags, int) and flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_APPEND)):
                    written.add(os.path.abspath(os.fsdecode(args[0])))

        sys.addaudithook(audit)
        path = Path(a.json)
        if not _allowed_dir(path.parent, OUT_DIR):
            raise ValueError("the survey child writes only under data/derived/decomposition/ (or a temporary folder)")
        sv = current_survey(a.survey or None, pitch=a.pitch, pixel_dwell=a.dwell, z=a.z, seed=a.seed)
        import resource
        sv["child_peak_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
        sv["written_files"] = sorted(written | {str(path.resolve())})
        path.write_text(json.dumps(_jsonable(dict(sv, image=sv["image"].tolist())), indent=1, allow_nan=False))
        return
    real_deliverables(n_draws=a.draws, out_dir=a.out_dir, figure_path=a.figure)


if __name__ == "__main__":
    main()
