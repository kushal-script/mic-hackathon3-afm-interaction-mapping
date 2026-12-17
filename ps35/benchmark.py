"""The benchmark: any policy, the same rules, the same scores.

    python -I ps35/benchmark.py                      # the standard suite on all three cases
    python -I ps35/benchmark.py --suite quick        # a few minutes, coarse grids only
    python -I ps35/benchmark.py --report             # tables and figure from what is already cached
    python -I ps35/benchmark.py --suite robustness --workers 24   # the robustness sweep (module text, end); --report to report only
    python -I ps35/benchmark.py --suite robustness --seeds 1 2 3 --workers 24   # the same with three seeds, averaged in the report

One run is one policy with one set of settings in one case (one world), on a fresh instrument:
approach, self-calibration, acquisition, then scoring against the reference. Every run is
saved as a small file, so a suite can be interrupted and resumed, and a report costs nothing.

Rules, the same for every policy (enforced by instrument.py):
- one approach; the simulator's settings and the stored volume are out of reach;
- time is the simulator's cumulative dwell, with three stage time constants charged for every
  lateral jump. The time with free jumps, the simulator's own rule, is reported next to it.

Scores (reference.py):
- frequency shift at positions the policy did not measure, against the stored volume;
- molecule-specific energy at the closest plane over the molecule, converted by the same map
  as the reference, with the policy's own substrate curve;
- the share of the truth inside the policy's 95% error bars.

Cases: three worlds that differ in noise.
- simulator default: Q 3,000 as TipVoxel ships, sensor noise 22 fm/rtHz (the standard value);
- published Q: Q 10,000, the value in the organizers' papers;
- noisy sensor: Q 3,000 with 62 fm/rtHz, the noisiest sensor in the literature.
The conventional reading carries white thermal noise only in our noise model. A real loop
band-limits that noise and adds detector noise, which raises the read noise with the published
Q and the noisy sensor and lowers it with the quiet sensor and a slow PLL, so the comparison is
not one-sided.

What is compared, and how. Both methods are run on the same lateral grids with a range of
dwell settings. On one grid they differ only in how a column is measured, so "how much faster"
is read off at equal error on the same grid: for each fitted-column run, the time step and
wait needs on that grid to reach the same error, by interpolation along its own runs. Step and
wait is given its best wait (50 ms, check_strategies.py), not its default.
Where the other side has several variants (plain and weighted in "best against best"), each
variant is interpolated along its own runs and the shortest of their times is taken (16 Dec,
fixed). Before, all variants were pooled into one front sorted by time: plain and weighted step
and wait take the same time to 1e-10 s, so the front became a staircase that charged step and
wait more time than its better variant needs (energy, best against best: 3.7 / 5.6 / 2.4 times
in the three cases, 3.1 / 5.0 / 1.8 once fixed). A target that one variant's fastest run already
beats gives only a bound and is left out; with one variant nothing changes.

Each method comes plain and "weighted". Weighted means half of a column's time is allocated in
proportion to height, which is what the energy at the closest plane needs: it is a double
integral, and it weights the noise at each height by the height. The plain fitted column
spends two thirds of its time below 1 A. Both methods get the same option, so three
comparisons are reported: plain against plain, weighted against weighted, best against best.

Robustness (added 16 Dec; plan, section 6). `--suite robustness` runs the same reduced set of
policies as the other cases (fitted columns and step and wait on the 1 A grid, plain and
weighted, four column durations and three reads; the lateral model at 0.5 A, 0.25 s and at
1 A, 0.25 and 0.5 s) in other worlds:
- quiet sensor: Q 3,000 with 5.5 fm/rtHz (22 and 62 are the standard cases above);
- slow and fast PLL: TipVoxel's gains (8 Hz/rad, 300 Hz/(rad s)) halved and doubled. The loop is
  linear and stable at any positive gains; the halved loop needs a longer wait (below);
- published drift and 60x drift: Q 10,000 (the published instrument, so they compare with
  "published Q") with 8.3e-5 and 5e-3 A/s, run with the instrument's drift tracking switched on
  around the unchanged policy (DriftTracking: a reference patch after calibration and checks at
  doubling intervals, all charged to the acquisition time), and once more without it. Direction
  (0, 0.8, -0.6): along +y, the direction in which the serpentine rows advance, and towards the
  sample. The stored volume is the whole world: whatever leaves it cannot be measured, and the
  simulator has no frame offset. Along x every row's edge column leaves it once the displacement
  passes 0.45 A (90 s at 5e-3 A/s); along +y the rows outrun the drift for the run lengths here.
  Upward drift would put the closest plane out of reach for good (the command range is fixed;
  check_drift.py, part 5); downward drift is absorbed by the 20 A of volume above the columns.
  Even so, at 5e-3 A/s the corner columns that a policy measures at the end of a long run fall
  outside the volume on the low-y side and are taken where the simulator allows; each record
  counts the refused commands (`range_backoffs`);
- three generated volumes (twin.py) at the simulator's defaults, each scored against its OWN
  reference, built with Reference.build on that file (never Reference.get, which would replace
  the real reference) and saved under data/derived/twin_refs/; their records also carry the
  energy error against the twin's stored truth (`truth`), next to the reference's own error.
Step and wait's 50 ms wait was found best for TipVoxel's default loop at Q 3,000. The lag it
leaves depends on the loop: measured noise-free over 192 readings of step-and-wait columns, 50 ms
leaves 0.029 Hz rms at the default, 0.120 Hz with the halved gains and 0.052 Hz at Q 10,000;
100 ms leaves 0.016 and 0.025 Hz there, and with the doubled gains 35 ms leaves 0.017 Hz. So in
those cases step and wait is also run at that fair wait (the shortest of 25/35/50/75/100/150 ms
that leaves no more lag than 50 ms does at the default). Equal lag is not the same as best
results: in 4 of those 5 cases step and wait does better at 50 ms. So the comparisons give step
and wait whichever of its two waits serves it better (each wait a variant of its own, as above),
and the figures at the fair wait alone and at 50 ms alone are printed next to them.
`--suite robustness --report` prints one table per case and a summary across cases, and draws
figures/robustness.png.

Added after the first robustness run (16 Dec, reviews):
- seeds: `--seeds 1 2 3` runs every setting of the view with each seed; the report averages each
  setting's scores over the seeds it has (and says how many), never mixes them run by run;
- "lateral drift, uncorrected": the published 30 pm/h, all of it lateral (along +y), untracked.
  The other drift cases are 60% vertical (24 pm/h along +y, 18 pm/h down), and near the surface
  the frequency shift changes about three times faster with height than across the surface;
- what the robustness cases cannot show is printed with them (CASE_CAVEATS): the loop-gain cases
  test step and wait's lag only; drift was tried in one direction; at 60x drift the corner columns
  measured last leave the stored volume, which biases the substrate curve (`frame_limited`); the
  generated volumes carry no pixel noise and differ only in the tip;
- the energy error is also split into its offset (common to every position: the substrate curve)
  and its contrast, and new runs record the substrate curve's part of the offset
  (`energy.substrate_part_mev`) and, in drifting worlds, the miss of every column.

Other systems (17 Dec; check_generality.py). None of this changes a run of the cases above:
- a case for a generated volume may carry `reference`, the options of Reference.build (a dict:
  molecule_fraction, kernel_a, corner_a, substrate_mask as rectangles or a nested list of
  booleans, z_top_molecule, stiffness_n_per_m). It is a world-only key (WORLD_ONLY_KEYS): not
  passed to the Instrument, but part of the case's entry and so of every run key. The reference
  is built with them and saved as twin_refs/<name>_<digest>.npz (twin_reference); a case's
  `stiffness_n_per_m`, for a file without one, is used for its reference too (reference_options).
  This is the supported route: a reference put into _TWIN_REFERENCES by hand is refused by
  run_one, since the run key would not hold it;
- a reference with an empty molecule mask or substrate region, or whose lattice is not the twin
  truth's (a z_top_molecule other than 10 A), is refused before anything is acquired
  (reference_for, Reference.check_masks, check_truth_lattice);
- grid_floor takes each axis's own grid, so a frame need not be square;
- a record carries `damping_fallback` only when the calibration could not trust its lateral
  steps (instrument.DampingFallback, damping_record; a Q that is not finite is written null);
- a reference with its own substrate region has its truth referred to that region
  (twin_truth_energy, kept per volume and region).
"""
import argparse
import hashlib
import json
import multiprocessing
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import strategies  # noqa: E402
from reference import PROJECT_DIR, REFERENCE_PATH, Reference  # noqa: E402
from lateral_model import default_corners  # noqa: E402
from strategies import Lattice, grid_axis, lattice_estimate  # noqa: E402

VERSION = {"StepAndWait": 2, "FittedColumns": 3, "ModelledColumns": 3}  # raise a policy's number to invalidate its cached runs when its code path changes
CACHE_DIR = PROJECT_DIR / "data" / "derived" / "benchmark"
FIGURE_PATH = PROJECT_DIR / "figures" / "gate2_error_vs_time.png"

CASES = {
    "simulator default": dict(),
    "published Q": dict(quality_factor=10_000.0),
    "noisy sensor": dict(deflection_noise_m_per_rthz=62e-15),
}
CASE_NOTES = {"simulator default": "Q 3,000, 22 fm/rtHz", "published Q": "Q 10,000, 22 fm/rtHz", "noisy sensor": "Q 3,000, 62 fm/rtHz"}
STANDARD_CASES = tuple(CASES)   # the cases of the standard and model suites; their report, summary.json and Gate 2 are about these only

# Robustness cases (module text). Added after the three above, whose entries and run keys are unchanged. A data file is given
# relative to the project root and resolved when a run starts, so a run has the same key on every machine. "drift_tracking"
# is how the benchmark runs the policy, not a simulator setting (WORLD_ONLY_KEYS).
DRIFT_TRACKING = dict(first_check_s=4.0, growth=2.0, max_interval_s=256.0)
PUBLISHED_DRIFT = (0.0, 6.67e-5, -5.0e-5)   # 8.3e-5 A/s = 30 pm per hour
SIXTY_TIMES_DRIFT = (0.0, 4.0e-3, -3.0e-3)  # 5.0e-3 A/s
ROBUSTNESS_CASES = {
    "quiet sensor": dict(deflection_noise_m_per_rthz=5.5e-15),
    "slow PLL": dict(pll_kp_hz_per_rad=4.0, pll_ki_hz_per_rad_s=150.0),
    "fast PLL": dict(pll_kp_hz_per_rad=16.0, pll_ki_hz_per_rad_s=600.0),
    "published drift": dict(quality_factor=10_000.0, drift_velocity_a_per_s=PUBLISHED_DRIFT, drift_tracking=dict(DRIFT_TRACKING)),
    "60x drift": dict(quality_factor=10_000.0, drift_velocity_a_per_s=SIXTY_TIMES_DRIFT, drift_tracking=dict(DRIFT_TRACKING)),
    "twin sphere": dict(data_path="data/twins/twin_sphere.h5"),
    "twin pyramid": dict(data_path="data/twins/twin_pyramid.h5"),
    "twin pyramid tail": dict(data_path="data/twins/twin_pyramid_tail.h5"),
    "published drift, uncorrected": dict(quality_factor=10_000.0, drift_velocity_a_per_s=PUBLISHED_DRIFT),
    "60x drift, uncorrected": dict(quality_factor=10_000.0, drift_velocity_a_per_s=SIXTY_TIMES_DRIFT),
    "lateral drift, uncorrected": dict(quality_factor=10_000.0, drift_velocity_a_per_s=(0.0, 8.336e-5, 0.0)),   # added 16 Dec (module text)
}
CASES.update(ROBUSTNESS_CASES)
CASE_NOTES.update({
    "quiet sensor": "Q 3,000, 5.5 fm/rtHz",
    "slow PLL": "Q 3,000, 22 fm/rtHz, PLL gains halved (4 Hz/rad, 150 Hz/(rad s))",
    "fast PLL": "Q 3,000, 22 fm/rtHz, PLL gains doubled (16 Hz/rad, 600 Hz/(rad s))",
    "published drift": "Q 10,000, 22 fm/rtHz, drift 8.3e-5 A/s = 30 pm/h (24 pm/h along +y, 18 pm/h down), tracked and corrected",
    "60x drift": "Q 10,000, 22 fm/rtHz, drift 5e-3 A/s = 60 x 30 pm/h (4e-3 A/s along +y, 3e-3 A/s down), tracked and corrected",
    "twin sphere": "generated volume, sphere tip body; Q 3,000, 22 fm/rtHz",
    "twin pyramid": "generated volume, pyramid tip body with apex dipole; Q 3,000, 22 fm/rtHz",
    "twin pyramid tail": "generated volume, pyramid with the apex's r^-6 tail kept; Q 3,000, 22 fm/rtHz",
    "published drift, uncorrected": "Q 10,000, 22 fm/rtHz, drift 8.3e-5 A/s (24 pm/h along +y, 18 pm/h down), no drift tracking",
    "60x drift, uncorrected": "Q 10,000, 22 fm/rtHz, drift 5e-3 A/s (4e-3 along +y, 3e-3 down), no drift tracking",
    "lateral drift, uncorrected": "Q 10,000, 22 fm/rtHz, drift 8.3e-5 A/s = 30 pm/h, all of it along +y, no drift tracking",
})
# what a case cannot show; printed under its heading in the robustness report (added 16 Dec, reviews)
_ONE_DIRECTION = ("drift tried in one direction only, (0, 0.8, -0.6): x drift takes every row's edge column out of the stored volume and upward "
                  "drift puts the closest plane out of reach, so neither could be run")
CASE_CAVEATS = {
    "quiet sensor": "step and wait reads thermal noise only in our noise model, so its runs equal those of simulator default; only the fitted methods see the sensor",
    "noisy sensor": "step and wait reads thermal noise only in our noise model, so its runs equal those of simulator default; only the fitted methods see the sensor",
    "slow PLL": "the loop gains change step and wait's lag only: fitted columns remove the loop's dynamics (equation 2) and the noise model adds noise "
                "independently of the gains, so this case is no evidence about fitted columns or the lateral model",
    "fast PLL": "the loop gains change step and wait's lag only: fitted columns remove the loop's dynamics (equation 2) and the noise model adds noise "
                "independently of the gains, so this case is no evidence about fitted columns or the lateral model",
    "published drift": _ONE_DIRECTION + "; 60% of the speed is vertical, and near the surface the frequency shift changes about three times faster "
                       "with height than across the surface",
    "60x drift": _ONE_DIRECTION + "; at this speed the corner columns that every policy measures last fall outside the stored volume on the low-y "
                 "side and are taken where the simulator allows (see 'frame-limited')",
    "published drift, uncorrected": _ONE_DIRECTION + "; 'lateral drift, uncorrected' is the same speed with no vertical part",
    "60x drift, uncorrected": "without tracking every method fails at this speed; kept to show what the tracking buys, left out of the ranking counts",
    "lateral drift, uncorrected": "the published speed in the published (lateral) sense; along +y only, the direction the serpentine rows advance",
    "twin sphere": "generated without pixel noise; the three generated volumes share molecule placement, frame and sensor and differ only in the tip",
    "twin pyramid": "generated without pixel noise; the three generated volumes share molecule placement, frame and sensor and differ only in the tip",
    "twin pyramid tail": "generated without pixel noise; the three generated volumes share molecule placement, frame and sensor and differ only in the tip",
}
WORLD_ONLY_KEYS = ("drift_tracking", "reference")   # "reference": Reference.build options of a generated volume (17 Dec)
# the wait that gives step and wait the same residual lag as 50 ms does in TipVoxel's default loop (module text); other cases: BEST_WAIT_S
FAIR_WAIT_S = {"slow PLL": 0.1, "fast PLL": 0.035, "published Q": 0.1, "published drift": 0.1, "60x drift": 0.1}
BEST_WAIT_S = 0.05
TOP_SHARE = 0.5   # the "weighted" variants: half of the time allocated in proportion to height
METRICS = {"frequency shift": ("df", "rms_hz", "Hz"), "energy": ("energy", "rms_closest_plane_mev", "meV")}
FITTED, WAITED = ("fitted columns", "fitted columns, weighted"), ("step and wait", "step and wait, weighted")
MODELLED = ("columns with lateral model",)
COMPARISONS = {"plain against plain": (FITTED[:1], WAITED[:1]), "weighted against weighted": (FITTED[1:], WAITED[1:]),
               "best against best": (FITTED, WAITED)}


def method_label(spec):
    """The name a run goes by in tables and figures."""
    kind, settings = spec
    if kind == "ModelledColumns":
        return MODELLED[0]
    weighted = ", weighted" if settings.get("top_share", 0.0) > 0.0 else ""
    if kind == "FittedColumns":
        return "fitted columns" + weighted
    wait = settings.get("wait_s", 0.1)
    return "step and wait" + weighted + ("" if abs(wait - BEST_WAIT_S) < 1e-12 else f" ({wait * 1e3:g} ms wait)")


def suite(name):
    """The runs of a suite: a list of (case, (policy class, settings))."""
    def fitted(pitch, durations, share):
        return [("FittedColumns", dict(pitch=pitch, duration=d, top_share=share)) for d in durations]

    def waited(pitch, reads, share, wait=BEST_WAIT_S):
        return [("StepAndWait", dict(pitch=pitch, read_s=r, wait_s=wait, top_share=share)) for r in reads]

    def both(maker, *args):
        return maker(*args, 0.0) + maker(*args, TOP_SHARE)

    if name == "quick":
        return [("simulator default", s) for s in both(fitted, 2.0, (0.25, 0.5, 1.0, 2.0)) + both(waited, 2.0, (0.01, 0.03, 0.1))]
    if name == "standard":
        full = (both(fitted, 2.0, (0.25, 0.5, 1.0, 2.0)) + both(fitted, 1.0, (0.25, 0.5, 1.0, 2.0)) + both(fitted, 0.5, (0.25, 0.5, 1.0))
                + both(waited, 2.0, (0.01, 0.03, 0.1)) + both(waited, 1.0, (0.01, 0.03, 0.1)) + both(waited, 0.5, (0.01, 0.03))
                + waited(1.0, (0.03,), 0.0, wait=0.1))                  # the default wait once, to show what it costs
        reduced = both(fitted, 1.0, (0.25, 0.5, 1.0, 2.0)) + both(waited, 1.0, (0.01, 0.03, 0.1))
        return [("simulator default", s) for s in full] + [(case, s) for case in ("published Q", "noisy sensor") for s in reduced]
    if name == "model":   # the lateral-model policy: fine and medium grid, three column durations; the other cases at one setting each
        def modelled(pitch, durations, share=0.25):
            return [("ModelledColumns", dict(pitch=pitch, duration=d, top_share=share)) for d in durations]
        full = modelled(0.5, (0.15, 0.25, 0.5)) + modelled(1.0, (0.25, 0.5, 1.0)) + modelled(0.5, (0.25,), share=0.0) + modelled(0.5, (0.25,), share=0.5)
        reduced = modelled(0.5, (0.25,)) + modelled(1.0, (0.25, 0.5))
        return [("simulator default", s) for s in full] + [(case, s) for case in ("published Q", "noisy sensor") for s in reduced]
    if name == "robustness":   # every robustness case with the reduced set; step and wait also at its fair wait where that is not 50 ms
        jobs = [(case, s) for case in ROBUSTNESS_CASES for s in robustness_specs(case)]
        return jobs + [(case, s) for case in STANDARD_CASES for s in robustness_specs(case) if s not in reduced_specs()]
    raise ValueError(f"unknown suite {name!r}")


def reduced_specs():
    """The reduced set of policies the standard and model suites run in their non-default cases (17 runs)."""
    fitted = [("FittedColumns", dict(pitch=1.0, duration=d, top_share=share)) for share in (0.0, TOP_SHARE) for d in (0.25, 0.5, 1.0, 2.0)]
    waited = [("StepAndWait", dict(pitch=1.0, read_s=r, wait_s=BEST_WAIT_S, top_share=share)) for share in (0.0, TOP_SHARE) for r in (0.01, 0.03, 0.1)]
    modelled = [("ModelledColumns", dict(pitch=p, duration=d, top_share=0.25)) for p, d in ((0.5, 0.25), (1.0, 0.25), (1.0, 0.5))]
    return fitted + waited + modelled


def fair_wait(case):
    return FAIR_WAIT_S.get(case, BEST_WAIT_S)


def robustness_specs(case):
    """What the robustness view holds for a case: the reduced set, and step and wait at the case's fair wait if that is not 50 ms."""
    specs = reduced_specs()
    wait = fair_wait(case)
    if abs(wait - BEST_WAIT_S) > 1e-12:
        specs += [("StepAndWait", dict(pitch=1.0, read_s=r, wait_s=wait, top_share=share)) for share in (0.0, TOP_SHARE) for r in (0.01, 0.03, 0.1)]
    return specs


# --- the worlds of the robustness cases -------------------------------------------------------
def instrument_settings(case):
    """What a case's world passes to Instrument: its entry in CASES without the benchmark's own keys, with a data
    file resolved against the project root. For the three standard cases this is their entry unchanged."""
    settings = {k: v for k, v in CASES[case].items() if k not in WORLD_ONLY_KEYS}
    if "data_path" in settings:
        settings["data_path"] = str(PROJECT_DIR / settings["data_path"])
    if "drift_velocity_a_per_s" in settings:
        settings["drift_velocity_a_per_s"] = tuple(float(v) for v in settings["drift_velocity_a_per_s"])
    return settings


def make_instrument(case, seed=1):
    """A fresh instrument in a case's world (for checks; run_one builds its own the same way)."""
    from instrument import Instrument
    return Instrument(seed=seed, **instrument_settings(case))


def true_q(case):
    """The quality factor of a case's world (scoring side: only to check the self-calibration)."""
    return float(CASES[case].get("quality_factor", 3000.0))


TWIN_REF_DIR = PROJECT_DIR / "data" / "derived" / "twin_refs"
_TWIN_REFERENCES, _TWIN_TRUTH = {}, {}


def reference_options(case):
    """The Reference.build options of a case (its 'reference' entry, with the case's stiffness_n_per_m if the entry lacks one);
    None for the default reference, as every case of CASES has."""
    entry = CASES[case]
    options = dict(entry.get("reference") or {})
    if "stiffness_n_per_m" in entry:
        options.setdefault("stiffness_n_per_m", entry["stiffness_n_per_m"])
    return options or None


def _options_text(options):
    return "" if not options else json.dumps(options, sort_keys=True)


def _reference_key(data_path, options):
    text = _options_text(options)
    return str(data_path) if not text else f"{data_path} {text}"


def twin_reference_path(data_path, options=None, suffix=".npz"):
    """Where twin_reference saves a generated volume's reference (".json": twin_baselines' numbers): twin_refs/<name>.npz, or
    <name>_<digest of the options>.npz with options."""
    text = _options_text(options)
    return TWIN_REF_DIR / (Path(data_path).stem + ("" if not text else "_" + hashlib.sha1(text.encode()).hexdigest()[:12]) + suffix)


def twin_reference(data_path, options=None):
    """The reference of a generated volume (data_path relative to the project root), built with Reference.build's `options`
    (a case's 'reference' entry; none for the twins).

    Reference.build on that file, never Reference.get (which would replace data/derived/reference.npz). Saved as
    data/derived/twin_refs/<name>.npz (<name>_<digest of the options>.npz with options) and reused while it is newer than
    the volume; loaded back from the saved file in every case, so that each process scores against the same numbers (the
    real reference is stored the same way, in float32). Kept in memory per process."""
    key = _reference_key(data_path, options)
    if key not in _TWIN_REFERENCES:
        source = PROJECT_DIR / data_path
        saved = twin_reference_path(data_path, options)
        if saved.resolve() == Path(REFERENCE_PATH).resolve():
            raise RuntimeError("a twin's reference must never be saved over the real one")
        if not (saved.exists() and saved.stat().st_mtime >= source.stat().st_mtime):
            built = Reference.build(source, **(options or {}))
            TWIN_REF_DIR.mkdir(parents=True, exist_ok=True)
            partial = saved.with_name(f"{saved.stem}.partial{os.getpid()}.npz")
            built.save(partial)
            os.replace(partial, saved)   # whole or not at all, even with several processes building at once
            del built
        loaded = Reference.load(saved)
        loaded.benchmark_options = _options_text(options)   # what run_one checks a held reference against (_check_held_reference)
        _TWIN_REFERENCES[key] = loaded
    return _TWIN_REFERENCES[key]


def reference_for(case):
    """The reference a case is scored against: the real one, or the generated volume's own (built with the case's options).
    One with an empty molecule mask or substrate region is refused here (Reference.check_masks), before run_one acquires
    anything (17 Dec)."""
    data_path = CASES[case].get("data_path")
    if data_path is None and "reference" in CASES[case]:
        raise ValueError(f"case {case!r}: reference options are for generated volumes (a 'data_path'); the real volume's reference is "
                         "data/derived/reference.npz")
    ref = reference() if data_path is None else twin_reference(data_path, reference_options(case))
    ref.check_masks()
    return ref


def _check_held_reference(case):
    """Refuse a reference put into _TWIN_REFERENCES by hand: its options would not be in the run key, so a cached run made with
    another reference could be returned for it. Give them in the case's 'reference' entry instead."""
    data_path = CASES[case].get("data_path")
    if data_path is None:
        return
    options = reference_options(case)
    held = _TWIN_REFERENCES.get(_reference_key(data_path, options))
    if held is not None and getattr(held, "benchmark_options", None) != _options_text(options):
        raise ValueError(f"case {case!r}: the reference held for {data_path} was not made by twin_reference with the case's options; "
                         "give Reference.build's options in the case's 'reference' entry, so that its run keys hold them")


def check_truth_lattice(data_path, ref):
    """Refuse, before anything is acquired, a reference whose lattice is not that of the twin's truth (twin.LATTICE_TOP, 10 A):
    read from the truth file's axes only. Nothing to check for a volume without a truth file."""
    from twin import truth_path
    path = truth_path(PROJECT_DIR / data_path)
    if not path.exists():
        return
    with np.load(path, allow_pickle=False) as f:
        x, y, z = f["x"], f["y"], f["z"]
    if (len(x), len(y), len(z)) != (len(ref.x), len(ref.y), len(ref.z)) or not np.allclose(z, ref.z):
        raise ValueError(f"the truth of {data_path} is on {len(z)} heights from {z[0]:g} to {z[-1]:g} A, the reference's lattice on {len(ref.z)} "
                         f"to {ref.z[-1]:g} A (z_top_molecule {ref.meta.get('z_top_molecule')}): build the reference with the default "
                         "z_top_molecule (10 A) to score against the truth")


def _region_digest(mask):
    mask = np.asarray(mask, dtype=bool)
    return hashlib.sha1(np.packbits(mask).tobytes() + str(mask.shape).encode()).hexdigest()


def twin_truth_energy(data_path, options=None):
    """A twin's true molecule-specific energy [y, x, z] (meV) on the reference lattice, in reference.py's convention
    (twin.Truth.molecule_energy: zero energy and force at 10 A, corner mean subtracted). Kept in memory per process,
    per volume and substrate region. A reference with a substrate region of its own (a case's 'reference' with corner_a or
    substrate_mask) gets the truth referred to that region instead (17 Dec); the twins' references never do."""
    ref = twin_reference(data_path, options)
    key = (str(data_path), _region_digest(ref.corner_mask))
    if key not in _TWIN_TRUTH:
        from twin import load_truth
        check_truth_lattice(data_path, ref)
        truth = load_truth(PROJECT_DIR / data_path)
        energy = truth.molecule_energy()
        if energy.shape != ref.energy.shape or not np.allclose(truth.z, ref.z):
            raise ValueError(f"the truth of {data_path} is not on the reference lattice")
        if not default_corners(ref.corner_mask):
            energy = truth.molecule_energy(substrate_mask=ref.corner_mask)
        _TWIN_TRUTH[key] = energy
        del truth
    return _TWIN_TRUTH[key]


def truth_scores(ref, df_hat, substrate_df, truth_energy):
    """Energy error against a twin's stored truth, over the reference's molecule mask, next to the reference's own error."""
    mol = ref.molecule_mask
    error = (ref.molecule_energy(df_hat, substrate_df) - truth_energy)[mol]
    own = (ref.energy - truth_energy)[mol]
    low = ref.z <= 3.0
    rms = lambda v: float(np.sqrt(np.mean(np.square(v))))  # noqa: E731
    return dict(rms_closest_plane_mev=rms(error[:, 0]), rms_below_3a_mev=rms(error[:, low]), offset_mev=float(np.mean(error[:, 0])),
                reference_vs_truth_mev=rms(own[:, 0]), reference_vs_truth_below_3a_mev=rms(own[:, low]))


class DriftTracking:
    """An Instrument with drift tracking switched on around a policy that knows nothing of drift.

    After calibrate(): a drift reference (Instrument.set_drift_reference, about 5 s). Then, between two columns
    (never inside one), a drift check (Instrument.check_drift, about 1.6 s) once `first_check_s` has passed, then
    at intervals growing by `growth` up to `max_interval_s`. The instrument corrects its commands once a drift is
    measured to be significant. Everything is charged to the acquisition time. Anything else is the instrument's.
    With track=False nothing is added: the wrapper only notes, for the scoring side, which calls served which column
    (`asked`: x, y and the range of calls), so that where the tip really was can be compared with where it was asked."""

    def __init__(self, instrument, track=True, first_check_s=4.0, growth=2.0, max_interval_s=256.0):
        self._instrument = instrument
        self.track = bool(track)
        self.first_check_s, self.growth, self.max_interval_s = float(first_check_s), float(growth), float(max_interval_s)
        self.reference, self.checks, self.drift_time_s, self.asked = None, [], 0.0, []
        self._interval, self._next, self._last_xy = self.first_check_s, None, None

    def __getattr__(self, name):
        return getattr(self._instrument, name)

    def calibrate(self, *args, **kwargs):
        calibration = self._instrument.calibrate(*args, **kwargs)
        if self.track:
            t0 = self._instrument.elapsed_s
            self.reference = self._instrument.set_drift_reference()
            self.drift_time_s += self._instrument.elapsed_s - t0
            self._next = self._instrument.elapsed_s + self._interval
        return calibration

    def _between_columns(self, x, y):
        if (x, y) == self._last_xy:   # step and wait reads a column one height at a time
            return
        self._last_xy = (x, y)
        if self._next is None or self._instrument.elapsed_s < self._next or not self.reference.usable:
            return
        t0 = self._instrument.elapsed_s
        self.checks.append(self._instrument.check_drift())
        self.drift_time_s += self._instrument.elapsed_s - t0
        self._interval = min(self._interval * self.growth, self.max_interval_s)
        self._next = self._instrument.elapsed_s + self._interval

    def _note(self, x, y, i0):
        i1 = self._instrument.n_calls
        if self.asked and self.asked[-1][:2] == (float(x), float(y)) and self.asked[-1][3] == i0:
            self.asked[-1] = (float(x), float(y), self.asked[-1][2], i1)   # the next height of the same step-and-wait column
        else:
            self.asked.append((float(x), float(y), i0, i1))

    def column(self, x, y, *args, **kwargs):
        self._between_columns(x, y)
        i0 = self._instrument.n_calls
        result = self._instrument.column(x, y, *args, **kwargs)
        self._note(x, y, i0)
        return result

    def point(self, x, y, *args, **kwargs):
        self._between_columns(x, y)
        i0 = self._instrument.n_calls
        result = self._instrument.point(x, y, *args, **kwargs)
        self._note(x, y, i0)
        return result

    def scan_pass(self, z, points, *args, **kwargs):
        self._between_columns(*map(float, np.atleast_2d(points)[0]))
        return self._instrument.scan_pass(z, points, *args, **kwargs)


def where_columns_were(tracker, instrument):
    """Scoring side: for every column a policy asked for, the largest distance (A) between where the tip really was and where it
    was asked to be, laterally and in height, over the column's calls (the settling hold after the lateral jump left out).
    Truth from the simulator's diagnostics. Laterally the asked position is the policy's; in height, the drift the instrument
    had not corrected for at that moment (true drift displacement minus the correction it applied)."""
    history = instrument._world_sim.get_diagnostic_history()   # index 0 is the approach, call k is history[k]
    actual = np.array([(d.actual_x_a, d.actual_y_a, d.drift_z_a, d.time_s) for d in history])
    switches = getattr(instrument, "_comp_history", [(0.0, np.zeros(3))])   # (time, velocity corrected for from then on)
    which = np.searchsorted(np.array([t for t, _ in switches]), actual[:, 3], side="right") - 1
    uncorrected_z = actual[:, 2] - np.array([v[2] for _, v in switches])[which] * actual[:, 3]
    settle_calls = int(round(instrument.lateral_settle_s / instrument.max_call_s))
    lateral, vertical = [], []
    for x, y, i0, i1 in tracker.asked:
        k = slice(min(i0 + 1 + settle_calls, i1), i1 + 1)
        lateral.append(float(np.max(np.hypot(actual[k, 0] - x, actual[k, 1] - y))))
        vertical.append(float(np.max(np.abs(uncorrected_z[k]))))
    return np.array(lateral), np.array(vertical)


def world_record(case, instrument, tracker):
    """What a robustness record carries beyond the standard fields (nothing for the standard cases)."""
    if case in STANDARD_CASES:
        return {}
    out = dict(range_backoffs=int(instrument.range_backoffs))
    velocity = CASES[case].get("drift_velocity_a_per_s")
    if velocity is not None:
        v_true = np.asarray(velocity, dtype=float)
        drift = dict(tracking=bool(tracker is not None and tracker.track), true_velocity=v_true.tolist(),
                     displacement_at_end_a=(v_true * instrument.elapsed_s).tolist())
        if tracker is not None and tracker.asked:
            lateral, vertical = where_columns_were(tracker, instrument)
            drift.update(n_columns=len(lateral), lateral_miss_a=dict(median=float(np.median(lateral)), p95=float(np.percentile(lateral, 95)), max=float(lateral.max())),
                         vertical_miss_a=dict(median=float(np.median(vertical)), p95=float(np.percentile(vertical, 95)), max=float(vertical.max())),
                         columns_off_by_over_0_1a=int(np.sum(np.maximum(lateral, vertical) > 0.1)),
                         # every column's miss, in the order measured (that of measured_xy); added 16 Dec, so that a column the simulator
                         # could not place can be found again on the scoring side
                         column_lateral_miss_a=[round(float(v), 4) for v in lateral], column_vertical_miss_a=[round(float(v), 4) for v in vertical])
        if tracker is not None and tracker.track:
            v, se = instrument.drift_velocity
            drift.update(reference_usable=bool(tracker.reference.usable), n_checks=len(tracker.checks),
                         n_accepted=int(sum(c.accepted for c in tracker.checks)), n_new_references=int(sum(c.new_reference for c in tracker.checks)),
                         drift_moves_s=float(tracker.drift_time_s), velocity=v.tolist(), velocity_se=se.tolist(),
                         velocity_error=(v - v_true).tolist(), corrected_axes=[bool(a) for a in np.abs(v) > 3.0 * se])
        out["drift"] = drift
    return out


def twin_baselines(data_path, options=None):
    """For a generated volume: its reference against its truth, and the organizers' pipeline on its full volume against
    its reference (the counterpart of organizers_baseline). Computed once, saved as data/derived/twin_refs/<name>.json
    (<name>_<digest>.json with reference options, the pipeline then averaging the reference's own substrate region)."""
    text = _options_text(options)
    saved = twin_reference_path(data_path, options, ".json")
    source = PROJECT_DIR / data_path
    if saved.exists() and saved.stat().st_mtime >= source.stat().st_mtime:
        return json.loads(saved.read_text())
    from reference import load_volume, organizers_pipeline
    t0 = time.time()
    ref = twin_reference(data_path, options)
    truth = twin_truth_energy(data_path, options)
    mol = ref.molecule_mask
    raw = (ref.df_raw - ref.df_raw[ref.corner_mask].mean(axis=0)) @ ref.to_energy.T
    rms = lambda v: float(np.sqrt(np.mean(np.square(v))))  # noqa: E731
    out = dict(data_path=str(data_path), reference_vs_truth_mev=rms((ref.energy - truth)[mol][:, 0]),
               reference_vs_truth_max_mev=float(np.max(np.abs((ref.energy - truth)[mol][:, 0]))),
               reference_vs_truth_unsmoothed_mev=rms((raw - truth)[mol][:, 0]), deepest_reference_mev=float(ref.energy[:, :, 0].min()),
               deepest_truth_mev=float(truth[:, :, 0].min()), molecule_share=float(mol.mean()))
    _, _, z_file, volume, sensor = load_volume(source, (options or {}).get("stiffness_n_per_m"))
    theirs = organizers_pipeline(volume, z_file, sensor) if not text else \
        organizers_pipeline(volume, z_file, sensor, substrate_mask=None if default_corners(ref.corner_mask) else ref.corner_mask)
    del volume
    out["organizers_baseline_mev"] = rms((theirs.energy[:, :, 0] - ref.energy[:, :, 0])[mol])
    out["organizers_vs_truth_mev"] = rms((theirs.energy[:, :, 0] - truth[:, :, 0])[mol])
    out["compute_s"] = time.time() - t0
    TWIN_REF_DIR.mkdir(parents=True, exist_ok=True)
    saved.write_text(json.dumps(out, indent=1))
    return out


def prepare_references(jobs):
    """Build (once, in this process) the reference of every generated volume the jobs use, before the workers start,
    so that they load it instead of each building it."""
    wanted = {(CASES[job[0]]["data_path"], _options_text(reference_options(job[0]))): reference_options(job[0])
              for job in jobs if "data_path" in CASES[job[0]]}
    for (data_path, _), options in sorted(wanted.items()):
        t0 = time.time()
        twin_reference(data_path, options)
        info = twin_baselines(data_path, options)
        print(f"reference of {data_path}: ready in {time.time() - t0:.0f} s; against its truth {info['reference_vs_truth_mev']:.3f} meV rms over "
              f"the molecule at the closest plane; the organizers' pipeline on it {info['organizers_baseline_mev']:.1f} meV", flush=True)


# --- one run ----------------------------------------------------------------------------------
_REFERENCE = None


def reference():
    global _REFERENCE
    if _REFERENCE is None:
        _REFERENCE = Reference.get()
    return _REFERENCE


def make_policy(spec):
    return getattr(strategies, spec[0])(**spec[1])


def substrate_part_mev(ref, substrate_df):
    """The part of the energy offset at the closest plane (score_energy's offset_mev) that comes from the policy's substrate
    curve: what using it instead of the reference's own changes every molecule-specific energy by. The rest is the
    frequency-shift estimate's own mean error over the molecule."""
    return float(-((np.asarray(substrate_df, dtype=float) - ref.substrate_df) @ ref.to_energy.T)[0])


def damping_record(calibration):
    """`damping_fallback` (instrument.DampingFallback as a dict) when the calibration's damping did not come from its lateral
    steps; otherwise nothing, so the records of every existing case keep exactly their fields."""
    import dataclasses
    fallback = getattr(calibration, "damping_fallback", None)
    if fallback is None:
        return {}
    plain = {k: (None if isinstance(v, float) and not np.isfinite(v) else v) for k, v in dataclasses.asdict(fallback).items()}
    return dict(damping_fallback=plain)   # a Q that is not finite (no damping fitted) is null, so the record stays standard JSON


def run_key(case, spec, seed):
    text = json.dumps([VERSION.get(spec[0], 1), case, CASES[case], spec[0], sorted(spec[1].items()), seed], sort_keys=True)
    return hashlib.sha1(text.encode()).hexdigest()[:16]


def run_one(case, spec, seed=1, cache_dir=CACHE_DIR):
    """Run one policy in one case and score it. Returns a plain dict; cached on disk."""
    _check_held_reference(case)
    path = Path(cache_dir) / f"{run_key(case, spec, seed)}.json"
    if path.exists():
        return json.loads(path.read_text())
    from instrument import Instrument   # imported here: only a run needs the simulator
    ref = reference_for(case)           # the saved real reference for the standard cases, as before
    if "data_path" in CASES[case]:
        check_truth_lattice(CASES[case]["data_path"], ref)
    lattice = Lattice(ref.x, ref.y, ref.z, ref.corner_mask)
    policy = make_policy(spec)
    t0 = time.time()
    tracking = CASES[case].get("drift_tracking")
    with Instrument(seed=seed, **instrument_settings(case)) as instrument:
        # in a drifting world the policy is wrapped: tracking on if the case says so, and either way a note of where each column was asked for
        tracker = DriftTracking(instrument, track=bool(tracking), **(tracking or {})) if "drift_velocity_a_per_s" in CASES[case] else None
        estimate = policy.run(instrument if tracker is None else tracker, lattice)
        calibration = instrument.calibration
        world = world_record(case, instrument, tracker)   # nothing for the standard cases
    energy = ref.score_energy(estimate.df, energy_std=estimate.energy_std, substrate_df=estimate.substrate_df)
    energy["substrate_part_mev"] = substrate_part_mev(ref, estimate.substrate_df)   # added 16 Dec: the substrate curve's share of offset_mev
    record = dict(case=case, policy=spec[0], method=method_label(spec), settings=spec[1], seed=seed, pitch=spec[1]["pitch"], info=estimate.info,
                  time_s=estimate.time_s, free_jump_time_s=estimate.free_jump_time_s, settle_s=estimate.settle_s,
                  n_calls=estimate.n_calls, n_positions=int(len(estimate.measured_xy)), compute_s=time.time() - t0,
                  calibrated_q=calibration.quality_factor, calibrated_tau_s=calibration.tau_z,
                  df=ref.score_frequency_shift(estimate.df, std_hat=estimate.std, measured_xy=estimate.measured_xy),
                  energy=energy)
    record.update(world)
    record.update(damping_record(calibration))   # nothing unless calibrate() could not trust its lateral steps (17 Dec)
    if "data_path" in CASES[case]:
        record["truth"] = truth_scores(ref, estimate.df, estimate.substrate_df, twin_truth_energy(CASES[case]["data_path"], reference_options(case)))
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path.with_suffix(".npz"), **policy.last_columns)
    path.write_text(json.dumps(record, indent=1))
    return record


def rescore(case, spec, seed=1, cache_dir=CACHE_DIR):
    """Score a cached run again from its saved columns with the present estimate code. No simulator.

    For a change to how columns are combined (a policy's `estimate`), not to how they are
    measured: the acquisition, its times and its calibration are taken from the saved run.
    Returns the updated record, or None if the run or its columns are not saved."""
    from types import SimpleNamespace
    path = Path(cache_dir) / f"{run_key(case, spec, seed)}.json"
    columns = path.with_suffix(".npz")
    if not (path.exists() and columns.exists()):
        return None
    record, saved = json.loads(path.read_text()), dict(np.load(columns))
    ref = reference_for(case)
    lattice = Lattice(ref.x, ref.y, ref.z, ref.corner_mask)
    policy = make_policy(spec)
    policy.extra_curves, policy.extra_stds = list(saved["extra_curves"]), list(saved["extra_stds"])
    f0, stiffness, amplitude = saved["sensor"]
    instrument = SimpleNamespace(f0_hz=float(f0), stiffness_n_per_m=float(stiffness), amplitude_pm=float(amplitude))
    t0 = time.time()
    df, std, substrate, energy_std, info = policy.estimate(instrument, saved["xs"], saved["ys"], saved["values"], saved["stds"], lattice, list(saved["corner_curves"]))
    measured = saved["measured_xy"]
    energy = ref.score_energy(df, energy_std=energy_std, substrate_df=substrate)
    energy["substrate_part_mev"] = substrate_part_mev(ref, substrate)   # as run_one writes it (kept since 16 Dec)
    record.update(info=info, rescore_compute_s=time.time() - t0,
                  df=ref.score_frequency_shift(df, std_hat=std, measured_xy=measured), energy=energy)
    if "data_path" in CASES[case]:
        record["truth"] = truth_scores(ref, df, substrate, twin_truth_energy(CASES[case]["data_path"], reference_options(case)))
    path.write_text(json.dumps(record, indent=1))
    return record


def _job(args):
    return run_one(*args)


def run_suite(jobs, seed=1, workers=5, cache_dir=CACHE_DIR, quiet=False, keep_going=False):
    """Run (case, spec) jobs, the longest first, in parallel processes. Returns the records in the order given.
    A job may also be (case, spec, seed) (16 Dec, for several seeds in one pool); otherwise `seed` is used.

    keep_going: a run that fails is reported, written to <cache_dir>/failed/<key>.json with its traceback (never
    loaded as a record; tried again next time) and left as None, and the others go on."""
    jobs = [(j[0], j[1], j[2] if len(j) > 2 else seed) for j in jobs]
    ref = reference()
    lattice = Lattice(ref.x, ref.y, ref.z, ref.corner_mask)
    bounds = dict(x=(float(ref.x[0]), float(ref.x[-1])), y=(float(ref.y[0]), float(ref.y[-1])))
    expected = [make_policy(spec).expected_time_s(bounds, lattice) for _, spec, _ in jobs]
    order = sorted(range(len(jobs)), key=lambda k: -expected[k])
    records, t0 = [None] * len(jobs), time.time()
    todo = [k for k in order if not (Path(cache_dir) / f"{run_key(*jobs[k])}.json").exists()]
    for k in order:
        if k not in todo:
            records[k] = run_one(*jobs[k], cache_dir)
    if not quiet:
        print(f"{len(jobs)} runs: {len(jobs) - len(todo)} cached, {len(todo)} to do "
              f"({sum(expected[k] for k in todo) / 3600:.1f} h of acquisition time to simulate) on {workers} processes", flush=True)
    if todo:
        # one math thread per process: several processes each using every core made runs 15-70 times slower than alone (16 Dec)
        for name in ("VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
            os.environ.setdefault(name, "1")
        # Fresh ("spawn") processes, so that the setting reaches them. A forked process keeps the math library its parent
        # has already loaded, with one thread per core: on Linux (16 Dec) every forked worker had 28 OpenBLAS threads.
        # macOS starts processes this way by default, so runs made there are unaffected.
        context = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=min(workers, len(todo)), mp_context=context) as pool:
            futures = {pool.submit(_job, (*jobs[k], str(cache_dir))): k for k in todo}
            for done, future in enumerate(as_completed(futures), 1):
                k = futures[future]
                try:
                    records[k] = future.result()
                except Exception as error:   # noqa: BLE001 (reported and kept on disk)
                    if not keep_going:
                        raise
                    import traceback
                    failed = Path(cache_dir) / "failed" / f"{run_key(*jobs[k])}.json"
                    failed.parent.mkdir(parents=True, exist_ok=True)
                    failed.write_text(json.dumps(dict(case=jobs[k][0], policy=jobs[k][1][0], settings=jobs[k][1][1], seed=jobs[k][2], error=repr(error),
                                                      traceback="".join(traceback.format_exception(error))), indent=1))
                    print(f"  [{done}/{len(todo)}, {time.time() - t0:5.0f} s] FAILED {jobs[k][0]} {jobs[k][1]}: {error!r} (see {failed})", flush=True)
                    continue
                if not quiet:
                    print(f"  [{done}/{len(todo)}, {time.time() - t0:5.0f} s] {describe(records[k])}", flush=True)
    return records


def load_records(cache_dir=CACHE_DIR):
    """Every cached run made with the present version of the code (a run's file name is its key)."""
    records = []
    for path in sorted(Path(cache_dir).glob("*.json")):
        if path.name == "summary.json" or path.name.startswith("._"):   # "._*": macOS metadata files that a tar copy can carry along
            continue
        r = json.loads(path.read_text())
        if r.get("case") in CASES and run_key(r["case"], (r["policy"], r["settings"]), r["seed"]) == path.stem:
            records.append(r)
    return records


_BASELINE = None


def organizers_baseline():
    """How far the organizers' 2024 pipeline, given the full volume, is from the reference (meV rms at the closest plane, over the molecule)."""
    global _BASELINE
    if _BASELINE is None:
        from reference import load_volume, organizers_pipeline
        ref = reference()
        _, _, z_file, volume, sensor = load_volume()
        theirs = organizers_pipeline(volume, z_file, sensor)
        _BASELINE = float(np.sqrt(np.mean((theirs.energy[:, :, 0] - ref.energy[:, :, 0])[ref.molecule_mask] ** 2)))
    return _BASELINE


def describe(r):
    s = r["settings"]
    knob = f"{s['duration']:g} s columns" if "duration" in s else f"read {s['read_s'] * 1e3:g} ms, wait {s['wait_s'] * 1e3:g} ms"
    return (f"{r['case']:17s} | {r['method']:31s} | {r['pitch']:g} A grid, {knob:26s} | {r['time_s']:7.0f} s | "
            f"{r['df']['rms_hz']:.3f} Hz, bars cover {r['df']['coverage_95']:.0%} | {r['energy']['rms_closest_plane_mev']:5.1f} meV")


# --- reading the results --------------------------------------------------------------------
def value(record, metric):
    group, key, _ = METRICS[metric]
    return record[group][key]


def grid_floor(pitch, ref=None):
    """What exact values on this grid would score: the part of the error that is the grid's, not the measurement's.
    The grid has its own axis along x and along y (17 Dec: before, x's served for both, which fails on a frame that is not square)."""
    ref = reference() if ref is None else ref
    lattice = Lattice(ref.x, ref.y, ref.z, ref.corner_mask)
    ix = [int(np.argmin(np.abs(ref.x - v))) for v in grid_axis(float(ref.x[0]), float(ref.x[-1]), pitch)]
    iy = [int(np.argmin(np.abs(ref.y - v))) for v in grid_axis(float(ref.y[0]), float(ref.y[-1]), pitch)]
    exact = ref.df_raw[np.ix_(iy, ix)]
    df, _ = lattice_estimate(ref.x[ix], ref.y[iy], exact, np.zeros_like(exact), lattice)
    measured = np.array([(a, b) for b in ref.y[iy] for a in ref.x[ix]])
    return {"frequency shift": ref.score_frequency_shift(df, measured_xy=measured)["rms_hz"],
            "energy": ref.score_energy(df)["rms_closest_plane_mev"]}


def _by_time(points):
    """(time, error) points sorted by time; equal times (to 1 microsecond: plain and weighted step and wait take the same time
    to 1e-10 s) are taken lowest error first, so that the worse of two runs made in the same time never enters a front."""
    return sorted(points, key=lambda p: (round(p[0], 6), p[1]))


def curve(records, case, methods, pitch, metric):
    """Best (time, error) points of the given methods on one grid in one case: sorted by time, each better than all faster ones."""
    points = _by_time((r["time_s"], value(r, metric)) for r in records if r["case"] == case and r["method"] in methods and r["pitch"] == pitch)
    best, out = float("inf"), []
    for t, e in points:
        if e < best:
            out.append((t, e))
            best = e
    return out


def time_to_reach(points, target):
    """Time at which a curve reaches `target`, by log-log interpolation between its runs.
    None if the target lies outside what the runs span (no extrapolation)."""
    for (t0, e0), (t1, e1) in zip(points[:-1], points[1:]):
        if min(e0, e1) <= target <= max(e0, e1) and e0 != e1:
            w = (np.log(target) - np.log(e0)) / (np.log(e1) - np.log(e0))
            return float(np.exp(np.log(t0) + w * (np.log(t1) - np.log(t0))))
    return None


def family_time_to_reach(records, case, families, pitch, metric, target):
    """Time the best of several variants ("families", e.g. plain and weighted) needs on one grid to reach `target`: each
    interpolated along its own runs, the shortest time taken. None if no variant's runs span the target, or if one variant's
    fastest run already beats it (that gives only a bound, not a time)."""
    times = []
    for family in families:
        own = curve(records, case, (family,), pitch, metric)
        if not own:
            continue
        if own[0][1] < target:   # its fastest run is already better than the target
            return None
        t = time_to_reach(own, target)
        if t is not None:
            times.append(t)
    return min(times) if times else None


def gains(records, case, metric, ours=FITTED, theirs=WAITED, per_family=True):
    """For every run on our curve: how many times longer theirs takes on the same grid for the same error.

    per_family (16 Dec): each of their methods is interpolated along its own runs and the shortest time taken
    (family_time_to_reach). per_family=False is the earlier reading, one front over all of their runs (now with equal times
    resolved, _by_time), kept for comparison."""
    out = []
    for pitch in sorted({r["pitch"] for r in records if r["case"] == case}, reverse=True):
        their_curve = curve(records, case, theirs, pitch, metric)
        for t_ours, error in curve(records, case, ours, pitch, metric):
            t_theirs = (family_time_to_reach(records, case, theirs, pitch, metric, error) if per_family
                        else time_to_reach(their_curve, error))
            if t_theirs is not None:
                out.append(dict(pitch=pitch, error=error, fitted_s=t_ours, step_and_wait_s=t_theirs, gain=t_theirs / t_ours))
    return out


def summary(records):
    """The benchmark's findings as one plain structure (also written next to the cached runs)."""
    out = dict(version=VERSION, n_runs=len(records), cases={}, floors={}, organizers_baseline_mev=organizers_baseline())
    for pitch in sorted({r["pitch"] for r in records}):
        out["floors"][f"{pitch:g}"] = grid_floor(pitch)
    for case in CASES:
        rows = [r for r in records if r["case"] == case]
        if not rows:
            continue
        entry = dict(note=CASE_NOTES[case], n_runs=len(rows), gains={})
        for metric in METRICS:
            entry["gains"][metric] = {}
            for name, (ours, theirs) in COMPARISONS.items():
                g = gains(records, case, metric, ours, theirs)
                entry["gains"][metric][name] = dict(matches=g, median=float(np.median([m["gain"] for m in g])) if g else None,
                                                    lowest=min((m["gain"] for m in g), default=None),
                                                    highest=max((m["gain"] for m in g), default=None))
        cover = [r["df"]["coverage_95"] for r in rows]
        entry["coverage"] = dict(lowest=min(cover), highest=max(cover), median=float(np.median(cover)))
        entry["settle_share"] = {m: float(np.mean([r["settle_s"] / r["time_s"] for r in rows if r["method"] == m]))
                                 for m in sorted({r["method"] for r in rows})}
        out["cases"][case] = entry
    return out


def print_report(records):
    info = summary(records)
    for case, entry in info["cases"].items():
        print(f"\n=== {case} ({entry['note']}): {entry['n_runs']} runs ===")
        rows = sorted((r for r in records if r["case"] == case), key=lambda r: (r["method"], -r["pitch"], r["time_s"]))
        print("  method                          | grid  | dwell setting              |  time (free jumps) | freq. shift |  vs smoothed | cover |  energy   | columns")
        for r in rows:
            s = r["settings"]
            knob = (f"{s['duration']:g} s per column" + (f", top share {s['top_share']:g}" if r["policy"] == "ModelledColumns" else "")
                    if "duration" in s else f"read {s['read_s'] * 1e3:g} ms, wait {s['wait_s'] * 1e3:g} ms")
            print(f"  {r['method']:31s} | {r['pitch']:3g} A | {knob:26s} | {r['time_s']:7.0f} s ({r['free_jump_time_s']:6.0f}) | {r['df']['rms_hz']:.3f} Hz    | "
                  f"{r['df']['rms_smooth_hz']:.3f} Hz     | {r['df']['coverage_95']:4.0%}  | {r['energy']['rms_closest_plane_mev']:5.1f} meV | {r['n_positions']}")
        for metric, (_, _, unit) in METRICS.items():
            print(f"  equal {metric} error on the same grid: how many times longer step and wait takes")
            for name, g in entry["gains"][metric].items():
                if not g["matches"]:
                    print(f"    {name}: no match within the runs made")
                    continue
                print(f"    {name}: {g['median']:.1f} times (median of {len(g['matches'])}; {g['lowest']:.1f} to {g['highest']:.1f})")
                for m in g["matches"]:
                    print(f"        {m['pitch']:g} A grid, {m['error']:.3g} {unit}: fitted {m['fitted_s']:.0f} s, step and wait {m['step_and_wait_s']:.0f} s -> {m['gain']:.1f} times")
    print("\nwhat exact values on each grid would score (the grid's own error):")
    for pitch, floor in info["floors"].items():
        print(f"  {pitch} A: {floor['frequency shift']:.3f} Hz, {floor['energy']:.1f} meV")
    print(f"the organizers' pipeline on the full volume is {info['organizers_baseline_mev']:.1f} meV from the reference")
    return info


# --- the robustness suite: cost, and what to drop --------------------------------------------
TRACKING_COMPUTE_S = 10.0   # computing added by drift tracking to one run: 4-8 s measured on the Linux machine (16 Dec); see check_benchmark.py part 4
ROBUSTNESS_DROP_ORDER = (   # dropped in this order, whole, while the suite's expected wall time exceeds the budget
    ("the uncorrected run of the 60x drift (it shows only what the correction buys)", lambda case, spec: case == "60x drift, uncorrected"),
    ("the uncorrected run of the published drift", lambda case, spec: case == "published drift, uncorrected"),
    ("step and wait at 50 ms where its fair wait differs (kept only to compare across cases)",
     lambda case, spec: spec[0] == "StepAndWait" and abs(spec[1]["wait_s"] - BEST_WAIT_S) < 1e-12 and abs(fair_wait(case) - BEST_WAIT_S) > 1e-12),
    ("step and wait's 0.1 s reads (its longest runs) in every case", lambda case, spec: spec[0] == "StepAndWait" and spec[1]["read_s"] >= 0.1),
    ("the generated volume with the apex tail", lambda case, spec: case == "twin pyramid tail"),
)


def expected_compute_s(jobs, records):
    """Computing time of each job (s, on the machine the cached runs were made on): the median over cached runs of the same
    policy and settings in any case; for a step-and-wait wait not yet run, the same read and share at any wait; plus
    TRACKING_COMPUTE_S with drift tracking. Every lateral-model and fitted-column setting of the suite has cached runs."""
    exact, loose = {}, {}
    for r in records:
        exact.setdefault(spec_id((r["policy"], r["settings"])), []).append(r["compute_s"])
        if r["policy"] == "StepAndWait":
            loose.setdefault((r["pitch"], r["settings"]["read_s"], r["settings"]["top_share"]), []).append(r["compute_s"])
    out = []
    for case, spec, *_ in jobs:   # (case, spec) or (case, spec, seed)
        values, factor = exact.get(spec_id(spec)), 1.0
        if not values and spec[0] == "StepAndWait":   # a longer wait is one longer call: about 1.46 times the computing at 100 ms (measured, 2 A grid)
            values, factor = loose.get((spec[1]["pitch"], spec[1]["read_s"], spec[1]["top_share"])), (spec[1]["wait_s"] / BEST_WAIT_S) ** 0.5
        if not values:
            raise ValueError(f"no cached run to estimate {spec} from")
        out.append(float(np.median(values)) * factor + (TRACKING_COMPUTE_S if CASES[case].get("drift_tracking") else 0.0))
    return out


def expected_wall_s(jobs, workers, records, scale=1.0):
    """Wall time of run_suite on `workers` processes: jobs taken in its order (longest acquisition first), each by the first free
    process. `scale`: computing speed of that machine relative to the cached runs'."""
    import heapq
    ref = reference()
    lattice = Lattice(ref.x, ref.y, ref.z, ref.corner_mask)
    bounds = dict(x=(float(ref.x[0]), float(ref.x[-1])), y=(float(ref.y[0]), float(ref.y[-1])))
    acquisition = [make_policy(job[1]).expected_time_s(bounds, lattice) for job in jobs]
    compute = expected_compute_s(jobs, records)
    free = [0.0] * max(1, min(workers, len(jobs)))
    for k in sorted(range(len(jobs)), key=lambda k: -acquisition[k]):
        heapq.heappush(free, heapq.heappop(free) + compute[k] * scale)
    return max(free) if jobs else 0.0, sum(compute) * scale, sum(acquisition)


def plan_robustness(jobs, workers, budget_s, records, scale=1.0, cache_dir=CACHE_DIR, seed=1):
    """The robustness jobs still to run, after dropping (ROBUSTNESS_DROP_ORDER) while their expected wall time exceeds the budget.
    Returns (jobs kept, [(what was dropped, number of runs)], expected wall s). A job may carry its own seed: (case, spec, seed)."""
    todo = [j for j in jobs if not (Path(cache_dir) / f"{run_key(j[0], j[1], j[2] if len(j) > 2 else seed)}.json").exists()]
    dropped = []
    wall = expected_wall_s(todo, workers, records, scale)[0]
    for what, rule in ROBUSTNESS_DROP_ORDER:
        if budget_s is None or wall <= budget_s:
            break
        kept = [j for j in todo if not rule(j[0], j[1])]
        if len(kept) < len(todo):
            dropped.append((what, len(todo) - len(kept)))
            todo = kept
            wall = expected_wall_s(todo, workers, records, scale)[0]
    return todo, dropped, wall


# --- the robustness report ---------------------------------------------------------------------
ROBUSTNESS_VIEW = (  # (case, the case it differs from by one setting) in the order of the report
    ("simulator default", None), ("published Q", "simulator default"), ("quiet sensor", "simulator default"), ("noisy sensor", "simulator default"),
    ("slow PLL", "simulator default"), ("fast PLL", "simulator default"),
    ("published drift", "published Q"), ("published drift, uncorrected", "published drift"), ("lateral drift, uncorrected", "published drift, uncorrected"),
    ("60x drift", "published Q"), ("60x drift, uncorrected", "60x drift"),
    ("twin sphere", "simulator default"), ("twin pyramid", "simulator default"), ("twin pyramid tail", "simulator default"))
ROBUSTNESS_SEEDS = (1, 2, 3)   # the seeds the view averages over (those a setting has; the report says how many)
# Step and wait at the standard 50 ms wait, in the cases whose fair wait differs. In the comparisons step and wait is given whichever
# of its two waits serves it better: each wait is a variant of its own (family_time_to_reach), like plain and weighted (16 Dec, reviews).
WAITED_50 = ("step and wait (50 ms wait)", "step and wait, weighted (50 ms wait)")
WAITED_ANY = WAITED + WAITED_50
FAMILIES = {"columns with lateral model": MODELLED, "fitted columns": FITTED, "step and wait": WAITED_ANY}
PAIRS = (("columns with lateral model", "fitted columns"), ("fitted columns", "step and wait"), ("columns with lateral model", "step and wait"))
ROBUSTNESS_COMPARISONS = {"plain against plain": (FITTED[:1], (WAITED[0], WAITED_50[0])), "weighted against weighted": (FITTED[1:], (WAITED[1], WAITED_50[1])),
                          "best against best": (FITTED, WAITED_ANY), "lateral model against best step and wait": (MODELLED, WAITED_ANY)}
ONE_WAIT_COMPARISONS = dict(COMPARISONS, **{"lateral model against best step and wait": (MODELLED, WAITED)})   # step and wait at one wait only
LATERAL_HEADLINE = ("ModelledColumns", dict(pitch=1.0, duration=0.25, top_share=0.25))   # piece 7's 163 s run
HEADLINE_S = 163.0
NEAR_HEADLINE_S = 190.0   # "near 163 s": the fastest settings of every method (146-178 s, drift moves included)
UNTRACKED = tuple(c for c in CASES if "drift_velocity_a_per_s" in CASES[c] and not CASES[c].get("drift_tracking"))   # left out of the counts


def spec_id(spec):
    return (spec[0], tuple(sorted(spec[1].items())))


def view_label(record, wait=None):
    """A run's method in the robustness view. Step and wait is "step and wait" ("..., weighted") at `wait`, by default its
    case's fair wait; at the other wait it is labelled with the wait (WAITED_50). Both enter the comparisons as variants."""
    if record["policy"] != "StepAndWait":
        return record["method"]
    wait = fair_wait(record["case"]) if wait is None else wait
    s = record["settings"]
    weighted = ", weighted" if s.get("top_share", 0.0) > 0.0 else ""
    return "step and wait" + weighted + ("" if abs(s["wait_s"] - wait) < 1e-12 else f" ({s['wait_s'] * 1e3:g} ms wait)")


_MEAN_FIELDS = (("time_s",), ("free_jump_time_s",), ("settle_s",), ("calibrated_q",), ("range_backoffs",),
                ("df", "rms_hz"), ("df", "coverage_95"), ("df", "rms_smooth_hz"),
                ("energy", "rms_closest_plane_mev"), ("energy", "coverage_95"), ("energy", "offset_mev"), ("energy", "rms_contrast_mev"),
                ("energy", "substrate_part_mev"), ("truth", "rms_closest_plane_mev"), ("truth", "offset_mev"),
                ("drift", "drift_moves_s"), ("drift", "n_checks"), ("drift", "n_accepted"), ("drift", "lateral_miss_a", "median"),
                ("drift", "vertical_miss_a", "median"), ("drift", "lateral_miss_a", "p95"), ("drift", "vertical_miss_a", "p95"))
_MAX_FIELDS = (("drift", "lateral_miss_a", "max"), ("drift", "vertical_miss_a", "max"), ("drift", "columns_off_by_over_0_1a"))


def _get(record, path):
    for key in path:
        if not isinstance(record, dict) or key not in record:
            return None
        record = record[key]
    return record


def _put(record, path, v):
    for key in path[:-1]:
        record = record[key]
    record[path[-1]] = v


def merge_seeds(group):
    """One row for one setting run with one or more seeds: the first seed's record with its scores replaced by their mean over
    the seeds that have them (largest misses: the largest), `seeds` listing the seeds and `per_seed` each seed's own numbers."""
    import copy
    group = sorted(group, key=lambda r: r["seed"])
    row = copy.deepcopy(group[0])
    row.get("drift", {}).pop("column_lateral_miss_a", None)
    row.get("drift", {}).pop("column_vertical_miss_a", None)
    row["seeds"] = [r["seed"] for r in group]
    row["per_seed"] = {str(r["seed"]): dict(time_s=r["time_s"], frequency_shift=r["df"]["rms_hz"], energy=r["energy"]["rms_closest_plane_mev"],
                                            offset=r["energy"].get("offset_mev"), truth=_get(r, ("truth", "rms_closest_plane_mev"))) for r in group}
    if len(group) > 1:
        for path, combine in [(p, np.mean) for p in _MEAN_FIELDS] + [(p, np.max) for p in _MAX_FIELDS]:
            values = [v for v in (_get(r, path) for r in group) if v is not None]
            if values and _get(row, path[:-1] if len(path) > 1 else ()) is not None:
                _put(row, path, float(combine(values)))
        if "drift" in row:
            for key in ("velocity_error", "displacement_at_end_a"):
                values = [r["drift"][key] for r in group if key in r.get("drift", {})]
                if values:
                    stack = np.array(values)
                    row["drift"][key] = (stack[np.argmax(np.abs(stack), axis=0), np.arange(stack.shape[1])] if key == "velocity_error"
                                         else stack.mean(axis=0)).tolist()
    return row


def robustness_rows(records, case, wait=None, seeds=ROBUSTNESS_SEEDS):
    """The settings of the robustness view in one case, one row each (merge_seeds over the given seeds), relabelled by view_label."""
    want = {spec_id(s) for s in robustness_specs(case)}
    groups = {}
    for r in records:
        sid = spec_id((r["policy"], r["settings"]))
        if r["case"] == case and r.get("seed", 1) in seeds and sid in want:
            groups.setdefault(sid, []).append(r)
    return [dict(merge_seeds(g), method=view_label(g[0], wait)) for g in groups.values()]


def front(rows, methods, metric):
    """Best (time, error) points of the given methods over every grid: sorted by time, each better than all faster ones."""
    best, out = float("inf"), []
    for t, e in _by_time((r["time_s"], value(r, metric)) for r in rows if r["method"] in methods):
        if e < best:
            out.append((t, e))
            best = e
    return out


def error_at(points, t):
    """Error of a front at time t, by log-log interpolation between its runs; None outside its span."""
    for (t0, e0), (t1, e1) in zip(points[:-1], points[1:]):
        if t0 <= t <= t1:
            if t1 == t0:
                return float(min(e0, e1))
            w = (np.log(t) - np.log(t0)) / (np.log(t1) - np.log(t0))
            return float(np.exp(np.log(e0) + w * (np.log(e1) - np.log(e0))))
    return None


def family_error_at(rows, families, metric, t):
    """Error the best of several variants reaches at time t: each interpolated along its own runs (over every grid), and no
    worse than the best error any of their runs reached in t or less (16 Dec; one pooled front made a staircase of the
    variants). None if no variant's runs span t: past the end of the runs only a bound is known."""
    interpolated = [e for e in (error_at(front(rows, (f,), metric), t) for f in families) if e is not None]
    if not interpolated:
        return None
    return min(interpolated + [value(r, metric) for r in rows if r["method"] in families and r["time_s"] <= t])


def _short(r, metric):
    s = r["settings"]
    knob = f"{s['duration']:g} s" if "duration" in s else f"read {s['read_s'] * 1e3:g} ms"
    unit = METRICS[metric][2]
    return f"{r['method']} {r['pitch']:g} A {knob} ({r['time_s']:.0f} s, {value(r, metric):.3g} {unit})"


def pair_verdict(rows, case, metric, ours, theirs):
    """Is method family `ours` ahead of `theirs` in one case? Ahead: none of our runs is beaten in both time and error by one
    of theirs, none of the equal-error matches on the same grid is slower, and at least one of their runs is beaten by one of
    ours or one match exists. Behind: the same with the roles swapped. Mixed: neither. Step and wait counts with both of its
    waits where it has two."""
    a = [r for r in rows if r["method"] in FAMILIES[ours]]
    b = [r for r in rows if r["method"] in FAMILIES[theirs]]
    if not a or not b:
        return dict(verdict="not run", ours=ours, theirs=theirs)

    def beaten_by(r, others):
        return [o for o in others if o["time_s"] <= r["time_s"] and value(o, metric) <= value(r, metric)
                and (o["time_s"] < r["time_s"] or value(o, metric) < value(r, metric))]

    ours_beaten = [(r, beaten_by(r, b)[0]) for r in a if beaten_by(r, b)]
    theirs_beaten = [(r, beaten_by(r, a)[0]) for r in b if beaten_by(r, a)]
    matches = gains(rows, case, metric, FAMILIES[ours], FAMILIES[theirs])
    equal_time = []
    for r in a:
        theirs_error = family_error_at(rows, FAMILIES[theirs], metric, r["time_s"])
        if theirs_error is not None:
            equal_time.append(dict(time_s=r["time_s"], ours=value(r, metric), theirs=theirs_error, ratio=theirs_error / value(r, metric), run=_short(r, metric)))
    ahead = not ours_beaten and all(m["gain"] >= 1.0 for m in matches) and bool(theirs_beaten or matches)
    behind = not theirs_beaten and all(m["gain"] <= 1.0 for m in matches) and bool(ours_beaten or matches)
    lowest = min(equal_time, key=lambda m: m["ratio"]) if equal_time else None
    return dict(verdict="ahead" if ahead else "behind" if behind else "mixed", ours=ours, theirs=theirs, n_ours=len(a), n_theirs=len(b),
                theirs_beaten=len(theirs_beaten), ours_beaten=[f"{_short(r, metric)} by {_short(o, metric)}" for r, o in ours_beaten],
                equal_error_gain=dict(median=float(np.median([m["gain"] for m in matches])) if matches else None,
                                      lowest=min((m["gain"] for m in matches), default=None), n=len(matches)),
                equal_time_ratio=dict(median=float(np.median([m["ratio"] for m in equal_time])) if equal_time else None,
                                      lowest=lowest["ratio"] if lowest else None, lowest_at=lowest["run"] if lowest else None, n=len(equal_time),
                                      below_one=[m["run"] for m in equal_time if m["ratio"] < 1.0]))


def _baseline_mev():
    """The organizers' pipeline on the real volume against the reference: from summary.json if the standard report wrote it."""
    try:
        return float(json.loads((CACHE_DIR / "summary.json").read_text())["organizers_baseline_mev"])
    except (OSError, KeyError, ValueError):
        return organizers_baseline()


def _twin_info(case):
    path = CASES[case].get("data_path")
    saved = twin_reference_path(path, reference_options(case), ".json") if path else None
    return json.loads(saved.read_text()) if saved is not None and saved.exists() else None


def _gain_stats(g, with_matches=True):
    out = dict(median=float(np.median([m["gain"] for m in g])) if g else None, n=len(g),
               lowest=min((m["gain"] for m in g), default=None), highest=max((m["gain"] for m in g), default=None))
    if with_matches:
        out["matches"] = g
    return out


def frame_limited(rows):
    """Tracked drift only: the fitted-column and step-and-wait runs that took columns more than 0.1 A from where they were asked.
    At 60x drift these are the corner columns measured last on the low-y side, whose corrected commands leave the stored volume:
    the simulator's frame, not the tracking. They enter the substrate curve, so the energy comparison of such a case is
    'frame-limited' and is left out of the ranges across cases (the frequency shift does not use them)."""
    hit = [r for r in rows if r["policy"] != "ModelledColumns" and _get(r, ("drift", "tracking")) and (_get(r, ("drift", "columns_off_by_over_0_1a")) or 0) > 0]
    if not hit:
        return None
    return dict(n_runs=len(hit), of=sum(1 for r in rows if r["policy"] != "ModelledColumns"),
                columns_most=int(max(r["drift"]["columns_off_by_over_0_1a"] for r in hit)),
                worst_miss_a=float(max(r["drift"]["lateral_miss_a"]["max"] for r in hit)))


def _best_at_longest(rows):
    """The best (lowest energy error) of a family's variants at its longest setting: every run within 2% of its longest run's time
    (plain and weighted variants of one setting differ by up to a second)."""
    if not rows:
        return None
    longest = max(r["time_s"] for r in rows)
    return min((r for r in rows if r["time_s"] >= 0.98 * longest), key=lambda r: value(r, "energy"))


def _best_near(rows, metric, limit_s):
    inside = [r for r in rows if r["time_s"] <= limit_s]
    return min(inside, key=lambda r: value(r, metric)) if inside else None


def _row_brief(r, metric="energy"):
    if r is None:
        return None
    s = r["settings"]
    return dict(method=r["method"], pitch=r["pitch"], setting=(f"{s['duration']:g} s" if "duration" in s else f"read {s['read_s'] * 1e3:g} ms, wait {s['wait_s'] * 1e3:g} ms"),
                time_s=r["time_s"], energy_mev=r["energy"]["rms_closest_plane_mev"], frequency_shift_hz=r["df"]["rms_hz"],
                energy_coverage=r["energy"].get("coverage_95"), frequency_shift_coverage=r["df"]["coverage_95"],
                energy_offset_mev=r["energy"].get("offset_mev"), energy_contrast_mev=r["energy"].get("rms_contrast_mev"),
                substrate_part_mev=r["energy"].get("substrate_part_mev"), truth_mev=_get(r, ("truth", "rms_closest_plane_mev")),
                seeds=r.get("seeds", [r.get("seed")]), per_seed_energy_mev=[v["energy"] for v in r.get("per_seed", {}).values()])


def robustness_summary(records, seeds=ROBUSTNESS_SEEDS):
    """The robustness view as one plain structure (written as robustness_summary.json next to the cached runs)."""
    baseline = _baseline_mev()
    out = dict(organizers_baseline_mev=baseline, headline_spec=LATERAL_HEADLINE[1], seeds=list(seeds), cases={}, ranking={}, across={})
    for case, compared_with in ROBUSTNESS_VIEW:
        rows = robustness_rows(records, case, seeds=seeds)
        specs = robustness_specs(case)
        entry = dict(note=CASE_NOTES[case], caveat=CASE_CAVEATS.get(case), compared_with=compared_with, n_runs=len(rows), n_expected=len(specs),
                     n_records=sum(len(r["seeds"]) for r in rows), seeds=sorted({s for r in rows for s in r["seeds"]}),
                     seeds_complete=len(rows) == len(specs) and all(set(seeds) <= set(r["seeds"]) for r in rows),
                     fair_wait_s=fair_wait(case), untracked=case in UNTRACKED, twin=_twin_info(case))
        out["cases"][case] = entry
        if not rows:
            continue
        entry["gains"] = {metric: {name: _gain_stats(gains(rows, case, metric, ours, theirs)) for name, (ours, theirs) in ROBUSTNESS_COMPARISONS.items()}
                          for metric in METRICS}
        if abs(fair_wait(case) - BEST_WAIT_S) > 1e-12:   # secondary: step and wait at one wait only, the fair one and the standard 50 ms
            rows50 = robustness_rows(records, case, wait=BEST_WAIT_S, seeds=seeds)
            for name, at in (("gains_fair_wait_only", rows), ("gains_at_50ms", rows50)):
                entry[name] = {metric: {n: _gain_stats(gains(at, case, metric, ours, theirs), with_matches=False) for n, (ours, theirs) in ONE_WAIT_COMPARISONS.items()}
                               for metric in METRICS}
        cover = [r["df"]["coverage_95"] for r in rows]
        energy_cover = [r["energy"]["coverage_95"] for r in rows if "coverage_95" in r["energy"]]
        entry["coverage"] = dict(frequency_shift=dict(median=float(np.median(cover)), lowest=min(cover), highest=max(cover)),
                                 energy=dict(median=float(np.median(energy_cover)), lowest=min(energy_cover), highest=max(energy_cover)) if energy_cover else None)
        head = [r for r in rows if spec_id((r["policy"], r["settings"])) == spec_id(LATERAL_HEADLINE)]
        if head:
            h = head[0]
            entry["lateral_headline"] = dict(time_s=h["time_s"], energy_mev=h["energy"]["rms_closest_plane_mev"], frequency_shift_hz=h["df"]["rms_hz"],
                                             energy_coverage=h["energy"].get("coverage_95"), truth_mev=_get(h, ("truth", "rms_closest_plane_mev")),
                                             offset_mev=h["energy"].get("offset_mev"), contrast_mev=h["energy"].get("rms_contrast_mev"),
                                             substrate_part_mev=h["energy"].get("substrate_part_mev"), seeds=h["seeds"],
                                             per_seed_energy_mev=[v["energy"] for v in h["per_seed"].values()],
                                             below_real_baseline=bool(h["energy"]["rms_closest_plane_mev"] < baseline),
                                             below_own_baseline=bool(h["energy"]["rms_closest_plane_mev"] < entry["twin"]["organizers_baseline_mev"]) if entry["twin"] else None)
        # the best run of any method near 163 s and overall, and each method at its longest setting (THE answers asked for)
        entry["best_near_headline"] = _row_brief(_best_near(rows, "energy", NEAR_HEADLINE_S))
        entry["best_overall"] = _row_brief(_best_near(rows, "energy", float("inf")))
        entry["longest"] = {family: _row_brief(_best_at_longest([r for r in rows if r["method"] in members])) for family, members in FAMILIES.items()}
        modelled = [r for r in rows if r["method"] in MODELLED and r["energy"].get("offset_mev") is not None]
        if modelled:
            entry["lateral_offsets"] = dict(offset_mev=[r["energy"]["offset_mev"] for r in modelled], contrast_mev=[r["energy"].get("rms_contrast_mev") for r in modelled],
                                            substrate_part_mev=[r["energy"].get("substrate_part_mev") for r in modelled])
        entry["pairs"] = {metric: [pair_verdict(rows, case, metric, ours, theirs) for ours, theirs in PAIRS] for metric in METRICS}
        entry["frame_limited"] = frame_limited(rows)
        if any("drift" in r for r in rows):
            entry["drift"] = [dict(method=r["method"], pitch=r["pitch"], settings=r["settings"], time_s=r["time_s"], seeds=r["seeds"], **r["drift"],
                                   range_backoffs=r.get("range_backoffs")) for r in rows]
        if any("truth" in r for r in rows):
            entry["reference_vs_truth_mev"] = next(r["truth"]["reference_vs_truth_mev"] for r in rows if "truth" in r)
    valid = [c for c, e in out["cases"].items() if "pairs" in e and not e["untracked"]]
    for metric in METRICS:
        for ours, theirs in PAIRS:
            verdicts = {case: next(p for p in e["pairs"][metric] if p["ours"] == ours and p["theirs"] == theirs)["verdict"]
                        for case, e in out["cases"].items() if "pairs" in e}
            out["ranking"][f"{ours} over {theirs}, {metric}"] = dict(
                holds=[c for c in valid if verdicts[c] == "ahead"], breaks=[c for c in valid if verdicts[c] in ("behind", "mixed")],
                not_run=[c for c in valid if verdicts[c] == "not run"], untracked={c: v for c, v in verdicts.items() if c in UNTRACKED})
    # across the cases that are run with tracking or have no drift ("valid"); frame-limited energy comparisons left out of the ranges
    across = out["across"]
    across["valid_cases"] = valid
    for name in ("best against best", "lateral model against best step and wait"):
        for metric in METRICS:
            values = {c: out["cases"][c]["gains"][metric][name]["median"] for c in valid}
            left_out = [c for c in valid if metric == "energy" and out["cases"][c]["frame_limited"]]
            kept = {c: v for c, v in values.items() if v is not None and c not in left_out}
            across[f"{name}, {metric}"] = dict(lowest=min(kept.values()) if kept else None, highest=max(kept.values()) if kept else None,
                                               median=float(np.median(list(kept.values()))) if kept else None, by_case=values,
                                               no_match=[c for c, v in values.items() if v is None], frame_limited_left_out={c: values[c] for c in left_out})
    real = [c for c in valid if not out["cases"][c]["twin"] and "lateral_headline" in out["cases"][c]]
    twins = [c for c in valid if out["cases"][c]["twin"] and "lateral_headline" in out["cases"][c]]
    across["headline_vs_baseline"] = dict(
        real_volume_below=[c for c in real if out["cases"][c]["lateral_headline"]["below_real_baseline"]], real_volume_cases=real,
        untracked_below=[c for c in UNTRACKED if out["cases"].get(c, {}).get("lateral_headline", {}).get("below_real_baseline")],
        twins_below_own=[c for c in twins if out["cases"][c]["lateral_headline"]["below_own_baseline"]],
        twins_below_real=[c for c in twins if out["cases"][c]["lateral_headline"]["below_real_baseline"]], twin_cases=twins)
    across["lateral_over_fitted_equal_time"] = {
        metric: {c: dict(median=p["equal_time_ratio"]["median"], lowest=p["equal_time_ratio"]["lowest"], lowest_at=p["equal_time_ratio"]["lowest_at"],
                         below_one=p["equal_time_ratio"]["below_one"])
                 for c in valid for p in out["cases"][c]["pairs"][metric] if p["ours"] == "columns with lateral model" and p["theirs"] == "fitted columns"}
        for metric in METRICS}
    return out


def _possessive(name):
    return name + ("'" if name.endswith("s") else "'s")


def _fmt(v, spec, missing="-"):
    return missing if v is None else format(v, spec)


def print_robustness_report(records, seeds=ROBUSTNESS_SEEDS):
    info = robustness_summary(records, seeds)
    baseline = info["organizers_baseline_mev"]
    print(f"robustness view: every setting's scores are the mean over the seeds it was run with (of {', '.join(map(str, seeds))}); "
          "step and wait is given whichever of its waits serves it better where it has two")
    for case, entry in info["cases"].items():
        versus = f"; differs from {entry['compared_with']} by one setting" if entry["compared_with"] else ""
        print(f"\n=== {case} ({entry['note']}): {entry['n_runs']} of {entry['n_expected']} settings, seeds {','.join(map(str, entry['seeds'])) or '-'} "
              f"({entry['n_records']} runs{'' if entry['seeds_complete'] or not entry['n_runs'] else '; NOT every setting has every seed'}){versus} ===")
        if entry.get("caveat"):
            print(f"  what this case cannot show: {entry['caveat']}")
        if not entry["n_runs"]:
            print("  not run yet")
            continue
        rows = sorted(robustness_rows(records, case, seeds=seeds), key=lambda r: (r["method"], -r["pitch"], r["time_s"]))
        twin = any("truth" in r for r in rows)
        drift = any("drift" in r for r in rows)
        print("  method                                  | grid  | dwell setting            | seeds |   time  | freq. shift | cover |  energy   (offset, contrast) | E cover"
              + (" | vs truth " if twin else "") + (" | drift moves, checks, velocity error (A/s); where the columns really were" if drift else ""))
        for r in rows:
            s = r["settings"]
            knob = f"{s['duration']:g} s per column" if "duration" in s else f"read {s['read_s'] * 1e3:g} ms, wait {s['wait_s'] * 1e3:g} ms"
            e = r["energy"]
            cover_e = e.get("coverage_95")
            line = (f"  {r['method']:39s} | {r['pitch']:3g} A | {knob:24s} | {len(r['seeds']):3d}   | {r['time_s']:5.0f} s | {r['df']['rms_hz']:.3f} Hz    | {r['df']['coverage_95']:4.0%}  | "
                    f"{e['rms_closest_plane_mev']:5.1f} meV ({_fmt(e.get('offset_mev'), '+5.1f', '   - ')}, {_fmt(e.get('rms_contrast_mev'), '4.1f', '  - ')})   | "
                    + (f"{cover_e:4.0%}  " if cover_e is not None else "  -   "))
            if twin:
                line += f" | {r['truth']['rms_closest_plane_mev']:5.1f} meV"
            if drift:
                d = r["drift"]
                miss = (f"; off by {d['lateral_miss_a']['median']:.3f}/{d['lateral_miss_a']['max']:.2f} A laterally, {d['vertical_miss_a']['median']:.3f}/"
                        f"{d['vertical_miss_a']['max']:.2f} A in height (median/max), {d['columns_off_by_over_0_1a']:.0f} of {d['n_columns']} columns over 0.1 A"
                        if "lateral_miss_a" in d else "")
                if d["tracking"]:
                    line += (f" | {d['drift_moves_s']:4.0f} s, {d['n_checks']:4.1f} checks ({d['n_accepted']:.1f} kept), "
                             f"velocity error {np.max(np.abs(d['velocity_error'])):.0e}" + miss)
                else:
                    line += f" | not tracked; drifted {np.linalg.norm(d['displacement_at_end_a']):.2f} A by the end" + miss
            print(line)
        if twin:
            extra = entry["twin"]
            print(f"  this volume's own reference is {entry['reference_vs_truth_mev']:.3f} meV rms from its stored truth (closest plane, over the molecule)"
                  + (f"; the organizers' pipeline on its full volume is {extra['organizers_baseline_mev']:.1f} meV from that reference" if extra else ""))
        two_waits = "gains_at_50ms" in entry
        for metric, (_, _, unit) in METRICS.items():
            print(f"  equal {metric} error on the same grid: how many times longer the second method takes"
                  + (f" (step and wait at whichever of its waits, {entry['fair_wait_s'] * 1e3:g} ms or 50 ms, serves it better)" if two_waits else ""))
            for name, g in entry["gains"][metric].items():
                text = f"{g['median']:.1f} times (median of {g['n']}; {g['lowest']:.1f} to {g['highest']:.1f})" if g["n"] else "no match within the runs made"
                print(f"    {name}: {text}")
            if two_waits:
                for label, key in ((f"at its fair wait ({entry['fair_wait_s'] * 1e3:g} ms) only", "gains_fair_wait_only"), ("at the standard 50 ms wait only", "gains_at_50ms")):
                    g1 = entry[key][metric]
                    print(f"    step and wait {label}: " + "; ".join(f"{n} {v['median']:.1f} times ({v['n']} match{'es' if v['n'] > 1 else ''})" if v["n"] else f"{n}: no match"
                                                                 for n, v in g1.items()))
        if entry["frame_limited"]:
            f = entry["frame_limited"]
            print(f"  frame-limited: {f['n_runs']} of {f['of']} fitted-column and step-and-wait runs took up to {f['columns_most']} columns more than 0.1 A from where "
                  f"they were asked (up to {f['worst_miss_a']:.1f} A): the corner columns measured last, whose corrected commands leave the stored volume. They "
                  "enter the substrate curve, so this case's energy comparison is left out of the ranges across cases")
        c = entry["coverage"]
        print(f"  95% error bars cover the frequency shift in {c['frequency_shift']['median']:.0%} of cases at the median setting "
              f"({c['frequency_shift']['lowest']:.0%} to {c['frequency_shift']['highest']:.0%})"
              + (f"; the lateral model's energy bars cover {c['energy']['median']:.0%} ({c['energy']['lowest']:.0%} to {c['energy']['highest']:.0%})" if c["energy"] else ""))
        h = entry.get("lateral_headline")
        if h:
            seeds_text = " / ".join(f"{v:.1f}" for v in h["per_seed_energy_mev"])
            print(f"  lateral model, 1 A grid, 0.25 s columns: {h['energy_mev']:.1f} meV in {h['time_s']:.0f} s (seeds: {seeds_text}; offset {_fmt(h['offset_mev'], '+.1f')}, "
                  f"of it the substrate curve {_fmt(h['substrate_part_mev'], '+.1f')}; contrast {_fmt(h['contrast_mev'], '.1f')}; {h['frequency_shift_hz']:.3f} Hz); "
                  + (f"the organizers' pipeline on the full real volume: {baseline:.1f} meV -> {'below' if h['below_real_baseline'] else 'NOT below'}" if not entry["twin"] else
                     f"against the twin's truth {h['truth_mev']:.1f} meV; the organizers' pipeline on THIS volume, which carries no pixel noise: "
                     f"{entry['twin']['organizers_baseline_mev']:.1f} meV -> {'below' if h['below_own_baseline'] else 'NOT below'} "
                     f"(the real volume's {baseline:.1f} meV is not this volume's baseline)"))
        for key, text in (("best_near_headline", f"best run within {NEAR_HEADLINE_S:.0f} s"), ("best_overall", "best run of all")):
            b = entry[key]
            if b:
                print(f"  {text}: {b['method']}, {b['pitch']:g} A, {b['setting']}: {b['energy_mev']:.1f} meV in {b['time_s']:.0f} s ({b['frequency_shift_hz']:.3f} Hz)")
        for metric in METRICS:
            print(f"  ranking, {metric}:")
            for p in entry["pairs"][metric]:
                facts = []
                if p.get("equal_error_gain", {}).get("median"):
                    facts.append(f"{p['theirs']} takes {p['equal_error_gain']['median']:.1f} times as long at equal error on the same grid")
                ratio = p.get("equal_time_ratio", {})
                if ratio.get("median"):
                    facts.append(f"{_possessive(p['theirs'])} error at equal time {ratio['median']:.1f} times ours (median; lowest {ratio['lowest']:.2f}, at {ratio['lowest_at']})")
                if p.get("theirs_beaten"):
                    facts.append(f"{p['theirs_beaten']} of its {p['n_theirs']} settings beaten in both time and error")
                if p.get("ours_beaten"):
                    facts.append("beaten: " + "; ".join(p["ours_beaten"]))
                print(f"    {p['ours']} over {p['theirs']}: {p['verdict']}" + (f" ({'; '.join(facts)})" if facts else ""))
    print("\n=== across cases ===")
    print(f"  {'case':40s} | settings x seeds | lateral model ~{HEADLINE_S:.0f} s: energy (seeds), offset | fitted / step and wait, best against best | bars cover (freq. shift)")
    for case, entry in info["cases"].items():
        if not entry["n_runs"]:
            print(f"  {case:40s} | 0/{entry['n_expected']:<3d} | not run")
            continue
        h = entry.get("lateral_headline")
        head = (f"{h['energy_mev']:4.1f} meV in {h['time_s']:4.0f} s ({'/'.join(f'{v:.1f}' for v in h['per_seed_energy_mev'])}), {_fmt(h['offset_mev'], '+.1f')}"
                if h else "not run")
        g = {m: entry["gains"][m]["best against best"]["median"] for m in METRICS}
        gain = ", ".join(f"{m} {v:.1f}x" if v else f"{m} no match" for m, v in g.items()) + (" (energy frame-limited)" if entry["frame_limited"] else "")
        tag = " [no tracking]" if entry["untracked"] else ""
        print(f"  {(case + tag):40s} | {entry['n_runs']:2d}/{entry['n_expected']:<2d} x {len(entry['seeds'])}       | {head:38s} | {gain:41s} | "
              f"{entry['coverage']['frequency_shift']['median']:.0%} ({entry['coverage']['frequency_shift']['lowest']:.0%} lowest)")
    a = info["across"]
    print(f"  over the {len(a['valid_cases'])} cases with drift tracking or no drift (the {len(UNTRACKED)} untracked drift cases are listed apart):")
    for name in ("best against best", "lateral model against best step and wait"):
        parts = []
        for metric in METRICS:
            v = a[f"{name}, {metric}"]
            text = f"{metric} {v['lowest']:.1f}x to {v['highest']:.1f}x (median {v['median']:.1f}x)" if v["lowest"] is not None else f"{metric}: no match"
            if v["no_match"]:
                text += f", no match in {len(v['no_match'])}"
            if v["frame_limited_left_out"]:
                text += "; left out as frame-limited: " + ", ".join(f"{c} {x:.1f}x" if x else f"{c} (no match)" for c, x in v["frame_limited_left_out"].items())
            parts.append(text)
        print(f"    {'fitted columns over step and wait' if name == 'best against best' else 'lateral model over step and wait'}, at equal error on the same grid "
              f"(step and wait at its better wait): " + "; ".join(parts))
    hb = a["headline_vs_baseline"]
    print(f"    lateral model near {HEADLINE_S:.0f} s below the organizers' {baseline:.1f} meV (full real volume): {len(hb['real_volume_below'])} of {len(hb['real_volume_cases'])} "
          f"real-volume cases" + (f" (not in: {', '.join(c for c in hb['real_volume_cases'] if c not in hb['real_volume_below'])})" if len(hb['real_volume_below']) < len(hb['real_volume_cases']) else "")
          + f"; generated volumes, against their own volume's pipeline (no pixel noise): {len(hb['twins_below_own'])} of {len(hb['twin_cases'])}"
          + f"; untracked drift cases below {baseline:.1f} meV: {', '.join(hb['untracked_below']) or 'none'}")
    for metric in METRICS:
        eq = a["lateral_over_fitted_equal_time"][metric]
        meds = [v["median"] for v in eq.values() if v["median"]] or [float("nan")]
        below = {c: v["below_one"] for c, v in eq.items() if v["below_one"]}
        print(f"    at equal time, fitted columns' {metric} error is {min(meds):.1f} to {max(meds):.1f} times the lateral model's (median over its runs, per case)"
              + ("; below 1 (fitted columns better) for: " + "; ".join(f"{c}: {', '.join(v)}" for c, v in below.items()) if below else "; never below 1"))
    print("  does the ranking hold? (ahead: never beaten in both time and error, and never slower at equal error on the same grid; step and wait with both waits)")
    for name, v in info["ranking"].items():
        print(f"    {name}: holds in {len(v['holds'])} of {len(v['holds']) + len(v['breaks'])} cases"
              + (f"; breaks in: {', '.join(v['breaks'])}" if v["breaks"] else "") + (f"; not run: {', '.join(v['not_run'])}" if v["not_run"] else "")
              + ("; without tracking: " + ", ".join(f"{c} {x}" for c, x in v["untracked"].items()) if v["untracked"] else ""))
    print(f"  the organizers' pipeline on the full real volume is {baseline:.1f} meV from the reference")
    return info


ROBUSTNESS_FIGURE_PATH = PROJECT_DIR / "figures" / "robustness.png"


def robustness_view_jobs(seeds=(1,)):
    """Every run the robustness view holds, as (case, spec, seed): each case's settings (robustness_specs) with each seed. With seed
    1 the standard cases' reduced settings are runs of the standard and model suites, already made; suite("robustness") is
    the rest of seed 1."""
    return [(case, spec, seed) for seed in seeds for case, _ in ROBUSTNESS_VIEW for spec in robustness_specs(case)]


def robustness_main(args):
    """--suite robustness: run what is not cached (within the budget), then report every case of the robustness view.
    --seeds 1 2 3 runs (and reports) every setting of the view with each of those seeds; without it, --seed alone is run and
    the report averages over ROBUSTNESS_SEEDS, as far as they are cached."""
    seeds = tuple(args.seeds) if args.seeds else (args.seed,)
    if args.rescore:
        for seed in seeds:
            for case, spec in suite("robustness"):
                record = rescore(case, spec, seed=seed)
                print(f"  rescored {describe(record)}" if record else f"  not saved with its columns, run it first: {case} {spec} seed {seed}", flush=True)
    elif not args.report:
        jobs = robustness_view_jobs(seeds)
        todo, dropped, wall = plan_robustness(jobs, args.workers, args.budget_h * 3600.0, load_records(), args.compute_scale)
        print(f"robustness suite, seeds {', '.join(map(str, seeds))}: {len(jobs)} runs in the view, {len(todo)} to do; expected wall time "
              f"{wall / 60:.0f} minutes on {args.workers} processes (computing scaled by {args.compute_scale:g} from the cached runs)", flush=True)
        for what, n in dropped:
            print(f"  dropped to stay within {args.budget_h:g} h: {what} ({n} runs)", flush=True)
        prepare_references(todo)
        run_suite(todo, workers=args.workers, keep_going=True)
    results = load_records()
    report_seeds = tuple(args.seeds) if args.seeds else ROBUSTNESS_SEEDS
    findings = print_robustness_report(results, report_seeds)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    (CACHE_DIR / "robustness_summary.json").write_text(json.dumps(findings, indent=1))
    if not args.no_figure:
        from benchmark_figure import make_robustness_figure
        rows = {case: robustness_rows(results, case, seeds=report_seeds) for case in CASES if case in dict(ROBUSTNESS_VIEW)}
        print(f"figure: {make_robustness_figure(rows, findings, ROBUSTNESS_FIGURE_PATH)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run and score acquisition policies.")
    parser.add_argument("--suite", default="standard", choices=("quick", "standard", "model", "robustness"))
    parser.add_argument("--workers", type=int, default=3, help="processes; each holds the volume in memory (about 1.2 GB). More than 3 on 16 GB swaps")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--seeds", type=int, nargs="+", help="robustness suite: run and report every setting of its view with each of these seeds")
    parser.add_argument("--report", action="store_true", help="only report what is already cached")
    parser.add_argument("--no-figure", action="store_true")
    parser.add_argument("--rescore", action="store_true", help="score the suite's cached runs again from their saved columns (no simulator)")
    parser.add_argument("--budget-h", type=float, default=2.0, help="robustness suite: drop runs (ROBUSTNESS_DROP_ORDER) while the expected wall time exceeds this")
    parser.add_argument("--compute-scale", type=float, default=1.0,
                        help="robustness suite: computing time per run on this machine relative to the cached runs, for the estimate")
    args = parser.parse_args()
    if args.suite == "robustness":
        robustness_main(args)
        sys.exit(0)
    if args.report:
        # only the runs of the standard and model suites with this seed (16 Dec): the robustness view adds runs to the standard
        # cases (step and wait at a 100 ms wait, other seeds) that belong to its own report, not to Gate 2
        keys = {run_key(case, spec, args.seed) for name in ("standard", "model") for case, spec in suite(name)}
        results = [r for r in load_records() if run_key(r["case"], (r["policy"], r["settings"]), r["seed"]) in keys]
    elif args.rescore:
        results = []
        for case, spec in suite(args.suite):
            record = rescore(case, spec, seed=args.seed)
            if record is None:
                print(f"  not saved with its columns, run it first: {case} {spec}")
            else:
                print(f"  rescored {describe(record)}", flush=True)
                results.append(record)
    else:
        results = run_suite(suite(args.suite), seed=args.seed, workers=args.workers)
    findings = print_report(results)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    (CACHE_DIR / "summary.json").write_text(json.dumps(findings, indent=1))
    if not args.no_figure:
        from benchmark_figure import make_figure
        for figure in make_figure(results, findings, FIGURE_PATH):
            print(f"figure: {figure}")
