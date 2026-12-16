"""Check ps35/decompose.py (piece 9): one "ok" / "FAIL" line per check, "note" lines for the numbers to quote.

Sections, in the order they run (the simulator survey first, while memory is free):
  4. The current survey (the acquisition's own placement): one constant-height pass at the closest plane on the real volume
     and on twin_pyramid_tail (simulator runs; their simulated time is reported), placement against the stored-current one.
  1. Reproduction: on the real full volume, at the study's placement and every-8th-pixel convention, hypotheses (ii)-(iv)
     at the force minimum match the study's R5 values to 0.1 meV (median and deepest), the plain split matches R1 (+6.0 /
     -5.2), the CO grid and its tolerance sets match R5b, the fits' chi^2 and the diagnostics (a), (b) match R3. Then the
     statistical error (bootstrap) on the real volume, against the study's disjoint sub-grid spread (R5e).
  2. Twins (twin_sphere, twin_pyramid, twin_pyramid_tail): the study's own noise-free twin numbers reproduced from the
     twins' truth (the same computation: these must match); the decomposition of each stored volume at the placement
     from the current (and the true placement), each hypothesis's apex error against the truth and the truth's share
     inside the hypotheses' range (reported, not thresholds: Gate 3 as written is known to fail); the plain split on
     twin_sphere recovers the true apex (< 0.5 meV rms); the bootstrap against the true sampling spread on a twin with
     known noise.
  3. End to end: for 'simulator default' and the three twin cases, the lateral model's 1 A / 0.25 s run (163 s) and its
     0.5 A / 0.25 s run (578 s), rebuilt from their cached columns (nothing is run or written in the benchmark cache):
     the rebuild reproduces the cached score, the decomposition runs and converges, each hypothesis against the same
     hypothesis on the full volume, and on the twins against the truth; the 163 s real run's statistical error.
  4b. The decomposition at the survey placements: how far each hypothesis's apex moves.
  5. Deliverables (data/derived/decomposition/*.json, *.npz, figures/decomposition.png) and integrity:
     study_apex_tail.py unchanged (md5 acbbc837d99060e9239067cc68a6053e) and no file outside the allowed list written.

Reference values of the study, copied from its final real run (16 Dec 17:01)
and its twin sweep (its pickled results and their report); a cleanup removed those
files at 18:00 on 16 Dec, so the values are held here (to the digits the pickles gave).

Usage: python -I ps35/check_decompose.py [--draws 8] [--calibration 8]
Output also goes to data/derived/decomposition/check_decompose.log.
"""
import argparse
import gc
import hashlib
import json
import math
import os
import resource
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
T_START = time.time()

import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import decompose as dc  # noqa: E402
import study_apex_tail as st  # noqa: E402

PROJECT = dc.PROJECT_DIR
STUDY_MD5 = "acbbc837d99060e9239067cc68a6053e"
TWIN_DIR = PROJECT / "data" / "twins"
LOG_PATH = dc.OUT_DIR / "check_decompose.log"
ALLOWED = ("ps35/decompose.py", "ps35/check_decompose.py")
ALLOWED_PREFIX = ("figures/decomposition", "data/derived/decomposition/")
SKIP_DIRS = ("data/derived/benchmark",)      # owned by the robustness sweep (another job); read only here, never written

# --- the study's numbers --------------------------------------------------------------------------------------------------
STUDY_PLACE = (9.93947168527981, 9.960848078753623, 26.89514035008123)
STUDY_CHI2 = dict(plain=23716.158304067863, tail=22458.473797062758)
STUDY = dict(plain=(5.961836372031492, -5.206217288304806, 42.49619623242198, -5.206217288304806),    # median_f, deepest_f, median_0, deepest_0
             point_body=(10.188274516479439, -3.1903221272520703, 55.286523044517295, -3.1903221272520703),
             point_apex=(-34.16225282209997, -66.48557054335558, -41.74187007964442, -84.90870566044157))
STUDY_MOLECULE = (-43.2, -87.2, -54.0, -105.8)                     # printed to 0.1 (R1 and REAL_FINDINGS)
STUDY_DIAG = dict(b=1257.6845070051058, a=26.46585704460361, a_raw=37.81083244604088)
STUDY_OFFSET = dict(median_a=0.72, above_share=0.73)               # printed (R1)
# R5b: (C6_CO eV A^6, g_CO A) -> (median_f, deepest_f, median_0, deepest_0, chi^2 above the tail fit), 3 decimals
STUDY_CO = {(25, 2.8): (-33.74, -64.98, -41.47, -83.75, 370.619), (25, 3.1): (-23.193, -47.279, -23.007, -52.299, -28.858),
            (25, 3.4): (-15.067, -33.004, -3.149, -31.67, 122.685), (25, 3.7): (-9.322, -23.997, 37.398, -21.982, 507.402),
            (30, 2.8): (-33.199, -69.211, -34.024, -88.67, 4570.182), (30, 3.1): (-29.323, -58.088, -34.724, -72.555, -55.879),
            (30, 3.4): (-19.453, -41.214, -14.835, -40.772, 48.853), (30, 3.7): (-12.856, -29.345, 16.018, -28.27, 390.197),
            (35, 2.8): (-43.883, -164.409, -119.966, -190.859, 18176.698), (35, 3.1): (-35.084, -66.983, -43.374, -86.747, 251.637),
            (35, 3.4): (-24.443, -49.63, -24.021, -54.397, 5.585), (35, 3.7): (-16.012, -34.668, 0.269, -34.581, 288.839)}
STUDY_CO_SETS = dict(wide=(5, (-29.323, -15.067), (-58.088, -33.004)), narrow=(3, (-29.323, -23.193), (-58.088, -47.279)))
# R5e: sd over the 16 disjoint sub-grids (fit only: the molecule-specific energy is held)
STUDY_SUBGRID_SD = dict(plain=0.64, point_apex=0.67, point_body=0.94, point_apex_deepest=0.88)
# the noise-free twin sweep (runB): apex error against the truth, closest plane (0) and true force minimum (f), meV rms
STUDY_TWINS = {"twin_sphere": dict(plain=(0.000834, 0.000568), point_apex=(0.001518, 0.00123)),
               "twin_pyramid": dict(plain=(4.930223, 4.569658), point_apex=(4.930232, 4.569667)),
               "twin_pyramid_tail": dict(plain=(49.653271, 37.474418), point_apex=(7.366557, 7.428502))}
TWINS = ("twin_sphere", "twin_pyramid", "twin_pyramid_tail")
CASE_OF = {"real": "simulator default", "twin_sphere": "twin sphere", "twin_pyramid": "twin pyramid", "twin_pyramid_tail": "twin pyramid tail"}
RUNS = (("163 s", 1.0, 0.25), ("578 s", 0.5, 0.25))

results, failures = [], []
_log_file = None


def log(text=""):
    print(text, flush=True)
    if _log_file is not None:
        _log_file.write(text + "\n")
        _log_file.flush()


def check(ok, text):
    results.append(bool(ok))
    if not ok:
        failures.append(text)
    log(f"  {'ok  ' if ok else 'FAIL'} {text}")


def note(text):
    log(f"  note {text}")


def peak_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6


def close(a, b, tol):
    return a is not None and b is not None and abs(a - b) <= tol


def fmt_place(p):
    return f"({p['x']:.4f}, {p['y']:.4f}) A, {p['angle_deg']:.3f} deg"


def hyp_line(dec, key):
    s = dec.hypotheses[key].stats
    return f"median {s['median_f']:+.1f}, deepest {s['deepest_f']:+.1f} at the force minimum; {s['median_0']:+.1f} / {s['deepest_0']:+.1f} at the closest plane"


def cmp_line(c, keys=("plain", "point_body", "co", "point_apex", "molecule")):
    return "; ".join(f"{dc.LABELS[k].split(' ')[0]} rms {c[k]['rms_f']:.1f} mean {c[k]['mean_f']:+.1f} (median {c[k]['d_median_f']:+.1f}, deepest "
                     f"{c[k]['d_deepest_f']:+.1f})" if c[k]["d_median_f"] is not None else f"{dc.LABELS[k].split(' ')[0]} -" for k in keys)


def truth_line(te, keys=("plain", "point_body", "co", "point_apex", "molecule")):
    return "; ".join(f"{dc.LABELS[k].split(' ')[0]} {te[k]['rms_f']:.1f} rms, bias {te[k]['bias_f']:+.1f} ({te[k]['rms_0']:.1f} / {te[k]['bias_0']:+.1f})"
                     if np.isfinite(te[k]["rms_f"]) else f"{dc.LABELS[k].split(' ')[0]} -" for k in keys)


def stat_line(s, keys=("plain", "point_body", "point_apex", "molecule")):
    return "; ".join(f"{dc.LABELS[k].split(' ')[0]} median {s[k]['median_f']:.2f} (fit only {s[k]['fit_median_f']:.2f}), deepest {s[k]['deepest_f']:.2f}, "
                     f"per pixel {s[k]['pixel_sd_apex_f_median']:.2f}" for k in keys if k in s) + (
        f"; (iii) range edges: median {s['co']['median_f_lo']:.2f} / {s['co']['median_f_hi']:.2f}, deepest {s['co']['deepest_f_lo']:.2f} / "
        f"{s['co']['deepest_f_hi']:.2f}" if "co" in s else "")


def md5(path):
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


# --- the parts ------------------------------------------------------------------------------------------------------------
def part_survey(out):
    log("\n4. The current survey: the acquisition's own placement (simulator runs; run first, while memory is free)")
    surveys = {}
    for name, path in (("real", None), ("twin_pyramid_tail", TWIN_DIR / "twin_pyramid_tail.h5")):
        stored = dc.placement_from_current(dc.DATA_PATH if path is None else path)
        sv = dc.current_survey(path)
        d = dc.placement_difference(sv, stored)
        surveys[name] = dict(survey=sv, stored=stored, difference=d)
        expect = sv["n_pixels"] * sv["pixel_dwell"]
        check(np.isfinite([sv["x"], sv["y"], sv["angle_deg"]]).all() and abs(sv["pass_s"] - sv["settle_s"] - expect) <= 0.01 * expect + 0.05,
              f"{name}: survey runs: {sv['n_pixels']} pixels on a {sv['pitch']:g} A grid, {sv['pixel_dwell'] * 1e3:g} ms each; pass {sv['pass_s']:.2f} s "
              f"simulated (settling {sv['settle_s']:.3f} s; pixels x dwell {expect:.2f} s), calibration {sv['calibration_s']:.2f} s, total "
              f"{sv['total_s']:.2f} s; {sv['simulator_compute_s']:.0f} s of computing")
        check(d["distance"] < 0.2 and abs(d["dangle"]) < 1.0,
              f"{name}: survey placement {fmt_place(sv)} is {d['distance']:.3f} A (dx {d['dx']:+.3f}, dy {d['dy']:+.3f}) and {d['dangle']:+.3f} deg from the "
              f"stored-current placement {fmt_place(stored)} (sanity: within 0.2 A and 1 deg)")
        gc.collect()
    sv1 = dc.current_survey(None, pitch=1.0, pixel_dwell=0.06)
    d1 = dc.placement_difference(sv1, surveys["real"]["stored"])
    note(f"real, cheaper survey (1 A grid, 60 ms per pixel): pass {sv1['pass_s']:.2f} s simulated; placement {fmt_place(sv1)}, {d1['distance']:.3f} A and "
         f"{d1['dangle']:+.3f} deg from the stored-current one (its effect on the apex is not computed)")
    surveys["real_1A"] = dict(survey=sv1, difference=d1)
    note(f"the study's other placements for comparison (R0): closest plane alone (9.892, 9.984) 26.88 deg, 0.052 A from the default; the 2 A plane "
         f"0.42 A away (the tail form collapses there)")
    out["surveys"] = surveys
    gc.collect()
    note(f"peak memory so far {peak_mb():.0f} MB")


def part_reproduction(out, n_draws):
    log("\n1. Reproduction on the real full volume (study placement, every 8th pixel, weighted by pixel_noise_hz)")
    inp = dc.input_from_volume()
    with np.load(dc.REFERENCE_PATH) as f:
        same_mask = np.array_equal(inp.mask, f["molecule_mask"])
    check(same_mask, f"the input's own molecule mask (its energy at the closest plane below -20 meV) equals reference.npz's: {int(inp.mask.sum())} pixels")
    stored = out["surveys"]["real"]["stored"]
    study = dc.placement(*STUDY_PLACE, "study R0 (locate_molecule, planes 0-0.4 A)")
    d = dc.placement_difference(stored, study)
    check(d["distance"] < 1e-6 and abs(d["dangle"]) < 1e-6,
          f"placement_from_current gives the study's placement: {fmt_place(stored)}, {d['distance']:.1e} A and {d['dangle']:+.1e} deg from it "
          f"({stored['seconds']:.1f} s)")
    dec = dc.decompose(inp, study, log=log, label="real, full stored volume")
    log(dc.report(dec))
    check(abs(dec.plain.chi2 / STUDY_CHI2["plain"] - 1) < 1e-9 and abs(dec.tail.chi2 / STUDY_CHI2["tail"] - 1) < 1e-9,
          f"fits: plain chi^2 {dec.plain.chi2:.6f} (study {STUDY_CHI2['plain']:.6f}), tail chi^2 {dec.tail.chi2:.6f} (study {STUDY_CHI2['tail']:.6f}); "
          f"C6 {dec.tail.p[5] / 1e3:.2f} eV A^6 at g {dec.tail.p[6]:.3f} A")
    for key, ref in STUDY.items():
        s = dec.hypotheses[key].stats
        got = (s["median_f"], s["deepest_f"], s["median_0"], s["deepest_0"])
        worst = max(abs(a - b) for a, b in zip(got, ref))
        where = "R1" if key == "plain" else "R5a"
        check(worst <= 0.1, f"{dec.hypotheses[key].label}: force minimum median {got[0]:+.2f} / deepest {got[1]:+.2f} (study {where} {ref[0]:+.2f} / "
              f"{ref[1]:+.2f}); closest plane {got[2]:+.2f} / {got[3]:+.2f} (study {ref[2]:+.2f} / {ref[3]:+.2f}); largest difference {worst:.1e} meV")
    s = dec.hypotheses["molecule"].stats
    got = (s["median_f"], s["deepest_f"], s["median_0"], s["deepest_0"])
    check(max(abs(a - b) for a, b in zip(got, STUDY_MOLECULE)) <= 0.051,
          f"(v) molecule-specific: {got[0]:.2f} / {got[1]:.2f} at the force minimum, {got[2]:.2f} / {got[3]:.2f} at the closest plane (study, printed: "
          f"{STUDY_MOLECULE[0]} / {STUDY_MOLECULE[1]}, {STUDY_MOLECULE[2]} / {STUDY_MOLECULE[3]})")
    grid = dec.hypotheses["co"].extra["grid"]
    worst = max(max(abs(g["median_f"] - STUDY_CO[(round(g["c6co"] / 1e3), g["gco"])][0]), abs(g["deepest_f"] - STUDY_CO[(round(g["c6co"] / 1e3), g["gco"])][1]),
                    abs(g["median_0"] - STUDY_CO[(round(g["c6co"] / 1e3), g["gco"])][2]), abs(g["deepest_0"] - STUDY_CO[(round(g["c6co"] / 1e3), g["gco"])][3]))
                for g in grid)
    worst_chi2 = max(abs(g["dchi2"] - STUDY_CO[(round(g["c6co"] / 1e3), g["gco"])][4]) for g in grid)
    check(len(grid) == 12 and worst <= 0.1 and worst_chi2 <= 0.01,
          f"(iii) the 12 CO grid fits match R5b: largest apex difference {worst:.1e} meV, largest chi^2 difference {worst_chi2:.1e}")
    for tol, (n, med, deep) in STUDY_CO_SETS.items():
        e = dec.hypotheses["co"].extra[tol]
        ok = e["n"] == n and e["median_f"] is not None and max(abs(e["median_f"][0] - med[0]), abs(e["median_f"][1] - med[1]),
                                                               abs(e["deepest_f"][0] - deep[0]), abs(e["deepest_f"][1] - deep[1])) <= 0.1
        check(ok, f"(iii) within chi^2 {e['tolerance']:g} of the tail fit: {e['n']} of 12 (study {n}); median {dc._rng_txt(e['median_f'])}, deepest "
                  f"{dc._rng_txt(e['deepest_f'])} meV at the force minimum (study {med[0]:+.1f} to {med[1]:+.1f} / {deep[0]:+.1f} to {deep[1]:+.1f}); "
                  f"closest plane median {dc._rng_txt(e['median_0'])}, deepest {dc._rng_txt(e['deepest_0'])}")
    dg = dec.diagnostics
    check(close(dg["b"], STUDY_DIAG["b"], 0.01) and close(dg["a"], STUDY_DIAG["a"], 0.01),
          f"diagnostics: (b) chi^2 drop {dg['b']:.2f} against {dg['b_threshold']:g} (study 1257.68); (a) {dg['a_raw']:.2f} / max(1, chi2/dof on 5-7.5 A "
          f"{dg['red_common']:.3f}) = {dg['a']:.2f} against {dg['a_threshold']:g} (study 26.47; in-sample threshold)")
    o = dec.offset
    check(close(o["median_a"], STUDY_OFFSET["median_a"], 0.005) and close(o["above_share"], STUDY_OFFSET["above_share"], 0.005),
          f"force minimum above the closest plane over the mask: median {o['median_a']:.3f} A (study 0.72), above on {o['above_share']:.1%} (study 73%), "
          f"90th percentile {o['p90_a']:.2f}, highest {o['max_a']:.2f}")
    check(dec.converged["all"], f"every fit converged (nfev below {st.MAX_NFEV}): {dec.converged}")
    sp = dc.spread(dec)
    note(f"(d) spread between hypotheses (i)-(iv) at the force minimum: per pixel median {sp['pixel_width_f_median']:.1f} meV (90th percentile "
         f"{sp['pixel_width_f_p90']:.1f}); medians {dc._rng_txt(sp['median_f'])}, deepest {dc._rng_txt(sp['deepest_f'])}; at the closest plane per pixel "
         f"{sp['pixel_width_0_median']:.1f}, medians {dc._rng_txt(sp['median_0'])}")
    sub = dec.substrate
    note(f"substrate term: {sub['at_closest_plane_10']:.1f} meV at the closest plane with zero energy and force at 10 A (median {sub['at_force_min_10_median']:.1f} "
         f"at the force-minimum heights); {sub['at_closest_plane_30']:.1f} meV with the zero at 30 A (reference.py)")
    note("sites at the force minimum, (i) | (ii) | (iii) best | (iv) | (v): " + "; ".join(
        f"{k} " + " | ".join(f"{dec.hypotheses[h].stats['sites_f'][k]:.1f}" for h in ("plain", "point_body", "co", "point_apex", "molecule")) for k in dc.SITES))
    co = dec.hypotheses["co"].extra["wide"]
    note("(iii) site ranges over the fits within 185: " + "; ".join(f"{k} {dc._rng_txt(v)}" for k, v in co["sites_f"].items()))
    # (a) statistical
    log(f"   (a) statistical error, {n_draws} bootstrap draws (the real file's 'planes' noise added to the whole lattice; refits warm-started):")
    stat = dc.statistical_errors(inp, dec, n_draws=n_draws, log=log)
    note("(a) sd over the draws (meV): " + stat_line(stat))
    ratios = {k: stat[k]["fit_median_f"] / STUDY_SUBGRID_SD[k] for k in ("plain", "point_apex", "point_body")}
    ratios["point_apex_deepest"] = stat["point_apex"]["fit_deepest_f"] / STUDY_SUBGRID_SD["point_apex_deepest"]
    check(all(0.4 <= r <= 2.5 for r in ratios.values()),
          "(a) calibration on the real data: the bootstrap's fit-only sd against the study's spread over 16 disjoint pixel sub-grids (R5e; independent "
          "pixel noise, plus aliasing of the structure): " + ", ".join(f"{k} {r:.2f}" for k, r in ratios.items()) + f" (accepted 0.4-2.5; {n_draws} draws "
          f"give the sd to about +-{100 / math.sqrt(2 * (n_draws - 1)):.0f}%)")
    note(f"(a) took {stat['seconds']:.0f} s; the deepest pixels are biased deeper under noise (an extreme value): (v) deepest mean over draws "
         f"{stat['molecule']['mean_deepest_f']:.1f} against {dec.hypotheses['molecule'].stats['deepest_f']:.1f}")
    out.update(real_input=inp, real=dec, real_stat=stat, real_place=stored)


def part_twins(out, n_cal):
    log("\n2. Twins: the study's twin numbers from the truth, then the stored volumes as piece 9 sees them")
    out["twins"] = {}
    for name in TWINS:
        t0 = time.time()
        truth, spec = dc.twin_truth(name)
        true_place = dc.placement_from_spec(spec)
        tin = dc.input_from_truth(name)
        dt = dc.decompose(tin, true_place, co_grid=None)
        te = dc.truth_errors(dt, truth)
        del tin, dt
        gc.collect()
        ref = STUDY_TWINS[name]
        diffs = [abs(te[k][f"rms_{w}"] - ref[k][i]) for k in ref for i, w in enumerate(("0", "f"))]
        check(max(diffs) <= 0.01, f"{name}, the study's noise-free convention (truth df, true energy and force minimum, 0.04 Hz): apex error, closest plane / "
              f"force minimum, plain split {te['plain']['rms_0']:.4f} / {te['plain']['rms_f']:.4f} (study {ref['plain'][0]:.4f} / {ref['plain'][1]:.4f}), tail "
              f"form (iv) {te['point_apex']['rms_0']:.4f} / {te['point_apex']['rms_f']:.4f} (study {ref['point_apex'][0]:.4f} / {ref['point_apex'][1]:.4f}) meV rms")
        # the stored volume, as piece 9 sees it
        inp = dc.input_from_volume(TWIN_DIR / f"{name}.h5")
        place = dc.placement_from_current(inp.data_path)
        d = dc.placement_difference(place, true_place)
        check(d["distance"] < 0.01 and abs(d["dangle"]) < 0.1, f"{name}: placement from the stored current {fmt_place(place)}, {d['distance']:.1e} A and "
              f"{d['dangle']:+.1e} deg from the true one")
        dec = dc.decompose(inp, place, log=log, label=f"{name}, stored volume")
        log(dc.report(dec))
        note(f"{name}: weights: {inp.notes.get('sigma')}")
        same = d["distance"] < 1e-4 and abs(d["dangle"]) < 1e-3
        if same:
            note(f"{name}: the true placement and the placement from the current agree to {d['distance']:.0e} A and {abs(d['dangle']):.0e} deg, so the "
                 "decomposition at the true placement is this one (not run twice)")
            dec_true = dec
        else:
            dec_true = dc.decompose(inp, true_place, log=log, label=f"{name}, stored volume, true placement")
            note(f"{name}: true placement against the current's: " + cmp_line(dc.compare(dec, dec_true)))
        check(dec.converged["all"], f"{name}: every fit converged: {dec.converged}")
        te = dc.truth_errors(dec, truth)
        note(f"{name}: apex error against the truth (Truth 'apex_total', reference convention), rms and bias at the force minimum (closest plane in "
             f"brackets), meV: " + truth_line(te))
        note(f"{name}: true apex median {te['true_median_f']:+.1f}, deepest {te['true_deepest_f']:+.1f} at the force minimum; share of the mask's pixels "
             f"whose true apex lies inside the hypotheses' envelope ((i), (ii), (iv) and the CO fits within 185): {te['inside_envelope_wide_f']:.1%} at the force "
             f"minimum, {te['inside_envelope_wide_0']:.1%} at the closest plane (within 11.8: {te['inside_envelope_narrow_f']:.1%}); between (iv) and (i) "
             f"alone: {te['inside_iv_i_f']:.1%} / {te['inside_iv_i_0']:.1%}")
        dg = dec.diagnostics
        note(f"{name}: (b) {dg['b']:.1f} ({'fires' if dg['b_fires'] else 'silent'}), (a) {dg['a']:.1f} ({'fires' if dg['a_fires'] else 'silent'}); "
             f"noise-free, so chi^2 is misfit only; tail C6 {dec.tail.p[5] / 1e3:.1f} eV A^6 at g {dec.tail.p[6]:.2f} A")
        if name == "twin_sphere":
            check(te["plain"]["rms_f"] < 0.5 and te["plain"]["rms_0"] < 0.5,
                  f"twin_sphere: the plain split recovers the true apex: {te['plain']['rms_f']:.3f} meV rms at the force minimum, {te['plain']['rms_0']:.3f} "
                  "at the closest plane (sanity, < 0.5)")
        if name == "twin_pyramid_tail":
            note(f"twin_pyramid_tail: the plain split at the closest plane from the stored volume misses by {te['plain']['rms_0']:.2f} meV rms (the study's "
                 f"49.65 is reproduced exactly above from the truth; the stored volume adds the file's interpolation, the substrate tilt and the real-noise "
                 f"weights)")
        rec = dict(truth=te, placement_difference=d, same_placement=same, seconds=time.time() - t0, summary=dc.summary(dec))
        if name == "twin_pyramid_tail" and n_cal:
            rec["calibration"] = calibrate(inp, dec, n_cal)
        dec.release()
        out["twins"][name] = dict(dec=dec, truth=truth, place=place, record=rec)
        del inp
        gc.collect()
        note(f"{name}: {time.time() - t0:.0f} s; peak memory so far {peak_mb():.0f} MB")


def calibrate(inp, dec, n):
    """(a) against the truth: on twin_pyramid_tail with known noise ('planes', the real file's own), the bootstrap's sd from one
    noisy realization against the true sampling spread over n independent realizations."""
    log(f"   (a) calibration on twin_pyramid_tail: {n} independent noisy versions (the true spread), then {n} bootstrap draws on one of them")
    true = dc.statistical_errors(inp, dec, n_draws=n, seed=777)
    noisy = dc._resample_volume(inp, np.random.default_rng(4242))
    boot = dc.statistical_errors(noisy, dec, n_draws=n, seed=999)
    keys = ("plain", "point_body", "point_apex", "molecule")
    rat = {k: boot[k]["median_f"] / true[k]["median_f"] for k in keys}
    pix = {k: boot[k]["pixel_sd_apex_f_median"] / true[k]["pixel_sd_apex_f_median"] for k in keys}
    note("true spread (meV): " + stat_line(true))
    note("bootstrap on one noisy version (meV): " + stat_line(boot))
    check(all(0.5 <= r <= 2.0 for r in list(rat.values()) + list(pix.values())),
          "(a) is calibrated on a twin with known noise: bootstrap sd / true sd, median at the force minimum: " + ", ".join(f"{k} {r:.2f}" for k, r in rat.items())
          + "; per pixel: " + ", ".join(f"{k} {r:.2f}" for k, r in pix.items()) + f" (accepted 0.5-2; with {n} draws each sd is known to about "
          f"+-{100 / math.sqrt(2 * (n - 1)):.0f}%)")
    return dict(true={k: {kk: v for kk, v in true[k].items() if not isinstance(v, np.ndarray)} for k in keys},
                bootstrap={k: {kk: v for kk, v in boot[k].items() if not isinstance(v, np.ndarray)} for k in keys}, ratio_median=rat, ratio_pixel=pix)


def part_end_to_end(out, n_draws):
    log("\n3. End to end: cached lateral-model runs, rebuilt from their saved columns (no simulator, nothing written to the cache)")
    from reference import Reference
    out["runs"] = {}
    worlds = [("real", out["real"], None, out["real_place"])] + [(n, out["twins"][n]["dec"], out["twins"][n]["truth"], out["twins"][n]["place"]) for n in TWINS]
    for world, full, truth, place in worlds:
        case = CASE_OF[world]
        for lab, pitch, dur in RUNS:
            t0 = time.time()
            key = dc.find_run(case, pitch, dur)
            if key is None:
                check(False, f"{case}: the lateral model's {pitch:g} A / {dur:g} s run is not cached with its columns; not run here (benchmark not called)")
                continue
            rin = dc.input_from_run(key)
            ref = Reference.load(dc.reference_path_for(rin.data_path))
            score = ref.score_energy(rin.df, substrate_df=rin.substrate_df)["rms_closest_plane_mev"]
            del ref
            check(abs(score - rin.notes["recorded_energy_rms_mev"]) < 1e-9,
                  f"{case}, {pitch:g} A / {dur:g} s ({rin.notes['time_s']:.1f} s of acquisition, key {key}): the rebuilt estimate scores {score:.4f} meV, as cached "
                  f"({rin.notes['recorded_energy_rms_mev']:.4f}); rebuilt in {rin.notes['rebuild_seconds']:.1f} s")
            dec = dc.decompose(rin, place, log=log, label=f"{case}, {lab} run")
            log(dc.report(dec))
            check(dec.converged["all"] and all(np.isfinite(dec.hypotheses[k].stats["median_f"]) for k in ("plain", "point_body", "point_apex", "molecule")),
                  f"{case}, {lab}: the decomposition runs and converges: {dec.converged}; tail C6 {dec.tail.p[5] / 1e3:.1f} eV A^6 at g {dec.tail.p[6]:.2f} A, "
                  f"(b) {dec.diagnostics['b']:.1f}, (a) {dec.diagnostics['a']:.1f} (not calibrated on an estimate)")
            c = dc.compare(dec, full)
            note(f"{case}, {lab}: (b) acquisition, this run minus the full volume at the force minimum over the full volume's mask (meV): " + cmp_line(c))
            co = c["co"]["range_wide"]
            note(f"{case}, {lab}: (iii) within 185: {co['a_n']} of 12 (full volume {co['b_n']}); median {dc._rng_txt(co['a_median_f'])} (full "
                 f"{dc._rng_txt(co['b_median_f'])}), deepest {dc._rng_txt(co['a_deepest_f'])} (full {dc._rng_txt(co['b_deepest_f'])})")
            rec = dict(key=key, time_s=rin.notes["time_s"], compare=c, summary=dc.summary(dec))
            if truth is not None:
                te = dc.truth_errors(dec, truth)
                note(f"{case}, {lab}: against the truth, rms and bias at the force minimum (closest plane): " + truth_line(te))
                note(f"{case}, {lab}: truth inside the envelope (185): {te['inside_envelope_wide_f']:.1%} at the force minimum; between (iv) and (i): "
                     f"{te['inside_iv_i_f']:.1%}")
                rec["truth"] = te
            if world == "real" and lab == "163 s" and n_draws:
                log(f"   (a) statistical error of the 163 s run: {n_draws} draws, columns redrawn from their error bars (the lateral model's correlation "
                    "between heights), estimate rebuilt, refitted:")
                stat = dc.statistical_errors(rin, dec, n_draws=n_draws, log=log)
                note("(a) sd over the draws (meV): " + stat_line(stat))
                own = rin.origin["energy_std"]
                note(f"(a) calibration where it can be measured: the bootstrap's per-pixel sd of the molecule-specific energy at the closest plane, median "
                     f"{stat['molecule']['pixel_sd_apex_0_median']:.2f} meV, against this run's measured error from the reference, "
                     f"{rin.notes['recorded_energy_rms_mev']:.2f} meV rms (which also holds the lateral model's bias and the reference's own 1-2 meV), and "
                     f"the lateral model's own energy error bar, median {float(np.median(own[full.mask])):.2f} meV")
                rec["statistical"] = stat
                out["real_fast_stat"] = stat
            out["runs"][(world, lab)] = dict(dec=dec.release(), record=rec)
            del rin
            gc.collect()
            note(f"{case}, {lab}: {time.time() - t0:.0f} s; peak memory so far {peak_mb():.0f} MB")


def part_survey_effect(out):
    log("\n4b. How far the survey placement moves each hypothesis's apex (full stored volumes)")
    eff = {}
    for name, full, inp in (("real", out["real"], out["real_input"]), ("twin_pyramid_tail", out["twins"]["twin_pyramid_tail"]["dec"], None)):
        sv = out["surveys"][name]
        if inp is None:
            inp = dc.input_from_volume(TWIN_DIR / f"{name}.h5")
        dec = dc.decompose(inp, sv["survey"], log=log, label=f"{name}, survey placement")
        c = dc.compare(dec, full)
        check(dec.converged["all"], f"{name}: the decomposition at the survey placement runs and converges ({sv['difference']['distance']:.3f} A, "
              f"{sv['difference']['dangle']:+.3f} deg from the stored-current placement; survey pass {sv['survey']['pass_s']:.1f} s simulated)")
        note(f"{name}: apex at the survey placement minus at the stored-current placement, force minimum (meV): " + cmp_line(c))
        note(f"{name}: tail fit at the survey placement C6 {dec.tail.p[5] / 1e3:.1f} eV A^6 at g {dec.tail.p[6]:.2f} A, (b) {dec.diagnostics['b']:.1f} (stored: "
             f"{full.tail.p[5] / 1e3:.1f} at {full.tail.p[6]:.2f}, (b) {full.diagnostics['b']:.1f})")
        eff[name] = dict(compare=c, difference=sv["difference"], survey={k: v for k, v in sv["survey"].items() if not isinstance(v, np.ndarray)},
                         summary=dc.summary(dec))
        dec.release()
    out["survey_effect"] = eff


def part_deliverables(out):
    log("\n5. Deliverables and integrity")
    real = out["real"]
    fast = out["runs"].get(("real", "163 s"), {}).get("dec")
    long_ = out["runs"].get(("real", "578 s"), {}).get("dec")
    acq = out["runs"].get(("real", "163 s"), {}).get("record", {}).get("compare")
    acq_long = out["runs"].get(("real", "578 s"), {}).get("record", {}).get("compare")
    errors = dict(statistical=out["real_stat"], acquisition_163s=acq, acquisition_578s=acq_long, model_error=dc.MODEL_ERROR_TWINS, spread=dc.spread(real),
                  placement_survey=out.get("survey_effect", {}).get("real"))
    extra = {}
    if fast is not None:
        for key, _, _ in dc.HYPOTHESES:
            extra[f"fast_163s_apex_f_{key}"] = fast.hypotheses[key].apex_f
    paths = list(dc.save(real, "real", errors=errors, extra_maps=extra))
    if fast is not None:
        paths += list(dc.save(fast, "real_fast_163s", errors=dict(acquisition=acq, statistical=out.get("real_fast_stat"))))
    twins = {name: dict(rec["record"], end_to_end={lab: out["runs"][(name, lab)]["record"] for lab, _, _ in RUNS if (name, lab) in out["runs"]})
             for name, rec in out["twins"].items()}
    tw = dc.OUT_DIR / "twins.json"
    tw.write_text(json.dumps(dc._jsonable(dict(twins=twins, survey=out.get("survey_effect", {}).get("twin_pyramid_tail"),
                                                 note="Gate 3 as written is not met; nothing here is a validated band.")), indent=1, allow_nan=False, default=str))
    paths.append(tw)
    fig = dc.figure(real, fast, acq, out["real_stat"], fast_long=long_, acquisition_long=acq_long)
    paths.append(fig)
    total = sum(p.stat().st_size for p in dc.OUT_DIR.glob("*"))
    check(all(Path(p).exists() for p in paths) and total < 50e6,
          f"written: {', '.join(str(Path(p).relative_to(PROJECT)) for p in paths)}; data/derived/decomposition/ holds {total / 1e6:.1f} MB (limit 50)")
    js = json.loads((dc.OUT_DIR / "real.json").read_text())
    check(js["validated_band"] is False and set(js["hypotheses"]) == {k for k, _, _ in dc.HYPOTHESES},
          "real.json carries every hypothesis with its assumption, the error components apart, and validated_band false")


def part_integrity():
    m = md5(PROJECT / "ps35" / "study_apex_tail.py")
    check(m == STUDY_MD5, f"ps35/study_apex_tail.py unchanged: md5 {m}")
    written = []
    for root, dirs, files in os.walk(PROJECT):
        rel_root = os.path.relpath(root, PROJECT)
        dirs[:] = [d for d in dirs if os.path.normpath(os.path.join(rel_root, d)) not in SKIP_DIRS]
        for f in files:
            rel = os.path.normpath(os.path.join(rel_root, f))
            if f == ".DS_Store":
                continue
            try:
                if os.stat(os.path.join(root, f)).st_mtime >= T_START - 1.0:
                    written.append(rel)
            except FileNotFoundError:
                continue
    bad = [w for w in written if w not in ALLOWED and not w.startswith(ALLOWED_PREFIX)]
    check(not bad, f"files written in the project during this run: {sorted(written)}; outside the allowed list: {bad or 'none'} "
                   f"(not scanned: {', '.join(SKIP_DIRS)}, owned by the robustness sweep and only read here; .DS_Store, which Finder writes)")


def main(argv=None):
    global _log_file
    ap = argparse.ArgumentParser(description="check ps35/decompose.py")
    ap.add_argument("--draws", type=int, default=8, help="bootstrap draws for (a) on the real volume and the 163 s run")
    ap.add_argument("--calibration", type=int, default=8, help="draws for the calibration of (a) on twin_pyramid_tail (0: skip)")
    a = ap.parse_args(argv)
    dc.OUT_DIR.mkdir(parents=True, exist_ok=True)
    _log_file = open(LOG_PATH, "w")
    import scipy
    log(f"check_decompose.py: {time.strftime('%Y-%m-%d %H:%M:%S')}; python {sys.version.split()[0]} at {sys.executable}; numpy {np.__version__}, scipy "
        f"{scipy.__version__}; threads VECLIB {os.environ.get('VECLIB_MAXIMUM_THREADS', '-')}; flags isolated={sys.flags.isolated} "
        f"no_user_site={sys.flags.no_user_site} dont_write_bytecode={sys.flags.dont_write_bytecode}")
    if not (PROJECT / ".venv").exists():
        note("the project's .venv is missing; this run uses the interpreter above")
    m0 = md5(PROJECT / "ps35" / "study_apex_tail.py")
    out = {}
    times = {}
    for name, fn in (("survey", lambda: part_survey(out)), ("reproduction", lambda: part_reproduction(out, a.draws)),
                     ("twins", lambda: part_twins(out, a.calibration)), ("end to end", lambda: part_end_to_end(out, a.draws)),
                     ("survey effect", lambda: part_survey_effect(out)), ("deliverables", lambda: part_deliverables(out))):
        t0 = time.time()
        fn()
        times[name] = time.time() - t0
        gc.collect()
    part_integrity()
    note(f"md5 of study_apex_tail.py at the start {m0}")
    note("time per part (s): " + ", ".join(f"{k} {v:.0f}" for k, v in times.items()) + f"; total {time.time() - T_START:.0f} s; peak memory "
         f"{peak_mb():.0f} MB")
    log("")
    if failures:
        log(f"RESULT: {len(failures)} of {len(results)} checks FAILED:")
        for f in failures:
            log(f"  - {f}")
    else:
        log(f"RESULT: all checks passed ({len(results)} checks)")
    _log_file.close()
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())
