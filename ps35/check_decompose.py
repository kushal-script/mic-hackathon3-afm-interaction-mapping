"""Check ps35/decompose.py (piece 9): one "ok" / "FAIL" line per check, "note" lines for the numbers to quote.

What kind of line is what. "ok"/"FAIL" lines are tests that a wrong result would fail (reproductions of the study's numbers,
independent recomputations, warm-against-cold refits), plus a few labelled "(sanity)" or "(format)": those guard against a
crash or a broken file and cannot fail on a correct-looking run (the twins' placements are exact by construction; a
hard-coded flag is a format check). Thresholds chosen on the same data are said to be so. Calibrations of (a) are notes with
their sampling intervals, not pass/fail: they test the procedure under the noise model, not the noise model.

Sections, in the order they run (the simulator surveys first, while memory is free):
  4. The current surveys (the acquisition's own placement): one constant-height pass at the closest plane, on the real volume
     (seeds 1-3 at 0.5 A, seed 1 at 1 A) and on the three twins (seed 1; twin_pyramid_tail also seeds 2-3), in child
     processes; simulated time reported; placement against the stored-current one.
  1. Reproduction on the real full volume: the study's placement, fits, (i)-(v) and the CO grid (R1, R5a, R5b), the
     diagnostics (R3) and the sub-grid spread (R5e, recomputed: replaces the previously held constants). Then fits on bounds,
     (iii)'s sensitivity to the metal gap's lower bound, (a) by bootstrap (with its shift and the recomputed accepted set)
     against the sub-grids, and (e) the placement component over locate_molecule's variants.
  2. Twins (twin_sphere, twin_pyramid, twin_pyramid_tail): the study's noise-free twin numbers reproduced from the truth;
     each stored (noise-free) volume decomposed at the placement from its current; each hypothesis against the truth, (iii)
     rejected where the data reject it, the truth's share inside the range (Gate 3 reported, not passed); on
     twin_pyramid_tail 10 noisy versions at the real noise level (per draw: the tail fit's mode, each hypothesis's truth
     error, the share inside), warm refits against cold decompositions, and the bootstrap around one noisy version's own
     decomposition against the spread over the noisy versions.
  3. End to end: the cached lateral-model runs (163 s: 1 A / 0.25 s; 578 s: 0.5 A / 0.25 s), rebuilt from their saved columns
     (nothing run or written in the benchmark cache) and decomposed at their own survey placement: the real volume's seeds
     1-3 of both (seed 1 also at the stored-current placement: the acquisition-only part of (b)), every twin's seed 1 and
     twin_pyramid_tail's 163 s seeds 2-3; an independent recomputation of the real 163 s run's (i), (iv) and (v); the spread
     over seeds (the direct measure of an acquisition's statistical error) against the 163 s run's bootstrap.
  4b. The full volumes decomposed at the survey placement.
  5. Deliverables (through decompose.save_real, the same writer as decompose.py's CLI) and integrity: study_apex_tail.py
     unchanged (md5 acbbc837d99060e9239067cc68a6053e), every file this process and its survey children open for writing
     (audit hook, PEP 578) inside the allowed list.

Reference values of the study, copied from its final real run (16 Dec 17:01)
and its twin sweep (its pickled results and their report); a cleanup removed those
files at 18:00 on 16 Dec, so the values are held here (to the digits the pickles gave); the R5e sub-grid values are
recomputed here and checked against REAL_FINDINGS' printed digits.

Usage: python -I ps35/check_decompose.py [--draws 8] [--noisy 10]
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
_WRITES = set()


def _audit(event, args):
    """Every file this process opens for writing (PEP 578 'open' events: io.open's mode, os.open's flags)."""
    if event == "open" and args and args[0] is not None and not isinstance(args[0], int):
        mode = args[1] if len(args) > 1 else None
        flags = args[2] if len(args) > 2 else 0
        if (isinstance(mode, str) and any(c in mode for c in "wax+")) or (isinstance(flags, int) and flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_APPEND)):
            _WRITES.add(os.path.abspath(os.fsdecode(args[0])))


sys.addaudithook(_audit)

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
# R5e as REAL_FINDINGS prints it (16 disjoint sub-grids): (mean, sd, printed decimals)
STUDY_R5E = dict(plain_median_f=(6.2, 0.6, 1), point_apex_median_f=(-34.8, 0.7, 1), point_body_median_f=(9.6, 0.9, 1), b=(1072.0, 185.0, 0),
                 c6=(48.4, 5.4, 1), g=(3.48, 0.12, 2))
# the noise-free twin sweep (runB): apex error against the truth, closest plane (0) and true force minimum (f), meV rms
STUDY_TWINS = {"twin_sphere": dict(plain=(0.000834, 0.000568), point_apex=(0.001518, 0.00123)),
               "twin_pyramid": dict(plain=(4.930223, 4.569658), point_apex=(4.930232, 4.569667)),
               "twin_pyramid_tail": dict(plain=(49.653271, 37.474418), point_apex=(7.366557, 7.428502))}
TWINS = ("twin_sphere", "twin_pyramid", "twin_pyramid_tail")
CASE_OF = {"real": "simulator default", "twin_sphere": "twin sphere", "twin_pyramid": "twin pyramid", "twin_pyramid_tail": "twin pyramid tail"}
RUNS = (("163s", 1.0, 0.25), ("578s", 0.5, 0.25))
SEEDS = {"real": {"163s": (1, 2, 3), "578s": (1, 2, 3)}, "twin_sphere": {"163s": (1,), "578s": (1,)}, "twin_pyramid": {"163s": (1,), "578s": (1,)},
         "twin_pyramid_tail": {"163s": (1, 2, 3), "578s": (1,)}}
HKEYS = ("plain", "point_body", "co", "point_apex", "molecule")
SHORT = dict(plain="(i)", point_body="(ii)", co="(iii)", point_apex="(iv)", molecule="(v)")

results, failures = [], []
CHILD_WRITES = set()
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


def cmp_line(c, keys=HKEYS):
    parts = []
    for k in keys:
        o = c[k]
        if o.get("d_median_f") is None or not np.isfinite(o.get("rms_f", np.nan)):
            parts.append(f"{SHORT[k]} -")
            continue
        lab = SHORT[k] + (f" at {dc._pt(dict(c6co=o['point'][0], gco=o['point'][1]))}" + (" [rejected on the reference]" if o.get("rejected_b") else "")
                          if k == "co" else "")
        parts.append(f"{lab} rms {o['rms_f']:.1f} mean {o['mean_f']:+.1f} (median {o['d_median_f']:+.1f}, deepest {o['d_deepest_f']:+.1f})")
    return "; ".join(parts)


def truth_line(te, keys=HKEYS):
    parts = []
    for k in keys:
        o = te[k]
        if k == "co" and not np.isfinite(o["rms_f"]):
            aside = te.get("co_best_rejected")
            parts.append(f"(iii) {o['status']}" + (f" [aside: that map is {aside['rms_f']:.1f} rms off]" if aside else ""))
            continue
        parts.append(f"{SHORT[k]} {o['rms_f']:.1f} rms, bias {o['bias_f']:+.1f} ({o['rms_0']:.1f} / {o['bias_0']:+.1f})")
    return "; ".join(parts)


def stat_line(s, keys=("plain", "point_body", "point_apex", "molecule")):
    out = "; ".join(f"{SHORT[k]} median sd {s[k]['median_f']:.2f} (fit only {s[k]['fit_median_f']:.2f}; shift {s[k].get('shift_median_f', float('nan')):+.2f}), "
                    f"deepest sd {s[k]['deepest_f']:.2f} (shift {s[k].get('shift_deepest_f', float('nan')):+.2f}), per pixel {s[k]['pixel_sd_apex_f_median']:.2f}"
                    for k in keys if k in s)
    if "co" in s:
        c = s["co"]
        out += (f"; (iii) fixed set: median edges sd {c['median_f_lo']:.2f} / {c['median_f_hi']:.2f}, deepest {c['deepest_f_lo']:.2f} / "
                f"{c['deepest_f_hi']:.2f}")
    if "co_recomputed" in s:
        c = s["co_recomputed"]
        out += (f"; (iii) set recomputed per draw: n within 185 {c['n_accepted']}, set changed in {s['params'].get('co_set_changed')} of {s['n_draws']}"
                + (f", median edges sd {c.get('median_f_lo', float('nan')):.2f} / {c.get('median_f_hi', float('nan')):.2f} (shift "
                   f"{c.get('shift_median_f_lo', float('nan')):+.2f} / {c.get('shift_median_f_hi', float('nan')):+.2f})" if "median_f_lo" in c else ""))
    p = s["params"]
    out += (f"; tail C6 {p['tail_c6_mean'] / 1e3:.1f} +- {p['tail_c6_sd'] / 1e3:.1f} eV A^6 [{min(p['tail_c6']) / 1e3:.1f}, {max(p['tail_c6']) / 1e3:.1f}], g "
            f"{p['tail_g_mean']:.2f} +- {p['tail_g_sd']:.2f} [{min(p['tail_g']):.2f}, {max(p['tail_g']):.2f}] (on 2 A {p['g_on_lower_bound']}, on 5 A "
            f"{p['g_on_upper_bound']}), (b) {p['b_mean']:.0f} +- {p['b_sd']:.0f}")
    return out


def sd_interval(n1, n2):
    """95% sampling interval of the ratio of two sample sds (n1 and n2 values) when the true sds are equal: sqrt of F."""
    from scipy.stats import f
    return math.sqrt(f.ppf(0.025, n1 - 1, n2 - 1)), math.sqrt(f.ppf(0.975, n1 - 1, n2 - 1))


def md5(path):
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


def bounds_line(dec):
    b = dec.bounds
    co = dec.hypotheses["co"].extra.get("bound_summary")
    return (f"on a bound of the box: plain {b.get('plain') or 'none'}; tail {b.get('tail') or 'none'}"
            + (" (the tail point's g on its bound: the term is not identified)" if b.get("tail_g_on_bound") else "")
            + (" (the tail point vanished, C6 = 0)" if b.get("tail_point_vanished") else "") + (f"; (iii) {co['text']}" if co else ""))


# --- the parts ------------------------------------------------------------------------------------------------------------
def part_survey(out):
    log("\n4. The current surveys: the acquisition's own placement (simulator runs in child processes; run first, while memory is free)")
    worlds = {"real": None, **{n: TWIN_DIR / f"{n}.h5" for n in TWINS}}
    stored = {}
    for name, path in worlds.items():
        stored[name] = dc.placement_from_current(dc.DATA_PATH if path is None else path)
        note(f"{name}: placement from the stored current (0-0.4 A) {fmt_place(stored[name])} ({stored[name]['seconds']:.1f} s)")
    jobs = [(None, s, dc.SURVEY_PITCH_A, dc.SURVEY_DWELL_S) for s in (1, 2, 3)] + [(None, 1, 1.0, 0.06)]
    jobs += [(worlds[n], 1, dc.SURVEY_PITCH_A, dc.SURVEY_DWELL_S) for n in TWINS] + [(worlds["twin_pyramid_tail"], s, dc.SURVEY_PITCH_A, dc.SURVEY_DWELL_S) for s in (2, 3)]
    surveys = dc.run_surveys(jobs, log=log)
    for sname, sv in surveys.items():
        CHILD_WRITES.update(sv.get("written_files", []))
        world = "real" if sname.startswith("real") else max((n for n in TWINS if sname.startswith(n + "_")), key=len)
        d = dc.placement_difference(sv, stored[world])
        expect = sv["n_pixels"] * sv["pixel_dwell"]
        check(np.isfinite([sv["x"], sv["y"], sv["angle_deg"]]).all() and abs(sv["pass_s"] - sv["settle_s"] - expect) <= 0.02 * expect + 0.5,
              f"{sname}: survey runs: {sv['n_pixels']} pixels on a {sv['pitch']:g} A grid, {sv['pixel_dwell'] * 1e3:g} ms each, seed {sv['seed']}; pass "
              f"{sv['pass_s']:.2f} s simulated (settling {sv['settle_s']:.3f} s; pixels x dwell {expect:.2f} s), calibration {sv['calibration_s']:.2f} s; "
              f"{sv['simulator_compute_s']:.0f} s of computing in a child process (peak {sv['child_peak_mb']:.0f} MB)")
        check(d["distance"] < 0.2 and abs(d["dangle"]) < 1.0,
              f"{sname}: survey placement {fmt_place(sv)} is {d['distance']:.3f} A (dx {d['dx']:+.3f}, dy {d['dy']:+.3f}) and {d['dangle']:+.3f} deg from the "
              f"stored-current one (sanity: within 0.2 A and 1 deg{'; on a twin exact by construction, so it cannot fail' if world != 'real' else ''})")
        sv["difference"] = d
    note("on the real data the survey re-reads the stored current at the closest plane through the simulator, so it reproduces the file's own "
         "z = 0 placement (the study's 'closest plane alone' (9.892, 9.984) 26.88 deg lies 0.052 A from the default); it is the acquisition's way "
         "to place the molecule, not a measure of how wrong the placement is (that is (e), part 1)")
    out["stored"], out["surveys"] = stored, surveys
    gc.collect()
    note(f"peak memory so far {peak_mb():.0f} MB")


def survey(out, world, seed=1, pitch=dc.SURVEY_PITCH_A):
    path = None if world == "real" else TWIN_DIR / f"{world}.h5"
    return out["surveys"][dc.survey_name(path, pitch, seed)]


def part_reproduction(out, n_draws):
    log("\n1. Reproduction on the real full volume (study placement, every 8th pixel, weighted by pixel_noise_hz)")
    inp = dc.input_from_volume()
    with np.load(dc.REFERENCE_PATH) as f:
        same_mask = np.array_equal(inp.mask, f["molecule_mask"])
    check(same_mask, f"the input's own molecule mask (its energy at the closest plane below -20 meV) equals reference.npz's: {int(inp.mask.sum())} pixels")
    stored = out["stored"]["real"]
    study = dc.placement(*STUDY_PLACE, "study R0 (locate_molecule, planes 0-0.4 A)")
    d = dc.placement_difference(stored, study)
    check(d["distance"] < 1e-6 and abs(d["dangle"]) < 1e-6,
          f"placement_from_current gives the study's placement: {fmt_place(stored)}, {d['distance']:.1e} A and {d['dangle']:+.1e} deg from it")
    dec = dc.decompose(inp, stored, log=log, label="real, full stored volume")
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
    ref_of = lambda g: STUDY_CO[(round(g["c6co"] / 1e3), g["gco"])]  # noqa: E731
    worst = max(max(abs(g[k] - ref_of(g)[i]) for i, k in enumerate(("median_f", "deepest_f", "median_0", "deepest_0"))) for g in grid)
    worst_chi2 = max(abs(g["dchi2"] - ref_of(g)[4]) for g in grid)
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
          f"{dg['red_common']:.3f}) = {dg['a']:.2f} against {dg['a_threshold']:g} (study 26.47; both thresholds in-sample on the study's twins)")
    o = dec.offset
    check(close(o["median_a"], STUDY_OFFSET["median_a"], 0.005) and close(o["above_share"], STUDY_OFFSET["above_share"], 0.005),
          f"force minimum above the closest plane over the mask: median {o['median_a']:.3f} A (study 0.72), above on {o['above_share']:.1%} (study 73%), "
          f"90th percentile {o['p90_a']:.2f}, highest {o['max_a']:.2f}")
    check(dec.converged["all"], f"every fit stopped before its evaluation limit ({st.MAX_NFEV}) with a finite chi^2: {dict((k, v) for k, v in dec.converged.items() if k != 'meaning')}")
    note(bounds_line(dec))
    co = dec.hypotheses["co"].extra
    for tol in ("wide", "narrow"):
        for nm in ("median_f", "deepest_f"):
            e = co[tol]["edges"].get(nm)
            if e:
                note(f"(iii) within {co[tol]['tolerance']:g}, {nm}: deep edge {e['deep']['value']:+.1f} from {e['deep']['point']} (metal "
                     f"{e['deep']['metal_bound'] or 'inside its box'}), shallow edge {e['shallow']['value']:+.1f} from {e['shallow']['point']} (metal "
                     f"{e['shallow']['metal_bound'] or 'inside its box'})")
    note("(iii) grid, metal point: " + "; ".join(f"{dc._pt(g)} dchi2 {g['dchi2']:+.1f} metal {g['metal_c6'] / 1e3:.1f} eV A^6 at g {g['metal_g']:.2f}"
                                                 f"{' (' + g['metal_bound'] + ')' if g['metal_bound'] else ''}" for g in co["grid"]))
    sp = dc.spread(dec)
    note(f"(d) spread between hypotheses (i)-(iv) at the force minimum: per pixel median {sp['pixel_width_f_median']:.1f} meV (90th percentile "
         f"{sp['pixel_width_f_p90']:.1f}); medians {dc._rng_txt(sp['median_f'])}, deepest {dc._rng_txt(sp['deepest_f'])}; at the closest plane per pixel "
         f"{sp['pixel_width_0_median']:.1f}, medians {dc._rng_txt(sp['median_0'])}")
    sub = dec.substrate
    note(f"substrate term: {sub['at_closest_plane_10']:.1f} meV at the closest plane with zero energy and force at 10 A (median {sub['at_force_min_10_median']:.1f} "
         f"at the force-minimum heights); {sub['at_closest_plane_30']:.1f} meV with the zero at 30 A (reference.py); conventions, not well depths")
    note("sites at the force minimum, (i) | (ii) | (iii) best | (iv) | (v): " + "; ".join(
        f"{k} " + " | ".join(f"{dec.hypotheses[h].stats['sites_f'][k]:.1f}" for h in HKEYS) for k in dc.SITES))
    note("(iii) site ranges over the fits within 185: " + "; ".join(f"{k} {dc._rng_txt(v)}" for k, v in co["wide"]["sites_f"].items()))
    m = dec.mask
    dv = (dec.hypotheses["point_apex"].apex_f - dec.hypotheses["molecule"].apex_f)[m]
    note(f"(v) bounds the medians and deepest values; per pixel (iv) is deeper than (v) on {np.mean(dv < 0):.1%} of the mask, by up to {-dv.min():.2f} meV "
         "(its tip-body term is slightly positive there after the corner-mean subtraction)")
    note(f"closest-plane caveat: {dc.CLOSEST_PLANE_CAVEAT}")
    note(f"(iv) with freer bodies (cited): {dc.FREER_BODIES['text']}")
    # (iii) and the metal gap's lower bound
    log("   (iii) with the metal gap's lower bound raised (the study's is 1.5 A; a metal-C-O geometry puts the metal about 2.5-3 A above the O):")
    gap = dc.co_gap_sensitivity(inp, dec, log=log)
    for gl in ("2.5", "3"):
        g = gap[gl]
        note(f"(iii) metal gap {gl}-5 A: within 185 {g['wide']['n']} of 12, median {dc._rng_txt(g['wide']['median_f'])}, deepest {dc._rng_txt(g['wide']['deepest_f'])} "
             f"(closest plane {dc._rng_txt(g['wide']['median_0'])} / {dc._rng_txt(g['wide']['deepest_0'])}); within 11.8 {g['narrow']['n']}: median "
             f"{dc._rng_txt(g['narrow']['median_f'])}, deepest {dc._rng_txt(g['narrow']['deepest_f'])}; metal on a bound in {g['on_bound']} of 12")
    # (a) from the data: the study's sub-grids, recomputed
    log("   (a) the study's 16 disjoint pixel sub-grids (R5e), recomputed:")
    sg = dc.subgrid_spread(inp, dec, log=log)
    fs = sg["first_subgrid"]
    check(abs(fs["plain_chi2"] / fs["base_plain_chi2"] - 1) < 1e-8 and abs(fs["tail_chi2"] / fs["base_tail_chi2"] - 1) < 1e-8,
          f"the (0, 0) sub-grid, refitted from the study's R5e starts, returns the base fits: chi^2 {fs['plain_chi2']:.4f} / {fs['tail_chi2']:.4f}")
    got = dict(plain_median_f=(sg["plain"]["mean_median_f"], sg["plain"]["median_f"]), point_apex_median_f=(sg["point_apex"]["mean_median_f"], sg["point_apex"]["median_f"]),
               point_body_median_f=(sg["point_body"]["mean_median_f"], sg["point_body"]["median_f"]), b=(sg["params"]["b_mean"], sg["params"]["b_sd"]),
               c6=(sg["params"]["tail_c6_mean"] / 1e3, sg["params"]["tail_c6_sd"] / 1e3), g=(sg["params"]["tail_g_mean"], sg["params"]["tail_g_sd"]))
    bad = [k for k, (mu, sd, dp) in STUDY_R5E.items() if abs(got[k][0] - mu) > 0.55 * 10.0 ** -dp or abs(got[k][1] - sd) > 0.55 * 10.0 ** -dp]
    check(not bad, "R5e reproduced to REAL_FINDINGS' printed digits (within half a unit of the last; mean +- sd over 16 sub-grids): " + ", ".join(
        f"{k} {got[k][0]:.{STUDY_R5E[k][2] + 1}f} +- {got[k][1]:.{STUDY_R5E[k][2] + 1}f} (study {STUDY_R5E[k][0]} +- {STUDY_R5E[k][1]})" for k in STUDY_R5E)
        + (f"; mismatched: {bad}" if bad else ""))
    note(f"sub-grid sd of the deepest pixel at the force minimum: (iv) {sg['point_apex']['deepest_f']:.2f} meV (the previously held constant was 0.88, "
         f"not printed in REAL_FINDINGS), (i) {sg['plain']['deepest_f']:.2f}, (ii) {sg['point_body']['deepest_f']:.2f}; per pixel (fit part) (i) "
         f"{sg['plain']['pixel_sd_apex_f_median']:.2f}, (ii) {sg['point_body']['pixel_sd_apex_f_median']:.2f}, (iv) {sg['point_apex']['pixel_sd_apex_f_median']:.2f}")
    # (a) bootstrap
    log(f"   (a) bootstrap, {n_draws} draws (the real file's 'planes' noise on the whole lattice; refits warm; all 12 CO points refitted, set recomputed):")
    stat = dc.statistical_errors(inp, dec, n_draws=n_draws, log=log)
    note("(a) bootstrap sd over the draws (meV): " + stat_line(stat))
    lo95, hi95 = sd_interval(n_draws, 16)
    rat = {f"{SHORT[k]} median": stat[k]["fit_median_f"] / sg[k]["median_f"] for k in ("plain", "point_body", "point_apex")}
    rat["(iv) deepest"] = stat["point_apex"]["fit_deepest_f"] / sg["point_apex"]["deepest_f"]
    rat.update({"C6": stat["params"]["tail_c6_sd"] / sg["params"]["tail_c6_sd"], "g": stat["params"]["tail_g_sd"] / sg["params"]["tail_g_sd"],
                "(b)": stat["params"]["b_sd"] / sg["params"]["b_sd"]})
    rat_pix = {SHORT[k]: stat[k]["pixel_sd_fit_f_median"] / sg[k]["pixel_sd_fit_f_median"] for k in ("plain", "point_body", "point_apex")}
    note("(a) bootstrap (fit part) / sub-grid spread on the real data: " + ", ".join(f"{k} {v:.2f}" for k, v in rat.items()) + "; per pixel "
         + ", ".join(f"{k} {v:.2f}" for k, v in rat_pix.items()) + f" (95% sampling interval of one ratio if equal: {lo95:.2f}-{hi95:.2f}). The bootstrap's "
         "'planes' noise is white across the surface at pixel_noise_hz; the real noise is laterally correlated and 1.2-1.3x larger above 6 A (R4), and "
         "the sub-grids also hold aliasing of the structure: on the real data the bootstrap is a lower bound and the sub-grid spread the number to quote "
         "for the fit part. Not a calibration.")
    note(f"(a) the deepest pixels are biased deeper under noise (an extreme value): (v) deepest mean over draws {stat['molecule']['mean_deepest_f']:.1f} "
         f"against {dec.hypotheses['molecule'].stats['deepest_f']:.1f}; (iv) {stat['point_apex']['mean_deepest_f']:.1f} against "
         f"{dec.hypotheses['point_apex'].stats['deepest_f']:.1f}")
    # (e) placement
    log("   (e) placement: the fits redone at each of locate_molecule's variant placements of the stored current:")
    var = dc.placement_variants(inp.data_path)
    note(f"locate_molecule.placement_spread: {len(var['variants'])} variants in {var['seconds']:.0f} s; full ranges: " + "; ".join(
        f"{g} x {v['x']:.3f} y {v['y']:.3f} A, angle {v['angle_deg']:.2f} deg" for g, v in var["groups"].items()))
    pe = dc.placement_errors(inp, dec, var["variants"], log=log)
    pe["groups_locate"] = var["groups"]
    for g, s_ in list(pe["by_group"].items()) + [("all", pe["all"])]:
        note(f"(e) placement, {g}: largest change at the force minimum per hypothesis, rms per pixel / |median shift| / |deepest shift| (meV): " + "; ".join(
            f"{SHORT[k]} {v['max_rms_f']:.2f} / {v['max_abs_d_median_f']:.2f} / {v['max_abs_d_deepest_f']:.2f}" for k, v in s_.items()))
    note(f"(e) the tail fit's chi^2 at the variants against the default placement's: {dc._rng_txt(pe['dchi2_tail_range'])} (largest offset "
         f"{pe['max_distance']:.3f} A, {pe['max_dangle']:.2f} deg)")
    out.update(real_input=inp, real=dec, real_stat=stat, real_subgrid=sg, real_gap=gap, real_placement=pe)


def part_twins(out, n_noisy):
    log("\n2. Twins: the study's twin numbers from the truth, then the stored (noise-free) volumes as piece 9 sees them")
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
        inp = dc.input_from_volume(TWIN_DIR / f"{name}.h5")
        place = out["stored"][name]
        d = dc.placement_difference(place, true_place)
        check(d["distance"] < 0.01 and abs(d["dangle"]) < 0.1, f"{name}: placement from the stored current {fmt_place(place)}, {d['distance']:.1e} A and "
              f"{d['dangle']:+.1e} deg from the true one (sanity: noise-free D4h current from the generator's own template, exact by construction)")
        dec = dc.decompose(inp, place, log=log, label=f"{name}, stored volume (noise-free)")
        log(dc.report(dec))
        note(f"{name}: weights: {inp.notes.get('sigma')}")
        check(dec.converged["all"], f"{name}: every fit stopped before its evaluation limit")
        note(f"{name}: {bounds_line(dec)}")
        te = dc.truth_errors(dec, truth)
        note(f"{name}, NOISE-FREE stored volume: apex error against the truth (Truth 'apex_total', reference convention), rms and bias at the force minimum "
             f"(closest plane in brackets), meV: " + truth_line(te))
        note(f"{name}, noise-free: true apex median {te['true_median_f']:+.1f}, deepest {te['true_deepest_f']:+.1f} at the force minimum; share of the mask's "
             f"pixels whose true apex lies inside the hypotheses' envelope ((i), (ii), (iv) and the CO fits within 185): {te['inside_envelope_wide_f']:.1%} at "
             f"the force minimum, {te['inside_envelope_wide_0']:.1%} at the closest plane (within 11.8: {te['inside_envelope_narrow_f']:.1%}); between (iv) and "
             f"(i) alone: {te['inside_iv_i_f']:.1%} / {te['inside_iv_i_0']:.1%}")
        dg = dec.diagnostics
        note(f"{name}: (b) {dg['b']:.1f} ({'fires' if dg['b_fires'] else 'silent'}), (a) {dg['a']:.1f} ({'fires' if dg['a_fires'] else 'silent'}); "
             f"noise-free, so chi^2 is misfit only; tail C6 {dec.tail.p[5] / 1e3:.1f} eV A^6 at g {dec.tail.p[6]:.2f} A")
        if name == "twin_sphere":
            check(te["plain"]["rms_f"] < 0.5 and te["plain"]["rms_0"] < 0.5,
                  f"twin_sphere: the plain split recovers the true apex: {te['plain']['rms_f']:.3f} meV rms at the force minimum, {te['plain']['rms_0']:.3f} "
                  "at the closest plane (sanity; the 0.5 threshold was set after seeing 0.34 / 0.41)")
        if name == "twin_pyramid_tail":
            note(f"twin_pyramid_tail: the plain split at the closest plane from the stored volume misses by {te['plain']['rms_0']:.2f} meV rms (the study's "
                 f"49.65 is reproduced exactly above from the truth; the stored volume adds the file's interpolation, the substrate tilt and the real-noise "
                 f"weights)")
        rec = dict(truth_noise_free=te, placement_difference=d, seconds=None, summary=dc.summary(dec), bounds=dec.bounds)
        if name == "twin_pyramid_tail" and n_noisy:
            rec["noisy"] = twin_noise(inp, dec, truth, place, n_noisy)
        rec["seconds"] = time.time() - t0
        dec.release()
        out["twins"][name] = dict(dec=dec, truth=truth, place=place, record=rec, input=None)
        del inp
        gc.collect()
        note(f"{name}: {time.time() - t0:.0f} s; peak memory so far {peak_mb():.0f} MB")
    cov = {n: out["twins"][n]["record"]["truth_noise_free"] for n in TWINS}
    log("  GATE 3 (reported, not a check): NOT MET. Share of the mask's pixels whose true apex lies inside the hypotheses' envelope at the force "
        "minimum, noise-free stored volumes: " + "; ".join(f"{n} {cov[n]['inside_envelope_wide_f']:.1%} (closest plane {cov[n]['inside_envelope_wide_0']:.1%})"
                                                          for n in TWINS)
        + (f"; twin_pyramid_tail under real-level noise: {out['twins']['twin_pyramid_tail']['record']['noisy']['inside_text']}"
           if "noisy" in out["twins"]["twin_pyramid_tail"]["record"] else "") + ". No band is validated.")


def twin_noise(inp, dec, truth, place, n, n_cold=2, n_boot=8):
    """twin_pyramid_tail at the real noise level: n noisy versions ('planes', the bootstrap's own model), refitted warm (all 12
    CO points, set recomputed), each against the truth; n_cold of them also decomposed cold (warm = cold?); the bootstrap
    around the first noisy version's own cold decomposition against the spread over the n versions."""
    log(f"   twin_pyramid_tail under real-level noise: {n} noisy versions ('planes' noise at the real file's level), refitted, each against the truth")
    rng = np.random.default_rng(777)
    acc = dc.Draws(dec)
    rows, cold_rows = [], []
    noisy0 = dec_n0 = None
    t0 = time.time()
    for i in range(n):
        noisy = dc._resample_volume(inp, rng)
        r = dc.refit(dec, noisy, co="all")
        acc.add(r)
        te = dc.truth_errors(r, truth)
        g, c6 = float(r["tail_p"][6]), float(r["tail_p"][5])
        mode = "g 2 A (lower bound)" if g <= st.TAIL_LO[1] + 1e-3 else ("g 5 A (upper bound)" if g >= st.TAIL_HI[1] - 1e-3 else "g inside")
        med = {k: float(np.median(r[k]["apex_f"][r["mask"]])) for k in ("plain", "point_body", "point_apex")}
        row = dict(i=i, c6=c6, g=g, mode=mode, b=r["b"], medians_f=med, truth={k: dict(rms_f=te[k]["rms_f"], bias_f=te[k]["bias_f"]) for k in HKEYS},
                   co_status=te["co"]["status"], inside_envelope_f=te["inside_envelope_wide_f"], inside_iv_i_f=te["inside_iv_i_f"],
                   true_median_f=te["true_median_f"])
        rows.append(row)
        log(f"      noisy {i + 1}/{n}: tail C6 {c6 / 1e3:.1f} at g {g:.2f} ({mode}); (b) {r['b']:.0f}; (iv) median {med['point_apex']:+.1f} (truth "
            f"{te['true_median_f']:+.1f}); (iv) {te['point_apex']['rms_f']:.1f} rms / {te['point_apex']['bias_f']:+.1f}; (iii) {te['co']['status'][:8]} "
            f"{te['co']['rms_f']:.1f}; inside {te['inside_envelope_wide_f']:.1%} ({time.time() - t0:.0f} s)")
        if i < n_cold:
            dcold = dc.decompose(noisy, place, co_grid=None)
            diff = {k: dcold.hypotheses[k].stats["median_f"] - med[k] for k in med}
            cold_rows.append(dict(i=i, diff=diff, a=dcold.diagnostics["a"], b=dcold.diagnostics["b"], c6=float(dcold.tail.p[5]), g=float(dcold.tail.p[6])))
            if i == 0:
                noisy0, dec_n0 = noisy, dcold
            else:
                dcold.release()
                del dcold
        del r
        if i > 0:
            del noisy
        gc.collect()
    worst = max(abs(v) for c in cold_rows for v in c["diff"].values())
    check(worst < 0.05, f"twin_pyramid_tail, noisy: a cold decompose() of {len(cold_rows)} noisy versions gives the warm refit's medians of (i), (ii), (iv): "
          f"largest difference {worst:.3f} meV (accepted 0.05); tail modes cold " + ", ".join(f"g {c['g']:.2f}" for c in cold_rows)
          + "; (a) " + ", ".join(f"{c['a']:.0f}" for c in cold_rows))
    true = acc.result(method="noisy versions of the noise-free twin ('planes' noise), warm refits", seconds=time.time() - t0)
    modes = {}
    for row in rows:
        modes.setdefault(row["mode"], []).append(row)
    per_mode = {}
    for mname, rs in modes.items():
        per_mode[mname] = dict(n=len(rs), c6=dc._range(r_["c6"] for r_ in rs), b=dc._range(r_["b"] for r_ in rs),
                               truth_rms_f={k: float(np.nanmean([r_["truth"][k]["rms_f"] for r_ in rs])) for k in HKEYS
                                            if any(np.isfinite(r_["truth"][k]["rms_f"]) for r_ in rs)},
                               truth_bias_f={k: float(np.nanmean([r_["truth"][k]["bias_f"] for r_ in rs])) for k in HKEYS
                                             if any(np.isfinite(r_["truth"][k]["bias_f"]) for r_ in rs)},
                               co_accepted_draws=sum(1 for r_ in rs if np.isfinite(r_["truth"]["co"]["rms_f"])),
                               iv_median_f=dc._range(r_["medians_f"]["point_apex"] for r_ in rs),
                               inside_envelope_f=dc._range(r_["inside_envelope_f"] for r_ in rs), inside_iv_i_f=dc._range(r_["inside_iv_i_f"] for r_ in rs),
                               co_status=sorted({r_["co_status"].split(":")[0] for r_ in rs}))
    for mname, pm_ in per_mode.items():
        note(f"twin_pyramid_tail, noisy, {pm_['n']} of {n} draws with the tail point at {mname}: C6 {dc._rng_txt([v / 1e3 for v in pm_['c6']])} eV A^6, "
             f"(b) {dc._rng_txt(pm_['b'])}; mean truth error rms / bias at the force minimum: " + "; ".join(
                 f"{SHORT[k]} {pm_['truth_rms_f'][k]:.1f} / {pm_['truth_bias_f'][k]:+.1f}" for k in pm_["truth_rms_f"])
             + f"; (iv) median {dc._rng_txt(pm_['iv_median_f'])}; truth inside the envelope {pm_['inside_envelope_f'][0]:.1%}-{pm_['inside_envelope_f'][1]:.1%}; "
             f"(iii) {', '.join(pm_['co_status'])}")
    note(f"twin_pyramid_tail, noisy: (b) fires in {sum(r_['b'] > dc.TOL_NARROW for r_ in rows)} of {n} draws in every mode, so (b) does not tell the "
         f"modes apart; the noise-free stored volume sits in the g 5 A mode; the real full volume's tail fit is inside its bounds and unimodal over its "
         f"bootstrap (part 1)")
    note("twin_pyramid_tail, noisy, spread over the versions (meV): " + stat_line(true))
    # the bootstrap around the first noisy version's own decomposition
    log(f"   the bootstrap around noisy version 1's own cold decomposition ({n_boot} draws), against the spread over the {n} versions:")
    boot = dc.statistical_errors(noisy0, dec_n0, n_draws=n_boot, seed=999, co="none", log=log)
    lo95, hi95 = sd_interval(n_boot, n)
    keys = ("plain", "point_body", "point_apex", "molecule")
    rat = {k: boot[k]["median_f"] / true[k]["median_f"] for k in keys}
    pix = {k: boot[k]["pixel_sd_apex_f_median"] / true[k]["pixel_sd_apex_f_median"] for k in keys}
    note("the bootstrap is self-consistent under the planes model (it tests the procedure, not the real noise): bootstrap sd / spread over the noisy "
         "versions, median at the force minimum: " + ", ".join(f"{SHORT[k]} {v:.2f}" for k, v in rat.items()) + "; per pixel: "
         + ", ".join(f"{SHORT[k]} {v:.2f}" for k, v in pix.items()) + f" (95% sampling interval of one ratio if equal: {lo95:.2f}-{hi95:.2f}); bootstrap "
         "mean shifts from its base: " + ", ".join(f"{SHORT[k]} {boot[k]['shift_median_f']:+.2f}" for k in keys)
         + f"; base tail g {dec_n0.tail.p[6]:.2f}; bootstrap g on its bounds: {boot['params']['g_on_lower_bound']} at 2 A, {boot['params']['g_on_upper_bound']} at 5 A")
    inside = [r_["inside_envelope_f"] for r_ in rows]
    text = (f"{np.mean(inside):.1%} on average over {n} noisy versions (range {min(inside):.1%}-{max(inside):.1%}; by mode: "
            + ", ".join(f"{m_} {p['inside_envelope_f'][0]:.0%}-{p['inside_envelope_f'][1]:.0%}" for m_, p in per_mode.items()) + ")")
    dec_n0.release()
    del noisy0, dec_n0
    gc.collect()
    return dict(draws=rows, per_mode=per_mode, cold=cold_rows, spread=dc._strip(true), bootstrap=dc._strip(boot), ratio_median=rat, ratio_pixel=pix,
                ratio_interval_95=[lo95, hi95], inside_text=text,
                note="noisy versions of the noise-free stored twin with the bootstrap's own 'planes' noise at the real file's level; truth errors per draw "
                     "at the draw's own force minimum and mask")


def independent_check(lab, seed, rin, dec, rec):
    """The real 163 s run (seed 1, survey placement): its (v), (i) and (iv) recomputed without decompose's maps (my own sphere
    sums and reference convention, from the run's own frequency shift and the decomposition's fitted parameters)."""
    if not (lab == "163s" and seed == 1):
        return
    from twin import place_molecule
    from twin import TwinSpec
    mol = rin.df - rin.substrate_df
    e_ind, f_ind = mol @ rin.to_energy.T, mol @ rin.to_force.T
    check(np.max(np.abs(e_ind - rin.energy)) == 0.0 and np.max(np.abs(f_ind - rin.force)) == 0.0,
          "real 163 s run: the input's molecule-specific energy and force are its own frequency shift converted ((df - substrate) @ to_energy.T, to_force.T)")
    kmin = np.argmin(f_ind, axis=2)
    mol0, molf = e_ind[:, :, 0], np.take_along_axis(e_ind, kmin[:, :, None], 2)[:, :, 0]
    mask = mol0 < -20.0
    pl = dec.placement
    atoms = place_molecule(TwinSpec(name="real", molecule_x=pl["x"], molecule_y=pl["y"], molecule_angle_deg=pl["angle_deg"])).xyz
    ax_, ay_, za0 = atoms[:, 0], atoms[:, 1], atoms[0, 2]
    x, y, z, cm = rin.x, rin.y, rin.z, rin.corner_mask
    YY, XX = np.meshgrid(y, x, indexing="ij")
    zf = z[kmin]

    def u_sphere(p, X, Y, Z):
        K, R, h0, ox, oy = p
        t = Z + h0 + R - za0
        dx, dy = X[None, :] - ax_[:, None] + ox, Y[None, :] - ay_[:, None] + oy
        return -K * np.sum((dx * dx + dy * dy + (t * t - R * R)[None, :]) ** -3.0, axis=0)

    def ref_conv(p, X, Y, Z):
        zt, h = z[-1], 1e-4
        Zt = np.full_like(Z, zt)
        f10 = -(u_sphere(p, X, Y, Zt + h) - u_sphere(p, X, Y, Zt - h)) / (2 * h)
        return u_sphere(p, X, Y, Z) - u_sphere(p, X, Y, Zt) - f10 * (zt - Z)

    def body(p):
        X, Y = XX.ravel(), YY.ravel()
        e0 = ref_conv(p, X, Y, np.zeros(X.size)).reshape(XX.shape)
        ef = ref_conv(p, X, Y, zf.ravel().astype(float)).reshape(XX.shape)
        cy, cx = np.nonzero(cm)
        cmean = np.array([ref_conv(p, x[cx], y[cy], np.full(cx.size, zk)).mean() for zk in z])
        return e0 - cmean[0], ef - cmean[kmin]

    worst = 0.0
    parts = []
    for key, p5 in (("plain", dec.plain.p[:5]), ("point_apex", dec.tail.p[:5]), ("molecule", None)):
        if p5 is None:
            af, a0 = molf, mol0
        else:
            b0, bf = body(np.asarray(p5, float))
            af, a0 = molf - bf, mol0 - b0
        s = dec.hypotheses[key].stats
        mine = (float(np.median(af[mask])), float(af[mask].min()), float(np.median(a0[mask])), float(a0[mask].min()))
        worst = max(worst, max(abs(a - b) for a, b in zip(mine, (s["median_f"], s["deepest_f"], s["median_0"], s["deepest_0"]))))
        parts.append(f"{SHORT[key]} {mine[0]:+.3f} / {mine[1]:+.3f}")
    check(worst < 1e-3 and np.array_equal(mask, dec.mask) and np.array_equal(kmin, dec.kmin),
          f"real 163 s run, recomputed independently (own sphere sums and convention; the run's own mask and force minimum): " + "; ".join(parts)
          + f" (median / deepest at the force minimum); largest difference from decompose's {worst:.1e} meV")


def part_end_to_end(out, n_draws):
    log("\n3. End to end: cached lateral-model runs, rebuilt from their saved columns (no simulator, nothing written to the cache), each at its own "
        "survey placement")
    out["runs"] = {}
    worlds = [("real", out["real"], None)] + [(n, out["twins"][n]["dec"], out["twins"][n]["truth"]) for n in TWINS]
    for world, full, truth in worlds:
        t0 = time.time()
        case = CASE_OF[world]
        seeds = SEEDS[world]
        sv = {s: survey(out, world, s) for s in set(seeds["163s"]) | set(seeds["578s"])}
        runs = dc.decompose_runs(case, full, out["stored"][world], sv, runs=RUNS, seeds=seeds, stored_too=(1,) if world == "real" else (),
                                 truth=truth, n_draws=n_draws if world == "real" else 0, inspect=independent_check if world == "real" else None, log=log)
        for lab, _, _ in RUNS:
            for seed in seeds[lab]:
                rec = runs[lab].get(seed)
                if rec is None:
                    check(False, f"{case}, {lab}, seed {seed}: not cached with its columns; not run here (benchmark not called)")
                    continue
                dec = rec["dec"]
                tag = f"{case}, {lab} seed {seed}"
                ds = rec["rebuilt_score_mev"] - rec["recorded_score_mev"]
                check(abs(ds) < 1e-3, f"{tag} ({rec['time_s']:.1f} s + survey pass {rec['survey_pass_s']:.1f} s = {rec['total_s']:.1f} s; key {rec['key']}): the "
                      f"rebuilt estimate scores {rec['rebuilt_score_mev']:.4f} meV, as cached ({rec['recorded_score_mev']:.4f}; difference {ds:+.1e}, accepted "
                      "1e-3; the cause of differences above 1e-9 is not established)")
                check(dec.converged["all"] and all(np.isfinite(dec.hypotheses[k].stats["median_f"]) for k in dc.STAT_KEYS),
                      f"{tag}: the decomposition stops before its evaluation limit with finite values; tail C6 {dec.tail.p[5] / 1e3:.1f} eV A^6 at g "
                      f"{dec.tail.p[6]:.2f} A, (b) {dec.diagnostics['b']:.1f}, (a) {dec.diagnostics['a']:.1f} (neither calibrated on an estimate)")
                note(f"{tag}: {bounds_line(dec)}")
                s_ = {k: dec.hypotheses[k].stats for k in dc.STAT_KEYS}
                co = dec.hypotheses["co"].extra
                note(f"{tag}: " + "; ".join(f"{SHORT[k]} {s_[k]['median_f']:+.1f} / {s_[k]['deepest_f']:+.1f} ({s_[k]['median_0']:+.1f} / {s_[k]['deepest_0']:+.1f})"
                                            for k in ("plain", "point_body", "point_apex", "molecule"))
                     + f"; (iii) {dec.co_status}, within 185 {co['wide']['n']} of 12 (uncalibrated tolerance on an acquisition): median "
                       f"{dc._rng_txt(co['wide']['median_f'])}, deepest {dc._rng_txt(co['wide']['deepest_f'])}; within 11.8 {co['narrow']['n']}: "
                       f"{dc._rng_txt(co['narrow']['median_f'])}")
                c = rec["end_to_end"]
                note(f"{tag}: (b) end to end (survey placement) minus the full volume, at each one's own force minimum (agreeing on {c['kmin_agreement']:.0%} "
                     f"of the mask), meV: " + cmp_line(c))
                sel = c["co"].get("selection")
                if sel:
                    note(f"{tag}: (iii) selection: best {sel['best_a']} (full volume {sel['best_b']}); within 185 {len(sel['a_accepted'])} (full "
                         f"{len(sel['b_accepted'])}); best minus best {sel['best_minus_best']['rms_f']:.1f} rms (a change of selection, not an acquisition "
                         f"error); per point accepted on either side: " + ", ".join(
                             f"{dc._pt(dict(c6co=p['point'][0], gco=p['point'][1]))} {p['rms_f']:.1f}" for p in c["co"]["per_point"]))
                if "acquisition_only" in rec:
                    note(f"{tag}: (b) acquisition only (stored-current placement on both sides): " + cmp_line(rec["acquisition_only"]))
                    note(f"{tag}: survey placement minus stored placement on this run: " + cmp_line(rec["survey_vs_stored"]))
                if "truth" in rec:
                    te = rec["truth"]
                    note(f"{tag}: against the truth, rms and bias at the force minimum (closest plane): " + truth_line(te))
                    note(f"{tag}: truth inside the envelope (185): {te['inside_envelope_wide_f']:.1%} at the force minimum; between (iv) and (i): "
                         f"{te['inside_iv_i_f']:.1%}")
                if "statistical" in rec:
                    stt = rec["statistical"]
                    note(f"{tag}: (a) bootstrap (columns redrawn and rebuilt; uncalibrated): " + stat_line(stt))
                    note(f"{tag}: the bootstrap is not centred on the estimate: (iv) median {dec.hypotheses['point_apex'].stats['median_f']:+.2f}, draws "
                         f"{stt['point_apex']['mean_median_f']:+.2f} on average [{stt['point_apex']['lo_median_f']:+.1f}, {stt['point_apex']['hi_median_f']:+.1f}]; "
                         f"(i) {dec.hypotheses['plain'].stats['median_f']:+.2f} against {stt['plain']['mean_median_f']:+.2f}; at the closest plane (iv) "
                         f"{dec.hypotheses['point_apex'].stats['median_0']:+.1f} against {stt['point_apex']['mean_median_0']:+.1f}")
        reps = {lab: dc.repeated_summary([runs[lab].get(s) for s in seeds[lab]], full) for lab, _, _ in RUNS}
        for lab, rep in reps.items():
            if rep is None:
                continue
            note(f"{case}, {lab}: REPEATED acquisitions, seeds {rep['seeds']} (each at its own survey placement): per hypothesis the median at the force "
                 "minimum per seed, sd over seeds, per-pixel sd over seeds (median over the mask), end-to-end rms per seed: " + "; ".join(
                     f"{SHORT[k]} {', '.join(f'{v:+.1f}' for v in rep[k]['median_f'])} (sd {rep[k]['median_f_sd']:.2f}; per pixel {rep[k]['pixel_sd_f_median']:.2f}; "
                     f"rms {', '.join(f'{v:.1f}' for v in rep[k]['end_to_end_rms_f'])})" for k in HKEYS if k in rep)
                 + f"; tail C6 {', '.join(f'{v / 1e3:.1f}' for v in rep['tail']['c6'])} at g {', '.join(f'{v:.2f}' for v in rep['tail']['g'])}; (iii) best "
                   f"{rep['co_best']}, n within 185 {rep['co_n_within_185']}")
        if world == "real" and n_draws and runs["163s"].get(1) and reps.get("163s"):
            stt, rep = runs["163s"][1]["statistical"], reps["163s"]
            note("real, 163 s: the bootstrap against the repeated acquisitions (sd of the median at the force minimum; per pixel): " + "; ".join(
                f"{SHORT[k]} {stt[k]['median_f']:.2f} vs {rep[k]['median_f_sd']:.2f}; {stt[k]['pixel_sd_apex_f_median']:.2f} vs {rep[k]['pixel_sd_f_median']:.2f}"
                for k in ("plain", "point_body", "point_apex", "molecule"))
                + f" ({len(rep['seeds'])} seeds: each sd known to about +-{100 / math.sqrt(2 * (len(rep['seeds']) - 1)):.0f}%)")
        out["runs"][world] = dict(runs=runs, repeated=reps)
        gc.collect()
        note(f"{case}: {time.time() - t0:.0f} s; peak memory so far {peak_mb():.0f} MB")


def part_survey_effect(out):
    log("\n4b. How far the survey placement moves each hypothesis's apex (full stored volumes)")
    eff = {}
    for name in ("real", "twin_pyramid_tail"):
        full = out["real"] if name == "real" else out["twins"][name]["dec"]
        inp = out["real_input"] if name == "real" else dc.input_from_volume(TWIN_DIR / f"{name}.h5")
        sv = survey(out, name, 1)
        e, dec = dc.survey_effect(inp, full, sv, log=log)
        check(dec.converged["all"], f"{name}: the decomposition at the survey placement stops before its evaluation limit ({e['difference']['distance']:.3f} A, "
              f"{e['difference']['dangle']:+.3f} deg from the stored-current placement; survey pass {sv['pass_s']:.1f} s simulated)"
              + (" (sanity: on a twin the survey placement is exact by construction)" if name != "real" else ""))
        note(f"{name}: apex at the survey placement minus at the stored-current placement, force minimum (meV): " + cmp_line(e["compare"]))
        note(f"{name}: tail fit at the survey placement C6 {e['tail_p'][5] / 1e3:.1f} eV A^6 at g {e['tail_p'][6]:.2f} A, (b) {e['diagnostics']['b']:.1f} "
             f"(stored: {full.tail.p[5] / 1e3:.1f} at {full.tail.p[6]:.2f}, (b) {full.diagnostics['b']:.1f})")
        eff[name] = e
        if name != "real":
            del inp
        gc.collect()
    out["survey_effect"] = eff


def part_deliverables(out):
    log("\n5. Deliverables and integrity")
    runs = out["runs"]["real"]["runs"]
    reps = out["runs"]["real"]["repeated"]
    tw = out["twins"]
    model_error = dict(study=dc.MODEL_ERROR_TWINS,
                       twins_noise_free={n: {k: dict(rms_f=tw[n]["record"]["truth_noise_free"][k]["rms_f"], bias_f=tw[n]["record"]["truth_noise_free"][k]["bias_f"],
                                                     status=tw[n]["record"]["truth_noise_free"][k].get("status")) for k in HKEYS} for n in TWINS},
                       twin_pyramid_tail_noisy=tw["twin_pyramid_tail"]["record"].get("noisy", {}).get("per_mode"),
                       note=("measured on the twins (noise-free stored volumes, and twin_pyramid_tail at real-level noise, where the tail fit is "
                             "bimodal and (b) does not tell the modes apart); no twin in the real regime exists"))
    paths = dc.save_real(out["real"], out["real_stat"], out["real_subgrid"], out["real_placement"], out["real_gap"], runs, reps,
                         out["survey_effect"]["real"], model_error=model_error)
    twins = {}
    for name in TWINS:
        rec = dict(tw[name]["record"])
        rec["end_to_end"] = {lab: {str(s): {k: v for k, v in r.items() if k not in ("dec", "dec_stored")} for s, r in out["runs"][name]["runs"][lab].items()
                                   if r is not None} for lab, _, _ in RUNS}
        rec["repeated"] = out["runs"][name]["repeated"]
        twins[name] = rec
    tj = dc.OUT_DIR / "twins.json"
    tj.write_text(json.dumps(dc._jsonable(dict(twins=dc._strip(twins), survey_effect_twin_pyramid_tail=dc._strip(out["survey_effect"].get("twin_pyramid_tail")),
                                                 gate3=dc.GATE3, gate3_met=False,
                                                 note="truth errors labelled noise_free are from the noise-free stored twins; twin_pyramid_tail.noisy holds "
                                                      "real-level noise draws. Nothing here is a validated band.")), indent=1, allow_nan=False, default=str))
    paths.append(tj)
    total = sum(p.stat().st_size for p in dc.OUT_DIR.glob("*"))
    check(all(Path(p).exists() for p in paths) and total < 50e6,
          f"written: {', '.join(os.path.relpath(p, PROJECT) for p in paths)}; data/derived/decomposition/ holds {total / 1e6:.1f} MB (limit 50)")
    js = json.loads((dc.OUT_DIR / "real.json").read_text())
    hyp_ok = set(js["hypotheses"]) == {k for k, _, _ in dc.HYPOTHESES} and all(isinstance(h.get("assumption"), str) and len(h["assumption"]) > 40
                                                                                   for h in js["hypotheses"].values())
    err = js.get("errors", {})
    missing = [k for k in dc.ERROR_KEYS if not err.get(k)]
    check(hyp_ok and not missing and set(err) == set(dc.ERROR_KEYS),
          f"(format) real.json: every hypothesis with a non-empty assumption; errors holds every component, non-empty: {', '.join(dc.ERROR_KEYS)}"
          + (f"; missing or empty: {missing}" if missing else ""))
    a163 = err.get("acquisition_163s") or {}
    a578 = err.get("acquisition_578s") or {}
    check(a163.get("end_to_end", {}).get("co", {}).get("status", "").startswith("at the reference's best grid point") and a163.get("acquisition_only")
          and all(set(a.get("hypotheses", {})) == {k for k, _, _ in dc.HYPOTHESES} for a in (a163, a578))
          and a163.get("total_s", 0) > a163.get("time_s", 1e9) and js.get("validated_band") is False and js.get("gate3_met") is False,
          f"(format) real.json: (b) for (iii) at a fixed grid point; the 163 s run's end-to-end time {a163.get('total_s', float('nan')):.1f} s = run "
          f"{a163.get('time_s', float('nan')):.1f} + survey pass {a163.get('survey_pass_s') or float('nan'):.1f}; acquisition-only part present; the 163 s and 578 s "
          "runs' own values per hypothesis present; validated_band and gate3_met false")
    fj = json.loads((dc.OUT_DIR / "real_fast_163s.json").read_text())
    check(set(dc.RUN_ERROR_KEYS) <= set(fj.get("errors", {})) and all(fj["errors"].get(k) for k in dc.RUN_ERROR_KEYS),
          f"(format) real_fast_163s.json: errors holds {', '.join(dc.RUN_ERROR_KEYS)}, non-empty")


def part_integrity():
    m = md5(PROJECT / "ps35" / "study_apex_tail.py")
    check(m == STUDY_MD5, f"ps35/study_apex_tail.py unchanged: md5 {m}")
    mine = sorted({os.path.relpath(w, PROJECT) for w in _WRITES | CHILD_WRITES if Path(w).resolve().is_relative_to(PROJECT.resolve())})
    bad = [w for w in mine if w not in ALLOWED and not w.startswith(ALLOWED_PREFIX)]
    check(not bad, f"files this run (and its survey child processes) opened for writing in the project: {mine}; outside the allowed list: {bad or 'none'} "
                   "(recorded with an audit hook on every open; outside the project only matplotlib's own cache may be written)")
    others = sorted({os.path.relpath(w, PROJECT) for w in _WRITES if not Path(w).resolve().is_relative_to(PROJECT.resolve())})
    note(f"files opened for writing outside the project: {others or 'none'}")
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
    foreign = sorted(w for w in written if w not in mine)
    note(f"project files changed during this run by other processes (not opened for writing by this run): {len(foreign)}"
         + (f", e.g. {foreign[:6]}" if foreign else "") + f" (not scanned: {', '.join(SKIP_DIRS)}, the robustness sweep's; .DS_Store)")


def main(argv=None):
    global _log_file
    ap = argparse.ArgumentParser(description="check ps35/decompose.py")
    ap.add_argument("--draws", type=int, default=8, help="bootstrap draws for (a) on the real volume and the 163 s run")
    ap.add_argument("--noisy", type=int, default=10, help="noisy versions of twin_pyramid_tail (0: skip)")
    a = ap.parse_args(argv)
    dc.OUT_DIR.mkdir(parents=True, exist_ok=True)
    _log_file = open(LOG_PATH, "w")
    import scipy
    log(f"check_decompose.py: {time.strftime('%Y-%m-%d %H:%M:%S')}; python {sys.version.split()[0]} at {sys.executable}; numpy {np.__version__}, scipy "
        f"{scipy.__version__}; threads VECLIB {os.environ.get('VECLIB_MAXIMUM_THREADS', '-')}; flags isolated={sys.flags.isolated} "
        f"no_user_site={sys.flags.no_user_site} dont_write_bytecode={sys.flags.dont_write_bytecode}; md5 of decompose.py {md5(Path(dc.__file__))}")
    m0 = md5(PROJECT / "ps35" / "study_apex_tail.py")
    out = {}
    times = {}
    for name, fn in (("survey", lambda: part_survey(out)), ("reproduction", lambda: part_reproduction(out, a.draws)),
                     ("twins", lambda: part_twins(out, a.noisy)), ("end to end", lambda: part_end_to_end(out, a.draws)),
                     ("survey effect", lambda: part_survey_effect(out)), ("deliverables", lambda: part_deliverables(out))):
        t0 = time.time()
        fn()
        times[name] = time.time() - t0
        gc.collect()
    part_integrity()
    note(f"md5 of study_apex_tail.py at the start {m0}; of decompose.py at the end {md5(Path(dc.__file__))}")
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
