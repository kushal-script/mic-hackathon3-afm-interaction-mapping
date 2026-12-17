"""Checks of the benchmark (benchmark.py) and Gate 2.

Usage: python -I ps35/check_benchmark.py        (after: python -I ps35/benchmark.py)

1. The machinery: a run is scored, saved and found again; the reading of "how much faster at
   equal error" is right on made-up runs whose answer is known.
2. The standard suite is complete, and every run was made under the same rules: calibrated
   from readings, error bars that cover, both time counts.
3. Gate 2: the error-against-time figure exists, and on the same grid at equal error fitted
   columns are faster than step and wait in every case and for both quantities.

4. Robustness (added 16 Dec): the keys of the existing runs are unchanged; every robustness
   case builds an instrument that calibrates itself; each generated volume's own reference
   matches its stored truth; a drift-tracked run and a run on a generated volume are made,
   scored and carry their extra fields; the robustness suite's job list is what its report
   and figure expect; a setting run with several seeds is averaged, not mixed.

Revised after the reviews (16 Dec): part 1 also checks that variants made in the same time
(plain and weighted step and wait) are compared each along its own runs, not as one staircase;
part 2 reads only the runs of the standard and model suites (seed 1), not the runs the
robustness view adds to the same cases.

5. Other systems (added 17 Dec): the grid floors are those the report has always given; on a
   frame that is not square they are computed with each axis's own grid; a reference with an
   empty molecule mask is refused before anything is acquired.

Part 1 makes one short run; parts 2 and 3 read the runs that benchmark.py has cached; part 4
makes two short runs and builds (or loads) the generated volumes' references.
Lines marked "note" report numbers to quote; they are not pass or fail.
"""
import os
import sys
import tempfile
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import benchmark as bm  # noqa: E402

ok = True


def report(good, text):
    global ok
    ok &= bool(good)
    print(f"   {'ok  ' if good else 'FAIL'} {text}")


def note(text):
    print(f"   note {text}")


print("1. The machinery")
spec = ("FittedColumns", dict(pitch=2.0, duration=0.25, top_share=0.0))
keys = {bm.run_key("simulator default", spec, 1), bm.run_key("published Q", spec, 1), bm.run_key("simulator default", spec, 2),
        bm.run_key("simulator default", ("FittedColumns", dict(pitch=2.0, duration=0.5, top_share=0.0)), 1)}
report(len(keys) == 4 and bm.run_key("simulator default", spec, 1) == bm.run_key("simulator default", ("FittedColumns", dict(spec[1])), 1),
       "a run's key depends on its case, settings and seed, and on nothing else")
with tempfile.TemporaryDirectory() as tmp:
    t0 = time.time()
    first = bm.run_one("simulator default", spec, seed=1, cache_dir=tmp)
    made_s = time.time() - t0
    t0 = time.time()
    again = bm.run_one("simulator default", spec, seed=1, cache_dir=tmp)
    found_s = time.time() - t0
    loaded = bm.load_records(tmp)
report(again == first and found_s < 0.2 * made_s and len(loaded) == 1 and loaded[0] == first,
       f"one run made ({made_s:.0f} s of computing for {first['time_s']:.0f} s of acquisition), saved, and found again in {found_s * 1e3:.0f} ms")
report(abs(first["time_s"] - first["free_jump_time_s"] - first["settle_s"]) < 1e-9 and first["method"] == "fitted columns"
       and 0 < first["df"]["rms_hz"] < 1 and 0 < first["energy"]["rms_closest_plane_mev"] < 100 and 0.5 < first["df"]["coverage_95"] <= 1,
       f"its record carries both time counts ({first['time_s']:.1f} s, {first['free_jump_time_s']:.1f} s with free jumps), the scores "
       f"({first['df']['rms_hz']:.3f} Hz, {first['energy']['rms_closest_plane_mev']:.1f} meV) and the coverage ({first['df']['coverage_95']:.0%})")


def fake(method, time_s, error, pitch=1.0):
    return dict(case="simulator default", method=method, pitch=pitch, time_s=time_s, df=dict(rms_hz=error), energy=dict(rms_closest_plane_mev=error))


# made-up runs: both methods follow error = c / sqrt(time), step and wait with four times the time for the same error
made_up = [fake("fitted columns", t, 1.0 / np.sqrt(t)) for t in (10, 20, 40, 80, 160)] + [fake("step and wait", t, 2.0 / np.sqrt(t)) for t in (10, 40, 160, 640)]
made_up.append(fake("fitted columns", 30, 0.5))   # a run worse than a faster one: must not enter the curve
points = bm.curve(made_up, "simulator default", ("fitted columns",), 1.0, "frequency shift")
report(len(points) == 5 and all(a[1] > b[1] for a, b in zip(points[:-1], points[1:])), "a method's curve keeps only runs that improve on every faster run")
reach = bm.time_to_reach(bm.curve(made_up, "simulator default", ("step and wait",), 1.0, "frequency shift"), 0.2)
report(abs(reach - 100.0) < 1e-6 and bm.time_to_reach(points, 5.0) is None,
       f"time to reach a given error is interpolated between runs (100.000 s expected, {reach:.3f} found) and never extrapolated")
found = bm.gains(made_up, "simulator default", "frequency shift", ("fitted columns",), ("step and wait",))
report(len(found) == 5 and all(abs(m["gain"] - 4.0) < 1e-6 for m in found), "on runs made up so that step and wait needs four times as long, the comparison finds 4.0 at all five matches")
# two variants of theirs made in the same times (to 1e-10 s, as plain and weighted step and wait are), one of them always better:
# "best against best" must be the better variant's own gain, not a staircase of the two (the fault the reviews found, 16 Dec)
twins_made_up = [fake("fitted columns", t, 1.0 / np.sqrt(t)) for t in (10, 20, 40, 80, 160)]
twins_made_up += [fake("step and wait", t + 1e-10, 3.0 / np.sqrt(t)) for t in (40, 160, 640)] + [fake("step and wait, weighted", t, 2.0 / np.sqrt(t)) for t in (40, 160, 640)]
both = bm.gains(twins_made_up, "simulator default", "frequency shift", ("fitted columns",), ("step and wait", "step and wait, weighted"))
alone = bm.gains(twins_made_up, "simulator default", "frequency shift", ("fitted columns",), ("step and wait, weighted",))
pooled = bm.gains(twins_made_up, "simulator default", "frequency shift", ("fitted columns",), ("step and wait", "step and wait, weighted"), per_family=False)
both_text, pooled_text = (", ".join(f"{m['gain']:.2f}" for m in g) for g in (both, pooled))
report([round(m["gain"], 9) for m in both] == [round(m["gain"], 9) for m in alone] and all(abs(m["gain"] - 4.0) < 1e-6 for m in both) and len(both) == 5,
       f"with a worse variant made in the same times, best against best is the better variant's own gain ({both_text}; pooled into one front "
       f"with equal times resolved: {pooled_text})")

print("\n2. The standard suite, and the rules")
jobs = bm.suite("standard")
standard_keys = {bm.run_key(c, s, 1) for name in ("standard", "model") for c, s in bm.suite(name)}
everything = bm.load_records()
# the runs of the standard and model suites only: the robustness view adds runs to the same cases (other waits and seeds), part 4's
records = [r for r in everything if bm.run_key(r["case"], (r["policy"], r["settings"]), r["seed"]) in standard_keys]
have = {(r["case"], r["policy"], tuple(sorted(r["settings"].items()))) for r in records}
missing = [j for j in jobs if (j[0], j[1][0], tuple(sorted(j[1][1].items()))) not in have]
report(not missing, f"{len(jobs) - len(missing)} of {len(jobs)} runs of the standard suite are cached" + ("" if not missing else "; run benchmark.py first"))
if missing:
    print("\nRESULT: SOME CHECKS FAILED")
    sys.exit(1)
true_q = {"simulator default": 3000.0, "published Q": 10000.0, "noisy sensor": 3000.0}
q_error = max(abs(r["calibrated_q"] / true_q[r["case"]] - 1) for r in records)
report(q_error <= 0.08, f"every run calibrated itself from its own readings: Q within {q_error:.1%} of the case's true value in all {len(records)} runs (accept 8%)")
cover = np.array([r["df"]["coverage_95"] for r in records])
report(0.93 <= np.median(cover) <= 0.98 and cover.min() >= 0.80 and cover.max() <= 0.995,
       f"error bars cover {np.median(cover):.0%} of the truth at the median run, {cover.min():.0%} at the worst, {cover.max():.0%} at the most cautious "
       f"(accept a median of 93-98% and no run below 80%)")
low = [r for r in records if r["df"]["coverage_95"] < 0.90]
note(f"{len(low)} runs cover less than 90%, all with long dwells on the 1 A grid: its positions fall between stored pixels, where the simulator's "
     f"interpolation hides part of the pixel noise that the score, taken at the pixels, still contains")
share = {m: float(np.mean([r["settle_s"] / r["time_s"] for r in records if r["method"] == m])) for m in sorted({r["method"] for r in records})}
report(all(r["free_jump_time_s"] < r["time_s"] for r in records),
       "both time counts are in every record; lateral settling is " + ", ".join(f"{v:.1%} of the time for {m}" for m, v in share.items() if "(" not in m))
total_s, compute_s = sum(r["time_s"] for r in records), sum(r["compute_s"] for r in records)
note(f"the suite is {total_s / 3600:.1f} hours of acquisition time, simulated in {compute_s / 60:.0f} minutes of computing")

print("\n3. Gate 2")
info = bm.summary(records)
from benchmark_figure import make_figure  # noqa: E402
figures = make_figure(records, info, bm.FIGURE_PATH)
report(len(figures) == 2 and all(f.exists() and f.stat().st_size > 20_000 for f in figures), "the error-against-time figures exist: " + ", ".join(f"figures/{f.name}" for f in figures))
predicted = {"simulator default": 8.0, "published Q": 4.0}
for case, entry in info["cases"].items():
    for metric in bm.METRICS:
        g = entry["gains"][metric]
        text = "; ".join(f"{name} {v['median']:.1f} times ({v['lowest']:.1f} to {v['highest']:.1f}, {len(v['matches'])} matches)" if v["matches"] else f"{name}: no match"
                         for name, v in g.items())
        lows = [v["lowest"] for v in g.values() if v["matches"]]
        report(bool(lows) and min(lows) > 1.0, f"{case}, equal {metric} error on the same grid, how many times longer step and wait takes: {text}")
    if case in predicted:
        note(f"{case}: the plan predicted about {predicted[case]:.0f} times for the frequency shift, against a PLL read at face value during a glide; "
             f"against step and wait at its best wait the benchmark finds {entry['gains']['frequency shift']['plain against plain']['median']:.1f}")
best = {}
for r in records:
    if r["case"] == "simulator default":
        family = {"FittedColumns": "fitted columns", "StepAndWait": "step and wait"}.get(r["policy"], "columns with lateral model")
        e = r["energy"]["rms_closest_plane_mev"]
        if e <= info["organizers_baseline_mev"] and (family not in best or r["time_s"] < best[family]["time_s"]):
            best[family] = r
report("fitted columns" in best, f"the organizers' pipeline, given the full volume, is {info['organizers_baseline_mev']:.1f} meV from the reference; "
       + "; ".join(f"{family} first get below that in {r['time_s']:.0f} s ({r['method']}, {r['pitch']:g} A grid, {r['energy']['rms_closest_plane_mev']:.1f} meV)" for family, r in sorted(best.items())))

print("\n4. Robustness")
import json  # noqa: E402
from pathlib import Path  # noqa: E402

ORIGINAL_CASES = {"simulator default": {}, "published Q": dict(quality_factor=10_000.0), "noisy sensor": dict(deflection_noise_m_per_rthz=62e-15)}
pinned = bm.run_key("simulator default", ("FittedColumns", dict(pitch=2.0, duration=0.25, top_share=0.0)), 1)
model_jobs = bm.suite("model")
model_missing = [j for j in model_jobs if (j[0], j[1][0], tuple(sorted(j[1][1].items()))) not in have]
report(all(bm.CASES[c] == v for c, v in ORIGINAL_CASES.items()) and bm.STANDARD_CASES == tuple(ORIGINAL_CASES) and pinned == "b11626aad55ff848"
       and not model_missing,
       f"the three original cases are unchanged; a known run keeps its key ({pinned}); all {len(jobs)} standard and {len(model_jobs)} model runs "
       f"are still found under their keys ({len(records)} cached runs of the original cases load)")
robust_jobs = bm.suite("robustness")
robust_keys = {bm.run_key(c, s, 1) for c, s in robust_jobs}
old_keys = {bm.run_key(c, s, 1) for c, s in jobs + model_jobs + bm.suite("quick")}
report(len(robust_keys) == len(robust_jobs) and not robust_keys & old_keys
       and all(not str(v.get("data_path", "")).startswith("/") for v in bm.ROBUSTNESS_CASES.values()),
       f"the robustness suite's {len(robust_jobs)} runs have distinct keys, none shared with an existing run; data files are named relative to the project")
view_jobs = bm.robustness_view_jobs(bm.ROBUSTNESS_SEEDS)
view_keys = [bm.run_key(*j) for j in view_jobs]
seed1 = {bm.run_key(*j) for j in view_jobs if j[2] == 1}
report(len(set(view_keys)) == len(view_keys) and seed1 <= (robust_keys | old_keys) and robust_keys <= seed1,
       f"with seeds {', '.join(map(str, bm.ROBUSTNESS_SEEDS))} the view holds {len(view_jobs)} runs, all with distinct keys; its seed-1 runs are the robustness "
       f"suite's {len(robust_keys)} and {len(seed1 - robust_keys)} runs of the standard and model suites")

reference_mtime = bm.REFERENCE_PATH.stat().st_mtime
for case in bm.ROBUSTNESS_CASES:
    t0 = time.time()
    with bm.make_instrument(case, seed=1) as inst:
        tracking = bm.CASES[case].get("drift_tracking")
        device = bm.DriftTracking(inst, **tracking) if tracking else inst
        device.start(0.45, 0.45)
        cal = device.calibrate()
        q_err = abs(cal.quality_factor / bm.true_q(case) - 1)
        tau_err = abs(cal.tau_z / 0.015 - 1)
        usable = device.reference.usable if tracking else None
        spent = inst.elapsed_s
        indexed = len(inst._world_sim.get_diagnostic_history()) == inst.n_calls + 1   # scoring side: call k is diagnostic k (where_columns_were)
    report(q_err <= 0.08 and tau_err <= 0.05 and usable in (None, True) and indexed,
           f"{case}: an instrument is built ({bm.instrument_settings(case)}) and calibrates itself: Q {cal.quality_factor:.0f} against {bm.true_q(case):.0f} "
           f"({q_err:.1%}), stage {cal.tau_z * 1e3:.1f} ms ({tau_err:.1%}; accept 8% and 5%)"
           + (f"; drift reference usable, calibration and reference {spent:.1f} s of acquisition" if tracking else "") + f"; {time.time() - t0:.0f} s of computing")

twin_numbers = {}
for case in [c for c in bm.ROBUSTNESS_CASES if "data_path" in bm.CASES[c]]:
    t0 = time.time()
    path = bm.CASES[case]["data_path"]
    ref = bm.twin_reference(path)
    truth = bm.twin_truth_energy(path)
    diff = (ref.energy - truth)[ref.molecule_mask][:, 0]
    twin_numbers[case] = float(np.sqrt(np.mean(diff ** 2)))
    limit = 0.1 if case == "twin pyramid" else 2.0
    report(twin_numbers[case] <= limit and (bm.TWIN_REF_DIR / (Path(path).stem + ".npz")).exists(),
           f"{case}: its own reference (data/derived/twin_refs/{Path(path).stem}.npz) is {twin_numbers[case]:.3f} meV rms from its stored truth at the closest "
           f"plane over the molecule, {np.max(np.abs(diff)):.3f} max (accept {limit:g}: check_twin.py reports 0.08 on the pyramid and accepts 2); {time.time() - t0:.0f} s")
report(bm.REFERENCE_PATH.stat().st_mtime == reference_mtime, "data/derived/reference.npz was not touched")

with tempfile.TemporaryDirectory() as tmp:
    short = ("FittedColumns", dict(pitch=2.0, duration=0.25, top_share=0.0))
    t0 = time.time()
    twin_run = bm.run_one("twin pyramid", short, seed=1, cache_dir=tmp)
    twin_s = time.time() - t0
    t0 = time.time()
    drift_run = bm.run_one("60x drift", short, seed=1, cache_dir=tmp)
    drift_s = time.time() - t0
    t0 = time.time()
    plain_run = bm.run_one("published Q", short, seed=1, cache_dir=tmp)
    plain_s = time.time() - t0
    loaded = {r["case"] for r in bm.load_records(tmp)}
tr = twin_run["truth"]
gap = abs(tr["rms_closest_plane_mev"] - twin_run["energy"]["rms_closest_plane_mev"])
report(loaded == {"twin pyramid", "60x drift", "published Q"} and abs(tr["reference_vs_truth_mev"] - twin_numbers["twin pyramid"]) < 1e-9
       and gap <= tr["reference_vs_truth_mev"] + 1e-9 and twin_run["df"]["rms_hz"] < 0.5,
       f"twin pyramid, 2 A grid, 0.25 s columns ({twin_s:.0f} s of computing): {twin_run['energy']['rms_closest_plane_mev']:.2f} meV against its own reference, "
       f"{tr['rms_closest_plane_mev']:.2f} meV against its stored truth; they differ by no more than the reference does from the truth "
       f"({tr['reference_vs_truth_mev']:.3f} meV), as they must; {twin_run['df']['rms_hz']:.3f} Hz")
d = drift_run["drift"]
v_err = float(np.max(np.abs(d["velocity_error"])))
per_column = len(d.get("column_lateral_miss_a", [])) == len(d.get("column_vertical_miss_a", [])) == d["n_columns"]
report(per_column and int(np.sum(np.maximum(d["column_lateral_miss_a"], d["column_vertical_miss_a"]) > 0.1)) == d["columns_off_by_over_0_1a"]
       and all(np.isfinite(r["energy"].get("substrate_part_mev", np.nan)) for r in (twin_run, drift_run, plain_run)),
       f"new records carry every column's miss in a drifting world ({d['n_columns']} columns, {d['columns_off_by_over_0_1a']} over 0.1 A, as counted) and the "
       f"substrate curve's part of the energy offset (60x drift: {drift_run['energy']['substrate_part_mev']:+.2f} of {drift_run['energy']['offset_mev']:+.2f} meV; "
       f"twin pyramid: {twin_run['energy']['substrate_part_mev']:+.2f} of {twin_run['energy']['offset_mev']:+.2f} meV)")
report(d["tracking"] and d["reference_usable"] and d["n_checks"] >= 3 and v_err <= 1e-4 and d["corrected_axes"][1] and d["corrected_axes"][2]
       and d["n_columns"] == drift_run["n_positions"] and d["lateral_miss_a"]["median"] <= 0.05 and d["vertical_miss_a"]["median"] <= 0.05
       and drift_run["df"]["rms_hz"] <= plain_run["df"]["rms_hz"] + 0.03 and drift_run["time_s"] > plain_run["time_s"] + 0.9 * d["drift_moves_s"],
       f"60x drift, same run with tracking ({drift_s:.0f} s of computing against {plain_s:.0f} s without drift): reference and {d['n_checks']} checks "
       f"({d['n_accepted']} kept) cost {d['drift_moves_s']:.1f} s of acquisition ({drift_run['time_s']:.0f} s in all, {plain_run['time_s']:.0f} s at published Q); "
       f"velocity within {v_err:.0e} A/s of the truth (accept 1e-4), correction on in y and z; {drift_run['df']['rms_hz']:.3f} Hz and "
       f"{drift_run['energy']['rms_closest_plane_mev']:.1f} meV against {plain_run['df']['rms_hz']:.3f} Hz and {plain_run['energy']['rms_closest_plane_mev']:.1f} meV "
       f"at published Q (accept 0.03 Hz more); its {d['n_columns']} columns were really {d['lateral_miss_a']['median']:.3f} A (median; max "
       f"{d['lateral_miss_a']['max']:.2f}) from where they were asked laterally and {d['vertical_miss_a']['median']:.3f} A ({d['vertical_miss_a']['max']:.2f}) "
       f"in height (accept medians of 0.05), the drift having carried the sample {np.linalg.norm(d['displacement_at_end_a']):.2f} A by the end")
note(f"drift tracking added about {drift_s - plain_s:.0f} s of computing to this run (benchmark.TRACKING_COMPUTE_S = {bm.TRACKING_COMPUTE_S:g} s in the estimate)")

# the report and figure on made-up records, one per job of the suite plus the cached-type runs of the original cases
real = bm.reference()
real_lattice = bm.Lattice(real.x, real.y, real.z, real.corner_mask)


def made_up_record(case, spec):
    policy = bm.make_policy(spec)
    t = policy.expected_time_s(dict(x=(float(real.x[0]), float(real.x[-1])), y=(float(real.y[0]), float(real.y[-1]))), real_lattice)
    scale = {"ModelledColumns": 0.5, "FittedColumns": 1.0, "StepAndWait": 2.0}[spec[0]]
    r = dict(case=case, policy=spec[0], method=bm.method_label(spec), settings=spec[1], seed=1, pitch=spec[1]["pitch"], time_s=t, free_jump_time_s=0.9 * t,
             settle_s=0.1 * t, n_positions=400, compute_s=1.0, df=dict(rms_hz=scale * 0.7 / np.sqrt(t), coverage_95=0.95, rms_smooth_hz=0.5 / np.sqrt(t)),
             energy=dict(rms_closest_plane_mev=scale * 60 / np.sqrt(t), **({"coverage_95": 0.97} if spec[0] == "ModelledColumns" else {})))
    if "data_path" in bm.CASES[case]:
        r["truth"] = dict(rms_closest_plane_mev=r["energy"]["rms_closest_plane_mev"] + 0.05, reference_vs_truth_mev=0.08)
    if "drift_velocity_a_per_s" in bm.CASES[case]:
        tracked = bool(bm.CASES[case].get("drift_tracking"))
        r["drift"] = dict(tracking=tracked, displacement_at_end_a=[0.0, 0.1, -0.1], **(dict(drift_moves_s=10.0, n_checks=6, n_accepted=6, velocity_error=[1e-5] * 3) if tracked else {}))
        r["range_backoffs"] = 0
    return r


every = [(c, s) for c, _ in bm.ROBUSTNESS_VIEW for s in bm.robustness_specs(c)]
fake = [made_up_record(c, s) for c, s in every]
# a second seed of every setting with 20% larger errors: the view must average the two, setting by setting, never mix them run by run
second = []
for r in fake:
    r2 = json.loads(json.dumps(r))
    r2["seed"] = 2
    r2["energy"]["rms_closest_plane_mev"] *= 1.2
    r2["df"]["rms_hz"] *= 1.2
    second.append(r2)
merged = bm.robustness_rows(fake + second, "published Q", seeds=(1, 2))
single = {bm.spec_id((r["policy"], r["settings"])): r for r in bm.robustness_rows(fake, "published Q", seeds=(1,))}
report(len(merged) == len(single) and all(r["seeds"] == [1, 2] and abs(r["energy"]["rms_closest_plane_mev"]
                                                                         - 1.1 * single[bm.spec_id((r["policy"], r["settings"]))]["energy"]["rms_closest_plane_mev"]) < 1e-9
                                          for r in merged),
       f"a setting run with two seeds is one row of the view, with each score the mean over the seeds ({len(merged)} settings of published Q, seeds 1 and 2)")
suite_and_cache = {(c, bm.spec_id(s)) for c, s in robust_jobs} | {(c, bm.spec_id(s)) for c, s in jobs + model_jobs}
uncovered = [(c, s) for c, s in every if (c, bm.spec_id(s)) not in suite_and_cache]
view = bm.robustness_summary(fake)
complete = all(e["n_runs"] == e["n_expected"] for e in view["cases"].values())
compared = all(p["verdict"] != "not run" for e in view["cases"].values() for ps in e["pairs"].values() for p in ps)
with tempfile.TemporaryDirectory() as tmp:
    from benchmark_figure import make_robustness_figure  # noqa: E402
    figure = make_robustness_figure({c: bm.robustness_rows(fake, c) for c, _ in bm.ROBUSTNESS_VIEW}, view, Path(tmp) / "robustness.png")
    drawn = figure.exists() and figure.stat().st_size > 50_000
    json.dumps(view)
by_case = {c: sum(1 for j in robust_jobs if j[0] == c) for c in dict.fromkeys(j[0] for j in robust_jobs)}
report(not uncovered and complete and compared and drawn and all(v["holds"] for v in view["ranking"].values()),
       f"the robustness view needs {len(every)} runs in {len(bm.ROBUSTNESS_VIEW)} cases and every one is a job of the suite or of the standard and model "
       f"suites; on made-up runs for all of them the report fills every case, compares every pair of methods, and the figure draws; jobs by case: "
       + ", ".join(f"{c} {n}" for c, n in by_case.items()))
wall, cpu, acquisition = bm.expected_wall_s(robust_jobs, 24, bm.load_records())
note(f"the robustness suite: {len(robust_jobs)} runs, {acquisition / 3600:.1f} hours of acquisition, about {cpu / 3600:.1f} hours of computing at the cached runs' "
     f"speed, {wall / 60:.0f} minutes on 24 processes")
todo_seeds, _, wall_seeds = bm.plan_robustness(view_jobs, 24, None, bm.load_records())
note(f"the view with seeds {', '.join(map(str, bm.ROBUSTNESS_SEEDS))}: {len(todo_seeds)} of its {len(view_jobs)} runs not yet made, about {wall_seeds / 60:.0f} minutes on 24 "
     f"processes at the cached runs' speed")

print("\n5. Other systems")
import copy  # noqa: E402

from reference import corner_mask  # noqa: E402

saved_floors = json.loads((bm.CACHE_DIR / "summary.json").read_text())["floors"]
report(info["floors"] == saved_floors,
       "the grid floors are bit-identical to those in the cached summary.json (written before 17 Dec): "
       + "; ".join(f"{p} A {f['frequency shift']:.4f} Hz, {f['energy']:.2f} meV" for p, f in info["floors"].items()))


def cropped(source, rows, transpose=False):
    """The real reference cut to its first `rows` rows (a frame that is not square), optionally with x and y swapped."""
    out = copy.copy(source)
    names = ("df_raw", "df", "energy", "molecule_mask")
    for name in names:
        setattr(out, name, getattr(source, name)[:rows])
    out.x, out.y = source.x, source.y[:rows]
    out.corner_mask = corner_mask((rows, len(source.x)))
    out.meta = dict(source.meta)
    if transpose:
        for name in names + ("corner_mask",):
            a = getattr(out, name)
            setattr(out, name, np.swapaxes(a, 0, 1).copy())
        out.x, out.y = out.y, out.x
        out.meta["deepest_site"] = source.meta["deepest_site"][::-1]
    out._force = None
    return out


wide, tall = cropped(real, 150), cropped(real, 150, transpose=True)
floors = {p: (bm.grid_floor(p, wide), bm.grid_floor(p, tall)) for p in (2.0, 1.0)}
worst = max(abs(a[k] / b[k] - 1) for a, b in floors.values() for k in a)
report(wide.energy.shape[:2] == (150, 200) and worst < 1e-9,
       f"on the real reference cut to 200 x 150 pixels, and on the same frame turned by 90 degrees (150 x 200), the grid floors agree to {worst:.0e}: "
       + "; ".join(f"{p:g} A {a['frequency shift']:.4f} Hz, {a['energy']:.2f} meV" for p, (a, _) in floors.items()))
del wide, tall
import instrument as _instrument  # noqa: E402

made = []
_init = _instrument.Instrument.__init__


def _counting_init(self, *args, **kwargs):
    made.append(1)
    _init(self, *args, **kwargs)


_instrument.Instrument.__init__ = _counting_init
twin_path = str(bm.PROJECT_DIR / bm.CASES["twin sphere"]["data_path"])
empty = copy.copy(bm.twin_reference(bm.CASES["twin sphere"]["data_path"]))
empty.molecule_mask = np.zeros_like(empty.molecule_mask)
bm._TWIN_REFERENCES[twin_path] = empty
bm.CASES["check: empty molecule mask"] = dict(data_path=twin_path)
refused = None
try:
    with tempfile.TemporaryDirectory() as tmp:
        t0 = time.time()
        try:
            bm.run_one("check: empty molecule mask", ("FittedColumns", dict(pitch=2.0, duration=0.25, top_share=0.0)), seed=1, cache_dir=tmp)
        except ValueError as error:
            refused = str(error)
        refused_s, left = time.time() - t0, list(Path(tmp).iterdir())
finally:
    del bm.CASES["check: empty molecule mask"], bm._TWIN_REFERENCES[twin_path]
    _instrument.Instrument.__init__ = _init
report(refused is not None and "molecule mask" in refused and not made and not left,
       f"a reference with an empty molecule mask is refused by run_one before any instrument is built ({len(made)} built, {len(left)} files written, "
       f"{refused_s * 1e3:.0f} ms): '{(refused or '')[:80]}...'")

print("\nRESULT:", "all checks passed" if ok else "SOME CHECKS FAILED")
sys.exit(0 if ok else 1)
