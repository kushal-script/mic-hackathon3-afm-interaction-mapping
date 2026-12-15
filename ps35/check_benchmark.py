"""Checks of the benchmark (benchmark.py) and Gate 2.

Usage: python -I ps35/check_benchmark.py        (after: python -I ps35/benchmark.py)

1. The machinery: a run is scored, saved and found again; the reading of "how much faster at
   equal error" is right on made-up runs whose answer is known.
2. The standard suite is complete, and every run was made under the same rules: calibrated
   from readings, error bars that cover, both time counts.
3. Gate 2: the error-against-time figure exists, and on the same grid at equal error fitted
   columns are faster than step and wait in every case and for both quantities.

Part 1 makes one short run; parts 2 and 3 read the runs that benchmark.py has cached.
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
report(len(found) == 4 and all(abs(m["gain"] - 4.0) < 1e-6 for m in found), "on runs made up so that step and wait needs four times as long, the comparison finds 4.0 at every match")

print("\n2. The standard suite, and the rules")
jobs = bm.suite("standard")
records = bm.load_records()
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
report(cover.min() >= 0.88 and cover.max() <= 0.995, f"error bars cover {np.median(cover):.0%} of the truth at the median run, {cover.min():.0%} at the worst, {cover.max():.0%} at the most cautious (accept 88-99.5%)")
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
        family = "fitted columns" if r["policy"] == "FittedColumns" else "step and wait"
        e = r["energy"]["rms_closest_plane_mev"]
        if e <= info["organizers_baseline_mev"] and (family not in best or r["time_s"] < best[family]["time_s"]):
            best[family] = r
report("fitted columns" in best, f"the organizers' pipeline, given the full volume, is {info['organizers_baseline_mev']:.1f} meV from the reference; "
       + "; ".join(f"{family} first get below that in {r['time_s']:.0f} s ({r['method']}, {r['pitch']:g} A grid, {r['energy']['rms_closest_plane_mev']:.1f} meV)" for family, r in sorted(best.items())))

print("\nRESULT:", "all checks passed" if ok else "SOME CHECKS FAILED")
sys.exit(0 if ok else 1)
