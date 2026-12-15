"""Checks of the acquisition policies (strategies.py) against the build plan's "done when".

Usage: python -I ps35/check_strategies.py

Done when: each policy runs end to end and returns a frequency-shift volume with error bars on
the reference lattice, and the positions it measured, so the reference's scores apply directly.

1. Geometry: centred grids, serpentine order, corner columns inside the corner squares.
2. From grid to lattice, without the instrument: exact values on a grid score what the
   reference check found, and the error bars cover the truth with and without noise.
3. The conventional reading (Instrument.point): with enough wait it is as good as its noise;
   with too little, the loop's lag is in the value and the error bar does not know.
4. Each policy end to end on a coarse grid: shapes, time accounting, predicted time, scores.
5. The same grid measured both ways, and a finer grid: the policies differ in time, and the
   error follows the grid as part 2 predicts.

Which method wins at equal time is the benchmark's question (piece 6), not this script's.
Lines marked "note" report numbers to quote; they are not pass or fail.
"""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from instrument import Instrument  # noqa: E402
from reference import Reference  # noqa: E402
from strategies import (EXPERIMENT_HEIGHTS, FittedColumns, Lattice, StepAndWait, corner_points, grid_axis, in_corner,  # noqa: E402
                        lattice_estimate, serpentine)

ok = True


def report(good, text):
    global ok
    ok &= bool(good)
    print(f"   {'ok  ' if good else 'FAIL'} {text}")


def note(text):
    print(f"   note {text}")


def rms(v):
    return float(np.sqrt(np.mean(np.square(v))))


ref = Reference.get()
lattice = Lattice(ref.x, ref.y, ref.z, ref.corner_mask)   # the policies get the lattice's geometry and nothing else
rng = np.random.default_rng(0)

print("1. Geometry")
good, text = True, []
for pitch in (0.5, 1.0, 2.0):
    axis = grid_axis(0.0, 19.9, pitch)
    good &= abs((axis[0] - 0.0) - (19.9 - axis[-1])) < 1e-9 and np.allclose(np.diff(axis), pitch) and axis[0] < pitch
    text.append(f"{pitch} A: {len(axis)} per side, {axis[0]:.2f} to {axis[-1]:.2f}")
report(good, "grids are centred in the frame (" + "; ".join(text) + ")")
order = serpentine(np.arange(7), np.arange(5))
steps = [abs(a[0] - b[0]) + abs(a[1] - b[1]) for a, b in zip(order[:-1], order[1:])]
report(len(set(order)) == 35 and max(steps) == 1, "serpentine order visits every position once and always moves to a neighbour")
extra = corner_points(lattice, 2)
report(len(extra) == 16 and all(in_corner(lattice, x, y) for x, y in extra) and len(set(extra)) == 16,
       f"16 extra columns, four in each corner square (for example at {extra[0]} and {extra[3]})")

print("\n2. From grid to lattice, with values taken straight from the stored volume")
found = {}
for pitch in (0.5, 1.0, 2.0):
    xs = grid_axis(0.0, 19.9, pitch)
    idx = [int(np.argmin(np.abs(ref.x - v))) for v in xs]
    gx, gy = ref.x[idx], ref.y[idx]
    exact = ref.df_raw[np.ix_(idx, idx)]
    measured = np.array([(a, b) for b in gy for a in gx])
    cover = []
    for sigma in (0.0, 0.04):
        values = exact + sigma * rng.standard_normal(exact.shape)
        df, std = lattice_estimate(gx, gy, values, np.full(exact.shape, sigma), lattice)
        score = ref.score_frequency_shift(df, std_hat=std, measured_xy=measured)
        cover.append(score["coverage_95"])
        if sigma == 0.0:
            found[pitch] = (score, ref.score_energy(df)["rms_closest_plane_mev"])
    report(0.88 <= min(cover) and max(cover) <= 0.99,
           f"{pitch} A grid: exact values score {found[pitch][0]['rms_hz']:.3f} Hz and {found[pitch][1]:.1f} meV; error bars cover {cover[0]:.0%} of the truth "
           f"without measurement noise and {cover[1]:.0%} with 0.04 Hz (accept 88-99%)")
report(abs(found[0.5][0]["rms_hz"] - 0.030) < 0.003 and abs(found[0.5][1] - 5.6) < 0.6,
       "the 0.5 A figures agree with what the reference check found for exact values on a 0.5 A grid (0.030 Hz, 5.6 meV)")

print("\n3. The conventional reading: step, wait, read")
sites = [(9.9, 10.0), (7.3, 15.5), (8.9, 8.1), (12.0, 11.0)]
heights = np.array(EXPERIMENT_HEIGHTS)
truth = {site: np.interp(heights, ref.z, ref.df_raw[ref.site(*site)]) for site in sites}
errors, expected, cost = {}, None, {}
with Instrument(seed=2) as inst:
    inst.start(*sites[0])
    inst.calibrate()
    for wait in (0.0, 0.02, 0.05, 0.1, 0.2):
        errs, t0, n = [], inst.elapsed_s, 0
        for k, site in enumerate(sites):
            for z in (heights if k % 2 == 0 else heights[::-1]):
                reading = inst.point(site[0], site[1], float(z), wait_s=wait, read_s=0.03)
                errs.append(reading.shift_hz - float(np.interp(z, heights, truth[site])))
                expected = reading.std_hz
                n += 1
        errors[wait], cost[wait] = rms(errs), (inst.elapsed_s - t0) / n
    clock_ok = abs(inst.elapsed_s - inst._world_sim.elapsed_time_s) < 1e-9   # scoring side
report(errors[0.1] <= 1.3 * expected and errors[0.2] <= 1.3 * expected and errors[0.0] > 2.0 * expected and clock_ok,
       f"error of the reading against the truth, for waits of 0 / 20 / 50 / 100 / 200 ms: "
       f"{' / '.join(f'{errors[w]:.3f}' for w in (0.0, 0.02, 0.05, 0.1, 0.2))} Hz; its stated noise is {expected:.3f} Hz. "
       f"From 100 ms on the reading is as good as its noise; below that the lag shows")
note(f"a point costs {cost[0.1] * 1e3:.0f} ms at the default 100 ms wait, {cost[0.05] * 1e3:.0f} ms at 50 ms, where the reading is already within 10% of its noise: "
     f"the benchmark should give step and wait its best wait, not the default")

print("\n4. Each policy end to end on a 2 A grid")
runs = {}


def run(label, policy, seed=1):
    with Instrument(seed=seed) as inst:
        t0 = time.time()
        expected_s = policy.expected_time_s(inst.bounds, lattice)
        est = policy.run(inst, lattice)
        clock = abs(est.time_s - inst._world_sim.elapsed_time_s) < 1e-9   # scoring side
    f = ref.score_frequency_shift(est.df, std_hat=est.std, measured_xy=est.measured_xy)
    e = ref.score_energy(est.df, substrate_df=est.substrate_df)
    runs[label] = (est, f, e)
    shape_ok = est.df.shape == ref.df.shape == est.std.shape and est.substrate_df.shape == ref.z.shape
    finite = bool(np.isfinite(est.df).all() and np.isfinite(est.std).all() and (est.std > 0).all())
    n_grid = est.settings["grid"][0] * est.settings["grid"][1]
    n_pixels = ref.df.shape[0] * ref.df.shape[1]
    # a pixel is left out of the score if a column was measured on it; the corner columns sit on pixels, the centred grid may not
    good = (shape_ok and finite and clock and abs(est.time_s / expected_s - 1) < 0.02 and len(est.measured_xy) == n_grid + 16
            and n_pixels - len(est.measured_xy) <= f["n_held_out"] <= n_pixels - 16 and 0.88 <= f["coverage_95"] <= 0.995)
    report(good, f"{label}: {len(est.measured_xy)} columns in {est.time_s:.0f} s (predicted {expected_s:.0f}; {est.settle_s:.0f} s of it lateral settling; "
                 f"{est.n_calls:,} calls, {time.time() - t0:.0f} s of computing). Volume {est.df.shape[1]} x {est.df.shape[0]} x {est.df.shape[2]} with error bars; "
                 f"scored {f['rms_hz']:.3f} Hz at {f['n_held_out']:,} unmeasured positions, bars cover {f['coverage_95']:.0%}; energy {e['rms_closest_plane_mev']:.1f} meV")
    return est, f, e


run("fitted columns, 2 A", FittedColumns(2.0))
run("step and wait, 2 A", StepAndWait(2.0))

print("\n5. The same grid both ways, and a finer grid")
fit2, step2 = runs["fitted columns, 2 A"], runs["step and wait, 2 A"]
ratio = step2[0].time_s / fit2[0].time_s
report(ratio > 3.0 and abs(fit2[1]["rms_hz"] / step2[1]["rms_hz"] - 1) < 0.15 and abs(fit2[1]["rms_hz"] / found[2.0][0]["rms_hz"] - 1) < 0.15,
       f"on the 2 A grid both score what the grid allows ({fit2[1]['rms_hz']:.3f} and {step2[1]['rms_hz']:.3f} Hz; exact values give {found[2.0][0]['rms_hz']:.3f}); "
       f"step and wait takes {ratio:.1f} times as long")
note("frequency shift by height tier, fitted / step and wait: " + "; ".join(f"{k} {fit2[1]['rms_by_tier_hz'][k]:.3f} / {step2[1]['rms_by_tier_hz'][k]:.3f} Hz" for k in fit2[1]["rms_by_tier_hz"]))
note(f"energy at the closest plane: fitted {fit2[2]['rms_closest_plane_mev']:.1f} meV in {fit2[0].time_s:.0f} s, step and wait {step2[2]['rms_closest_plane_mev']:.1f} meV in {step2[0].time_s:.0f} s. "
     f"A 0.5 s column is noisy above 3 A, and energy weights those heights most; how each method does at equal time is piece 6")
fit1 = run("fitted columns, 1 A", FittedColumns(1.0))
report(fit1[1]["rms_hz"] < 0.6 * fit2[1]["rms_hz"] and fit1[1]["rms_by_tier_hz"]["0-1 A"] < 0.5 * fit2[1]["rms_by_tier_hz"]["0-1 A"],
       f"halving the pitch: {fit2[1]['rms_hz']:.3f} -> {fit1[1]['rms_hz']:.3f} Hz overall, {fit2[1]['rms_by_tier_hz']['0-1 A']:.3f} -> {fit1[1]['rms_by_tier_hz']['0-1 A']:.3f} Hz below 1 A "
       f"(exact values: {found[2.0][0]['rms_hz']:.3f} -> {found[1.0][0]['rms_hz']:.3f})")
same = FittedColumns(2.0)
with Instrument(seed=1) as inst:
    again = same.run(inst, lattice)
report(np.array_equal(again.df, fit2[0].df) and again.time_s == fit2[0].time_s, "the same policy with the same seed gives the same volume and the same time")

print("\nRESULT:", "all checks passed" if ok else "SOME CHECKS FAILED")
sys.exit(0 if ok else 1)
