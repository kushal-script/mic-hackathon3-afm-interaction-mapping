"""Checks of the instrument layer (instrument.py) against the build plan's "done when".

Usage: python -I ps35/check_instrument.py

1. Rules: one approach only, nothing measured before calibration, time accounting, nothing of
   the simulator exposed.
2. Calibration: the damping (Q) and the stage time constant are recovered within 5% from
   readings alone, for three different sets of true instrument settings.
3. Columns: with the calibrated values (not the true ones), a 10 A column taken in 0.5 s is
   within 0.05 Hz of the truth overall and within 0.1 Hz at the closest plane.
4. Passes: per-pixel error bars of a constant-height pass cover the truth 90-98% of the time.

The truth is read here, on the scoring side, from the data file. The instrument never sees it.
"""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fast_reader import DATA_PATH, MemoryReader  # noqa: E402
from instrument import Instrument, RuleViolation  # noqa: E402

ok = True


def report(good, text):
    global ok
    ok &= bool(good)
    print(f"   {'ok  ' if good else 'FAIL'} {text}")


def rms(x):
    return float(np.sqrt(np.mean(np.square(x))))


with MemoryReader(DATA_PATH) as truth:
    def true_df(x, y, z):
        return float(truth.point(x, y, max(z, 0.0))["FrequencyShift"])

    print("1. Rules")
    with Instrument(seed=1) as inst:
        try:
            inst.column(9.95, 9.95)
            report(False, "a column before start() was allowed")
        except RuleViolation:
            report(True, "measuring before start() is refused")
        inst.start(0.5, 0.5)
        try:
            inst.start(5.0, 5.0)
            report(False, "a second start() was allowed")
        except RuleViolation:
            report(True, "a second start() is refused")
        try:
            inst.column(9.95, 9.95)
            report(False, "a column before calibrate() was allowed")
        except RuleViolation:
            report(True, "measuring before calibrate() is refused")
        cal = inst.calibrate()
        inst.column(9.95, 9.95)
        inst.column(7.3, 15.5)
        sim_time = inst._world_sim.elapsed_time_s  # scoring side: compare with the simulator's own clock
        report(abs(inst.elapsed_s - sim_time) < 1e-9, f"elapsed time equals the simulator's clock ({inst.elapsed_s:.3f} s)")
        report(abs(inst.settle_s - 2 * 3 * cal.tau_z) < 1e-9 and abs(inst.free_jump_time_s - (inst.elapsed_s - inst.settle_s)) < 1e-12,
               f"two lateral jumps charged {inst.settle_s * 1e3:.0f} ms of settling; time with free jumps {inst.free_jump_time_s:.3f} s")
        public = [name for name in dir(inst) if not name.startswith("_")]
        leaks = [name for name in public if any(word in name.lower() for word in ("sim", "diagnos", "setting", "reader", "truth"))]
        report(not leaks, f"no public attribute exposes the simulator ({len(public)} public names checked)")
    with Instrument(seed=1, lateral_settle_s=0.0) as inst:
        inst.start(0.5, 0.5)
        inst.calibrate()
        inst.column(9.95, 9.95)
        report(inst.settle_s == 0.0, "with lateral_settle_s = 0 no settling is charged (the simulator's own rule)")

    print("\n2. Calibration from readings alone (three seeds each; the worst case is shown)")
    worlds = {"simulator defaults (Q 3,000, 15 ms)": dict(),
              "Q 10,000, 10 ms, stronger PLL": dict(quality_factor=10_000.0, z_settling_tau_s=0.010, pll_kp_hz_per_rad=12.0,
                                                    pll_ki_hz_per_rad_s=450.0),
              "Q 5,000, 25 ms, weaker PLL": dict(quality_factor=5_000.0, z_settling_tau_s=0.025, pll_kp_hz_per_rad=6.0,
                                                 pll_ki_hz_per_rad_s=200.0)}
    for label, world in worlds.items():
        worst = dict(q=0.0, tau=0.0, phase=0.0, thermal=0.0)
        cost = 0.0
        for seed in (0, 1, 2):
            with Instrument(seed=seed, **world) as inst:
                inst.start(0.5, 0.5)
                cal = inst.calibrate()
                true = inst._world_sim.get_settings()   # scoring side only
                model = inst._world_noise
                worst["q"] = max(worst["q"], abs(cal.quality_factor / true.quality_factor - 1))
                worst["tau"] = max(worst["tau"], abs(cal.tau_z / true.z_settling_tau_s - 1))
                worst["phase"] = max(worst["phase"], abs(cal.phase_density / model.phase_density - 1))
                worst["thermal"] = max(worst["thermal"], abs(cal.thermal_density / model.thermal_density - 1))
                cost = cal.time_s
        report(worst["q"] <= 0.05 and worst["tau"] <= 0.05,
               f"{label}: Q within {worst['q']:.1%}, time constant within {worst['tau']:.1%} (accept 5%); "
               f"noise densities within {worst['phase']:.0%} and {worst['thermal']:.0%}; cost {cost:.2f} s")

    print("\n3. Columns with calibrated values: 10 A in 0.5 s plus a 20 ms hold, alternating down and up")
    sites = {"molecule centre": (9.95, 9.95), "repulsive lobe": (7.3, 15.5)}
    for label, world in list(worlds.items())[:2]:
        errs, at0, inside, times = [], [], [], []
        with Instrument(seed=11, **world) as inst:
            inst.start(0.5, 0.5)
            inst.calibrate()
            for rep in range(6):
                for x, y in sites.values():
                    col = inst.column(x, y, z_hi=10.0, duration=0.5, hold_s=0.02)
                    zs = np.clip(col.z_samples[1:], 0.0, 10.0)
                    tr = np.array([true_df(x, y, z) for z in zs])
                    e = col.fit(zs) - tr
                    errs.append(rms(e))
                    inside.append(float(np.mean(np.abs(e) <= 1.96 * col.fit.std(zs))))
                    at0.append(abs(float(col.fit(0.0)[0]) - true_df(x, y, 0.0)))
                    times.append(col.t_end - col.t_start)
        report(np.mean(errs) <= 0.05 and np.mean(at0) <= 0.1,
               f"{label}: RMS error {np.mean(errs):.3f} Hz (accept 0.05), at the closest plane {np.mean(at0):.3f} Hz (accept 0.1), "
               f"95% bands cover {np.mean(inside):.0%}; {np.mean(times):.2f} s per column including settling")

    print("\n4. Constant-height passes at the closest plane: 5 rows of 40 pixels, 0.5 A apart, 30 ms per pixel, serpentine")
    for label, world in list(worlds.items())[:2]:
        with Instrument(seed=21, **world) as inst:
            inst.start(0.5, 0.5)
            inst.calibrate()
            rows = []
            for j, y in enumerate((6.0, 8.0, 10.0, 12.0, 14.0)):
                xs = np.arange(40) * 0.5
                rows += [(x, y) for x in (xs if j % 2 == 0 else xs[::-1])]
            res = inst.scan_pass(0.0, rows, pixel_dwell=0.03)
            tr = np.array([true_df(x, y, 0.0) for x, y in res.points])
            e = res.shift_hz - tr
            cover = float(np.mean(np.abs(e) <= 1.96 * res.std_hz))
            report(0.90 <= cover <= 0.98,
                   f"{label}: per-pixel RMS error {rms(e):.3f} Hz, mean error bar {np.mean(res.std_hz):.3f} Hz, "
                   f"95% bands cover {cover:.0%} (accept 90-98%); {res.t_end - res.t_start:.2f} s for {len(rows)} pixels")

print("\nRESULT:", "all checks passed" if ok else "SOME CHECKS FAILED")
sys.exit(0 if ok else 1)
