"""Checks of drift estimation and correction (drift.py and the drift moves of instrument.py).

Usage: python -I ps35/check_drift.py

The simulator moves the tip at a constant velocity relative to its commands. Published drift for
this kind of instrument is about 30 pm per hour (8e-5 A/s); the worlds below run from zero to
5e-3 A/s (18 A per hour, sixty times the published value).

1. Registration alone: known shifts of the true current image are recovered.
2. Calibration under drift: Q and the stage time constant are still recovered within 5%, and
   the vertical drift seen in the height legs agrees with the truth within its error bar.
3. Tracking: after a reference and four checks spread over about 45 s, the velocity estimate
   agrees with the truth within its error bars; with no drift, no correction is switched on.
4. Benefit: late in a run, columns and a pass are compared with the truth AT THE POSITIONS THE
   ALGORITHM ASKED FOR, with and without the correction. With the correction the errors must
   stay within 0.02 Hz of what the same run gives when nothing drifts.
5. Edges: drift that pushes the tip out of the stored volume does not stop the experiment, and
   heights that drift has put out of reach are reported as such.
6. No usable reference: where there is no current to register, checks are declined, cost
   nothing and change nothing.

The truth is read here, on the scoring side. The instrument never sees it.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from drift import PatchReference  # noqa: E402
from fast_reader import DATA_PATH, MemoryReader  # noqa: E402
from instrument import Instrument  # noqa: E402

ok = True
SITES = ((9.95, 9.95), (7.3, 15.5))  # molecule centre, repulsive lobe


def report(good, text):
    global ok
    ok &= bool(good)
    print(f"   {'ok  ' if good else 'FAIL'} {text}")


def rms(x):
    return float(np.sqrt(np.mean(np.square(x))))


def block(inst, reps):
    for _ in range(reps):
        for x, y in SITES:
            inst.column(x, y)


with MemoryReader(DATA_PATH) as truth:
    def true_df(x, y, z):
        return float(truth.point(x, y, z)["FrequencyShift"])

    def true_current(x, y, z):
        return float(truth.point(x, y, z)["Current"])

    print("1. Registration alone, on the true current image without noise (the default patch: 11 x 11 at 0.25 A)")
    xs, ys = 9.5 + (np.arange(11) - 5) * 0.25, 10.0 + (np.arange(11) - 5) * 0.25

    def image(dx, dy, dz):
        return np.array([[true_current(x + dx, y + dy, 0.3 + dz) for x in xs] for y in ys])

    ref = PatchReference(xs, ys, image(0, 0, 0), image(0, 0, 0.1), 0.1, margin=2)
    worst_small, worst_large = 0.0, 0.0
    for shift in ((0.01, 0, 0), (0, 0.01, 0), (0, 0, 0.01), (0.02, -0.01, 0.005), (-0.03, 0.03, -0.02)):
        worst_small = max(worst_small, float(np.max(np.abs(ref.register(image(*shift)).shift - shift))))
    for shift in ((0.1, 0.05, 0.03), (-0.2, 0.2, 0.05), (0.3, -0.25, -0.05), (-0.4, 0.4, 0.1)):
        reg = ref.register(image(*shift))
        worst_large = max(worst_large, float(np.max(np.abs(reg.shift - shift) / np.max(np.abs(shift)))))
    report(worst_small <= 0.002, f"shifts up to 0.03 A recovered within {worst_small:.4f} A (accept 0.002)")
    report(worst_large <= 0.15, f"shifts of 0.1 to 0.4 A recovered within {worst_large:.0%} of the shift (accept 15%; "
                                f"checks are null measurements, so this scale error does not reach the estimate)")
    report(ref.register(image(0.7, 0.0, 0.0)).clipped, "a shift beyond what the patch can register (0.5 A) is flagged, not reported as a value")

    worlds = {"no drift": (0.0, 0.0, 0.0),
              "published drift, 8e-5 A/s": (8e-5, 8e-5, -8e-5),
              "1e-3 A/s": (1e-3, -5e-4, 5e-4),
              "2e-3 A/s": (-2e-3, 1e-3, -1e-3),
              "5e-3 A/s": (5e-3, -5e-3, -5e-3)}

    print("\n2. Calibration under drift (three seeds each; the worst case is shown)")
    for label, v in list(worlds.items())[2:]:
        worst_q, worst_tau, worst_z = 0.0, 0.0, 0.0
        for seed in (0, 1, 2):
            with Instrument(seed=seed, drift_velocity_a_per_s=v) as inst:
                inst.start(0.5, 0.5)
                cal = inst.calibrate()
                true = inst._world_sim.get_settings()   # scoring side only
                worst_q = max(worst_q, abs(cal.quality_factor / true.quality_factor - 1))
                worst_tau = max(worst_tau, abs(cal.tau_z / true.z_settling_tau_s - 1))
                worst_z = max(worst_z, abs(cal.drift_z - v[2]) / cal.drift_z_se)
        report(worst_q <= 0.05 and worst_tau <= 0.05 and worst_z <= 3.0,
               f"{label}: Q within {worst_q:.1%}, time constant within {worst_tau:.1%} (accept 5%); vertical drift from the legs "
               f"within {worst_z:.1f} of its error bars (accept 3; the bar is {cal.drift_z_se:.0e} A/s, so the legs only catch very fast drift)")

    print("\n3. Tracking: a reference, then four checks over about 45 s (two seeds each; the worst case is shown)")
    for label, v in worlds.items():
        worst_sigma, worst_abs, se_last, on, renewed, cost = 0.0, 0.0, 0.0, [], 0, 0.0
        for seed in (3, 4):
            with Instrument(seed=seed, drift_velocity_a_per_s=v) as inst:
                inst.start(0.5, 0.5)
                inst.calibrate()
                t0 = inst.elapsed_s
                reference = inst.set_drift_reference()
                cost = inst.elapsed_s - t0
                for k in range(4):
                    block(inst, 2 if k == 0 else 6)
                    check = inst.check_drift()
                    renewed += check.new_reference
                err = check.velocity - np.array(v)
                worst_sigma = max(worst_sigma, float(np.max(np.abs(err) / check.velocity_se)))
                worst_abs = max(worst_abs, float(np.max(np.abs(err))))
                se_last = float(np.max(check.velocity_se))
                on.append(len(inst._comp_history) > 1)   # scoring side: was a correction ever switched on
                clock_ok = abs(inst.elapsed_s - inst._world_sim.elapsed_time_s) < 1e-9
        good = reference.usable and worst_sigma <= 3.0 and worst_abs <= 1e-4 and clock_ok
        if label == "no drift":
            good = good and not any(on)
        elif not label.startswith("published"):
            good = good and all(on)
        report(good, f"{label}: velocity within {worst_abs:.1e} A/s of the truth (accept 1e-4), {worst_sigma:.1f} error bars (accept 3); "
                     f"error bar {se_last:.0e} A/s; correction {'on' if all(on) else 'on in some runs' if any(on) else 'off'}"
                     f"{'; reference renewed once per run' if renewed else ''}")
    print(f"        the reference (two line scans to find the current peak, two patches) cost {cost:.1f} s; each check costs one patch, about 1.6 s")

    print("\n4. Benefit, about 40 s into a run: error against the truth at the positions asked for")

    def run(v, corrected, pauses=None):
        """Columns in blocks; with `corrected`, a reference and a check after each block. Without, the same
        time is spent holding instead, so both runs make their late measurements at the same times."""
        spent = []
        with Instrument(seed=7, drift_velocity_a_per_s=v) as inst:
            inst.start(0.5, 0.5)
            inst.calibrate()

            def drift_move(move):
                t0 = inst.elapsed_s
                if corrected:
                    move()
                    spent.append(inst.elapsed_s - t0)
                else:
                    inst.hold(pauses.pop(0))

            drift_move(inst.set_drift_reference)
            for k in range(4):
                block(inst, 2 if k == 0 else 6)
                drift_move(inst.check_drift)
            zs = np.linspace(0.1, 3.0, 30)
            col_err = []
            for _ in range(4):
                for x, y in SITES:
                    col = inst.column(x, y)
                    col_err.append(rms(col.fit(zs) - np.array([true_df(x, y, z) for z in zs])))
            rows = [(x, y) for j, y in enumerate((9.0, 11.0)) for x in (np.arange(4.0, 16.01, 0.5) if j == 0 else np.arange(16.0, 3.99, -0.5))]
            res = inst.scan_pass(0.5, rows, pixel_dwell=0.03)
            pass_err = res.shift_hz - np.array([true_df(x, y, z) for (x, y), z in zip(res.points, res.heights)])
            return float(np.mean(col_err)), rms(pass_err), spent, inst.elapsed_s

    base_col = base_pass = None
    for label in ("no drift", "1e-3 A/s", "2e-3 A/s", "5e-3 A/s"):
        v = worlds[label]
        col_c, pass_c, spent, t_end = run(v, True)
        col_u, pass_u, _, _ = run(v, False, pauses=list(spent))
        if label == "no drift":
            base_col, base_pass = col_u, pass_u   # what the instrument does when nothing drifts and nothing is corrected
            good = col_c <= base_col + 0.02 and pass_c <= base_pass + 0.02
        else:
            good = col_c <= base_col + 0.02 and pass_c <= base_pass + 0.02 and col_u > 1.5 * col_c and pass_u > 1.5 * pass_c
        report(good, f"{label}: columns below 3 A {col_c:.3f} Hz with correction, {col_u:.3f} Hz without; "
                     f"pass at 0.5 A {pass_c:.3f} Hz with, {pass_u:.3f} Hz without; drift moves took {sum(spent):.1f} s of {t_end:.0f} s")

    print("\n5. Edges of the stored volume, with no correction at all")
    with Instrument(seed=9, drift_velocity_a_per_s=(-2e-3, -2e-3, -2e-3)) as inst:
        inst.start(0.5, 0.5)
        inst.calibrate()
        block(inst, 3)
        res = inst.scan_pass(0.0, [(x, 0.0) for x in np.arange(0.0, 5.01, 0.5)], pixel_dwell=0.03)
        report(inst.range_backoffs > 0 and abs(inst.elapsed_s - inst._world_sim.elapsed_time_s) < 1e-9 and np.all(np.isfinite(res.shift_hz)),
               f"drift towards the surface and out of the field: the simulator refused {inst.range_backoffs} commands, each was pulled back inside, "
               f"and columns and an edge pass completed; time accounting still exact")
    with Instrument(seed=9, drift_velocity_a_per_s=(0.0, 0.0, 5e-3)) as inst:
        inst.start(0.5, 0.5)
        inst.calibrate()
        inst.set_drift_reference()
        for k in range(3):
            block(inst, 2 if k == 0 else 5)
            inst.check_drift()
        col = inst.column(9.95, 9.95, direction="down")
        true_floor = inst._world_sim.get_diagnostics().actual_z_a   # scoring side: where the tip really is at the end of the descent
        report(col.z_min > 0.05 and abs(col.z_min - true_floor) <= 0.01,
               f"drift away from the surface: after {inst.elapsed_s:.0f} s the closest plane is out of reach; the column reports its lowest "
               f"height as {col.z_min:.3f} A, the truth is {true_floor:.3f} A (accept 0.01)")

    print("\n6. A place with nothing to register")
    with Instrument(seed=5, drift_velocity_a_per_s=(1e-3, 0.0, 0.0)) as inst:
        inst.start(0.5, 0.5)
        inst.calibrate()
        reference = inst.set_drift_reference(x=2.0, y=2.0)
        t0 = inst.elapsed_s
        check = inst.check_drift()
        report(not reference.usable and not check.accepted and inst.elapsed_s == t0 and len(inst._comp_history) == 1,
               f"a patch at (2, 2), where the current is about 1 pA: predicted precision {np.max(reference.predicted_se_a):.2f} A, "
               f"reference marked unusable; the check was declined, cost no time and switched nothing on")

print("\nRESULT:", "all checks passed" if ok else "SOME CHECKS FAILED")
sys.exit(0 if ok else 1)
