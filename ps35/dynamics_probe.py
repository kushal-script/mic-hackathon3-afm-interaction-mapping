"""Feasibility probe of TipVoxel's stateful dynamics.

Usage: python -I ps35/dynamics_probe.py <TipVoxel dir> <h5 path>

Question: how long must one wait for the PLL readout to be trustworthy, and can
the equilibrium frequency shift instead be recovered from the ordinary
observables (PLL readout, amplitude, phase error) without waiting?

The estimator uses ONLY MeasurementResult fields plus f0 and Q. Diagnostics and
the clean reader are used ONLY to score it.

Envelope model (docs/Probe_Dynamics.md): du/dt = [-g + i 2pi (df_eq - df_drive)] u + g,
with g = pi f0 / Q and u = r exp(i phi). Taking Im(du/dt / u):
    df_eq = df_drive + (dphi/dt + g sin(phi) / r) / (2 pi)
"""
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

tv_dir, data = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
sys.path.insert(0, str(tv_dir))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from noise import NoiseModel  # noqa: E402
from observer import fit_curve, glide_commands, stage_path  # noqa: E402
from TipVoxel_1_1 import CleanDataReader  # noqa: E402
from TipVoxel_API import Simulator  # noqa: E402


def run(sim, x, y, z_cmd, dt, n):
    return [sim.measure(x, y, z_cmd, dt) for _ in range(n)]


def estimate(prev, now, gamma, a_ref):
    """Equilibrium df at the dwell midpoint from two consecutive ordinary readings."""
    dt = now.time_s - prev.time_s
    dphi = math.remainder(now.phase_error_rad - prev.phase_error_rad, math.tau)
    drive = 0.5 * (now.frequency_shift_hz + prev.frequency_shift_hz)
    s = 0.5 * (math.sin(now.phase_error_rad) / (now.amplitude_pm / a_ref)
               + math.sin(prev.phase_error_rad) / (prev.amplitude_pm / a_ref))
    return drive + (dphi / dt + gamma * s) / math.tau


with Simulator(data) as sim, CleanDataReader(data) as truth:
    b = sim.get_bounds()
    st = sim.get_settings()
    gamma = math.pi * st.resonance_hz / st.quality_factor
    tau_z = st.z_settling_tau_s
    a_ref = st.reference_amplitude_pm
    print("bounds:", b)
    print("settings:", st)
    print(f"gamma = {gamma:.3f} 1/s (envelope time constant {1e3 / gamma:.2f} ms), tau_z = {tau_z * 1e3:.1f} ms")
    xc, yc = (sum(b["x"]) / 2, sum(b["y"]) / 2)
    z_lo, z_hi = b["z"]

    # A. wall-clock cost per call
    sim.reset(xc, yc, 3.0)
    t0 = time.perf_counter()
    run(sim, xc, yc, 3.0, 1e-3, 200)
    print(f"\nA. wall-clock per measure() call (1 ms dwell, static): {(time.perf_counter() - t0) / 200 * 1e3:.2f} ms")

    # B. conventional 'step and wait': error of the raw readout vs the target-height equilibrium value
    print("\nB. step z 3 -> 1 A at frame centre, raw PLL readout vs true equilibrium df at the TARGET height")
    target = float(truth.point(xc, yc, 1.0)["FrequencyShift"])
    start = float(truth.point(xc, yc, 3.0)["FrequencyShift"])
    print(f"   df_eq(3 A) = {start:.3f} Hz, df_eq(1 A) = {target:.3f} Hz, step = {target - start:+.3f} Hz")
    sim.reset(xc, yc, 3.0)
    hist = run(sim, xc, yc, 1.0, 1e-3, 600)
    for ms in (5, 10, 20, 50, 100, 150, 200, 300, 400, 600):
        r = hist[ms - 1]
        print(f"   wait {ms:4d} ms: readout error {r.frequency_shift_hz - target:+9.4f} Hz "
              f"({abs(r.frequency_shift_hz - target) / abs(target - start) * 100:6.2f}% of the step), amp {r.amplitude_pm:.2f} pm")

    # C. the same step, but invert the oscillator model instead of waiting
    print("\nC. same step, model-inverted estimate vs true df_eq at the actual mid-dwell stage height")
    for dt in (1e-3, 2.5e-4):
        n = int(round(0.12 / dt))
        sim.reset(xc, yc, 3.0)
        prev = sim.get_history()[0]
        errs, naive = [], []
        z_start = 3.0
        for i in range(n):
            now = sim.measure(xc, yc, 1.0, dt)
            t_mid = (i + 0.5) * dt
            z_mid = z_start + (1.0 - z_start) * (-math.expm1(-t_mid / tau_z))
            true_mid = float(truth.point(xc, yc, z_mid)["FrequencyShift"])
            errs.append(estimate(prev, now, gamma, a_ref) - true_mid)
            naive.append(now.frequency_shift_hz - sim.get_diagnostics().equilibrium_shift_hz)
            prev = now
        errs, naive = np.abs(errs), np.abs(naive)
        print(f"   dwell {dt * 1e3:5.2f} ms x {n}: estimator |err| max {errs.max():.4f} Hz, rms {np.sqrt(np.mean(errs ** 2)):.4f} Hz"
              f"  |  raw readout |lag| max {naive.max():.3f} Hz, rms {np.sqrt(np.mean(naive ** 2)):.3f} Hz")

    # D. one continuous approach over the full height range: a whole df(z) curve from a single command
    print("\nD. single command z_max -> z_min, sample while the stage settles (frame centre and a corner)")
    for label, (xs, ys) in {"centre": (xc, yc), "corner": (b["x"][0] + 0.5, b["y"][0] + 0.5)}.items():
        for dt in (5e-4, 1e-4):
            total = tau_z * math.log((z_hi - z_lo) / 0.005)
            n = int(math.ceil(total / dt))
            sim.reset(xs, ys, z_hi)
            prev = sim.get_history()[0]
            zs, est = [], []
            t0 = time.perf_counter()
            for i in range(n):
                now = sim.measure(xs, ys, z_lo, dt)
                t_mid = (i + 0.5) * dt
                zs.append(z_hi + (z_lo - z_hi) * (-math.expm1(-t_mid / tau_z)))
                est.append(estimate(prev, now, gamma, a_ref))
                prev = now
            wall = time.perf_counter() - t0
            zs, est = np.array(zs), np.array(est)
            true = np.array([float(truth.point(xs, ys, zz)["FrequencyShift"]) for zz in zs])
            e = est - true
            low = zs < 5.0
            print(f"   {label}, dwell {dt * 1e3:4.2f} ms: {n} samples in {sim.elapsed_time_s * 1e3:.0f} ms simulated ({wall:.1f} s wall);"
                  f" |err| max {np.abs(e).max():.4f} Hz, rms {np.sqrt(np.mean(e ** 2)):.4f} Hz;"
                  f" below 5 A: {low.sum()} samples, rms {np.sqrt(np.mean(e[low] ** 2)):.4f} Hz;"
                  f" df range {true.min():.2f}..{true.max():.2f} Hz")

    # E. lateral jump at constant height (XY is instantaneous in the simulator)
    print("\nE. lateral jump corner -> centre at z = 0.5 A, estimator error on successive dwells")
    for dt in (1e-3, 2.5e-4):
        sim.reset(b["x"][0] + 0.5, b["y"][0] + 0.5, 0.5)
        prev = sim.get_history()[0]
        true = float(truth.point(xc, yc, 0.5)["FrequencyShift"])
        out = []
        for i in range(4):
            now = sim.measure(xc, yc, 0.5, dt)
            out.append(f"{estimate(prev, now, gamma, a_ref) - true:+.4f}")
            raw = now.frequency_shift_hz - true
            prev = now
        print(f"   dwell {dt * 1e3:5.2f} ms: estimator errors {out} Hz; raw readout error after 4 dwells {raw:+.3f} Hz "
              f"(jump size {true - sim.get_history()[0].frequency_shift_hz:+.2f} Hz)")

    # F. is the oscillator/PLL state carried across a lateral jump? (source reading says yes: only reset() re-initialises)
    print("\nF. state carry-over: jump corner -> centre at z = 0.5 A with a 10 microsecond dwell")
    sim.reset(b["x"][0] + 0.5, b["y"][0] + 0.5, 0.5)
    before = sim.get_history()[0]
    after = sim.measure(xc, yc, 0.5, 1e-5)
    true_new = float(truth.point(xc, yc, 0.5)["FrequencyShift"])
    print(f"   readout before {before.frequency_shift_hz:+.4f} Hz, just after the jump {after.frequency_shift_hz:+.4f} Hz, "
          f"true value at the new position {true_new:+.4f} Hz")
    print("   carried over" if abs(after.frequency_shift_hz - before.frequency_shift_hz) < abs(after.frequency_shift_hz - true_new)
          else "   re-initialised at the new position")

    # G. Gate 1b: whole-glide fit (observer.fit_curve) on the real simulator, with noise from noise.py added to the readings.
    #    reset() before every glide is a convenience of this test harness, not something the algorithm does.
    plane0 = np.asarray(truth.plane("xy", 0.0).df)
    ly, lx = np.unravel_index(np.argmax(plane0), plane0.shape)
    sites = {"centre": (xc, yc), "repulsive lobe": (float(truth.axes["x"][lx]), float(truth.axes["y"][ly]))}
    rng = np.random.default_rng(2026)
    models = {"22 fm/rtHz": NoiseModel.from_file(data, quality_factor=st.quality_factor),
              "62 fm/rtHz": NoiseModel.from_file(data, quality_factor=st.quality_factor, deflection_noise_m_per_rthz=62e-15)}
    print(f"\nG. 10 A column, 100 samples plus a 20 ms hold at the bottom; thermal, oscillator and detector noise (noise.py),"
          f" Q = {st.quality_factor:g} as in the simulator")
    print("   site           | direction | glide  | simulated | fit RMS, no noise | with noise, fit RMS / mean |error at z=0|:  "
          + "  |  ".join(models))
    for label, (xs, ys) in sites.items():
        true0 = float(truth.point(xs, ys, 0.0)["FrequencyShift"])
        for direction in ("down", "up"):
            for duration in (0.25, 0.5):
                commands, dwells = glide_commands(10.0, duration, 100, tau_z, direction=direction, hold_s=0.02)
                z_start = 10.0 if direction == "down" else 0.0
                t_fine, z_fine, idx = stage_path(z_start, commands, dwells, tau_z)
                sim.reset(xs, ys, z_start)
                recs = [sim.get_history()[0]] + [sim.measure(xs, ys, cmd, dw) for cmd, dw in zip(commands, dwells)]
                t = np.array([r.time_s for r in recs])
                drive = np.array([r.frequency_shift_hz for r in recs])
                phi = np.array([r.phase_error_rad for r in recs])
                amp = np.array([r.amplitude_pm for r in recs]) / a_ref
                true = np.array([float(truth.point(xs, ys, zz)["FrequencyShift"]) for zz in z_fine[idx]])
                clean = fit_curve(t, drive, phi, amp, gamma, t_fine, z_fine, idx, 10.0)
                e0 = float(np.sqrt(np.mean((clean(z_fine[idx][1:]) - true[1:]) ** 2)))
                reading_dwells = np.concatenate([[dwells[0]], dwells])
                cells = []
                for model in models.values():
                    full, at0 = [], []
                    for _ in range(20):
                        drive_m, phi_m, amp_m, s_phi, s_f = model.apply(reading_dwells, drive, phi, amp, rng)
                        f = fit_curve(t, drive_m, phi_m, amp_m, gamma, t_fine, z_fine, idx, 10.0, sigma_phi=s_phi, sigma_f=s_f)
                        full.append(float(np.sqrt(np.mean((f(z_fine[idx][1:]) - true[1:]) ** 2))))
                        at0.append(abs(float(f(0.0)[0]) - true0))
                    cells.append(f"{np.mean(full):.3f} / {np.mean(at0):.3f}")
                print(f"   {label:14s} | {direction:9s} | {duration:4.2f} s | {sim.elapsed_time_s:7.3f} s | {e0:17.4f} |"
                      f" {cells[0]:>58s}  |  {cells[1]}")
