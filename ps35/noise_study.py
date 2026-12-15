"""How fast can a column or a constant-height pass be acquired once readout noise is switched on?

Usage: python -I ps35/noise_study.py <h5 path>

Self-contained: integrates the oscillator + PLL equations documented by TipVoxel (it does not
import or run TipVoxel) on real data from the file: the column at the molecule centre, the
column over a repulsive lobe, and one row of the closest plane. Noise comes from noise.py
(thermal, oscillator and detector noise with published parameters). Q sets both the dynamics
and the noise, so each case is internally consistent.
"""
import math
import os
import sys

import h5py
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from noise import NoiseModel  # noqa: E402
from observer import fit_curve, fit_pixels, glide_commands, pixel_estimates, pointwise, stage_path  # noqa: E402

TAU_Z, KP, KI = 0.015, 8.0, 300.0  # TipVoxel defaults
DRAWS = 20
# label, Q (dynamics and noise), deflection noise density
CASES = (("standard: Q 10,000, 22 fm/rtHz", 10_000.0, 22e-15),
         ("simulator's Q: 3,000, 22 fm/rtHz", 3_000.0, 22e-15),
         ("noisy sensor: Q 10,000, 62 fm/rtHz", 10_000.0, 62e-15),
         ("smoothing reading: Q 10,000, 5.5 fm/rtHz", 10_000.0, 5.5e-15))


def rk4_step(y, h, gamma, d0, d1, d2):
    """One RK4 step of (Re u, Im u, b); d0, d1, d2 are df_eq at the start, middle and end."""
    def rhs(v, d):
        ph = math.atan2(v[1], v[0])
        w = math.tau * (d - (v[2] + KP * ph))
        return np.array([-gamma * v[0] - w * v[1] + gamma, -gamma * v[1] + w * v[0], KI * ph])

    k1 = rhs(y, d0)
    k2 = rhs(y + 0.5 * h * k1, d1)
    k3 = rhs(y + 0.5 * h * k2, d1)
    k4 = rhs(y + h * k3, d2)
    return y + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)


def glide(col_z, col_df, z_hi, duration, n, gamma, direction="down", hold_s=0.0):
    """Integrate the documented equations along one glide; noise-free readings at the end of every call."""
    commands, dwells = glide_commands(z_hi, duration, n, TAU_Z, direction=direction, hold_s=hold_s)
    t_fine, z_fine, idx = [0.0], [z_hi if direction == "down" else 0.0], [0]
    y = None
    states = []
    for cmd, dwell in zip(commands, dwells):
        sub = 2 * max(1, int(round(dwell / 1e-4)))  # even: RK4 midpoints fall on the fine grid
        tt, zz, _ = stage_path(z_fine[-1], [cmd], [dwell], TAU_Z, substeps=sub)
        df_call = np.interp(zz, col_z, col_df)
        if y is None:
            y = np.array([1.0, 0.0, df_call[0]])  # start at equilibrium, as reset() does
            states.append(y)
        h = dwell / (sub // 2)
        for i in range(0, sub, 2):
            y = rk4_step(y, h, gamma, df_call[i], df_call[i + 1], df_call[i + 2])
        states.append(y)
        t_fine.extend(t_fine[-1] + tt[1:])
        z_fine.extend(zz[1:])
        idx.append(len(z_fine) - 1)
    t_fine, z_fine, idx, s = np.array(t_fine), np.array(z_fine), np.array(idx), np.array(states)
    df_fine = np.interp(z_fine, col_z, col_df)
    mid = (idx[1:] + idx[:-1]) // 2
    phi, r, b = np.arctan2(s[:, 1], s[:, 0]), np.hypot(s[:, 0], s[:, 1]), s[:, 2]
    return dict(t=t_fine[idx], z=z_fine[idx], df=df_fine[idx], df_mid=df_fine[mid],
                dwells=np.concatenate([[dwells[0]], dwells]),  # the starting reading is given the first dwell
                phi=phi, r=r, drive=b + KP * phi, t_fine=t_fine, z_fine=z_fine, idx=idx)


def rms(x):
    return float(np.sqrt(np.mean(np.square(x))))


def noisy_fit(g, z_hi, gamma, model, rng):
    drive_m, phi_m, r_m, sig_phi, sig_f = model.apply(g["dwells"], g["drive"], g["phi"], g["r"], rng)
    fit = fit_curve(g["t"], drive_m, phi_m, r_m, gamma, g["t_fine"], g["z_fine"], g["idx"], z_hi,
                    sigma_phi=sig_phi, sigma_f=sig_f)
    return fit, (drive_m, phi_m, r_m)


def main(path):
    with h5py.File(path, "r") as h:
        z = h["z"][...]
        plane0 = h["FrequencyShift"][:, :, 0].astype(float)
        ly, lx = np.unravel_index(np.argmax(plane0), plane0.shape)
        columns = {"molecule centre": h["FrequencyShift"][100, 100, :].astype(float),
                   "repulsive lobe": h["FrequencyShift"][ly, lx, :].astype(float)}
        row = plane0[ly, ::5]  # one row of the closest plane through the lobe, 0.5 A spacing
    base = NoiseModel.from_file(path)
    rng = np.random.default_rng(2026)
    z_hi, n = 10.0, 100
    print(f"errors are RMS in Hz against the true equilibrium df; noise-on values are means of {DRAWS} draws\n")

    print("TABLE 1. Glide 10 A -> 0, 100 samples, no hold")
    for name, col in columns.items():
        cases = CASES if name == "molecule centre" else CASES[:1]
        for label, q, nq in cases:
            model = NoiseModel(base.f0_hz, base.stiffness_n_per_m, base.amplitude_m, quality_factor=q,
                               deflection_noise_m_per_rthz=nq)
            gamma = math.pi * base.f0_hz / q
            print(f"  {name} | {label} | 0.04 Hz at {model.bandwidth_for(0.04):.1f} Hz bandwidth")
            print("    glide time | raw readout | eq(1) no noise | eq(2) no noise | eq(1) with noise | eq(2) with noise | share inside 95% band")
            for duration in (0.13, 0.25, 0.5, 1.0, 2.0):
                g = glide(z, col, z_hi, duration, n, gamma)
                raw = rms(g["drive"][1:] - g["df"][1:])
                p0 = rms(pointwise(g["t"], g["drive"], g["phi"], g["r"], gamma) - g["df_mid"])
                clean = fit_curve(g["t"], g["drive"], g["phi"], g["r"], gamma, g["t_fine"], g["z_fine"], g["idx"], z_hi)
                f0_err = rms(clean(g["z"][1:]) - g["df"][1:])
                errs, p_noise, inside = [], [], []
                for _ in range(DRAWS):
                    fit, (drive_m, phi_m, r_m) = noisy_fit(g, z_hi, gamma, model, rng)
                    e = fit(g["z"][1:]) - g["df"][1:]
                    errs.append(rms(e))
                    inside.append(np.mean(np.abs(e) <= 1.96 * fit.std(g["z"][1:])))
                    p_noise.append(rms(pointwise(g["t"], drive_m, phi_m, r_m, gamma) - g["df_mid"]))
                print(f"    {duration:7.2f} s  | {raw:11.3f} | {p0:14.4f} | {f0_err:14.4f} | {np.mean(p_noise):16.3f} |"
                      f" {np.mean(errs):16.3f} | {np.mean(inside):.2f}")
            print()

    label, q, nq = CASES[0]
    model = NoiseModel(base.f0_hz, base.stiffness_n_per_m, base.amplitude_m, quality_factor=q, deflection_noise_m_per_rthz=nq)
    gamma = math.pi * base.f0_hz / q
    print(f"TABLE 2. The closest plane: 0.25 s and 0.5 s glides on each column ({label})")
    print("    column          | schedule                 | total time | lowest height | full RMS | mean |error at z = 0|")
    for name, col in columns.items():
        for duration in (0.25, 0.5):
            for sched, kw in (("down, no hold", dict()), ("down + 20 ms hold", dict(hold_s=0.02)),
                              ("down + 50 ms hold", dict(hold_s=0.05)), ("20 ms hold + up", dict(direction="up", hold_s=0.02))):
                g = glide(z, col, z_hi, duration, n, gamma, **kw)
                full, at0 = [], []
                for _ in range(DRAWS):
                    fit, _ = noisy_fit(g, z_hi, gamma, model, rng)
                    full.append(rms(fit(g["z"][1:]) - g["df"][1:]))
                    at0.append(abs(float(fit(0.0)[0]) - col[0]))
                print(f"    {name:15s} | {sched:24s} | {g['t'][-1]:8.3f} s | {g['z'].min():11.4f} A | {np.mean(full):8.3f} | {np.mean(at0):.3f}")
    print()

    print(f"TABLE 3. Constant-height pass along one real row of the closest plane ({len(row)} pixels, 0.5 A apart,"
          f" df from {row.min():.2f} to {row.max():.2f} Hz; {label})")
    print("    dwell per pixel | calls per pixel | call length | per-pixel error, no noise | with noise, no lateral smoothing | share inside 95% band")
    for pixel_dwell in (0.010, 0.020, 0.040):
        for calls in (1, 4, 8, 16):
            call = pixel_dwell / calls
            if call > 0.0101 or call < 0.0012:
                continue
            steps = max(1, int(round(call / 2e-4)))  # RK4 steps per call
            h = call / steps
            y = np.array([1.0, 0.0, row[0]])
            states = [y]
            for value in row:  # the lateral jump is instantaneous: df_eq is constant within a pixel
                for _ in range(calls):
                    for _ in range(steps):
                        y = rk4_step(y, h, gamma, value, value, value)
                    states.append(y)
            s = np.array(states)
            phi, r, b = np.arctan2(s[:, 1], s[:, 0]), np.hypot(s[:, 0], s[:, 1]), s[:, 2]
            drive = b + KP * phi
            t = np.arange(len(s)) * call
            ends = np.arange(1, len(row) + 1) * calls
            clean = rms(pixel_estimates(t, drive, phi, r, gamma, ends)[1:] - row[1:])
            full, inside = [], []
            for _ in range(DRAWS):
                drive_m, phi_m, r_m, sig_phi, sig_f = model.apply(np.full(len(t), call), drive, phi, r, rng)
                est, std = fit_pixels(t, drive_m, phi_m, r_m, gamma, ends, sigma_phi=sig_phi, sigma_f=sig_f)
                full.append(rms(est[1:] - row[1:]))
                inside.append(np.mean(np.abs(est[1:] - row[1:]) <= 1.96 * std[1:]))
            print(f"    {pixel_dwell * 1e3:8.0f} ms     | {calls:15d} | {call * 1e3:8.2f} ms | {clean:24.4f} | {np.mean(full):31.3f} | {np.mean(inside):.2f}")


if __name__ == "__main__":
    main(sys.argv[1])
