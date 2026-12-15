"""How fast can a column or a constant-height pass be acquired once readout noise is switched on?

Usage: python -I ps35/noise_study.py <h5 path>

Self-contained: integrates the oscillator + PLL equations documented by TipVoxel with its
default settings (it does not import or run TipVoxel) on real data from the file:
the column at the molecule centre, the column over a repulsive lobe, and one row of the
closest plane.

Noise model (an ASSUMPTION until the organizers answer): white detector noise, see
observer.detector_phase_sigma. Phase and relative amplitude get independent noise per reading;
the PLL readout carries Kp times the same phase noise; the dynamics themselves are noise-free,
as in TipVoxel. B_ref is the PLL bandwidth at which that noise would give the file's 0.04 Hz.
"""
import math
import os
import sys

import h5py
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from observer import (detector_phase_sigma, fit_curve, glide_commands, pixel_estimates,  # noqa: E402
                      pointwise, stage_path)

Q, TAU_Z, KP, KI = 3000.0, 0.015, 8.0, 300.0  # TipVoxel defaults
SIGMA_FILE = 0.04  # Hz
DRAWS = 20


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
    """Integrate the documented equations along one glide; readings at the end of every call."""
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
    return dict(t=t_fine[idx], z=z_fine[idx], df=df_fine[idx], df_mid=df_fine[mid], dwells=np.array(dwells),
                phi=np.arctan2(s[:, 1], s[:, 0]), r=np.hypot(s[:, 0], s[:, 1]), b=s[:, 2],
                t_fine=t_fine, z_fine=z_fine, idx=idx)


def rms(x):
    return float(np.sqrt(np.mean(np.square(x))))


def noisy_fit(g, z_hi, gamma, b_ref, rng):
    n = len(g["t"])
    sig = detector_phase_sigma(np.concatenate([[g["dwells"][0]], g["dwells"]]), SIGMA_FILE, b_ref)
    phi_m = g["phi"] + sig * rng.standard_normal(n)
    r_m = g["r"] * (1 + sig * rng.standard_normal(n))
    drive_m = g["b"] + KP * phi_m
    gain = math.tau * KP + gamma * np.cos(phi_m) / r_m
    fit = fit_curve(g["t"], drive_m, phi_m, r_m, gamma, g["t_fine"], g["z_fine"], g["idx"], z_hi,
                    phase_gain=gain, sigma_phi=sig)
    return fit, (drive_m, phi_m, r_m)


def main(path):
    with h5py.File(path, "r") as h:
        z = h["z"][...]
        f0 = float(h.attrs["resonance_frequency"])
        plane0 = h["FrequencyShift"][:, :, 0].astype(float)
        ly, lx = np.unravel_index(np.argmax(plane0), plane0.shape)
        columns = {"molecule centre": h["FrequencyShift"][100, 100, :].astype(float),
                   "repulsive lobe": h["FrequencyShift"][ly, lx, :].astype(float)}
        row = plane0[ly, ::5]  # one row of the closest plane through the lobe, 0.5 A spacing
    gamma = math.pi * f0 / Q
    rng = np.random.default_rng(2026)
    z_hi, n = 10.0, 100
    print(f"gamma = {gamma:.2f} 1/s; repulsive-lobe column is at index [y={ly}, x={lx}]")
    print(f"errors are RMS in Hz against the true equilibrium df; noise-on values are means of {DRAWS} draws\n")

    print("TABLE 1. Glide 10 A -> 0, 100 samples, no hold")
    for name, col in columns.items():
        print(f"  {name}: df from {col[:1001].min():.2f} to {col[:1001].max():.2f} Hz over 0-10 A, df(0) = {col[0]:.2f} Hz")
        print("    glide time | raw readout | eq(1) no noise | eq(2) no noise | eq(1) noise, 20 Hz |"
              " eq(2) noise: B_ref 10 Hz | 20 Hz | 100 Hz | share inside 95% band (20 Hz)")
        for duration in (0.13, 0.25, 0.5, 1.0, 2.0):
            g = glide(z, col, z_hi, duration, n, gamma)
            drive = g["b"] + KP * g["phi"]
            raw = rms(drive[1:] - g["df"][1:])
            p0 = rms(pointwise(g["t"], drive, g["phi"], g["r"], gamma) - g["df_mid"])
            clean = fit_curve(g["t"], drive, g["phi"], g["r"], gamma, g["t_fine"], g["z_fine"], g["idx"], z_hi)
            f0_err = rms(clean(g["z"][1:]) - g["df"][1:])
            res, p_noise, inside = {}, [], []
            for b_ref in (10.0, 20.0, 100.0):
                errs = []
                for _ in range(DRAWS):
                    fit, (drive_m, phi_m, r_m) = noisy_fit(g, z_hi, gamma, b_ref, rng)
                    e = fit(g["z"][1:]) - g["df"][1:]
                    errs.append(rms(e))
                    if b_ref == 20.0:
                        inside.append(np.mean(np.abs(e) <= 1.96 * fit.std(g["z"][1:])))
                        p_noise.append(rms(pointwise(g["t"], drive_m, phi_m, r_m, gamma) - g["df_mid"]))
                res[b_ref] = np.mean(errs)
            print(f"    {duration:7.2f} s  | {raw:11.3f} | {p0:14.4f} | {f0_err:14.4f} | {np.mean(p_noise):18.3f} |"
                  f" {res[10.0]:23.3f} | {res[20.0]:5.3f} | {res[100.0]:6.3f} | {np.mean(inside):.2f}")
        print()

    print("TABLE 2. The closest plane: 0.25 s glide on each column, B_ref = 20 Hz")
    print("    column          | schedule                 | total time | lowest height | full RMS | mean |error at z = 0|")
    for name, col in columns.items():
        for label, kw in (("down, no hold", dict()), ("down + 20 ms hold", dict(hold_s=0.02)),
                          ("down + 50 ms hold", dict(hold_s=0.05)), ("20 ms hold + up", dict(direction="up", hold_s=0.02))):
            g = glide(z, col, z_hi, 0.25, n, gamma, **kw)
            full, at0 = [], []
            for _ in range(DRAWS):
                fit, _ = noisy_fit(g, z_hi, gamma, 20.0, rng)
                full.append(rms(fit(g["z"][1:]) - g["df"][1:]))
                at0.append(abs(float(fit(0.0)[0]) - col[0]))
            print(f"    {name:15s} | {label:24s} | {g['t'][-1]:8.3f} s | {g['z'].min():11.4f} A | {np.mean(full):8.3f} | {np.mean(at0):.3f}")
    print()

    print(f"TABLE 3. Constant-height pass along one real row of the closest plane ({len(row)} pixels, 0.5 A apart,"
          f" df from {row.min():.2f} to {row.max():.2f} Hz)")
    print("    dwell per pixel | calls per pixel | call length | eq(2) per-pixel error, no noise | with noise, B_ref 20 Hz (no lateral smoothing)")
    for pixel_dwell in (0.010, 0.020):
        for calls in (1, 4, 8):
            call = pixel_dwell / calls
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
            t = np.arange(len(s)) * call
            ends = np.arange(1, len(row) + 1) * calls
            clean = rms(pixel_estimates(t, b + KP * phi, phi, r, gamma, ends)[1:] - row[1:])
            sig = float(detector_phase_sigma(call, SIGMA_FILE, 20.0))
            noisy = []
            for _ in range(DRAWS):
                phi_m = phi + sig * rng.standard_normal(len(t))
                r_m = r * (1 + sig * rng.standard_normal(len(t)))
                noisy.append(rms(pixel_estimates(t, b + KP * phi_m, phi_m, r_m, gamma, ends)[1:] - row[1:]))
            print(f"    {pixel_dwell * 1e3:8.0f} ms     | {calls:15d} | {call * 1e3:8.2f} ms | {clean:31.4f} | {np.mean(noisy):.3f}")


if __name__ == "__main__":
    main(sys.argv[1])
