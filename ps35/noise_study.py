"""How fast can a column be acquired once readout noise is switched on?

Usage: python -I ps35/noise_study.py <h5 path>

Self-contained: integrates the oscillator + PLL equations documented by TipVoxel with its
default settings (it does not import or run TipVoxel) on the real frequency-shift column at
the molecule centre, then compares four ways of reading the true frequency shift:

  raw      the PLL readout taken at face value (lags the truth)
  point    equation (1) of observer.py, finite differences of the phase
  fit      equation (2) of observer.py, a smooth curve fitted to the whole glide

Noise model (an ASSUMPTION, to be replaced by the organizers' answer): white displacement
noise in the deflection detector, i.e. white phase and relative-amplitude noise per sample
with sigma = c * sqrt(1 / (2 dwell)). The PLL readout carries Kp times the same phase noise.
The dynamics themselves are noise-free, as in TipVoxel. c is set so that a PLL of bandwidth
B_ref gives the file's 0.04 Hz: sqrt(2/3) * c * B_ref^1.5 = 0.04 Hz.
"""
import math
import os
import sys

import h5py
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from observer import fit_curve, pointwise, stage_path  # noqa: E402

Q, TAU_Z, KP, KI = 3000.0, 0.015, 8.0, 300.0  # TipVoxel defaults
SIGMA_FILE = 0.04  # Hz


def glide(col_z, col_df, z_hi, duration, n, gamma):
    """Integrate the documented equations along a glide from z_hi towards 0 lasting `duration`."""
    dwell = duration / n
    tau_c = duration / math.log(z_hi / 0.01)
    if tau_c <= 1.2 * TAU_Z:  # fastest possible: one command to the bottom
        commands = [0.0] * n
    else:  # slower: a staircase of commands following an exponential
        commands = [z_hi * math.exp(-(k + 1) * dwell / tau_c) for k in range(n)]
    sub = 2 * max(1, int(round(dwell / 1e-4)))  # even, so RK4 midpoints fall on the fine grid
    t_fine, z_fine, idx = stage_path(z_hi, commands, [dwell] * n, TAU_Z, substeps=sub)
    df_fine = np.interp(z_fine, col_z, col_df)
    h = 2 * (t_fine[1] - t_fine[0])

    def rhs(y, d):
        ph = math.atan2(y[1], y[0])
        w = math.tau * (d - (y[2] + KP * ph))
        return np.array([-gamma * y[0] - w * y[1] + gamma, -gamma * y[1] + w * y[0], KI * ph])

    y = np.array([1.0, 0.0, df_fine[0]])
    states = [y]
    for i in range(0, len(t_fine) - 1, 2):
        d0, d1, d2 = df_fine[i], df_fine[i + 1], df_fine[i + 2]
        k1 = rhs(y, d0)
        k2 = rhs(y + 0.5 * h * k1, d1)
        k3 = rhs(y + 0.5 * h * k2, d1)
        k4 = rhs(y + h * k3, d2)
        y = y + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        if (i + 2) in idx_set(idx):
            states.append(y)
    s = np.array(states)
    phi, r, b = np.arctan2(s[:, 1], s[:, 0]), np.hypot(s[:, 0], s[:, 1]), s[:, 2]
    mid = (idx[1:] + idx[:-1]) // 2
    return dict(t=t_fine[idx], z=z_fine[idx], df=df_fine[idx], z_mid=z_fine[mid], df_mid=df_fine[mid],
                phi=phi, r=r, b=b, t_fine=t_fine, z_fine=z_fine, idx=idx)


_cache = {}


def idx_set(idx):
    key = id(idx)
    if key not in _cache:
        _cache.clear()
        _cache[key] = set(int(v) for v in idx)
    return _cache[key]


def rms(x):
    return float(np.sqrt(np.mean(np.square(x))))


def main(path):
    with h5py.File(path, "r") as h:
        z = h["z"][...]
        col = h["FrequencyShift"][100, 100, :].astype(float)
        f0 = float(h.attrs["resonance_frequency"])
    gamma = math.pi * f0 / Q
    rng = np.random.default_rng(2026)
    print(f"centre column: df from {col.min():.2f} to {col.max():.2f} Hz; gamma = {gamma:.2f} 1/s")
    print("all errors are RMS in Hz against the true equilibrium df at the sampled heights; noise-on values are means of 30 draws\n")

    for z_hi, n in ((10.0, 100), (10.0, 400)):
        print(f"glide {z_hi:.0f} A -> 0, {n} samples")
        print("  glide time | dwell   | raw readout | point, no noise | fit, no noise ||"
              " B_ref 20 Hz: point | fit   || B_ref 100 Hz: point | fit")
        for duration in (0.13, 0.25, 0.5, 1.0, 2.0):
            g = glide(z, col, z_hi, duration, n, gamma)
            dwell = duration / n
            drive = g["b"] + KP * g["phi"]
            raw = rms(drive[1:] - g["df"][1:])
            p0 = rms(pointwise(g["t"], drive, g["phi"], g["r"], gamma) - g["df_mid"])
            f = fit_curve(g["t"], drive, g["phi"], g["r"], gamma, g["t_fine"], g["z_fine"], g["idx"], z_hi)
            f0_err = rms(f(g["z"][1:]) - g["df"][1:])
            cells = []
            for b_ref in (20.0, 100.0):
                c = SIGMA_FILE / (math.sqrt(2 / 3) * b_ref ** 1.5)
                sig = c * math.sqrt(1 / (2 * dwell))
                pe, fe = [], []
                for _ in range(30):
                    phi_m = g["phi"] + sig * rng.standard_normal(n + 1)
                    r_m = g["r"] * (1 + sig * rng.standard_normal(n + 1))
                    drive_m = g["b"] + KP * phi_m
                    pe.append(rms(pointwise(g["t"], drive_m, phi_m, r_m, gamma) - g["df_mid"]))
                    gain = math.tau * KP + gamma * np.cos(phi_m) / r_m
                    fm = fit_curve(g["t"], drive_m, phi_m, r_m, gamma, g["t_fine"], g["z_fine"], g["idx"], z_hi,
                                   phase_gain=gain)
                    fe.append(rms(fm(g["z"][1:]) - g["df"][1:]))
                cells.append(f"{np.mean(pe):18.3f} | {np.mean(fe):5.3f}")
            print(f"  {duration:7.2f} s  | {dwell * 1e3:5.2f} ms | {raw:11.3f} | {p0:15.4f} | {f0_err:13.4f} || "
                  + " || ".join(cells))
        print()


if __name__ == "__main__":
    main(sys.argv[1])
