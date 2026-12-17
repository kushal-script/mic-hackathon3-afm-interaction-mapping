"""Checks of the conversion from frequency shift to force and energy (pes.py).

Usage: python -I ps35/check_pes.py

1. Forward model: matches the Bessel-function result for a sinusoidal force gradient, the two
   forms of the forward integral agree, and the matrix form agrees with direct evaluation.
2. A test well of known depth (150 meV Morse, three decay lengths): the conversion recovers
   depth and force minimum within 2%; Sader-Jarvis is shown beside it.
3. With noise on the frequency shift, the error bars on the energy cover the truth.
4. End to end on the simulator: a column measured by the instrument layer and converted,
   against the conversion of the true, noise-free column.
5. Sensor constants from a file: the stiffness, which TipVoxel's format does not require, is the
   file's by default, may be passed in, and is asked for by name when the file lacks it.
"""
import math
import os
import sys

import numpy as np
from scipy.special import j1

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pes import (Conversion, Sensor, convert_curve, frequency_shift_from_force,  # noqa: E402
                 frequency_shift_from_gradient, sader_jarvis)

ok = True
sensor = Sensor(28520.0, 2080.0, 0.40)
A = sensor.amplitude_a


def report(good, text):
    global ok
    ok &= bool(good)
    print(f"   {'ok  ' if good else 'FAIL'} {text}")


def morse(depth_mev, decay_a, z_min_a=1.5):
    """Energy (meV), force (pN) and force gradient (N/m) of a Morse well."""
    e = lambda z: np.exp(-(np.asarray(z, dtype=float) - z_min_a) / decay_a)
    u = lambda z: depth_mev * ((1 - e(z)) ** 2 - 1)
    f = lambda z: -depth_mev * 2 * (1 - e(z)) * e(z) / decay_a * 1.602176634          # meV/A -> pN
    k = lambda z: depth_mev * (2 * e(z) * e(z) - 2 * (1 - e(z)) * e(z)) / decay_a ** 2 * 0.01602176634  # meV/A^2 -> N/m
    return u, f, k


print("1. Forward model")
z = np.linspace(0.0, 5.0, 501)
worst = 0.0
for lam in (4.0, 2.0, 1.0, 0.8, 0.5):
    q = 2 * math.pi / lam
    num = frequency_shift_from_gradient(lambda t: np.cos(q * t), z, sensor)
    ana = sensor.f0_hz / (2 * sensor.stiffness_n_per_m) * 2 * j1(q * A) / (q * A) * np.cos(q * (z + A))
    worst = max(worst, float(np.max(np.abs(num - ana)) / np.max(np.abs(ana))))
report(worst < 1e-9, f"sinusoidal force gradient, wavelengths 0.5-4 A: largest relative deviation from the Bessel formula {worst:.1e}")
blind = float(np.max(np.abs(frequency_shift_from_gradient(lambda t: np.cos(2 * math.pi / (2 * math.pi * A / 3.8317) * t), z, sensor))))
report(blind < 1e-4 * sensor.f0_hz / (2 * sensor.stiffness_n_per_m), f"at the blind wavelength (0.656 A) the response is {blind:.1e} Hz per N/m")
u, f, k = morse(150.0, 0.55)
zz = np.linspace(0.6, 10.0, 400)
a, b = frequency_shift_from_force(f, zz, sensor), frequency_shift_from_gradient(k, zz, sensor)
report(np.max(np.abs(a - b)) < 1e-8 * np.max(np.abs(a)), f"force form and gradient form of the integral agree ({np.max(np.abs(a - b)):.1e} Hz of {np.max(np.abs(a)):.1f})")
conv = Conversion(sensor, 10.0)
rng = np.random.default_rng(0)
coef = rng.standard_normal(conv.n_basis)
direct = frequency_shift_from_gradient(lambda t: conv.gradient_matrix(t) @ coef, conv.z_eval, sensor, n_nodes=400)
dev = float(np.max(np.abs(conv.K @ coef - direct)) / np.max(np.abs(direct)))
report(dev < 1e-3, f"matrix form against direct evaluation with 400 nodes, random rough coefficients: relative deviation {dev:.1e}")

print("\n2. Test wells of known depth: -150 meV, minimum at 1.5 A, data from 0.9 A to 10 A (shifted so the data start at 0)")
print("   decay length | conversion: depth, force minimum | Sader-Jarvis: depth, force minimum   (true depth -150.00 meV)")
for decay in (0.30, 0.55, 0.80):
    shift = 0.9                                      # the data start 0.6 A inside the minimum, on the repulsive wall
    u, f, k = morse(150.0, decay, z_min_a=1.5 - shift)
    conv = Conversion(sensor, 10.0)
    df = frequency_shift_from_gradient(k, conv.z_eval, sensor, n_nodes=200)
    fit = conv.solve(df)
    zf = np.linspace(0.0, 10.0, 4001)
    e_fit, f_fit = fit.energy_mev(zf), fit.force_pn(zf)
    gauge = u(10.0) + (zf - 10.0) * (-f(10.0) / 1.602176634)      # the convention: zero energy and force at the top
    e_true, f_true = u(zf) - gauge, f(zf) - f(10.0)
    zu = np.arange(0.0, 10.0001, 0.01)
    e_sj, f_sj = sader_jarvis(zu, frequency_shift_from_gradient(k, zu, sensor, n_nodes=200), sensor)
    d_err = e_fit.min() / e_true.min() - 1
    f_err = f_fit.min() / f_true.min() - 1
    report(abs(d_err) <= 0.02 and abs(f_err) <= 0.02,
           f"{decay:.2f} A | {e_fit.min():8.2f} meV ({d_err:+.2%}), {f_fit.min():7.1f} pN ({f_err:+.2%}) | "
           f"{e_sj.min():8.2f} meV ({e_sj.min() / e_true.min() - 1:+.2%}), {f_sj.min():7.1f} pN ({f_sj.min() / f_true.min() - 1:+.2%})"
           f"   (true force minimum {f_true.min():.1f} pN)")

print("\n3. With noise: 0.04 Hz independent noise on 100 heights, 300 draws (0.55 A well)")
u, f, k = morse(150.0, 0.55, z_min_a=0.6)
conv = Conversion(sensor, 10.0)
df = frequency_shift_from_gradient(k, conv.z_eval, sensor, n_nodes=200)
zc = np.linspace(0.0, 6.0, 61)
truth_e = u(zc) - (u(10.0) + (zc - 10.0) * (-f(10.0) / 1.602176634))
inside, depth = [], []
for _ in range(300):
    fit = conv.solve(df + 0.04 * rng.standard_normal(len(df)), sigma=np.full(len(df), 0.04))
    e = fit.energy_mev(zc)
    inside.append(np.abs(e - truth_e) <= 1.96 * fit.energy_std_mev(zc))
    depth.append(e.min())
cover = float(np.mean(inside))
report(0.90 <= cover <= 0.99, f"energy error bars cover the truth {cover:.0%} of the time (accept 90-99%); "
       f"depth {np.mean(depth):.1f} +/- {np.std(depth):.1f} meV, mean error bar {np.mean(fit.energy_std_mev(zc)):.1f} meV")

print("\n4. End to end on the simulator: instrument column -> conversion, against the true column converted without noise")
from fast_reader import DATA_PATH, MemoryReader  # noqa: E402
from instrument import Instrument  # noqa: E402
real = Sensor.from_file(DATA_PATH)
zc = np.linspace(0.0, 6.0, 61)
with MemoryReader(DATA_PATH) as truth, Instrument(seed=5) as inst:
    inst.start(0.5, 0.5)
    inst.calibrate()
    conv = Conversion(real, 10.0)
    sites = {"molecule centre": (9.95, 9.95), "repulsive lobe": (7.3, 15.5), "bare gold corner": (0.5, 0.5)}
    for label, (x, y) in sites.items():
        true_df = np.array([float(truth.point(x, y, zz)["FrequencyShift"]) for zz in conv.z_eval])
        ref = conv.solve(true_df)
        errs, inside = [], []
        for _ in range(6):
            col = inst.column(x, y, z_hi=10.0, duration=0.5)
            fit = convert_curve(col.fit, real)
            e = fit.energy_mev(zc) - ref.energy_mev(zc)
            errs.append(e)
            inside.append(np.abs(e) <= 1.96 * fit.energy_std_mev(zc))
        errs = np.array(errs)
        cover = float(np.mean(inside))
        zs = np.arange(0.0, 10.0001, 0.01)
        e_sj, _ = sader_jarvis(zs, np.array([float(truth.point(x, y, zz)["FrequencyShift"]) for zz in zs]), real)
        report(cover >= 0.85, f"{label}: reference energy at the closest plane {ref.energy_mev(0.0)[0]:8.1f} meV "
               f"(Sader-Jarvis {e_sj[0]:8.1f}); measured columns are off by {np.sqrt(np.mean(errs ** 2)):.1f} meV RMS over 0-6 A, "
               f"{np.sqrt(np.mean(errs[:, 0] ** 2)):.1f} meV at the closest plane; error bars cover {cover:.0%} (accept 85% or more)")

print("\n5. Sensor constants from a file")
import tempfile  # noqa: E402

import h5py  # noqa: E402
with tempfile.TemporaryDirectory() as folder:
    bare = os.path.join(folder, "no_spring_constant.h5")
    with h5py.File(bare, "w") as h:   # the attributes TipVoxel's format requires, and no stiffness
        h.attrs.update(resonance_frequency=25000.0, resonance_frequency_unit="Hz", oscillation_amplitude=50.0, oscillation_amplitude_unit="pm")
    try:
        Sensor.from_file(bare)
        message = ""
    except ValueError as error:
        message = str(error)
    given = Sensor.from_file(bare, stiffness_n_per_m=1800.0)
    report("'spring_constant'" in message and "stiffness_n_per_m" in message and given == Sensor(25000.0, 1800.0, 0.5)
           and Sensor.from_file(DATA_PATH) == real and real.stiffness_n_per_m == 2080.0
           and Sensor.from_file(DATA_PATH, stiffness_n_per_m=1500.0).stiffness_n_per_m == 1500.0,
           f"the real file's stiffness by default ({real.stiffness_n_per_m:g} N/m) or the one passed in; a file without "
           f"'spring_constant' is refused with a message naming it, and opens with stiffness_n_per_m: {given}")

print("\nRESULT:", "all checks passed" if ok else "SOME CHECKS FAILED")
sys.exit(0 if ok else 1)
