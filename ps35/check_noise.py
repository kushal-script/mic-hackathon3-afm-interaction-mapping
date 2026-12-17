"""Checks of the noise model (noise.py) and of the weighting that uses it (observer.whiten).

Usage: python -I ps35/check_noise.py [h5 path]

1. The three formulas give the expected numbers for this sensor.
2. Readings produced by NoiseModel.apply, passed through the pointwise estimator and an ideal
   low-pass of bandwidth B, have the standard deviation the formulas predict - for each source
   alone and for all together. This also shows that oscillator noise appears without being added.
3. The O(N) whitening is exact: it equals the earlier phase-only transform when there is no
   thermal noise, and it whitens a dense covariance built independently.
4. A column fitted under the full model has error bars that cover the truth about 95% of the time.
5. NoiseModel.from_file takes the stiffness from the file or as an argument, and asks for it by
   name when the file lacks it (TipVoxel's format does not require it).
"""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from noise import NoiseModel  # noqa: E402
from observer import fit_curve, pointwise, solve_mix, whiten  # noqa: E402

F0, K, A = 28520.0, 2080.0, 40e-12
ok = True


def check(label, value, expected, tol):
    global ok
    good = abs(value - expected) <= tol * abs(expected)
    ok &= good
    print(f"   {'ok  ' if good else 'FAIL'} {label}: {value:.4g} (expected {expected:.4g}, tolerance {tol:.0%})")


print("1. Formulas, for f0 = 28,520 Hz, k = 2080 N/m, A = 40 pm, 5 K, 22 fm/rtHz")
m10 = NoiseModel(F0, K, A)
m3 = NoiseModel(F0, K, A, quality_factor=3000.0)
check("thermal density, Q 10,000 (mHz/rtHz)", m10.thermal_density * 1e3, 4.34, 0.01)
check("oscillator density, Q 10,000 (mHz/rtHz)", m10.oscillator_density * 1e3, 1.11, 0.01)
check("detector noise at 20 Hz (Hz)", m10.detector_noise(20.0), 0.0402, 0.01)
check("bandwidth for 0.04 Hz, Q 10,000 (Hz)", m10.bandwidth_for(0.04), 18.3, 0.01)
check("bandwidth for 0.04 Hz, Q 3,000 (Hz)", m3.bandwidth_for(0.04), 13.9, 0.01)
check("thermal density, Q 3,000 (mHz/rtHz)", m3.thermal_density * 1e3, 7.92, 0.01)

print("\n2. Simulated readings against the formulas (static tip, 1 ms dwell, 400 s of readings, ideal low-pass at B)")
rng = np.random.default_rng(7)
dt, n = 1e-3, 400_000
t = np.arange(n) * dt
freq = np.fft.rfftfreq(n - 1, dt)
cases = {"all three sources, Q 10,000": NoiseModel(F0, K, A),
         "all three sources, Q 3,000": NoiseModel(F0, K, A, quality_factor=3000.0),
         "thermal only (detector switched off)": NoiseModel(F0, K, A, deflection_noise_m_per_rthz=1e-22),
         "detector and oscillator only (0 K)": NoiseModel(F0, K, A, temperature_k=1e-12)}
for label, model in cases.items():
    gamma = math.pi * F0 / model.quality_factor
    drive, phase, amp, _, _ = model.apply(np.full(n, dt), np.full(n, -3.0), np.zeros(n), np.ones(n), rng)
    err = pointwise(t, drive, phase, amp, gamma) + 3.0
    spec = np.fft.rfft(err)
    print(f"   {label}")
    for b in (5.0, 10.0, 20.0, 50.0):
        band = np.fft.irfft(np.where(freq <= b, spec, 0.0), n - 1)
        check(f"   standard deviation at B = {b:4.0f} Hz", float(band.std()), model.total_noise(b), 0.10)

print("\n3. Whitening")
rs = np.random.default_rng(3)
n = 80
dts = rs.uniform(5e-4, 5e-3, n - 1)
gain = rs.uniform(5.0, 90.0, n)
sig = rs.uniform(0.005, 0.02, n)
sig_f = rs.uniform(0.05, 0.2, n)
b = rs.standard_normal((n, 4))
diff = float(np.max(np.abs(whiten(b, dts, gain, sig) - solve_mix(b, dts, gain, sig))))
good = diff < 1e-8 * float(np.max(np.abs(solve_mix(b, dts, gain, sig))))
ok &= good
print(f"   {'ok  ' if good else 'FAIL'} no thermal noise: equals the phase-only transform (largest difference {diff:.1e})")
w = np.zeros((n, n))  # cumulative trapezoid matrix, built directly
for k in range(1, n):
    w[k, :k] += 0.5 * dts[:k]
    w[k, 1:k + 1] += 0.5 * dts[:k]
mix = np.eye(n) + w * gain[None, :]
cov = mix @ np.diag(sig ** 2) @ mix.T + (math.tau ** 2) * w @ np.diag(sig_f ** 2) @ w.T
wh = whiten(np.eye(n), dts, gain, sig, sig_f)
dev = float(np.max(np.abs(wh @ cov @ wh.T - np.eye(n))))
good = dev < 1e-6
ok &= good
print(f"   {'ok  ' if good else 'FAIL'} with thermal noise: whitened covariance is the identity (largest deviation {dev:.1e})")

print("\n4. A fitted column under the full model (real centre column if the data file is present)")
data = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data",
                                                           "zenodo_25105350", "CoPc_Current_FrequencyShift_clean.h5")
if os.path.exists(data):
    import h5py
    from noise_study import glide
    with h5py.File(data, "r") as h:
        z, col = h["z"][...], h["FrequencyShift"][100, 100, :].astype(float)
    for label, model in (("Q 10,000", NoiseModel.from_file(data)), ("Q 3,000", NoiseModel.from_file(data, quality_factor=3000.0))):
        gamma = math.pi * model.f0_hz / model.quality_factor
        g = glide(z, col, 10.0, 0.5, 100, gamma, hold_s=0.02)
        errs, inside, at0 = [], [], []
        for _ in range(60):
            drive, phase, amp, s_phi, s_f = model.apply(g["dwells"], g["drive"], g["phi"], g["r"], rng)
            fit = fit_curve(g["t"], drive, phase, amp, gamma, g["t_fine"], g["z_fine"], g["idx"], 10.0, sigma_phi=s_phi, sigma_f=s_f)
            e = fit(g["z"][1:]) - g["df"][1:]
            errs.append(float(np.sqrt(np.mean(e ** 2))))
            inside.append(float(np.mean(np.abs(e) <= 1.96 * fit.std(g["z"][1:]))))
            at0.append(abs(float(fit(0.0)[0]) - col[0]))
        cover = float(np.mean(inside))
        good = 0.90 <= cover <= 0.99
        ok &= good
        print(f"   {'ok  ' if good else 'FAIL'} {label}: 0.5 s column + 20 ms hold, RMS error {np.mean(errs):.3f} Hz, "
              f"error at the closest plane {np.mean(at0):.3f} Hz, 95% bands cover {cover:.0%} (accept 90-99%)")
else:
    print("   skipped: data file not found")

print("\n5. Sensor constants from a file without 'spring_constant'")
import tempfile  # noqa: E402

import h5py  # noqa: E402
with tempfile.TemporaryDirectory() as folder:
    bare = os.path.join(folder, "no_spring_constant.h5")
    with h5py.File(bare, "w") as h:   # the attributes TipVoxel's format requires, and no stiffness
        h.attrs.update(resonance_frequency=F0, resonance_frequency_unit="Hz", oscillation_amplitude=40.0, oscillation_amplitude_unit="pm")
    try:
        NoiseModel.from_file(bare)
        message = ""
    except ValueError as error:
        message = str(error)
    given = NoiseModel.from_file(bare, stiffness_n_per_m=K, quality_factor=3000.0)
    good = ("'spring_constant'" in message and "stiffness_n_per_m" in message and given.stiffness_n_per_m == K
            and math.isclose(given.thermal_density, m3.thermal_density, rel_tol=1e-12))
    ok &= good
    print(f"   {'ok  ' if good else 'FAIL'} refused with a message naming the attribute; with stiffness_n_per_m={K:g} it gives the "
          f"same model as the constants above (thermal density {given.thermal_density * 1e3:.3f} mHz/rtHz at Q 3,000)")

print("\nRESULT:", "all checks passed" if ok else "SOME CHECKS FAILED")
sys.exit(0 if ok else 1)
