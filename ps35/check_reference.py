"""Checks of the reference (reference.py) against the build plan's "done when".

Usage: python -I ps35/check_reference.py

1. The reference is built, saved and loads back identically.
2. It is fixed by the data: it reproduces the stored frequency shift through the exact
   formula, and does not move when the fit's settings are changed.
3. Done when: the molecule-specific energy at the centre agrees with the audit's -87 meV once
   the two known differences are accounted for (Sader-Jarvis is shallow; the audit integrated
   to 30 A).
4. Noise: the 5 x 5 kernel above 1 A removes noise and not structure.
5. The scores behave: zero for the truth, the right size for known noise, blind to a common
   offset, and they hold out what was measured.
6. The organizers' pipeline: the fit recovers a known curve, and on the data it reproduces
   what their paper states about it.
7. Options for other systems (added 17 Dec): sizes in angstrom at the CoPc values give the
   default reference bit for bit; a relative or user molecule mask, a substrate region other
   than the corners and another top height do what they say; options round-trip through
   save and load, and a file saved before them loads with the defaults; an empty mask fails
   at build and in scoring with a clear message.

Lines marked "note" report numbers to quote; they are not pass or fail.
"""
import os
import sys
import tempfile
import time

import numpy as np
from scipy.interpolate import RectBivariateSpline
from scipy.ndimage import uniform_filter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pes import frequency_shift_from_force, sader_jarvis  # noqa: E402
from reference import (MEV_PER_PN_A, REFERENCE_PATH, Reference, conversion_matrices, corner_mask, load_volume, mie_fit,  # noqa: E402
                       organizers_pipeline, sample_heights)

ok = True


def report(good, text):
    global ok
    ok &= bool(good)
    print(f"   {'ok  ' if good else 'FAIL'} {text}")


def note(text):
    print(f"   note {text}")


def rms(v):
    return float(np.sqrt(np.mean(np.square(v))))


print("1. Build, save, load")
t0 = time.time()
ref = Reference.build()
build_s = time.time() - t0
with tempfile.TemporaryDirectory() as tmp:
    path = ref.save(os.path.join(tmp, "reference.npz"))
    size_mb = os.path.getsize(path) / 1e6
    back = Reference.load(path)
same = max(float(np.max(np.abs(back.energy - ref.energy))), float(np.max(np.abs(back.df_raw - ref.df_raw))) * 100.0)
report(same < 1e-3 and np.array_equal(back.molecule_mask, ref.molecule_mask) and back.meta == ref.meta,
       f"built in {build_s:.1f} s; saved ({size_mb:.0f} MB) and loaded back, energies equal within {float(np.max(np.abs(back.energy - ref.energy))):.0e} meV")
saved = Reference.get()
report(REFERENCE_PATH.exists() and float(np.max(np.abs(saved.energy - ref.energy))) < 1e-3,
       f"the saved reference at data/derived/{REFERENCE_PATH.name} is current: lattice {ref.energy.shape[1]} x {ref.energy.shape[0]} positions x {len(ref.z)} heights (0 to {ref.z[-1]:.0f} A)")
x, y, z_file, volume, sensor = load_volume()
centre, frame_centre, lobe = ref.site(9.9, 10.0), (100, 100), ref.site(7.3, 15.5)
deep = ref.site(*ref.meta["deepest_site"])
note(f"molecule-specific energy at the closest plane: {ref.energy[centre][0]:.1f} meV at the current maximum (9.9, 10.0), "
     f"{ref.energy[deep][0]:.1f} meV at the deepest site ({ref.meta['deepest_site'][0]:.1f}, {ref.meta['deepest_site'][1]:.1f}), {ref.energy[lobe][0]:.1f} meV on a repulsive lobe")
note(f"substrate energy at the closest plane {ref.substrate_energy[0]:.1f} meV (zero at 30 A); 'over the molecule' is {ref.molecule_mask.mean():.0%} of the frame")

print("\n2. Fixed by the data")
contrast = ref.df - ref.substrate_df
back_shift = contrast @ ref.to_shift.T
report(rms(back_shift - contrast) <= 0.002,
       f"pushed back through the exact formula, the reference reproduces its frequency shift to {rms(back_shift - contrast):.4f} Hz rms "
       f"(largest {np.max(np.abs(back_shift - contrast)):.3f} Hz; accept 0.002 rms)")
worst = 0.0
for n_basis, smoothing in ((60, 1e-6), (40, 1e-2), (40, 1e-10), (60, 1e-10)):
    _, to_energy, _, _ = conversion_matrices(sensor, 10.0, n_basis=n_basis, smoothing=smoothing)
    worst = max(worst, float(np.max(np.abs((contrast @ to_energy.T - ref.energy)[ref.molecule_mask][:, 0]))))
report(worst <= 0.1, f"40 or 60 basis functions, smoothing varied over eight orders of magnitude: the energy at the closest plane moves by at most {worst:.3f} meV anywhere over the molecule (accept 0.1)")

print("\n3. Done when: consistent with the audit's -87 meV at the centre")
zc = z_file[::5]
sub_raw = volume[corner_mask(volume.shape[:2])].astype(float).mean(axis=0)


def sj_energy(site, z_top):
    m = zc <= z_top + 1e-9
    return sader_jarvis(zc[m], (volume[site][::5].astype(float) - sub_raw[::5])[m], sensor)


audit = float(sj_energy(frame_centre, 30.0)[0][0])
report(abs(audit - (-86.8)) <= 0.5, f"the audit's own calculation (Sader-Jarvis to 30 A at the frame centre) gives {audit:.1f} meV again (audit: -86.8)")
_, to_energy_10, _, _ = conversion_matrices(sensor, 10.0)
raw_contrast = ref.df_raw - sample_heights(sub_raw, z_file, ref.z)  # one substrate curve for both methods: the audit's
ratios = []
for site in (centre, frame_centre, deep, ref.site(8.0, 10.0), ref.site(12.0, 11.0)):
    ratios.append(float((to_energy_10 @ raw_contrast[site])[0] / sj_energy(site, 10.0)[0][0]))
forward_centre, sj_centre = float((to_energy_10 @ raw_contrast[frame_centre])[0]), float(sj_energy(frame_centre, 10.0)[0][0])
report(1.03 <= min(ratios) and max(ratios) <= 1.09,
       f"same input, same range (to 10 A): exact conversion {forward_centre:.1f} meV, Sader-Jarvis {sj_centre:.1f} meV. Sader-Jarvis is "
       f"{1 - 1 / np.mean(ratios):.0%} shallow at five sites ({1 - 1 / min(ratios):.0%} to {1 - 1 / max(ratios):.0%}), as on the test wells of check_pes.py (accept 3-8%)")
note(f"so the three numbers at the frame centre are: {audit:.1f} (audit: Sader-Jarvis to 30 A), {sj_centre:.1f} (Sader-Jarvis to 10 A), "
     f"{forward_centre:.1f} (exact, to 10 A); the reference there, after the kernel above 1 A, is {ref.energy[frame_centre][0]:.1f} meV")
# which of the two reproduces the data? push each one's force back through the exact formula
m10 = zc <= 10.0 + 1e-9
z_test = ref.z[ref.z <= 9.0]
errors = {"exact": [], "sj": []}
for site in (centre, frame_centre, deep):
    data = sample_heights(volume[site].astype(float) - sub_raw, z_file, z_test)
    _, f_sj = sader_jarvis(zc[m10], (volume[site][::5].astype(float) - sub_raw[::5])[m10], sensor)
    errors["sj"].append(frequency_shift_from_force(lambda h: np.interp(h, zc[m10], f_sj, right=0.0), z_test, sensor) - data)
    f_exact = (ref.to_force @ raw_contrast[site])
    errors["exact"].append(frequency_shift_from_force(lambda h: np.interp(h, ref.z, f_exact, right=0.0), z_test, sensor) - data)
report(rms(errors["exact"]) < 0.2 * rms(errors["sj"]),
       f"pushed back through the measurement formula, the exact conversion's force reproduces the stored curves to {rms(errors['exact']):.3f} Hz, "
       f"the Sader-Jarvis force to {rms(errors['sj']):.3f} Hz: the 6% is an error of Sader-Jarvis, not of the reference")
for z_top in (7.5, 12.5, 15.0):
    heights, to_energy, _, _ = conversion_matrices(sensor, z_top)
    d = uniform_filter(sample_heights(volume, z_file, heights).astype(float), size=(5, 5, 1), mode="nearest")
    d = np.where(heights > 1.0, d, sample_heights(volume, z_file, heights))
    u0 = (d - sample_heights(sub_raw, z_file, heights)) @ to_energy[0]
    note(f"upper limit {z_top:4.1f} A instead of 10: closest-plane energy over the molecule changes by {np.mean((u0 - ref.energy[:, :, 0])[ref.molecule_mask]):+.1f} meV on average, "
         f"{rms((u0 - ref.energy[:, :, 0])[ref.molecule_mask] - np.mean((u0 - ref.energy[:, :, 0])[ref.molecule_mask])):.1f} meV pixel to pixel")

print("\n4. Noise in the reference")
box = corner_mask(ref.energy.shape[:2], 15)
u_raw0 = raw_contrast @ to_energy_10[0]


def neighbour_scatter(image):
    return rms(image[30:170, 31:171] - image[30:170, 30:170]) / np.sqrt(2.0)


report(rms(ref.energy[:, :, 0][box]) <= 0.4 * rms(u_raw0[box]) and neighbour_scatter(ref.energy[:, :, 0]) <= 0.2 * neighbour_scatter(u_raw0),
       f"energy at the closest plane, without and with the kernel: scatter between neighbouring pixels {neighbour_scatter(u_raw0):.1f} -> {neighbour_scatter(ref.energy[:, :, 0]):.1f} meV; "
       f"over bare gold in the corners {rms(u_raw0[box]):.1f} -> {rms(ref.energy[:, :, 0][box]):.1f} meV")
removed = ref.df_raw - ref.df
upper = ref.z > 1.4
structure = np.sqrt(max(rms(removed[40:160, 40:160][:, :, upper]) ** 2 - rms(removed[box][:, upper]) ** 2, 0.0))
report(structure <= 0.5 * rms(removed[box][:, upper]),
       f"above 1.4 A the kernel removes {rms(removed[box][:, upper]):.4f} Hz over bare gold and {rms(removed[40:160, 40:160][:, :, upper]):.4f} Hz over the molecule: "
       f"noise, with at most {structure:.4f} Hz of structure")
closest = ref.df_raw[:, :, 0] - uniform_filter(ref.df_raw[:, :, 0], size=5, mode="nearest")
note(f"at the closest plane the same kernel would remove up to {np.max(np.abs(closest)):.2f} Hz of real structure ({rms(closest[40:160, 40:160]):.3f} Hz rms against "
     f"{rms(closest[box]):.3f} Hz of noise), which is why it is not applied at or below 1 A")
note(f"pixel noise of the stored volume by height: {ref.pixel_noise_hz[0]:.3f} Hz at 0 A, {np.interp(1.0, ref.z, ref.pixel_noise_hz):.3f} at 1 A, "
     f"{np.interp(3.0, ref.z, ref.pixel_noise_hz):.3f} at 3 A, {np.interp(5.0, ref.z, ref.pixel_noise_hz):.3f} at 5 A, {ref.pixel_noise_hz[-1]:.3f} at 10 A")

print("\n5. Scores")
s_df, s_u = ref.score_frequency_shift(ref.df_raw), ref.score_energy(ref.df)
report(s_df["rms_hz"] == 0.0 and s_u["rms_closest_plane_mev"] < 1e-9 and s_df["n_held_out"] == ref.energy.shape[0] * ref.energy.shape[1],
       "the truth scores zero in frequency shift and in energy")
rng = np.random.default_rng(0)
sigma = 0.04
noisy = ref.df_raw + sigma * rng.standard_normal(ref.df_raw.shape)
s_df = ref.score_frequency_shift(noisy, std_hat=np.full(ref.df_raw.shape, sigma))
report(abs(s_df["rms_hz"] / sigma - 1) < 0.02 and 0.94 <= s_df["coverage_95"] <= 0.96,
       f"truth plus {sigma} Hz of white noise: scored {s_df['rms_hz']:.4f} Hz, error bars cover {s_df['coverage_95']:.1%}")
expected = sigma * np.sqrt(np.sum(ref.to_energy[0] ** 2))
got = rms((ref.molecule_energy(ref.df + sigma * rng.standard_normal(ref.df.shape)) - ref.energy)[ref.molecule_mask][:, 0])
report(abs(got / expected - 1) < 0.05,
       f"the same noise, independent at every height and pixel, costs {got:.2f} meV at the closest plane; the conversion predicts {expected:.2f}")
offset = 0.3 * np.exp(-ref.z / 2.0)
s_df, s_u = ref.score_frequency_shift(ref.df_raw + offset), ref.score_energy(ref.df + offset)
report(abs(s_df["rms_hz"] - rms(offset)) < 1e-9 and s_u["rms_frame_closest_plane_mev"] < 1e-9,
       f"a curve added at every position (a substrate error): {s_df['rms_hz']:.3f} Hz in frequency shift, {s_u['rms_frame_closest_plane_mev']:.1e} meV in the molecule-specific energy")
# exact values on a 0.5 A grid, interpolated back: what sparse lateral sampling alone costs
iy, ix = np.arange(0, ref.df_raw.shape[0], 5), np.arange(0, ref.df_raw.shape[1], 5)
sparse = np.empty_like(ref.df_raw)
for k in range(len(ref.z)):
    sparse[:, :, k] = RectBivariateSpline(ref.y[iy], ref.x[ix], ref.df_raw[np.ix_(iy, ix)][:, :, k], kx=3, ky=3)(ref.y, ref.x)
measured = np.array([(ref.x[i], ref.y[j]) for j in iy for i in ix])
s_df, s_u = ref.score_frequency_shift(sparse, measured_xy=measured), ref.score_energy(sparse)
closest_rms = rms((sparse - ref.df_raw)[ref.held_out(measured)][:, 0])
report(s_df["n_held_out"] == ref.df_raw.shape[0] * ref.df_raw.shape[1] - len(measured) and abs(closest_rms - 0.045) < 0.01,
       f"exact values on a 0.5 A grid, interpolated: {len(measured)} measured positions held out of the score; at the closest plane {closest_rms:.3f} Hz "
       f"(the audit found 0.045)")
note(f"that estimate scores {s_df['rms_hz']:.3f} Hz overall ({', '.join(f'{k} {v:.3f}' for k, v in s_df['rms_by_tier_hz'].items())}) and {s_u['rms_closest_plane_mev']:.1f} meV in energy at the closest plane")
pooled = np.where(ref.z > 1.0, uniform_filter(sparse, size=(15, 15, 1), mode="nearest"), sparse)
note(f"with the heights above 1 A pooled over 1.5 A before conversion, the same samples score {ref.score_energy(pooled)['rms_closest_plane_mev']:.1f} meV: "
     f"the stored volume's pixel noise is a floor that only lateral pooling lowers, not longer dwell")
everything = np.array([(a, b) for b in ref.y for a in ref.x])
report(ref.score_frequency_shift(ref.df_raw, measured_xy=everything)["n_held_out"] == 0, "if every position was measured nothing is held out, and the score says so instead of failing")

print("\n6. The organizers' 2024 pipeline")
zs = np.arange(0.0, 10.001, 0.05)
eps, g_true, z_eq, d = 80.0, 4.5, 0.4, 3.2
r_eq = z_eq + d
b = (eps / MEV_PER_PN_A) / (r_eq ** -g_true * (1.0 / g_true - 1.0 / 12.0))
a = b * r_eq ** (12.0 - g_true)
curve = a / (zs + d) ** 13 - b / (zs + d) ** (g_true + 1.0)
fit = mie_fit(zs, curve[None, :] + 0.5 * rng.standard_normal((200, len(zs))), d=d)
report(fit["valid"].all() and abs(np.mean(fit["epsilon_mev"]) / eps - 1) < 0.02 and abs(np.mean(fit["g"]) - g_true) < 0.1 and abs(np.mean(fit["z_eq"]) - z_eq) < 0.02,
       f"fit of a known curve (well 80 meV, exponent 4.5, equilibrium at 0.40 A) with 0.5 pN of noise, 200 times: "
       f"{np.mean(fit['epsilon_mev']):.1f} +- {np.std(fit['epsilon_mev']):.1f} meV, {np.mean(fit['g']):.2f} +- {np.std(fit['g']):.2f}, {np.mean(fit['z_eq']):.3f} A")
t0 = time.time()
org = organizers_pipeline(volume, z_file, sensor)
org_s = time.time() - t0
mol = ref.molecule_mask
report(org.valid[mol].mean() > 0.98, f"on the full volume in {org_s:.0f} s; the fit is meaningful at {org.valid[mol].mean():.0%} of the positions over the molecule")
other = organizers_pipeline(volume, z_file, sensor, d=3.65)
both = mol & org.valid & other.valid
eps_change = float(np.nanmedian(np.abs(other.epsilon_mev[both] / org.epsilon_mev[both] - 1)))
g_change = float(np.nanmedian(other.g[both] / org.g[both] - 1))
shift_eq = float(np.nanmedian(org.z_eq[both] - other.z_eq[both]))
report(np.nanmedian(org.g[mol]) < 6.0 and np.nanmedian(org.z_eq[mol]) < 1.0 and eps_change < 0.03 and 0.08 <= g_change <= 0.22,
       f"as their paper states: exponent below 6 (median {np.nanmedian(org.g[mol]):.1f}); equilibrium within the first angstrom (median {np.nanmedian(org.z_eq[mol]):.2f} A); "
       f"offset 3.65 A in place of 3.2 changes the well depth by {eps_change:.1%} (they: under 1%), the exponent by {g_change:+.0%} (they: 5% per 0.15 A), "
       f"the equilibrium height by {shift_eq:+.3f} A")
note(f"their equilibrium energy over the molecule: median {np.nanmedian(org.epsilon_mev[mol]):.0f} meV, largest {np.nanmax(org.epsilon_mev[mol]):.0f} meV "
     f"(on silver they report 'less than 160 meV'); most attractive force {org.min_force[mol].min():.0f} pN")
theirs = org.energy[:, :, 0] - ref.energy[:, :, 0]
short = organizers_pipeline(volume, z_file, sensor, z_top=10.0, corner=10)
theirs_short = short.energy[:, :, 0] - ref.energy[:, :, 0]
report(np.isfinite(theirs[mol]).all(), f"accuracy baseline: on the full volume their energy at the closest plane differs from the reference by {rms(theirs[mol]):.1f} meV rms over the molecule "
                                       f"(theirs is shallower by {np.mean(theirs[mol]):.1f} meV on average)")
note(f"cut at 10 A like the reference, their pipeline differs by {rms(theirs_short[mol]):.1f} meV rms (shallower by {np.mean(theirs_short[mol]):.1f}): "
     f"this part is the method (Sader-Jarvis, and the kernel at the closest planes); the rest is the range above 10 A")

print("\n7. Options for other systems")
del volume, org, other, short
DATA = ("x", "y", "z", "z_substrate", "df_raw", "df", "substrate_df", "substrate_df_full", "to_energy", "to_force", "to_shift", "to_energy_full",
        "to_force_full", "energy", "substrate_energy", "substrate_force", "corner_mask", "molecule_mask", "pixel_noise_hz")


def identical(a, b, names=DATA):
    return all(np.array_equal(getattr(a, n), getattr(b, n)) for n in names)


physical = Reference.build(kernel_a=0.5, corner_a=1.0)
added = {k: v for k, v in physical.meta.items() if ref.meta.get(k, "absent") != v}
report(identical(physical, ref) and added == {"kernel_a": 0.5, "corner_a": 1.0},
       f"kernel 0.5 A and corner squares 1.0 A, the CoPc grid's 5 and 10 pixels: every array bit-identical to the default build; the meta adds only {added}")
del physical
user = Reference.build(molecule_mask=ref.molecule_mask, substrate_mask=ref.corner_mask)
report(identical(user, ref, DATA[:-1]) and user.meta["molecule_mask"] == "user" and user.meta["substrate_region"] == "mask",
       "the default's own molecule mask and corner squares given as user masks: every array bit-identical, recorded as user masks in the meta; "
       f"the pixel noise is then read over the given region ({user.pixel_noise_hz[0]:.3f} Hz at 0 A, against {ref.pixel_noise_hz[0]:.3f} over the 15-pixel noise squares)")
del user
relative = Reference.build(molecule_fraction=0.2)
threshold = 0.2 * float(ref.energy[:, :, 0].min())
report(np.array_equal(relative.molecule_mask, ref.energy[:, :, 0] < threshold) and identical(relative, ref, ("energy", "df", "corner_mask"))
       and abs(relative.meta["molecule_below_mev"] - threshold) < 1e-12,
       f"relative mask, 0.2 of the deepest closest-plane energy: below {threshold:.2f} meV, {relative.molecule_mask.mean():.0%} of the frame "
       f"(the absolute -20 meV: {ref.molecule_mask.mean():.0%}); energies unchanged")
with tempfile.TemporaryDirectory() as tmp:
    back = Reference.load(relative.save(os.path.join(tmp, "relative.npz")))
report(back.meta == relative.meta and back.settings == relative.settings and np.array_equal(back.molecule_mask, relative.molecule_mask),
       f"the options round-trip through save and load (settings: {back.settings['molecule']})")
del back
old = Reference.load(REFERENCE_PATH)
defaults = old.settings
report(not {"kernel_a", "corner_a", "molecule_fraction", "molecule_mask", "substrate_region"} & set(old.meta)
       and (defaults["kernel"], defaults["corner"], defaults["molecule_below_mev"], defaults["substrate_region"], defaults["z_top_molecule"]) == (5, 10, -20.0, "corners", 10.0),
       f"data/derived/{REFERENCE_PATH.name}, saved before the options, loads with the defaults: {defaults['molecule']}, kernel {defaults['kernel']} px, "
       f"corners {defaults['corner']} px, top {defaults['z_top_molecule']:g} A")
del old
strip = Reference.build(substrate_mask=[(0.0, 19.9, 0.0, 1.0)])
shift = strip.energy - ref.energy
common = float(np.max(np.abs(shift - shift[:1, :1, :])))
report(strip.corner_mask.sum() == 11 * 200 and common < 1e-9 and np.array_equal(strip.df, ref.df),
       f"substrate region a strip along the bottom edge (y up to 1 A, {int(strip.corner_mask.sum())} pixels, no corner square): the molecule-specific "
       f"energy moves by one curve common to every position (to {common:.0e} meV), {float(shift[0, 0, 0]):+.2f} meV at the closest plane")
note(f"pixel noise read over that strip: {strip.pixel_noise_hz[0]:.3f} Hz at 0 A, {np.interp(5.0, strip.z, strip.pixel_noise_hz):.3f} at 5 A "
     f"(over the corner squares: {ref.pixel_noise_hz[0]:.3f} and {np.interp(5.0, ref.z, ref.pixel_noise_hz):.3f})")
del strip
higher = Reference.build(z_top_molecule=12.5)
moved = (higher.energy[:, :, 0] - ref.energy[:, :, 0])[ref.molecule_mask]
report(abs(higher.z[-1] - 12.5) < 1e-9 and higher.meta["z_top_molecule"] == 12.5 and abs(np.mean(moved) - (-0.9)) < 0.3,
       f"top height 12.5 A: lattice 0 to {higher.z[-1]:g} A; the closest-plane energy over the molecule moves by {np.mean(moved):+.1f} meV on average "
       f"(part 3's estimate with the corners' raw curve: -0.9)")
del higher
errors = []
try:
    Reference.build(molecule_mask=np.zeros_like(ref.molecule_mask))
except ValueError as error:
    errors.append(str(error))
emptied = Reference.load(REFERENCE_PATH)
emptied.molecule_mask = np.zeros_like(emptied.molecule_mask)
try:
    emptied.score_energy(emptied.df)
except ValueError as error:
    errors.append(str(error))
report(len(errors) == 2 and all("molecule mask" in e and "molecule_fraction" in e for e in errors),
       f"an empty molecule mask fails at build and in score_energy with the same message: '{errors[0][:90]}...'" if errors else "an empty molecule mask fails")

print("\nRESULT:", "all checks passed" if ok else "SOME CHECKS FAILED")
sys.exit(0 if ok else 1)
