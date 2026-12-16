"""Checks of the synthetic twins (twin.py) against the build plan's "done when".

Usage: python -I ps35/check_twin.py [names...]      (default: twin_sphere twin_pyramid, generated first
       with python -I ps35/twin.py --name twin_sphere --preset sphere, and the same for pyramid)

1. Format: each file passes TipVoxel's own validation, loads in FastSimulator and gives finite
   readings; Instrument builds its noise model from the file and runs a column. One twin is held in
   memory at a time.
2. Forward model: the stored frequency shift equals pes.frequency_shift_from_gradient applied to the
   twin's analytic force gradient, at a molecule centre, an atom, a ring and a bare corner.
3. Done when: potential to frequency shift and back agrees within 1%, at 40 pm and at 60 pm.
4. The parts: they sum to the total; the sphere twin's tip body is recovered by the plan's sphere
   fit, the pyramid twin's is not a sphere.
5. Realism: the twins' numbers next to the real volume's (notes; fails only if grossly off).
6. Determinism: columns regenerated from the stored spec equal the stored ones exactly.
7. Reference.build on a twin (never .get): its molecule-specific energy against the truth.

Lines marked "note" report numbers to quote; they are not pass or fail.
"""
import gc
import os
import sys
import time
from pathlib import Path

import h5py
import numpy as np
from scipy.optimize import least_squares

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fast_reader  # noqa: E402
from fast_reader import FastSimulator  # noqa: E402
from pes import Sensor, conversion_matrices, frequency_shift_from_gradient  # noqa: E402
from reference import REFERENCE_PATH, Reference, corner_mask, sample_heights  # noqa: E402
from TipVoxel_1_1 import CleanDataReader, _open_validate  # noqa: E402
from twin import (MEV_A_TO_PN, MOLECULE_PARTS, PARTS, Plan, TipBodySpec, TwinSpec, load_truth,  # noqa: E402
                  twin_paths)

ok = True
NOISE_HZ = 0.04          # the real file's frequency-shift noise per sample
NAMES = sys.argv[1:] or ["twin_sphere", "twin_pyramid"]


def report(good, text):
    global ok
    ok &= bool(good)
    print(f"   {'ok  ' if good else 'FAIL'} {text}")


def note(text):
    print(f"   note {text}")


def rms(v):
    return float(np.sqrt(np.mean(np.square(v))))


def release_memory():
    fast_reader._VOLUME_CACHE.clear()
    gc.collect()


def sites(spec, x, y):
    """Four test columns, snapped to pixels: molecule centre, an atom, a ring centre, a bare corner."""
    plan_mol = Plan.__new__(Plan)  # only the molecule is needed
    from twin import place_molecule
    mol = place_molecule(spec)
    a = np.radians(spec.molecule_angle_deg)
    ring = np.array([spec.molecule_x, spec.molecule_y]) + 5.307 * np.array([np.cos(a), np.sin(a)])
    atom = mol.xyz[mol.classes.index("C_N"), :2]
    del plan_mol
    out = {}
    for name, (sx, sy) in (("molecule centre", (spec.molecule_x, spec.molecule_y)), ("atom (C next to N)", atom), ("ring centre", ring),
                           ("bare corner", (0.5, 0.5))):
        ix, iy = int(np.argmin(np.abs(x - sx))), int(np.argmin(np.abs(y - sy)))
        out[name] = (iy, ix, float(x[ix]), float(y[iy]))
    return out


def stored_columns(path, pixels, channel="FrequencyShift"):
    with h5py.File(path, "r") as h:
        return np.stack([h[channel][iy, ix, :].astype(float) for iy, ix in pixels])


def lattice_volume(path, heights, rows=40):
    """The stored frequency shift sampled at the lattice heights, [y, x, z], read in blocks of rows."""
    with h5py.File(path, "r") as h:
        z = h["z"][...]
        d = h["FrequencyShift"]
        return np.concatenate([sample_heights(d[r:r + rows].astype(float), z, heights) for r in range(0, d.shape[0], rows)])


paths = {name: twin_paths(name) for name in NAMES}
missing = [str(p) for pair in paths.values() for p in pair if not p.exists()]
if missing:
    print("missing twin files:", ", ".join(missing))
    sys.exit(1)
truths = {name: load_truth(name) for name in NAMES}
specs = {name: truths[name].spec for name in NAMES}

print("1. Format: TipVoxel, FastSimulator, Instrument")
for name in NAMES:
    h5_path, truth_path = paths[name]
    spec = specs[name]
    h, axes = _open_validate(Path(h5_path))
    try:
        attrs = dict(h.attrs)
        layout = all(h[c].dtype == np.float32 and h[c].chunks == (40, 40, 64) and h[c].compression == "lzf" for c in ("Current", "FrequencyShift"))
        same_spec = TwinSpec.from_json(attrs["twin_spec"]) == spec
    finally:
        h.close()
    with CleanDataReader(h5_path) as reader:
        profiles = reader.noise_profiles()
    desc = str(attrs["data_description"]).lower()
    report(layout and same_spec and "clean" in desc and "synthetic twin" in desc and float(attrs["oscillation_amplitude"]) == spec.amplitude_pm
           and len(profiles["FrequencyShift"][0]) == 38,
           f"{name}: passes TipVoxel's validation; float32, chunks (40, 40, 64), lzf; amplitude {float(attrs['oscillation_amplitude']):g} pm as in the spec; "
           f"spec in the file equals the truth's; noise profiles present; {os.path.getsize(h5_path) / 1e6:.0f} MB + truth {os.path.getsize(truth_path) / 1e6:.0f} MB")
    t0 = time.time()
    readings = []
    with FastSimulator(h5_path) as sim:
        sim.reset(spec.molecule_x, spec.molecule_y, 10.0)
        for (px, py) in ((spec.molecule_x, spec.molecule_y), (3.17, 15.02), (0.0, 19.9), (12.345, 6.789)):
            for pz in (0.0, 0.37, 2.5, 9.99, 30.0):
                r = sim.measure(px, py, pz, 0.002)
                readings.append((r.frequency_shift_hz, r.current_na, r.amplitude_pm, r.phase_error_rad))
        bounds = sim.get_bounds()
    readings = np.array(readings)
    report(np.all(np.isfinite(readings)) and bounds["z"] == (0.0, 30.0) and bounds["x"] == (0.0, 19.9),
           f"{name}: loads in FastSimulator ({time.time() - t0:.1f} s); {len(readings)} measurements at 4 positions x 5 heights are finite; "
           f"bounds x {bounds['x']}, z {bounds['z']}")
    from instrument import Instrument
    t0 = time.time()
    iy, ix, cx, cy = sites(spec, axes["x"], axes["y"])["molecule centre"]
    with Instrument(data_path=h5_path, seed=1) as inst:
        inst.start(0.5, 0.5)
        inst.calibrate()
        col = inst.column(cx, cy, z_hi=10.0, duration=0.5)
    zs = np.linspace(0.0, 10.0, 201)
    truth_col = np.interp(zs, axes["z"], stored_columns(h5_path, [(iy, ix)])[0])
    err = col.fit(zs) - truth_col
    report(rms(err) < 0.1 and np.all(np.isfinite(col.fit(zs))),
           f"{name}: Instrument(data_path=twin, seed=1) builds its noise model from the file, calibrates and runs a 0.5 s column over the molecule: "
           f"{rms(err):.3f} Hz rms from the stored values (accept 0.1; the real file gives 0.03-0.04), {time.time() - t0:.0f} s of computing")
    del inst, col
    release_memory()

print("\n2. Forward model: stored frequency shift against pes.frequency_shift_from_gradient on the analytic gradient")
plans = {}
for name in NAMES:
    spec = specs[name]
    plan = plans[name] = Plan(spec)
    s = sites(spec, plan.x, plan.y)
    stored = stored_columns(paths[name][0], [(v[0], v[1]) for v in s.values()])
    worst_rel, worst_abs, lines = 0.0, 0.0, []
    t0 = time.time()
    for (site, (iy, ix, px, py)), col in zip(s.items(), stored):
        gradient = lambda zz: plan.model.gradient(np.array([px]), np.array([py]), zz.ravel()).reshape(zz.shape)  # noqa: E731
        exact = frequency_shift_from_gradient(gradient, plan.z, plan.sensor)
        span = float(exact.max() - exact.min())
        e = float(np.max(np.abs(col - exact)))
        worst_rel, worst_abs = max(worst_rel, e / span), max(worst_abs, e)
        lines.append(f"{site} {e:.1e} Hz of {span:.2f}")
    report(worst_rel < 1e-3, f"{name}: all 3001 heights, worst {worst_rel:.1e} of the column's range ({worst_abs:.1e} Hz; accept 1e-3): " + "; ".join(lines)
           + f" ({time.time() - t0:.0f} s)")

print("\n3. Done when: potential to frequency shift and back agrees within 1%")
note("metric: for each column, the largest error over all heights of the energy converted from the stored frequency shift (pes.conversion_matrices, the "
     "exact conversion), divided by the true energy at the closest plane; the truth under the conversion's convention U(z) - U(zt) - F(zt)(zt - z). "
     "Forces: largest error over the heights divided by the largest true force")
amp_cases = [(name, specs[name], None) for name in NAMES] + [(f"{NAMES[-1]} at 60 pm (columns only)", specs[NAMES[-1]].replace(amplitude_pm=60.0), NAMES[-1])]
for label, spec, base in amp_cases:
    plan = Plan(spec) if base else plans[label]
    s = sites(spec, plan.x, plan.y)
    pix = [(v[0], v[1]) for v in s.values()]
    xs, ys = np.array([v[2] for v in s.values()]), np.array([v[3] for v in s.values()])
    if base:
        df = plan.columns(xs, ys, truth=False)["df"].astype(np.float32).astype(float)  # as the file would hold it
        df40 = stored_columns(paths[base][0], pix)
        note(f"{label}: the amplitude is used: at the closest plane over the atom {df[1, 0]:+.3f} Hz at 60 pm against {df40[1, 0]:+.3f} Hz at 40 pm; "
             f"over the corner {df[3, 0]:+.3f} against {df40[3, 0]:+.3f}")
    else:
        df = stored_columns(paths[label][0], pix)
    for z_top in (plan.z_top, 10.0):
        heights, to_energy, to_force, _ = conversion_matrices(plan.sensor, z_top)
        d = sample_heights(df, plan.z, heights)
        energy, force = d @ to_energy.T, d @ to_force.T
        parts = plan.model.parts(xs, ys, np.concatenate([heights, [z_top]]))
        u, f = sum(v[0] for v in parts.values()), sum(v[1] for v in parts.values())
        u_true = u[:, :-1] - u[:, -1:] - f[:, -1:] * (z_top - heights) / MEV_A_TO_PN
        f_true = f[:, :-1] - f[:, -1:]
        e_rel = np.max(np.abs(energy - u_true), axis=1) / np.abs(u_true[:, 0])
        f_rel = np.max(np.abs(force - f_true), axis=1) / np.max(np.abs(f_true), axis=1)
        report(e_rel.max() < 0.01 and f_rel.max() < 0.01,
               f"{label}, zero at {z_top:g} A: energy within {e_rel.max():.1e} of its closest-plane value (true closest-plane energies "
               + ", ".join(f"{v:.0f}" for v in u_true[:, 0]) + f" meV at the four columns), force within {f_rel.max():.1e}")
    if not base:
        # molecule-specific energy, defined exactly as reference.py defines it
        truth = truths[label]
        heights, to_energy, _, _ = conversion_matrices(plan.sensor, 10.0)
        with h5py.File(paths[label][0], "r") as h:
            d = h["FrequencyShift"]
            corners = np.concatenate([d[a:b, c:e].reshape(-1, d.shape[2]).astype(float)
                                      for a, b in ((0, 10), (190, 200)) for c, e in ((0, 10), (190, 200))])
        substrate_df = sample_heights(corners, plan.z, heights).mean(axis=0)
        mol_conv = (sample_heights(df, plan.z, heights) - substrate_df) @ to_energy.T
        mol_true = truth.molecule_energy()
        mt = np.array([mol_true[iy, ix] for iy, ix in pix])
        diff = mol_conv - mt
        report(np.max(np.abs(diff[:, 0])) <= 0.01 * abs(mt[0, 0]),
               f"{label}: molecule-specific energy at the closest plane (corner squares subtracted, zero at 10 A, as reference.py): converted "
               + ", ".join(f"{a:.2f}" for a in mol_conv[:, 0]) + " against true " + ", ".join(f"{b:.2f}" for b in mt[:, 0])
               + f" meV; largest difference over all heights {np.max(np.abs(diff)):.3f} meV (accept 1% of the centre's {abs(mt[0, 0]):.0f} meV)")

print("\n4. The parts")
for name in NAMES:
    truth, plan = truths[name], plans[name]
    s = sites(truth.spec, plan.x, plan.y)
    pix = [(v[0], v[1]) for v in s.values()]
    xs, ys = np.array([v[2] for v in s.values()]), np.array([v[3] for v in s.values()])
    parts = plan.model.parts(xs, ys, truth.z)
    worst_e = max(float(np.max(np.abs(np.array([truth[f"energy_{p}"][iy, ix] for iy, ix in pix]) - parts[p][0]))) for p in PARTS)
    total_e = np.array([truth.energy("total")[iy, ix] for iy, ix in pix])
    sum_e = sum(parts[p][0] for p in PARTS)
    stored = sample_heights(stored_columns(paths[name][0], pix), plan.z, truth.z)
    total_df = np.array([truth.df("total")[iy, ix] for iy, ix in pix])
    span = np.ptp(total_df, axis=1)
    per_part = []
    for p in PARTS:
        g = lambda zz: plan.model.parts(xs[:1], ys[:1], zz.ravel())[p][2].reshape(zz.shape)  # noqa: E731
        exact = frequency_shift_from_gradient(g, truth.z, plan.sensor)
        per_part.append(float(np.max(np.abs(truth[f"df_{p}"][pix[0]] - exact))))
    report(worst_e < 1e-3 * np.max(np.abs(total_e)) and np.max(np.abs(total_e - sum_e)) < 1e-3 * np.max(np.abs(total_e))
           and np.max(np.abs(stored - total_df) / span[:, None]) < 1e-3 and max(per_part) < 1e-3 * span[0],
           f"{name}: the stored parts equal the analytic ones ({worst_e:.1e} meV) and sum to the total energy; their frequency shifts sum to the "
           f"stored volume ({np.max(np.abs(stored - total_df)):.1e} Hz, the 0.01 A grid's interpolation) and each equals pes on its own gradient "
           f"({max(per_part):.1e} Hz)")
    mol = truth.energy("molecule")[:, :, 0]
    note(f"{name}: at the closest plane, molecule centre: substrate {truth['energy_substrate'][pix[0]][0]:.0f}, tip body {truth['energy_tip_body'][pix[0]][0]:.1f}, "
         f"apex {truth['energy_apex'][pix[0]][0]:.1f}, apex dipole {truth['energy_apex_dipole'][pix[0]][0]:.1f} meV (zero at infinity); "
         f"molecule-specific parts {mol.min():.1f} to {mol.max():.1f} meV over the frame")


def sphere_energy(p, xs, ys, z, xyz, weights):
    """The plan's fit form, with a free lateral offset of the sphere: U = -C sum w R^3 / [rho^2 + h (h + 2R)]^3."""
    c, r, h0, ox, oy = p
    u = np.zeros((len(xs), len(z)))
    for w, (xa, ya, za) in zip(weights, xyz):
        h = (z + h0 - za)[None, :]
        u -= c * w * r ** 3 / (((xs + ox - xa) ** 2 + (ys + oy - ya) ** 2)[:, None] + h * (h + 2.0 * r)) ** 3
    return u


def sphere_fit(truth, plan, lo, hi, step=4):
    lat = truth.z
    use = (lat >= lo) & (lat <= hi)
    xx, yy = np.meshgrid(truth.x[::step], truth.y[::step])
    data = truth["energy_tip_body"][::step, ::step][:, :, use].reshape(-1, use.sum()).astype(float)
    scale = rms(data)
    m = plan.model
    p0 = [5000.0, 8.0, 7.0, 0.0, 0.0]
    res = least_squares(lambda p: (sphere_energy(p, xx.ravel(), yy.ravel(), lat[use], m.molecule.xyz, m.body_weights) - data).ravel() / scale,
                        p0, x_scale=[1000.0, 1.0, 1.0, 1.0, 1.0], xtol=1e-12, ftol=1e-12, gtol=1e-12, max_nfev=400)
    return res.x, rms(res.fun), int(use.sum())


print("\n   the plan's sphere form fitted to the true tip-body energy, 3-7.5 A, every 4th pixel, starting from C 5000, R 8, h0 7, no offset")
for name in NAMES:
    truth, plan = truths[name], plans[name]
    body = truth.spec.tip_body
    t0 = time.time()
    fits = {w: sphere_fit(truth, plan, *w) for w in ((3.0, 7.5), (3.0, 5.0), (5.0, 7.5))}
    p, rel, nz = fits[(3.0, 7.5)]
    text = f"C {p[0]:.0f} meV A^3, R {p[1]:.3f} A, h0 {p[2]:.3f} A, offset ({p[3]:+.3f}, {p[4]:+.3f}) A; rms residual {rel:.1e} of the signal ({nz} heights)"
    if body.kind == "sphere":
        dev = max(abs(p[0] / body.strength_mev_a3 - 1), abs(p[1] / body.radius_a - 1), abs(p[2] / body.gap0_a - 1))
        report(dev < 0.01 and rel < 1e-5 and abs(p[3]) < 0.01 and abs(p[4]) < 0.01,
               f"{name} (true C {body.strength_mev_a3:.0f}, R {body.radius_a}, h0 {body.gap0_a}): recovered {text}; parameters within {dev:.1e} (accept 1%) "
               f"({time.time() - t0:.0f} s)")
        continue
    pa, pb = fits[(3.0, 5.0)][0], fits[(5.0, 7.5)][0]
    # what the misfit means: frequency shift of the best sphere against the true tip body, and the energy it implies at the closest plane
    sphere_spec = truth.spec.replace(tip_body=TipBodySpec(kind="sphere", strength_mev_a3=p[0], radius_a=p[1], gap0_a=p[2], offset_x=p[3],
                                                          offset_y=p[4], element_weights=body.element_weights))
    xx, yy = np.meshgrid(truth.x[::4], truth.y[::4])
    fitted = Plan(sphere_spec).columns(xx.ravel(), yy.ravel())["parts"]["tip_body"]
    true_df = truth["df_tip_body"][::4, ::4].reshape(-1, len(truth.z))
    true_u = truth["energy_tip_body"][::4, ::4].reshape(-1, len(truth.z))
    cm = corner_mask(xx.shape, 3).ravel()

    def contrast(a):
        return a - a[cm].mean(axis=0)

    misfit = contrast(fitted["df"]) - contrast(true_df)
    window = (truth.z >= 3.0) & (truth.z <= 7.0)
    chi2 = float(np.sum((misfit[:, window] / NOISE_HZ) ** 2))
    e0 = contrast(fitted["energy"])[:, 0] - contrast(true_u)[:, 0]
    report(rel > 0.01 and chi2 > 100.0,
           f"{name}: not a sphere. Best sphere: {text} (the sphere twin: below 1e-5). Windows 3-5 and 5-7.5 A give C {pa[0]:.0f} -> {pb[0]:.0f} "
           f"({pb[0] / pa[0] - 1:+.0%}), R {pa[1]:.2f} -> {pb[1]:.2f}, h0 {pa[2]:.2f} -> {pb[2]:.2f} A")
    i3, i5 = int(np.argmin(np.abs(truth.z - 3.0))), int(np.argmin(np.abs(truth.z - 5.0)))
    note(f"{name}: the best sphere misses the tip body's frequency-shift contrast by {rms(misfit[:, i3]):.4f} Hz rms at 3 A ({np.max(np.abs(misfit[:, i3])):.3f} max) and "
         f"{rms(misfit[:, i5]):.4f} at 5 A, below the {NOISE_HZ} Hz noise per pixel but, pooled over the {misfit.shape[0]} pixels and heights of 3-7 A, chi^2 = {chi2:.0f} "
         f"(detectable); extrapolated to the closest plane it puts {rms(e0):.1f} meV rms ({np.max(np.abs(e0)):.1f} max) of tip-body energy contrast in the wrong place, "
         f"which a sphere-based split would hand to the apex term ({time.time() - t0:.0f} s)")

print("\n5. Realism, against the real volume (data/derived/reference.npz, read only)")
with np.load(REFERENCE_PATH) as f:
    real = dict(z=f["z"], df=f["df_raw"].astype(float), corners=f["corner_mask"], substrate=f["substrate_energy"], energy=f["energy"].astype(float))
heights = (0.0, 1.0, 3.0, 5.0, 7.5)


def realism(df, z, corners):
    out = dict(range0=(float(df[:, :, 0].min()), float(df[:, :, 0].max())))
    for zz in heights:
        i = int(np.argmin(np.abs(z - zz)))
        c = df[:, :, i] - df[:, :, i][corners].mean()
        out[zz] = (float(c.min()), float(c.max()))
    return out


r_real = realism(real["df"], real["z"], real["corners"])
note("real volume: closest plane {:.2f} to {:+.2f} Hz; contrast with the corners ".format(*r_real["range0"])
     + ", ".join(f"{zz:g} A {r_real[zz][0]:+.2f}..{r_real[zz][1]:+.2f}" for zz in heights)
     + f" Hz; substrate {real['substrate'][0]:.0f} meV at the closest plane (zero at 30 A); molecule-specific energy {real['energy'][:, :, 0].min():.0f} meV at its deepest")
for name in NAMES:
    truth, plan = truths[name], plans[name]
    vol = lattice_volume(paths[name][0], truth.z)
    r = realism(vol, truth.z, corner_mask(vol.shape[:2]))
    sub_u, _ = truth.rezeroed("substrate", truth.z_top)
    apex_min, apex_total_min = float(truth.energy("apex").min()), float(truth.energy("apex_total").min())
    body = truth["df_tip_body"].astype(float)
    cm = corner_mask(body.shape[:2])
    body_contrast = {zz: float(np.max(np.abs(body[:, :, i] - body[:, :, i][cm].mean()))) for zz in (3.0, 5.0, 7.0)
                     for i in [int(np.argmin(np.abs(truth.z - zz)))]}
    mol = truth.molecule_energy()[:, :, 0]
    note(f"{name}: closest plane {r['range0'][0]:.2f} to {r['range0'][1]:+.2f} Hz; contrast " + ", ".join(f"{zz:g} A {r[zz][0]:+.2f}..{r[zz][1]:+.2f}" for zz in heights)
         + f" Hz; substrate {sub_u[:, :, 0].mean():.0f} meV; molecule-specific {mol.min():.0f} meV at its deepest; apex well {apex_min:.0f} meV "
         f"({apex_total_min:.0f} with the dipole); tip-body contrast alone " + ", ".join(f"{v:.3f} Hz at {k:g} A" for k, v in body_contrast.items()))
    gross = (r["range0"][0] > -15 and r["range0"][1] < 10 and 0.3 < r[3.0][0] / r_real[3.0][0] < 3.0 and 0.5 < sub_u[:, :, 0].mean() / real["substrate"][0] < 2.0
             and -160 <= apex_total_min <= -50 and 0.02 <= body_contrast[3.0] <= 0.4 and 0.01 <= body_contrast[5.0])
    report(gross, f"{name}: not grossly off (closest plane within -15..+10 Hz, contrast at 3 A within 3x of the real, substrate within 2x, apex well 50-160 meV, "
                  "tip-body contrast 0.02-0.4 Hz at 3 A and at least 0.01 Hz at 5 A)")
    del vol

print("\n6. Determinism: columns regenerated from the spec stored in the file")
for name in NAMES:
    with h5py.File(paths[name][0], "r") as h:
        spec = TwinSpec.from_json(h.attrs["twin_spec"])
        x, y = h["x"][...], h["y"][...]
    plan = Plan(spec)
    rng = np.random.default_rng(7)
    pix = [(int(a), int(b)) for a, b in zip(rng.integers(0, len(y), 5), rng.integers(0, len(x), 5))]
    res = plan.columns(np.array([x[b] for _, b in pix]), np.array([y[a] for a, _ in pix]), truth=False)
    regenerated_df = (res["df"] + plan.column_noise(np.array([x[b] for _, b in pix]), np.array([y[a] for a, _ in pix]))).astype(np.float32)
    same_df = np.array_equal(regenerated_df, stored_columns(paths[name][0], pix).astype(np.float32))
    same_i = np.array_equal(res["current"].astype(np.float32), stored_columns(paths[name][0], pix, "Current").astype(np.float32))
    report(same_df and same_i, f"{name}: 5 random columns, all 3001 heights, frequency shift and current bit-identical to the file")

print("\n7. Reference.build on a twin (not saved; Reference.get is never called on a twin)")
name = NAMES[-1]
release_memory()
t0 = time.time()
ref = Reference.build(paths[name][0])
truth = truths[name]
mol = truth.molecule_energy()
diff = ref.energy[:, :, 0] - mol[:, :, 0]
over = ref.molecule_mask
iy, ix = ref.site(truth.spec.molecule_x, truth.spec.molecule_y)
raw = (ref.df_raw - ref.df_raw[ref.corner_mask].mean(axis=0)) @ ref.to_energy.T
diff_raw = raw[:, :, 0] - mol[:, :, 0]
report(rms(diff[over]) < 2.0 and rms(diff_raw[over]) < 0.5,
       f"{name}: built in {time.time() - t0:.0f} s. Its molecule-specific energy at the closest plane differs from the truth by {rms(diff[over]):.2f} meV rms over "
       f"the molecule ({over.mean():.0%} of the frame), {np.max(np.abs(diff[over])):.2f} max, {diff[iy, ix]:+.2f} at the centre (truth {mol[iy, ix, 0]:.1f}); "
       f"without the 5 x 5 kernel above 1 A the difference is {rms(diff_raw[over]):.3f} meV rms, so the kernel's blur is the whole difference (accept 2 and 0.5)")
note(f"{name}: deepest reference energy {ref.energy[:, :, 0].min():.1f} meV at {ref.meta['deepest_site']}, truth {mol[:, :, 0].min():.1f}; "
     f"reference substrate {ref.substrate_energy[0]:.0f} meV at the closest plane, truth (corner mean) "
     f"{truth.rezeroed('total', truth.z_top)[0][ref.corner_mask].mean(axis=0)[0]:.0f}")
del ref
release_memory()

print("\nRESULT:", "all checks passed" if ok else "SOME CHECKS FAILED")
sys.exit(0 if ok else 1)
