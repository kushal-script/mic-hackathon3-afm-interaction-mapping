"""Checks of the synthetic twins (twin.py) against the build plan's "done when", and against what piece 9 needs.

Usage: python -I ps35/check_twin.py [names...]      (default: twin_sphere twin_pyramid, generated first
       with python -I ps35/twin.py --name twin_sphere --preset sphere, and the same for pyramid)

1. Format: each file passes TipVoxel's own validation (same dtype, chunks and filters as the real file),
   loads in FastSimulator and gives finite readings; Instrument builds its noise model from the file and
   runs a column. Each twin is loaded in its own short child process, so only one is ever in memory.
2. Forward model: the stored frequency shift equals pes.frequency_shift_from_gradient applied to the
   twin's analytic force gradient; and the analytic force and force gradient equal finite differences
   of the energy, part by part (so part 2 cannot pass on a wrong gradient).
3. Done when: potential to frequency shift and back agrees within 1%, at 40 pm and at 60 pm; plus tight
   regression lines (the round trip actually achieves about 1e-6), including the molecule-specific
   energy, which is the quantity that would show an error in a molecule part.
4. The parts: they sum to the total; the apex has left the tip-body window (3-7.5 A) and the tip body
   dominates it; the plan's split, done noise-free on what piece 9 will see, recovers the sphere twin
   exactly and is measurably wrong on the pyramid twin.
5. Realism against the real volume (notes; fails only if grossly off), and the optional pixel noise
   against the real file's profile.
6. Determinism: columns regenerated from the stored spec equal the stored ones exactly.
7. Reference.build on a twin (never .get, so nothing is saved): its molecule-specific energy against
   the truth. Also run in a child process, before anything else is loaded.
8. Other geometries: each twin's stored spec (written before geometry_path existed) loads with the CoPc
   geometry and writes back to the identical JSON; an Au adatom (a temporary .xyz) gets its parameters
   from twin.py's element tables, stored in its spec, and its parts' frequency shifts sum to the column's.

Lines marked "note" report numbers to quote; they are not pass or fail.
"""
import gc
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import h5py
import numpy as np
from scipy.ndimage import uniform_filter
from scipy.optimize import least_squares

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pes import conversion_matrices, frequency_shift_from_gradient  # noqa: E402
from reference import REFERENCE_PATH, corner_mask, sample_heights  # noqa: E402
from twin import (GEOMETRY_PATH, MEV_A2_TO_N_PER_M, MEV_A_TO_PN, MOLECULE_PARTS, PARTS, REAL_DATA_PATH, DipoleSpec, Model, Plan,  # noqa: E402
                  TipBodySpec, TwinSpec, load_truth, place_molecule, twin_paths)

ok = True
NOISE_HZ = 0.04          # the real file's frequency-shift noise per sample
CHILD = len(sys.argv) > 1 and sys.argv[1] == "--child"
NAMES = (sys.argv[3:] if CHILD else sys.argv[1:]) or ["twin_sphere", "twin_pyramid"]


def report(good, text):
    global ok
    ok &= bool(good)
    print(f"   {'ok  ' if good else 'FAIL'} {text}")


def note(text):
    print(f"   note {text}")


def rms(v):
    return float(np.sqrt(np.mean(np.square(v))))


def sites(spec, x, y):
    """Four test columns, snapped to pixels: molecule centre, an atom, a ring centre, a bare corner."""
    mol = place_molecule(spec)
    a = np.radians(spec.molecule_angle_deg)
    ring = np.array([spec.molecule_x, spec.molecule_y]) + 5.307 * np.array([np.cos(a), np.sin(a)])
    atom = mol.xyz[mol.classes.index("C_N"), :2]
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
        return np.concatenate([sample_heights(d[r:r + rows], z, heights) for r in range(0, d.shape[0], rows)])


def simulator_checks(name):
    """Part 1 for one twin (run in a child process: the simulator holds both volumes in memory)."""
    from fast_reader import FastSimulator
    from instrument import Instrument
    from TipVoxel_1_1 import CleanDataReader, _open_validate
    h5_path, truth_path = twin_paths(name)
    h, axes = _open_validate(Path(h5_path))
    try:
        attrs = dict(h.attrs)
        with h5py.File(REAL_DATA_PATH, "r") as real:
            filters = {c: (real[c].dtype, real[c].chunks, real[c].compression, real[c].shuffle) for c in ("Current", "FrequencyShift")}
        layout = all((h[c].dtype, h[c].chunks, h[c].compression, h[c].shuffle) == filters[c] for c in filters)
    finally:
        h.close()
    spec = TwinSpec.from_json(attrs["twin_spec"])
    with np.load(truth_path) as f:
        same_spec = TwinSpec.from_json(str(f["spec"])) == spec
    with CleanDataReader(h5_path) as reader:
        profiles = reader.noise_profiles()
    desc = str(attrs["data_description"]).lower()
    report(layout and same_spec and "clean" in desc and "synthetic twin" in desc and float(attrs["oscillation_amplitude"]) == spec.amplitude_pm
           and len(profiles["FrequencyShift"][0]) == 38,
           f"{name}: passes TipVoxel's validation; float32, chunks (40, 40, 64), lzf with shuffle, as the real file; amplitude "
           f"{float(attrs['oscillation_amplitude']):g} pm as in the spec; spec in the file equals the truth's; noise profiles present; "
           f"{os.path.getsize(h5_path) / 1e6:.0f} MB + truth {os.path.getsize(truth_path) / 1e6:.0f} MB")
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
    with h5py.File(REAL_DATA_PATH, "r") as real:
        real_bounds = {k: (float(real[k][0]), float(real[k][-1])) for k in "xyz"}
    report(np.all(np.isfinite(readings)) and bounds == real_bounds,
           f"{name}: loads in FastSimulator ({time.time() - t0:.1f} s); {len(readings)} measurements at 4 positions x 5 heights are finite; "
           f"bounds identical to the real file's (x {bounds['x'][0]:g}-{bounds['x'][1]:g}, y {bounds['y'][0]:g}-{bounds['y'][1]:g}, z {bounds['z'][0]:g}-{bounds['z'][1]:g} A)")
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


def reference_checks(name):
    """Part 7 for one twin (run in a child process: Reference.build reads the whole volume)."""
    from reference import Reference
    t0 = time.time()
    ref = Reference.build(twin_paths(name)[0])
    seconds = time.time() - t0
    truth = load_truth(name)
    mol = truth.molecule_energy()
    diff = ref.energy[:, :, 0] - mol[:, :, 0]
    over = ref.molecule_mask
    iy, ix = ref.site(truth.spec.molecule_x, truth.spec.molecule_y)
    raw = (ref.df_raw - ref.df_raw[ref.corner_mask].mean(axis=0)) @ ref.to_energy.T
    diff_raw = raw[:, :, 0] - mol[:, :, 0]
    report(rms(diff[over]) < 2.0 and rms(diff_raw[over]) < 0.5,
           f"{name}: built in {seconds:.0f} s. Its molecule-specific energy at the closest plane differs from the truth by {rms(diff[over]):.2f} meV rms over "
           f"the molecule ({over.mean():.0%} of the frame), {np.max(np.abs(diff[over])):.2f} max, {diff[iy, ix]:+.2f} at the centre (truth {mol[iy, ix, 0]:.1f}); "
           f"without the 5 x 5 kernel above 1 A the difference is {rms(diff_raw[over]):.3f} meV rms, so the kernel's blur is the whole difference (accept 2 and 0.5)")
    note(f"{name}: deepest reference energy {ref.energy[:, :, 0].min():.1f} meV at {ref.meta['deepest_site']}, truth {mol[:, :, 0].min():.1f}; "
         f"reference substrate {ref.substrate_energy[0]:.0f} meV at the closest plane, truth (corner mean) "
         f"{truth.rezeroed('total', truth.z_top)[0][ref.corner_mask].mean(axis=0)[0]:.0f}")


def child(part, name):
    """Run one part in a child process, one at a time; returns its printed lines."""
    global ok
    done = subprocess.run([sys.executable, "-I", os.path.abspath(__file__), "--child", part, name], capture_output=True, text=True)
    ok &= done.returncode == 0
    text = done.stdout.rstrip("\n")
    if done.returncode != 0 and "FAIL" not in text:
        text += "\n   FAIL child process for " + part + " " + name + " ended with:\n" + done.stderr[-2000:]
    return text


if CHILD:
    {"simulator": simulator_checks, "reference": reference_checks}[sys.argv[2]](NAMES[0])
    sys.exit(0 if ok else 1)

paths = {name: twin_paths(name) for name in NAMES}
missing = [str(p) for pair in paths.values() for p in pair if not p.exists()]
if missing:
    print("missing twin files:", ", ".join(missing))
    sys.exit(1)

print("1. Format: TipVoxel, FastSimulator, Instrument (each twin in its own child process)")
for name in NAMES:
    print(child("simulator", name), flush=True)
reference_lines = child("reference", NAMES[-1])   # part 7, run now while nothing else is in memory
gc.collect()
truths = {name: load_truth(name) for name in NAMES}
specs = {name: truths[name].spec for name in NAMES}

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
for name in NAMES:
    # the analytic derivatives themselves, against central differences (step 1e-4 A) at columns and heights that cross
    # the apex switch (4.5-6.5 A from each atom), the molecule's edge and the bare gold
    m = plans[name].model
    xs, ys = np.array([10.4, 9.0, 12.3, 0.5, 15.0, 11.1]), np.array([9.5, 8.0, 11.1, 0.5, 3.0, 10.2])
    z = np.array([0.0, 0.3, 1.0, 1.7, 2.2, 2.6, 3.0, 7.0, 15.0, 29.0])
    h, worst = 1e-4, {}
    for p in PARTS:
        u0, f0, k0 = getattr(m, p)(xs, ys, z)
        up, fp, _ = getattr(m, p)(xs, ys, z + h)
        um, fm, _ = getattr(m, p)(xs, ys, z - h)
        f_fd = -(up - um) / (2 * h) * MEV_A_TO_PN
        k_fd = -(fp - fm) / (2 * h) / MEV_A_TO_PN * MEV_A2_TO_N_PER_M
        if np.max(np.abs(f0)) == 0.0:
            worst[p] = (0.0, 0.0)
            continue
        worst[p] = (float(np.max(np.abs(f_fd - f0)) / np.max(np.abs(f0))), float(np.max(np.abs(k_fd - k0)) / np.max(np.abs(k0))))
    report(max(max(v) for v in worst.values()) < 1e-5,
           f"{name}: analytic force and force gradient equal central differences of the energy and of the force, every part (relative to the part's "
           "largest value; accept 1e-5): " + "; ".join(f"{p} {a:.0e} / {b:.0e}" for p, (a, b) in worst.items()))

print("\n3. Done when: potential to frequency shift and back agrees within 1%")
note("metric: for each column, the largest error over all heights of the energy converted from the stored frequency shift (pes.conversion_matrices, the "
     "exact conversion), divided by the true energy at the closest plane; the truth under the conversion's convention U(z) - U(zt) - F(zt)(zt - z). "
     "Forces: largest error over the heights divided by the largest true force. Molecule-specific energy: the same conversion to 10 A of the column minus "
     "the mean of the four 1 A corner squares, against the true total treated the same way (as reference.py); error in meV at every height")
amp_cases = [(name, specs[name], None) for name in NAMES] + [(f"{NAMES[-1]} at 60 pm (columns only)", specs[NAMES[-1]].replace(amplitude_pm=60.0), NAMES[-1])]
corner_pixels = np.argwhere(corner_mask((len(truths[NAMES[0]].y), len(truths[NAMES[0]].x))))
for label, spec, base in amp_cases:
    plan = Plan(spec) if base else plans[label]
    s = sites(spec, plan.x, plan.y)
    pix = [(v[0], v[1]) for v in s.values()]
    xs, ys = np.array([v[2] for v in s.values()]), np.array([v[3] for v in s.values()])
    cx, cy = plan.x[corner_pixels[:, 1]], plan.y[corner_pixels[:, 0]]
    if base:
        both = plan.columns(np.concatenate([xs, cx]), np.concatenate([ys, cy]), truth=False)["df"].astype(np.float32).astype(float)  # as a file would hold it
        df, corners = both[:len(xs)], both[len(xs):]
        df40 = stored_columns(paths[base][0], pix)
        note(f"{label}: the amplitude is used: at the closest plane over the atom {df[1, 0]:+.3f} Hz at 60 pm against {df40[1, 0]:+.3f} Hz at 40 pm; "
             f"over the corner {df[3, 0]:+.3f} against {df40[3, 0]:+.3f}")
    else:
        df = stored_columns(paths[label][0], pix)
        with h5py.File(paths[label][0], "r") as h:
            d = h["FrequencyShift"]
            corners = np.concatenate([d[a:b, c:e].reshape(-1, d.shape[2]).astype(float) for a, b in ((0, 10), (190, 200)) for c, e in ((0, 10), (190, 200))])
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
               + ", ".join(f"{v:.0f}" for v in u_true[:, 0]) + f" meV at the four columns), force within {f_rel.max():.1e} (done when: 1%)")
        report(e_rel.max() < 1e-4 and f_rel.max() < 1e-3,
               f"{label}, zero at {z_top:g} A, regression: energy {e_rel.max():.1e} (accept 1e-4, i.e. 0.04-0.1 meV), force {f_rel.max():.1e} (accept 1e-3)")
    # molecule-specific energy, defined exactly as reference.py defines it, truth from the analytic model at the same columns
    heights, to_energy, _, _ = conversion_matrices(plan.sensor, 10.0)
    mol_conv = (sample_heights(df, plan.z, heights) - sample_heights(corners, plan.z, heights).mean(axis=0)) @ to_energy.T
    parts = plan.model.parts(np.concatenate([xs, cx]), np.concatenate([ys, cy]), heights)
    u, f = sum(v[0] for v in parts.values()), sum(v[1] for v in parts.values())
    u_ref = u - u[:, -1:] - f[:, -1:] * (10.0 - heights) / MEV_A_TO_PN
    mol_true = u_ref[:len(xs)] - u_ref[len(xs):].mean(axis=0)
    diff = mol_conv - mol_true
    report(np.max(np.abs(diff)) <= 0.01 * abs(mol_true[0, 0]) and np.max(np.abs(diff)) < 0.01,
           f"{label}: molecule-specific energy at the closest plane converted " + ", ".join(f"{a:.2f}" for a in mol_conv[:, 0])
           + " against true " + ", ".join(f"{b:.2f}" for b in mol_true[:, 0])
           + f" meV; largest difference over all heights {np.max(np.abs(diff)):.4f} meV (accept 1% of the centre's {abs(mol_true[0, 0]):.0f} meV, and 0.01 meV)")

print("\n4. The parts")
for name in NAMES:
    truth, plan = truths[name], plans[name]
    s = sites(truth.spec, plan.x, plan.y)
    pix = [(v[0], v[1]) for v in s.values()]
    xs, ys = np.array([v[2] for v in s.values()]), np.array([v[3] for v in s.values()])
    parts = plan.model.parts(xs, ys, truth.z)
    worst_e = max(float(np.max(np.abs(np.array([truth[f"energy_{p}"][iy, ix] for iy, ix in pix]) - parts[p][0]))) for p in PARTS)
    total_e = np.array([sum(truth[f"energy_{p}"][iy, ix].astype(float) for p in PARTS) for iy, ix in pix])
    sum_e = sum(parts[p][0] for p in PARTS)
    stored = sample_heights(stored_columns(paths[name][0], pix), plan.z, truth.z)
    total_df = np.array([sum(truth[f"df_{p}"][iy, ix].astype(float) for p in PARTS) for iy, ix in pix])
    per_part = []
    for p in PARTS:
        g = lambda zz: plan.model.parts(xs[:1], ys[:1], zz.ravel())[p][2].reshape(zz.shape)  # noqa: E731
        exact = frequency_shift_from_gradient(g, truth.z, plan.sensor)
        per_part.append(float(np.max(np.abs(truth[f"df_{p}"][pix[0]] - exact))))
    report(worst_e < 1e-3 and np.max(np.abs(total_e - sum_e)) < 1e-3 and np.max(np.abs(stored - total_df)) < 5e-3 and max(per_part) < 1e-5,
           f"{name}: the stored parts equal the analytic ones ({worst_e:.1e} meV, float32; accept 1e-3) and sum to the total energy; their frequency shifts "
           f"sum to the stored volume ({np.max(np.abs(stored - total_df)):.1e} Hz, linear interpolation of the 0.01 A axis; accept 5e-3) and each equals "
           f"pes on its own gradient ({max(per_part):.1e} Hz; accept 1e-5)")
    mol = truth.energy("molecule")[:, :, 0]
    note(f"{name}: at the closest plane, molecule centre: substrate {truth['energy_substrate'][pix[0]][0]:.0f}, tip body {truth['energy_tip_body'][pix[0]][0]:.1f}, "
         f"apex {truth['energy_apex'][pix[0]][0]:.1f}, apex dipole {truth['energy_apex_dipole'][pix[0]][0]:.1f} meV (zero at infinity); "
         f"molecule-specific parts {mol.min():.1f} to {mol.max():.1f} meV over the frame")

print("\n   the tip-body window: largest frequency-shift contrast with the corners, per part (Hz)")
for name in NAMES:
    truth = truths[name]
    cm = corner_mask((len(truth.y), len(truth.x)))
    win = (truth.z >= 3.0) & (truth.z <= 7.5)
    contrast = {}
    for p in MOLECULE_PARTS:
        d = truth[f"df_{p}"]
        contrast[p] = np.array([float(np.max(np.abs(d[:, :, i] - d[:, :, i][cm].mean()))) for i in range(len(truth.z))])
    leak = contrast["apex"] + contrast["apex_dipole"]
    show = [int(np.argmin(np.abs(truth.z - zz))) for zz in (2.0, 3.0, 4.0, 5.0, 7.5)]
    report(np.all(contrast["apex"][win] < 0.01) and np.all(contrast["tip_body"][win] > 5.0 * leak[win]),
           f"{name}: apex (Lennard-Jones) below 0.01 Hz at every height of 3-7.5 A (largest {contrast['apex'][win].max():.4f}), and the tip body at least 5 times "
           f"apex + dipole there (smallest ratio {np.min(contrast['tip_body'][win] / np.maximum(leak[win], 1e-12)):.0f}): "
           + "; ".join(f"{truth.z[i]:.2f} A body {contrast['tip_body'][i]:.3f}, apex {contrast['apex'][i]:.3f}, dipole {contrast['apex_dipole'][i]:.3f}" for i in show))
    del contrast


def sphere_model(spec, p, weights=None):
    """The plan's fit form as a twin.Model: one sphere, U = -C R^3 / [rho^2 + h (h + 2R)]^3 per atom (unit weights unless given)."""
    c, r, h0, ox, oy = p
    body = TipBodySpec(kind="sphere", strength_mev_a3=c, radius_a=r, gap0_a=h0, offset_x=ox, offset_y=oy)
    if weights is not None:
        body.element_weights = dict(weights)
    return Model(spec.replace(tip_body=body))


def plan_split(truth, plan, target, window=(3.0, 7.5), fit_step=8):
    """The plan's split done noise-free: the sphere form (unit weights) plus a free constant per height, fitted to the
    frequency-shift contrast `target` ([y, x, z] on the lattice) in the window, every fit_step-th pixel. Returns the fit."""
    lat = truth.z
    win = (lat >= window[0]) & (lat <= window[1])
    op = plan.to_lattice[1][win]
    live = np.flatnonzero(np.any(op != 0.0, axis=0))
    nodes, op = plan.ops[1].z_nodes[live], op[:, live]
    xx, yy = np.meshgrid(truth.x[::fit_step], truth.y[::fit_step])
    data = target[::fit_step, ::fit_step][:, :, win].reshape(-1, win.sum()).astype(float)

    def resid(p):
        _, _, k = sphere_model(truth.spec, p).tip_body(xx.ravel(), yy.ravel(), nodes)
        d = k @ op.T - data
        return (d - d.mean(axis=0)).ravel() / NOISE_HZ

    fits = [least_squares(resid, p0, x_scale=[1000.0, 1.0, 1.0, 1.0, 1.0], bounds=([0.0, 0.2, 0.5, -5.0, -5.0], [1e7, 40.0, 20.0, 5.0, 5.0]),
                          max_nfev=300) for p0 in ([1.0e4, 8.0, 7.0, 0.0, 0.0], [3.0e4, 4.0, 5.0, 0.0, 0.0])]
    return min(fits, key=lambda r: r.cost)


def reference_convention(u, f, lat, cm):
    """Energy with zero energy and force at 10 A (the lattice top), minus its mean over the corner squares: reference.py's convention."""
    e = u - u[..., -1:] - f[..., -1:] * (lat[-1] - lat) / MEV_A_TO_PN
    return e - e[cm].mean(axis=0)


print("\n   the plan's split, noise-free, on what piece 9 sees: the sphere form (no element weights, free lateral offset) plus a free constant per height,")
print("   fitted to the molecule-specific frequency shift (tip body + apex + dipole) in 3-7.5 A every 8th pixel; apex = molecule-specific energy - sphere,")
print("   scored at the closest plane against the true apex + dipole, both in reference.py's convention, over the molecule (true energy below -20 meV)")
for name in NAMES:
    truth, plan = truths[name], plans[name]
    t0 = time.time()
    lat = truth.z
    cm = corner_mask((len(truth.y), len(truth.x)))
    xx, yy = np.meshgrid(truth.x, truth.y)
    energy = {p: reference_convention(truth[f"energy_{p}"].astype(float), truth[f"force_{p}"].astype(float), lat, cm)[:, :, 0] for p in MOLECULE_PARTS}
    mol_e = sum(energy.values())
    apex_true = energy["apex"] + energy["apex_dipole"]
    over = mol_e < -20.0

    def sphere_energy0(p):
        u, f, _ = sphere_model(truth.spec, p).tip_body(xx.ravel(), yy.ravel(), lat[[0, -1]])
        u, f = u.reshape(xx.shape + (2,)), f.reshape(xx.shape + (2,))
        e = u[:, :, 0] - u[:, :, 1] - f[:, :, 1] * (lat[-1] - lat[0]) / MEV_A_TO_PN
        return e - e[cm].mean()

    fit = plan_split(truth, plan, sum(truth[f"df_{p}"] for p in MOLECULE_PARTS))
    p = fit.x
    err = (mol_e - sphere_energy0(p)) - apex_true
    text = (f"C {p[0]:.0f} meV A^3, R {p[1]:.2f} A, h0 {p[2]:.2f} A, offset ({p[3]:+.2f}, {p[4]:+.2f}) A; noise-free chi^2 {2 * fit.cost:.0f} over {fit.fun.size} "
            f"values at 0.04 Hz; apex error at the closest plane {rms(err[over]):.2f} meV rms, {np.max(np.abs(err[over])):.2f} max (true apex + dipole "
            f"{apex_true[over].min():.1f} to {apex_true[over].max():.1f} meV)")
    body = truth.spec.tip_body
    if body.kind == "sphere" and set(body.element_weights.values()) == {1.0}:
        true_p = np.array([body.strength_mev_a3, body.radius_a, body.gap0_a])
        dev = float(np.max(np.abs(p[:3] / true_p - 1.0)))
        report(dev < 0.01 and max(abs(p[3] - body.offset_x), abs(p[4] - body.offset_y)) < 0.01 and rms(err[over]) < 0.5,
               f"{name} (true C {true_p[0]:.0f}, R {true_p[1]:g}, h0 {true_p[2]:g}): recovered {text}; parameters within {dev:.1e} (accept 1%, and 0.5 meV) "
               f"({time.time() - t0:.0f} s)")
        continue
    # the substrate tilt left in reference.py's molecule-specific energy, for scale
    tilt = (truth.molecule_energy()[:, :, 0] - mol_e)[over]
    report(rms(err[over]) >= 3.0 and rms(err[over]) >= 3.0 * rms(tilt - tilt.mean()),
           f"{name}: a sphere cannot stand in for this tip body: {text}; that is {rms(err[over]) / rms(tilt - tilt.mean()):.0f} times the substrate tilt left in the "
           f"reference's molecule-specific energy ({rms(tilt - tilt.mean()):.2f} meV rms) (accept 3 meV rms and 3 times) ({time.time() - t0:.0f} s)")
    t0 = time.time()
    geo = plan_split(truth, plan, truth["df_tip_body"])
    e_body = reference_convention(truth["energy_tip_body"].astype(float), truth["force_tip_body"].astype(float), lat, cm)[:, :, 0]
    miss = sphere_energy0(geo.x) - e_body
    note(f"{name}: the same fit to the tip body alone (shape only, no apex or dipole leak): C {geo.x[0]:.0f}, R {geo.x[1]:.2f}, h0 {geo.x[2]:.2f}; it misplaces "
         f"{rms(miss[over]):.2f} meV rms ({np.max(np.abs(miss[over])):.2f} max) of tip-body energy at the closest plane, out of a true tip-body contrast of "
         f"{e_body[over].min():.1f} to {e_body[over].max():.1f} meV; the misfit in the window is {rms(geo.fun) * NOISE_HZ:.4f} Hz rms per pixel, below the 0.04 Hz "
         f"noise, chi^2 {2 * geo.cost:.0f} over {geo.fun.size} values ({time.time() - t0:.0f} s)")

print("\n   formula self-consistency (not a test of piece 9): the plan's form, no element weights, fitted to the sphere twin's isolated true tip-body energy")
for name in NAMES:
    truth, plan = truths[name], plans[name]
    body = truth.spec.tip_body
    if body.kind != "sphere":
        continue
    lat = truth.z
    use = (lat >= 3.0) & (lat <= 7.5)
    xx, yy = np.meshgrid(truth.x[::4], truth.y[::4])
    data = truth["energy_tip_body"][::4, ::4][:, :, use].reshape(-1, use.sum()).astype(float)
    res = least_squares(lambda q: (sphere_model(truth.spec, q).tip_body(xx.ravel(), yy.ravel(), lat[use])[0] - data).ravel() / rms(data),
                        [5000.0, 8.0, 7.0, 0.0, 0.0], x_scale=[1000.0, 1.0, 1.0, 1.0, 1.0], xtol=1e-12, ftol=1e-12, gtol=1e-12, max_nfev=400)
    q = res.x
    dev = max(abs(q[0] / body.strength_mev_a3 - 1), abs(q[1] / body.radius_a - 1), abs(q[2] / body.gap0_a - 1))
    report(dev < 1e-3 and rms(res.fun) < 1e-5,
           f"{name}: C {q[0]:.0f}, R {q[1]:.4f}, h0 {q[2]:.4f}, offset ({q[3]:+.4f}, {q[4]:+.4f}); rms residual {rms(res.fun):.1e} of the signal; parameters "
           f"within {dev:.1e}. The twin's tip body is exactly the plan's form, so piece 9 can be held to recovering it")

print("\n5. Realism, against the real volume (data/derived/reference.npz, read only)")
with np.load(REFERENCE_PATH) as f:
    real = dict(z=f["z"], df=f["df_raw"].astype(float), corners=f["corner_mask"], substrate=f["substrate_energy"], energy=f["energy"].astype(float),
                pixel_noise=f["pixel_noise_hz"])
heights = (0.0, 1.0, 3.0, 5.0, 7.5)


def realism(df, z, corners):
    out = dict(range0=(float(df[:, :, 0].min()), float(df[:, :, 0].max())))
    squares = [(a, b) for a in (0, df.shape[0] - 10) for b in (0, df.shape[1] - 10)]
    for zz in (0.0, 3.0):
        i = int(np.argmin(np.abs(z - zz)))
        out[f"corner spread {zz:g}"] = float(np.ptp([df[a:a + 10, b:b + 10, i].mean() for a, b in squares]))
    for zz in heights:
        i = int(np.argmin(np.abs(z - zz)))
        c = df[:, :, i] - df[:, :, i][corners].mean()
        out[zz] = (float(c.min()), float(c.max()))
    return out


r_real = realism(real["df"], real["z"], real["corners"])
note("real volume: closest plane {:.2f} to {:+.2f} Hz; contrast with the corners ".format(*r_real["range0"])
     + ", ".join(f"{zz:g} A {r_real[zz][0]:+.2f}..{r_real[zz][1]:+.2f}" for zz in heights)
     + f" Hz; the four corner squares differ by {r_real['corner spread 0']:.3f} Hz at the closest plane and {r_real['corner spread 3']:.3f} at 3 A; "
     f"substrate {real['substrate'][0]:.0f} meV at the closest plane (zero at 30 A); molecule-specific energy {real['energy'][:, :, 0].min():.0f} meV at its deepest")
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
         + f" Hz; corners differ by {r['corner spread 0']:.3f} Hz at the closest plane and {r['corner spread 3']:.3f} at 3 A; substrate {sub_u[:, :, 0].mean():.0f} meV; "
         f"molecule-specific {mol.min():.0f} meV at its deepest; apex well {apex_min:.0f} meV ({apex_total_min:.0f} with the dipole); tip-body contrast alone "
         + ", ".join(f"{v:.3f} Hz at {k:g} A" for k, v in body_contrast.items()))
    gross = (r["range0"][0] > -15 and r["range0"][1] < 10 and 0.3 < r[3.0][0] / r_real[3.0][0] < 3.0 and 0.5 < sub_u[:, :, 0].mean() / real["substrate"][0] < 2.0
             and -160 <= apex_total_min <= -50 and 0.1 <= body_contrast[3.0] <= 0.6 and 0.02 <= body_contrast[5.0] <= 0.2
             and r["corner spread 0"] < 4.0 * r_real["corner spread 0"])
    report(gross, f"{name}: not grossly off (closest plane within -15..+10 Hz, contrast at 3 A within 3x of the real, substrate within 2x, apex well 50-160 meV, "
                  "tip-body contrast 0.1-0.6 Hz at 3 A and 0.02-0.2 Hz at 5 A, corner spread below 4 times the real)")
    del vol

# the optional pixel noise, on one 40-row block (the generator's own path), against the real profile at the lattice heights
spec = specs[NAMES[-1]].replace(pixel_noise=True)
noisy = Plan(spec)
t0 = time.time()
block = np.stack([noisy.row_noise(r) for r in range(40)])                 # what generate() adds to rows 0-39
same = np.array_equal(block[7], noisy.row_noise(7))
lattice_noise = sample_heights(block, noisy.z, real["z"])
residual = lattice_noise - uniform_filter(lattice_noise, size=(5, 5, 1), mode="nearest")
estimate = np.sqrt(np.mean(np.concatenate([residual[:15, :15], residual[:15, -15:]]).reshape(-1, len(real["z"])) ** 2, axis=0))
ratio = estimate / real["pixel_noise"]
tiers = {"0-1 A": real["z"] <= 1.0, "1-3 A": (real["z"] > 1.0) & (real["z"] <= 3.0), "3-10 A": real["z"] > 3.0}
medians = {k: float(np.median(ratio[v])) for k, v in tiers.items()}
report(all(0.9 < v < 1.1 for v in medians.values()) and float(np.max(np.abs(block[:, :, -1]))) == 0.0 and same,
       f"pixel_noise option ({NAMES[-1]}, rows 0-39): measured with Reference.build's own estimator at the 100 lattice heights, twin / real median "
       + ", ".join(f"{k} {v:.2f}" for k, v in medians.items()) + f" (accept 0.9-1.1; 5-95% of heights {np.percentile(ratio, 5):.2f}-{np.percentile(ratio, 95):.2f}); "
       f"none at the top plane, where the real file is a constant; the same row drawn twice is identical ({time.time() - t0:.0f} s)")
del block, lattice_noise, residual

# the optional plane interpolation: computed at the 38 planes only and splined in z like the real file
spec = specs[NAMES[-1]].replace(plane_interpolation=True)
splined = Plan(spec)
s = sites(spec, splined.x, splined.y)
xs, ys = np.array([v[2] for v in s.values()]), np.array([v[3] for v in s.values()])
res, clean = splined.columns(xs, ys, truth=False), plans[NAMES[-1]].columns(xs, ys, truth=False)
on_planes = [int(np.argmin(np.abs(splined.z - p))) for p in splined.planes]
at_planes = float(np.max(np.abs(res["df"][:, on_planes] - clean["df"][:, on_planes])))
gap = np.abs(res["df"] - clean["df"])
bands = {"0-1 A": splined.z <= 1.0, "1-3 A": (splined.z > 1.0) & (splined.z <= 3.0), "3-10 A": (splined.z > 3.0) & (splined.z <= 10.0), "10-30 A": splined.z > 10.0}
zero_current = bool(np.all(res["current"][:, splined.z >= spec.current.zero_from_a] == 0.0)) and bool(np.all(res["current"] >= 0.0))
report(at_planes < 1e-9 and zero_current,
       f"plane_interpolation option ({NAMES[-1]}, the four test columns): equal to the clean volume at the 38 planes ({at_planes:.0e} Hz), current exactly zero from "
       f"{spec.current.zero_from_a:g} A up and never negative; between the planes the spline departs from the clean volume by at most "
       + ", ".join(f"{k} {float(gap[:, v].max()):.4f}" for k, v in bands.items()) + " Hz")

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
print(reference_lines)

print("\n8. Other geometries (TwinSpec.geometry_path; nothing is written but a temporary .xyz)")
for name in NAMES:
    with h5py.File(paths[name][0], "r") as h:
        stored, system = h.attrs["twin_spec"], h.attrs["system"]
    spec = TwinSpec.from_json(stored)
    report(spec.to_json() == stored and not {"geometry_path", "system"} & set(json.loads(stored)) and spec.geometry_file.resolve() == GEOMETRY_PATH.resolve()
           and spec.system_text == system,
           f"{name}: its stored spec (written before the option existed) loads with the CoPc geometry and writes back to the identical JSON "
           f"({len(stored)} characters); 'system' {system!r} as the spec gives it")
with tempfile.TemporaryDirectory() as tmp:
    xyz = Path(tmp) / "adatom.xyz"
    xyz.write_text("1\nsingle Au adatom\nAu 0.000000 0.000000 0.000000\n")
    spec = TwinSpec(name="adatom", geometry_path=str(xyz), molecule_x=9.95, molecule_y=9.95,
                    tip_body=TipBodySpec(kind="sphere", strength_mev_a3=1.4e4, gap0_a=6.0, radius_a=6.0))
    t0 = time.time()
    plan = Plan(spec)
    filled = plan.spec
    xs, ys = np.array([9.95, 11.0, 0.5]), np.array([9.95, 9.0, 0.5])
    res = plan.columns(xs, ys)
    summed = sum(res["parts"][p]["df"] for p in PARTS)
    gap = float(np.max(np.abs(sample_heights(res["df"], plan.z, plan.lattice) - summed)))
    again = TwinSpec.from_json(filled.to_json())
    try:
        Model(spec.replace(dipole=DipoleSpec(enabled=True)))
        refused = "not refused"
    except ValueError as err:
        refused = str(err)
    body = Model(spec.replace(tip_body=TipBodySpec(element_weights={"C": 1.0, "H": 0.45}))).spec.tip_body.element_weights["Au"]
    report(filled.apex.params["Au"] == [1.691, 3.293] and filled.tip_body.element_weights["Au"] == 1.0 and filled.current.weights["Au"] == 3.0
           and body == 1.8 and plan.model.molecule.classes == ("Au",) and np.all(plan.model.charges == 0.0) and again == filled
           and json.loads(filled.to_json())["geometry_path"] == str(xyz) and filled.system_text == "synthetic adatom twin" and gap < 5e-3
           and "['Au']" in refused,
           f"an Au adatom (no CoPc element): UFF eps {filled.apex.params['Au'][0]:g} meV and rmin {filled.apex.params['Au'][1]:g} A, unit body weight "
           f"{filled.tip_body.element_weights['Au']:g} "
           f"(physical {body:g}), current weight {filled.current.weights['Au']:g} filled in and stored in the spec, which round-trips with its "
           f"geometry_path; class {plan.model.molecule.classes}, charges zero with the dipole off; system {filled.system_text!r}; the parts' frequency "
           f"shifts sum to the column's within {gap:.1e} Hz (accept 5e-3); the dipole is refused: {refused!r} ({time.time() - t0:.0f} s)")

print("\nRESULT:", "all checks passed" if ok else "SOME CHECKS FAILED")
sys.exit(0 if ok else 1)
