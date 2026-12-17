"""Check ps35/locate_molecule.py: the molecule's placement from the current map.

(a) On both twins (data/twins/twin_sphere.h5, twin_pyramid.h5; true placement read from their truth files' spec):
    the generator's own current template (its kappa, gap and element weights) must recover the centre within 0.05 A
    and the angle within 0.5 deg, and two templates that do not match the generator (other decay, gap and weights)
    within 0.2 A and 2 deg. The template's atom placement convention must equal the truth file's placed atoms.
(b) On the real file: the placement, its spread over template variants and over the planes used, and the plane-by-
    plane placement are reported (notes, no threshold), with cross-checks against the frequency-shift footprint
    (data/derived/reference.npz, read only) and against the existing centre estimate (the audit's maximum-current pixel).
(c) Symmetry: a two-fold molecule (ideal pentacene, written to a temporary .xyz) on a 200 x 150 frame of 0.12 A pixels,
    its current computed in memory by twin.Model at 8, 53, 98 and 143 deg. locate(geometry, symmetry=2) must recover
    the centre within 0.05 A, the angle within 0.5 deg (modulo 180) and the atoms within 0.05 A rms; with the real
    file's current noise, a background ramp and a mismatched template, within 0.2 A, 2 deg and 0.2 A rms. The default
    symmetry 4 must be refused for this geometry, with a message naming n = 2 (without the check it wrapped 98 deg to 8).

Notes (not checks): the default template (free weights) and a mismatched template in 'relative' residual space on the
twins; the twins' current with the real file's noise and a background ramp added; the template-free estimate; the
frequency-shift footprint of the twins, which calibrates what the real footprint cross-check can show.

Usage: python -I ps35/check_locate_molecule.py   (measured: 136 s, 163 MB peak)
"""
import json
import math
import sys
import tempfile
import time
from pathlib import Path

import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import locate_molecule as lm  # noqa: E402
import twin  # noqa: E402

PROJECT_DIR = Path(__file__).resolve().parents[1]
TWINS = ("twin_sphere", "twin_pyramid")
REFERENCE_PATH = PROJECT_DIR / "data" / "derived" / "reference.npz"
MISMATCHED = {"A (unit weights, kappa 0.8, gap 4.0)": dict(weights=lm.UNIT_WEIGHTS, kappa=0.8, gap=4.0),
              "B (Co 1, N 0.5, C 1.5, H 1; kappa 1.6, gap 2.5)": dict(weights=lm.CARBON_WEIGHTS, kappa=1.6, gap=2.5)}
results = []


def report(ok, text):
    results.append(bool(ok))
    print(f"  {'ok  ' if ok else 'FAIL'} {text}")


def note(text):
    print(f"  note {text}")


def miss(r, tx, ty, ta):
    return max(abs(r["x"] - tx), abs(r["y"] - ty)), abs(lm._dangle(r["angle_deg"], ta))


def describe(r, tx, ty, ta):
    return f"x {r['x']:.4f} ({r['x'] - tx:+.4f}), y {r['y']:.4f} ({r['y'] - ty:+.4f}) A, angle {r['angle_deg']:.3f} ({lm._dangle(r['angle_deg'], ta):+.3f}) deg"


def df_plane(path, height):
    """One frequency-shift plane of a TipVoxel-format file, minus its mean over the four 1 A corner squares."""
    with h5py.File(path, "r") as h:
        z = h["z"][...]
        img = h["FrequencyShift"][:, :, int(np.argmin(np.abs(z - height)))].astype(float)
    c = 10
    return img - np.mean([img[:c, :c], img[:c, -c:], img[-c:, :c], img[-c:, -c:]])


t_start = time.time()
print("1. Twins: placement from the current against the true placement")
for name in TWINS:
    h5 = PROJECT_DIR / "data" / "twins" / f"{name}.h5"
    with np.load(PROJECT_DIR / "data" / "twins" / f"{name}_truth.npz", allow_pickle=False) as f:   # lazy: only these keys are read
        spec = json.loads(str(f["spec"]))
        atoms_true = f["atoms_xyz"][:, :2].astype(float)
    tx, ty, ta = spec["molecule_x"], spec["molecule_y"], spec["molecule_angle_deg"]
    cur = spec["current"]
    print(f"\n   {name}: true x {tx}, y {ty} A, angle {ta} deg; generator: kappa {cur['kappa_per_a']}, gap {spec['apex_gap0_a']}, weights {cur['weights']}")
    dev = float(np.max(np.abs(lm.place(lm.Template().xyz, tx, ty, ta) - atoms_true)))
    report(dev < 1e-6, f"{name}: the template placed at the true placement matches the truth file's atoms to {dev:.1e} A (convention; accept 1e-6)")
    maps = lm.read_current(h5, (0.0, 0.2, 0.4))
    t0 = time.time()
    matched = lm.locate(maps, kappa=cur["kappa_per_a"], gap=spec["apex_gap0_a"], weights=cur["weights"])
    d, a = miss(matched, tx, ty, ta)
    report(d < 0.05 and a < 0.5, f"{name}, matched template: {describe(matched, tx, ty, ta)}; residual {matched['residual_rms']:.1e}; "
           f"{matched['starts_at_best']}/{matched['starts_total']} starts at the best (accept 0.05 A, 0.5 deg) ({time.time() - t0:.0f} s)")
    for label, change in MISMATCHED.items():
        t0 = time.time()
        r = lm.locate(maps, **change)
        d, a = miss(r, tx, ty, ta)
        report(d < 0.2 and a < 2.0, f"{name}, mismatched template {label}: {describe(r, tx, ty, ta)}; moved {np.hypot(r['x'] - matched['x'], r['y'] - matched['y']):.4f} A "
               f"and {abs(lm._dangle(r['angle_deg'], matched['angle_deg'])):.3f} deg from the matched fit; residual {r['residual_rms']:.3f} "
               f"(accept 0.2 A, 2 deg) ({time.time() - t0:.0f} s)")
    r = lm.locate(maps)
    note(f"{name}, locate() defaults (free weights, kappa 1.1, gap 3.3): {describe(r, tx, ty, ta)}")
    r = lm.locate(maps, space="relative", **MISMATCHED["A (unit weights, kappa 0.8, gap 4.0)"])
    note(f"{name}, mismatched template A with the 'relative' residual (weights the dim edges, where the frame cuts the pattern): {describe(r, tx, ty, ta)}")
    s = r["symmetry"]
    note(f"{name}, template-free estimate (C4 centre, 4th-harmonic angle) at z = 0: x {s['x']:.4f} ({s['x'] - tx:+.4f}), y {s['y']:.4f} ({s['y'] - ty:+.4f}), "
         f"angle {s['angle_deg']:.3f} ({lm._dangle(s['angle_deg'], ta):+.3f}); C4 misfit {s['c4_misfit']:.1e}")
    # the twin's current is exactly D4h about its centre, which is why any D4h template finds it; break that a little
    rng = np.random.default_rng(1)
    ramp = 0.5e-3 + 2.0e-3 * (maps["x"][None, :] / maps["x"][-1]) * np.ones((len(maps["y"]), 1))
    noisy = dict(maps, current=maps["current"] + ramp[:, :, None] + rng.normal(0.0, 1.0, maps["current"].shape) * maps["noise"][None, None, :])
    r = lm.locate(noisy, **MISMATCHED["A (unit weights, kappa 0.8, gap 4.0)"])
    note(f"{name} + the real file's current noise ({maps['noise'][0] * 1e3:.2f} pA) + a background ramp 0.5-2.5 pA along x, mismatched template A: {describe(r, tx, ty, ta)}")
    for height in (0.0, 3.0):
        f = lm.symmetry_placement(df_plane(h5, height), maps["x"], maps["y"], start=(matched["x"], matched["y"]))
        note(f"{name}: frequency-shift footprint at {height:g} A (template-free): x {f['x']:.3f} ({f['x'] - tx:+.3f}), y {f['y']:.3f} ({f['y'] - ty:+.3f}), "
             f"mirror axis {f['angle_deg']:.2f} deg (true arm {ta:g}; +45 if the diagonals dominate), C4 misfit {f['c4_misfit']:.3f}")

print(f"\n2. Real file: placement from the current, its spread, and cross-checks")
t0 = time.time()
sp = lm.placement_spread(lm.REAL_DATA_PATH)
r = sp["base"]
note(f"placement (defaults: planes {r['heights']}, kappa 1.1, gap 3.3, free weights, linear): x {r['x']:.3f}, y {r['y']:.3f} A, angle {r['angle_deg']:.2f} deg; "
     f"residual {r['residual_rms']:.4f} of the plane maximum; {r['starts_at_best']}/{r['starts_total']} starts at the best; formal 1-sigma "
     f"{r['x_err_formal']:.4f} A, {r['angle_err_formal']:.3f} deg (a lower bound)")
for t in sp["table"]:
    note(f"  {t['group']:8s} {t['name']:32s} x {t['x']:.3f} ({t['dx']:+.3f}), y {t['y']:.3f} ({t['dy']:+.3f}), angle {t['angle_deg']:.2f} ({t['dangle']:+.2f}), "
         f"residual {t['residual_rms']:.4f}, starts {t['starts']}")
g = sp["groups_all"]
for key in ("template", "planes", "all"):
    note(f"full range over {key} variants: x {g[key]['x']:.3f} A, y {g[key]['y']:.3f} A, angle {g[key]['angle_deg']:.2f} deg")
note(f"real placement: x {r['x']:.2f} +- {g['template']['x'] / 2:.2f} (template) +- {g['planes']['x'] / 2:.2f} (planes 0-1 A), "
     f"y {r['y']:.2f} +- {g['template']['y'] / 2:.2f} +- {g['planes']['y'] / 2:.2f} A, angle {r['angle_deg']:.2f} +- {g['template']['angle_deg'] / 2:.2f} "
     f"+- {g['planes']['angle_deg'] / 2:.2f} deg (half-ranges) ({time.time() - t0:.0f} s)")
note("arms at z = 0 (deviation from angle + 90 k, radius): " + ", ".join(f"{d_:+.2f} deg / {rad:.2f} A" for d_, rad in r["arms"]))
bg = lm.read_current(lm.REAL_DATA_PATH, (0.0,))["current"][:, :, 0] * 1e3
corners = [bg[s].mean() for s in (np.s_[:15, :15], np.s_[:15, -15:], np.s_[-15:, :15], np.s_[-15:, -15:])]
note(f"real gold background at z = 0 (15 x 15 corner squares): {min(corners):.3f} to {max(corners):.3f} pA, against the 2 pA ramp of the twin stress test above")
rows = lm.per_plane(lm.REAL_DATA_PATH)
note("plane by plane, template fit (template-free in brackets): " + "; ".join(
    f"z {w['z']:.1f}: ({w['x']:.2f}, {w['y']:.2f}) {w['angle_deg']:.1f} [({w['sym_x']:.2f}, {w['sym_y']:.2f}) {w['sym_angle_deg']:.1f}]" for w in rows))
z0 = rows[0]
far = max(rows, key=lambda w: np.hypot(w["x"] - z0["x"], w["y"] - z0["y"]))
note(f"the pattern moves {np.hypot(far['x'] - z0['x'], far['y'] - z0['y']):.2f} A between z = 0 and z = {far['z']:.1f} A (peak {far['peak_na'] * 1e3:.1f} pA, "
     f"noise {far['noise_na'] * 1e3:.2f} pA); the angle stays within {np.ptp([w['angle_deg'] for w in rows]):.2f} deg")

with np.load(REFERENCE_PATH) as f:
    x, y, z = f["x"], f["y"], f["z"]
    meta = json.loads(str(f["meta"]))
    sub = f["substrate_df"]
    planes = {h: int(np.argmin(np.abs(z - h))) for h in (0.0, 0.5, 3.0, 5.0)}
    imgs = {f"df_raw at {z[i]:.2f} A" if h <= 1.0 else f"df (5x5 smoothed) minus substrate at {z[i]:.2f} A":
            (f["df_raw"][:, :, i].astype(float) if h <= 1.0 else f["df"][:, :, i].astype(float) - sub[i]) for h, i in planes.items()}
    imgs["molecule-specific energy at 0 A"] = f["energy"][:, :, 0].astype(float)
    mask = f["molecule_mask"]
for label, img in imgs.items():
    s = lm.symmetry_placement(img, x, y, start=(r["x"], r["y"]))
    note(f"frequency-shift footprint, {label}: centre ({s['x']:.3f}, {s['y']:.3f}), {np.hypot(s['x'] - r['x'], s['y'] - r['y']):.2f} A from the current's; "
         f"mirror axis {s['angle_deg']:.2f} deg ({lm._dangle(s['angle_deg'], r['angle_deg']):+.2f} from the current's arm, "
         f"{lm._dangle(s['angle_deg'] - 45.0, r['angle_deg']):+.2f} if it is the diagonal); C4 misfit {s['c4_misfit']:.3f}")
arms = lm.arm_positions(imgs[next(iter(imgs))], x, y, (r["x"], r["y"]), r["angle_deg"], annulus=(5.0, 8.5))
note("arms of df_raw at 0 A about the current's placement (deviation from angle + 90 k, radius): " + ", ".join(f"{d_:+.2f} deg / {rad:.2f} A" for d_, rad in arms))
X, Y = np.meshgrid(x, y)
note(f"reference.npz molecule_mask (energy at 0 A below -20 meV, {mask.mean():.0%} of the frame): centroid ({X[mask].mean():.3f}, {Y[mask].mean():.3f})")
note(f"existing estimates: the audit's maximum-current pixel at z = 0 (plan section 3) (9.9, 10.0), {np.hypot(9.9 - r['x'], 10.0 - r['y']):.2f} A from this "
     f"placement; reference.py's 'deepest_site' {meta['deepest_site']} is the energy minimum, not a centre; no earlier angle estimate exists (the twins' 12 and "
     f"17 deg were chosen, not measured)")


def pentacene_xyz(path):
    """Ideal planar pentacene C22H14 (C-C 1.40 A, C-H 1.09 A), long axis along x, centred at the origin, as an .xyz."""
    cc, ch = 1.40, 1.09
    w = cc * math.sqrt(3) / 2
    centres = [(-4 + 2 * k) * w for k in range(5)]
    carbons, hydrogens = set(), []
    for cx in centres:
        for sy in (1, -1):
            carbons.add((round(cx, 6), round(sy * cc, 6)))
            hydrogens.append((cx, sy * (cc + ch)))
            for sx in (1, -1):
                carbons.add((round(cx + sx * w, 6), round(sy * cc / 2, 6)))
    end = centres[-1] + w
    for sx in (1, -1):
        for sy in (1, -1):
            hydrogens.append((sx * (end + ch * math.cos(math.radians(30))), sy * (cc / 2 + ch * math.sin(math.radians(30)))))
    lines = [str(len(carbons) + len(hydrogens)), "pentacene C22H14, ideal planar acene geometry, long axis along x"]
    lines += [f"C {x:.6f} {y:.6f} 0.000000" for x, y in sorted(carbons)] + [f"H {x:.6f} {y:.6f} 0.000000" for x, y in hydrogens]
    Path(path).write_text("\n".join(lines) + "\n")


print("\n3. Symmetry: a two-fold molecule (pentacene) placed with locate(symmetry=2)")
t0 = time.time()
with tempfile.TemporaryDirectory() as tmp:
    xyz_path = Path(tmp) / "pentacene.xyz"
    pentacene_xyz(xyz_path)
    xyz = lm.read_geometry(xyz_path)[1]
    tx, ty, heights = 11.94, 8.94, np.array([0.0, 0.2, 0.4])
    with h5py.File(lm.REAL_DATA_PATH, "r") as h:
        noise = np.interp(heights, h["Noise/Current/zMeasured"][...], h["Noise/Current/sigmaMeasured"][...])

    def atom_error(r, ta, period=180.0):
        """rms distance (A) between the true atoms and those placed at r, the angle taken modulo the molecule's own period."""
        a = ta + lm._dangle(r["angle_deg"], ta, period)
        return float(np.sqrt(np.mean(np.sum((lm.place(xyz, r["x"], r["y"], a) - lm.place(xyz, tx, ty, ta)) ** 2, axis=1))))

    for ta in (8.0, 53.0, 98.0, 143.0):
        spec = twin.TwinSpec(name="pentacene", nx=200, dx=0.12, ny=150, dy=0.12, molecule_x=tx, molecule_y=ty, molecule_angle_deg=ta,
                             geometry_path=str(xyz_path))
        model = twin.Model(spec)
        x, y, _ = spec.axes()
        X, Y = np.meshgrid(x, y)
        cur = model.current(X.ravel(), Y.ravel(), heights).reshape(len(y), len(x), len(heights))
        maps = dict(x=x, y=y, z=heights, current=cur, noise=noise, path="memory")
        t1 = time.time()
        r = lm.locate(maps, geometry=xyz_path, symmetry=2)
        d, a, e = max(abs(r["x"] - tx), abs(r["y"] - ty)), abs(lm._dangle(r["angle_deg"], ta, 180.0)), atom_error(r, ta)
        report(d < 0.05 and a < 0.5 and e < 0.05,
               f"pentacene at {ta:g} deg, free weights, symmetry 2: x {r['x']:.4f} ({r['x'] - tx:+.4f}), y {r['y']:.4f} ({r['y'] - ty:+.4f}) A, angle "
               f"{r['angle_deg']:.3f} ({lm._dangle(r['angle_deg'], ta, 180.0):+.3f}) deg; atoms {e:.1e} A rms; {r['starts_at_best']}/{r['starts_total']} starts "
               f"at the best (accept 0.05 A, 0.5 deg, 0.05 A) ({time.time() - t1:.0f} s)")
        rng = np.random.default_rng(1)
        ramp = 0.5e-3 + 2.0e-3 * (x[None, :] / x[-1]) * np.ones((len(y), 1))
        noisy = dict(maps, current=cur + ramp[:, :, None] + rng.normal(0.0, 1.0, cur.shape) * noise[None, None, :])
        t1 = time.time()
        r = lm.locate(noisy, geometry=xyz_path, symmetry=2, **MISMATCHED["A (unit weights, kappa 0.8, gap 4.0)"])
        d, a, e = max(abs(r["x"] - tx), abs(r["y"] - ty)), abs(lm._dangle(r["angle_deg"], ta, 180.0)), atom_error(r, ta)
        report(d < 0.2 and a < 2.0 and e < 0.2,
               f"pentacene at {ta:g} deg + the real file's current noise ({noise[0] * 1e3:.2f} pA) + a 0.5-2.5 pA ramp along x, mismatched template A, "
               f"symmetry 2: x {r['x']:.4f} ({r['x'] - tx:+.4f}), y {r['y']:.4f} ({r['y'] - ty:+.4f}) A, angle {r['angle_deg']:.3f} "
               f"({lm._dangle(r['angle_deg'], ta, 180.0):+.3f}) deg; atoms {e:.3f} A rms (accept 0.2 A, 2 deg, 0.2 A) ({time.time() - t1:.0f} s)")
        if ta == 98.0:
            try:
                lm.locate(maps, geometry=xyz_path)
                refused = ""
            except ValueError as error:
                refused = str(error)
            report("symmetry=2" in refused and lm.symmetries(xyz_path) == [1, 2],
                   f"pentacene with the default symmetry 4 (the CoPc setting) is refused before any fit, naming the symmetry the geometry "
                   f"has: '{refused}'")
note(f"symmetry checks took {time.time() - t0:.0f} s")

print(f"\nRESULT: {'all checks passed' if all(results) else f'{results.count(False)} of {len(results)} checks FAILED'} ({time.time() - t_start:.0f} s)")
