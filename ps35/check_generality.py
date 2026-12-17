"""Checks of the options for systems other than CoPc (added 17 Dec): end to end on generated volumes.

Usage: python -I ps35/check_generality.py   (about 5 minutes; one child process at a time, the largest 1.5 GB)

Every volume is generated into a temporary folder outside data/ and removed at the end. The parent holds no
volume: each job runs in a child process of its own (2 math threads), which reports its lines, its time and its
peak memory. Benchmark runs go to a temporary cache; each case gives its reference's options in its 'reference'
entry (benchmark.WORLD_ONLY_KEYS), and the benchmark builds that reference into a temporary twin_refs folder.
Nothing is written under data/.

1. Volumes, made with twin.py's geometry option: pentacene (C22H14, two-fold) at 98 deg on a 200 x 150 frame of
   0.12 A pixels, heights to 25 A, another sensor (30,210 Hz, 1800 N/m, 60 pm) and 0.02 Hz pixel noise; a single
   gold adatom (160 x 160 pixels of 0.1 A; no element of CoPc); a layer of two pentacene rows on a 140 x 200 frame,
   whose ends cover all four corners, with bare substrate only in a strip between the rows; pentacene on a
   180 x 110 frame of pixels 0.10 A along x and 0.15 A along y. Each file passes TipVoxel's validation; its stored
   spec names its geometry and lists every element value used; the stored frequency shift is the sum of the
   truth's parts plus the pixel noise asked for; the anisotropic file records its x and y spacings.
2. References: a relative molecule mask (0.2 of the deepest closest-plane energy), kernel and corners in angstrom;
   on the adatom the default -20 meV mask is refused with a message saying what to do; on the layer the substrate
   region is the strip. Each against the generator's truth in the same convention. On the non-square frame the
   grid floors equal those of the same frame turned by 90 degrees. On the anisotropic frame the kernel, corner
   and noise squares have each axis's own number of pixels, and the smoothing and noise figure follow them;
   lengths in pixels round halves up.
3. Q self-calibration: normal on pentacene; on the adatom (almost no lateral contrast) flagged, then recovered by
   height steps (two seeds), or taken from a supplied ring-down Q with no further reading; on pentacene with a
   higher step limit, the step criterion alone sends it to the height steps.
4. Benchmark on pentacene (benchmark.run_one): fitted columns 2 A and the lateral model 1 A against the reference
   and the truth; step and wait on the same grid, and benchmark.gains; run keys and saved references per set of
   reference options; a reference put into the benchmark's store by hand is refused.
5. The adatom with the lateral model: the run's record carries the calibration's fallback, Q is within 5% of the
   true one, and the energy error stays below 3 meV.
6. The layer with the lateral model, the strip as substrate region: the extra columns lie inside the strip. The
   anisotropic frame with the lateral model; a reference above the truth's lattice refused before acquisition.
7. Placement: pentacene at 98 deg from the file's current with locate(symmetry=2); the default 4 refused, naming 2;
   placement_spread's fixed-weight variants on the adatom (Au, not among CoPc's elements).
8. A file in TipVoxel's documented format without 'spring_constant': refused by name without the stiffness, and
   opened with it by Instrument, pes.Sensor, noise.NoiseModel and Reference.build. Other missing contents and
   option values refused with messages that name them.
9. The environment (env.py) on the anisotropic volume with two references, corner squares and a strip: each
   world's truth is referred to its own reference's region in one process, as the benchmark's is per case; an
   episode's record uses it; a reference above the truth's lattice is refused when the world is made.
10. Substrate regions without a volume: a speckled region shares 36 extra columns, thin and tiny parts get no
   repeated positions, the corner squares keep theirs, curves are weighted by their parts' numbers of curves, and a
   fallback record is plain JSON.
11. Every child under 2.0 GB; no file under data/ changed.

Every volume comes from the same twin generator and TipVoxel dynamics as the CoPc twins, so this shows the code
working on other frames, sensors, molecules and substrate regions, not the physics of other materials.
Lines marked "note" report numbers; they are not pass or fail.
"""
import json
import math
import os
import resource
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT / "data"
MAX_RSS = 2.0e9
PENTACENE_AT = (11.94, 8.94, 98.0)          # x, y (A) and angle (deg) of the pentacene twin
ROW_GAP = 20.0                              # A between the layer's two rows
STRIP = (0.0, 16.8, 11.4, 12.6)             # the layer's bare strip: x_lo, x_hi, y_lo, y_hi (A)
ANISO_STRIP = (0.0, 17.9, 15.0, 16.35)      # a strip along the anisotropic frame's top edge, as a second substrate region
OPTIONS = dict(pentacene=dict(molecule_fraction=0.2, kernel_a=0.5, corner_a=1.0), adatom=dict(molecule_fraction=0.2, kernel_a=0.5, corner_a=1.0),
               layer=dict(molecule_fraction=0.2, kernel_a=0.5, substrate_mask=[list(STRIP)]),
               aniso=dict(molecule_fraction=0.2, kernel_a=0.5, corner_a=1.0))   # each case's 'reference' entry (Reference.build options)
SENSOR = dict(f0_hz=30210.0, stiffness_n_per_m=1800.0, amplitude_pm=60.0)   # the organizers' 2024 Ag(111) sensor
TRUE_Q = 3000.0                             # the simulator's default quality factor, which every volume here uses
FC2 = ("FittedColumns", dict(pitch=2.0, duration=0.5, top_share=0.0))
FC2_LONG = ("FittedColumns", dict(pitch=2.0, duration=1.0, top_share=0.0))
SW2 = [("StepAndWait", dict(pitch=2.0, read_s=r, wait_s=0.05, top_share=0.0)) for r in (0.01, 0.03)]
MC1 = ("ModelledColumns", dict(pitch=1.0, duration=0.25, top_share=0.25))   # the lateral model's headline setting
JOBS = ["gen_pentacene", "gen_adatom", "gen_layer", "gen_aniso", "ref_pentacene", "ref_adatom", "ref_layer", "ref_aniso", "calibration",
        "bench_pentacene", "bench_adatom", "bench_layer", "bench_aniso", "placement", "format", "env", "regions"]
TITLES = {"gen_pentacene": "1. Volumes: pentacene", "gen_adatom": "1. Volumes: gold adatom", "gen_layer": "1. Volumes: layer of two pentacene rows",
          "gen_aniso": "1. Volumes: pentacene on anisotropic pixels",
          "ref_pentacene": "2. References: pentacene", "ref_adatom": "2. References: gold adatom", "ref_layer": "2. References: the layer",
          "ref_aniso": "2. References: anisotropic pixels",
          "calibration": "3. Q self-calibration", "bench_pentacene": "4. Benchmark on pentacene",
          "bench_adatom": "5. The adatom with the lateral model", "bench_layer": "6. The layer with the strip as substrate region",
          "bench_aniso": "6. Anisotropic pixels with the lateral model", "placement": "7. Placement", "format": "8. File contents and option values",
          "env": "9. The environment with two references of one volume", "regions": "10. Substrate regions and records, without a volume"}

# --- reporting (child side) ----------------------------------------------------------------------
LINES = []


def report(ident, good, text):
    LINES.append(["ok" if good else "FAIL", ident, text])


def note(ident, text):
    LINES.append(["note", ident, text])


def rss_bytes():
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return value if sys.platform == "darwin" else value * 1024


def short(text, folder):
    """A message with the temporary folder left out of its paths (the logs carry no absolute path)."""
    return str(text).replace(str(folder) + "/", "").replace(str(Path(folder).resolve()) + "/", "")


def rms(v):
    import numpy as np
    return float(np.sqrt(np.mean(np.square(v))))


# --- the systems -----------------------------------------------------------------------------------
def pentacene_atoms():
    """Ideal planar pentacene C22H14 (C-C 1.40 A, C-H 1.09 A), long axis along x, centred at the origin."""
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
    return [("C", x, y) for x, y in sorted(carbons)] + [("H", x, y) for x, y in hydrogens]


def write_geometries(folder):
    """pentacene.xyz, adatom.xyz (one Au atom) and layer.xyz (two pentacene rows ROW_GAP apart), rotation centre at the origin."""
    def write(name, atoms, comment):
        lines = [str(len(atoms)), comment] + [f"{e} {x:.6f} {y:.6f} 0.000000" for e, x, y in atoms]
        (folder / f"{name}.xyz").write_text("\n".join(lines) + "\n")

    one = pentacene_atoms()
    write("pentacene", one, "pentacene C22H14, ideal planar acene geometry, long axis along x")
    write("adatom", [("Au", 0.0, 0.0)], "single Au adatom")
    write("layer", one + [(e, x, y + ROW_GAP) for e, x, y in one], f"two pentacene rows {ROW_GAP:g} A apart")


def specs(folder):
    import twin
    body = twin.TipBodySpec(kind="sphere", strength_mev_a3=1.4e4, gap0_a=6.0, radius_a=6.0)
    weak = dict(hamaker_radius_mev_a=6.0e4, wall_epsilon_mev=45.0, wall_sigma_a=3.0, wall_gap0_a=6.3, slope_x=0.0010, slope_y=0.0015)
    x, y, angle = PENTACENE_AT
    return dict(
        pentacene=twin.TwinSpec(name="pentacene", seed=7, nx=200, dx=0.12, ny=150, dy=0.12, nz=2501, dz=0.01, molecule_x=x, molecule_y=y,
                                molecule_angle_deg=angle, substrate=twin.SubstrateSpec(tilt_x=x, tilt_y=y, **weak), tip_body=body,
                                pixel_noise=True, pixel_noise_hz=0.02, geometry_path=str(folder / "pentacene.xyz"), **SENSOR),
        adatom=twin.TwinSpec(name="adatom", seed=3, nx=160, dx=0.1, ny=160, dy=0.1, nz=1501, dz=0.02, molecule_x=7.95, molecule_y=7.95,
                             substrate=twin.SubstrateSpec(tilt_x=7.95, tilt_y=7.95), tip_body=body, geometry_path=str(folder / "adatom.xyz")),
        layer=twin.TwinSpec(name="layer", seed=11, nx=140, dx=0.12, ny=200, dy=0.12, nz=1001, dz=0.02, molecule_x=8.34, molecule_y=2.0,
                            substrate=twin.SubstrateSpec(tilt_x=8.34, tilt_y=11.94, **weak), tip_body=body, pixel_noise=True,
                            pixel_noise_hz=0.02, geometry_path=str(folder / "layer.xyz"), **SENSOR),
        aniso=twin.TwinSpec(name="aniso", seed=5, nx=180, dx=0.10, ny=110, dy=0.15, nz=1001, dz=0.02, molecule_x=8.95, molecule_y=8.2,
                            molecule_angle_deg=98.0, substrate=twin.SubstrateSpec(tilt_x=8.95, tilt_y=8.2, **weak), tip_body=body,
                            pixel_noise=True, pixel_noise_hz=0.02, geometry_path=str(folder / "pentacene.xyz")))


def truth_like(ref, h5):
    """The generator's molecule-specific energy in the reference's convention (zero at 10 A, its own substrate region's mean subtracted)."""
    import numpy as np
    import twin
    truth = twin.load_truth(h5)
    if truth.energy("total").shape != ref.energy.shape or not np.allclose(truth.z, ref.z):
        raise ValueError("the truth and the reference are not on the same lattice")
    return truth, truth.molecule_energy(substrate_mask=ref.corner_mask)


# --- 1. volumes ---------------------------------------------------------------------------------------
def generate(name, folder):
    import h5py
    import numpy as np
    import twin
    from fast_reader import FastSimulator  # noqa: F401  (puts TipVoxel on the path)
    from reference import sample_heights
    from TipVoxel_1_1 import _open_validate
    spec = specs(folder)[name]
    first = dict(pentacene=1, adatom=3, layer=5, aniso=7)[name]   # this volume's two check numbers in part 1
    h5, _, seconds = twin.generate(spec, folder, verbose=False)
    with h5py.File(h5, "r") as h:
        attrs = dict(h.attrs)
    stored = twin.TwinSpec.from_json(attrs["twin_spec"])
    handle, axes = _open_validate(Path(h5))
    handle.close()
    truth = twin.load_truth(h5)
    elements = [str(e) for e in truth["atoms_element"]]
    formula = "".join(f"{e}{elements.count(e)}" for e in dict.fromkeys(elements))
    filled = {e: (stored.apex.params.get(e), stored.tip_body.element_weights.get(e), stored.current.weights.get(e)) for e in dict.fromkeys(elements)}
    complete = all(None not in v for v in filled.values())
    expected = dict(pentacene=("C22H14", "synthetic pentacene twin"), adatom=("Au1", "synthetic adatom twin"), layer=("C44H28", "synthetic layer twin"),
                    aniso=("C22H14", "synthetic pentacene twin"))[name]
    extra = ""
    if name == "aniso":
        spacing = (attrs.get("x_pixel_spacing"), attrs.get("y_pixel_spacing"), "xy_pixel_spacing" in attrs)
        complete &= spacing == (0.1, 0.15, False)
        extra = f"; it records x_pixel_spacing {spacing[0]} and y_pixel_spacing {spacing[1]} A, and no xy_pixel_spacing"
    if name == "adatom":
        complete &= (filled["Au"][0] == list(twin.UFF_TABLE["Au"]) and filled["Au"][1] == 1.0 and filled["Au"][2] == twin.CURRENT_WEIGHTS_TABLE["Au"])
        extra = f"; Au filled in from twin.py's tables: UFF {filled['Au'][0]}, body weight {filled['Au'][1]:g}, current weight {filled['Au'][2]:g}"
    complete = bool(complete)
    report(f"1.{first}", stored.geometry_file == Path(spec.geometry_path) and attrs["system"] == expected[1] and formula == expected[0] and complete
           and stored.replace(apex=spec.apex, tip_body=spec.tip_body, current=spec.current) == spec,
           f"{h5.name}: {len(axes['x'])} x {len(axes['y'])} pixels of {spec.dx:g}" + ("" if spec.dx == spec.dy else f" x {spec.dy:g}")
           + f" A, z to {axes['z'][-1]:g} A ({h5.stat().st_size / 1e6:.0f} MB, {seconds:.0f} s); passes TipVoxel's validation; system {attrs['system']!r}; atoms {formula}; the stored spec names the geometry "
           f"and holds every element value used{extra}")
    worst, noise_sq, n = 0.0, 0.0, 0
    with h5py.File(h5, "r") as h:
        z, d = h["z"][...], h["FrequencyShift"]
        for r in range(0, d.shape[0], 25):
            stored_df = sample_heights(d[r:r + 25].astype(float), z, truth.z)
            parts = sum(truth[f"df_{p}"][r:r + 25].astype(float) for p in twin.PARTS)
            gap = stored_df - parts
            worst = max(worst, float(np.max(np.abs(gap))))
            noise_sq, n = noise_sq + float(np.sum(gap[:, :, 0] ** 2)), n + gap[:, :, 0].size
    level = math.sqrt(noise_sq / n)
    if spec.pixel_noise:
        report(f"1.{first + 1}", abs(level / spec.pixel_noise_hz - 1.0) < 0.05,
               f"stored frequency shift minus the truth's four parts at the closest plane: {level:.4f} Hz rms, the pixel noise asked for "
               f"({spec.pixel_noise_hz:g} Hz; accept 5%)")
    else:
        report(f"1.{first + 1}", worst < 5e-3, f"stored frequency shift equals the truth's four parts summed at every pixel and lattice height: worst {worst:.1e} Hz "
               f"(accept 5e-3, as check_twin part 4)")


# --- 2. references ----------------------------------------------------------------------------------
def turned(ref):
    """The same reference with x and y swapped (a frame turned by 90 degrees and mirrored)."""
    import copy
    import numpy as np
    out = copy.copy(ref)
    for name in ("df_raw", "df", "energy", "molecule_mask", "corner_mask"):
        setattr(out, name, np.swapaxes(getattr(ref, name), 0, 1).copy())
    out.x, out.y = ref.y, ref.x
    out.meta = dict(ref.meta, deepest_site=ref.meta["deepest_site"][::-1])
    out._force = None
    return out


def references(name, folder):
    import benchmark as bm
    import numpy as np
    import twin
    from reference import Reference, corner_mask
    h5 = folder / f"{name}.h5"
    built = dict(pentacene="2.1", adatom="2.4", layer="2.5", aniso="2.8")[name]   # the check number of this system's reference
    bm.TWIN_REF_DIR = folder / "twin_refs"        # the benchmark's own build, which its runs (4-6, 10) load
    if name == "adatom":
        try:
            Reference.build(h5)
            refused = ""
        except ValueError as error:
            refused = str(error)
        report("2.3", "molecule mask" in refused and "molecule_fraction" in refused,
               f"the default -20 meV molecule mask is refused at build with a message saying what to do: '{refused}'")
    t0 = time.time()
    ref = bm.twin_reference(str(h5), OPTIONS[name])   # Reference.build with the case's options, saved and loaded back
    built_s = time.time() - t0
    truth, true_energy = truth_like(ref, h5)
    mol = ref.molecule_mask
    own = rms((ref.energy - true_energy)[mol][:, 0])
    s = ref.settings
    report(built, own < 2.0 and mol.any() and ref.corner_mask.any(),
           f"{name}: Reference.build with {s['molecule']}, kernel {s['kernel']} px ({s['kernel_a']:g} A), substrate "
           + (f"the strip y {STRIP[2]:g}-{STRIP[3]:g} A ({s['substrate_pixels']} pixels)" if name == "layer" else f"corner squares of {s['corner']} px ({s['corner_a']:g} A)")
           + f", saved by the benchmark as twin_refs/{bm.twin_reference_path(str(h5), OPTIONS[name]).name}"
           + f": molecule mask {int(mol.sum())} pixels ({mol.mean():.0%}), deepest {ref.energy[:, :, 0].min():.2f} meV; against the generator's truth "
           f"{own:.3f} meV rms over the molecule at the closest plane (accept 2, as check_twin part 7) ({built_s:.0f} s)")
    if name == "pentacene":
        floors = {p: (bm.grid_floor(p, ref), bm.grid_floor(p, turned(ref))) for p in (2.0, 1.0)}
        worst = max(abs(a[k] / b[k] - 1.0) for a, b in floors.values() for k in a)
        report("2.2", ref.energy.shape[:2] == (150, 200) and worst < 1e-9,
               f"grid floors on the 200 x 150 frame (an IndexError before 17 Dec) equal those of the frame turned by 90 degrees to {worst:.0e}: "
               + "; ".join(f"{p:g} A {a['frequency shift']:.4f} Hz, {a['energy']:.2f} meV" for p, (a, _) in floors.items()))
        (folder / "floors.json").write_text(json.dumps({f"{p:g}": a for p, (a, _) in floors.items()}))
    if name == "layer":
        corners = Reference.build(h5, molecule_fraction=0.2, kernel_a=0.5, corner_a=1.0)
        shift = Reference.build(h5, **OPTIONS["layer"]).energy - corners.energy   # both unrounded (the saved copy is float32)
        common = float(np.max(np.abs(shift - shift[:1, :1, :])))
        molecular = truth.rezeroed("molecule")[0][:, :, 0]
        on_corners, on_strip = float(np.mean(molecular[corners.corner_mask])), float(np.mean(molecular[ref.corner_mask]))
        report("2.6", common < 1e-6 and on_corners < 2.0 * on_strip < 0.0,
               f"the corner squares lie on the rows' ends: the generator's molecule parts average {on_corners:.1f} meV there at the closest plane, against "
               f"{on_strip:.1f} over the strip; referring to the strip instead moves the molecule-specific energy by one curve common to every "
               f"position (to {common:.0e} meV), {float(shift[0, 0, 0]):+.1f} meV at the closest plane")
        copc = twin.Model(twin.preset("sphere"))
        cx, cy, _ = copc.spec.axes()
        xx, yy = np.meshgrid(cx, cy)
        square = corner_mask(xx.shape)
        parts = copc.parts(xx[square], yy[square], np.array([0.0, twin.LATTICE_TOP]))
        copc_corners = float(np.mean(sum(parts[p][0][:, 0] - parts[p][0][:, 1] - parts[p][1][:, 1] * twin.LATTICE_TOP / twin.MEV_A_TO_PN
                                         for p in twin.MOLECULE_PARTS)))
        note("2.7", f"the strip is not free of the molecules either: the sphere tip body's r^-6 attraction reaches it from both rows "
             f"(the CoPc sphere twin's corner squares carry {copc_corners:.1f} meV, the same way)")
        del corners
    if name == "aniso":
        pixels_per_axis(h5)
    ref.save(folder / f"{name}_ref.npz")
    (folder / f"{name}_own.json").write_text(json.dumps(own))


def pixels_per_axis(h5):
    """2.9-2.10: on 0.15 x 0.10 A pixels the kernel, corner and noise squares are counted along each axis, and the reference's
    smoothing, corner mask and noise figure follow them (recomputed here from the stored volume)."""
    import numpy as np
    from scipy.ndimage import uniform_filter
    from reference import Reference, corner_mask, load_volume, sample_heights, to_pixels
    ref = Reference.build(h5, **OPTIONS["aniso"])     # float64, unlike the saved copy
    x, y, z_file, volume, _ = load_volume(h5)
    raw = sample_heights(volume, z_file, ref.z).astype(float)
    del volume
    smoothed = uniform_filter(raw, size=(3, 5, 1), mode="nearest")
    df = np.where(ref.z > 1.0, smoothed, raw)
    noise_squares = corner_mask(raw.shape[:2], (10, 15))
    noise = np.sqrt(np.mean((raw - smoothed)[noise_squares] ** 2, axis=0))
    square = np.sqrt(np.mean((raw - smoothed)[corner_mask(raw.shape[:2], 15)] ** 2, axis=0))
    good = (ref.meta["kernel"] == [3, 5] and ref.meta["corner"] == [7, 10] and np.array_equal(ref.corner_mask, corner_mask(raw.shape[:2], (7, 10)))
            and np.array_equal(ref.df_raw, raw) and np.array_equal(ref.df, df) and np.array_equal(ref.pixel_noise_hz, noise)
            and not np.allclose(noise, square, rtol=1e-6, atol=0.0))
    report("2.9", good,
           f"pixels of {float(np.diff(y[:2])[0]):g} A along y and {float(np.diff(x[:2])[0]):g} A along x: kernel 0.5 A is {ref.meta['kernel']} px "
           f"[y, x], corners 1.0 A {ref.meta['corner']} px, noise squares 1.5 A [10, 15] px; the reference's smoothed volume, corner mask and noise "
           f"figure equal those recomputed with these counts ({noise[0]:.4f} Hz at 0 A; 15 x 15 px squares would give {square[0]:.4f})")
    cases = [(0.5, 0.25, True, 3), (1.5, 0.12, False, 13), (0.5, 0.1, True, 5), (1.0, 0.1, False, 10), (1.0, 0.15, False, 7)]
    got = [to_pixels(a, p, odd=o) for a, p, o, _ in cases]
    report("2.10", got == [n for *_, n in cases],
           "reference.to_pixels rounds halves up: " + ", ".join(f"{a:g} A in {p:g} A pixels{' (odd)' if o else ''} = {g}" for (a, p, o, _), g in zip(cases, got)))


# --- 3. calibration -----------------------------------------------------------------------------------
def calibration(folder):
    import inspect
    from instrument import Instrument
    limits = inspect.signature(Instrument.calibrate).parameters
    max_rel, min_step = limits["max_rel_se"].default, limits["min_step_hz"].default
    with Instrument(str(folder / "pentacene.h5"), seed=1) as inst:
        inst.start(0.5, 0.5)
        cal = inst.calibrate()
        rel, step = inst._damping_test
        normal_calls, q_true = inst.n_calls, inst._world_sim.get_settings().quality_factor   # true Q: scoring side
    report("3.1", cal.damping_fallback is None and abs(cal.quality_factor / q_true - 1.0) < 0.02 and rel <= max_rel and step >= min_step,
           f"pentacene: the lateral steps pass the reliability test (relative error of the damping {rel:.3f}, limit {max_rel:g}; fitted step "
           f"{step:.2f} Hz, limit {min_step:g}); no fallback; Q {cal.quality_factor:.0f} against a true {q_true:.0f} (accept 2%); {normal_calls} calls")
    for seed in (1, 2):
        with Instrument(str(folder / "adatom.h5"), seed=seed) as inst:
            inst.start(0.5, 0.5)
            cal = inst.calibrate()
            q_true = inst._world_sim.get_settings().quality_factor
        fb = cal.damping_fallback
        good = fb is not None and fb.source == "height steps" and fb.reliable and abs(cal.quality_factor / q_true - 1.0) < 0.05
        report(f"3.{seed + 1}", good,
               f"adatom, seed {seed}: " + ("not flagged" if fb is None else
                                           f"flagged (lateral steps: Q {fb.lateral_q:.0f}, relative error {fb.lateral_rel_se:.2f}, fitted step "
                                           f"{fb.step_contrast_hz:.3f} Hz); Q from {fb.source}: {cal.quality_factor:.0f} against a true {q_true:.0f} "
                                           f"(accept 5%; relative error {fb.height_rel_se:.3f}), {fb.time_s:.1f} s more"))
    with Instrument(str(folder / "adatom.h5"), seed=1, ring_down_q=TRUE_Q) as inst:
        inst.start(0.5, 0.5)
        cal = inst.calibrate()
        calls = inst.n_calls
    fb = cal.damping_fallback
    report("3.4", fb is not None and fb.source == "ring-down" and abs(cal.quality_factor - TRUE_Q) < 1e-6 and calls == normal_calls,
           f"adatom with ring_down_q={TRUE_Q:g}: flagged and that Q used ({cal.quality_factor:.1f}), with no further reading "
           f"({calls} calls, as on pentacene)")
    with Instrument(str(folder / "pentacene.h5"), seed=1) as inst:
        inst.start(0.5, 0.5)
        cal = inst.calibrate(min_step_hz=5.0)
        rel, step = inst._damping_test
    fb = cal.damping_fallback
    report("3.5", rel <= max_rel and step < 5.0 and fb is not None and "fitted step" in fb.reason and fb.source == "height steps"
           and fb.reliable and abs(cal.quality_factor / TRUE_Q - 1.0) < 0.05,
           f"pentacene with min_step_hz=5: the relative error passes ({rel:.3f}) and the fitted step ({step:.2f} Hz) alone fails, so Q comes from "
           f"{fb.source if fb else None}: {cal.quality_factor:.0f} (accept 5%; relative error {fb.height_rel_se if fb else float('nan'):.3f}, "
           f"the fit's own doubled)")


# --- 4-6. benchmark -----------------------------------------------------------------------------------
def install(name, folder, **extra):
    """The generated volume as a benchmark case whose 'reference' entry gives its reference's options (built in part 2 into the
    temporary twin_refs folder); returns (benchmark, case)."""
    import benchmark as bm
    bm.TWIN_REF_DIR = folder / "twin_refs"        # also a guard: no twin reference can be written under data/
    case = f"generality check: {name}"
    bm.CASES[case] = dict(data_path=str(folder / f"{name}.h5"), reference=dict(OPTIONS[name], **extra))
    return bm, case


def describe(r):
    return (f"{r['time_s']:.1f} s ({r['compute_s']:.0f} s of computing), Q {r['calibrated_q']:.0f}, {r['df']['rms_hz']:.4f} Hz, "
            f"{r['energy']['rms_closest_plane_mev']:.2f} meV ({r['truth']['rms_closest_plane_mev']:.2f} against the truth)")


def copc_energy(bm, spec, seeds):
    """The CoPc runs of the same setting in the benchmark's cache (simulator default; read only), for comparison."""
    found = []
    for seed in seeds:
        path = bm.CACHE_DIR / f"{bm.run_key('simulator default', spec, seed)}.json"
        if path.exists():
            found.append(f"{json.loads(path.read_text())['energy']['rms_closest_plane_mev']:.2f}")
    return (" / ".join(found) + f" meV at seed{'s' if len(seeds) > 1 else ''} {', '.join(map(str, seeds))}") if found else "not cached"


def bench_pentacene(folder):
    bm, case = install("pentacene", folder)
    cache = folder / "cache"
    specs_run = [FC2, FC2_LONG] + SW2 + [MC1]
    records = [bm.run_one(case, spec, seed=1, cache_dir=cache) for spec in specs_run]
    fitted, model = records[0], records[-1]
    plain = all("damping_fallback" not in r and abs(r["calibrated_q"] / TRUE_Q - 1.0) < 0.02 for r in records)
    report("4.1", fitted["energy"]["rms_closest_plane_mev"] < 8.0 and fitted["truth"]["rms_closest_plane_mev"] < 8.0 and plain,
           f"fitted columns 2 A, 0.5 s: {describe(fitted)} (accept 8 meV; CoPc, cached: {copc_energy(bm, FC2, (1,))}); no record carries a "
           f"damping fallback")
    report("4.2", model["energy"]["rms_closest_plane_mev"] < 3.0 and model["truth"]["rms_closest_plane_mev"] < 3.0
           and model["df"]["rms_hz"] < 0.06 and model["energy"]["rms_closest_plane_mev"] < fitted["energy"]["rms_closest_plane_mev"],
           f"the lateral model 1 A, 0.25 s: {describe(model)}; energy error bars cover {model['energy'].get('coverage_95', float('nan')):.0%} "
           f"(accept 3 meV and 0.06 Hz; CoPc, cached: {copc_energy(bm, MC1, (1, 2, 3))})")
    own = json.loads((folder / "pentacene_own.json").read_text())
    report("4.3", abs(model["truth"]["reference_vs_truth_mev"] - own) < 1e-3,
           f"the records' truth is referred to the reference's own corner squares ({bm.reference_for(case).meta['corner']} px, not the "
           f"twins' 10): reference against truth "
           f"{model['truth']['reference_vs_truth_mev']:.4f} meV, as in 2.1 ({own:.4f})")
    floors = json.loads((folder / "floors.json").read_text())
    at_floor = [r["df"]["rms_hz"] / floors["2"]["frequency shift"] for r in records if r["pitch"] == 2.0]
    energy = bm.gains(records, case, "energy")
    shift = bm.gains(records, case, "frequency shift")
    report("4.4", bool(energy) and all(g["gain"] > 1.0 for g in energy),
           "benchmark.gains on the 200 x 150 frame, equal energy error on the 2 A grid: fitted columns faster than step and wait by "
           + ", ".join(f"{g['gain']:.2f}x at {g['error']:.2f} meV" for g in energy))
    listed = ", ".join(f"{g['gain']:.2f}x" for g in shift) or "none"
    note("4.5", f"frequency shift: gains {listed}; the 2 A runs are {min(at_floor):.2f}-{max(at_floor):.2f} times the grid's floor "
         f"({floors['2']['frequency shift']:.4f} Hz), so these rest on small differences")
    from reference import Reference
    h5 = bm.CASES[case]["data_path"]
    bm.CASES["generality check: plain"] = dict(data_path=h5)
    bm.CASES["generality check: strip"] = dict(data_path=h5, reference=dict(molecule_fraction=0.2, kernel_a=0.5, substrate_mask=[[0.0, 23.88, 0.0, 1.0]]))
    keys = {c: bm.run_key(c, FC2, 1) for c in (case, "generality check: plain", "generality check: strip")}
    paths = {c: bm.twin_reference_path(h5, bm.reference_options(c)).name for c in keys}
    report("4.6", len(set(keys.values())) == 3 and len(set(paths.values())) == 3 and bm.instrument_settings(case) == dict(data_path=h5),
           "the 'reference' entry is in every run key and names the saved reference, and is not passed to the Instrument: the same volume "
           f"and policy give {len(set(keys.values()))} different run keys with its options, without any and with a strip; references "
           + ", ".join(paths.values()))
    hand = "generality check: by hand"
    bm.CASES[hand] = dict(data_path=h5)
    bm._TWIN_REFERENCES[h5] = Reference.load(folder / "pentacene_ref.npz")
    try:
        bm.run_one(hand, FC2, seed=1, cache_dir=folder / "cache_hand")
        refused = ""
    except ValueError as error:
        refused = str(error)
    del bm._TWIN_REFERENCES[h5]
    report("4.7", "'reference' entry" in refused and not (folder / "cache_hand").exists(),
           f"a reference put into benchmark._TWIN_REFERENCES by hand is refused before anything runs: '{short(refused, folder)[:150]}...'")


def bench_adatom(folder):
    bm, case = install("adatom", folder)
    r = bm.run_one(case, MC1, seed=1, cache_dir=folder / "cache")
    fb = r.get("damping_fallback") or {}
    report("5.1", fb.get("source") == "height steps" and abs(r["calibrated_q"] / TRUE_Q - 1.0) < 0.05 and r["energy"]["rms_closest_plane_mev"] < 3.0,
           f"the lateral model 1 A on the adatom: the record carries the fallback (source {fb.get('source')!r}; the lateral steps gave Q "
           f"{fb.get('lateral_q', float('nan')):.0f}); {describe(r)} (accept Q within 5% and 3 meV)")


def bench_aniso(folder):
    import instrument
    bm, case = install("aniso", folder)
    r = bm.run_one(case, MC1, seed=1, cache_dir=folder / "cache")
    own = json.loads((folder / "aniso_own.json").read_text())
    report("6.3", r["energy"]["rms_closest_plane_mev"] < 3.0 and r["truth"]["rms_closest_plane_mev"] < 3.0 and r["df"]["rms_hz"] < 0.08
           and abs(r["truth"]["reference_vs_truth_mev"] - own) < 1e-9 and "damping_fallback" not in r,
           f"the lateral model 1 A on 0.10 x 0.15 A pixels: {describe(r)} (accept 3 meV and 0.08 Hz); reference against truth "
           f"{r['truth']['reference_vs_truth_mev']:.4f} meV, as in 2.8")
    made, init = [], instrument.Instrument.__init__

    def counting(self, *args, **kwargs):
        made.append(1)
        init(self, *args, **kwargs)

    instrument.Instrument.__init__ = counting
    try:
        high = f"{case}, z_top 12"
        bm.CASES[high] = dict(data_path=bm.CASES[case]["data_path"], reference=dict(OPTIONS["aniso"], z_top_molecule=12.0))
        try:
            bm.run_one(high, FC2, seed=1, cache_dir=folder / "cache")
            refused = ""
        except ValueError as error:
            refused = str(error)
    finally:
        instrument.Instrument.__init__ = init
    report("6.4", "z_top_molecule" in refused and not made,
           f"a reference whose lattice goes to 12 A (z_top_molecule=12) is refused before any instrument is built ({len(made)} built): "
           f"'{short(refused, folder)[:170]}...'")


def bench_layer(folder):
    import numpy as np
    from reference import Reference
    from strategies import Lattice, corner_points
    bm, case = install("layer", folder)
    r = bm.run_one(case, MC1, seed=1, cache_dir=folder / "cache")
    ref = Reference.load(folder / "layer_ref.npz")
    expected = corner_points(Lattice(ref.x, ref.y, ref.z, ref.corner_mask), 3)
    with np.load(folder / "cache" / f"{bm.run_key(case, MC1, 1)}.npz") as saved:
        extra = [tuple(p) for p in saved["measured_xy"][-len(saved["extra_curves"]):].tolist()] if len(saved["extra_curves"]) else []
    inside = all(STRIP[2] - 1e-9 <= y <= STRIP[3] + 1e-9 for _, y in extra)
    report("6.1", extra == expected and len(extra) == 9 and inside,
           f"the strip is the substrate region: {len(extra)} extra columns, all inside it (y {min(y for _, y in extra):.2f}-{max(y for _, y in extra):.2f} A, "
           f"x {min(x for x, _ in extra):.2f}-{max(x for x, _ in extra):.2f} A), where corner_points puts them")
    own = json.loads((folder / "layer_own.json").read_text())
    report("6.2", r["energy"]["rms_closest_plane_mev"] < 3.0 and r["truth"]["rms_closest_plane_mev"] < 3.0
           and abs(r["truth"]["reference_vs_truth_mev"] - own) < 1e-3,
           f"the lateral model 1 A on the layer: {describe(r)} (accept 3 meV); the truth is referred to the strip, as the reference is "
           f"(reference against truth {r['truth']['reference_vs_truth_mev']:.4f} meV, as in 2.5)")


# --- 7. placement -------------------------------------------------------------------------------------
def placement(folder):
    import numpy as np
    import locate_molecule as lm
    h5, xyz = folder / "pentacene.h5", folder / "pentacene.xyz"
    tx, ty, ta = PENTACENE_AT
    atoms = lm.read_geometry(xyz)[1]

    def atom_error(r, period):
        a = ta + lm._dangle(r["angle_deg"], ta, period)
        return float(np.sqrt(np.mean(np.sum((lm.place(atoms, r["x"], r["y"], a) - lm.place(atoms, tx, ty, ta)) ** 2, axis=1))))

    t0 = time.time()
    r = lm.locate(h5, geometry=xyz, symmetry=2)
    d, a, e = max(abs(r["x"] - tx), abs(r["y"] - ty)), lm._dangle(r["angle_deg"], ta, 180.0), atom_error(r, 180.0)
    report("7.1", d < 0.05 and abs(a) < 0.5 and e < 0.05,
           f"from the file's current, locate(symmetry=2): x {r['x']:.3f}, y {r['y']:.3f} A, angle {r['angle_deg']:.2f} deg modulo 180 "
           f"({a:+.3f} from 98); atoms {e:.3f} A rms off (accept 0.05 A, 0.5 deg, 0.05 A) ({time.time() - t0:.0f} s)")
    note("7.2", "the twin's current is the template's own model, so this shows the code takes another geometry, not placement accuracy on "
         "real data")
    try:
        lm.locate(h5, geometry=xyz)
        refused = ""
    except ValueError as error:
        refused = str(error)
    report("7.3", "symmetry=2" in refused and lm.symmetries(xyz) == [1, 2] and lm.symmetries() == [1, 2, 4],
           f"the default symmetry 4 is refused for pentacene before any fit (without the check 98 deg came out as 8, atoms 6.4 A off); CoPc's "
           f"geometry is 4-fold: '{refused}'")
    fixed = [v for v in lm.DEFAULT_VARIANTS if isinstance(v[2].get("weights"), dict)]
    t0 = time.time()
    out = lm.placement_spread(folder / "adatom.h5", variants=fixed, geometry=folder / "adatom.xyz")
    rows = out["table"]
    worst = max(max(abs(t["x"] - 7.95), abs(t["y"] - 7.95)) for t in rows + [dict(x=out["base"]["x"], y=out["base"]["y"])])
    report("7.4", len(rows) == len(fixed) and worst < 0.05,
           f"placement_spread on the gold adatom with the {len(fixed)} fixed-weight variants, which list only Co, N, C and H: Au is filled in "
           f"(twin's current weight {lm._complete_weights(fixed[0][2], ('Au',))['weights']['Au']:g}, else 1); every placement within "
           f"{worst:.3f} A of (7.95, 7.95) (accept 0.05) ({time.time() - t0:.0f} s)")


# --- 8. a file without the stiffness -----------------------------------------------------------------
def format_file(path, drop=("spring_constant",)):
    """A small file in TipVoxel's documented format (README "HDF5 data format", docs/Python_API.md) with no 'spring_constant'
    (or without whatever `drop` names: attributes, or 'Noise' for the noise group): a smooth substrate curve and one bump
    2 Hz deep at the closest plane."""
    import h5py
    import numpy as np
    x, y, z = np.arange(41) * 0.25, np.arange(33) * 0.25, np.arange(1201) * 0.01
    yy, xx, zz = np.meshgrid(y, x, z, indexing="ij")
    bump = np.exp(-((xx - 5.0) ** 2 + (yy - 4.0) ** 2) / 4.0)
    df = (-3.0 * np.exp(-zz / 2.5) - 2.0 * bump * np.exp(-zz / 0.8)).astype(np.float32)
    current = (0.1 * bump * np.exp(-2.2 * zz)).astype(np.float32)
    with h5py.File(path, "w") as h:
        for name, value in (("x", x), ("y", y), ("z", z), ("Current", current), ("FrequencyShift", df)):
            h[name] = value
        if "Noise" not in drop:
            for channel, sigma in (("Current", 1e-4), ("FrequencyShift", 0.03)):
                h[f"Noise/{channel}/zMeasured"] = np.array([0.0, 6.0, 12.0])
                h[f"Noise/{channel}/sigmaMeasured"] = np.full(3, sigma)
        attrs = dict(axis_order="y, x, z", data_description="Clean continuous Current and Frequency Shift (check_generality.py)",
                     resonance_frequency=25000.0, resonance_frequency_unit="Hz", oscillation_amplitude=50.0, oscillation_amplitude_unit="pm",
                     spring_constant=1800.0)
        h.attrs.update({k: v for k, v in attrs.items() if k not in drop})
    return float(df[16, 20, 0])


def format_check(folder):
    from instrument import Instrument
    from noise import NoiseModel
    from pes import Sensor
    from reference import Reference
    path = folder / "no_spring_constant.h5"
    stored = format_file(path)
    k = 1800.0
    refused = {}
    for name, call in (("Instrument", lambda: Instrument(str(path), seed=1).close()), ("Sensor.from_file", lambda: Sensor.from_file(path)),
                       ("NoiseModel.from_file", lambda: NoiseModel.from_file(path)), ("Reference.build", lambda: Reference.build(path, molecule_fraction=0.2))):
        try:
            call()
            refused[name] = ""
        except ValueError as error:
            refused[name] = str(error)
    report("8.1", all("'spring_constant'" in m and "stiffness_n_per_m" in m for m in refused.values()),
           f"without the stiffness, {', '.join(refused)} each refuse it with a message naming the attribute: "
           f"'{refused['Instrument'].replace(str(path), path.name)}'")
    with Instrument(str(path), seed=1, stiffness_n_per_m=k) as inst:
        inst.start(5.0, 4.0)
        cal = inst.calibrate()
        column = inst.column(5.0, 4.0, z_hi=10.0, duration=0.5)
        q_true = inst._world_sim.get_settings().quality_factor
        at0 = float(column.fit(0.0)[0])
    ref = Reference.build(path, molecule_fraction=0.2, stiffness_n_per_m=k)
    good = (Sensor.from_file(path, stiffness_n_per_m=k).stiffness_n_per_m == k and NoiseModel.from_file(path, stiffness_n_per_m=k).stiffness_n_per_m == k
            and cal.damping_fallback is None and abs(cal.quality_factor / q_true - 1.0) < 0.03 and abs(at0 - stored) < 0.15
            and ref.meta["stiffness_n_per_m"] == k and ref.molecule_mask.any())
    report("8.2", good,
           f"with stiffness_n_per_m={k:g}: Sensor and NoiseModel open it; the Instrument calibrates (Q {cal.quality_factor:.0f} against a true "
           f"{q_true:.0f}, no fallback) and a 0.5 s column over the bump gives {at0:.3f} Hz at the closest plane (stored {stored:.3f}; accept 0.15); "
           f"Reference.build gives a reference with that stiffness (deepest {ref.energy[:, :, 0].min():.1f} meV)")
    messages(folder, ref)


def messages(folder, ref):
    """8.3-8.6: other missing contents and option values, refused before anything is measured with messages that name them."""
    import numpy as np
    from instrument import Instrument
    from noise import NoiseModel
    from pes import Sensor
    from reference import Reference

    def refusal(call):
        try:
            call()
            return ""
        except ValueError as error:
            return str(error)

    no_noise = folder / "no_noise_group.h5"
    format_file(no_noise, drop=("Noise",))
    noisy = refusal(lambda: Instrument(str(no_noise), seed=1).close())
    quiet = refusal(lambda: Instrument(str(no_noise), seed=1, noise=False).close())
    report("8.3", "Noise/Current" in noisy and "noise=False" in noisy and quiet == "",
           f"a file without the Noise group: the Instrument refuses it with noise on, naming the datasets ('{short(noisy, folder)[:140]}...'), "
           "and opens it with noise=False")
    named = {}
    for attribute in ("resonance_frequency", "oscillation_amplitude"):
        path = folder / f"no_{attribute}.h5"
        format_file(path, drop=(attribute,))
        named[attribute] = [refusal(call) for call in (lambda: Sensor.from_file(path), lambda: NoiseModel.from_file(path),
                                                       lambda: Reference.build(path, molecule_fraction=0.2))]
    report("8.4", all(f"'{a}'" in m for a, ms in named.items() for m in ms),
           "a file without 'resonance_frequency' or 'oscillation_amplitude': Sensor.from_file, NoiseModel.from_file and Reference.build each "
           f"name the attribute: '{short(named['resonance_frequency'][0], folder)}'")
    path = folder / "no_spring_constant.h5"
    k = 1800.0
    as_int = ref.corner_mask.astype(int)
    with_int = Reference.build(path, molecule_fraction=0.2, stiffness_n_per_m=k, substrate_mask=as_int)
    with_bool = Reference.build(path, molecule_fraction=0.2, stiffness_n_per_m=k, substrate_mask=ref.corner_mask)
    wrong = refusal(lambda: Reference.build(path, molecule_fraction=0.2, stiffness_n_per_m=k, substrate_mask=np.ones((5, 5), dtype=int)))
    report("8.5", np.array_equal(with_int.corner_mask, with_bool.corner_mask) and np.array_equal(with_int.energy, with_bool.energy)
           and "mask of the frame's shape" in wrong,
           f"a substrate mask of 0 and 1 is taken as the boolean mask ({int(with_int.corner_mask.sum())} pixels, the same reference); "
           f"one of another shape is refused: '{short(wrong, folder)[:110]}...'")
    values = dict(molecule_fraction=refusal(lambda: Reference.build(path, molecule_fraction=1.0, stiffness_n_per_m=k)),
                  z_top_molecule=refusal(lambda: Reference.build(path, molecule_fraction=0.2, stiffness_n_per_m=k, z_top_molecule=50.0)),
                  ring_down_q=refusal(lambda: Instrument(str(path), seed=1, stiffness_n_per_m=k, ring_down_q="abc").close()))
    with Instrument(str(path), seed=1, stiffness_n_per_m=k) as inst:
        inst.start(5.0, 4.0)
        values["steps"] = refusal(lambda: inst.calibrate(steps=1))
        calls = inst.n_calls
    report("8.6", all(name in text for name, text in values.items()) and "(0, 1)" in values["molecule_fraction"] and calls == 0,
           "option values refused with their names: " + "; ".join(f"'{short(text, folder)[:90]}'" for text in values.values())
           + f" (no reading taken: {calls} calls)")


# --- 9. the environment -----------------------------------------------------------------------------------
def env_check(folder):
    import numpy as np
    import benchmark as bm
    import env as E
    import twin
    h5 = folder / "aniso.h5"
    bm.TWIN_REF_DIR = folder / "twin_refs"
    corners = E.build_reference(h5, folder / "env_corners.npz", **OPTIONS["aniso"])
    strip = E.build_reference(h5, folder / "env_strip.npz", molecule_fraction=0.2, kernel_a=0.5, substrate_mask=[list(ANISO_STRIP)])
    world_a, world_b = E.World.generated(h5, corners, name="generality A"), E.World.generated(h5, strip, name="generality B")
    truth = twin.load_truth(h5)
    want_a = truth.molecule_energy(substrate_mask=world_a.reference.corner_mask)
    want_b = truth.molecule_energy(substrate_mask=world_b.reference.corner_mask)
    got_a, got_b, again_a = world_a.truth_energy(), world_b.truth_energy(), world_a.truth_energy()
    apart = float(np.max(np.abs(want_b - want_a)[:, :, 0]))
    report("9.1", np.array_equal(got_a, want_a) and np.array_equal(got_b, want_b) and np.array_equal(again_a, want_a) and apart > 1.0,
           f"World.generated with build_reference(**options): two references of one volume in one process, corner squares "
           f"({int(world_a.reference.corner_mask.sum())} pixels) and a strip ({int(world_b.reference.corner_mask.sum())} pixels); each world's "
           f"truth is referred to its own region (they differ by up to {apart:.1f} meV at the closest plane), also when asked again")
    for name, options in (("corners", OPTIONS["aniso"]), ("strip", dict(molecule_fraction=0.2, kernel_a=0.5, substrate_mask=[list(ANISO_STRIP)]))):
        bm.CASES[f"generality check: aniso {name}"] = dict(data_path=str(h5), reference=options)
    from_bm = [bm.twin_truth_energy(str(h5), bm.reference_options(f"generality check: aniso {n}")) for n in ("corners", "strip", "corners")]
    report("9.2", np.array_equal(from_bm[0], want_a) and np.array_equal(from_bm[1], want_b) and np.array_equal(from_bm[2], want_a),
           "benchmark.twin_truth_energy for two cases of the same volume with different 'reference' entries: each case's truth referred to "
           "its own region, in either order (kept per volume and region)")
    env = E.TipEnv(world_b)
    try:
        env.reset(seed=1)
        for x, y in ((4.0, 4.0), (9.0, 8.0), (14.0, 12.0)):
            env.step(E.Column(x, y, duration=0.25))
        *_, info = env.step(E.Finish())
    finally:
        env.close()
    rec = info["record"]
    mol = world_b.reference.molecule_mask
    own = rms((world_b.reference.energy - want_b)[mol][:, 0])
    report("9.3", abs(rec["truth"]["reference_vs_truth_mev"] - own) < 1e-9 and "damping_fallback" not in rec,
           f"an episode on the strip world (three columns, Finish): the record's truth is the strip's (reference against truth "
           f"{rec['truth']['reference_vs_truth_mev']:.4f} meV, recomputed {own:.4f}); energy {rec['energy']['rms_closest_plane_mev']:.1f} meV")
    high = E.build_reference(h5, folder / "env_ztop.npz", z_top_molecule=12.0, **OPTIONS["aniso"])
    try:
        E.World.generated(h5, high, name="generality z_top")
        refused = ""
    except ValueError as error:
        refused = str(error)
    report("9.4", "z_top_molecule" in refused,
           f"a reference to 12 A (z_top_molecule=12) is refused when the world is made, not after an episode: '{short(refused, folder)[:150]}...'")


# --- 10. substrate regions and records without a volume ------------------------------------------------------
def regions(folder):
    import numpy as np
    import benchmark as bm
    from instrument import Calibration, DampingFallback
    from lateral_model import region_weights, substrate_regions
    from reference import corner_mask
    from strategies import Lattice, corner_points
    x, y = np.arange(200) * 0.1, np.arange(150) * 0.1

    def lattice(mask):
        return Lattice(x, y, np.linspace(0.0, 10.0, 5), mask)

    rng = np.random.default_rng(0)
    speckled = rng.random((150, 200)) < 0.004
    speckled[50:80, 20:60] = True                                  # one large part among the specks
    parts = substrate_regions(speckled)
    points = corner_points(lattice(speckled), 3)
    taken = [(int(np.argmin(np.abs(y - py))), int(np.argmin(np.abs(x - px)))) for px, py in points]
    in_large = sum(50 <= r < 80 and 20 <= c < 60 for r, c in taken)
    report("10.1", len(parts) > 100 and len(points) == 36 and len(set(points)) == 36 and all(speckled[t] for t in taken) and in_large >= 10,
           f"a speckled region of {len(parts)} parts ({int(speckled.sum())} pixels): corner_points gives 36 positions (the four corner squares' "
           f"number), all inside and distinct, shared by size ({in_large} in the one large part of {30 * 40} pixels)")
    thin = np.zeros((150, 200), dtype=bool)
    thin[140:142, 10:190] = True                                  # a strip two pixels high
    thin[5, 5] = True                                             # and a single pixel
    points = corner_points(lattice(thin), 3)
    report("10.2", len(points) == 10 and len(set(points)) == 10,
           f"a strip two pixels high and a single pixel: {len(points)} positions, all distinct (9 in the strip, 1 on the pixel; without the "
           "check for taken pixels the strip's 9 had 3 repeats and the pixel 9 copies of itself)")
    corners = corner_mask((150, 200))
    old = corner_points(lattice(corners), 3)
    rows = np.round(np.array([0, 140]) + (np.arange(3) + 0.5)[:, None] / 3 * 9).astype(int)
    cols = np.round(np.array([0, 190]) + (np.arange(3) + 0.5)[:, None] / 3 * 9).astype(int)
    expected = [(float(x[c]), float(y[r])) for k in range(2) for m in range(2) for r in rows[:, k] for c in cols[:, m]]
    report("10.3", old == expected and region_weights(x, y, corners, old + old[:3]) is None,
           "the default corner squares: the same 36 positions in the same order as before, and the plain mean whatever the curves")
    two = np.zeros((150, 200), dtype=bool)
    two[10:40, 20:30] = two[10:40, 120:130] = True                # two equal strips of 300 pixels
    at = [(2.4, 1.5 + 0.4 * k) for k in range(6)] + [(12.4, 1.5 + 0.5 * k) for k in range(5)]
    w = region_weights(x, y, two, at)
    report("10.4", w is not None and np.allclose(w[:6], 1 / 12) and np.allclose(w[6:], 1 / 10) and region_weights(x, y, two, at[:5] + at[6:]) is None,
           f"two equal strips holding 6 and 5 curves: weights {w[0]:.4f} and {w[-1]:.4f} (each strip half of the mean, not 6/11 and 5/11); "
           "with 5 and 5 the plain mean")
    fallback = DampingFallback(reason="test", lateral_q=float("inf"), lateral_rel_se=float("inf"), step_contrast_hz=0.01,
                               source="height steps", reliable=True, height_q=3000.0, height_rel_se=0.03, height_step_hz=3.0, time_s=5.0)
    cal = Calibration(*([1.0] * 9))
    object.__setattr__(cal, "damping_fallback", fallback)
    text = json.dumps(bm.damping_record(cal), allow_nan=False)
    report("10.5", '"lateral_q": null' in text and bm.damping_record(Calibration(*([1.0] * 9))) == {},
           "a fallback record whose lateral Q is infinite is written as standard JSON (null), and a calibration without a fallback adds nothing")


# --- the child ------------------------------------------------------------------------------------------
def child(job, out, folder):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    folder = Path(folder)
    t0 = time.time()
    try:
        kind, _, name = job.partition("_")
        if kind == "gen":
            generate(name, folder)
        elif kind == "ref":
            references(name, folder)
        elif job == "calibration":
            calibration(folder)
        elif job == "bench_pentacene":
            bench_pentacene(folder)
        elif job == "bench_adatom":
            bench_adatom(folder)
        elif job == "bench_layer":
            bench_layer(folder)
        elif job == "bench_aniso":
            bench_aniso(folder)
        elif job == "env":
            env_check(folder)
        elif job == "regions":
            regions(folder)
        elif job == "placement":
            placement(folder)
        elif job == "format":
            format_check(folder)
        else:
            raise ValueError(f"unknown job {job}")
    except Exception:   # noqa: BLE001 (reported as a failure)
        report(job, False, f"the job raised: {traceback.format_exc()[-2000:]}")
    Path(out).write_text(json.dumps(dict(lines=LINES, seconds=time.time() - t0, maxrss=rss_bytes()), default=str))


# --- the parent -------------------------------------------------------------------------------------------
def manifest():
    return {str(p): (p.stat().st_size, p.stat().st_mtime_ns) for p in sorted(DATA_DIR.rglob("*")) if p.is_file() and p.name != ".DS_Store"}


def parent():
    started = time.time()
    before = manifest()
    environment = dict(os.environ, VECLIB_MAXIMUM_THREADS="2", OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2", MKL_NUM_THREADS="2")
    lines, costs = [], []
    with tempfile.TemporaryDirectory(prefix="check_generality_") as folder:
        if Path(folder).resolve().is_relative_to(PROJECT.resolve()):
            raise SystemExit(f"the temporary folder {folder} is inside the project; set TMPDIR elsewhere")
        write_geometries(Path(folder))
        print("(volumes, references and runs go to a temporary folder outside the project, removed at the end)", flush=True)
        for job in JOBS:
            print(f"\n{TITLES[job]}", flush=True)
            out = Path(folder) / f"{job}.json"
            t0 = time.time()
            proc = subprocess.run([sys.executable, "-I", str(Path(__file__).resolve()), "--job", job, "--out", str(out), "--folder", folder],
                                  env=environment, capture_output=True, text=True)
            seconds = time.time() - t0
            if out.exists():
                result = json.loads(out.read_text())
            else:
                result = dict(lines=[["FAIL", job, f"the child wrote no result (exit {proc.returncode}): {proc.stderr[-1500:]}"]], seconds=seconds,
                              maxrss=None)
            if proc.returncode != 0 and out.exists():
                result["lines"].append(["FAIL", job, f"the child exited with {proc.returncode}: {proc.stderr[-800:]}"])
            for status, ident, text in result["lines"]:
                print(f"   {status:4s} {ident} {text}", flush=True)
            lines += result["lines"]
            costs.append((job, seconds, result.get("maxrss")))
    print("\n11. Memory and files", flush=True)
    over = [(job, rss) for job, _, rss in costs if rss is None or rss > MAX_RSS]
    worst = max((rss or 0) for _, _, rss in costs)
    line = ["ok" if not over else "FAIL", "11.1", f"every child's peak memory is at most {MAX_RSS / 1e9:.1f} GB (largest {worst / 1e9:.2f} GB)"
            + (f"; over or unknown: {over}" if over else "")]
    after = manifest()
    changed = sorted(k for k in set(before) | set(after) if before.get(k) != after.get(k))
    line2 = ["ok" if not changed else "FAIL", "11.2", f"the {len(before)} files under data/ unchanged in name, size and modification time"
             + (f"; changed: {changed[:5]}" if changed else "")]
    for status, ident, text in (line, line2):
        print(f"   {status:4s} {ident} {text}", flush=True)
    lines += [line, line2]
    print(f"   note 11.3 {', '.join(f'{job} {s:.0f} s / {(r or 0) / 1e9:.2f} GB' for job, s, r in costs)}; total {time.time() - started:.0f} s", flush=True)
    failed = [ident for status, ident, _ in lines if status == "FAIL"]
    n_checks = sum(status in ("ok", "FAIL") for status, _, _ in lines)
    print("\nRESULT: " + (f"all checks passed ({n_checks} checks)" if not failed else f"{len(failed)} of {n_checks} checks FAILED: {', '.join(failed)}"),
          flush=True)
    return 0 if not failed else 1


if __name__ == "__main__":
    args = sys.argv[1:]
    if "--job" in args:
        child(args[args.index("--job") + 1], args[args.index("--out") + 1], args[args.index("--folder") + 1])
    else:
        sys.exit(parent())
