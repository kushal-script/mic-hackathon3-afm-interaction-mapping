"""Checks of the lateral model (lateral_model.py), its policy (strategies.ModelledColumns), and the plan's "done when".

Usage: python -I ps35/check_lateral_model.py     (after: python -I ps35/benchmark.py --suite model)

1. The algebra: the fast grid formulas equal the plain Gaussian-process formulas; a known
   field is recovered with error bars that cover.
2. On the stored volume with noise added (no simulator): the model against plain
   interpolation of the same columns; the heights below which each pitch is too coarse,
   found from the columns alone, against the plan's check table.
3. On the simulator: short columns are no more efficient than full ones (why tiers of
   different column height were dropped).
4. The benchmark runs: at equal time the model beats plain interpolation in frequency shift
   and in energy; error bars; the organizers' baseline. Since 16 Dec: every cached lateral-model
   run must be scored with the present substrate curve, one of them is rebuilt from its saved
   columns, and the comparisons read only the standard and model suites' seed-1 runs, as
   benchmark.py --report and check_benchmark.py do.

5. Any substrate region (added 17 Dec): the corner squares give the blocks they always gave;
   any other region is cut into blocks that cover it once; the variance of the mean over
   blocks of different sizes equals the plain formula; weighted extra columns give the
   weighted mean, and no weights the plain mean, as before.

Done when, as the plan put it: tiers found without audit numbers land near the check table;
active beats uniform at equal time; coverage near 95%. The second is answered differently from
what the plan expected, and part 4 says how.
Lines marked "note" report numbers to quote; they are not pass or fail.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import benchmark as bm  # noqa: E402
from lateral_model import SurfaceGP, SurfaceStack, estimate_volume, matern52, nested_axes  # noqa: E402
from reference import Reference  # noqa: E402
from strategies import Lattice, lattice_estimate  # noqa: E402

ok = True


def report(good, text):
    global ok
    ok &= bool(good)
    print(f"   {'ok  ' if good else 'FAIL'} {text}")


def note(text):
    print(f"   note {text}")


def rms(v):
    return float(np.sqrt(np.mean(np.square(v))))


rng = np.random.default_rng(0)
ref = Reference.get()
z = ref.z

print("1. The algebra")
axes = nested_axes(0.0, 19.9, (2.0, 1.0, 0.5))
nested = all(np.isin(np.round(a, 6), np.round(b, 6)).all() for a, b in zip(axes[:-1], axes[1:]))
report(nested and all(abs(a[0] - axes[-1][0]) < 1e-9 and abs(a[-1] - axes[-1][-1]) < 1e-9 for a in axes),
       f"nested grids: {', '.join(str(len(a)) for a in axes)} positions per side, each grid inside the next, all reaching both edges ({axes[0][0]:.1f} and {axes[0][-1]:.1f} A)")
xs, ys = np.array([0.0, 1.0, 2.5, 3.0, 4.2, 5.0]), np.array([0.5, 1.5, 2.0, 3.5, 4.0, 5.5, 6.0])
values = rng.standard_normal((len(ys), len(xs)))
gp = SurfaceGP(xs, ys, values, length=1.7, signal=0.8, nugget=0.3)
px, py = np.array([0.3, 2.2, 4.9]), np.array([1.1, 3.3])
gx, gy = np.meshgrid(xs, ys)
pos = np.column_stack([gx.ravel(), gy.ravel()])
kernel = lambda a, b: 0.8 * matern52(a[:, None, 0] - b[None, :, 0], 1.7) * matern52(a[:, None, 1] - b[None, :, 1], 1.7)  # noqa: E731
dense = np.linalg.inv(kernel(pos, pos) + 0.3 * np.eye(len(pos)))
qx, qy = np.meshgrid(px, py)
query = np.column_stack([qx.ravel(), qy.ravel()])
k_star = kernel(query, pos)
mean_dense = values.mean() + k_star @ dense @ (values.ravel() - values.mean())
var_dense = 0.8 - np.einsum("ij,jk,ik->i", k_star, dense, k_star)
mean_fast, var_fast = gp.predict(px, py)
blocks = [(np.array([0.2, 0.6, 1.0]), np.array([0.4, 0.9])), (np.array([4.0, 4.4, 4.8]), np.array([5.0, 5.5]))]
block_points = np.array([(a, b) for bx, by in blocks for b in by for a in bx])
k_block = kernel(block_points, pos)
var_mean_dense = float(np.mean(kernel(block_points, block_points) - k_block @ dense @ k_block.T))
worst = max(float(np.max(np.abs(mean_fast.ravel() - mean_dense))), float(np.max(np.abs(var_fast.ravel() - var_dense))), abs(gp.mean_variance(blocks) - var_mean_dense))
report(worst < 1e-9, f"on an uneven 6 x 7 grid the factorised mean, variance, and variance of a mean over two blocks equal the plain formulas (largest difference {worst:.0e})")
gxs = np.arange(0.0, 20.0, 0.5)
field = 1.5 * np.exp(-((gxs[None, :] - 9.0) ** 2 + (gxs[:, None] - 11.0) ** 2) / 18.0) + 0.4 * np.sin(gxs[None, :] / 2.3) * np.cos(gxs[:, None] / 3.1)
noisy = field[:, :, None] + 0.2 * rng.standard_normal(field.shape + (6,))
stack = SurfaceStack(gxs, gxs, noisy, np.full(6, 0.2 ** 2), smooth=1)
mean, var = stack.predict(gxs, gxs)
error = mean - field[:, :, None]
report(rms(error) < 0.5 * 0.2 and 0.92 <= np.mean(np.abs(error) <= 1.96 * np.sqrt(var)) <= 0.98 and np.sqrt(np.median(stack.nugget)) / 0.2 < 1.1,
       f"a known smooth field under 0.20 of noise per sample is recovered to {rms(error):.3f} (pooling over neighbours), with error bars covering "
       f"{np.mean(np.abs(error) <= 1.96 * np.sqrt(var)):.0%}; the scatter the model finds is {np.sqrt(np.median(stack.nugget)):.3f}")

print("\n2. On the stored volume with noise added: the model against plain interpolation of the same columns")
lattice = Lattice(ref.x, ref.y, ref.z, ref.corner_mask)
fine = axes[-1]
idx = [int(np.argmin(np.abs(ref.x - v))) for v in fine]
sigma = np.where(z <= 1, 0.042, np.where(z <= 3, 0.070, 0.078))     # a plain 0.25 s column, from the instrument checks
samples = ref.df_raw[np.ix_(idx, idx)] + sigma * rng.standard_normal((len(idx), len(idx), len(z)))
stds = np.broadcast_to(sigma, samples.shape)
measured = np.array([(a, b) for b in ref.y[idx] for a in ref.x[idx]])
spline_df, spline_std = lattice_estimate(ref.x[idx], ref.y[idx], samples, stds, lattice)
model_df, model_std, model_sub, model_energy_std, info = estimate_volume(ref.x[idx], ref.y[idx], samples, stds, ref.x, ref.y, z, ref.corner_mask, ref.to_energy[0], 0.5)
s_f, s_e = ref.score_frequency_shift(spline_df, std_hat=spline_std, measured_xy=measured), ref.score_energy(spline_df)
m_f, m_e = ref.score_frequency_shift(model_df, std_hat=model_std, measured_xy=measured), ref.score_energy(model_df, energy_std=model_energy_std, substrate_df=model_sub)
report(m_f["rms_hz"] < 0.75 * s_f["rms_hz"] and m_e["rms_closest_plane_mev"] < 0.5 * s_e["rms_closest_plane_mev"],
       f"the same 1,600 columns: interpolation {s_f['rms_hz']:.3f} Hz and {s_e['rms_closest_plane_mev']:.1f} meV; the model {m_f['rms_hz']:.3f} Hz and "
       f"{m_e['rms_closest_plane_mev']:.1f} meV (offset {m_e['offset_mev']:+.1f}, contrast {m_e['rms_contrast_mev']:.1f})")
report(0.93 <= m_f["coverage_95"] <= 0.995 and 0.85 <= m_e["coverage_95"] <= 1.0,
       f"the model's error bars cover {m_f['coverage_95']:.0%} of the stored values (accept 93-99.5%) and {m_e['coverage_95']:.0%} of the energies (accept 85% or more)")
# the case that failed on 16 Dec: a 1 A grid, too coarse below about 1 A, where the model used to discard structure finer than the grid
coarse = axes[1]
idx1 = [int(np.argmin(np.abs(ref.x - v))) for v in coarse]
sigma1 = np.interp(z, [0, 1, 3, 5, 10], [0.041, 0.037, 0.036, 0.031, 0.031])   # 0.5 s columns, top share 0.25, as measured in the runs
samples1 = ref.df_raw[np.ix_(idx1, idx1)] + sigma1 * rng.standard_normal((len(idx1), len(idx1), len(z)))
stds1 = np.broadcast_to(sigma1, samples1.shape)
measured1 = np.array([(a, b) for b in ref.y[idx1] for a in ref.x[idx1]])
s1_df, s1_std = lattice_estimate(ref.x[idx1], ref.y[idx1], samples1, stds1, lattice)
m1 = estimate_volume(ref.x[idx1], ref.y[idx1], samples1, stds1, ref.x, ref.y, z, ref.corner_mask, ref.to_energy[0], 1.0)
s1f, m1f = ref.score_frequency_shift(s1_df, measured_xy=measured1), ref.score_frequency_shift(m1[0], std_hat=m1[1], measured_xy=measured1)
s1e, m1e = ref.score_energy(s1_df), ref.score_energy(m1[0], substrate_df=m1[2])
low1 = lambda s: s["rms_by_tier_hz"]["0-1 A"]  # noqa: E731
report(m1f["rms_hz"] < s1f["rms_hz"] and low1(m1f) <= 1.05 * low1(s1f) and m1e["rms_closest_plane_mev"] < 0.5 * s1e["rms_closest_plane_mev"],
       f"on a 1 A grid (too coarse below about 1 A): interpolation {s1f['rms_hz']:.3f} Hz ({low1(s1f):.3f} below 1 A) and {s1e['rms_closest_plane_mev']:.1f} meV; "
       f"the model {m1f['rms_hz']:.3f} Hz ({low1(m1f):.3f} below 1 A) and {m1e['rms_closest_plane_mev']:.1f} meV, recovering {m1[4]['fine_share']['0']:.0%} of the "
       f"scatter at the closest plane as structure finer than the grid")
found = info["too_coarse_below"]
report(1.0 <= found["2"] <= 3.0 and 0.5 <= found["1"] <= 2.0 and found["0.5"] <= 0.5,
       f"from the columns alone: a 2 A grid is too coarse below {found['2']:.1f} A (check table: 2), a 1 A grid below {found['1']:.1f} A (check table: 1), "
       f"a 0.5 A grid below {found['0.5']:.1f} A (check table: fine enough everywhere)")
at = lambda h: int(np.argmin(np.abs(z - h)))  # noqa: E731
note("what the model learned, at 0 / 1 / 3 / 5 A: length " + " / ".join(f"{info['length_a'][k]:.1f}" for k in ("0", "1", "3", "5")) + " A; white scatter "
     + " / ".join(f"{info['white_hz'][k]:.3f}" for k in ("0", "1", "3", "5")) + " Hz (the stored volume's pixel noise is "
     + " / ".join(f"{ref.pixel_noise_hz[at(h)]:.3f}" for h in (0, 1, 3, 5)) + ")")

print("\n3. On the simulator: are short columns more efficient?")
from instrument import Instrument  # noqa: E402
sites = [(9.7, 10.2), (7.2, 15.7), (8.7, 8.2), (12.2, 11.2), (5.2, 9.2), (14.2, 6.2), (10.7, 12.7), (3.2, 3.2)]
low = z <= 1.0
result = {}
for label, z_hi, duration in (("full", 10.0, 0.5), ("short", 1.5, 0.3)):
    errors, times, top = [], [], []
    with Instrument(seed=5) as inst:
        inst.start(*sites[0])
        inst.calibrate()
        for _ in range(5):
            for site in sites:
                col = inst.column(site[0], site[1], z_hi=z_hi, duration=duration)
                heights = z[z <= z_hi]
                e = col.fit(heights) - ref.df_raw[ref.site(*site)][:len(heights)]
                errors.append(e[low[:len(heights)]])
                top.append(e[heights > 0.8 * z_hi])
                times.append(col.t_end - col.t_start)
    result[label] = (rms(np.concatenate(errors)), float(np.mean(times)), rms(np.concatenate(top)))
merit = {k: v[0] * np.sqrt(v[1]) for k, v in result.items()}
report(merit["short"] > 0.85 * merit["full"],
       f"below 1 A, a full column (0-10 A, {result['full'][1]:.2f} s) errs by {result['full'][0]:.3f} Hz and a short one (0-1.5 A, {result['short'][1]:.2f} s) by {result['short'][0]:.3f} Hz: "
       f"error times root of time {merit['full']:.4f} against {merit['short']:.4f}. No gain, and the short column is poor at its own top ({result['short'][2]:.2f} Hz)")

print("\n4. The benchmark runs")
records = bm.load_records()
# 16 Dec: the substrate curve is the extra corner columns' mean (estimate_volume). A run scored before that, or a rescore
# left half done, would mix two methods under the same keys; benchmark.VERSION was not raised, so only this line can see it.
modelled_all = [r for r in records if r["policy"] == "ModelledColumns"]
stale = [r for r in modelled_all if r.get("info", {}).get("substrate") != "extra"]
report(modelled_all and not stale, f"{len(modelled_all) - len(stale)} of {len(modelled_all)} cached lateral-model runs are scored with the substrate curve "
       "from the extra corner columns" + ("" if not stale else " (rescore the others from their saved columns)"))
jobs = bm.suite("model")
have = {(r["case"], r["policy"], tuple(sorted(r["settings"].items()))) for r in records}
missing = [j for j in jobs if (j[0], j[1][0], tuple(sorted(j[1][1].items()))) not in have]
report(not missing, f"{len(jobs) - len(missing)} of {len(jobs)} runs of the model suite are cached" + ("" if not missing else "; run benchmark.py --suite model first"))
if missing:
    print("\nRESULT: SOME CHECKS FAILED")
    sys.exit(1)
# the cache and the code agree: one run rebuilt from its saved columns with the present code
headline = next(r for r in modelled_all if r["case"] == "simulator default" and r["seed"] == 1 and r["settings"]["pitch"] == 1.0
                and r["settings"]["duration"] == 0.25 and r["settings"]["top_share"] == 0.25)
with np.load(bm.CACHE_DIR / f"{bm.run_key(headline['case'], (headline['policy'], headline['settings']), 1)}.npz") as saved:
    saved = {k: saved[k] for k in saved.files}
policy = bm.make_policy((headline["policy"], headline["settings"]))
policy.extra_curves, policy.extra_stds = list(saved["extra_curves"]), list(saved["extra_stds"])
f0, stiffness, amplitude = saved["sensor"]
from types import SimpleNamespace  # noqa: E402
sensor = SimpleNamespace(f0_hz=float(f0), stiffness_n_per_m=float(stiffness), amplitude_pm=float(amplitude))
lattice = Lattice(ref.x, ref.y, ref.z, ref.corner_mask)
rebuilt = policy.estimate(sensor, saved["xs"], saved["ys"], saved["values"], saved["stds"], lattice, list(saved["corner_curves"]))
again = ref.score_energy(rebuilt[0], energy_std=rebuilt[3], substrate_df=rebuilt[2])["rms_closest_plane_mev"]
report(abs(again - headline["energy"]["rms_closest_plane_mev"]) < 1e-6,
       f"the {headline['time_s']:.0f} s run rebuilt from its saved columns with the present code: {again:.4f} meV, cached {headline['energy']['rms_closest_plane_mev']:.4f}")
del saved, rebuilt
# only the runs of the standard and model suites with seed 1, as benchmark.py --report and check_benchmark.py part 2 read them
_keys = {bm.run_key(case, spec, 1) for name in ("standard", "model") for case, spec in bm.suite(name)}
records = [r for r in records if bm.run_key(r["case"], (r["policy"], r["settings"]), r["seed"]) in _keys]
model = [r for r in records if r["policy"] == "ModelledColumns"]
plain = [r for r in records if r["policy"] == "FittedColumns"]
waited = [r for r in records if r["policy"] == "StepAndWait"]


def best_within(rows, case, time_s, metric):
    values = [bm.value(r, metric) for r in rows if r["case"] == case and r["time_s"] <= time_s]
    return min(values) if values else None


wins, lines = [], []
for r in sorted(model, key=lambda r: (r["case"], r["time_s"])):
    row = {}
    for metric in bm.METRICS:
        ours, theirs, wait = bm.value(r, metric), best_within(plain, r["case"], r["time_s"], metric), best_within(waited, r["case"], r["time_s"], metric)
        row[metric] = (ours, theirs, wait)
    wins.append(all(row[m][1] is None or row[m][0] <= row[m][1] for m in bm.METRICS))
    if r["case"] == "simulator default" and r["settings"]["top_share"] == 0.25:
        f, e = row["frequency shift"], row["energy"]
        lines.append(f"{r['pitch']:g} A grid, {r['settings']['duration']:g} s columns, {r['time_s']:.0f} s: {f[0]:.3f} Hz and {e[0]:.1f} meV; "
                     f"best interpolated run within that time {f[1]:.3f} Hz and {e[1]:.1f} meV"
                     + (f"; best step and wait {f[2]:.3f} Hz and {e[2]:.1f} meV" if f[2] is not None else "; no step-and-wait run is that short"))
energy_wins = [bm.value(r, "energy") <= best_within(plain, r["case"], r["time_s"], "energy") for r in model]
report(all(energy_wins) and np.mean(wins) >= 0.75,
       f"at equal time, against the best interpolated run on any grid: the model has the lower energy error in {sum(energy_wins)} of {len(model)} runs, "
       f"and the lower error in both quantities in {sum(wins)} of {len(model)}")
for line in lines:
    note(line)
cover = np.array([r["df"]["coverage_95"] for r in model])
energy_cover = np.array([r["energy"]["coverage_95"] for r in model])
report(0.90 <= np.median(cover) <= 0.99 and cover.min() >= 0.85,
       f"frequency-shift error bars cover {np.median(cover):.0%} at the median run ({cover.min():.0%} to {cover.max():.0%}); accept a median of 90-99% and no run below 85%")
note(f"energy error bars cover {np.median(energy_cover):.0%} at the median run ({energy_cover.min():.0%} to {energy_cover.max():.0%}): too wide. Over the {len(model)} runs "
     f"the offset common to all positions is {rms([r['energy']['offset_mev'] for r in model]):.1f} meV rms and the contrast between positions "
     f"{rms([r['energy']['rms_contrast_mev'] for r in model]):.1f} meV")
baseline = bm.organizers_baseline()
first = {}
for name, rows in (("the model", model), ("interpolated columns", plain), ("step and wait", waited)):
    below = [r for r in rows if r["case"] == "simulator default" and bm.value(r, "energy") <= baseline]
    first[name] = min(below, key=lambda r: r["time_s"]) if below else None
report(first["the model"] is not None and all(bm.value(r, "energy") <= baseline for r in model if r["case"] != "noisy sensor"),
       f"the organizers' pipeline on the full volume: {baseline:.1f} meV. Below it: " + "; ".join(
           f"{name} from {r['time_s']:.0f} s ({bm.value(r, 'energy'):.1f} meV)" if r else f"{name} never" for name, r in first.items()))
tiers = [r["info"]["too_coarse_below"] for r in model if r["pitch"] == 0.5]
report(all(0.5 <= t["2"] <= 3.0 and t["1"] <= 2.0 for t in tiers),
       "in the runs, from measured columns alone: a 2 A grid is too coarse below " + " to ".join(f"{v:.1f}" for v in (min(t["2"] for t in tiers), max(t["2"] for t in tiers)))
       + " A, a 1 A grid below " + " to ".join(f"{v:.1f}" for v in (min(t["1"] for t in tiers), max(t["1"] for t in tiers))) + " A (check table: 2 and 1 A)")
note("'active beats uniform': the plan expected adaptive placement to win. It does not on this sample (study_adaptive_placement.py: 28% less time for "
     "36% more energy error); what wins is the model, on a uniform grid of short columns")

print("\n5. Any substrate region")
from lateral_model import block_weights, corner_blocks, region_weights, substrate_regions  # noqa: E402

rows, cols = np.where(ref.corner_mask.any(axis=1))[0], np.where(ref.corner_mask.any(axis=0))[0]
halves = lambda i: (i[:int(np.argmax(np.diff(i))) + 1], i[int(np.argmax(np.diff(i))) + 1:])  # noqa: E731
before = [(ref.x[c], ref.y[r]) for r in halves(rows) for c in halves(cols)]   # the rule before 17 Dec
now = corner_blocks(ref.x, ref.y, ref.corner_mask)
report(len(now) == 4 and all(np.array_equal(a, c) and np.array_equal(b, d) for (a, b), (c, d) in zip(now, before)) and block_weights(now) is None,
       "the four corner squares: the same four blocks in the same order as before, equally large, so no weights")
region = np.zeros_like(ref.corner_mask)
region[150:180, 0:10] = region[150:160, 10:30] = True   # an L (500 pixels)
region[0:8, 120:200] = True                             # a band (640 pixels)
region[60:63, 100] = region[61, 99:102] = True          # a plus sign (5 pixels)
cover = np.zeros(region.shape, dtype=int)
for bx, by in corner_blocks(ref.x, ref.y, region):
    cover[np.ix_([ref.site(0.0, v)[0] for v in by], [ref.site(v, 0.0)[1] for v in bx])] += 1
blocks_odd = corner_blocks(ref.x, ref.y, region)
report(np.array_equal(cover, region.astype(int)) and len(substrate_regions(region)) == 3,
       f"a band, an L and a plus sign (three parts, {int(region.sum())} pixels): {len(blocks_odd)} rectangular blocks that cover the region once each")
uneven = [(np.array([0.2, 0.6, 1.0]), np.array([0.4, 0.9])), (np.array([4.0, 4.4]), np.array([5.0])), (np.array([2.5]), np.array([1.0, 2.0, 3.0]))]
uneven_points = np.array([(a, b) for bx, by in uneven for b in by for a in bx])
k_uneven = kernel(uneven_points, pos)
dense_uneven = float(np.mean(kernel(uneven_points, uneven_points) - k_uneven @ dense @ k_uneven.T))
gap = abs(gp.mean_variance(uneven, block_weights(uneven)) - dense_uneven)
report(gap < 1e-9 and block_weights(uneven) is not None,
       f"on the uneven 6 x 7 grid, the variance of the mean over three blocks of 6, 2 and 3 positions, weighted by size, equals the plain formula (difference {gap:.0e})")
small_x = np.arange(0.0, 6.0, 0.25)
small_mask = np.zeros((len(small_x), len(small_x)), dtype=bool)
small_mask[:3, :3] = small_mask[-3:, -6:] = True        # parts of 9 and 18 pixels
grid = np.arange(0.0, 6.0, 1.0)
heights = np.linspace(0.0, 5.0, 6)
columns = np.exp(-heights)[None, None, :] + 0.01 * rng.standard_normal((len(grid), len(grid), len(heights)))
extra_xy = [(0.25, 0.25), (0.25, 0.5), (5.0, 5.5), (4.5, 5.5), (5.5, 5.5)]
extra_vals = np.array([np.full(len(heights), v) for v in (1.0, 1.0, 4.0, 4.0, 4.0)])
extra_std = np.full_like(extra_vals, 0.01)
w = region_weights(small_x, small_x, small_mask, extra_xy)
plain = estimate_volume(grid, grid, columns, np.full_like(columns, 0.01), small_x, small_x, heights, small_mask, None, 1.0, extra_vals, extra_std)
weighted = estimate_volume(grid, grid, columns, np.full_like(columns, 0.01), small_x, small_x, heights, small_mask, None, 1.0, extra_vals, extra_std, corner_weights=w)
report(np.allclose(plain[2], 2.8) and np.allclose(weighted[2], (9 * 1.0 + 18 * 4.0) / 27) and np.array_equal(plain[0], weighted[0]),
       f"extra columns in parts of 9 and 18 pixels (2 and 3 columns): weighted, their mean is the mean over the region's pixels ({weighted[2][0]:.3f}); "
       f"unweighted, the plain mean ({plain[2][0]:.3f}); the volume itself is the same")

print("\nRESULT:", "all checks passed" if ok else "SOME CHECKS FAILED")
sys.exit(0 if ok else 1)
