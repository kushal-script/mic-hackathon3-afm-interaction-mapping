"""A study, kept because the plan cites its numbers: does placing columns adaptively pay?

Usage: python -I ps35/study_adaptive_placement.py        (no simulator; about two minutes)

The plan's part B proposed to refine the grid only where a coarser grid fails to predict its
own columns. This script tests that idea on the stored volume with realistic column noise
added, against a uniform fine grid combined by the same lateral model:

    survey on a 2 A grid -> refine to 1 A where needed -> refine to 0.5 A where needed

"Where needed" is judged from the data alone (lateral_model.local_unresolved); positions not
refined are filled from the coarser model.

Result (16 Dec): the stop rule measures about 60% of the fine positions and saves about 28%
of the time, for 6% more frequency-shift error and 36% more energy error. At equal time a
uniform grid of shorter columns does as well in frequency shift and better in energy, because
the energy needs many positions everywhere over the molecule to average out pixel-scale noise.
The filled positions also make the model over-confident (coverage 67%). Not adopted.
"""
import os
import sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from reference import Reference
from lateral_model import nested_axes, unresolved_variance, tier_height, local_unresolved, SurfaceStack, _uniform_part
from strategies import Lattice, lattice_estimate
ref = Reference.get()
z = ref.z
rng = np.random.default_rng(1)
axes = nested_axes(float(ref.x[0]), float(ref.x[-1]), (2.0, 1.0, 0.5))
idx = [[int(np.argmin(np.abs(ref.x - v))) for v in a] for a in axes]
lat = Lattice(ref.x, ref.y, ref.z, ref.corner_mask)

def noise_profile(duration):
    """Standard deviation of a plain full column by height, from the instrument checks (Q 3,000)."""
    return np.where(z <= 1, 0.030, np.where(z <= 3, 0.050, 0.055)) * np.sqrt(0.5 / duration)

def score(label, df, std, n_cols, duration):
    f = ref.score_frequency_shift(df, std_hat=std)
    e = ref.score_energy(df)
    print(f"{label:58s}: {n_cols:5d} columns, {n_cols * (duration + 0.075) + 3.5:5.0f} s | df {f['rms_hz']:.4f} Hz (tiers {', '.join(f'{v:.3f}' for v in f['rms_by_tier_hz'].values())}), "
          f"cover {f['coverage_95']:.1%} | energy {e['rms_closest_plane_mev']:.2f} meV")

def run(duration, factor=2.0, fractions=(None, None), label=""):
    sig = noise_profile(duration)
    truth = [ref.df_raw[np.ix_(i, i)] for i in idx]
    vals = truth[0] + sig * rng.standard_normal(truth[0].shape)
    measured_total = vals.shape[0] * vals.shape[1]
    stack = SurfaceStack(axes[0], axes[0], vals, sig ** 2)
    tiers = []
    for level in (1, 2):
        coarse_axis, fine_axis = axes[level - 1], axes[level]
        n = _uniform_part(coarse_axis)
        u = unresolved_variance(vals[:n, :n], np.broadcast_to(sig, vals[:n, :n].shape))
        zb = tier_height(z, u, sig ** 2, factor)
        tiers.append(zb)
        low = z <= max(zb, z[2])
        local = np.full(vals.shape[:2], np.nan)
        local[:n, :n] = local_unresolved(vals[:n, :n][:, :, low], np.broadcast_to(sig[low], vals[:n, :n][:, :, low].shape))
        local[n:, :] = local[n - 1:n, :]; local[:, n:] = local[:, n - 1:n]
        # fill the fine grid from the coarse model, then replace by measurements where refined
        fill, _ = stack.predict(fine_axis, fine_axis)
        pos = {round(float(a), 3): k for k, a in enumerate(fine_axis)}
        is_coarse = np.zeros((len(fine_axis), len(fine_axis)), bool)
        cj = [pos[round(float(a), 3)] for a in coarse_axis]
        is_coarse[np.ix_(cj, cj)] = True
        fine_vals = fill.copy()
        fine_vals[np.ix_(cj, cj)] = vals
        # candidate score: the coarse map interpolated to the fine positions
        from scipy.interpolate import RegularGridInterpolator
        interp = RegularGridInterpolator((coarse_axis, coarse_axis), local, bounds_error=False, fill_value=None)
        yy, xx = np.meshgrid(fine_axis, fine_axis, indexing="ij")
        cand = interp(np.column_stack([yy.ravel(), xx.ravel()])).reshape(yy.shape)
        threshold = factor ** 2 * float(np.mean(sig[low] ** 2))
        want = (~is_coarse) & (cand > threshold)
        if fractions[level - 1] is not None:   # budget: the best-ranked fraction of the candidates
            order = np.argsort(-np.where(~is_coarse, cand, -np.inf).ravel())
            k = int(round(fractions[level - 1] * (~is_coarse).sum()))
            want = np.zeros(want.size, bool); want[order[:k]] = True; want = want.reshape(yy.shape)
        new = truth[level] + sig * rng.standard_normal(truth[level].shape)
        fine_vals[want] = new[want]
        measured_total += int(want.sum())
        vals = fine_vals
        stack = SurfaceStack(fine_axis, fine_axis, vals, sig ** 2)
        if level == 2:
            n_fine = int(want.sum())
    mean, var = stack.predict(ref.x, ref.y)
    score(f"{label} (too coarse below {tiers[0]:.2f} / {tiers[1]:.2f} A; {n_fine} of 1159 fine positions)", mean, np.sqrt(var + stack.white), measured_total, duration)

for duration in (0.15, 0.25, 0.5):
    sig = noise_profile(duration)
    exact = ref.df_raw[np.ix_(idx[2], idx[2])]
    v = exact + sig * rng.standard_normal(exact.shape)
    df_s, std_s = lattice_estimate(axes[2], axes[2], v, np.broadcast_to(sig, v.shape), lat)
    score(f"uniform 0.5 A grid, {duration} s columns, spline", df_s, std_s, 1600, duration)
    st = SurfaceStack(axes[2], axes[2], v, sig ** 2)
    m, va = st.predict(ref.x, ref.y)
    score(f"uniform 0.5 A grid, {duration} s columns, Gaussian process", m, np.sqrt(va + st.white), 1600, duration)
    run(duration, label=f"adaptive, {duration} s columns, own stop rule")
    run(duration, fractions=(None, 0.5), label=f"adaptive, {duration} s columns, best half of the fine level")
    print()
