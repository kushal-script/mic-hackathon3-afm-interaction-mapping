"""Figures for the README: the imaging pipeline end to end, on the real CoPc/Au(111) data.

Usage:
    .venv/bin/python -I ps35/make_readme_figures.py            # every figure, one after another
    .venv/bin/python -I ps35/make_readme_figures.py --only 4   # one figure (0-6)

0 overview (block diagram), 1 the input data, 2 the microscope dynamics and the equation (2) fit,
3 what the 163 s headline run measured, 4 the PES it reconstructs against the reference,
5 the apex hypotheses and their per-pixel spread, 6 the reference and reconstructed energy in 3D as
shells of constant energy over the placed molecule.
Writes figures/pipeline/pipeline_<n>_<name>.png and nothing else; everything under data/ is read only.
"""
import argparse
import json
import math
import resource
import sys
import time
from pathlib import Path
from types import SimpleNamespace

sys.dont_write_bytecode = True

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LightSource, LinearSegmentedColormap, LogNorm, to_rgba  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch, Rectangle  # noqa: E402
from mpl_toolkits.mplot3d.art3d import Line3DCollection, Poly3DCollection  # noqa: E402

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
sys.path.insert(0, str(HERE))

OUT = PROJECT / "figures" / "pipeline"
H5 = PROJECT / "data" / "zenodo_25105350" / "CoPc_Current_FrequencyShift_clean.h5"
REFERENCE = PROJECT / "data" / "derived" / "reference.npz"
RUN = PROJECT / "data" / "derived" / "benchmark" / "e3a7b38eb397a172"
DECOMPOSITION = PROJECT / "data" / "derived" / "decomposition"
CASE, SPEC, SEED = "simulator default", ("ModelledColumns", dict(pitch=1.0, duration=0.25, top_share=0.25)), 1
DYNAMICS_SEED = 1
SITES = {"A": ("Co centre", (9.94, 9.96)), "B": ("deepest pixel", (8.9, 8.1)), "C": ("arm, weaker site", (7.3, 15.5))}

INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE, ORANGE, AQUA, YELLOW, MAGENTA = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"
DIVERGING = LinearSegmentedColormap.from_list(
    "blue_gray_red", ["#0e3d7e", "#257de0", "#9dc8f7", "#efefef", "#f4a5a5", "#ec4647", "#8e1b1c"])
FIELD, SPREAD = plt.get_cmap("viridis"), plt.get_cmap("cividis")

plt.rcParams.update({
    "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "legend.fontsize": 7.5, "axes.unicode_minus": False, "axes.edgecolor": AXIS, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "axes.titlecolor": INK, "axes.spines.top": False,
    "axes.spines.right": False, "axes.linewidth": 0.8, "grid.color": GRID, "grid.linewidth": 0.6, "lines.linewidth": 1.2,
    "legend.frameon": False, "figure.facecolor": "white", "savefig.facecolor": "white", "image.origin": "lower",
})


# --- shared helpers -------------------------------------------------------------------------
def new_figure(width, height, subtitle_lines=1, footnote_lines=1):
    """A figure with constrained layout inside the band left between the header and the footnote."""
    fig = plt.figure(figsize=(width, height), layout="constrained")
    top = (0.42 + 0.15 * subtitle_lines) / height
    bottom = (0.1 + 0.12 * footnote_lines) / height
    fig.get_layout_engine().set(rect=(0.0, bottom, 1.0, 1.0 - top - bottom), w_pad=0.03, h_pad=0.05, wspace=0.04, hspace=0.06)
    return fig


def header(fig, title, subtitle=None, footnote=None):
    h = fig.get_figheight()
    fig.text(0.012, 1 - 0.1 / h, title, ha="left", va="top", fontsize=11, weight="bold", color=INK)
    if subtitle:
        fig.text(0.012, 1 - 0.36 / h, subtitle, ha="left", va="top", fontsize=8, color=INK2, linespacing=1.35)
    if footnote:
        fig.text(0.012, 0.06 / h, footnote, ha="left", va="bottom", fontsize=6.5, color=INK2, linespacing=1.35)


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / name
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  wrote {path.relative_to(PROJECT)}")
    return path


def extent(x, y):
    dx, dy = x[1] - x[0], y[1] - y[0]
    return [x[0] - dx / 2, x[-1] + dx / 2, y[0] - dy / 2, y[-1] + dy / 2]


def show_map(ax, image, x, y, cmap, vmin, vmax, label, mask=None, norm=None, colorbar=True, ticks=None):
    data = np.ma.masked_where(~mask, image) if mask is not None else image
    cm = cmap.copy()
    cm.set_bad("#f2f2f2")
    im = ax.imshow(data, extent=extent(x, y), cmap=cm, vmin=None if norm else vmin, vmax=None if norm else vmax, norm=norm,
                   interpolation="nearest")
    ax.set_xlabel("x (Å)")
    ax.set_ylabel("y (Å)")
    ax.set_xticks([0, 5, 10, 15, 20])
    ax.set_yticks([0, 5, 10, 15, 20])
    for side in ("top", "right"):
        ax.spines[side].set_visible(True)
    if colorbar:
        bar = add_colorbar(ax.figure, im, ax, label, shrink=0.86)
        if ticks is not None:
            bar.set_ticks(ticks, labels=[f"{t:g}" for t in ticks])
    return im


def add_colorbar(fig, im, axes, label, **kwargs):
    bar = fig.colorbar(im, ax=axes, fraction=0.05, pad=0.02, aspect=22, **kwargs)
    bar.set_label(label, color=INK2)
    bar.outline.set_edgecolor(AXIS)
    bar.ax.tick_params(colors=INK2, labelsize=7)
    return bar


def molecule_atoms(placement):
    from locate_molecule import place, read_geometry
    elements, xyz = read_geometry()
    xy = place(xyz, placement["x"], placement["y"], placement["angle_deg"])
    bonds = []
    for i in range(len(elements)):
        for j in range(i + 1, len(elements)):
            limit = 2.0 if "Co" in (elements[i], elements[j]) else 1.65
            if np.linalg.norm(xyz[i, :2] - xyz[j, :2]) < limit:
                bonds.append((i, j))
    return np.array(elements), xy, bonds


def draw_molecule(ax, placement, colour="white"):
    elements, xy, bonds = molecule_atoms(placement)
    for i, j in bonds:
        ax.plot(xy[[i, j], 0], xy[[i, j], 1], color=colour, lw=0.7, alpha=0.85, solid_capstyle="round")
    size = {"Co": 26, "N": 9, "C": 6, "H": 3}
    for element in ("H", "C", "N", "Co"):
        pick = elements == element
        ax.scatter(xy[pick, 0], xy[pick, 1], s=size[element], c=colour, edgecolors=INK, linewidths=0.35, zorder=3)


def load_reference():
    from reference import Reference
    return Reference.load(REFERENCE)


def peak_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1e6 if sys.platform == "darwin" else 1e3)


def rms(values):
    return float(np.sqrt(np.mean(np.square(values))))


# --- 0: overview --------------------------------------------------------------------------------
def figure_0():
    record = json.loads(RUN.with_suffix(".json").read_text())
    n_corner = record["info"]["n_corner_columns"]
    blocks = [
        ("1  Simulator", "TipVoxel v1.1.0 replays the stored\nvolume, 200 x 200 x 3001 points;\nQ 3,000, PLL bandwidth about 9 Hz;\n"
         "noise added: 22 fm/√Hz detector", "figure 1"),
        ("2  Instrument", "start once, then self-calibrate in\n3.47 s: Q within 2-5%, stage τ\nwithin 1.4%; drift measured from a\n"
         "current patch, to 5e-5 Å/s", "figure 2"),
        ("3  Fitted columns, eq. (2)", "fit a whole descent, no waiting:\n0.03-0.04 Hz per 0.5 s column;\nat equal error 2.8x faster than\n"
         "tuned step and wait (3 seeds)", "figure 2"),
        ("4  Lateral model", f"a Gaussian process at each height:\n{record['n_positions'] - n_corner} columns (1 Å grid) + {n_corner} corner\n"
         f"columns in {record['time_s']:.0f} s; frequency shift\n{record['df']['rms_hz']:.3f} Hz rms at unmeasured pixels", "figure 3"),
        ("5  Energy conversion", f"exact conversion, gold corners\nsubtracted: {record['energy']['rms_closest_plane_mev']:.1f} meV rms over the\n"
         "molecule (3-seed mean: 2.6 meV);\norganizers' pipeline on the 19 h\nvolume: 5.8 meV", "figure 4"),
        ("6  Decomposition", "apex under 5 labelled hypotheses\nat the force minimum; their spread,\n46 meV per pixel (median), is set\n"
         "by definition, not by the data", "figure 5"),
    ]
    fig = plt.figure(figsize=(7.5, 4.3))
    ax = fig.add_axes([0, 0.06, 1, 0.8])
    ax.set_xlim(0, 3)
    ax.set_ylim(0, 2)
    ax.axis("off")
    w, h = 0.86, 0.78
    centres = [(0.5, 1.5), (1.5, 1.5), (2.5, 1.5), (0.5, 0.5), (1.5, 0.5), (2.5, 0.5)]
    tints = ["#eef5fd", "#eef5fd", "#eef5fd", "#eef5fd", "#eef5fd", "#fdf0ea"]
    edges = [BLUE] * 5 + [ORANGE]
    for (name, text, see), (cx, cy), tint, edge in zip(blocks, centres, tints, edges):
        ax.add_patch(FancyBboxPatch((cx - w / 2, cy - h / 2), w, h, boxstyle="round,pad=0,rounding_size=0.05",
                                    fc=tint, ec=edge, lw=1.0))
        ax.text(cx - w / 2 + 0.05, cy + h / 2 - 0.07, name, ha="left", va="top", fontsize=8.5, weight="bold", color=INK)
        ax.text(cx - w / 2 + 0.05, cy + h / 2 - 0.22, text, ha="left", va="top", fontsize=7, color=INK, linespacing=1.35)
        ax.text(cx + w / 2 - 0.05, cy - h / 2 + 0.05, see, ha="right", va="bottom", fontsize=6.5, color=INK2)
    arrow = dict(arrowstyle="-|>", mutation_scale=10, color=INK2, lw=1.0)
    for a, b in ((0, 1), (1, 2), (3, 4), (4, 5)):
        (x0, y0), (x1, y1) = centres[a], centres[b]
        ax.add_patch(FancyArrowPatch((x0 + w / 2 + 0.01, y0), (x1 - w / 2 - 0.01, y1), **arrow))
    ax.plot([2.5, 2.5, 0.5], [1.5 - h / 2 - 0.01, 1.0, 1.0], color=INK2, lw=1.0, solid_joinstyle="round")
    ax.add_patch(FancyArrowPatch((0.5, 1.0), (0.5, 0.5 + h / 2 + 0.01), **arrow))
    header(fig, "The pipeline: from simulator readings to a decomposed potential energy surface",
           "Each block carries its measured result. Blocks 3-5 are scored against the full stored volume; block 6 cannot be (Gate 3 not met).",
           f"Numbers: PS3.5_PLAN.md sections 2-7 and the 163 s headline run ({CASE}, seed {SEED}, data/derived/benchmark/{RUN.name}.json).")
    return save(fig, "pipeline_0_overview.png")


# --- 1: the input data ----------------------------------------------------------------------------
def figure_1():
    import h5py
    from locate_molecule import locate, read_current
    t0 = time.time()
    placement = locate(H5)
    print(f"  placement from the current: centre ({placement['x']:.3f}, {placement['y']:.3f}) Å, {placement['angle_deg']:.2f} deg "
          f"({time.time() - t0:.1f} s)")
    current = read_current(H5, (0.0,))
    with h5py.File(H5, "r") as h:
        x, y, z = h["x"][...], h["y"][...], h["z"][...]
        k0, k3 = int(np.argmin(np.abs(z - 0.0))), int(np.argmin(np.abs(z - 3.0)))
        shift = h["FrequencyShift"]
        df0, df3 = shift[:, :, k0].astype(float), shift[:, :, k3].astype(float)
        iy, ix = int(np.argmin(np.abs(y - placement["y"]))), int(np.argmin(np.abs(x - placement["x"])))
        column_molecule = shift[iy, ix, :].astype(float)
        column_gold = shift[0:10, 0:10, :].astype(float).mean(axis=(0, 1))
        noise_z, noise_sigma = h["Noise/FrequencyShift/zMeasured"][...], h["Noise/FrequencyShift/sigmaMeasured"][...]

    fig = new_figure(7.5, 6.6, subtitle_lines=2, footnote_lines=2)
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 0.95])
    ax = fig.add_subplot(gs[0, 0])
    show_map(ax, np.maximum(current["current"][:, :, 0] * 1e3, 0.5), x, y, FIELD, None, None, "current (pA, log scale)",
             norm=LogNorm(0.5, 100), ticks=[1, 10, 100])
    draw_molecule(ax, placement)
    ax.set_title(f"a  current at the closest plane\ncentre ({placement['x']:.2f}, {placement['y']:.2f}) Å, {placement['angle_deg']:.1f}°",
                 loc="left", fontsize=7.8)
    for k, (image, height, tag) in enumerate(((df0, z[k0], "b"), (df3, z[k3], "c"))):
        ax = fig.add_subplot(gs[0, k + 1])
        show_map(ax, image, x, y, FIELD, None, None, "frequency shift (Hz)")
        ax.plot(x[ix], y[iy], marker="+", ms=8, mew=1.3, color="white")
        ax.add_patch(Rectangle((x[0] - 0.05, y[0] - 0.05), 1.0, 1.0, fill=False, ec="white", lw=1.2))
        ax.set_title(f"{tag}  frequency shift at {height:.1f} Å\n(+ centre, □ gold corner)", loc="left")
        ax.set_ylabel("")

    show = z <= 10.0
    ax = fig.add_subplot(gs[1, 0:2])
    ax.plot(z[show], column_molecule[show], color=BLUE, lw=1.4, label=f"over the molecule centre ({x[ix]:.1f}, {y[iy]:.1f}) Å")
    ax.plot(z[show], column_gold[show], color=ORANGE, lw=1.4, label="bare gold: mean of the 1 Å corner square at (0, 0)")
    ax.axhline(0, color=AXIS, lw=0.8)
    ax.set_xlabel("height above the closest plane, z (Å)")
    ax.set_ylabel("frequency shift (Hz)")
    ax.set_xlim(0, 10)
    ax.grid(True, axis="y")
    ax.legend(loc="lower right")
    ax.set_title("d  frequency-shift columns from 0 to 10 Å (the stored volume continues to 30 Å)", loc="left")

    ax = fig.add_subplot(gs[1, 2])
    contrast = np.abs(column_molecule - column_gold)
    ax.semilogy(z[show], contrast[show], color=BLUE, lw=1.2, label="|molecule - gold|")
    ax.semilogy(noise_z[noise_z <= 10], noise_sigma[noise_z <= 10], color=INK2, lw=1.2, ls=(0, (6, 4)), label="noise per point")
    ax.set_xlim(0, 10)
    ax.set_xticks([0, 2, 4, 6, 8, 10])
    ax.set_ylim(1e-3, 10)
    ax.set_xlabel("z (Å)")
    ax.set_ylabel("contrast (Hz)")
    ax.grid(True, which="major", axis="y")
    ax.legend(loc="upper right")
    ax.set_title("e  molecule minus gold", loc="left")
    header(fig, "1  The input: what the stored volume holds",
           "The current locates the molecule. The frequency shift carries the chemistry: its contrast sits in the bottom 3 Å\n"
           "and falls to the noise (0.03-0.05 Hz per point) by 6-7 Å.",
           f"Data: {H5.name} (Zenodo 25105350), stored values at the nearest stored height; noise per point: the file's Noise/FrequencyShift.\n"
           "Placement: locate_molecule.locate on the current at 0-0.4 Å; atoms: data/copc_geometry/copc.xyz. No noise added, no seed.")
    return save(fig, "pipeline_1_data.png")


# --- 2: measuring without waiting -----------------------------------------------------------------
def figure_2():
    from fast_reader import DATA_PATH, MemoryReader
    from instrument import Instrument
    import fast_reader
    site = SITES["A"][1]
    runs = []
    with Instrument(seed=DYNAMICS_SEED) as inst:
        inst.start(*site)
        cal = inst.calibrate()
        for duration in (0.25, 0.5):
            col = inst.column(site[0], site[1], z_hi=10.0, duration=duration, direction="down")
            n = len(col.z_samples)
            runs.append(dict(duration=duration, col=col, readout=np.array(inst._drive[-n:]), t=np.array(inst._t[-n:])))
        settings = inst._world_sim.get_settings()
    print(f"  calibration: Q {cal.quality_factor:.0f} (true {settings.quality_factor:.0f}), stage τ {cal.tau_z * 1e3:.2f} ms "
          f"(true {settings.z_settling_tau_s * 1e3:.2f} ms), {cal.time_s:.2f} s")
    z_fine = np.linspace(0.0, 10.0, 401)
    with MemoryReader(DATA_PATH) as truth:
        def true_df(heights):
            return np.array([float(truth.point(site[0], site[1], max(float(v), 0.0))["FrequencyShift"]) for v in heights])
        curve = true_df(z_fine)
        for run in runs:
            col = run["col"]
            zs = np.clip(col.z_samples[1:], 0.0, 10.0)
            truth_at = true_df(zs)
            run.update(zs=zs, error=col.fit(zs) - truth_at, readout_error=run["readout"][1:] - truth_at,
                       sigma=col.fit.std(zs), at_bottom=float(col.fit(0.0)[0] - true_df([0.0])[0]))
            run["rms"], run["readout_rms"] = rms(run["error"]), rms(run["readout_error"])
            run["cover"] = float(np.mean(np.abs(run["error"]) <= 1.96 * run["sigma"]))
            print(f"  {run['duration']:.2f} s descent ({len(zs)} readings, {col.t_end - col.t_start:.3f} s with settling and holds): "
                  f"fit {run['rms']:.3f} Hz rms, {run['at_bottom']:+.3f} Hz at the closest plane, 95% band covers {run['cover']:.0%}; "
                  f"PLL readout at face value {run['readout_rms']:.3f} Hz rms")
    fast_reader._VOLUME_CACHE.clear()

    fig = new_figure(7.5, 6.0, subtitle_lines=2, footnote_lines=2)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.5, 1])
    top_axes, bottom_axes = [], []
    for k, run in enumerate(runs):
        col = run["col"]
        ax = fig.add_subplot(gs[0, k], sharey=top_axes[0] if top_axes else None)
        ax.plot(z_fine, curve, color=INK, lw=1.4, label="true frequency shift (stored volume)", zorder=2)
        ax.plot(col.z_samples, run["readout"], color=ORANGE, lw=1.0, marker="o", ms=2.2, mew=0, label="PLL readout at face value", zorder=3)
        fit, band = col.fit(z_fine), 1.96 * col.fit.std(z_fine)
        ax.fill_between(z_fine, fit - band, fit + band, color=BLUE, alpha=0.18, lw=0, label="95% band of the fit")
        ax.plot(z_fine, fit, color=BLUE, lw=1.3, label="equation (2) fit", zorder=4)
        ax.set_xlim(0, 10)
        ax.grid(True, axis="y")
        ax.set_xlabel("tip height z (Å)")
        ax.set_ylabel("frequency shift (Hz)" if k == 0 else "")
        ax.set_title(f"{'ab'[k]}  {run['duration']:.2f} s descent: the readout is off by {run['readout_rms']:.2f} Hz rms", loc="left")
        top_axes.append(ax)
        ax = fig.add_subplot(gs[1, k], sharey=bottom_axes[0] if bottom_axes else None)
        ax.fill_between(run["zs"], -1.96 * run["sigma"], 1.96 * run["sigma"], color=BLUE, alpha=0.18, lw=0)
        ax.axhline(0, color=AXIS, lw=0.8)
        ax.plot(run["zs"], run["error"], color=BLUE, lw=1.0, marker="o", ms=2.2, mew=0)
        ax.set_xlim(0, 10)
        ax.grid(True, axis="y")
        ax.set_xlabel("tip height z (Å)")
        ax.set_ylabel("fit - truth (Hz)" if k == 0 else "")
        ax.set_title(f"{'cd'[k]}  fit - truth: {run['rms']:.3f} Hz rms, {run['at_bottom']:+.3f} Hz at z = 0,\n"
                     f"inside its 95% band at {run['cover']:.0%} of the readings", loc="left")
        bottom_axes.append(ax)
    handles, labels = top_axes[0].get_legend_handles_labels()
    order = [0, 1, 3, 2]
    top_axes[1].legend([handles[i] for i in order], [labels[i] for i in order], loc="lower right")
    header(fig, "2  Measuring without waiting: the PLL lags, equation (2) does not",
           f"Two noisy 10 Å descents over the molecule centre ({site[0]:.2f}, {site[1]:.2f}) Å, through a fresh Instrument after start and calibrate\n"
           f"(Q {cal.quality_factor:,.0f} and stage τ {cal.tau_z * 1e3:.1f} ms, learned from readings in {cal.time_s:.2f} s). "
           "The fit also uses the phase and amplitude readings.",
           "Data: TipVoxel at its defaults (Q 3,000, τ 15 ms, PLL gains 8 Hz/rad and 300 Hz/(rad s)) on the stored volume; noise model 22 fm/√Hz at 5 K; "
           f"seed {DYNAMICS_SEED}.\nEach descent: 100 readings, 20 ms holds at top and bottom, no time weighting. Truth: the stored volume at the "
           "instrument's estimated heights.")
    return save(fig, "pipeline_2_dynamics.png")


# --- 3: what the headline run measured -------------------------------------------------------------
def time_split(record, policy):
    import strategies
    settle = 3.0 * record["calibrated_tau_s"]
    n_corner = record["info"]["n_corner_columns"]
    n_grid = record["n_positions"] - n_corner
    parts = dict(calibration=strategies.CALIBRATION_S,
                 grid_glide=n_grid * (policy.column_time_s(settle) - settle), grid_settle=n_grid * settle,
                 corner_glide=n_corner * (policy.extra_time_s(settle) - settle), corner_settle=n_corner * settle)
    total = sum(parts.values())
    if abs(total - record["time_s"]) > 1e-6 or abs(parts["grid_settle"] + parts["corner_settle"] - record["settle_s"]) > 1e-6:
        raise SystemExit(f"the time split ({total:.6f} s) does not add up to the record's time ({record['time_s']:.6f} s)")
    return parts, n_grid, n_corner, settle


def figure_3():
    import benchmark
    from locate_molecule import read_current
    record = json.loads(RUN.with_suffix(".json").read_text())
    saved = np.load(RUN.with_suffix(".npz"))
    if benchmark.run_key(CASE, SPEC, SEED) != RUN.name or record["settings"] != SPEC[1] or record["seed"] != SEED or record["case"] != CASE:
        raise SystemExit("the cached record is not the headline run")
    policy = benchmark.make_policy(SPEC)
    parts, n_grid, n_corner, settle = time_split(record, policy)
    print(f"  {record['time_s']:.2f} s: " + ", ".join(f"{k} {v:.2f} s" for k, v in parts.items()))
    current = read_current(H5, (0.0,))
    x, y = current["x"], current["y"]
    measured = saved["measured_xy"]
    grid, extra = measured[:n_grid], measured[n_grid:]

    fig = new_figure(7.5, 4.9, subtitle_lines=2, footnote_lines=2)
    outer = fig.add_gridspec(1, 2, width_ratios=[1, 1.1])
    ax = fig.add_subplot(outer[0, 0])
    show_map(ax, np.maximum(current["current"][:, :, 0] * 1e3, 0.5), x, y, FIELD, None, None, "current at the closest plane (pA, log scale)",
             norm=LogNorm(0.5, 100), ticks=[1, 10, 100])
    ax.plot(grid[:, 0], grid[:, 1], color="white", lw=0.4, alpha=0.45)
    ax.scatter(grid[:, 0], grid[:, 1], s=7, c="white", edgecolors=INK, linewidths=0.3, zorder=3)
    ax.scatter(extra[:, 0], extra[:, 1], s=11, c=ORANGE, edgecolors="white", linewidths=0.5, zorder=4)
    for cx in (x[0], x[-10]):
        for cy in (y[0], y[-10]):
            ax.add_patch(Rectangle((cx - 0.05, cy - 0.05), 1.0, 1.0, fill=False, ec=ORANGE, lw=0.9))
    ax.set_title(f"a  {n_grid} grid columns (white, 1 Å apart, serpentine)\nand {n_corner} corner columns (orange) for the substrate",
                 loc="left")

    right = outer[0, 1].subgridspec(2, 1, height_ratios=[0.55, 1.6])
    ax = fig.add_subplot(right[0])
    segments = [("calibration", parts["calibration"], YELLOW), ("grid columns", parts["grid_glide"], BLUE),
                ("grid settling", parts["grid_settle"], "#9dc8f7"), ("corner columns", parts["corner_glide"], ORANGE),
                ("corner settling", parts["corner_settle"], "#f8b896")]
    left = 0.0
    for name, value, colour in segments:
        ax.barh(0, value - 0.6, left=left + 0.3, height=0.8, color=colour, lw=0)
        if value > 12:
            ax.text(left + value / 2, 0, f"{value:.0f} s", ha="center", va="center", fontsize=7.5, color="white", weight="bold")
        left += value
    ax.set_xlim(0, record["time_s"])
    ax.set_ylim(-0.6, 0.6)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("simulated acquisition time (s)")
    ax.set_title(f"b  where the {record['time_s']:.1f} s went", loc="left")
    ax = fig.add_subplot(right[1])
    ax.axis("off")
    rows = [("calibration: noise, Q and stage τ", parts["calibration"], YELLOW),
            (f"{n_grid} grid columns, {SPEC[1]['duration']:.2f} s glide + holds", parts["grid_glide"], BLUE),
            (f"lateral settling, {n_grid} x {settle * 1e3:.1f} ms (3 τ)", parts["grid_settle"], "#9dc8f7"),
            (f"{n_corner} corner columns, 0.50 s glide + holds", parts["corner_glide"], ORANGE),
            (f"lateral settling, {n_corner} x {settle * 1e3:.1f} ms", parts["corner_settle"], "#f8b896")]
    for k, (text, value, colour) in enumerate(rows):
        yy = 0.94 - k * 0.12
        ax.add_patch(Rectangle((0.0, yy - 0.035), 0.035, 0.07, transform=ax.transAxes, color=colour, lw=0))
        ax.text(0.06, yy, text, va="center", fontsize=7.3, color=INK, transform=ax.transAxes)
        ax.text(1.0, yy, f"{value:.1f} s", va="center", ha="right", fontsize=7.3, color=INK, transform=ax.transAxes)
    ax.plot([0, 1], [0.32, 0.32], color=AXIS, lw=0.6, transform=ax.transAxes)
    ax.text(0.06, 0.26, "total", va="center", fontsize=7.3, color=INK, weight="bold", transform=ax.transAxes)
    ax.text(1.0, 0.26, f"{record['time_s']:.1f} s", va="center", ha="right", fontsize=7.3, color=INK, weight="bold", transform=ax.transAxes)
    ax.text(0.0, 0.15, f"{record['n_calls']:,} simulator calls; {record['time_s'] - record['settle_s']:.1f} s if lateral jumps are free\n"
                       "(the simulator's own rule). The real experiment took about\n19 h for its 38 constant-height images.",
            va="top", fontsize=7.2, color=INK2, linespacing=1.4, transform=ax.transAxes)
    header(fig, f"3  The {record['time_s']:.0f} s headline run: what was measured and where the time went",
           "Fitted columns on a uniform 1 Å grid (0.25 s each, a quarter of the time weighted to the upper heights),\n"
           f"plus {n_corner} longer columns in the four bare-gold corner squares that define the substrate curve.",
           f"Data: data/derived/benchmark/{RUN.name}.json and .npz (ModelledColumns, pitch 1 Å, 0.25 s, top_share 0.25; case '{CASE}', "
           f"seed {SEED}).\nTime split from the record's fields (calibrated τ, settling, positions) and the policy's own column times; "
           f"it adds up to the record's {record['time_s']:.6f} s.")
    return save(fig, "pipeline_3_acquisition.png")


# --- 4: the reconstruction ---------------------------------------------------------------------
def rebuild_headline(ref):
    """The headline run's estimate from its saved columns, as benchmark.rescore builds it, without writing anything."""
    import benchmark
    from strategies import Lattice
    saved = dict(np.load(RUN.with_suffix(".npz")))
    lattice = Lattice(ref.x, ref.y, ref.z, ref.corner_mask)
    policy = benchmark.make_policy(SPEC)
    policy.extra_curves, policy.extra_stds = list(saved["extra_curves"]), list(saved["extra_stds"])
    f0, stiffness, amplitude = saved["sensor"]
    instrument = SimpleNamespace(f0_hz=float(f0), stiffness_n_per_m=float(stiffness), amplitude_pm=float(amplitude))
    df, std, substrate, energy_std, info = policy.estimate(instrument, saved["xs"], saved["ys"], saved["values"], saved["stds"], lattice,
                                                           list(saved["corner_curves"]))
    energy = ref.score_energy(df, energy_std=energy_std, substrate_df=substrate)
    energy["substrate_part_mev"] = benchmark.substrate_part_mev(ref, substrate)
    return dict(df=df, std=std, substrate=substrate, energy_std=energy_std, info=info, energy=energy, saved=saved, policy=policy,
                instrument=instrument)


def energy_std_at_heights(est, ref, heights):
    """Stated 1-sigma of the molecule-specific energy at other heights: lateral_model.estimate_volume with that height's conversion row."""
    from lateral_model import estimate_volume
    from pes import Sensor, conversion_matrices
    ins, saved, policy = est["instrument"], est["saved"], est["policy"]
    sensor = Sensor(ins.f0_hz, ins.stiffness_n_per_m, ins.amplitude_pm / 100.0)
    _, to_energy, _, _ = conversion_matrices(sensor, float(ref.z[-1]))
    out = []
    for k in heights:
        _, _, _, sigma, _ = estimate_volume(saved["xs"], saved["ys"], saved["values"], saved["stds"], ref.x, ref.y, ref.z, ref.corner_mask,
                                            to_energy[k], policy.pitch, corner_values=np.array(policy.extra_curves),
                                            corner_stds=np.array(policy.extra_stds))
        out.append(sigma)
    return np.stack(out, axis=-1)


def figure_4():
    record = json.loads(RUN.with_suffix(".json").read_text())
    ref = load_reference()
    t0 = time.time()
    est = rebuild_headline(ref)
    got, cached = est["energy"]["rms_closest_plane_mev"], record["energy"]["rms_closest_plane_mev"]
    print(f"  rebuilt from the saved columns in {time.time() - t0:.1f} s: energy rms over the molecule mask at the closest plane "
          f"{got:.10f} meV, cached {cached:.10f} meV, difference {got - cached:+.2e}")
    if not abs(got - cached) <= 1e-6:
        raise SystemExit("the rebuilt estimate does not reproduce the cached record's energy rms; stopping")
    mismatched = [k for k, v in record["energy"].items() if abs(est["energy"][k] - v) > 1e-6]
    print(f"  all {len(record['energy'])} cached energy scores reproduced to 1e-6" if not mismatched else f"  differ: {mismatched}")
    recon = ref.molecule_energy(est["df"], est["substrate"])
    mask = ref.molecule_mask
    error0 = recon[:, :, 0] - ref.energy[:, :, 0]
    sigma0 = est["energy_std"]
    print(f"  error over the mask: rms {rms(error0[mask]):.3f}, offset {np.mean(error0[mask]):+.3f}, max |error| {np.max(np.abs(error0[mask])):.2f} meV; "
          f"stated 1-sigma median {np.median(sigma0[mask]):.2f} meV; |error| <= 1-sigma on {np.mean(np.abs(error0[mask]) <= sigma0[mask]):.0%} of the mask")
    picks = sorted({int(np.argmin(np.abs(ref.z - h))) for h in (0, 0.25, 0.5, 0.75, 1, 1.5, 2, 2.5, 3, 4, 5, 6, 7, 8, 9)})
    t0 = time.time()
    sigma_z = energy_std_at_heights(est, ref, picks)
    print(f"  stated 1-sigma at {len(picks)} heights in {time.time() - t0:.1f} s; at z = 0 it equals the estimate's own: "
          f"{np.allclose(sigma_z[:, :, 0], sigma0)}")

    fig = new_figure(7.5, 9.0, subtitle_lines=2, footnote_lines=3)
    gs = fig.add_gridspec(3, 3, height_ratios=[1, 1, 0.72])
    lo, hi = math.floor(min(ref.energy[:, :, 0].min(), recon[:, :, 0].min()) / 10) * 10, 10
    limit = math.ceil(np.max(np.abs(error0)))
    panels = [(gs[0, 0], "a  reference\nfull stored volume (19 h)", ref.energy[:, :, 0], FIELD, lo, hi, "energy (meV)"),
              (gs[0, 1], f"b  reconstruction\nfrom {record['time_s']:.0f} s of columns", recon[:, :, 0], FIELD, lo, hi, "energy (meV)"),
              (gs[0, 2], f"c  error, b - a\n{got:.2f} meV rms (mask)", error0, DIVERGING, -limit, limit, "error (meV)"),
              (gs[1, 0], f"d  stated 1-sigma, {np.median(sigma0[mask]):.1f} meV:\n3x the error, too wide", sigma0, SPREAD,
               math.floor(sigma0.min()), math.ceil(sigma0.max() * 4) / 4, "1-sigma (meV)")]
    for k, (cell, title, image, cmap, vmin, vmax, label) in enumerate(panels):
        ax = fig.add_subplot(cell)
        show_map(ax, image, ref.x, ref.y, cmap, vmin, vmax, label)
        ink = INK if k == 2 else "white"
        ax.contour(ref.x, ref.y, mask.astype(float), levels=[0.5], colors=[ink], linewidths=0.7)
        for tag, (_, (sx, sy)) in SITES.items():
            ax.text(sx, sy, tag, ha="center", va="center", fontsize=7.5, weight="bold", color=ink)
        ax.set_title(title, loc="left")
    colours = dict(zip(SITES, (BLUE, ORANGE, AQUA)))
    zs = ref.z[picks]
    ax = fig.add_subplot(gs[1, 1:3])
    for tag, (name, (sx, sy)) in SITES.items():
        iy, ix = ref.site(sx, sy)
        band = sigma_z[iy, ix]
        ax.fill_between(zs, recon[iy, ix, picks] - band, recon[iy, ix, picks] + band, color=colours[tag], alpha=0.15, lw=0)
        ax.plot(ref.z, recon[iy, ix], color=colours[tag], lw=1.4, label=f"{tag}  {name} ({ref.x[ix]:.1f}, {ref.y[iy]:.1f}) Å")
        ax.plot(ref.z, ref.energy[iy, ix], color=INK, lw=1.0, ls=(0, (4, 3)))
    ax.plot([], [], color=INK, lw=1.0, ls=(0, (4, 3)), label="reference (full volume)")
    ax.fill_between([], [], [], color=INK2, alpha=0.15, lw=0, label="stated ±1-sigma")
    ax.axhline(0, color=AXIS, lw=0.8)
    ax.set_xlim(0, 10)
    ax.grid(True, axis="y")
    ax.set_xlabel("height z (Å)")
    ax.set_ylabel("molecule-specific energy (meV)")
    ax.legend(loc="lower right")
    ax.set_title("e  energy against height: reconstruction (solid), reference (dashed)", loc="left")
    shared = None
    for k, (tag, (name, (sx, sy))) in enumerate(SITES.items()):
        iy, ix = ref.site(sx, sy)
        ax = fig.add_subplot(gs[2, k], sharey=shared)
        shared = shared or ax
        band = sigma_z[iy, ix]
        difference = recon[iy, ix] - ref.energy[iy, ix]
        ax.fill_between(zs, -band, band, color=colours[tag], alpha=0.15, lw=0)
        ax.axhline(0, color=AXIS, lw=0.8)
        ax.plot(ref.z, difference, color=colours[tag], lw=1.4)
        ax.set_xlim(0, 10)
        ax.set_xticks([0, 2, 4, 6, 8, 10])
        ax.grid(True, axis="y")
        ax.set_xlabel("height z (Å)")
        ax.set_ylabel("error, b - a (meV)" if k == 0 else "")
        ax.set_title(f"{'fgh'[k]}  site {tag}: {difference[0]:+.1f} meV at z = 0", loc="left")
        print(f"  site {tag} ({name}): reference {ref.energy[iy, ix, 0]:.1f}, reconstruction {recon[iy, ix, 0]:.1f} "
              f"± {sigma0[iy, ix]:.1f} meV at the closest plane; largest |error| over height {np.max(np.abs(difference)):.1f} meV")
    header(fig, f"4  The potential energy surface from {record['time_s']:.0f} s of columns, against the 19 h reference",
           "Molecule-specific energy (zero at 10 Å, bare-gold corners subtracted) at the closest plane, then against height at three sites.\n"
           f"One fixed conversion turns both frequency-shift volumes into energy. Molecule mask: outlined, {mask.sum():,} pixels.",
           f"Data: rebuilt from data/derived/benchmark/{RUN.name}.npz as benchmark.rescore does (case '{CASE}', seed {SEED});\n"
           f"reference: data/derived/reference.npz. Rms over the mask {got:.6f} meV; the cached record's {cached:.6f} meV "
           f"(difference {abs(got - cached):.1e}). Offset {np.mean(error0[mask]):+.2f} meV.\n"
           f"Bands (shaded, ±1-sigma): lateral_model.estimate_volume with each height's conversion row, at {len(picks)} heights.")
    return save(fig, "pipeline_4_reconstruction.png")


# --- 5: the apex ---------------------------------------------------------------------------------
def figure_5():
    d = np.load(DECOMPOSITION / "real.npz")
    summary = json.loads((DECOMPOSITION / "real.json").read_text())
    x, y, mask = d["x"].astype(float), d["y"].astype(float), d["mask"]
    hypotheses = [("plain", "(i) plain split"), ("point_body", "(ii) point = tip body"), ("co", "(iii) CO + metal (best)"),
                  ("point_apex", "(iv) point = apex")]
    maps = np.stack([d[f"apex_f_{key}"].astype(float) for key, _ in hypotheses])
    spread = maps.max(axis=0) - maps.min(axis=0)
    median, p90 = float(np.median(spread[mask])), float(np.percentile(spread[mask], 90))
    stated = summary["spread"]["pixel_width_f_median"]
    print(f"  spread of (i)-(iv) at the force minimum: median {median:.3f} meV per pixel (real.json {stated:.3f}), 90th percentile {p90:.2f}")
    if abs(median - stated) > 1e-3:
        raise SystemExit("the spread does not reproduce real.json")
    acquisition = {label: rms(d[f"fast_163s_apex_f_{key}"][mask].astype(float) - d[f"apex_f_{key}"][mask].astype(float))
                   for key, label in hypotheses if key != "co"}
    print("  163 s run minus full volume, rms per pixel: " + ", ".join(f"{k.split()[0]} {v:.1f}" for k, v in acquisition.items()) + " meV "
          "((iii) left out: its best grid point differs between the two)")

    fig = new_figure(7.5, 6.6, subtitle_lines=2, footnote_lines=2)
    outer = fig.add_gridspec(2, 1, height_ratios=[1, 1.25])
    row1, row2 = outer[0].subgridspec(1, 4), outer[1].subgridspec(1, 2)
    lo, hi = math.floor(np.min(maps[:, mask]) / 10) * 10, math.ceil(np.max(maps[:, mask]) / 10) * 10
    top = []
    for k, ((key, label), image) in enumerate(zip(hypotheses, maps)):
        ax = fig.add_subplot(row1[k])
        im = show_map(ax, image, x, y, FIELD, lo, hi, "", mask=mask, colorbar=False)
        ax.set_title(f"{'abcd'[k]}  {label}\nmedian {np.median(image[mask]):+.0f} meV", loc="left", fontsize=7.8)
        ax.set_xticks([0, 10, 20])
        ax.set_yticks([0, 10, 20])
        if k:
            ax.set_ylabel("")
            ax.set_yticklabels([])
        top.append(ax)
    add_colorbar(fig, im, top, "apex energy (meV)", shrink=0.9)
    ax = fig.add_subplot(row2[0])
    show_map(ax, spread, x, y, SPREAD, 0, math.ceil(np.percentile(spread[mask], 99) / 10) * 10, "deepest - shallowest (meV)", mask=mask)
    ax.set_title("e  spread between a-d, per pixel", loc="left")
    ax = fig.add_subplot(row2[1])
    ax.hist(spread[mask], bins=np.arange(0, np.max(spread[mask]) + 4, 4), color=BLUE, edgecolor="white", linewidth=0.6)
    top_count = ax.get_ylim()[1]
    worst, best = max(acquisition.values()), min(acquisition.values())
    ax.axvspan(0, worst, color=ORANGE, alpha=0.18, lw=0)
    ax.axvline(median, color=INK2, lw=1.2, ls=(0, (6, 4)))
    ax.text(median + 2, top_count * 0.97, f"median spread\n{median:.0f} meV", va="top", fontsize=7.2, color=INK)
    ax.set_xlabel("spread per pixel (meV)")
    ax.set_ylabel("pixels in the molecule mask")
    ax.grid(True, axis="y")
    ax.set_xlim(0, None)
    ax.set_title(f"f  spread per pixel, and the 163 s run's apex\nerror per pixel (shaded): {best:.1f}-{worst:.1f} meV rms", loc="left")
    header(fig, "5  The apex at the force minimum under four labelled hypotheses",
           "The data cannot say how much of the on-axis r$^{-6}$ source is apex and how much tip body. The choice moves the apex by\n"
           f"{median:.0f} meV per pixel (median; 90th percentile {p90:.0f} meV). Gate 3 is not met and no band is validated.",
           "Data: data/derived/decomposition/real.npz and real.json (decompose.py on the full stored volume, placement from the stored current;\n"
           "the 163 s run is seed 1 plus a 48 s current survey; its error is for (i), (ii) and (iv)). Gray: outside the molecule mask.")
    return save(fig, "pipeline_5_apex.png")


# --- 6: the energy in three dimensions -------------------------------------------------------------
SHELLS = {-10.0: (2 / 6, 0.18), -20.0: (1.5 / 6, 0.26), -50.0: (1 / 6, 0.36), -90.0: (0.0, 0.6)}   # meV: (place on DIVERGING, opacity)
VIEW = dict(elev=40, azim=-60)
STRETCH = 2.0   # heights drawn at this multiple of the lateral scale


def shell_heights(energy, z, level):
    """Highest tip height at which energy [y, x, z] crosses `level` in each column, linear in z; nan where it stays above."""
    below = energy < level
    top = np.clip(energy.shape[2] - 1 - np.argmax(below[:, :, ::-1], axis=2), 0, energy.shape[2] - 2)
    e0 = np.take_along_axis(energy, top[:, :, None], axis=2)[:, :, 0]
    e1 = np.take_along_axis(energy, top[:, :, None] + 1, axis=2)[:, :, 0]
    frac = np.clip((level - e0) / np.where(e1 != e0, e1 - e0, 1.0), 0.0, 1.0)
    return np.where(below.any(axis=2), z[top] + frac * (z[top + 1] - z[top]), np.nan)


def shell_quads(x, y, height, stride):
    """A height field as quadrilaterals (n, 4, 3) every `stride` pixels, counter-clockwise seen from above. The shell meets
    z = 0 at its rim, so the empty pixels next to it are set to 0; quads with a corner still empty are dropped."""
    xx, yy = np.meshgrid(x[::stride], y[::stride])
    h = height[::stride, ::stride].copy()
    padded = np.pad(np.isfinite(h), 1)
    near = np.zeros_like(padded[1:-1, 1:-1])
    for dy in range(3):
        for dx in range(3):
            near |= padded[dy:dy + h.shape[0], dx:dx + h.shape[1]]
    h[near & np.isnan(h)] = 0.0
    lo, hi = slice(None, -1), slice(1, None)
    quads = np.stack([np.stack([xx[c], yy[c], h[c]], axis=-1) for c in ((lo, lo), (lo, hi), (hi, hi), (hi, lo))], axis=2)
    return quads[np.isfinite(quads[..., 2]).all(axis=2)]


def draw_shells(ax, energy, x, y, z, placement, stride=2):
    """Drawn bottom up with no depth sorting between artists: the molecule and each shell's rim on the closest plane, then
    all shells in one collection (sorted face by face). Everything but the Co marker, drawn last, lies on or above what precedes it."""
    ax.computed_zorder = False
    elements, xy, bonds = molecule_atoms(placement)
    ax.add_collection3d(Line3DCollection([[(*xy[i], 0.0), (*xy[j], 0.0)] for i, j in bonds], colors=INK2, linewidths=0.7, zorder=1))
    size = {"N": 11, "C": 8, "H": 4}
    for element in ("H", "C", "N"):
        pick = elements == element
        ax.scatter(xy[pick, 0], xy[pick, 1], 0.0, s=size[element], c="white", edgecolors=INK, linewidths=0.35, depthshade=False, zorder=1.5)
    ax.plot([0, 20, 20, 0, 0], [0, 0, 20, 20, 0], 0.0, color=INK2, lw=0.6, ls=(0, (3, 3)), zorder=1.6)
    quads, colours, heights = [], [], {}
    for level, (place, alpha) in SHELLS.items():
        heights[level] = shell_heights(energy, z, level)
        q = shell_quads(x, y, heights[level], stride)
        quads.append(q)
        colours.append(np.tile(to_rgba(DIVERGING(place), alpha), (len(q), 1)))
        ax.contour(x[::stride], y[::stride], energy[::stride, ::stride, 0], levels=[level], colors=[DIVERGING(place)], linewidths=0.6,
                   linestyles="solid", offset=0.0, zdir="z", zorder=1.7)
    ax.add_collection3d(Poly3DCollection(np.concatenate(quads), facecolors=np.concatenate(colours), linewidths=0, shade=True,
                                         lightsource=LightSource(azdeg=315, altdeg=50), zorder=2))
    pick = elements == "Co"
    ax.scatter(xy[pick, 0], xy[pick, 1], 0.0, s=30, c=MAGENTA, edgecolors=INK, linewidths=0.5, depthshade=False, zorder=3)
    ax.set_xlim(0, 20)
    ax.set_ylim(0, 20)
    ax.set_zlim(0.0, 3.8)
    ax.set_box_aspect((20, 20, STRETCH * 3.8))
    ax.set_xticks([0, 5, 10, 15, 20])
    ax.set_yticks([0, 5, 10, 15, 20])
    ax.set_zticks([0, 1, 2, 3])
    ax.set_xlabel("x (Å)", labelpad=-3)
    ax.set_ylabel("y (Å)", labelpad=-3)
    ax.set_zlabel("tip height z (Å)", labelpad=-7)
    ax.tick_params(pad=-1)
    ax.view_init(**VIEW)
    return heights


def figure_6():
    from locate_molecule import DEFAULT_GAP
    record = json.loads(RUN.with_suffix(".json").read_text())
    placement = json.loads((DECOMPOSITION / "real.json").read_text())["placement"]
    ref = load_reference()
    est = rebuild_headline(ref)
    got, cached = est["energy"]["rms_closest_plane_mev"], record["energy"]["rms_closest_plane_mev"]
    if not abs(got - cached) <= 1e-6:
        raise SystemExit("the rebuilt estimate does not reproduce the cached record's energy rms; stopping")
    volumes = dict(a=ref.energy.astype(float), b=ref.molecule_energy(est["df"], est["substrate"]))
    missed = [(tag, level) for tag, volume in volumes.items() for level in SHELLS if not np.any(volume < level)]
    if missed:
        raise SystemExit(f"no shell at {missed}; the subtitle assumes both panels reach every level")
    print(f"  deepest energy: a {volumes['a'].min():.2f}, b {volumes['b'].min():.2f} meV")
    xx, yy = np.meshgrid(ref.x, ref.y)
    near_co = np.hypot(xx - placement["x"], yy - placement["y"]) <= 3.0

    fig = new_figure(7.5, 5.7, subtitle_lines=3, footnote_lines=7)
    gs = fig.add_gridspec(1, 4, width_ratios=[1, 0.1, 1, 0.1])
    titles = dict(a="a  reference\nfull stored volume (19 h)", b=f"b  reconstruction\nfrom {record['time_s']:.0f} s of columns")
    heights, twice = {}, {}
    for k, (tag, volume) in enumerate(volumes.items()):
        ax = fig.add_subplot(gs[0, 2 * k], projection="3d")
        heights[tag] = draw_shells(ax, volume, ref.x, ref.y, ref.z, placement)
        ax.set_title(titles[tag], loc="left")
        for level in SHELLS:
            below = volume < level
            twice[tag, level] = (int(np.sum(np.count_nonzero(np.diff(below, axis=2), axis=2) > 1)), int(np.sum(below.any(axis=2))))
    handles = [Patch(facecolor=to_rgba(DIVERGING(place), alpha), edgecolor=DIVERGING(place), linewidth=0.6, label=f"{level:g} meV")
               for level, (place, alpha) in SHELLS.items()]
    fig.axes[0].legend(handles=handles, loc="upper left", bbox_to_anchor=(0.0, 0.92))
    means, spreads, nears, overlaps = [], [], [], []
    for level in SHELLS:
        a, b = heights["a"][level], heights["b"][level]
        both = np.isfinite(a) & np.isfinite(b)
        means.append(float(np.mean(b[both] - a[both])))
        spreads.append(rms(b[both] - a[both]))
        nears.append(float(np.mean(b[both & near_co] - a[both & near_co])))
        overlaps.append(both.sum() / (np.isfinite(a) | np.isfinite(b)).sum())
        print(f"  {level:g} meV: columns a {twice['a', level][1]} ({twice['a', level][0]} cross more than once), b {twice['b', level][1]} "
              f"({twice['b', level][0]}); highest a {np.nanmax(a):.2f}, b {np.nanmax(b):.2f} Å; b - a over {both.sum()} shared columns: "
              f"mean {means[-1]:+.3f}, rms {spreads[-1]:.3f} Å, within 3 Å of the Co {nears[-1]:+.3f} Å; overlap {overlaps[-1]:.3f}")
    if not (max(means + nears) < 0 or min(means + nears) > 0):
        raise SystemExit("b - a changes sign between the summaries; the subtitle needs rewording")
    deepest = min(SHELLS)
    inside = {tag: np.isfinite(heights[tag][deepest]) for tag in heights}
    centre = {tag: math.hypot(xx[m].mean() - placement["x"], yy[m].mean() - placement["y"]) for tag, m in inside.items()}
    change = inside["b"].sum() / inside["a"].sum() - 1
    crossed = [level for level in SHELLS if twice["a", level][0] or twice["b", level][0]]
    clean = [f"{level:g}" for level in SHELLS if level not in crossed]
    folds = [f"at {level:g} meV, {twice['a', level][0]:,} of {twice['a', level][1]:,} in a and {twice['b', level][0]:,} of {twice['b', level][1]:,} "
             "in b" for level in crossed]
    if clean:
        folds.append(f"none at {', '.join(clean[:-1])} or {clean[-1]} meV" if len(clean) > 1 else f"none at {clean[0]} meV")
    side, size = "lower" if means[0] < 0 else "higher", "smaller" if change < 0 else "larger"
    subtitle = ("Each shell is the highest tip height, over each pixel, at which the molecule-specific energy falls to its level.\n"
                f"b's shells lie {side}: by {min(map(abs, means)):.2f}-{max(map(abs, means)):.2f} Å on average over each shared footprint "
                f"(rms {min(spreads):.2f}-{max(spreads):.2f} Å), and within 3 Å of the Co by\n{' / '.join(f'{abs(v):.2f}' for v in nears)} Å at "
                f"{' / '.join(f'{level:g}' for level in SHELLS)} meV. Footprints overlap by {min(overlaps) * 100:.0f}-{max(overlaps):.0%}; "
                f"b's {deepest:g} meV one is {abs(change):.0%} {size}.")
    footnote = ("Energy: molecule-specific (zero at 10 Å, bare-gold corners subtracted). "
                "a: the reference PES, the full stored volume converted by reference.py\n"
                f"(data/derived/reference.npz); b: rebuilt from data/derived/benchmark/{RUN.name}.npz as in figure 4. "
                "Overlap: shared columns over either's.\n"
                f"Shells on a 0.2 Å grid, heights at {STRETCH:g}x the lateral scale. "
                "z = 0 is the closest measured plane (dashed); each shell's rim is drawn on it,\n"
                f"and each shell is closed down to it over one grid step. The {deepest:g} meV footprint is centred {centre['a']:.1f} Å (a) and "
                f"{centre['b']:.1f} Å (b) from the Co.\nColumns crossing a level twice (the upper crossing is drawn): {'; '.join(folds)}.\n"
                f"Molecule placed as in real.json (Co, magenta, at {placement['x']:.2f}, {placement['y']:.2f} Å, {placement['angle_deg']:.1f}°), "
                f"drawn on z = 0; it is assumed, not measured, to lie {DEFAULT_GAP:g} Å below it\n(locate_molecule.DEFAULT_GAP). "
                f"Deepest energy: a {volumes['a'].min():.1f}, b {volumes['b'].min():.1f} meV, so both panels reach all four levels.")
    header(fig, "6  The potential energy surface in three dimensions, over the molecule", subtitle, footnote)
    return save(fig, "pipeline_6_energy_3d.png")


FIGURES = {0: figure_0, 1: figure_1, 2: figure_2, 3: figure_3, 4: figure_4, 5: figure_5, 6: figure_6}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", type=int, nargs="+", choices=sorted(FIGURES), help="figures to draw (default: all)")
    args = parser.parse_args(argv)
    start = time.time()
    for number in args.only or sorted(FIGURES):
        t0 = time.time()
        print(f"figure {number}")
        FIGURES[number]()
        print(f"  {time.time() - t0:.1f} s, peak memory so far {peak_mb():.0f} MB")
    print(f"done in {time.time() - start:.1f} s, peak memory {peak_mb():.0f} MB")


if __name__ == "__main__":
    main()
