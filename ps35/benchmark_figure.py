"""Figures of the benchmark: error against acquisition time.

Small multiples, one quantity per row and never two scales in one panel: the top row is the
frequency-shift error at unmeasured positions, the bottom row the energy error at the closest
plane. Colour says which method (blue: fitted columns; orange: step and wait); marker shape
says how the time was allocated (circle: plain; diamond: weighted to the upper heights). The
two colours pass the colour-vision checks of the charting guide we follow; every number drawn
is also in the table that benchmark.py prints.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator  # noqa: E402

INK, INK_2, GRID, AXIS, SURFACE = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#ffffff"
BLUE, ORANGE = "#257de0", "#f47230"
SERIES = {  # method -> (colour, marker)
    "fitted columns": (BLUE, "o"),
    "fitted columns, weighted": (BLUE, "D"),
    "step and wait": (ORANGE, "o"),
    "step and wait, weighted": (ORANGE, "D"),
}
ROWS = (("frequency shift", "Frequency-shift error (Hz)\nat unmeasured positions", (0.03, 0.05, 0.1, 0.2)),
        ("energy", "Energy error (meV)\nclosest plane, over the molecule", (3, 5, 10, 20)))
TIME_TICKS = (30, 100, 300, 1000, 3000, 10000)


def _value(record, metric):
    return record["df"]["rms_hz"] if metric == "frequency shift" else record["energy"]["rms_closest_plane_mev"]


def _plain(v, _pos=None):
    return f"{v:,.0f}" if v >= 1 else f"{v:g}"


def _panels(records, findings, columns, title, subtitle, path):
    """columns: list of (panel title, case, pitch)."""
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 9, "axes.unicode_minus": False})
    fig, axes = plt.subplots(2, len(columns), figsize=(3.55 * len(columns), 6.4), sharex=True, sharey="row", squeeze=False)
    fig.patch.set_facecolor(SURFACE)
    for row, (metric, ylabel, yticks) in enumerate(ROWS):
        for col, (panel, case, pitch) in enumerate(columns):
            ax = axes[row][col]
            ax.set_facecolor(SURFACE)
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.grid(True, which="major", color=GRID, linewidth=0.6)
            ax.set_axisbelow(True)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            for side in ("left", "bottom"):
                ax.spines[side].set_color(AXIS)
            ax.tick_params(colors=INK_2, length=0, labelsize=8)
            rows = [r for r in records if r["case"] == case and r["pitch"] == pitch]
            # the reference line of the panel: one per panel, named and numbered
            if metric == "frequency shift":
                level = findings["floors"][f"{pitch:g}"]["frequency shift"]
                label = f"exact values on this grid: {level:.3f} Hz"
            else:
                level = findings["organizers_baseline_mev"]
                label = f"organizers' pipeline on the full volume: {level:.1f} meV"
            ax.axhline(level, color=INK_2, linewidth=1.5, dashes=(6, 4), zorder=1.5)
            ax.annotate(label, xy=(0.0, level), xycoords=("axes fraction", "data"), xytext=(2, -4), textcoords="offset points",
                        ha="left", va="top", fontsize=7.5, color=INK_2)
            for method, (colour, marker) in SERIES.items():
                points = sorted((r["time_s"], _value(r, metric)) for r in rows if r["method"] == method)
                if points:
                    ax.plot(*zip(*points), color=colour, linewidth=2, marker=marker, markersize=7.5 if marker == "o" else 6.5,
                            markeredgecolor=SURFACE, markeredgewidth=1.6, solid_capstyle="round", solid_joinstyle="round", zorder=3)
            # a run with the conventional method's default wait, where there is one: a single labelled point
            for r in rows:
                if r["method"].startswith("step and wait (") and metric == "frequency shift":
                    ax.plot([r["time_s"]], [_value(r, metric)], marker="o", markersize=7.5, markerfacecolor=SURFACE, markeredgecolor=ORANGE,
                            markeredgewidth=1.8, linestyle="none", zorder=3)
                    ax.annotate("default 100 ms wait", xy=(r["time_s"], _value(r, metric)), xytext=(6, 5), textcoords="offset points",
                                fontsize=7.5, color=INK_2, ha="left", va="bottom")
            ax.xaxis.set_major_locator(FixedLocator(TIME_TICKS))
            ax.xaxis.set_major_formatter(FuncFormatter(_plain))
            ax.xaxis.set_minor_locator(NullLocator())
            ax.yaxis.set_major_locator(FixedLocator(yticks))
            ax.yaxis.set_major_formatter(FuncFormatter(_plain))
            ax.yaxis.set_minor_locator(NullLocator())
            if row == 0:
                ax.set_title(panel, fontsize=9.5, color=INK, loc="left", pad=8)
            if row == 1:
                ax.set_xlabel("Acquisition time (s)", color=INK_2, fontsize=8.5)
            if col == 0:
                ax.set_ylabel(ylabel, color=INK_2, fontsize=8.5)
        values = [_value(r, metric) for r in records if any(r["case"] == c and r["pitch"] == p for _, c, p in columns)]
        low, high = min(values + [yticks[0]]), max(values + [yticks[-1]])
        axes[row][0].set_ylim(low / 1.25, high * 1.15)
    times = [r["time_s"] for r in records if any(r["case"] == c and r["pitch"] == p for _, c, p in columns)]
    axes[0][0].set_xlim(min(times) / 1.4, max(times) * 1.4)
    handles = [Line2D([0], [0], color=colour, linewidth=2, marker=marker, markersize=7 if marker == "o" else 6, markeredgecolor=SURFACE,
                      markeredgewidth=1.4, label=method) for method, (colour, marker) in SERIES.items()]
    legend = fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.055, 0.915), ncol=4, frameon=False, fontsize=8.5, handlelength=2.6,
                        columnspacing=2.0)
    for text in legend.get_texts():
        text.set_color(INK)
    fig.text(0.055, 0.972, title, fontsize=11.5, color=INK, ha="left", va="top", fontweight="semibold")
    fig.text(0.055, 0.938, subtitle, fontsize=8.5, color=INK_2, ha="left", va="top")
    fig.subplots_adjust(left=0.085, right=0.985, top=0.82, bottom=0.085, wspace=0.08, hspace=0.12)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, facecolor=SURFACE)
    plt.close(fig)
    return path


def make_figure(records, findings, path):
    """Two figures: the headline case on every grid, and the three noise cases on the 1 A grid. Returns their paths."""
    path, paths = Path(path), []
    case = "simulator default"
    pitches = sorted({r["pitch"] for r in records if r["case"] == case}, reverse=True)
    if pitches:
        counts = {p: max(r["n_positions"] for r in records if r["case"] == case and r["pitch"] == p) for p in pitches}
        columns = [(f"{p:g} Å grid, {counts[p]:,} columns", case, p) for p in pitches]
        paths.append(_panels(records, findings, columns, "The same grids measured two ways: error against acquisition time",
                             "Simulator default (Q 3,000). Each point is one run; lower and further left is better. "
                             "Weighted: half of each column's time allocated in proportion to height.", path))
    cases = [c for c in findings["cases"] if any(r["case"] == c and r["pitch"] == 1.0 for r in records)]
    if len(cases) > 1:
        columns = [(f"{c}: {findings['cases'][c]['note'].replace('rtHz', '√Hz')}", c, 1.0) for c in cases]
        paths.append(_panels(records, findings, columns, "Three noise cases on the 1 Å grid: error against acquisition time",
                             "Each point is one run; lower and further left is better. "
                             "Weighted: half of each column's time allocated in proportion to height.",
                             path.with_name(path.stem + "_cases" + path.suffix)))
    return paths
