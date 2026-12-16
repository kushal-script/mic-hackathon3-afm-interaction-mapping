"""Figures of the benchmark: error against acquisition time.

Small multiples, one quantity per row and never two scales in one panel: the top row is the
frequency-shift error at unmeasured positions, the bottom row the energy error at the closest
plane. Colour says which method (blue: fitted columns; orange: step and wait; aqua: fitted
columns combined by the lateral model); marker shape says how the time was allocated (circle:
plain; diamond: weighted to the upper heights; square: the lateral model's own setting). The
colours pass the colour-vision checks of the charting guide we follow; every number drawn
is also in the table that benchmark.py prints.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator  # noqa: E402

INK, INK_2, GRID, AXIS, SURFACE = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#ffffff"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
SERIES = {  # method -> (colour, marker)
    "fitted columns": (BLUE, "o"),
    "fitted columns, weighted": (BLUE, "D"),
    "step and wait": (ORANGE, "o"),
    "step and wait, weighted": (ORANGE, "D"),
    "columns with lateral model": (AQUA, "s"),
}
ROWS = (("frequency shift", "Frequency-shift error (Hz)\nat unmeasured positions", (0.03, 0.05, 0.1, 0.2)),
        ("energy", "Energy error (meV)\nclosest plane, over the molecule", (2, 3, 5, 10, 20)))
TIME_TICKS, TIME_MINOR = (100, 1000, 10000), (30, 300, 3000)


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
            ax.grid(True, which="both", color=GRID, linewidth=0.6)
            ax.set_axisbelow(True)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            for side in ("left", "bottom"):
                ax.spines[side].set_color(AXIS)
            ax.tick_params(which="both", colors=INK_2, length=0, labelsize=8)
            rows = [r for r in records if r["case"] == case and r["pitch"] == pitch]
            # the reference line of the panel: one per panel, named and numbered
            if metric == "frequency shift":
                level = findings["floors"][f"{pitch:g}"]["frequency shift"]
                label = f"dashed: exact values on this grid, {level:.3f} Hz"
            else:
                level = findings["organizers_baseline_mev"]
                label = f"dashed: organizers' pipeline on the full volume, {level:.1f} meV"
            ax.axhline(level, color=INK_2, linewidth=1.5, dashes=(6, 4), zorder=1.5)
            ax.text(0.0, 1.02, label, transform=ax.transAxes, ha="left", va="bottom", fontsize=7.5, color=INK_2)  # above the panel, clear of the data
            for method, (colour, marker) in SERIES.items():
                points = sorted((r["time_s"], _value(r, metric)) for r in rows if r["method"] == method)
                if points:
                    ax.plot(*zip(*points), color=colour, linewidth=2, marker=marker, markersize=7.5 if marker == "o" else 6.5 if marker == "D" else 7.0,
                            markeredgecolor=SURFACE, markeredgewidth=1.6, solid_capstyle="round", solid_joinstyle="round", zorder=3)
            # a run with the conventional method's default wait, where there is one: a single labelled point
            for r in rows:
                if r["method"].startswith("step and wait (") and metric == "frequency shift":
                    ax.plot([r["time_s"]], [_value(r, metric)], marker="o", markersize=7.5, markerfacecolor=SURFACE, markeredgecolor=ORANGE,
                            markeredgewidth=1.8, linestyle="none", zorder=3)
                    ax.annotate("100 ms wait", xy=(r["time_s"], _value(r, metric)), xytext=(0, 7), textcoords="offset points",
                                fontsize=7.5, color=INK_2, ha="center", va="bottom")
            ax.xaxis.set_major_locator(FixedLocator(TIME_TICKS))
            ax.xaxis.set_major_formatter(FuncFormatter(_plain))
            ax.xaxis.set_minor_locator(FixedLocator(TIME_MINOR))
            ax.xaxis.set_minor_formatter(FuncFormatter(lambda v, _pos=None: ""))
            ax.yaxis.set_major_locator(FixedLocator(yticks))
            ax.yaxis.set_major_formatter(FuncFormatter(_plain))
            ax.yaxis.set_minor_locator(NullLocator())
            if row == 0:
                ax.set_title(panel, fontsize=9.5, color=INK, loc="left", pad=20)
            if row == 1:
                ax.set_xlabel("Acquisition time (s)", color=INK_2, fontsize=8.5)
            if col == 0:
                ax.set_ylabel(ylabel, color=INK_2, fontsize=8.5)
        values = [_value(r, metric) for r in records if any(r["case"] == c and r["pitch"] == p for _, c, p in columns)]
        low, high = min(values + [yticks[0]]), max(values + [yticks[-1]])
        axes[row][0].set_ylim(low / 1.25, high * 1.15)
    times = [r["time_s"] for r in records if any(r["case"] == c and r["pitch"] == p for _, c, p in columns)]
    axes[0][0].set_xlim(min(times) / 1.4, max(times) * 1.4)
    present = {r["method"] for r in records if any(r["case"] == c and r["pitch"] == p for _, c, p in columns)}
    handles = [Line2D([0], [0], color=colour, linewidth=2, marker=marker, markersize=7 if marker == "o" else 6, markeredgecolor=SURFACE,
                      markeredgewidth=1.4, label=method) for method, (colour, marker) in SERIES.items() if method in present]
    legend = fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.055, 0.915), ncol=5, frameon=False, fontsize=8.5, handlelength=2.6,
                        columnspacing=1.6)
    for text in legend.get_texts():
        text.set_color(INK)
    fig.text(0.055, 0.972, title, fontsize=11.5, color=INK, ha="left", va="top", fontweight="bold")
    fig.text(0.055, 0.938, subtitle, fontsize=8.5, color=INK_2, ha="left", va="top")
    fig.subplots_adjust(left=0.085, right=0.985, top=0.80, bottom=0.085, wspace=0.08, hspace=0.17)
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


# --- robustness (added 16 Dec; revised after the reviews the same day) -------------------------
ROBUSTNESS_LAYOUT = (  # rows of panels: (row title, cases); a drift panel also shows its uncorrected runs, hollow
    ("Sensor noise and damping", ("simulator default", "published Q", "quiet sensor", "noisy sensor")),
    ("Feedback loop and drift", ("slow PLL", "fast PLL", "published drift", "60x drift")),
    ("Other volumes (own reference);\nlateral drift", ("twin sphere", "twin pyramid", "twin pyramid tail", "lateral drift, uncorrected")),
)
UNCORRECTED = {"published drift": "published drift, uncorrected", "60x drift": "60x drift, uncorrected"}
HOLLOW_ONLY = ("lateral drift, uncorrected",)   # a panel of untracked runs alone: drawn hollow, like the other untracked runs
PANEL_TITLES = {
    "simulator default": "Simulator default\nQ 3,000, 22 fm/√Hz", "published Q": "Published Q\nQ 10,000, 22 fm/√Hz",
    "quiet sensor": "Quiet sensor\nQ 3,000, 5.5 fm/√Hz", "noisy sensor": "Noisy sensor\nQ 3,000, 62 fm/√Hz",
    "slow PLL": "PLL gains halved (tests step and wait only)\nQ 3,000; step and wait at 100 ms and 50 ms", "fast PLL": "PLL gains doubled (tests step and wait only)\nQ 3,000; step and wait at 35 ms and 50 ms",
    "published drift": "Drift 30 pm/h (24 lateral, 18 down)\nQ 10,000; tracked (filled), not (hollow)",
    "60x drift": "Drift 60 × 30 pm/h, tracked (filled)\nnot tracked (hollow; △ off scale)",
    "twin sphere": "Generated: sphere tip body\nQ 3,000, 22 fm/√Hz", "twin pyramid": "Generated: pyramid tip, dipole\nQ 3,000, 22 fm/√Hz",
    "twin pyramid tail": "Generated: pyramid, apex tail kept\nQ 3,000, 22 fm/√Hz",
    "lateral drift, uncorrected": "Drift 30 pm/h, all lateral (+y)\nQ 10,000; not tracked (hollow)",
}


def _seed_range(r):
    values = [v["energy"] for v in r.get("per_seed", {}).values()]
    return (min(values), max(values)) if len(values) > 1 else None


def make_robustness_figure(rows_by_case, findings, path):
    """Energy error at the closest plane against acquisition time, one panel per case (benchmark.robustness_rows gives the
    rows: one per setting, its scores the mean over the seeds run, relabelled so that "step and wait" is the run at the
    case's fair wait). Same colours and markers as the other figures; step and wait at the standard 50 ms wait, where that
    is not its fair wait, is drawn hollow and dotted; a thin vertical bar is the range over the seeds. Untracked drift runs
    are hollow; those beyond the row's scale (60x drift without tracking, 30 to 7,000 meV) are marked at the top edge.
    The dashed line is the organizers' pipeline on the full volume of that panel (the real one, or the twin's own).
    Each row has its own energy scale."""
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 9, "axes.unicode_minus": False})
    ncols = max(len(cases) for _, cases in ROBUSTNESS_LAYOUT)
    fig, axes = plt.subplots(len(ROBUSTNESS_LAYOUT), ncols, figsize=(3.3 * ncols, 3.15 * len(ROBUSTNESS_LAYOUT) + 1.3), sharex=True, sharey="row", squeeze=False)
    fig.patch.set_facecolor(SURFACE)
    every = [r for rows in rows_by_case.values() for r in rows]
    real_baseline = findings["organizers_baseline_mev"]
    present = set()
    for row, (row_title, cases) in enumerate(ROBUSTNESS_LAYOUT):
        # the row's scale: every filled run and the untracked runs that stay in range (the published drift's), and the baselines
        in_scale = [_value(r, "energy") for c in cases for r in rows_by_case.get(c, [])]
        in_scale += [_value(r, "energy") for c in cases if UNCORRECTED.get(c) == "published drift, uncorrected" for r in rows_by_case.get(UNCORRECTED[c], [])]
        for r in (r for c in cases for r in rows_by_case.get(c, [])):
            if _seed_range(r):
                in_scale += list(_seed_range(r))
        levels = [(findings["cases"].get(c) or {}).get("twin", {}) or {} for c in cases]
        in_scale += [real_baseline] + [lv["organizers_baseline_mev"] for lv in levels if lv]
        in_scale = in_scale or [1.0, 10.0]
        low, high = min(in_scale) / 1.25, max(in_scale) * 1.3
        for col in range(ncols):
            ax = axes[row][col]
            if col >= len(cases):
                ax.set_axis_off()
                continue
            case = cases[col]
            ax.set_facecolor(SURFACE)
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.grid(True, which="both", color=GRID, linewidth=0.6)
            ax.set_axisbelow(True)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            for side in ("left", "bottom"):
                ax.spines[side].set_color(AXIS)
            ax.tick_params(which="both", colors=INK_2, length=0, labelsize=8)
            twin = (findings["cases"].get(case) or {}).get("twin")
            level = twin["organizers_baseline_mev"] if twin else real_baseline
            if twin or not case.startswith("twin"):   # named in the panel title, clear of the data
                ax.axhline(level, color=INK_2, linewidth=1.3, dashes=(6, 4), zorder=1.5)
            rows = rows_by_case.get(case, [])
            hollow_rows = rows_by_case.get(UNCORRECTED.get(case), [])
            sources = ((rows, True),) if case in HOLLOW_ONLY else ((rows, False), (hollow_rows, True))
            for source, hollow in sources:
                for method, (colour, marker) in SERIES.items():
                    chosen = sorted((r for r in source if r["method"] == method), key=lambda r: r["time_s"])
                    if not chosen:
                        continue
                    present.add(method)
                    times = [r["time_s"] for r in chosen]
                    values = [_value(r, "energy") for r in chosen]
                    off = [v > high for v in values]
                    inside = [(t, v) for t, v, o in zip(times, values, off) if not o]
                    if inside:
                        ax.plot(*zip(*inside), color=colour, linewidth=1.0 if hollow else 2.0, linestyle=(0, (2, 2)) if hollow else "-",
                                marker=marker, markersize=6.0 if marker != "D" else 5.2, markerfacecolor=SURFACE if hollow else colour,
                                markeredgecolor=colour if hollow else SURFACE, markeredgewidth=1.3, zorder=3 if not hollow else 2.5)
                    if any(off):   # beyond the row's scale: a hollow triangle at the top edge, no line
                        ax.plot([t for t, o in zip(times, off) if o], [high / 1.06] * sum(off), linestyle="none", marker="^", markersize=6.0,
                                markerfacecolor=SURFACE, markeredgecolor=colour, markeredgewidth=1.2, zorder=3.5)
                        present.add("off scale")
                    if not hollow:
                        for r in chosen:
                            span = _seed_range(r)
                            if span:
                                ax.vlines(r["time_s"], *span, color=colour, linewidth=1.0, alpha=0.45, zorder=2.8)
                # step and wait at 50 ms where the case's fair wait differs: thin, hollow, dotted
                for weighted in (False, True):
                    label = "step and wait" + (", weighted" if weighted else "") + " (50 ms wait)"
                    points = sorted((r["time_s"], _value(r, "energy")) for r in source if r["method"] == label)
                    if points and not hollow:
                        present.add("50 ms")
                        ax.plot(*zip(*points), color=ORANGE, linewidth=1.0, linestyle=(0, (1, 2)), marker="D" if weighted else "o", markersize=5,
                                markerfacecolor=SURFACE, markeredgecolor=ORANGE, markeredgewidth=1.1, zorder=2.6)
            offscale = [_value(r, "energy") for r in hollow_rows if _value(r, "energy") > high]
            if offscale:
                ax.text(0.98, 0.90, f"△ not tracked: {min(offscale):,.0f} to {max(offscale):,.0f} meV", transform=ax.transAxes, ha="right", va="top", fontsize=7, color=INK_2)
            entry = findings["cases"].get(case, {})
            dashed = (f"dashed: organizers' pipeline on this volume, {level:.1f} meV" if twin else f"dashed: organizers' pipeline, {level:.1f} meV")
            ax.set_title(PANEL_TITLES.get(case, case), fontsize=8.2, color=INK, loc="left", pad=13)
            ax.text(0.0, 1.015, dashed, transform=ax.transAxes, ha="left", va="bottom", fontsize=7, color=INK_2)
            if not rows:
                ax.text(0.5, 0.5, "not run yet", transform=ax.transAxes, ha="center", va="center", fontsize=8.5, color=INK_2)
            elif entry.get("n_runs", 0) < entry.get("n_expected", 0) or not entry.get("seeds_complete", True):
                ax.text(0.98, 0.97, f"{entry['n_runs']} of {entry['n_expected']} settings, seeds {','.join(map(str, entry.get('seeds', [])))}",
                        transform=ax.transAxes, ha="right", va="top", fontsize=7, color=INK_2)
            ax.xaxis.set_major_locator(FixedLocator((100, 300, 1000, 3000, 10000)))
            ax.xaxis.set_major_formatter(FuncFormatter(_plain))
            ax.xaxis.set_minor_locator(NullLocator())
            if row == len(ROBUSTNESS_LAYOUT) - 1 or (row == len(ROBUSTNESS_LAYOUT) - 2 and col >= len(ROBUSTNESS_LAYOUT[-1][1])):
                ax.set_xlabel("Acquisition time (s)", color=INK_2, fontsize=8.5)
                ax.tick_params(axis="x", labelbottom=True)
            if col == 0:
                ax.set_ylabel(f"{row_title}\n\nEnergy error (meV)", color=INK_2, fontsize=8.5)
        ticks = [v for v in (1, 1.5, 2, 3, 5, 7, 10, 15, 20, 30, 50, 100) if low <= v <= high]
        axes[row][0].yaxis.set_major_locator(FixedLocator(ticks))
        axes[row][0].yaxis.set_major_formatter(FuncFormatter(lambda v, _pos=None: f"{v:g}"))
        axes[row][0].yaxis.set_minor_locator(NullLocator())
        axes[row][0].set_ylim(low, high)
    times = [r["time_s"] for r in every] or [100.0, 1000.0]
    axes[0][0].set_xlim(min(min(times) / 1.3, 95.0), max(times) * 1.3)
    handles = [Line2D([0], [0], color=colour, linewidth=2, marker=marker, markersize=6, markeredgecolor=SURFACE, markeredgewidth=1.3, label=method)
               for method, (colour, marker) in SERIES.items() if method in present]
    if "50 ms" in present:
        handles.append(Line2D([0], [0], color=ORANGE, linewidth=1.0, linestyle=(0, (1, 2)), marker="o", markersize=5, markerfacecolor=SURFACE,
                              markeredgecolor=ORANGE, label="step and wait at the standard 50 ms wait"))
    legend = fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.045, 0.93), ncol=3, frameon=False, fontsize=8, handlelength=2.6, columnspacing=1.4)
    for text in legend.get_texts():
        text.set_color(INK)
    seeds = findings.get("seeds") or []
    fig.text(0.045, 0.985, "Robustness: energy error against acquisition time, case by case", fontsize=11.5, color=INK, ha="left", va="top", fontweight="bold")
    fig.text(0.045, 0.962, "Error of the molecule-specific energy at the closest plane, over the molecule. Each point is one setting on the 1 Å grid "
             "(lateral model: 1 Å and 0.5 Å)" + (f", its mean over seeds {', '.join(map(str, seeds))}; the thin bar is the range over the seeds." if len(seeds) > 1 else "."),
             fontsize=8, color=INK_2, ha="left", va="top")
    fig.text(0.045, 0.947, "Lower and further left is better; each row has its own scale. Hollow: drift not tracked. Step and wait is compared at whichever "
             "of its two waits serves it better.", fontsize=8, color=INK_2, ha="left", va="top")
    fig.subplots_adjust(left=0.075, right=0.99, top=0.84, bottom=0.06, wspace=0.08, hspace=0.45)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, facecolor=SURFACE)
    plt.close(fig)
    return path
