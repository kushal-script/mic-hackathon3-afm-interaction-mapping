"""The benchmark: any policy, the same rules, the same scores.

    python -I ps35/benchmark.py                      # the standard suite on all three cases
    python -I ps35/benchmark.py --suite quick        # a few minutes, coarse grids only
    python -I ps35/benchmark.py --report             # tables and figure from what is already cached

One run is one policy with one set of settings in one case (one world), on a fresh instrument:
approach, self-calibration, acquisition, then scoring against the reference. Every run is
saved as a small file, so a suite can be interrupted and resumed, and a report costs nothing.

Rules, the same for every policy (enforced by instrument.py):
- one approach; the simulator's settings and the stored volume are out of reach;
- time is the simulator's cumulative dwell, with three stage time constants charged for every
  lateral jump. The time with free jumps, the simulator's own rule, is reported next to it.

Scores (reference.py):
- frequency shift at positions the policy did not measure, against the stored volume;
- molecule-specific energy at the closest plane over the molecule, converted by the same map
  as the reference, with the policy's own substrate curve;
- the share of the truth inside the policy's 95% error bars.

Cases: three worlds that differ in noise.
- simulator default: Q 3,000 as TipVoxel ships, sensor noise 22 fm/rtHz (the standard value);
- published Q: Q 10,000, the value in the organizers' papers;
- noisy sensor: Q 3,000 with 62 fm/rtHz, the noisiest sensor in the literature.
The conventional reading carries thermal noise only in our noise model (a real loop would add
some detector noise to it), so the comparison leans towards step and wait, not away from it.

What is compared, and how. Both methods are run on the same lateral grids with a range of
dwell settings. On one grid they differ only in how a column is measured, so "how much faster"
is read off at equal error on the same grid: for each fitted-column run, the time step and
wait needs on that grid to reach the same error, by interpolation along its own runs. Step and
wait is given its best wait (50 ms, check_strategies.py), not its default.
"""
import argparse
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import strategies  # noqa: E402
from reference import PROJECT_DIR, Reference  # noqa: E402
from strategies import Lattice, grid_axis, lattice_estimate  # noqa: E402

VERSION = 1  # raise to invalidate cached runs when instrument, policies or scores change
CACHE_DIR = PROJECT_DIR / "data" / "derived" / "benchmark"
FIGURE_PATH = PROJECT_DIR / "figures" / "gate2_error_vs_time.png"

CASES = {
    "simulator default": dict(),
    "published Q": dict(quality_factor=10_000.0),
    "noisy sensor": dict(deflection_noise_m_per_rthz=62e-15),
}
CASE_NOTES = {"simulator default": "Q 3,000, 22 fm/rtHz", "published Q": "Q 10,000, 22 fm/rtHz", "noisy sensor": "Q 3,000, 62 fm/rtHz"}
BEST_WAIT_S = 0.05
METRICS = {"frequency shift": ("df", "rms_hz", "Hz"), "energy": ("energy", "rms_closest_plane_mev", "meV")}


def suite(name):
    """The runs of a suite: a list of (case, (policy class, settings))."""
    fitted = lambda pitch, durations: [("FittedColumns", dict(pitch=pitch, duration=d)) for d in durations]  # noqa: E731
    waited = lambda pitch, reads, wait=BEST_WAIT_S: [("StepAndWait", dict(pitch=pitch, read_s=r, wait_s=wait)) for r in reads]  # noqa: E731
    if name == "quick":
        specs = fitted(2.0, (0.25, 0.5, 1.0, 2.0)) + waited(2.0, (0.01, 0.03, 0.1))
        return [("simulator default", s) for s in specs]
    if name == "standard":
        full = (fitted(2.0, (0.25, 0.5, 1.0, 2.0, 4.0)) + fitted(1.0, (0.25, 0.5, 1.0, 2.0)) + fitted(0.5, (0.25, 0.5, 1.0))
                + waited(2.0, (0.01, 0.03, 0.1, 0.3)) + waited(1.0, (0.01, 0.03, 0.1)) + waited(0.5, (0.01, 0.03))
                + waited(1.0, (0.03,), wait=0.1))                       # the default wait once, to show what it costs
        reduced = (fitted(2.0, (0.25, 0.5, 1.0, 2.0)) + fitted(1.0, (0.25, 0.5, 1.0, 2.0))
                   + waited(2.0, (0.01, 0.03, 0.1)) + waited(1.0, (0.01, 0.03, 0.1)))
        return [("simulator default", s) for s in full] + [(case, s) for case in ("published Q", "noisy sensor") for s in reduced]
    raise ValueError(f"unknown suite {name!r}")


# --- one run ----------------------------------------------------------------------------------
_REFERENCE = None


def reference():
    global _REFERENCE
    if _REFERENCE is None:
        _REFERENCE = Reference.get()
    return _REFERENCE


def make_policy(spec):
    return getattr(strategies, spec[0])(**spec[1])


def run_key(case, spec, seed):
    text = json.dumps([VERSION, case, CASES[case], spec[0], sorted(spec[1].items()), seed], sort_keys=True)
    return hashlib.sha1(text.encode()).hexdigest()[:16]


def run_one(case, spec, seed=1, cache_dir=CACHE_DIR):
    """Run one policy in one case and score it. Returns a plain dict; cached on disk."""
    path = Path(cache_dir) / f"{run_key(case, spec, seed)}.json"
    if path.exists():
        return json.loads(path.read_text())
    from instrument import Instrument   # imported here: only a run needs the simulator
    ref = reference()
    lattice = Lattice(ref.x, ref.y, ref.z, ref.corner_mask)
    policy = make_policy(spec)
    t0 = time.time()
    with Instrument(seed=seed, **CASES[case]) as instrument:
        estimate = policy.run(instrument, lattice)
        calibration = instrument.calibration
    record = dict(case=case, policy=spec[0], method=policy.name, settings=spec[1], seed=seed, pitch=spec[1]["pitch"],
                  time_s=estimate.time_s, free_jump_time_s=estimate.free_jump_time_s, settle_s=estimate.settle_s,
                  n_calls=estimate.n_calls, n_positions=int(len(estimate.measured_xy)), compute_s=time.time() - t0,
                  calibrated_q=calibration.quality_factor, calibrated_tau_s=calibration.tau_z,
                  df=ref.score_frequency_shift(estimate.df, std_hat=estimate.std, measured_xy=estimate.measured_xy),
                  energy=ref.score_energy(estimate.df, substrate_df=estimate.substrate_df))
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path.with_suffix(".npz"), **policy.last_columns)
    path.write_text(json.dumps(record, indent=1))
    return record


def rescore(case, spec, seed=1, cache_dir=CACHE_DIR):
    """Score a cached run again from its saved columns with the present estimate code. No simulator.

    For a change to how columns are combined (a policy's `estimate`), not to how they are
    measured: the acquisition, its times and its calibration are taken from the saved run.
    Returns the updated record, or None if the run or its columns are not saved."""
    from types import SimpleNamespace
    path = Path(cache_dir) / f"{run_key(case, spec, seed)}.json"
    columns = path.with_suffix(".npz")
    if not (path.exists() and columns.exists()):
        return None
    record, saved = json.loads(path.read_text()), dict(np.load(columns))
    ref = reference()
    lattice = Lattice(ref.x, ref.y, ref.z, ref.corner_mask)
    policy = make_policy(spec)
    policy.extra_curves, policy.extra_stds = list(saved["extra_curves"]), list(saved["extra_stds"])
    f0, stiffness, amplitude = saved["sensor"]
    instrument = SimpleNamespace(f0_hz=float(f0), stiffness_n_per_m=float(stiffness), amplitude_pm=float(amplitude))
    t0 = time.time()
    df, std, substrate, energy_std, info = policy.estimate(instrument, saved["xs"], saved["ys"], saved["values"], saved["stds"], lattice, list(saved["corner_curves"]))
    measured = saved["measured_xy"]
    record.update(info=info, rescore_compute_s=time.time() - t0,
                  df=ref.score_frequency_shift(df, std_hat=std, measured_xy=measured),
                  energy=ref.score_energy(df, energy_std=energy_std, substrate_df=substrate))
    path.write_text(json.dumps(record, indent=1))
    return record


def _job(args):
    return run_one(*args)


def run_suite(jobs, seed=1, workers=5, cache_dir=CACHE_DIR, quiet=False):
    """Run (case, spec) jobs, the longest first, in parallel processes. Returns the records in the order given."""
    ref = reference()
    lattice = Lattice(ref.x, ref.y, ref.z, ref.corner_mask)
    bounds = dict(x=(float(ref.x[0]), float(ref.x[-1])), y=(float(ref.y[0]), float(ref.y[-1])))
    expected = [make_policy(spec).expected_time_s(bounds, lattice) for _, spec in jobs]
    order = sorted(range(len(jobs)), key=lambda k: -expected[k])
    records, t0 = [None] * len(jobs), time.time()
    todo = [k for k in order if not (Path(cache_dir) / f"{run_key(jobs[k][0], jobs[k][1], seed)}.json").exists()]
    for k in order:
        if k not in todo:
            records[k] = run_one(jobs[k][0], jobs[k][1], seed, cache_dir)
    if not quiet:
        print(f"{len(jobs)} runs: {len(jobs) - len(todo)} cached, {len(todo)} to do "
              f"({sum(expected[k] for k in todo) / 3600:.1f} h of acquisition time to simulate) on {workers} processes", flush=True)
    if todo:
        with ProcessPoolExecutor(max_workers=min(workers, len(todo))) as pool:
            futures = {pool.submit(_job, (jobs[k][0], jobs[k][1], seed, str(cache_dir))): k for k in todo}
            for done, future in enumerate(as_completed(futures), 1):
                k = futures[future]
                records[k] = future.result()
                if not quiet:
                    print(f"  [{done}/{len(todo)}, {time.time() - t0:5.0f} s] {describe(records[k])}", flush=True)
    return records


def load_records(cache_dir=CACHE_DIR):
    records = [json.loads(p.read_text()) for p in sorted(Path(cache_dir).glob("*.json")) if p.name != "summary.json"]
    return [r for r in records if r.get("case") in CASES]


def describe(r):
    s = r["settings"]
    knob = f"{s['duration']:g} s columns" if r["policy"] == "FittedColumns" else f"read {s['read_s'] * 1e3:g} ms, wait {s['wait_s'] * 1e3:g} ms"
    return (f"{r['case']:17s} | {r['method']:14s} | {r['pitch']:g} A grid, {knob:26s} | {r['time_s']:7.0f} s | "
            f"{r['df']['rms_hz']:.3f} Hz, bars cover {r['df']['coverage_95']:.0%} | {r['energy']['rms_closest_plane_mev']:5.1f} meV")


# --- reading the results --------------------------------------------------------------------
def value(record, metric):
    group, key, _ = METRICS[metric]
    return record[group][key]


def grid_floor(pitch):
    """What exact values on this grid would score: the part of the error that is the grid's, not the measurement's."""
    ref = reference()
    lattice = Lattice(ref.x, ref.y, ref.z, ref.corner_mask)
    axis = grid_axis(float(ref.x[0]), float(ref.x[-1]), pitch)
    idx = [int(np.argmin(np.abs(ref.x - v))) for v in axis]
    exact = ref.df_raw[np.ix_(idx, idx)]
    df, _ = lattice_estimate(ref.x[idx], ref.y[idx], exact, np.zeros_like(exact), lattice)
    measured = np.array([(a, b) for b in ref.y[idx] for a in ref.x[idx]])
    return {"frequency shift": ref.score_frequency_shift(df, measured_xy=measured)["rms_hz"],
            "energy": ref.score_energy(df)["rms_closest_plane_mev"]}


def curve(records, case, policy, pitch, metric, wait=None):
    """(time, error) of one method on one grid in one case, sorted by time."""
    rows = [r for r in records if r["case"] == case and r["policy"] == policy and r["pitch"] == pitch
            and (wait is None or r["policy"] != "StepAndWait" or abs(r["settings"]["wait_s"] - wait) < 1e-12)]
    return sorted((r["time_s"], value(r, metric)) for r in rows)


def time_to_reach(points, target):
    """Time at which a method's curve reaches `target`, by log-log interpolation between its runs.
    None if the target lies outside what its runs span (no extrapolation)."""
    for (t0, e0), (t1, e1) in zip(points[:-1], points[1:]):
        if min(e0, e1) <= target <= max(e0, e1) and e0 != e1:
            w = (np.log(target) - np.log(e0)) / (np.log(e1) - np.log(e0))
            return float(np.exp(np.log(t0) + w * (np.log(t1) - np.log(t0))))
    return None


def gains(records, case, metric):
    """For every fitted-column run: how many times longer step and wait takes on the same grid for the same error."""
    out = []
    for pitch in sorted({r["pitch"] for r in records if r["case"] == case}, reverse=True):
        waited = curve(records, case, "StepAndWait", pitch, metric, wait=BEST_WAIT_S)
        for t_fit, error in curve(records, case, "FittedColumns", pitch, metric):
            t_wait = time_to_reach(waited, error)
            if t_wait is not None:
                out.append(dict(pitch=pitch, error=error, fitted_s=t_fit, step_and_wait_s=t_wait, gain=t_wait / t_fit))
    return out


def summary(records):
    """The benchmark's findings as one plain structure (also written next to the cached runs)."""
    out = dict(version=VERSION, n_runs=len(records), cases={}, floors={})
    for pitch in sorted({r["pitch"] for r in records}):
        out["floors"][f"{pitch:g}"] = grid_floor(pitch)
    for case in CASES:
        rows = [r for r in records if r["case"] == case]
        if not rows:
            continue
        entry = dict(note=CASE_NOTES[case], n_runs=len(rows), gains={})
        for metric in METRICS:
            g = gains(records, case, metric)
            entry["gains"][metric] = dict(matches=g, median=float(np.median([m["gain"] for m in g])) if g else None,
                                          lowest=min((m["gain"] for m in g), default=None), highest=max((m["gain"] for m in g), default=None))
        cover = [r["df"]["coverage_95"] for r in rows]
        entry["coverage"] = dict(lowest=min(cover), highest=max(cover))
        entry["settle_share"] = {p: float(np.mean([r["settle_s"] / r["time_s"] for r in rows if r["policy"] == p]))
                                 for p in sorted({r["policy"] for r in rows})}
        out["cases"][case] = entry
    return out


def print_report(records):
    info = summary(records)
    for case, entry in info["cases"].items():
        print(f"\n=== {case} ({entry['note']}): {entry['n_runs']} runs ===")
        rows = sorted((r for r in records if r["case"] == case), key=lambda r: (r["policy"], -r["pitch"], r["time_s"]))
        print("  method         | grid  | dwell setting              |  time (free jumps) | freq. shift |  vs smoothed | cover |  energy | columns")
        for r in rows:
            s = r["settings"]
            knob = f"{s['duration']:g} s per column" if r["policy"] == "FittedColumns" else f"read {s['read_s'] * 1e3:g} ms, wait {s['wait_s'] * 1e3:g} ms"
            print(f"  {r['method']:14s} | {r['pitch']:3g} A | {knob:26s} | {r['time_s']:7.0f} s ({r['free_jump_time_s']:6.0f}) | {r['df']['rms_hz']:.3f} Hz    | "
                  f"{r['df']['rms_smooth_hz']:.3f} Hz     | {r['df']['coverage_95']:4.0%}  | {r['energy']['rms_closest_plane_mev']:5.1f} meV | {r['n_positions']}")
        for metric, (_, _, unit) in METRICS.items():
            g = entry["gains"][metric]
            if g["matches"]:
                print(f"  at equal {metric} error on the same grid, step and wait takes {g['median']:.1f} times as long (median of {len(g['matches'])} matches; "
                      f"{g['lowest']:.1f} to {g['highest']:.1f}):")
                for m in g["matches"]:
                    print(f"      {m['pitch']:g} A grid, {m['error']:.3g} {unit}: fitted {m['fitted_s']:.0f} s, step and wait {m['step_and_wait_s']:.0f} s -> {m['gain']:.1f} times")
            else:
                print(f"  no equal-{metric}-error match on a common grid within the runs made")
    print("\nwhat exact values on each grid would score (the grid's own error):")
    for pitch, floor in info["floors"].items():
        print(f"  {pitch} A: {floor['frequency shift']:.3f} Hz, {floor['energy']:.1f} meV")
    return info


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run and score acquisition policies.")
    parser.add_argument("--suite", default="standard", choices=("quick", "standard"))
    parser.add_argument("--workers", type=int, default=5, help="processes; each holds the volume in memory (about 1.2 GB)")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--report", action="store_true", help="only report what is already cached")
    parser.add_argument("--no-figure", action="store_true")
    args = parser.parse_args()
    if args.report:
        results = load_records()
    else:
        results = run_suite(suite(args.suite), seed=args.seed, workers=args.workers)
    findings = print_report(results)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    (CACHE_DIR / "summary.json").write_text(json.dumps(findings, indent=1))
    if not args.no_figure:
        from benchmark_figure import make_figure
        print(f"\nfigure: {make_figure(results, findings, FIGURE_PATH)}")
