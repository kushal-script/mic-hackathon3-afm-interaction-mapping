"""Check that FastSimulator gives the same readings as TipVoxel's Simulator, and time both.

Usage: python -I ps35/check_fast_reader.py [h5 path]

1. Point lookups: random, on-grid and boundary positions through both readers.
2. Measurement sequences: the same commands through both simulators (a descent with a bottom
   hold, a lateral jump, an ascent; then a run with drift and non-default instrument settings),
   comparing every field of every reading and diagnostic.
3. Computing time per call.
"""
import dataclasses
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fast_reader import DATA_PATH, FastSimulator, MemoryReader  # noqa: E402
from observer import glide_commands  # noqa: E402
from TipVoxel_1_1 import CHANNELS, CleanDataReader  # noqa: E402
from TipVoxel_API import Simulator  # noqa: E402

data = sys.argv[1] if len(sys.argv) > 1 else DATA_PATH
rng = np.random.default_rng(2026)
ok = True


def compare(label, a, b):
    """a, b: lists of equal-length tuples of floats. Report exact mismatches and the largest difference."""
    global ok
    a, b = np.array(a, dtype=float), np.array(b, dtype=float)
    mismatches = int(np.sum(a != b))
    ok &= mismatches == 0
    print(f"   {label}: {a.size} values compared, {mismatches} differ, largest difference {np.max(np.abs(a - b)):.3g}")


print("1. Point lookups")
t0 = time.perf_counter()
with MemoryReader(data) as fast, CleanDataReader(data) as slow:
    print(f"   loading both volumes into memory took {time.perf_counter() - t0:.1f} s")
    ax = fast.axes
    pts = [(rng.uniform(ax["x"][0], ax["x"][-1]), rng.uniform(ax["y"][0], ax["y"][-1]), rng.uniform(ax["z"][0], ax["z"][-1]))
           for _ in range(1500)]
    pts += [(ax["x"][i], ax["y"][j], ax["z"][k]) for i, j, k in
            zip(rng.integers(0, 200, 300), rng.integers(0, 200, 300), rng.integers(0, 3001, 300))]
    pts += [(ax["x"][i], ax["y"][j], ax["z"][k]) for i in (0, -1) for j in (0, -1) for k in (0, -1)]
    pts += [(ax["x"][3], rng.uniform(0, 19.9), ax["z"][7]), (rng.uniform(0, 19.9), ax["y"][-1], rng.uniform(0, 30))]
    for reader, name in ((fast, "memory"), (slow, "disk")):
        t0 = time.perf_counter()
        values = [tuple(float(reader.point(*p)[c]) for c in CHANNELS) for p in pts]
        print(f"   {name} reader: {(time.perf_counter() - t0) / len(pts) * 1e6:.0f} microseconds per lookup")
        if name == "memory":
            fast_values = values
    compare("lookups", fast_values, values)


def sequence(sim):
    """One fixed command sequence; returns every field of every reading and diagnostic, and the time taken."""
    xc, yc = 9.95, 9.95
    tau_z = sim.get_settings().z_settling_tau_s
    down, down_dwells = glide_commands(10.0, 0.25, 100, tau_z, hold_s=0.02)
    up, up_dwells = glide_commands(10.0, 0.25, 100, tau_z, direction="up", hold_s=0.02)
    t0 = time.perf_counter()
    sim.reset(xc, yc, 10.0)
    for cmd, dwell in zip(down, down_dwells):
        sim.measure(xc, yc, cmd, dwell)
    for cmd, dwell in zip(up, up_dwells):  # lateral jump to a repulsive lobe, then measure on the way up
        sim.measure(7.3, 15.5, cmd, dwell)
    for _ in range(20):
        sim.hold(1e-3)
    elapsed = time.perf_counter() - t0
    rows = [dataclasses.astuple(m) + dataclasses.astuple(d)
            for m, d in zip(sim.get_history(), sim.get_diagnostic_history())]
    return rows, elapsed, sim.measurement_count


print("\n2. Measurement sequences (descent + hold, lateral jump, ascent, holds)")
cases = {"default settings": {},
         "drift and other settings": dict(quality_factor=5000.0, z_settling_tau_s=0.010, pll_kp_hz_per_rad=12.0,
                                          pll_ki_hz_per_rad_s=450.0, drift_velocity_a_per_s=(0.5, -0.25, 0.1))}
timing = {}
for label, settings in cases.items():
    with FastSimulator(data, **settings) as sim:
        fast_rows, fast_t, calls = sequence(sim)
    with Simulator(data, **settings) as sim:
        slow_rows, slow_t, _ = sequence(sim)
    compare(label, fast_rows, slow_rows)
    timing[label] = (calls, fast_t, slow_t)

print("\n3. Computing time per measure() call")
for label, (calls, fast_t, slow_t) in timing.items():
    print(f"   sequence, {label} ({calls} calls): memory {fast_t / calls * 1e3:.2f} ms, disk {slow_t / calls * 1e3:.2f} ms,"
          f" {slow_t / fast_t:.1f} times faster")
per = {}
for name, cls in (("memory", FastSimulator), ("disk", Simulator)):
    with cls(data) as sim:
        sim.reset(9.95, 9.95, 3.0)
        t0 = time.perf_counter()
        for _ in range(200):
            sim.measure(9.95, 9.95, 3.0, 1e-3)
        per[name] = (time.perf_counter() - t0) / 200
print(f"   static 1 ms dwell: memory {per['memory'] * 1e3:.2f} ms, disk {per['disk'] * 1e3:.2f} ms,"
      f" {per['disk'] / per['memory']:.1f} times faster")

print("\nRESULT:", "identical readings" if ok else "READINGS DIFFER")
sys.exit(0 if ok else 1)
