"""The benchmark as an environment: reset, step, reward (piece 10).

One episode is one benchmark run (benchmark.run_one) cut into whole moves. The rules are the
instrument's (instrument.py): one approach, noise always on, time is the simulator's dwell plus
a settling charge for every lateral jump, and the simulator's settings, its diagnostics and the
stored volume are not handed to the agent (see "What an agent can still infer" below for the
indirect channels that remain). The reference and the truth stay on the scoring side: they make
the reward and the final score, never the observation.

    from env import TipEnv, Column, StepColumn, Pass, Finish, BaselineAgent, run_episode, replay

    env = TipEnv("simulator default")                  # a world: a case of benchmark.CASES, or World.generated(...)
    obs, info = env.reset(seed=1)                      # approach and self-calibration: 3.47 s of simulated time, no reward
    obs, r, terminated, truncated, info = env.step(Column(10.0, 10.0, duration=0.25, top_share=0.25))
    print(obs["time_s"], obs["df"].shape, r)           # 3.8 s; (1, 100): one curve on the 100 lattice heights; meV/s
    obs, r, terminated, truncated, info = env.step(Finish())
    print(info["record"]["energy"]["rms_closest_plane_mev"])    # scored exactly as benchmark.run_one scores a policy
    ep = replay("simulator default", ("FittedColumns", dict(pitch=2.0, duration=0.25, top_share=0.5)))
    print(ep.record["time_s"], ep.record["energy"]["rms_closest_plane_mev"])   # 43.1 s, 8.93 meV: the benchmark's own run
    env.close()                                        # frees the 1 GB volume

    python -I ps35/env.py --replay "simulator default" FittedColumns '{"pitch": 2.0, "duration": 0.25, "top_share": 0.5}'

Actions: whole moves (frozen dataclasses), checked before any call on the instrument
----------------------------------------------------------------------------------------
    Column(x, y, duration=0.5, top_share=0.0, z_hi=10.0, hold_s=0.02, n_basis=24, direction=None)
        one fitted descent or ascent (Instrument.column). Valid: x, y inside the frame; z_hi from the lattice's top
        (10 A) to the top of the range (30 A), so that every lattice height is measured; 0.02 <= duration <= 5 s;
        0 <= top_share <= 1; 0 <= hold_s <= 1 s; integer n_basis 4-64; direction None (the instrument picks), "down"
        or "up".
    StepColumn(x, y, heights, reads_s, wait_s=0.05, descend=False)
        the conventional column: at each height step, wait, read the PLL (Instrument.point). Valid: 4 to 200 heights,
        strictly increasing, reaching from the lattice's lowest height (0 A) to its top (10 A) or beyond, inside the
        height range; one read per height in [1 ms, 1 s]; 0 <= wait_s <= 1 s; waits and reads 60 s at most in all;
        descend a bool. Its curve is the experimenters' makima interpolation between the heights and its std is the
        reads' noise interpolated linearly: the error of interpolating between heights is NOT in it, so a column
        with few heights claims more confidence than it has (it then dominates where repeats are merged by inverse
        variance, below). The benchmark's own step and wait (32 heights, 0.1 A apart near the surface) has the same
        error bars.
    Pass(z, points, pixel_dwell=0.03)
        one constant-height pass over 1 to 40,000 in-frame points (Instrument.scan_pass), 10 ms to 1 s a pixel, points
        x pixel_dwell 60 s at most (measured for 60 s passes: 24,000 calls, 9-10 s of computing, up to 0.13 GB more peak
        memory while a 200-pixel chunk is fitted, the most at about 0.3 s a pixel).
    Finish()
        ends the episode; costs no time.
An invalid action raises InvalidAction and changes nothing: no time, no call, no random number
(`env.check(action)` gives the reason without raising). The raw instrument charges time for
some invalid moves before it refuses them (a pass whose third point is outside the frame, a
dwell of 0, ...); the environment does not let them through. An accepted action is executed and
logged as an immutable copy, so changing the agent's own object afterwards (a numpy array of pass
points) changes nothing. If the instrument raises inside an accepted move, the episode ends
without a record and EpisodeFailed is raised. Where the world drifts, every move goes through
benchmark.DriftTracking, as in run_one: a drift check, when one is due, is made before the next
move and charged to it.

Observation (a new dict after reset and after every step; plain data and read-only arrays)
-------------------------------------------------------------------------------------------
    time_s, settle_s, free_jump_time_s, n_calls     the instrument's clocks and call count, calibration included
    n_moves, n_columns, budget_left_s               budget_left_s is None without max_time_s
    calibration                                     the nine fields of Instrument.calibrate()'s result
    drift_velocity, drift_velocity_se               the instrument's own drift estimate, (3,) arrays, A/s
    xy, df, std, kind                               every column so far: asked positions (n, 2), frequency shift and its
                                                    standard deviation on the lattice heights (n, 100), "column" or "step"
    last                                            None after reset; else what the last move returned: the position and
                                                    heights asked for, times, calls, drift checks made before it, readings
                                                    (LAST_KEYS)
Positions and heights are always the ones asked for. Where the instrument got to (ColumnResult.x/y
and z_samples, PointResult.z, PassResult.points and heights) is left out: at the edge of the stored
volume a drifting world refuses a command, the instrument pulls it back by reading the TRUE drifted
coordinate out of the simulator's refusal message (Instrument._measure), and "reached minus asked"
then equals minus the true drift displacement (measured in '60x drift, uncorrected'; check_env.py
1.14). The arrays are read-only against accidents only (numpy lets an owner re-enable writing, and
`xy`, `df`, `std` are views of one growing buffer); the environment scores from its own copies, so
an agent can only spoil its own view.
`env.setup` holds what an agent may plan with before reset, as read-only copies: bounds (a mapping of
"x", "y", "z" to (low, high) in A), lattice (the reference lattice and its corner squares, which the
benchmark also hands its policies), heights and max_time_s. `env.sensor` (f0_hz, stiffness_n_per_m,
amplitude_pm) is set at reset. Reset info: reset_time_s, sensor, drift_reference, and damping_fallback
when the calibration could not trust its lateral steps (instrument.DampingFallback, as a dict; the
observation's calibration keeps its nine fields). Step info: dt_s, n_calls, n_drift_checks; the step
that ends the episode adds record, columns and episode (below). A record carries damping_fallback
in the same case, as benchmark.run_one's does.

What an agent can still infer. The fitted heights of a column are the instrument's belief, which
after a refused command includes the pull-back computed from the true position (the benchmark's
own policies receive the same curves); and a move back to the same asked position right after a
pulled-back move is charged a settling hold (the instrument believes it is elsewhere), so its dt
reveals that a pull-back happened. Both arise only at the edge of the stored volume in drifting
worlds. In drifting worlds tracked by the benchmark, drift_reference is not None and reset takes
8.9 s instead of 3.47 s, as in run_one. The terminal step's info (record, episode) is scoring side:
it holds the reference's scores, a twin's truth and, in drifting worlds, the true drift; do not feed
it back to a learner, and evaluate with a fresh agent.

Reward (scoring side)
---------------------
The running error E_t (meV) is the molecule-specific energy error at the closest plane, rms over
the molecule, of the columns so far interpolated linearly across the surface (nearest column
outside their hull, repeats at one position merged per height by inverse variance), with the
substrate taken from the columns in the corner squares. It is exactly benchmark-scored
InterpolatedColumns on the same columns (to 1e-9 meV; check_env.py 1.6), recomputed after every
column without touching the instrument, in 1-6 ms (it grows with the number of columns: 2.0-3.7 ms
per column on average below 120 columns, 1.3 ms median in a review's 68-column episode, 5-6 ms at
416-436). Passes never change it (InterpolatedColumns ignores pass
readings). One column removes nothing: with one position the flat estimate is removed entirely
by the substrate, so E is E_0 wherever and however long that column was; the second column's
reward comes from a nearest-neighbour split, and early rewards are often negative. E_0, the
error of no data, sets the reward's scale and differs by world (63.26 meV on the real volume,
74.69 on twin sphere, 78.16 on twin pyramid tail); a learner trained on several generated
volumes may want each episode's rewards divided by its E_0 (info["episode"]["e0_mev"] at the end).
    reward="rate" (default)   r_t = (E_{t-1} - E_t) / dt_t, meV per second: the plan's "error removed per second".
                              Passes and Finish give 0. Sum of r_t dt_t = E_0 - E_T.
    reward="delta"            r_t = (E_{t-1} - E_t) - time_price_mev_per_s * dt_t; the step that ends the episode
                              adds E_T - E_final, E_final being the record's energy error, so that
                              sum of r_t = E_0 - E_final - time_price_mev_per_s * (sum of the moves' dt_t),
                              the sum of dt_t being time_s - reset_time_s: approach and calibration are not charged.
For learning use reward="delta" with a time price (or a budget, max_time_s). The SUM of rate rewards,
which is what a learner maximises, is not a function of the final error and the time: it rewards
cutting the same work into shorter moves (12 columns at the same positions: sum 154 with 0.05 s
columns, 58 with 0.5 s, 16 with 2 s; real volume, seed 7), charges nothing for passes or for
moves that change nothing, and punishes a harmful move in proportion to 1/dt. Rate rewards also
credit only the interpolated columns, never the agent's own estimate (for the 163 s headline the
running error ends at 7.49 meV, the lateral model's record at 2.105); only delta's end correction
ties the rewards to the final score.
The whole-episode rate (E_0 - E_final) / T is NOT a ranking either: fitted columns on a 2 A grid
get 1.26 meV/s (8.93 meV in 43 s), the 163 s lateral-model headline 0.375 (2.105 meV), step and
wait on the 2 A grid 0.239 (8.00 meV in 231 s). Early columns remove most of the error, so short
runs always win on rate. Compare at equal time or at equal error, as the benchmark does.
A reward is computed from the reference, which on the real volume is the answer itself: learn
only on generated volumes (World.generated, training=True).

End of an episode and the record
--------------------------------
Finish gives terminated=True. With max_time_s (which must exceed the reset's time), a move that
brings the time to max_time_s or beyond completes, counts and gives truncated=True, as gymnasium's
TimeLimit does; since budget_left_s is in the observation, a learner that treats the budget as part
of the problem should not bootstrap past it. The crossing move can overshoot by up to one move
(a column at most about 5.5 s, a pass or a step column at most 60 s, plus a settling hold).
Either way the agent's estimator turns the columns into a frequency-shift volume, and the record is
built with exactly the calls and fields of benchmark.run_one (case = world name, policy, method,
settings, seed, ..., df and energy scores, the world's extra fields, the twin truth). An estimate
may claim as measured only positions the episode measured (EstimatorMismatch otherwise), and a free
agent's label may not be a benchmark method's name. Environment data go to info["episode"]: the
world's name, kind and settings, E_0, the running and final errors, their trace, counts, reward
sums, computing times.
    InterpolatedColumns   the default estimator for agents: the running error's own interpolation; no error bars,
                          so it claims no coverage. It is not a benchmark method.
    GridEstimator(spec)   a benchmark policy's own estimate (strategies.py), usable only when the episode's moves
                          are exactly that policy's plan, from its start (checked at reset) to its last move (checked
                          at the end; EstimatorMismatch otherwise). Do not give a scripted baseline a budget shorter
                          than its plan.
The baselines are the benchmark's policies as scripts of moves (BaselineAgent, baseline_plan). Run
through the environment they reproduce a fresh benchmark.run_one bit for bit, records and saved
columns, in every world tried (check_env.py, part 2, seed 1 and one seed-2 run), the cached runs
made on this Mac exactly and those made on the Linux machine to 1e-7 relative (part 3).
save_episode writes a run as run_one does; a free agent's run (pitch None, no coverage_95) is not
found by benchmark.load_records: read it back with load_episode or load_episodes.

Worlds
------
    World.from_case(case)                           any case of benchmark.CASES, with its saved reference; refuses
                                                    to start if that reference is missing or older than its volume
                                                    (the benchmark would rebuild it under data/)
    World.generated(h5, reference_npz, **settings)  a volume made by twin.py, with a reference built for that very file
    build_reference(h5, reference_npz, **options)   (meta data_file checked), saved outside the project's data/; no
                                                    drift; settings only WORLD_SETTINGS (Q, stage time constant, PLL
                                                    gains, sensor noise, temperature), never the rules' noise or
                                                    settling; its name may not be a case's. options: Reference.build's
                                                    options for other systems (17 Dec). A reference with an empty mask,
                                                    or not on the truth's lattice, is refused when the world is made;
                                                    the truth is referred to the reference's own substrate region
training=True refuses any world whose volume file is not a twin.py volume (checked on the file). The
three benchmark twins (twin sphere, twin pyramid, twin pyramid tail) are allowed, but they are the
benchmark's own test worlds: a learning experiment should train on freshly generated volumes and
keep those three for testing. The default training=False allows every world, the real one included.

Writing an agent
----------------
An agent is any object with act(obs) -> action, and optionally begin(setup) -> reset's keywords
(start, estimator, label); run_episode(env, agent, seed) plays it and hands it env.setup and the
observations only. Import with sys.path holding ps35/ (python -I ignores PYTHONPATH). The corner
squares that define the substrate are setup.lattice.corner_mask; strategies.in_corner(lattice, x, y)
and strategies.corner_points(lattice) give positions inside them; without a column there, the
substrate is the estimate's own corner mean. reset(seed=None) draws a fresh seed (the record keeps
it); give seeds explicitly for reproducible runs. Unlike gymnasium's reset(seed, options), reset
takes start, estimator and label as keywords. A fresh training volume, outside data/:
    import twin; spec = twin.preset("sphere").replace(name="train_01", molecule_x=8.6, molecule_y=11.2, seed=11)
    h5, _, _ = twin.generate(spec, out_dir=TRAIN_DIR)   # about 23 s, 1.4 GB peak, 365 MB on disk
    world = World.generated(h5, build_reference(h5, TRAIN_DIR / "train_01_ref.npz"))   # about 2 s, 0.9 GB
    env = TipEnv(world, reward="delta", time_price_mev_per_s=0.05, training=True)

Cost (measured by check_env.py): a process holds one volume (1 GB) and its reference; 1.5-1.8 GB
peak with an episode and a fresh benchmark run in the same process. Keep one world per process at
a time and call close() before building an environment on another world (opening a world frees
the previous one's volume if nothing else holds it; an open instrument on it keeps it in memory).
A 0.25 s fitted-column move costs 55-70 ms of computing, a 32-height step-and-wait column 150-165 ms,
the reward 1-6 ms more; reset 1.7 s. The 163 s headline episode takes about 32 s, its estimate
2.4 s of that. A 20-column episode takes about 3.2 s, half of it the reset.

Left out on purpose: gymnasium itself and its spaces, a discrete site table, action masks,
fixed-size tensor observations, drift checks as agent actions, a column-bank world (World.open
is the seam where a faster world could be added).
"""
import argparse
import gc
import hashlib
import json
import math
import numbers
import os
import sys
import time
from collections import Counter, namedtuple
from dataclasses import dataclass, field, fields
from pathlib import Path
from types import MappingProxyType, SimpleNamespace

import numpy as np
from scipy.interpolate import Akima1DInterpolator, LinearNDInterpolator
from scipy.spatial import cKDTree

try:
    from scipy.spatial import QhullError
except ImportError:   # older scipy
    from scipy.spatial.qhull import QhullError

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import benchmark as bm  # noqa: E402
from lateral_model import default_corners  # noqa: E402
from reference import PROJECT_DIR, REFERENCE_PATH, Reference  # noqa: E402
from strategies import FittedColumns, Lattice, ModelledColumns, StepAndWait, in_corner, serpentine  # noqa: E402

ENV_VERSION = 2   # 2: positions and heights the instrument reached are no longer observed (they carried the true drift), moves are capped
BASELINES = ("StepAndWait", "FittedColumns", "ModelledColumns")
REAL_VOLUME = PROJECT_DIR / "data" / "zenodo_25105350" / "CoPc_Current_FrequencyShift_clean.h5"
DATA_DIR = PROJECT_DIR / "data"    # the project's data: build_reference and save_episode never write inside it
TWIN_GENERATOR = "ps35/twin.py"    # the h5 attribute 'generator' of a volume made by twin.py (the real volume has none)

# action bounds (module text); the instrument's own limits are wider, these are the ones measured to give finite fits
COLUMN_DURATION_S = (0.02, 5.0)
COLUMN_N_BASIS = (4, 64)
UNIT_RANGE = (0.0, 1.0)            # top_share, hold_s, wait_s
STEP_HEIGHTS = (4, 200)            # a step column reads 4 to 200 heights, from the lattice's lowest height to its top
STEP_READ_S = (1e-3, 1.0)
PASS_MAX_POINTS = 40_000
PASS_DWELL_S = (0.01, 1.0)
MOVE_MAX_DWELL_S = 60.0            # a pass's points x pixel_dwell, and a step column's waits + reads, at most 60 s
# what World.generated may set (the simulator settings the benchmark's cases vary, without drift); noise, the settling
# charge, the call length and the scan speed limit are rules and stay at the instrument's defaults
WORLD_SETTINGS = ("quality_factor", "z_settling_tau_s", "pll_kp_hz_per_rad", "pll_ki_hz_per_rad_s", "deflection_noise_m_per_rthz",
                  "temperature_k")

OBS_KEYS = ("time_s", "settle_s", "free_jump_time_s", "n_calls", "n_moves", "n_columns", "budget_left_s", "calibration",
            "drift_velocity", "drift_velocity_se", "xy", "df", "std", "kind", "last")
# positions and heights are the ones asked for: where the instrument actually got to (ColumnResult.x/y/z_samples, PointResult.z,
# PassResult.points/heights) is left out, because at the edge of the stored volume the instrument pulls a refused command back
# using the simulator's refusal message, which states the TRUE drifted coordinate (Instrument._measure)
LAST_KEYS = {
    "common": ("kind", "x", "y", "t_start", "t_end", "dt_s", "n_calls", "drift_checks"),
    "column": ("direction", "z_hi", "current_na"),
    "step": ("descend", "heights", "shift_hz", "std_hz", "current_na"),
    "pass": ("z", "points", "shift_hz", "std_hz", "current_na", "current_se_na"),
}


# --- actions ------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Column:
    """One fitted descent or ascent at (x, y) over 0..z_hi (Instrument.column)."""
    x: float
    y: float
    duration: float = 0.5
    top_share: float = 0.0
    z_hi: float = 10.0
    hold_s: float = 0.02
    n_basis: int = 24
    direction: object = None


@dataclass(frozen=True)
class StepColumn:
    """Step, wait and read at each of `heights` (ascending order given; read in descending order if `descend`)."""
    x: float
    y: float
    heights: tuple
    reads_s: tuple
    wait_s: float = 0.05
    descend: bool = False


@dataclass(frozen=True)
class Pass:
    """One constant-height pass over `points` ((x, y) pairs, visited in the order given)."""
    z: float
    points: tuple
    pixel_dwell: float = 0.03


@dataclass(frozen=True)
class Finish:
    """End the episode and score it."""


class InvalidAction(ValueError):
    """The action was refused before any call on the instrument; nothing changed."""


class EstimatorMismatch(RuntimeError):
    """The episode's moves are not the plan the estimator belongs to."""


class EpisodeFailed(RuntimeError):
    """The instrument raised inside an accepted move; the episode ended without a record."""


EpisodeData = namedtuple("EpisodeData", "start actions columns passes sensor lattice bounds")
EpisodeData.__doc__ = """What an estimator receives at the end of an episode (algorithm side only).
start: (x, y) of the approach; actions: every accepted move in order; columns: (action, values, stds) per column or
step column, values and stds on the lattice heights; passes: (action, readings dict) per pass; sensor: f0_hz,
stiffness_n_per_m, amplitude_pm; lattice and bounds: as in env.setup."""
Parts = namedtuple("Parts", "df std substrate_df energy_std info measured_xy columns")
Parts.__doc__ = """An estimate in the benchmark's terms: frequency shift [y, x, z] on the lattice, its standard deviation (or
None), the substrate curve, the energy's standard deviation (or None), info for the record, the positions measured,
and the columns to save."""
Episode = namedtuple("Episode", "record columns summary rewards observations")


# --- small helpers -----------------------------------------------------------------------------------
def _scalar(v):
    """A 0-d numeric array as its number; anything else unchanged."""
    if isinstance(v, np.ndarray) and v.ndim == 0 and v.dtype.kind in "iuf":
        return v.item()
    return v


def _real(v):
    v = _scalar(v)
    if isinstance(v, (bool, np.bool_)) or not isinstance(v, numbers.Real):
        return False
    try:
        return math.isfinite(float(v))
    except (OverflowError, TypeError, ValueError):
        return False


def _within(v, lo, hi):
    return _real(v) and lo <= float(v) <= hi


def _ro(values, dtype=float):
    out = np.array(values, dtype=dtype, copy=True)
    out.setflags(write=False)
    return out


def _ro_lattice(ref):
    """The reference's lattice as read-only copies, dtypes kept (a fresh copy per call)."""
    copies = []
    for a in (ref.x, ref.y, ref.z, ref.corner_mask):
        c = np.array(a, copy=True)
        c.setflags(write=False)
        copies.append(c)
    return Lattice(*copies)


def _plain(value):
    """A value as plain data: dataclasses to dicts, numpy scalars to Python numbers, arrays copied read-only."""
    if hasattr(value, "__dataclass_fields__"):
        return {f.name: _plain(getattr(value, f.name)) for f in fields(value)}
    if isinstance(value, np.ndarray):
        return _ro(value, value.dtype if value.dtype.kind in "biuf" else float)
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (numbers.Integral,)):
        return int(value)
    if isinstance(value, numbers.Real):
        return float(value)
    return value


def _jsonable(value):
    """A settings value as JSON data (tuples and arrays to lists, numpy numbers to Python numbers, paths to strings)."""
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [_jsonable(v) for v in value]
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, numbers.Integral):
        return int(value)
    if isinstance(value, numbers.Real):
        return float(value)
    return value if value is None or isinstance(value, str) else str(value)


def _inside(path, directory):
    path, directory = Path(path).resolve(), Path(directory).resolve()
    return path == directory or directory in path.parents


def _generated_volume(h5_path):
    """Whether a volume file was made by twin.py (the h5 attribute 'generator'); the real volume has no such attribute."""
    import h5py
    try:
        with h5py.File(h5_path, "r") as h:
            return str(h.attrs.get("generator", "")) == TWIN_GENERATOR
    except OSError:
        return False


def _release_other_volumes(path):
    """Free the volume held in memory if it is not `path`'s, before `path`'s is read: fast_reader reads a new volume before
    it drops the old one, so without this a process would hold two volumes (2 GB) for a moment. Volumes still used by an
    open instrument stay in memory whatever is done here."""
    import fast_reader
    held = {Path(key[0]).resolve() for key in fast_reader._VOLUME_CACHE}
    if held and Path(path).resolve() not in held:
        fast_reader._VOLUME_CACHE.clear()
        gc.collect()


def _freeze(action):
    """The accepted action as an immutable copy of plain numbers (called after validation): what the environment executes and
    logs, so that an agent changing its own action object (a numpy array of pass points, a list of heights) afterwards changes
    nothing in the episode or its record. Equal (==) to the action given."""
    if isinstance(action, Column):
        return Column(float(_scalar(action.x)), float(_scalar(action.y)), float(_scalar(action.duration)), float(_scalar(action.top_share)),
                      float(_scalar(action.z_hi)), float(_scalar(action.hold_s)), int(_scalar(action.n_basis)),
                      None if action.direction is None else str(action.direction))
    if isinstance(action, StepColumn):
        return StepColumn(float(_scalar(action.x)), float(_scalar(action.y)), tuple(float(h) for h in np.asarray(action.heights, dtype=float)),
                          tuple(float(r) for r in np.asarray(action.reads_s, dtype=float)), float(_scalar(action.wait_s)), bool(action.descend))
    if isinstance(action, Pass):
        return Pass(float(_scalar(action.z)), tuple((float(x), float(y)) for x, y in np.asarray(action.points, dtype=float)),
                    float(_scalar(action.pixel_dwell)))
    return action


def _require_fresh(saved, volume):
    """A saved reference must exist and be at least as new as its volume, or the benchmark would rebuild it under data/."""
    saved, volume = Path(saved), Path(volume)
    if not saved.exists():
        raise FileNotFoundError(f"no saved reference {saved}; build it first (build_reference, or benchmark.py for the cases)")
    if saved.stat().st_mtime < volume.stat().st_mtime:
        raise RuntimeError(f"the saved reference {saved} is older than its volume {volume}; rebuild it first")


def _benchmark_name(kind):
    """Whether a free agent's label would pass for a benchmark method (benchmark.method_label's names, or a policy class's)."""
    k = " ".join(str(kind).lower().replace("_", " ").split())
    return (k.startswith(("fitted columns", "step and wait")) or k in [m.lower() for m in bm.MODELLED]
            or k.replace(" ", "") in [b.lower() for b in BASELINES])


# --- the scoring side's interpolation, shared by the running error and InterpolatedColumns --------------
def merge_columns(columns):
    """One curve per distinct asked position, in order of first visit: repeats merged per height by inverse variance.
    `columns`: (action, values, stds) triples. Curves with non-finite values or error bars are left out.
    Returns (positions (m, 2), curves (m, n_heights)); m may be 0."""
    groups = {}
    for action, values, stds in columns:
        if np.all(np.isfinite(values)) and np.all(np.isfinite(stds)):
            groups.setdefault((float(action.x), float(action.y)), []).append((values, stds))
    if not groups:
        return np.empty((0, 2)), None
    positions = np.array(list(groups), dtype=float)
    curves = np.empty((len(groups), len(next(iter(groups.values()))[0][0])))
    for m, members in enumerate(groups.values()):
        if len(members) == 1:
            curves[m] = members[0][0]
            continue
        values = np.array([v for v, _ in members])
        stds = np.array([s for _, s in members])
        if np.all(stds > 0.0):
            weights = 1.0 / stds ** 2
            curves[m] = (weights * values).sum(axis=0) / weights.sum(axis=0)
        else:
            curves[m] = values.mean(axis=0)
    return positions, curves


def interpolate(positions, values, where):
    """Delaunay-linear interpolation of `values` (m,) or (m, k) given at `positions` (m, 2), at `where` (p, 2). The nearest
    position is used outside the hull, with fewer than three positions, when they are collinear, or on a Qhull error."""
    out = None
    if len(positions) >= 3 and np.linalg.matrix_rank(positions[1:] - positions[0]) == 2:
        try:
            out = LinearNDInterpolator(positions, values)(where)
        except (QhullError, ValueError):
            out = None
    if out is None:
        out = np.full((len(where),) + np.shape(values)[1:], np.nan)
    bad = ~np.isfinite(out if out.ndim == 1 else out[:, 0])
    if bad.any():
        out[bad] = values[cKDTree(positions).query(where[bad])[1]]
    return out


# --- worlds -------------------------------------------------------------------------------------------
_TRUTH = {}   # generated worlds' true molecule-specific energy, per truth file


@dataclass(frozen=True)
class World:
    """Where an episode runs. Scoring side: an agent sees none of this (TipEnv hands agents env.setup and observations only;
    an agent must not be given the TipEnv itself, whose `world` holds the settings, the reference and the case name).

    name: what the record calls the case; kind: "real" or "generated"; case: key of benchmark.CASES or None;
    settings: what Instrument(**settings) receives; drifting and tracking: as run_one reads them from the case;
    reference and truth_file: scoring side."""
    name: str
    kind: str
    case: object
    settings: dict
    drifting: bool
    tracking: object
    reference: object = field(repr=False, compare=False)
    truth_file: object = None

    @classmethod
    def from_case(cls, case):
        """A case of benchmark.CASES, scored against the reference the benchmark uses for it (benchmark.reference_for)."""
        if case not in bm.CASES:
            raise KeyError(f"unknown case {case!r}; the cases are {sorted(bm.CASES)}")
        entry = bm.CASES[case]
        data_path = entry.get("data_path")
        if data_path is None:
            volume, saved = REAL_VOLUME, Path(REFERENCE_PATH)
        else:
            volume, saved = PROJECT_DIR / data_path, bm.twin_reference_path(data_path, bm.reference_options(case))
        _require_fresh(saved, volume)   # before reference_for, which would otherwise rebuild and write under data/
        truth_file = None
        if data_path is not None:
            from twin import truth_path
            truth = truth_path(volume)
            truth_file = str(truth) if truth.exists() else None
        tracking = entry.get("drift_tracking")
        return cls(name=case, kind="real" if data_path is None else "generated", case=case, settings=bm.instrument_settings(case),
                   drifting="drift_velocity_a_per_s" in entry, tracking=None if tracking is None else dict(tracking),
                   reference=bm.reference_for(case), truth_file=truth_file)

    @classmethod
    def generated(cls, h5_path, reference_path, *, name=None, **instrument_settings):
        """A generated volume (twin.py), scored against `reference_path` (made by build_reference for that volume). No drift.
        instrument_settings: only WORLD_SETTINGS (quality factor, stage time constant, PLL gains, sensor noise, temperature);
        noise, the settling charge, the call length and the scan speed limit are rules and cannot be changed here."""
        h5, saved = Path(h5_path).resolve(), Path(reference_path).resolve()
        if h5 == REAL_VOLUME.resolve():
            raise ValueError("World.generated is for generated volumes; the real volume is World.from_case('simulator default') etc.")
        if not h5.exists():
            raise FileNotFoundError(h5)
        if not _generated_volume(h5):
            raise ValueError(f"{h5} was not made by {TWIN_GENERATOR} (no h5 attribute generator={TWIN_GENERATOR!r})")
        refused = sorted(set(instrument_settings) - set(WORLD_SETTINGS))
        if refused:
            raise ValueError(f"a generated world takes only {WORLD_SETTINGS} among its settings, not {refused} (no drift, no data_path, "
                             f"and the rules' noise, lateral_settle_s, max_call_s and scan_speed_limit_a_per_s stay as they are)")
        bad = [k for k, v in instrument_settings.items() if not (_real(v) and float(v) > 0.0)]
        if bad:
            raise ValueError(f"settings {bad} must be finite numbers > 0")
        if name is not None and (not isinstance(name, str) or name in bm.CASES):
            raise ValueError(f"name {name!r} must be a string that is not a case of benchmark.CASES (a record would pass for that case's)")
        _require_fresh(saved, h5)
        reference = Reference.load(saved)
        if reference.meta.get("data_file") != h5.name:
            raise ValueError(f"the reference {saved} was built for {reference.meta.get('data_file')!r}, not for {h5.name!r}")
        reference.check_masks()   # an empty mask would fail only at scoring, after the episode
        from twin import truth_path
        truth = truth_path(h5)
        if truth.exists():
            with np.load(truth, allow_pickle=False) as f:
                tz = f["z"]
            if len(tz) != len(reference.z) or not np.allclose(tz, reference.z):
                raise ValueError(f"the truth {truth.name} is on heights to {tz[-1]:g} A, the reference {saved.name} on heights to "
                                 f"{reference.z[-1]:g} A: build the reference with the default z_top_molecule (10 A)")
        settings = {k: float(v) for k, v in instrument_settings.items()}
        return cls(name=name or h5.stem, kind="generated", case=None, settings=dict(settings, data_path=str(h5)),
                   drifting=False, tracking=None, reference=reference, truth_file=str(truth) if truth.exists() else None)

    @property
    def data_path(self):
        """The volume file this world reads."""
        from fast_reader import DATA_PATH
        return Path(self.settings.get("data_path", DATA_PATH))

    def open(self, seed):
        """A fresh instrument in this world, wrapped as run_one wraps it. Returns (instrument, tracker or None)."""
        from instrument import Instrument
        _release_other_volumes(self.data_path)
        instrument = Instrument(seed=seed, **self.settings)
        tracker = bm.DriftTracking(instrument, track=bool(self.tracking), **(self.tracking or {})) if self.drifting else None
        return instrument, tracker

    def bounds(self):
        """The scan frame and height range, as the instrument will report them."""
        from fast_reader import DATA_PATH, FastSimulator
        _release_other_volumes(self.data_path)
        simulator = FastSimulator(self.settings.get("data_path", DATA_PATH))
        try:
            return simulator.get_bounds()
        finally:
            simulator.close()

    def truth_energy(self):
        """Scoring side: the twin's true molecule-specific energy [y, x, z] on the reference lattice, or None; referred to
        the reference's own substrate region (by default the corner squares, as twin.Truth.molecule_energy)."""
        if self.truth_file is None:
            return None
        if self.case is not None:
            return bm.twin_truth_energy(bm.CASES[self.case]["data_path"], bm.reference_options(self.case))
        region = self.reference.corner_mask
        key = (self.truth_file, os.path.getmtime(self.truth_file), bm._region_digest(region))   # per region: two references of one volume
        if key not in _TRUTH:
            from twin import load_truth
            truth = load_truth(self.truth_file)
            energy = truth.molecule_energy()
            if energy.shape != self.reference.energy.shape or not np.allclose(truth.z, self.reference.z):
                raise ValueError(f"the truth {self.truth_file} is not on the reference lattice")
            if not default_corners(region):   # a reference with its own substrate region (17 Dec)
                energy = truth.molecule_energy(substrate_mask=region)
            del truth
            _TRUTH.clear()
            _TRUTH[key] = energy
        return _TRUTH[key]

    def world_record(self, instrument, tracker):
        """Scoring side: the record's extra fields for this world (read before the instrument is closed)."""
        if self.case is not None:
            return bm.world_record(self.case, instrument, tracker)
        return dict(range_backoffs=int(instrument.range_backoffs))


def build_reference(h5_path, reference_path, **options):
    """Reference.build on a generated volume (twin.py), saved whole or not at all to `reference_path` (.npz). Refuses
    anything inside the project's data/ (the real reference, the twin references, the benchmark cache, the twins). Returns
    the path. A rebuild of a benchmark twin equals data/derived/twin_refs/ in every array taken from the data; its conversion
    matrices differ in the last bits (2.4e-13 in to_energy), so scores differ at 1e-14 relative (check_env.py 4.1, 4.3).
    options: Reference.build's options for other systems (molecule_fraction, kernel_a, corner_a, substrate_mask, ...); a
    reference with an empty molecule mask or substrate region is refused here, at build."""
    target = Path(reference_path).resolve()
    if target == Path(REFERENCE_PATH).resolve() or _inside(target, DATA_DIR) or _inside(target, bm.TWIN_REF_DIR) or _inside(target, bm.CACHE_DIR):
        raise ValueError(f"build_reference refuses {target}: nothing inside the project's data/ is to be written")
    if target.suffix != ".npz":
        raise ValueError("the reference path must end in .npz")
    if not _generated_volume(h5_path):
        raise ValueError(f"{h5_path} was not made by {TWIN_GENERATOR}; build_reference is for generated volumes")
    built = Reference.build(Path(h5_path), **options)
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(f"{target.stem}.partial{os.getpid()}.npz")
    built.save(partial)
    del built
    os.replace(partial, target)
    return target


# --- estimators ---------------------------------------------------------------------------------------
class InterpolatedColumns:
    """The default estimate for agents: the columns (repeats merged) interpolated linearly across the surface at every
    height, nearest column outside their hull; substrate from the columns in the corner squares, else the estimate's
    own corner mean. No error bars. The running error is this estimate's energy score. Not a benchmark method."""

    name = "interpolated columns"

    def estimate(self, data):
        lattice = data.lattice
        ny, nx, nz = len(lattice.y), len(lattice.x), len(lattice.z)
        positions, curves = merge_columns(data.columns)
        if len(positions) == 0:
            df, substrate = np.zeros((ny, nx, nz)), np.zeros(nz)
        else:
            xx, yy = np.meshgrid(lattice.x, lattice.y)
            df = interpolate(positions, curves, np.column_stack([xx.ravel(), yy.ravel()])).reshape(ny, nx, nz)
            corner = [k for k, (x, y) in enumerate(positions) if in_corner(lattice, x, y)]
            substrate = np.mean(curves[corner], axis=0) if corner else df[lattice.corner_mask].mean(axis=0)
        measured = []
        for action in data.actions:
            if isinstance(action, Pass):
                measured.extend((float(x), float(y)) for x, y in np.asarray(action.points, dtype=float))
            else:
                measured.append((float(action.x), float(action.y)))
        measured = np.array(measured, dtype=float).reshape(-1, 2)
        xy = np.array([(float(a.x), float(a.y)) for a, _, _ in data.columns], dtype=float).reshape(-1, 2)
        columns = dict(xy=xy, values=np.array([v for _, v, _ in data.columns]).reshape(len(xy), nz),
                       stds=np.array([s for _, _, s in data.columns]).reshape(len(xy), nz),
                       is_step=np.array([isinstance(a, StepColumn) for a, _, _ in data.columns], dtype=bool),
                       merged_xy=positions, measured_xy=measured,
                       sensor=np.array([data.sensor.f0_hz, data.sensor.stiffness_n_per_m, data.sensor.amplitude_pm]))
        info = dict(estimator=self.name, n_columns=len(data.columns), n_positions_merged=int(len(positions)))
        return Parts(df, None, substrate, None, info, measured, columns)


def baseline_plan(spec, bounds, lattice):
    """A benchmark policy (spec = (class name, settings)) as a script of moves, in GridPolicy.run's order.
    Returns (policy, xs, ys, extra, start, actions)."""
    policy = bm.make_policy(spec)
    xs, ys, extra = policy.positions(bounds, lattice)
    start = (float(xs[0]), float(ys[0]))
    grid = [(float(xs[i]), float(ys[j])) for j, i in serpentine(xs, ys)]
    actions, descend = [], False
    for k, (x, y) in enumerate(grid + list(extra)):
        is_extra = k >= len(grid)
        if isinstance(policy, StepAndWait):
            actions.append(StepColumn(x, y, tuple(float(h) for h in policy.heights), tuple(float(r) for r in policy.reads),
                                      policy.wait_s, descend))
            descend = not descend   # StepAndWait's own toggle: ascending first, flipped once per column, extras included
        elif isinstance(policy, ModelledColumns) and is_extra:
            actions.append(Column(x, y, duration=policy.corner_duration, top_share=0.5, z_hi=policy.z_hi, hold_s=policy.hold_s,
                                  n_basis=policy.n_basis))
        elif isinstance(policy, FittedColumns):
            actions.append(Column(x, y, duration=policy.duration, top_share=policy.top_share, z_hi=policy.z_hi, hold_s=policy.hold_s,
                                  n_basis=policy.n_basis))
        else:
            raise ValueError(f"no plan for policy {spec[0]}")
    return policy, xs, ys, extra, start, actions


class GridEstimator:
    """A benchmark policy's own estimate (GridPolicy.estimate), for an episode whose moves are exactly its plan."""

    def __init__(self, spec, bounds, lattice):
        self.spec = (str(spec[0]), dict(spec[1]))
        if self.spec[0] not in BASELINES:
            raise ValueError(f"GridEstimator is for the benchmark's policies {BASELINES}")
        self.policy, self.xs, self.ys, self.extra, self.start, self.actions = baseline_plan(self.spec, bounds, lattice)
        self.bounds = {k: (float(v[0]), float(v[1])) for k, v in bounds.items()}   # the frame the plan was made for
        self.name = bm.method_label(self.spec)

    def estimate(self, data):
        if tuple(float(v) for v in data.start) != self.start:
            raise EstimatorMismatch(f"the episode started at {tuple(data.start)}, the plan at {self.start}")
        if len(data.actions) != len(self.actions):
            raise EstimatorMismatch(f"the episode made {len(data.actions)} moves, the plan has {len(self.actions)}")
        for k, (made, planned) in enumerate(zip(data.actions, self.actions)):
            try:
                same = bool(made == planned)
            except Exception:   # noqa: BLE001 (an array inside an action: not the plan)
                same = False
            if not same:
                raise EstimatorMismatch(f"move {k} was {made!r}, the plan's is {planned!r}")
        p, xs, ys, lattice = self.policy, self.xs, self.ys, data.lattice
        nz = len(lattice.z)
        values, stds = np.empty((len(ys), len(xs), nz)), np.empty((len(ys), len(xs), nz))
        corner_curves, measured, extra_curves, extra_stds = [], [], [], []
        n_grid = len(xs) * len(ys)
        for (j, i), (_, v, s) in zip(serpentine(xs, ys), data.columns[:n_grid]):   # GridPolicy.run's order
            values[j, i], stds[j, i] = v, s
            measured.append((float(xs[i]), float(ys[j])))
            if in_corner(lattice, xs[i], ys[j]):
                corner_curves.append(values[j, i])
        for (x, y), (_, v, s) in zip(self.extra, data.columns[n_grid:]):
            measured.append((x, y))
            corner_curves.append(v)
            extra_curves.append(v)
            extra_stds.append(s)
        p.extra_curves, p.extra_stds = extra_curves, extra_stds
        sensor = data.sensor
        columns = dict(xs=np.asarray(xs), ys=np.asarray(ys), values=values, stds=stds, corner_curves=np.array(corner_curves),
                       extra_curves=np.array(extra_curves), extra_stds=np.array(extra_stds), measured_xy=np.array(measured),
                       sensor=np.array([sensor.f0_hz, sensor.stiffness_n_per_m, sensor.amplitude_pm]))
        df, std, substrate, energy_std, info = p.estimate(sensor, xs, ys, values, stds, lattice, corner_curves)
        return Parts(df, std, substrate, energy_std, info, np.array(measured), columns)


def parts_from_columns(spec, saved_npz, lattice):
    """The scoring half alone: a benchmark policy's estimate from saved columns (a run's .npz, or its dict), as
    benchmark.rescore makes it."""
    saved = saved_npz if isinstance(saved_npz, dict) else dict(np.load(saved_npz))
    policy = bm.make_policy(spec)
    policy.extra_curves, policy.extra_stds = list(saved["extra_curves"]), list(saved["extra_stds"])
    f0, stiffness, amplitude = saved["sensor"]
    sensor = SimpleNamespace(f0_hz=float(f0), stiffness_n_per_m=float(stiffness), amplitude_pm=float(amplitude))
    df, std, substrate, energy_std, info = policy.estimate(sensor, saved["xs"], saved["ys"], saved["values"], saved["stds"], lattice,
                                                           list(saved["corner_curves"]))
    return Parts(df, std, substrate, energy_std, info, saved["measured_xy"], saved)


def score(world, parts, label, seed, acquisition):
    """The record benchmark.run_one would write, from an estimate and the acquisition's numbers.
    acquisition: time_s, settle_s, n_calls, calibrated_q, calibrated_tau_s, compute_s, and `world` (world_record)."""
    ref = world.reference
    kind, settings = label
    baseline = kind in BASELINES
    energy = ref.score_energy(parts.df, energy_std=parts.energy_std, substrate_df=parts.substrate_df)
    energy["substrate_part_mev"] = bm.substrate_part_mev(ref, parts.substrate_df)
    time_s, settle_s = acquisition["time_s"], acquisition["settle_s"]
    record = dict(case=world.name, policy=kind, method=bm.method_label(label) if baseline else kind, settings=settings, seed=seed,
                  pitch=settings["pitch"] if baseline else settings.get("pitch"), info=parts.info,
                  time_s=time_s, free_jump_time_s=time_s - settle_s, settle_s=settle_s, n_calls=acquisition["n_calls"],
                  n_positions=int(len(parts.measured_xy)), compute_s=acquisition["compute_s"],
                  calibrated_q=acquisition["calibrated_q"], calibrated_tau_s=acquisition["calibrated_tau_s"],
                  df=ref.score_frequency_shift(parts.df, std_hat=parts.std, measured_xy=parts.measured_xy), energy=energy)
    record.update(acquisition.get("world") or {})
    if world.truth_file is not None:
        record["truth"] = bm.truth_scores(ref, parts.df, parts.substrate_df, world.truth_energy())
    return record


# --- the environment -------------------------------------------------------------------------------------
class TipEnv:
    """The benchmark as an environment. See the module text."""

    def __init__(self, world="simulator default", *, reward="rate", time_price_mev_per_s=0.0, max_time_s=None, training=False):
        self.world = world if isinstance(world, World) else World.from_case(world)   # scoring side: never hand the env to an agent
        if training and (self.world.data_path.resolve() == REAL_VOLUME.resolve() or not _generated_volume(self.world.data_path)):
            raise ValueError("training=True: a learner must not see rewards computed from the real volume; use a generated world "
                             f"(a volume made by {TWIN_GENERATOR}, checked on the file, not on the world's label)")
        if reward not in ("rate", "delta"):
            raise ValueError("reward is 'rate' or 'delta'")
        if not (_real(time_price_mev_per_s) and time_price_mev_per_s >= 0.0):
            raise ValueError("time_price_mev_per_s must be a finite number >= 0")
        if reward == "rate" and time_price_mev_per_s != 0.0:
            raise ValueError("the time price belongs to the 'delta' reward; 'rate' already divides by the time")
        if max_time_s is not None and not (_real(max_time_s) and max_time_s > 0.0):
            raise ValueError("max_time_s must be a positive number or None")
        self.reward_mode, self.time_price_mev_per_s, self.training = reward, float(time_price_mev_per_s), bool(training)
        self.max_time_s = None if max_time_s is None else float(max_time_s)
        ref = self.world.reference
        bounds = {k: (float(v[0]), float(v[1])) for k, v in self.world.bounds().items()}
        # the environment's own copies (validation, the reward, the estimators' input) ...
        self._bounds = bounds
        self._lattice = _ro_lattice(ref)
        self._heights = _ro(ref.z)
        # ... and separate read-only copies for agents: changing what an agent was handed changes nothing here
        self.setup = SimpleNamespace(bounds=MappingProxyType(dict(bounds)), lattice=_ro_lattice(ref),
                                     heights=_ro(ref.z), max_time_s=self.max_time_s)
        self._z_lattice = (float(np.min(ref.z)), float(np.max(ref.z)))   # a column must cover these heights
        self.sensor = None
        self._seeds = np.random.default_rng()   # reset(seed=None) draws its seed here (operating-system entropy)
        # scoring side: the molecule's pixels, the corner squares' pixels, the reference energy at the closest plane
        xx, yy = np.meshgrid(ref.x, ref.y)
        self._score_mol_xy = np.column_stack([xx[ref.molecule_mask], yy[ref.molecule_mask]])
        self._score_cor_xy = np.column_stack([xx[ref.corner_mask], yy[ref.corner_mask]])
        self._score_truth0 = np.array(ref.energy[:, :, 0][ref.molecule_mask], dtype=float)
        self._score_row = np.array(ref.to_energy[0], dtype=float)
        self._score_e0 = float(np.sqrt(np.mean(self._score_truth0 ** 2)))
        self._instrument = self._tracker = self._dev = None
        self._running = self._ended = False

    # --- episode start ---------------------------------------------------------------------------
    def reset(self, seed=None, *, start=None, estimator=None, label=None):
        """A fresh instrument: approach at `start` and self-calibration. Returns (obs, info).
        seed: the noise realisation; None draws a fresh one (operating-system entropy; the record gives the seed used).
        start: (x, y) of the approach; default the plan's first position for a GridEstimator, else the frame's centre.
        estimator: what turns the columns into the final estimate (default InterpolatedColumns). label: (policy, settings)
        for the record; a benchmark policy's label needs that policy's GridEstimator, and a free agent's label may not
        pass for a benchmark method. Everything is checked before the instrument is opened: a refused reset changes nothing."""
        wall = time.time()
        if label is None and isinstance(estimator, GridEstimator):
            label = estimator.spec
        label = ("agent", {}) if label is None else (str(label[0]), dict(label[1]))
        if label[0] in BASELINES and not (isinstance(estimator, GridEstimator) and estimator.spec == label):
            raise EstimatorMismatch(f"a {label[0]} label needs GridEstimator({label!r}, ...) as its estimator")
        if isinstance(estimator, GridEstimator) and estimator.spec != label:
            raise EstimatorMismatch(f"the GridEstimator is for {estimator.spec!r}, the label is {label!r}")
        if label[0] not in BASELINES and _benchmark_name(label[0]):
            raise ValueError(f"the label {label[0]!r} would pass for a benchmark method; name a free agent otherwise")
        estimator = InterpolatedColumns() if estimator is None else estimator
        if not callable(getattr(estimator, "estimate", None)):
            raise TypeError("an estimator needs an estimate(data) method")
        bounds = self._bounds
        if isinstance(estimator, GridEstimator):
            if estimator.bounds != bounds:
                raise EstimatorMismatch(f"the GridEstimator's plan was made for the frame {estimator.bounds}, this world's is {bounds}")
            if start is None:
                start = estimator.start
        if start is None:
            start = (0.5 * (bounds["x"][0] + bounds["x"][1]), 0.5 * (bounds["y"][0] + bounds["y"][1]))
        try:
            start = tuple(start)
        except TypeError:
            raise InvalidAction("start must be (x, y)") from None
        reason = self._xy_reason(*start, what="start") if len(start) == 2 else "start must be (x, y)"
        if reason:
            raise InvalidAction(reason)
        start = (float(_scalar(start[0])), float(_scalar(start[1])))
        if isinstance(estimator, GridEstimator) and start != estimator.start:
            raise EstimatorMismatch(f"the episode would start at {start}, the GridEstimator's plan at {estimator.start}")
        seed = int(self._seeds.integers(1, 2 ** 31 - 1)) if seed is None else int(seed)
        self._close_instrument(drop=True)
        self._running, self._ended = False, False
        instrument, tracker = self.world.open(seed)
        if {k: (float(v[0]), float(v[1])) for k, v in instrument.bounds.items()} != bounds:
            instrument.close()
            raise RuntimeError("the instrument's frame is not the world's")
        dev = instrument if tracker is None else tracker
        self._instrument, self._tracker, self._dev = instrument, tracker, dev
        try:
            dev.start(start[0], start[1])
            dev.calibrate()
        except Exception as error:
            self._close_instrument(drop=False)
            raise EpisodeFailed(f"approach or calibration failed: {error!r}") from error
        if self.max_time_s is not None and instrument.elapsed_s >= self.max_time_s:
            self._close_instrument(drop=False)
            raise ValueError(f"max_time_s {self.max_time_s} s leaves no time after the approach and calibration ({instrument.elapsed_s:.2f} s)")
        self._seed, self._label, self._estimator = seed, label, estimator
        self._start = start
        self._actions, self._columns, self._passes, self._kinds, self._last = [], [], [], [], None
        cap = 64
        self._buf_xy, self._buf_df, self._buf_std = np.empty((cap, 2)), np.empty((cap, len(self._heights))), np.empty((cap, len(self._heights)))
        self._n_moves = self._n_columns = self._n_passes = 0
        self._wall_reset = wall
        self._reset_time_s = float(instrument.elapsed_s)
        self._compute = dict(reset_s=0.0, moves_s=0.0, rewards_s=0.0, estimate_s=0.0, score_s=0.0)
        self._reward_sum = self._reward_dt_sum = 0.0
        self._e = self._score_e0
        self._trace = [(self._reset_time_s, self._e)]
        self.sensor = SimpleNamespace(f0_hz=float(instrument.f0_hz), stiffness_n_per_m=float(instrument.stiffness_n_per_m),
                                      amplitude_pm=float(instrument.amplitude_pm))
        self._running = True
        reference = tracker.reference if tracker is not None else None
        info = dict(reset_time_s=self._reset_time_s, sensor=dict(vars(self.sensor)),
                    drift_reference=None if reference is None else _plain(reference))
        info.update(bm.damping_record(instrument.calibration))   # only when calibrate() could not trust its lateral steps (17 Dec)
        self._compute["reset_s"] = time.time() - wall
        return self._observation(), info

    # --- moves ----------------------------------------------------------------------------------
    def check(self, action):
        """None if `action` would be accepted now, else the reason it would be refused. Touches nothing."""
        if not self._running:
            return "the episode has ended: call reset() for a new one" if self._ended else "no episode is running: call reset() first"
        if isinstance(action, Finish):
            return None
        if isinstance(action, Column):
            return self._column_reason(action)
        if isinstance(action, StepColumn):
            return self._step_reason(action)
        if isinstance(action, Pass):
            return self._pass_reason(action)
        return f"unknown action {type(action).__name__}: use Column, StepColumn, Pass or Finish"

    def _xy_reason(self, x, y, what="position"):
        if not (_real(x) and _real(y)):
            return f"{what} ({x!r}, {y!r}) must be two finite numbers"
        (x0, x1), (y0, y1) = self._bounds["x"], self._bounds["y"]
        if not (x0 <= float(x) <= x1 and y0 <= float(y) <= y1):
            return f"{what} ({x}, {y}) is outside the scan frame [{x0}, {x1}] x [{y0}, {y1}]"
        return None

    def _column_reason(self, a):
        reason = self._xy_reason(a.x, a.y)
        if reason:
            return reason
        z_top = self._bounds["z"][1]
        if not _within(a.z_hi, self._z_lattice[1], z_top):   # below the lattice's top the heights above z_hi would be made up
            return f"z_hi {a.z_hi!r} must be a number in [{self._z_lattice[1]}, {z_top}] (a column covers every lattice height)"
        if not _within(a.duration, *COLUMN_DURATION_S):
            return f"duration {a.duration!r} must be a number in {list(COLUMN_DURATION_S)} s"
        if not _within(a.top_share, *UNIT_RANGE):
            return f"top_share {a.top_share!r} must be a number in [0, 1]"
        if not _within(a.hold_s, *UNIT_RANGE):
            return f"hold_s {a.hold_s!r} must be a number in [0, 1] s"
        n_basis = _scalar(a.n_basis)
        if not (isinstance(n_basis, numbers.Integral) and not isinstance(n_basis, (bool, np.bool_))
                and COLUMN_N_BASIS[0] <= int(n_basis) <= COLUMN_N_BASIS[1]):
            return f"n_basis {a.n_basis!r} must be an integer in {list(COLUMN_N_BASIS)}"
        if not (a.direction is None or (isinstance(a.direction, str) and a.direction in ("down", "up"))):
            return f"direction {a.direction!r} must be None, 'down' or 'up'"
        return None

    @staticmethod
    def _numbers(values):
        try:
            raw = np.asarray(values)
        except Exception:   # noqa: BLE001
            return None
        if raw.dtype.kind not in "iuf" or raw.ndim != 1:
            return None
        try:
            out = raw.astype(float)
        except (OverflowError, TypeError, ValueError):
            return None
        return out if np.all(np.isfinite(out)) else None

    def _step_reason(self, a):
        reason = self._xy_reason(a.x, a.y)
        if reason:
            return reason
        z_lo, z_top = self._bounds["z"]
        heights, reads = self._numbers(a.heights), self._numbers(a.reads_s)
        if heights is None or not STEP_HEIGHTS[0] <= len(heights) <= STEP_HEIGHTS[1]:
            return f"heights must be a sequence of {STEP_HEIGHTS[0]} to {STEP_HEIGHTS[1]} finite numbers"
        if np.any(np.diff(heights) <= 0.0):
            return "heights must be strictly increasing (descend=True reads them from the top)"
        if heights[0] < z_lo or heights[-1] > z_top:
            return f"heights must lie in [{z_lo}, {z_top}]"
        if heights[0] > self._z_lattice[0] or heights[-1] < self._z_lattice[1]:   # else the curve beyond them would be made up
            return f"heights must reach from {self._z_lattice[0]} or below to {self._z_lattice[1]} or above (every lattice height is covered)"
        if reads is None or len(reads) != len(heights):
            return "reads_s must give one finite read time per height"
        if np.any(reads < STEP_READ_S[0]) or np.any(reads > STEP_READ_S[1]):
            return f"every read must lie in {list(STEP_READ_S)} s"
        if not _within(a.wait_s, *UNIT_RANGE):
            return f"wait_s {a.wait_s!r} must be a number in [0, 1] s"
        if float(np.sum(reads)) + len(heights) * float(_scalar(a.wait_s)) > MOVE_MAX_DWELL_S:
            return f"a step column's waits and reads may add up to {MOVE_MAX_DWELL_S:g} s at most"
        if not isinstance(a.descend, (bool, np.bool_)):
            return f"descend {a.descend!r} must be True or False"
        return None

    def _pass_reason(self, a):
        z_lo, z_top = self._bounds["z"]
        if not _within(a.z, z_lo, z_top):
            return f"z {a.z!r} must be a number in [{z_lo}, {z_top}]"
        try:
            raw = np.asarray(a.points)
        except Exception:   # noqa: BLE001
            return "points must be (x, y) pairs"
        if raw.dtype.kind not in "iuf" or raw.ndim != 2 or raw.shape[1] != 2:
            return "points must be (x, y) pairs of numbers"
        if not 1 <= len(raw) <= PASS_MAX_POINTS:
            return f"a pass takes 1 to {PASS_MAX_POINTS} points"
        points = raw.astype(float)
        (x0, x1), (y0, y1) = self._bounds["x"], self._bounds["y"]
        if not (np.all(np.isfinite(points)) and np.all((points[:, 0] >= x0) & (points[:, 0] <= x1) & (points[:, 1] >= y0) & (points[:, 1] <= y1))):
            return "every point of a pass must be finite and inside the scan frame"
        if not _within(a.pixel_dwell, *PASS_DWELL_S):
            return f"pixel_dwell {a.pixel_dwell!r} must be a number in {list(PASS_DWELL_S)} s"
        if len(points) * float(_scalar(a.pixel_dwell)) > MOVE_MAX_DWELL_S:
            return f"a pass's points x pixel_dwell may add up to {MOVE_MAX_DWELL_S:g} s at most ({len(points)} x {a.pixel_dwell})"
        return None

    def step(self, action):
        """One move. Returns (obs, reward, terminated, truncated, info)."""
        reason = self.check(action)
        if reason is not None:
            raise InvalidAction(reason)
        if isinstance(action, Finish):
            return self._end(0.0, 0.0, dict(dt_s=0.0, n_calls=0, n_drift_checks=0), terminated=True, truncated=False)
        action = _freeze(action)   # executed and logged as an immutable copy: changing the agent's object later changes nothing
        wall = time.time()
        inst, tracker = self._instrument, self._tracker
        t0, calls0 = inst.elapsed_s, inst.n_calls
        checks0 = len(tracker.checks) if tracker is not None else 0
        try:
            if isinstance(action, Column):
                values, stds, last = self._do_column(action)
            elif isinstance(action, StepColumn):
                values, stds, last = self._do_step(action)
            else:
                values = stds = None
                last = self._do_pass(action)
        except Exception as error:
            self._close_instrument(drop=False)
            self._running, self._ended = False, True
            raise EpisodeFailed(f"the instrument raised inside an accepted {type(action).__name__}: {error!r}; no record") from error
        dt = float(inst.elapsed_s - t0)
        calls = int(inst.n_calls - calls0)
        checks = list(tracker.checks[checks0:]) if tracker is not None else []
        last.update(dt_s=dt, n_calls=calls, drift_checks=[_plain(c) for c in checks])
        self._last = {k: last[k] for k in LAST_KEYS["common"] + LAST_KEYS[last["kind"]]}
        self._actions.append(action)
        self._n_moves += 1
        column = values is not None
        if column:
            self._append_column(action, values, stds)
        self._compute["moves_s"] += time.time() - wall
        # the reward: scoring side, never touches the instrument
        e_before = self._e
        self._e = self._running_error() if column else e_before
        self._trace.append((float(inst.elapsed_s), self._e))
        drop = e_before - self._e
        if self.reward_mode == "rate":
            reward = drop / dt if column and dt > 0.0 else 0.0
        else:
            reward = drop - self.time_price_mev_per_s * dt
        info = dict(dt_s=dt, n_calls=calls, n_drift_checks=len(checks))
        if self.max_time_s is not None and inst.elapsed_s >= self.max_time_s:
            return self._end(reward, dt, info, terminated=False, truncated=True)
        self._reward_sum += reward
        self._reward_dt_sum += reward * dt
        return self._observation(), reward, False, False, info

    def _do_column(self, a):
        kwargs = dict(z_hi=float(a.z_hi), duration=float(a.duration), hold_s=float(a.hold_s), top_share=float(a.top_share),
                      n_basis=int(a.n_basis))
        if a.direction is not None:
            kwargs["direction"] = a.direction
        res = self._dev.column(float(a.x), float(a.y), **kwargs)
        inside = np.clip(self._heights, 0.0, float(a.z_hi))
        values, stds = res.fit(inside), res.fit.std(inside)
        # res.x, res.y, res.z_samples (and z_min) are where the instrument believes it got to: left out (LAST_KEYS)
        last = dict(kind="column", x=float(a.x), y=float(a.y), t_start=float(res.t_start), t_end=float(res.t_end), direction=str(res.direction),
                    z_hi=float(res.z_hi), current_na=_ro(res.current_na))
        return values, stds, last

    def _do_step(self, a):
        x, y = float(a.x), float(a.y)
        hs = np.asarray(a.heights, dtype=float)
        order = range(len(hs) - 1, -1, -1) if a.descend else range(len(hs))
        readings = {float(hs[k]): self._dev.point(x, y, float(hs[k]), float(a.wait_s), float(a.reads_s[k])) for k in order}
        shift = np.array([readings[float(z)].shift_hz for z in hs])
        std = np.array([readings[float(z)].std_hz for z in hs])
        inside = np.clip(self._heights, hs[0], hs[-1])
        values, stds = Akima1DInterpolator(hs, shift, method="makima")(inside), np.interp(inside, hs, std)
        first, final = readings[float(hs[order[0]])], readings[float(hs[order[-1]])]
        # the readings' x, y and z (where the instrument believes it got to) are left out (LAST_KEYS); heights are the ones asked
        last = dict(kind="step", x=x, y=y, t_start=float(first.t_start), t_end=float(final.t_end), descend=bool(a.descend), heights=_ro(hs),
                    shift_hz=_ro(shift), std_hz=_ro(std), current_na=_ro([readings[float(z)].current_na for z in hs]))
        return values, stds, last

    def _do_pass(self, a):
        points = np.asarray(a.points, dtype=float)
        res = self._dev.scan_pass(float(a.z), points, pixel_dwell=float(a.pixel_dwell))
        # res.points and res.heights (where the instrument believes it got to) are left out (LAST_KEYS); points are the ones asked
        last = dict(kind="pass", x=float(points[0, 0]), y=float(points[0, 1]), t_start=float(res.t_start), t_end=float(res.t_end), z=float(a.z),
                    points=_ro(points), shift_hz=_ro(res.shift_hz), std_hz=_ro(res.std_hz), current_na=_ro(res.current_na),
                    current_se_na=_ro(res.current_se_na))
        self._passes.append((a, {k: last[k] for k in ("points", "shift_hz", "std_hz", "current_na", "current_se_na")}))
        self._n_passes += 1
        return last

    def _append_column(self, action, values, stds):
        n = self._n_columns
        if n == len(self._buf_df):   # grow; observations already handed out keep their own (unchanged) rows
            self._buf_xy, self._buf_df, self._buf_std = (np.concatenate([b, np.empty_like(b)]) for b in (self._buf_xy, self._buf_df, self._buf_std))
        self._buf_xy[n] = float(action.x), float(action.y)
        self._buf_df[n], self._buf_std[n] = values, stds
        self._columns.append((action, values, stds))
        self._kinds.append("step" if isinstance(action, StepColumn) else "column")
        self._n_columns += 1

    def _observation(self):
        inst, n = self._instrument, self._n_columns
        v, se = inst.drift_velocity
        cal = inst.calibration

        def rows(buffer):
            view = buffer[:n]
            view.setflags(write=False)
            return view

        return dict(time_s=float(inst.elapsed_s), settle_s=float(inst.settle_s), free_jump_time_s=float(inst.free_jump_time_s),
                    n_calls=int(inst.n_calls), n_moves=self._n_moves, n_columns=n,
                    budget_left_s=None if self.max_time_s is None else float(self.max_time_s - inst.elapsed_s),
                    calibration={f.name: float(getattr(cal, f.name)) for f in fields(cal)},
                    drift_velocity=_ro(v), drift_velocity_se=_ro(se),
                    xy=rows(self._buf_xy), df=rows(self._buf_df), std=rows(self._buf_std), kind=tuple(self._kinds), last=self._last)

    # --- scoring side ---------------------------------------------------------------------------
    def _running_error(self):
        """E_t: the energy score of InterpolatedColumns on the columns so far, at the closest plane only (meV)."""
        wall = time.time()
        positions, curves = merge_columns(self._columns)
        if len(positions) <= 1:   # a single position: the estimate is flat, the substrate removes it all
            error = self._score_e0
        else:
            a = curves @ self._score_row
            lattice = self._lattice
            corner = [k for k, (x, y) in enumerate(positions) if in_corner(lattice, x, y)]
            b = float(np.mean(a[corner])) if corner else float(np.mean(interpolate(positions, a, self._score_cor_xy)))
            error = float(np.sqrt(np.mean((interpolate(positions, a, self._score_mol_xy) - b - self._score_truth0) ** 2)))
        self._compute["rewards_s"] += time.time() - wall
        return error

    def scoring_trace(self):
        """Scoring side: [(time_s, running error in meV)] from reset to now, one entry per move."""
        return list(self._trace)

    # --- episode end ------------------------------------------------------------------------------
    def _end(self, reward, dt, info, terminated, truncated):
        inst, tracker = self._instrument, self._tracker
        obs = self._observation()
        time_s, settle_s, n_calls, cal = float(inst.elapsed_s), float(inst.settle_s), int(inst.n_calls), inst.calibration
        n_checks = len(tracker.checks) if tracker is not None else 0
        world_fields = self.world.world_record(inst, tracker)   # scoring side; reads the simulator before it is closed
        self._close_instrument(drop=False)
        self._running, self._ended = False, True
        wall = time.time()
        data = EpisodeData(self._start, tuple(self._actions), tuple(self._columns), tuple(self._passes), self.sensor, self._lattice,
                           MappingProxyType(dict(self._bounds)))
        parts = self._estimator.estimate(data)   # EstimatorMismatch propagates: no record
        self._check_measured(parts.measured_xy)   # the record's n_positions and held-out pixels come from it
        self._compute["estimate_s"] = time.time() - wall
        wall = time.time()
        acquisition = dict(time_s=time_s, settle_s=settle_s, n_calls=n_calls, calibrated_q=cal.quality_factor, calibrated_tau_s=cal.tau_z,
                           compute_s=float("nan"), world=world_fields)
        record = score(self.world, parts, self._label, self._seed, acquisition)
        record.update(bm.damping_record(cal))   # as run_one: only when calibrate() fell back (17 Dec)
        self._compute["score_s"] = time.time() - wall
        record["compute_s"] = time.time() - self._wall_reset
        e_final = float(record["energy"]["rms_closest_plane_mev"])
        correction = (self._e - e_final) if self.reward_mode == "delta" else 0.0
        reward += correction
        self._reward_sum += reward
        self._reward_dt_sum += reward * dt
        kind = self._label[0]
        summary = dict(env_version=ENV_VERSION, world=self.world.name, world_kind=self.world.kind, world_settings=_jsonable(self.world.settings),
                       training=self.training, seed=self._seed,
                       label=[kind, self._label[1]], estimator=type(self._estimator).__name__, reward=self.reward_mode,
                       time_price_mev_per_s=self.time_price_mev_per_s, max_time_s=self.max_time_s,
                       e0_mev=self._score_e0, e_running_end_mev=self._e, e_final_mev=e_final, finish_correction_mev=correction,
                       removed_per_s_mev=(self._score_e0 - e_final) / time_s, trace=[[t, e] for t, e in self._trace],
                       time_s=time_s, reset_time_s=self._reset_time_s, n_moves=self._n_moves, n_columns=self._n_columns,
                       n_passes=self._n_passes, n_drift_checks=n_checks, reward_sum=self._reward_sum, reward_dt_sum=self._reward_dt_sum,
                       reward_compute_s=self._compute["rewards_s"], compute_s=dict(self._compute),
                       terminated=bool(terminated), truncated=bool(truncated),
                       benchmark_key=bm.run_key(self.world.case, self._label, self._seed) if kind in BASELINES and self.world.case is not None else None)
        info = dict(info, record=record, columns=parts.columns, episode=summary)
        return obs, reward, bool(terminated), bool(truncated), info

    def _check_measured(self, measured_xy):
        """An estimate may claim only positions the episode measured, each no more often than it was measured: the record's
        n_positions and the pixels held out of the frequency-shift score come from these claims."""
        logged = Counter()
        for action in self._actions:
            if isinstance(action, Pass):
                logged.update(action.points)
            else:
                logged[(action.x, action.y)] += 1
        claimed = Counter(tuple(p) for p in np.asarray(measured_xy, dtype=float).reshape(-1, 2).tolist())
        unmeasured = claimed - logged
        if unmeasured:
            raise EstimatorMismatch(f"the estimate claims {sum(unmeasured.values())} measured position(s) the episode did not measure, "
                                    f"e.g. {next(iter(unmeasured))}; no record")

    def _close_instrument(self, drop):
        if self._instrument is not None:
            self._instrument.close()
        if drop:
            self._instrument = self._tracker = self._dev = None

    def close(self, release=True):
        """End any episode without a record and close the instrument. release: also free the volume held in memory."""
        self._close_instrument(drop=True)
        if self._running:
            self._running, self._ended = False, True
        if release:
            import fast_reader
            fast_reader._VOLUME_CACHE.clear()
            gc.collect()


# --- agents and episodes -------------------------------------------------------------------------------
class BaselineAgent:
    """A benchmark policy as a script of moves; it ignores observations, as the benchmark's policies do."""

    def __init__(self, spec):
        self.spec = (str(spec[0]), dict(spec[1]))

    def begin(self, setup):
        self.estimator = GridEstimator(self.spec, setup.bounds, setup.lattice)
        self._todo, self._k = list(self.estimator.actions), 0
        return dict(start=self.estimator.start, estimator=self.estimator, label=self.spec)

    def act(self, obs):
        if self._k < len(self._todo):
            self._k += 1
            return self._todo[self._k - 1]
        return Finish()


class RandomAgent:
    """Columns at uniformly random positions in the frame, then Finish. For checks and demonstrations."""

    def __init__(self, n_columns=30, duration=0.25, top_share=0.25, seed=0):
        self.n_columns, self.duration, self.top_share, self.seed = int(n_columns), float(duration), float(top_share), int(seed)

    def begin(self, setup):
        rng = np.random.default_rng(self.seed)
        (x0, x1), (y0, y1) = setup.bounds["x"], setup.bounds["y"]
        self._todo = [Column(float(rng.uniform(x0, x1)), float(rng.uniform(y0, y1)), duration=self.duration, top_share=self.top_share)
                      for _ in range(self.n_columns)]
        self._k = 0
        return dict(start=(self._todo[0].x, self._todo[0].y) if self._todo else None,
                    label=("RandomAgent", dict(n_columns=self.n_columns, duration=self.duration, top_share=self.top_share, seed=self.seed)))

    def act(self, obs):
        if self._k < len(self._todo):
            self._k += 1
            return self._todo[self._k - 1]
        return Finish()


def run_episode(env, agent, seed=1, keep_observations=False):
    """Play one episode: agent.begin(env.setup) (optional) gives reset's keywords, then agent.act(obs) until the end.
    Returns Episode(record, columns, summary, rewards, observations)."""
    options = agent.begin(env.setup) if hasattr(agent, "begin") else {}
    obs, _ = env.reset(seed, **(options or {}))
    rewards, observations = [], [obs] if keep_observations else None
    while True:
        obs, reward, terminated, truncated, info = env.step(agent.act(obs))
        rewards.append(reward)
        if keep_observations:
            observations.append(obs)
        if terminated or truncated:
            return Episode(info["record"], info["columns"], info["episode"], rewards, observations)


def replay(case, spec, seed=1, **env_options):
    """A benchmark run (case, spec, seed) played move by move through the environment; the volume is released after."""
    env = TipEnv(case, **env_options)
    try:
        return run_episode(env, BaselineAgent(spec), seed)
    finally:
        env.close()


def save_episode(episode, out_dir):
    """Write <key>.json and <key>.npz as benchmark.run_one does (so benchmark.load_records and rescore find a baseline's run),
    plus <key>.episode.json (the summary). Refuses anything inside the project's data/ (the benchmark's cache, the references).
    A free agent's run is saved as env_<hash>: benchmark.load_records skips it (its file name is not a run key, and a generated
    world's case is not in benchmark.CASES), and its record has pitch None and no coverage_95 (no error bars); read it back with
    load_episode or load_episodes."""
    out = Path(out_dir).resolve()
    if _inside(out, DATA_DIR) or _inside(out, bm.CACHE_DIR) or _inside(out, bm.TWIN_REF_DIR):
        raise ValueError(f"save_episode refuses {out}: nothing inside the project's data/ is to be written")
    key = episode.summary.get("benchmark_key")
    if key is None:
        text = json.dumps({k: v for k, v in episode.record.items() if k != "compute_s"}, sort_keys=True, default=str)
        key = "env_" + hashlib.sha1(text.encode()).hexdigest()[:16]
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{key}.json"
    np.savez_compressed(path.with_suffix(".npz"), **episode.columns)
    path.write_text(json.dumps(episode.record, indent=1))
    (out / f"{key}.episode.json").write_text(json.dumps(episode.summary, indent=1))
    return path


def load_episode(path):
    """An episode saved by save_episode, from its <key>.json (or <key>.episode.json, or <key>): Episode(record, columns,
    summary, None, None); columns and summary are None where their file is missing."""
    path = Path(path)
    stem = path.name[:-len(".episode.json")] if path.name.endswith(".episode.json") else (path.stem if path.suffix == ".json" else path.name)
    record_path, columns_path, summary_path = (path.with_name(stem + suffix) for suffix in (".json", ".npz", ".episode.json"))
    record = json.loads(record_path.read_text())
    columns = dict(np.load(columns_path)) if columns_path.exists() else None
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else None
    return Episode(record, columns, summary, None, None)


def load_episodes(folder):
    """Every episode save_episode wrote into `folder` (one per <key>.episode.json), in name order."""
    return [load_episode(p) for p in sorted(Path(folder).glob("*.episode.json"))]


# --- command line ---------------------------------------------------------------------------------------
def _differences(a, b, path=""):
    """Fields of two plain records that differ (exact floats, NaN equal to NaN), compute times left out."""
    out = []
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if path == "" and k in ("compute_s", "rescore_compute_s"):
                continue
            if k not in a or k not in b:
                out.append((f"{path}/{k}", "<missing>" if k not in a else "present", "<missing>" if k not in b else "present"))
            else:
                out += _differences(a[k], b[k], f"{path}/{k}")
    elif isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        for i, (u, v) in enumerate(zip(a, b)):
            out += _differences(u, v, f"{path}[{i}]")
    elif isinstance(a, float) and isinstance(b, float):
        if not (a == b or (math.isnan(a) and math.isnan(b))):
            out.append((path, a, b))
    elif a != b:
        out.append((path, a, b))
    return out


def _replay_main(case, policy, settings_json, seed):
    spec = (policy, json.loads(settings_json))
    t0 = time.time()
    episode = replay(case, spec, seed)
    record = json.loads(json.dumps(episode.record))
    print(json.dumps(record, indent=1))
    s = episode.summary
    print(f"\nenvironment: {s['n_moves']} moves, {s['time_s']:.2f} s simulated, {time.time() - t0:.1f} s computing; E_0 {s['e0_mev']:.4f} meV, "
          f"running error at the end {s['e_running_end_mev']:.4f}, final {s['e_final_mev']:.4f} meV; reward sum {s['reward_sum']:.3f}")
    key = bm.run_key(case, spec, seed)
    cached = bm.CACHE_DIR / f"{key}.json"
    if not cached.exists():
        print(f"benchmark cache: no run {key} for these settings (read only; nothing written)")
        return
    everything = _differences(record, json.loads(cached.read_text()))
    newer = [path for path, _, theirs in everything if theirs == "<missing>"]
    diffs = [d for d in everything if d[2] != "<missing>"]
    print(f"benchmark cache, run {key}: of the fields the cached record has, {len(diffs)} differ (compute times left out)"
          + (f"; fields only the environment's record has (the cached run predates them): {newer}" if newer else ""))
    for path, mine, theirs in diffs[:20]:
        print(f"   {path}: environment {str(mine)[:80]}, cache {str(theirs)[:80]}")
    floats = [abs(a - b) / max(abs(a), abs(b)) for _, a, b in diffs if isinstance(a, float) and isinstance(b, float) and max(abs(a), abs(b)) > 0]
    if diffs:
        print(f"   largest relative difference among differing floats: {max(floats):.1e}" if floats else "   no differing floats")
    if diffs and case not in bm.STANDARD_CASES:
        print("   note: most cached runs of the robustness cases were made on a Linux machine; there floats differ in the last digits "
              "(measured 1e-11 to 2e-8 relative against this Mac) and coverage can differ by a point or two, so differences of that size "
              "are expected (check_env.py compares such runs within 1e-7 relative)")
    columns = cached.with_suffix(".npz")
    if columns.exists():
        saved = dict(np.load(columns))
        same = {k: bool(np.array_equal(np.asarray(episode.columns[k]), saved[k], equal_nan=True)) for k in saved}
        print(f"saved columns: {'all ' + str(len(same)) + ' arrays equal' if all(same.values()) else same}")


def _demo(out_path):
    """Running error against time for three baselines and a random agent on the real volume (seed 1)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    runs = [("fitted columns, 2 A, 0.25 s, weighted", ("FittedColumns", dict(pitch=2.0, duration=0.25, top_share=0.5))),
            ("step and wait, 4 A, weighted", ("StepAndWait", dict(pitch=4.0, read_s=0.01, wait_s=0.05, top_share=0.5))),
            ("lateral model, 1 A, 0.25 s (headline)", ("ModelledColumns", dict(pitch=1.0, duration=0.25, top_share=0.25)))]
    env = TipEnv("simulator default")
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    try:
        for label, spec in runs:
            ep = run_episode(env, BaselineAgent(spec), 1)
            trace = np.array(ep.summary["trace"])
            line, = ax.plot(trace[:, 0], trace[:, 1], lw=1.2, label=f"{label}: running error")
            ax.plot([trace[-1, 0]], [ep.summary["e_final_mev"]], "o", color=line.get_color(), ms=5)
            print(f"{label}: {ep.record['time_s']:.1f} s, final {ep.summary['e_final_mev']:.3f} meV", flush=True)
        ep = run_episode(env, RandomAgent(n_columns=60), 1)
        trace = np.array(ep.summary["trace"])
        ax.plot(trace[:, 0], trace[:, 1], lw=1.2, color="0.5", label="60 random columns (interpolated)")
        print(f"random: {ep.record['time_s']:.1f} s, final {ep.summary['e_final_mev']:.3f} meV", flush=True)
    finally:
        env.close()
    ax.axhline(5.8, color="0.3", ls=":", lw=1)
    ax.text(ax.get_xlim()[1] * 0.98, 6.2, "organizers' pipeline, full volume", ha="right", fontsize=8, color="0.3")
    ax.set(xlabel="simulated time (s), calibration included", ylabel="energy error at the closest plane (meV rms)", yscale="log",
           title="The benchmark as an environment: running error (lines), final estimate (dots)")
    from matplotlib.ticker import FixedLocator, NullFormatter, ScalarFormatter
    ax.yaxis.set_major_locator(FixedLocator([2, 3, 5, 10, 20, 30, 50]))
    ax.yaxis.set_major_formatter(ScalarFormatter())
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    print(f"figure: {out_path}")


def main(argv=None):
    parser = argparse.ArgumentParser(description="The benchmark as an environment (module text).")
    parser.add_argument("--replay", nargs=3, metavar=("CASE", "POLICY", "SETTINGS_JSON"),
                        help="replay a benchmark run move by move and compare it with the benchmark's cache (read only)")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--demo", action="store_true", help="draw figures/env_baselines.png (about 2 minutes)")
    args = parser.parse_args(argv)
    if args.replay:
        _replay_main(*args.replay, args.seed)
    elif args.demo:
        _demo(PROJECT_DIR / "figures" / "env_baselines.png")
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
