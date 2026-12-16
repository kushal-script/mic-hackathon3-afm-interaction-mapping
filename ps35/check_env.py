"""Checks of the environment (env.py, piece 10).

Usage: python -I ps35/check_env.py            (about 10 minutes; one child process at a time)
       python -I ps35/check_env.py --quick    (parts 1 and 5 with R1, R4, R7 and R8: about 3 minutes)

The parent holds no volume: every job runs in a child process of its own (2 math threads), which
reports its lines, its time and its peak memory. Fresh benchmark runs write to temporary folders;
the project's data are read only, and part 5 checks that they did not change.

1. The rules (real volume, seed 7, a fixed list of 30 columns): the interface; the observation is
   plain data with nothing of the world in it; invalid actions are refused before anything is
   charged; time is accounted to 1e-9 s; the reward's identities; the reward is the benchmark's
   own score; scoring leaves the world alone; a decoy reference changes the rewards and nothing
   else; the budget; determinism; the guards; a pass; no world value in the observation.
2. The done-when: ten benchmark runs (three policies in three worlds, plus untracked 60x drift),
   each run once by a fresh benchmark.run_one and once move by move through the environment, in
   the same process; the records must agree in every field and the saved columns bit for bit.
3. The published numbers: the cached runs made on this Mac (R1-R3) equal the environment's in
   every field they have; the runs made on the Linux machine (R6, R9) are compared half by
   half; an episode saved by the environment is found and rescored by the benchmark's own code.
4. Generated volumes: a reference built by build_reference equals the benchmark's own in every
   array taken from the data (its conversion matrices differ in the last bits from the saved one);
   a training episode on World.generated equals the same episode on the benchmark's twin case
   exactly with the benchmark's saved reference, and to 1e-9 with the rebuilt one.
5. Every child under 2.0 GB; the project's references, benchmark cache and twins unchanged.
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
CACHE_DIR = PROJECT / "data" / "derived" / "benchmark"
TWIN_REF_DIR = PROJECT / "data" / "derived" / "twin_refs"
REFERENCE_FILE = PROJECT / "data" / "derived" / "reference.npz"
TWINS_DIR = PROJECT / "data" / "twins"
MAX_RSS = 2.0e9
SKIP = ("compute_s", "rescore_compute_s")

RUNS = {   # name: (case, spec); odd rows run the environment first
    "R1": ("simulator default", ("FittedColumns", dict(pitch=2.0, duration=0.25, top_share=0.5))),
    "R2": ("simulator default", ("StepAndWait", dict(pitch=2.0, read_s=0.01, wait_s=0.05, top_share=0.5))),
    "R3": ("simulator default", ("ModelledColumns", dict(pitch=1.0, duration=0.25, top_share=0.25))),
    "R4": ("published drift", ("FittedColumns", dict(pitch=2.0, duration=0.25, top_share=0.5))),
    "R5": ("published drift", ("StepAndWait", dict(pitch=4.0, read_s=0.01, wait_s=0.05, top_share=0.0))),
    "R6": ("published drift", ("ModelledColumns", dict(pitch=1.0, duration=0.25, top_share=0.25))),
    "R7": ("twin pyramid tail", ("FittedColumns", dict(pitch=2.0, duration=0.25, top_share=0.5))),
    "R8": ("twin pyramid tail", ("StepAndWait", dict(pitch=4.0, read_s=0.01, wait_s=0.05, top_share=0.0))),
    "R9": ("twin pyramid tail", ("ModelledColumns", dict(pitch=1.0, duration=0.25, top_share=0.25))),
    "R10": ("60x drift, uncorrected", ("FittedColumns", dict(pitch=2.0, duration=0.25, top_share=0.0))),
}
MAC_CACHED = ("R1", "R2", "R3")     # cached runs made on this Mac: compared exactly
LINUX_CACHED = ("R6", "R9")         # cached runs made on the Linux machine: compared half by half
JOBS = ["part1"] + list(RUNS) + ["ref41", "gen42"]
QUICK_JOBS = ["part1", "R1", "R4", "R7", "R8"]

# --- reporting (child side) ----------------------------------------------------------------------
LINES, TABLE = [], []


def report(ident, good, text):
    LINES.append(["ok" if good else "FAIL", ident, text])


def note(ident, text):
    LINES.append(["note", ident, text])


# --- comparisons -----------------------------------------------------------------------------------
def norm(record):
    return json.loads(json.dumps(record))


def differences(a, b, path="", only_a=False):
    """Fields that differ between two plain records: exact floats, NaN equal to NaN, compute times left out.
    only_a: compare only the fields `a` has (fields only `b` has are not differences)."""
    out = []
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) if only_a else set(a) | set(b)):
            if path == "" and k in SKIP:
                continue
            if k not in a or k not in b:
                out.append((f"{path}/{k}", a.get(k, "<missing>"), b.get(k, "<missing>")))
            else:
                out += differences(a[k], b[k], f"{path}/{k}", only_a)
    elif isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        for i, (u, v) in enumerate(zip(a, b)):
            out += differences(u, v, f"{path}[{i}]", only_a)
    elif isinstance(a, float) and isinstance(b, float):
        if not (a == b or (math.isnan(a) and math.isnan(b))):
            out.append((path, a, b))
    elif type(a) is not type(b) or a != b:
        out.append((path, a, b))
    return out


def extra_fields(mine, theirs, path=""):
    """Fields `mine` has and `theirs` does not."""
    out = []
    if isinstance(mine, dict) and isinstance(theirs, dict):
        for k in mine:
            if k not in theirs:
                out.append(f"{path}/{k}")
            else:
                out += extra_fields(mine[k], theirs[k], f"{path}/{k}")
    return out


def close_differences(a, b, path="", rel=1e-6, miss_tol=1e-4):
    """For records made on another machine: floats within `rel` relative (plus 1e-12 absolute), integers, strings and list
    lengths exact, the rounded per-column miss lists within `miss_tol`. Only the fields `b` (the cache) has.
    Returns (differences, largest relative float difference)."""
    out, worst = [], 0.0
    if isinstance(a, dict) and isinstance(b, dict):
        for k in b:
            if path == "" and k in SKIP:
                continue
            if k not in a:
                out.append((f"{path}/{k}", "<missing>", "present"))
                continue
            o, w = close_differences(a[k], b[k], f"{path}/{k}", rel, miss_tol)
            out, worst = out + o, max(worst, w)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return [(path, f"length {len(a)}", f"length {len(b)}")], worst
        tolerance = miss_tol if path.endswith("_miss_a") else None
        for i, (u, v) in enumerate(zip(a, b)):
            if tolerance is not None:
                if abs(u - v) > tolerance:
                    out.append((f"{path}[{i}]", u, v))
                continue
            o, w = close_differences(u, v, f"{path}[{i}]", rel, miss_tol)
            out, worst = out + o, max(worst, w)
    elif isinstance(a, float) and isinstance(b, float):
        if not (a == b or (math.isnan(a) and math.isnan(b))):
            scale = max(abs(a), abs(b))
            worst = max(worst, abs(a - b) / scale if scale > 0 else 0.0)
            if abs(a - b) > rel * scale + 1e-12:
                out.append((path, a, b))
    elif type(a) is not type(b) or a != b:
        out.append((path, a, b))
    return out, worst


def largest_relative(a, b):
    """Largest relative difference over the float fields both records have (compute times left out)."""
    worst = 0.0
    if isinstance(a, dict) and isinstance(b, dict):
        for k in set(a) & set(b):
            if k not in SKIP:
                worst = max(worst, largest_relative(a[k], b[k]))
    elif isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        for u, v in zip(a, b):
            worst = max(worst, largest_relative(u, v))
    elif isinstance(a, float) and isinstance(b, float) and a != b and not (math.isnan(a) and math.isnan(b)):
        scale = max(abs(a), abs(b))
        worst = max(worst, abs(a - b) / scale if scale > 0 else 0.0)
    return worst


def arrays_equal(a, b):
    import numpy as np
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    return bool(np.array_equal(a, b, equal_nan=a.dtype.kind in "fc"))


def same(a, b):
    """Deep equality of observations (arrays exactly, NaN equal to NaN)."""
    import numpy as np
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        return isinstance(a, np.ndarray) and isinstance(b, np.ndarray) and arrays_equal(a, b)
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return type(a) is type(b) and len(a) == len(b) and all(same(u, v) for u, v in zip(a, b))
    if isinstance(a, float) and isinstance(b, float):
        return a == b or (math.isnan(a) and math.isnan(b))
    return type(a) is type(b) and a == b


def rss_bytes():
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return value if sys.platform == "darwin" else value * 1024


# --- part 1: the rules ------------------------------------------------------------------------------
def part1():
    import dataclasses
    import inspect
    import numpy as np
    import benchmark as bm
    import env as E
    from env import (Column, EpisodeData, EstimatorMismatch, Finish, GridEstimator, InterpolatedColumns, InvalidAction, Pass, StepColumn,
                     TipEnv, World, build_reference, save_episode)
    from instrument import Calibration, DriftCheck

    h6, r6 = (0.0, 0.5, 1.0, 2.0, 5.0, 10.0), (0.01,) * 6
    grid = [(2.0 + 4.0 * i, 2.0 + 4.0 * j) for j in range(5) for i in (range(5) if j % 2 == 0 else range(4, -1, -1))]
    cols = [Column(x, y, duration=0.25, top_share=0.25) for x, y in grid]
    fixed = ([Column(0.5, 0.5, duration=0.25, top_share=0.25)] + cols[:12] + [StepColumn(6.0, 12.0, h6, r6, 0.05, False)] + cols[12:]
             + [StepColumn(14.0, 8.0, h6, r6, 0.05, True), Column(19.4, 19.4, duration=0.25, top_share=0.25),
                Column(10.0, 10.0, duration=0.25, top_share=0.25, direction="up")])   # 30 moves; (10, 10) twice
    one_pass = Pass(1.0, tuple((8.0 + 0.4 * k, 10.0) for k in range(11)), 0.03)
    actions_a = fixed[:20] + [one_pass] + fixed[20:] + [Finish()]
    pass_move = 20
    n_col_moves = len(fixed)
    seed = 7

    def play(env, actions, seed=seed, hook=None, start=None):
        out = env.reset(seed, start=start)
        api = isinstance(out, tuple) and len(out) == 2 and isinstance(out[0], dict) and isinstance(out[1], dict)
        obs, info = out
        res = dict(api=api, reset_info=info, obs=[obs], rewards=[], infos=[], ended=False)
        for k, a in enumerate(actions):
            if hook is not None:
                hook(k, env)
            step = env.step(a)
            res["api"] &= isinstance(step, tuple) and len(step) == 5
            obs, reward, terminated, truncated, info = step
            res["obs"].append(obs)
            res["rewards"].append(reward)
            res["infos"].append(info)
            if terminated or truncated:
                res.update(ended=True, record=info["record"], summary=info["episode"], columns=info["columns"], terminated=terminated,
                           truncated=truncated, trace=env.scoring_trace(), world_elapsed=env._instrument.elapsed_s)
                break
        return res

    def world_state(env):
        inst, tracker = env._instrument, env._tracker
        return (inst.elapsed_s, inst.n_calls, inst.settle_s, json.dumps(inst._rng.bit_generator.state, sort_keys=True, default=str),
                len(inst.log), None if tracker is None else len(tracker.checks), None if tracker is None else tracker._last_xy)

    env = TipEnv("simulator default")
    ref = env.world.reference

    # 1.1 the interface
    fresh = TipEnv("simulator default")
    try:
        fresh.step(fixed[0])
        before_reset = False
    except InvalidAction:
        before_reset = True
    fresh.close(release=False)
    t0 = time.time()
    run_a = play(env, actions_a)
    note("1.0", f"episode A: 30 columns and one pass, seed 7, {run_a['summary']['time_s']:.2f} s simulated, {time.time() - t0:.1f} s computing; "
                f"E_0 {run_a['summary']['e0_mev']:.4f} meV, end {run_a['summary']['e_final_mev']:.4f} meV")
    after_end = []
    for a in (fixed[0], Finish()):
        try:
            env.step(a)
            after_end.append(False)
        except InvalidAction:
            after_end.append(True)
    old_instrument = env._instrument
    fresh_check = {}

    def second_reset_hook(k, env_):
        if k == 0:
            starts = [entry["move"] for entry in env_._instrument.log].count("start")
            fresh_check.update(new=env_._instrument is not old_instrument, starts=starts)

    run_a2 = play(env, actions_a, hook=second_reset_hook)   # also 1.10
    report("1.1", run_a["api"] and run_a2["api"] and before_reset and all(after_end) and fresh_check.get("new") and fresh_check.get("starts") == 1,
           f"reset returns (obs, info) and step a 5-tuple; step before reset raises ({before_reset}), after the end raises "
           f"({all(after_end)}); a second reset gives a fresh instrument whose log has {fresh_check.get('starts')} 'start'")

    # 1.2 the observation
    def plain_problems(value, path, out):
        if value is None or type(value) in (bool, int, float):
            return
        if type(value) is str:
            if value not in ("column", "step", "pass", "up", "down"):
                out.append(f"{path}: string {value!r}")
            return
        if isinstance(value, np.ndarray):
            if value.flags.writeable:
                out.append(f"{path}: writeable array")
            if value.dtype.kind not in "biuf":
                out.append(f"{path}: array of {value.dtype}")
            return
        if type(value) is dict:
            for k, v in value.items():
                if type(k) is not str:
                    out.append(f"{path}: key {k!r}")
                plain_problems(v, f"{path}.{k}", out)
            return
        if type(value) in (list, tuple):
            for i, v in enumerate(value):
                plain_problems(v, f"{path}[{i}]", out)
            return
        out.append(f"{path}: {type(value).__name__}")

    calibration_fields = {f.name for f in dataclasses.fields(Calibration)}
    check_fields = {f.name for f in dataclasses.fields(DriftCheck)}

    def obs_problems(observations):
        problems = []
        for m, obs in enumerate(observations):
            if not set(obs) <= set(E.OBS_KEYS) or set(obs) != set(E.OBS_KEYS):
                problems.append(f"obs {m}: keys {sorted(set(obs) ^ set(E.OBS_KEYS))}")
            if set(obs["calibration"]) != calibration_fields:
                problems.append(f"obs {m}: calibration keys")
            last = obs["last"]
            if last is not None:
                allowed = set(E.LAST_KEYS["common"]) | set(E.LAST_KEYS.get(last.get("kind"), ()))
                if set(last) != allowed:
                    problems.append(f"obs {m}: last keys {sorted(set(last) ^ allowed)}")
                for c in last.get("drift_checks", []):
                    if set(c) != check_fields:
                        problems.append(f"obs {m}: drift check keys")
            plain_problems(obs, f"obs{m}", problems)
        return problems

    problems_a = obs_problems(run_a["obs"])

    # 1.3 refusals, in a tracked world: Y plain, X with invalid actions mixed in
    invalid = [
        Column(5.0, 5.0, duration=0.25, direction="sideways"), Column(5.0, 5.0, duration=0.0),
        StepColumn(5.0, 5.0, h6, (0.01, 0.01, 0.0, 0.01, 0.01, 0.01), 0.05, False),
        Pass(1.0, ((5.0, 5.0), (5.4, 5.0), (25.0, 5.0)), 0.03), Pass(1.0, ((5.0, 5.0), (5.4, 5.0)), 0.0),
        Column(25.0, 5.0), Column(float("nan"), 5.0), Column(5.0, 5.0, z_hi=40.0), Column(5.0, 5.0, n_basis=2),
        Column(5.0, 5.0, top_share=1.5), StepColumn(5.0, 5.0, (0.0, 1.0, 0.5, 2.0), (0.01,) * 4, 0.05, False),
        StepColumn(5.0, 5.0, h6, (0.01,) * 5, 0.05, False), Pass(1.0, (), 0.03), "Column(5, 5)", object(),
        Column(5.0, 5.0, duration=10.0), Column(5.0, 5.0, hold_s=-0.1), Column(5.0, 5.0, n_basis=24.5),
        StepColumn(5.0, 5.0, h6, r6, 0.05, "yes"), Pass(-1.0, ((5.0, 5.0),), 0.03), Column(True, 5.0), Column(5.0, float("inf")),
        StepColumn(5.0, 5.0, h6, r6, 2.0, False), Column(5.0, 5.0, duration=float("nan")),
    ]
    drift_env = TipEnv("published drift")
    actions_y = fixed + [Finish()]
    t0 = time.time()
    run_y = play(drift_env, actions_y)
    note("1.3", f"episode Y (published drift, tracked): {run_y['summary']['time_s']:.2f} s simulated, {run_y['summary']['n_drift_checks']} drift "
                f"check(s), {time.time() - t0:.1f} s computing")
    k_check = next((m for m, info in enumerate(run_y["infos"]) if info["n_drift_checks"] > 0), None)
    refusals = dict(n=0, raised=0, unchanged=0, due=None, other=[])

    def refuse_hook(k, env_):
        if k not in (0, k_check, len(actions_y) - 1):
            return
        if k == k_check:
            refusals["due"] = env_._instrument.elapsed_s >= env_._tracker._next
        for a in invalid:
            s0 = world_state(env_)
            refusals["n"] += 1
            try:
                env_.step(a)
                refusals["other"].append(f"accepted {a!r}")
            except InvalidAction:
                refusals["raised"] += 1
            except Exception as error:   # noqa: BLE001
                refusals["other"].append(f"{a!r}: {error!r}")
            refusals["unchanged"] += world_state(env_) == s0

    run_x = play(drift_env, actions_y, hook=refuse_hook)
    xy_same = (same(run_x["obs"], run_y["obs"]) and run_x["rewards"] == run_y["rewards"]
               and not differences(norm(run_x["record"]), norm(run_y["record"])))
    report("1.3", k_check is not None and refusals["due"] and refusals["raised"] == refusals["n"] == 3 * len(invalid)
           and refusals["unchanged"] == refusals["n"] and xy_same,
           f"{refusals['n']} invalid actions ({len(invalid)} kinds, before move 0, at move {k_check} where a drift check is due "
           f"({refusals['due']}), before Finish): {refusals['raised']} raised InvalidAction, {refusals['unchanged']} left elapsed, calls, "
           f"settle, RNG state, log, checks and the tracker's last position unchanged; X's observations, rewards and record equal Y's: {xy_same}"
           + (f"; {refusals['other'][:3]}" if refusals["other"] else ""))
    problems_y = obs_problems(run_y["obs"]) + obs_problems(run_x["obs"])
    report("1.2", not problems_a and not problems_y,
           f"{len(run_a['obs']) + len(run_y['obs']) + len(run_x['obs'])} observations: keys within the whitelist, values plain, arrays "
           f"read-only, strings column/step/pass/up/down only" + (f"; {(problems_a + problems_y)[:4]}" if problems_a or problems_y else ""))

    # 1.4 time
    def time_problems(run):
        out = []
        dts = [info["dt_s"] for info in run["infos"]]
        last = run["obs"][-1]
        if abs(run["reset_info"]["reset_time_s"] + sum(dts) - last["time_s"]) > 1e-9:
            out.append("reset + sum dt != time")
        if abs(last["time_s"] - run["world_elapsed"]) > 1e-9:
            out.append("obs time != world elapsed")
        if any(o["time_s"] - o["settle_s"] != o["free_jump_time_s"] for o in run["obs"]):
            out.append("free-jump time")
        if run["record"]["time_s"] != last["time_s"]:
            out.append("record time")
        if run["terminated"] and dts[-1] != 0.0:
            out.append("Finish dt")
        return out

    time_issues = time_problems(run_a) + time_problems(run_y)
    check_obs = run_y["obs"][k_check + 1] if k_check is not None else None
    check_dt = run_y["infos"][k_check]["dt_s"] if k_check is not None else 0.0
    report("1.4", not time_issues and check_obs is not None and len(check_obs["last"]["drift_checks"]) >= 1 and check_dt >= 1.5,
           f"reset time + sum of dt = last obs time = world elapsed within 1e-9 s, time - settle = free-jump time exactly, record time = "
           f"obs time, Finish dt 0 (A and Y); the move holding Y's drift check lists it and took {check_dt:.3f} s" + (f"; {time_issues}" if time_issues else ""))

    # 1.5 reward identities
    trace = run_a["trace"]
    e0 = run_a["summary"]["e0_mev"]
    drops = [trace[m][1] - trace[m + 1][1] for m in range(len(trace) - 1)]
    per_move = max(abs(r * info["dt_s"] - d) for r, info, d in zip(run_a["rewards"], run_a["infos"], drops))
    total = abs(sum(r * info["dt_s"] for r, info in zip(run_a["rewards"], run_a["infos"])) - (e0 - trace[-1][1]))
    delta_env = TipEnv("simulator default", reward="delta", time_price_mev_per_s=0.01)
    unchanged = {}

    def scoring_hook(k, env_):   # 1.7: five running-error computations change nothing on the world side
        if k == 10:
            s0 = world_state(env_)
            values = [env_._running_error() for _ in range(5)]
            unchanged.update(state=world_state(env_) == s0, values=len(set(values)) == 1 and values[0] == env_._e)

    run_d = play(delta_env, actions_a, hook=scoring_hook)
    s = run_d["summary"]
    delta_identity = abs(sum(run_d["rewards"]) - (s["e0_mev"] - s["e_final_mev"] - 0.01 * sum(i["dt_s"] for i in run_d["infos"])))
    e0_score = ref.score_energy(np.zeros_like(ref.df))["rms_closest_plane_mev"]
    env.reset(seed)
    finish_now = env.step(Finish())[4]["record"]["energy"]["rms_closest_plane_mev"]
    report("1.5", per_move <= 1e-9 and total <= 1e-9 and delta_identity <= 1e-9 and abs(e0 - e0_score) <= 1e-12 and run_a["rewards"][0] == 0.0
           and abs(finish_now - e0) <= 1e-12,
           f"rate: r dt = error drop for every move (worst {per_move:.1e}), sum r dt = E_0 - E_T ({total:.1e}); delta, price 0.01 meV/s: "
           f"sum r = E_0 - E_final - price x time ({delta_identity:.1e}); E_0 {e0:.6f} = score_energy(zeros) ({abs(e0 - e0_score):.1e}); first "
           f"column's reward {run_a['rewards'][0]}; Finish straight after reset scores {finish_now:.6f} meV")

    # 1.6 the reward is the benchmark's score
    final_obs = run_a["obs"][-1]
    column_actions = [a for a in actions_a if isinstance(a, (Column, StepColumn))]
    gaps = {}
    for c in (5, 20, n_col_moves):
        move = c - 1 if c <= pass_move else c
        data = EpisodeData(env._start, tuple(column_actions[:c]), tuple((a, final_obs["df"][k], final_obs["std"][k]) for k, a in enumerate(column_actions[:c])),
                           (), env.sensor, env.setup.lattice, env.setup.bounds)
        parts = InterpolatedColumns().estimate(data)
        scored = ref.score_energy(parts.df, substrate_df=parts.substrate_df)["rms_closest_plane_mev"]
        gaps[c] = abs(scored - trace[move + 1][1])
    s = run_a["summary"]
    final_gap = max(abs(s["e_final_mev"] - run_a["record"]["energy"]["rms_closest_plane_mev"]), abs(s["e_final_mev"] - trace[-1][1]))
    report("1.6", max(gaps.values()) <= 1e-9 and final_gap <= 1e-9,
           "running error = score_energy of InterpolatedColumns on the same columns after "
           + ", ".join(f"{c} ({g:.1e} meV)" for c, g in gaps.items()) + f" columns; e_final = record energy = last running error ({final_gap:.1e})")

    # 1.7 scoring leaves the world alone; the reward mode changes nothing else
    obs_rd = same(run_d["obs"], run_a["obs"])
    rec_rd = not differences(norm(run_d["record"]), norm(run_a["record"]))
    report("1.7", unchanged.get("state") and unchanged.get("values") and obs_rd and rec_rd,
           f"RNG state, calls and elapsed unchanged across 5 running-error computations ({unchanged.get('state')}), all equal to the "
           f"reward's ({unchanged.get('values')}); rate and delta episodes give identical observations ({obs_rd}) and records ({rec_rd})")

    # 1.8 a decoy reference
    import copy
    decoy = copy.copy(ref)
    for name in ("energy", "df", "df_raw", "molecule_mask"):
        setattr(decoy, name, np.roll(getattr(ref, name), 50, axis=1))
    decoy_env = TipEnv(dataclasses.replace(env.world, reference=decoy))
    run_decoy = play(decoy_env, actions_a)
    obs_same = same(run_decoy["obs"], run_a["obs"])
    differ = sum(r1 != r2 for r1, r2 in zip(run_decoy["rewards"], run_a["rewards"]))
    report("1.8", obs_same and differ > 0, f"with the reference's energy, frequency shift and molecule mask rolled by 50 pixels the observations "
                                          f"are identical ({obs_same}) and {differ} of {len(run_a['rewards'])} rewards differ")
    decoy_env.close(release=False)
    del decoy_env, decoy

    # 1.9 the budget
    reset_time = run_a["reset_info"]["reset_time_s"]
    budget_env = TipEnv("simulator default", max_time_s=reset_time + 3.0)
    run_b = play(budget_env, fixed + [Finish()])
    times = [o["time_s"] for o in run_b["obs"]]
    run_one_keys = {"case", "policy", "method", "settings", "seed", "pitch", "info", "time_s", "free_jump_time_s", "settle_s", "n_calls",
                    "n_positions", "compute_s", "calibrated_q", "calibrated_tau_s", "df", "energy"}
    report("1.9", run_b.get("truncated") and not run_b.get("terminated") and times[-1] >= reset_time + 3.0 > times[-2]
           and set(run_b["record"]) == run_one_keys and run_b["summary"]["truncated"],
           f"max_time_s = reset time + 3 s: truncated after move {len(run_b['infos'])} of {len(fixed)}, which crossed it "
           f"({times[-2]:.3f} -> {times[-1]:.3f} s); the record has run_one's {len(run_one_keys)} keys")
    budget_env.close(release=False)

    # 1.10 determinism
    det = same(run_a2["obs"], run_a["obs"]) and run_a2["rewards"] == run_a["rewards"] and not differences(norm(run_a2["record"]), norm(run_a["record"]))
    env.reset(seed + 1)
    first = env.step(fixed[0])[0]["df"][0]
    other_seed = not np.array_equal(first, run_a["obs"][1]["df"][0])
    report("1.10", det and other_seed, f"the same seed and actions give identical observations, rewards and record ({det}); seed {seed + 1} gives "
                                       f"a different first column ({other_seed}, max difference {np.max(np.abs(first - run_a['obs'][1]['df'][0])):.3f} Hz)")
    env.close(release=False)

    # 1.11 guards
    guards = {}

    def raises(name, call, kinds=(Exception,)):
        try:
            call()
            guards[name] = False
        except kinds:
            guards[name] = True

    spec4 = ("FittedColumns", dict(pitch=4.0, duration=0.25, top_share=0.0))
    raises("benchmark label without its GridEstimator", lambda: env.reset(seed, label=spec4), (EstimatorMismatch,))
    est = GridEstimator(spec4, env.setup.bounds, env.setup.lattice)
    zeros, ones = np.zeros(len(env.setup.heights)), np.full(len(env.setup.heights), 0.05)
    moved = list(est.actions)
    moved[3] = dataclasses.replace(moved[3], x=moved[3].x + 0.1)
    make = lambda acts: EpisodeData(est.start, tuple(acts), tuple((a, zeros, ones) for a in acts), (), env.sensor, env.setup.lattice, env.setup.bounds)  # noqa: E731
    raises("GridEstimator on a log with one column moved", lambda: est.estimate(make(moved)), (EstimatorMismatch,))
    try:
        est.estimate(make(est.actions))
        guards["GridEstimator on its own plan (control: must not raise)"] = True
    except Exception:   # noqa: BLE001
        guards["GridEstimator on its own plan (control: must not raise)"] = False
    episode_a = E.Episode(run_a["record"], run_a["columns"], run_a["summary"], run_a["rewards"], None)
    raises("save_episode into the benchmark cache", lambda: save_episode(episode_a, bm.CACHE_DIR), (ValueError,))
    raises("save_episode into a folder inside the cache", lambda: save_episode(episode_a, bm.CACHE_DIR / "env"), (ValueError,))
    raises("save_episode into twin_refs", lambda: save_episode(episode_a, bm.TWIN_REF_DIR), (ValueError,))
    raises("training=True on the simulator default", lambda: TipEnv("simulator default", training=True), (ValueError,))
    sphere = PROJECT / "data" / "twins" / "twin_sphere.h5"
    raises("World.generated on the real volume", lambda: World.generated(E.REAL_VOLUME, TWIN_REF_DIR / "twin_sphere.npz"), (ValueError,))
    raises("World.generated with a missing reference", lambda: World.generated(sphere, Path(tempfile.gettempdir()) / "no_such_reference.npz"),
           (FileNotFoundError,))
    raises("World.generated with drift", lambda: World.generated(sphere, TWIN_REF_DIR / "twin_sphere.npz", drift_velocity_a_per_s=(0.0, 1e-4, 0.0)),
           (ValueError,))
    raises("build_reference into twin_refs", lambda: build_reference(sphere, TWIN_REF_DIR / "env_test.npz"), (ValueError,))
    raises("build_reference over reference.npz", lambda: build_reference(sphere, REFERENCE_FILE), (ValueError,))
    text = Path(inspect.getsourcefile(E)).read_text()
    found = [w for w in ("_world", "get_diagnostic_history", "get_settings(", "get_metadata(", "Reference.get(") if w in text]
    guards["env.py's text names no world-side attribute or method"] = not found
    report("1.11", all(guards.values()), f"{sum(guards.values())} of {len(guards)} guards hold" + (
        "; failing: " + "; ".join(k for k, v in guards.items() if not v) if not all(guards.values()) else ""))

    # 1.12 a pass
    p_info = run_a["infos"][pass_move]
    report("1.12", run_a["rewards"][pass_move] == 0.0 and p_info["dt_s"] > 0.0 and p_info["n_calls"] > 0
           and run_a["record"]["n_positions"] == n_col_moves + 11 and run_a["obs"][pass_move + 1]["last"]["kind"] == "pass",
           f"one 11-pixel pass: reward {run_a['rewards'][pass_move]} in rate mode, {p_info['dt_s']:.3f} s and {p_info['n_calls']} calls "
           f"accounted, n_positions {run_a['record']['n_positions']} = {n_col_moves} columns + 11")

    # 1.13 no world values in the observation
    import fast_reader  # noqa: F401  (puts TipVoxel on the path)
    from TipVoxel_API import Simulator
    tau_true = inspect.signature(Simulator.__init__).parameters["z_settling_tau_s"].default
    world_values = {bm.true_q("published drift"), float(tau_true)} | {float(v) for v in bm.CASES["published drift"]["drift_velocity_a_per_s"] if v != 0.0}
    hits, n_floats = [], 0

    def scan(value, path):
        nonlocal n_floats
        if type(value) is float:
            n_floats += 1
            if value in world_values:
                hits.append(path)
        elif isinstance(value, np.ndarray) and value.dtype.kind == "f":
            n_floats += value.size
            if np.isin(value, list(world_values)).any():
                hits.append(path)
        elif isinstance(value, dict):
            for k, v in value.items():
                scan(v, f"{path}.{k}")
        elif isinstance(value, (list, tuple)):
            for i, v in enumerate(value):
                scan(v, f"{path}[{i}]")

    for m, obs in enumerate(run_y["obs"]):
        scan(obs, f"obs{m}")
    scan(run_y["reset_info"], "reset_info")
    report("1.13", not hits, f"none of {n_floats} floats in Y's observations and reset info equals the true Q {bm.true_q('published drift'):g}, "
                             f"the true stage time constant {tau_true:g} s or a non-zero true drift component" + (f"; found at {hits[:3]}" if hits else ""))
    note("1.13", "the true x drift component is 0.0, which many observed values equal (heights, a zero drift estimate), so zero is not tested")
    drift_env.close(release=False)

    # costs, for the report
    s = run_a["summary"]
    n_cols = s["n_columns"]
    note("1.cost", f"episode A: reset {s['compute_s']['reset_s']:.2f} s, moves {1e3 * s['compute_s']['moves_s'] / s['n_moves']:.0f} ms each, reward "
                   f"{1e3 * s['reward_compute_s'] / n_cols:.1f} ms per column, estimate {s['compute_s']['estimate_s']:.2f} s, scoring "
                   f"{s['compute_s']['score_s']:.2f} s; first column reward {run_a['rewards'][0]}, one column removes nothing")
    env.close()


# --- parts 2 and 3: the done-when and the published numbers ---------------------------------------------
def part2(name):
    import numpy as np
    import benchmark as bm
    from env import World, parts_from_columns, replay, save_episode, score
    from strategies import Lattice

    case, spec = RUNS[name]
    env_first = int(name[1:]) % 2 == 1
    key = bm.run_key(case, spec, 1)

    def fresh():
        with tempfile.TemporaryDirectory() as tmp:
            t = time.time()
            record = bm.run_one(case, spec, seed=1, cache_dir=tmp)
            seconds = time.time() - t
            return record, dict(np.load(Path(tmp) / f"{key}.npz")), seconds

    def through_env():
        t = time.time()
        episode = replay(case, spec, 1)
        return episode, time.time() - t

    if env_first:
        episode, t_env = through_env()
        record, columns, t_fresh = fresh()
    else:
        record, columns, t_fresh = fresh()
        episode, t_env = through_env()
    mine = norm(episode.record)
    diffs = differences(mine, norm(record))
    equal = {k: arrays_equal(episode.columns[k], columns[k]) for k in columns}
    good = not diffs and len(equal) == 9 and all(equal.values()) and set(episode.columns) == set(columns)
    report(f"2.{name}", good, f"{spec[0]} {spec[1]}, {case}: environment against a fresh run_one: {len(diffs)} record fields differ, "
                             f"{sum(equal.values())} of {len(equal)} column arrays equal; "
                             f"{'environment' if env_first else 'run_one'} first; {episode.record['time_s']:.2f} s simulated; computing "
                             f"environment {t_env:.1f} s, run_one {t_fresh:.1f} s" + (f"; {diffs[:4]}" if diffs else ""))
    s = episode.summary
    note(f"2.{name}", f"E_0 {s['e0_mev']:.4f}, running error at the end {s['e_running_end_mev']:.4f}, final {s['e_final_mev']:.4f} meV; "
                      f"{s['n_moves']} moves, {s['n_drift_checks']} drift checks; reward sum {s['reward_sum']:.2f} (rate), "
                      f"{1e3 * s['compute_s']['moves_s'] / s['n_moves']:.0f} ms per move, {1e3 * s['reward_compute_s'] / max(s['n_columns'], 1):.1f} ms "
                      f"per reward, estimate {s['compute_s']['estimate_s']:.1f} s")
    row = dict(run=name, case=case, policy=spec[0], settings=spec[1], env=_numbers(episode.record), fresh=_numbers(record),
               env_vs_fresh_fields=len(diffs), env_vs_fresh_largest=largest_relative(mine, norm(record)), t_env=t_env, t_fresh=t_fresh,
               e0=s["e0_mev"], e_running_end=s["e_running_end_mev"], ms_per_move=1e3 * s["compute_s"]["moves_s"] / s["n_moves"],
               ms_per_reward=1e3 * s["reward_compute_s"] / max(s["n_columns"], 1))
    cached_path = bm.CACHE_DIR / f"{key}.json"
    cached = json.loads(cached_path.read_text()) if cached_path.exists() else None
    if cached is not None:
        row.update(cached=_numbers(cached), env_vs_cache_largest=largest_relative(mine, cached))
    TABLE.append(row)

    if name in MAC_CACHED:
        number = MAC_CACHED.index(name) + 1
        if cached is None:
            report(f"3.{number}", False, f"{name}: no cached record {key}")
            return
        diffs_c = differences(cached, mine, only_a=True)
        extra = extra_fields(mine, cached)
        text = (f"{name}: every field of the cached record {key} (made on this Mac) equals the environment's: {len(diffs_c)} differ"
                + (f" {diffs_c[:4]}" if diffs_c else ""))
        good = not diffs_c
        if name == "R3":
            saved = dict(np.load(cached_path.with_suffix(".npz")))
            npz_equal = len(saved) == 9 and all(arrays_equal(episode.columns[k], saved[k]) for k in saved)
            good &= npz_equal
            text += f"; cached columns equal the environment's bit for bit ({npz_equal}); energy {episode.record['energy']['rms_closest_plane_mev']:.4f} meV"
        report(f"3.{number}", good, text)
        if extra:
            note(f"3.{number}", f"fields only the environment's record has (newer code than the cached run): {extra}")
        if name == "R3":
            with tempfile.TemporaryDirectory() as tmp:
                save_episode(episode, tmp)
                found = [r for r in bm.load_records(tmp) if bm.run_key(r["case"], (r["policy"], r["settings"]), r["seed"]) == key]
                rescored = bm.rescore(case, spec, 1, cache_dir=tmp)
                d_found = differences(norm(found[0]), mine) if len(found) == 1 else ["not found"]
                d_rescored = differences(norm(rescored), mine) if rescored is not None else ["not rescored"]
            report("3.6", len(found) == 1 and not d_found and not d_rescored,
                   f"R3's episode saved to a temporary folder: benchmark.load_records finds it under its run key ({len(found)} record, "
                   f"{len(d_found)} fields differ) and benchmark.rescore returns it unchanged apart from rescore_compute_s ({len(d_rescored)} differ)")
    if name in LINUX_CACHED:
        number = 4 + LINUX_CACHED.index(name)
        if cached is None:
            report(f"3.{number}", False, f"{name}: no cached record {key}")
            return
        saved = dict(np.load(cached_path.with_suffix(".npz")))
        world = World.from_case(case)
        ref = world.reference
        lattice = Lattice(ref.x, ref.y, ref.z, ref.corner_mask)
        acquisition = dict(time_s=cached["time_s"], settle_s=cached["settle_s"], n_calls=cached["n_calls"], calibrated_q=cached["calibrated_q"],
                           calibrated_tau_s=cached["calibrated_tau_s"], compute_s=cached["compute_s"],
                           world={k: cached[k] for k in ("range_backoffs", "drift") if k in cached})
        rescored = norm(score(world, parts_from_columns(spec, cached_path.with_suffix(".npz"), lattice), spec, 1, acquisition))
        d_score = differences(rescored, cached)
        report(f"3.{number}a", not d_score, f"{name} scoring half: the cached columns (made on Linux) scored by parts_from_columns and score with "
                                           f"the cached acquisition fields equal the cached record: {len(d_score)} fields differ" + (f" {d_score[:4]}" if d_score else ""))
        exact = {k: arrays_equal(episode.columns[k], saved[k]) for k in ("xs", "ys", "measured_xy", "sensor")}
        counts = (episode.record["n_calls"] == cached["n_calls"], episode.record["n_positions"] == cached["n_positions"])
        ratio = max(float(np.max(np.abs(episode.columns["values"] - saved["values"]) / saved["stds"])),
                    float(np.max(np.abs(episode.columns["extra_curves"] - saved["extra_curves"]) / saved["extra_stds"])))
        report(f"3.{number}b", all(exact.values()) and all(counts) and ratio <= 1e-6,
               f"{name} acquisition half: xs, ys, measured_xy and sensor equal exactly ({all(exact.values())}), n_calls and n_positions equal "
               f"({all(counts)}); every column value within {ratio:.1e} of its own error bar (limit 1e-6)")
        d_close, worst = close_differences(mine, cached)
        absent = extra_fields(mine, cached)
        report(f"3.{number}c", not d_close, f"{name} end to end against the cache: every float within 1e-6 relative (largest {worst:.1e}), "
                                           f"integers, strings and list lengths exact, miss lists within 1e-4: {len(d_close)} differ"
                                           + (f" {d_close[:4]}" if d_close else ""))
        if absent:
            note(f"3.{number}c", f"fields absent from the cached record: {absent}")


def _numbers(record):
    return dict(time_s=record["time_s"], n_calls=record["n_calls"], df_rms_hz=record["df"]["rms_hz"],
                energy_rms_mev=record["energy"]["rms_closest_plane_mev"], df_coverage=record["df"].get("coverage_95"),
                energy_coverage=record["energy"].get("coverage_95"))


# --- part 4: generated volumes ----------------------------------------------------------------------------
DATA_ARRAYS = ("x", "y", "z", "df_raw", "df", "substrate_df", "substrate_df_full", "energy", "corner_mask", "molecule_mask", "pixel_noise_hz")
MATRICES = ("to_energy", "to_force", "to_shift", "to_energy_full", "to_force_full", "substrate_energy", "substrate_force", "z_substrate")


def part4_reference(shared):
    import numpy as np
    from env import build_reference
    from reference import Reference
    t = time.time()
    path = build_reference(PROJECT / "data" / "twins" / "twin_sphere.h5", Path(shared) / "twin_sphere_ref.npz")
    seconds = time.time() - t
    built, saved = Reference.load(path), Reference.load(TWIN_REF_DIR / "twin_sphere.npz")
    data_equal = all(arrays_equal(getattr(built, n), getattr(saved, n)) for n in DATA_ARRAYS) and built.meta == saved.meta
    gaps = {n: float(np.max(np.abs(getattr(built, n) - getattr(saved, n)))) for n in MATRICES}
    report("4.1", path.exists() and data_equal,
           f"build_reference(data/twins/twin_sphere.h5, <tmp>/twin_sphere_ref.npz) in {seconds:.0f} s, peak memory {rss_bytes() / 1e9:.2f} GB; "
           f"against the benchmark's own data/derived/twin_refs/twin_sphere.npz its meta and every array taken from the data (frequency shift, "
           f"energy, substrate curves, masks, pixel noise) are bit-identical ({data_equal})")
    note("4.1", "the conversion matrices are not bit-reproducible between the two builds: largest absolute difference from the saved twin reference "
                + ", ".join(f"{n} {g:.1e}" for n, g in gaps.items()) + " (the same with 1, 2 or 4 math threads; the saved file was built "
                "on this Mac on 16 Dec at 15:56, before the .venv's numpy and scipy were installed anew at 18:09, the probable cause)")


def part4_generated(shared):
    import gc
    from env import RandomAgent, TipEnv, World, run_episode
    sphere = PROJECT / "data" / "twins" / "twin_sphere.h5"

    def episode(world):
        env = TipEnv(world, training=True)
        t = time.time()
        out = run_episode(env, RandomAgent(n_columns=30, seed=3), seed=5)
        env.close(release=False)
        return out, time.time() - t

    case, _ = episode("twin sphere")
    generated, seconds = episode(World.generated(sphere, TWIN_REF_DIR / "twin_sphere.npz"))   # read only: Reference.load
    gc.collect()
    a, b = norm(generated.record), norm(case.record)
    diffs = [d for d in differences(a, b) if d[0] != "/case"]
    report("4.2", not diffs and a["case"] == "twin_sphere" and b["case"] == "twin sphere" and "truth" in a,
           f"a 30-column training episode on World.generated(twin_sphere.h5, the benchmark's saved twin reference, read only) equals the same "
           f"episode on the case 'twin sphere' in every record field but the case name ({len(diffs)} differ) and carries a truth block "
           f"({'truth' in a}); {seconds:.0f} s computing" + (f"; {diffs[:4]}" if diffs else ""))
    note("4.2", f"E_0 {generated.summary['e0_mev']:.3f} meV, final {generated.summary['e_final_mev']:.3f} meV against the reference, "
                f"{a['truth']['rms_closest_plane_mev']:.3f} meV against the truth; {a['time_s']:.2f} s simulated")
    reference = Path(shared) / "twin_sphere_ref.npz"
    if not reference.exists():
        report("4.3", False, "no reference from 4.1")
        return
    rebuilt, _ = episode(World.generated(sphere, reference))
    c = norm(rebuilt.record)
    exact = [d for d in differences(c, a)]
    close, worst = close_differences(c, a, rel=1e-9)
    same_acquisition = all(c[k] == a[k] for k in ("time_s", "n_calls", "n_positions", "calibrated_q", "calibrated_tau_s"))
    report("4.3", not close and same_acquisition and "truth" in c,
           f"the same episode on World.generated with the reference built in 4.1: identical acquisition ({same_acquisition}); every score within "
           f"1e-9 relative of 4.2's ({len(close)} outside; {len(exact)} fields differ at all, largest relative difference {worst:.1e}, from the "
           f"conversion matrices of 4.1's note)")


# --- the child ------------------------------------------------------------------------------------------
def child(job, out, shared):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    t0 = time.time()
    try:
        if job == "part1":
            part1()
        elif job in RUNS:
            part2(job)
        elif job == "ref41":
            part4_reference(shared)
        elif job == "gen42":
            part4_generated(shared)
        else:
            raise ValueError(f"unknown job {job}")
    except Exception:   # noqa: BLE001 (reported as a failure)
        report(job, False, f"the job raised: {traceback.format_exc()[-2000:]}")
    Path(out).write_text(json.dumps(dict(lines=LINES, table=TABLE, seconds=time.time() - t0, maxrss=rss_bytes()), default=str))


# --- the parent -------------------------------------------------------------------------------------------
def manifest():
    files = [REFERENCE_FILE] + sorted(TWIN_REF_DIR.glob("*")) + sorted(p for p in CACHE_DIR.rglob("*") if p.is_file()) + sorted(TWINS_DIR.glob("*"))
    return {str(p): (p.stat().st_size, p.stat().st_mtime_ns) for p in files if p.is_file()}


TITLES = {"part1": "1. The rules (real volume, seed 7)", "ref41": "4.1 A reference for a generated volume",
          "gen42": "4.2-4.3 A training episode on a generated volume"}


def parent(quick):
    jobs = QUICK_JOBS if quick else JOBS
    started = time.time()
    before = manifest()
    n_cache = sum(1 for k in before if k.startswith(str(CACHE_DIR)))
    environment = dict(os.environ, VECLIB_MAXIMUM_THREADS="2", OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2")
    lines, rows, costs = [], [], []
    with tempfile.TemporaryDirectory(prefix="check_env_") as shared:
        for job in jobs:
            title = TITLES.get(job) or f"2. {job}: {RUNS[job][1][0]} {RUNS[job][1][1]} in '{RUNS[job][0]}'"
            print(f"\n{title}", flush=True)
            out = Path(shared) / f"{job}.json"
            t0 = time.time()
            proc = subprocess.run([sys.executable, "-I", str(Path(__file__).resolve()), "--job", job, "--out", str(out), "--shared", shared],
                                  env=environment, capture_output=True, text=True)
            seconds = time.time() - t0
            if out.exists():
                result = json.loads(out.read_text())
            else:
                result = dict(lines=[["FAIL", job, f"the child wrote no result (exit {proc.returncode}): {proc.stderr[-1500:]}"]], table=[],
                              seconds=seconds, maxrss=None)
            if proc.returncode != 0 and out.exists():
                result["lines"].append(["FAIL", job, f"the child exited with {proc.returncode}: {proc.stderr[-800:]}"])
            for status, ident, text in result["lines"]:
                print(f"   {status:4s} {ident} {text}", flush=True)
            lines += result["lines"]
            rows += result.get("table", [])
            costs.append((job, seconds, result.get("maxrss")))
    print("\n5. Memory and files", flush=True)
    over = [(job, rss) for job, _, rss in costs if rss is None or rss > MAX_RSS]
    worst = max((rss or 0) for _, _, rss in costs)
    line = ["ok" if not over else "FAIL", "5.1", f"every child's peak memory is at most {MAX_RSS / 1e9:.1f} GB (largest {worst / 1e9:.2f} GB)"
            + (f"; over or unknown: {over}" if over else "")]
    after = manifest()
    changed = sorted(k for k in set(before) | set(after) if before.get(k) != after.get(k))
    line2 = ["ok" if not changed else "FAIL", "5.2", f"{len(before)} files unchanged in name, size and modification time: data/derived/reference.npz, "
                                                    f"twin_refs/*, the {n_cache} files of data/derived/benchmark and data/twins/*"
             + (f"; changed: {changed[:5]}" if changed else "")]
    for status, ident, text in (line, line2):
        print(f"   {status:4s} {ident} {text}", flush=True)
    lines += [line, line2]
    print(f"   note 5.3 {', '.join(f'{job} {s:.0f} s / {(r or 0) / 1e9:.2f} GB' for job, s, r in costs)}; total {time.time() - started:.0f} s; "
          f"parent peak memory {rss_bytes() / 1e9:.2f} GB", flush=True)
    if rows:
        print("\nReproduction table (seed 1): environment | fresh run_one | cached record", flush=True)
        for r in rows:
            cells = []
            for name in ("env", "fresh", "cached"):
                n = r.get(name)
                cells.append("-" if n is None else f"{n['time_s']:.2f} s, {n['n_calls']} calls, {n['df_rms_hz']:.5f} Hz, {n['energy_rms_mev']:.4f} meV, cov "
                             f"{_cov(n['df_coverage'])}/{_cov(n['energy_coverage'])}")
            print(f"   note {r['run']} {r['policy']} {r['case']}: " + " | ".join(cells)
                  + f"; env vs fresh: {r['env_vs_fresh_fields']} fields differ; env vs cache: largest relative difference "
                  + (f"{r['env_vs_cache_largest']:.1e}" if "env_vs_cache_largest" in r else "-"), flush=True)
    failed = [ident for status, ident, _ in lines if status == "FAIL"]
    n_checks = sum(status in ("ok", "FAIL") for status, _, _ in lines)
    print("\nRESULT: " + (f"all checks passed ({n_checks} checks)" if not failed else f"{len(failed)} of {n_checks} checks FAILED: {', '.join(failed)}"),
          flush=True)
    return 0 if not failed else 1


def _cov(value):
    return "-" if value is None else f"{100 * value:.1f}%"


if __name__ == "__main__":
    args = sys.argv[1:]
    if "--job" in args:
        child(args[args.index("--job") + 1], args[args.index("--out") + 1], args[args.index("--shared") + 1])
    else:
        sys.exit(parent("--quick" in args))
