"""The instrument layer: the only door between an acquisition algorithm and the simulator.

An algorithm sees a microscope, not a data file. Through this class it can

    start(x, y)                    approach once, at the top of the height range
    calibrate()                    learn the sensor's damping, the stage time constant and the noise
    column(x, y, ...)              one descent or ascent, returned as a fitted df(z) curve with error bars
    scan_pass(z, points, ...)      one constant-height pass, returned as df per pixel with error bars
    hold(duration)                 stay and read

and nothing else. The rules are enforced here so that every acquisition method is compared
under the same conditions (plan, section 9):

- One approach. `start` can be called once; it is the simulator's `reset`, which is free and
  returns true values, so it must not be available as a measurement.
- Noise is always on (noise.py), unless the instrument is built with noise=False for debugging.
- Time is the simulator's cumulative dwell (`elapsed_s`). Each lateral jump is followed by a
  settling hold of three stage time constants, counted separately in `settle_s`, so that
  `elapsed_s - settle_s` is the time under the simulator's own rule of free lateral moves.
- The simulator's settings, diagnostics and data reader are not exposed. What the algorithm
  knows about the dynamics is what `calibrate` estimated from readings.
- The moves are `column` (a fitted descent or ascent), `scan_pass` (a fitted constant-height
  pass) and `point` (the conventional step, wait and read, kept as the baseline).

Drift. Positions given to the moves are in the sample frame: where the tip was relative to the
sample at the moment of the approach. The instrument subtracts its current estimate of the
drift displacement from every command, so the tip lands where it was asked to. The estimate
comes from `set_drift_reference()` (a small patch of the current image, recorded once) and
`check_drift()` (the same patch again, registered against the reference); see drift.py.
`calibrate` also estimates vertical drift from its height legs. Until a drift is measured to
be significant, no correction is applied.

Damping. `calibrate` takes Q from lateral steps at the closest plane, which needs lateral contrast
there. It then tests the result: if the fit's own relative error on the damping exceeds
`max_rel_se`, or the fitted step between the two scouted positions is below `min_step_hz`, Q is
taken instead from `ring_down_q` (an Instrument argument: a Q measured separately, as a ring-down
would) or, failing that, from height steps at the closest plane. The result then carries
`Calibration.damping_fallback`, which says why and how; it is None whenever the test passes, and
the calibration is then exactly what it was before the test existed.

Sensor. The stiffness is read from the file's 'spring_constant' attribute, which TipVoxel's format
does not require; for a file without it, pass `stiffness_n_per_m`. The current noise comes from
the file's Noise/Current profile; a file without one opens only with noise=False.

World side and algorithm side are kept apart in the code: attributes starting with `_world`
hold the simulator and the true noise model and are used only to produce readings.
"""
import math
import os
import sys
from dataclasses import dataclass

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from drift import DriftTracker, PatchReference  # noqa: E402
from fast_reader import DATA_PATH, FastSimulator  # noqa: E402
from noise import NoiseModel  # noqa: E402
from TipVoxel_1_1 import DataToolError  # noqa: E402  (importable once fast_reader has set the path)
from observer import (calibrate_dynamics, calibrate_gamma, fit_curve, fit_pixels, glide_commands,  # noqa: E402
                      stage_path)
from pes import file_stiffness  # noqa: E402

HEIGHT_STEP_SE_SCALE = 2.0      # the height steps' damping error is the fit's own times this (calibrate's docstring)
REGISTRATION_SCALE_ERROR = 0.08  # a registered shift is right to about 8% of its size (check_drift.py, part 1)
PIXEL_TIME_S = 6.9e-3  # averaging time assumed for the file's current-noise profile (512 x 512 image in 30 min)


class RuleViolation(RuntimeError):
    """An algorithm asked for something the rules do not allow."""


@dataclass(frozen=True)
class DampingFallback:
    """Why the damping from the lateral steps was not used, and what was used instead (Calibration.damping_fallback)."""
    reason: str                 # which part of the reliability test failed
    lateral_q: float            # Q from the lateral steps (inf when their damping came out as zero)
    lateral_rel_se: float       # its gamma_se / gamma
    step_contrast_hz: float     # median fitted frequency-shift step between the two scouted positions
    source: str                 # where Q came from: "ring-down" (Instrument's ring_down_q), "height steps", or "lateral steps"
    reliable: bool              # whether the Q used passed the test (a ring-down Q is taken as exact)
    height_q: float = float("nan")         # Q from the height steps, when they were taken
    height_rel_se: float = float("nan")    # its relative error: the fit's own times HEIGHT_STEP_SE_SCALE
    height_step_hz: float = float("nan")   # fitted frequency-shift difference between the two heights stepped between
    time_s: float = 0.0                    # acquisition time the height steps added


@dataclass(frozen=True)
class Calibration:
    gamma: float            # pi f0 / Q, 1/s
    quality_factor: float
    tau_z: float            # stage time constant, s
    phase_density: float    # detector noise as phase noise, rad/sqrt(Hz)
    thermal_density: float  # thermal frequency noise, Hz/sqrt(Hz)
    gamma_se: float
    time_s: float           # acquisition time the calibration cost
    drift_z: float = 0.0    # vertical drift seen in the height legs, A/s
    drift_z_se: float = float("inf")
    # Not a dataclass field, so that the nine fields above, and every record and observation built from them, are
    # unchanged: None unless the damping from the lateral steps failed its reliability test (then a DampingFallback).
    damping_fallback = None


@dataclass(frozen=True)
class ColumnResult:
    x: float
    y: float
    z_hi: float
    direction: str
    fit: object             # observer.CurveFit: fit(z) in Hz, fit.std(z)
    z_samples: np.ndarray   # estimated stage height at each reading
    current_na: np.ndarray  # tunneling current at each reading
    t_start: float
    t_end: float
    n_calls: int

    @property
    def z_min(self):
        """Lowest height actually reached. Above the bottom of the range when upward drift has carried it out of reach."""
        return float(np.min(self.z_samples))


@dataclass(frozen=True)
class PointResult:
    x: float
    y: float
    z: float                # height held (equal to the height asked for unless drift carried it out of reach)
    shift_hz: float         # the PLL's frequency reading at the end of the read, taken at face value
    std_hz: float           # its noise; any lag left after the wait is NOT in it
    current_na: float
    t_start: float
    t_end: float
    n_calls: int


@dataclass(frozen=True)
class DriftReference:
    x: float                    # centre of the reference patch
    y: float
    z: float
    peak_current_na: float
    predicted_se_a: np.ndarray  # precision one later check can be expected to reach, (x, y, z)
    usable: bool                # False: too little current structure here; drift checks will be declined
    time_s: float


@dataclass(frozen=True)
class DriftCheck:
    accepted: bool              # False: the registration was not trustworthy and the estimate was left as it was
    time_s: float               # when the patch was recorded
    residual_a: np.ndarray      # how far the patch was from where the estimate before this check put it, (x, y, z)
    residual_se_a: np.ndarray
    velocity: np.ndarray        # drift velocity estimate after this check, A/s
    velocity_se: np.ndarray
    new_reference: bool = False # the reference was recorded afresh after this check (see check_drift)


@dataclass(frozen=True)
class PassResult:
    z: float                # height asked for
    points: np.ndarray      # (n, 2) lateral positions actually measured (equal to those asked for, except at the edges under drift)
    shift_hz: np.ndarray    # frequency shift per pixel
    std_hz: np.ndarray
    current_na: np.ndarray  # mean current per pixel
    t_start: float
    t_end: float
    n_calls: int
    heights: np.ndarray = None  # height actually held at each pixel (equal to z unless drift carried z out of reach)
    current_se_na: np.ndarray = None  # standard error of each pixel's mean current, from the scatter of its readings


class Instrument:
    def __init__(self, data_path=None, *, seed=0, noise=True, temperature_k=5.0, deflection_noise_m_per_rthz=22e-15,
                 lateral_settle_s="auto", scan_speed_limit_a_per_s=20.0, max_call_s=2.5e-3, stiffness_n_per_m=None,
                 ring_down_q=None, **simulator_settings):
        """`simulator_settings` go to TipVoxel's Simulator (quality_factor, z_settling_tau_s, PLL gains, drift).

        lateral_settle_s: hold after each lateral jump. "auto" is three stage time constants as
        calibrated (45 ms before calibration); 0 gives the simulator's own rule of free jumps.
        scan_speed_limit_a_per_s: within a pass, neighbouring pixels visited slower than this
        count as continuous scanning and need no settling hold.
        stiffness_n_per_m: the cantilever stiffness, for a file without a 'spring_constant'
        attribute (TipVoxel's format does not require one); by default the file's value.
        ring_down_q: a quality factor measured separately, as a ring-down would. It is used only if
        the damping from calibrate()'s lateral steps fails its reliability test, and then in place
        of the height-step fallback.
        """
        import h5py
        if ring_down_q is not None:
            try:
                good = math.isfinite(float(ring_down_q)) and float(ring_down_q) > 0.0
            except (TypeError, ValueError):
                good = False
            if not good:
                raise ValueError(f"ring_down_q must be a positive number (a quality factor), not {ring_down_q!r}")
        path = DATA_PATH if data_path is None else data_path
        self._world_sim = FastSimulator(path, **simulator_settings)
        try:
            settings = self._world_sim.get_settings()
            self._world_noise = (NoiseModel.from_file(path, stiffness_n_per_m=stiffness_n_per_m, quality_factor=settings.quality_factor,
                                                      temperature_k=temperature_k, deflection_noise_m_per_rthz=deflection_noise_m_per_rthz)
                                 if noise else None)
            with h5py.File(path, "r") as h:
                if "Noise/Current/zMeasured" in h and "Noise/Current/sigmaMeasured" in h:
                    self._world_current_noise = (h["Noise/Current/zMeasured"][...], h["Noise/Current/sigmaMeasured"][...])
                elif noise:
                    raise ValueError(f"{path} has no current-noise profile (datasets Noise/Current/zMeasured and sigmaMeasured), which "
                                     "the instrument's noise needs; TipVoxel requires it only for noise simulation: add it, or use noise=False")
                else:
                    self._world_current_noise = None
                self.stiffness_n_per_m = file_stiffness(h.attrs, stiffness_n_per_m, path)
        except BaseException:
            self._world_sim.close()
            raise
        self._ring_down_q = None if ring_down_q is None else float(ring_down_q)
        self._damping_test = None            # (gamma_se / gamma, step contrast in Hz) of the last calibration's lateral steps
        meta = self._world_sim.get_metadata()
        self.f0_hz = float(meta["resonance_frequency"])
        self.amplitude_pm = float(meta["oscillation_amplitude"])
        self.bounds = self._world_sim.get_bounds()
        self.max_call_s = float(max_call_s)
        self.scan_speed_limit = float(scan_speed_limit_a_per_s)
        self._settle_option = lateral_settle_s
        self._rng = np.random.default_rng(seed)
        self.calibration = None
        self.settle_s = 0.0
        self.log = []
        self._started = False
        self._x = self._y = self._z_cmd = self._z_est = None
        # every reading the algorithm has received, as parallel lists
        self._t, self._dwell, self._drive, self._phase, self._amp, self._cur = [], [], [], [], [], []
        self._zc, self._zt = [], []          # height command as sent, and the same in the sample frame
        self._drift = DriftTracker()
        self._comp_v = np.zeros(3)           # drift velocity currently used to correct commands
        self._comp_history = [(0.0, np.zeros(3))]
        self._patch = None
        self._scouted = []                   # (current, x, y) at the closest plane, from calibration
        self._best_current = None            # the same, largest seen in any later reading near the closest plane
        self.range_backoffs = 0              # commands the simulator refused at the edge of its stored volume

    # --- housekeeping -------------------------------------------------------------------
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        self._world_sim.close()

    @property
    def elapsed_s(self):
        """Acquisition time so far: the simulator's cumulative dwell."""
        return self._t[-1] if self._t else 0.0

    @property
    def free_jump_time_s(self):
        """Acquisition time under the simulator's own rule that lateral jumps are free."""
        return self.elapsed_s - self.settle_s

    @property
    def n_calls(self):
        return max(len(self._t) - 1, 0)

    @property
    def lateral_settle_s(self):
        if self._settle_option != "auto":
            return float(self._settle_option)
        return 3.0 * self.calibration.tau_z if self.calibration else 0.045

    def _require(self, calibrated=True):
        if not self._started:
            raise RuleViolation("Call start(x, y) first.")
        if calibrated and self.calibration is None:
            raise RuleViolation("Call calibrate() before measuring.")

    def _check_xy(self, x, y):
        (x0, x1), (y0, y1) = self.bounds["x"], self.bounds["y"]
        if not (x0 <= x <= x1 and y0 <= y <= y1):
            raise RuleViolation(f"Position ({x}, {y}) is outside the scan frame.")

    # --- readings -----------------------------------------------------------------------
    def _record(self, result, dwell, z_sent, z_target):
        """Turn one simulator result into the noisy reading the algorithm receives."""
        drive, phase, amp = result.frequency_shift_hz, result.phase_error_rad, result.amplitude_pm / self.amplitude_pm
        current = result.current_na
        if self._world_noise is not None:
            d, p, a, _, _ = self._world_noise.apply([dwell], [drive], [phase], [amp], self._rng)
            drive, phase, amp = float(d[0]), float(p[0]), float(a[0])
            zs, sig = self._world_current_noise
            current += float(np.interp(result.command_z_a, zs, sig)) * math.sqrt(PIXEL_TIME_S / dwell) * self._rng.standard_normal()
        self._t.append(result.time_s)
        self._dwell.append(dwell)
        self._drive.append(drive)
        self._phase.append(phase)
        self._amp.append(amp)
        self._cur.append(current)
        self._zc.append(z_sent)
        self._zt.append(z_target)

    def _measure(self, x, y, z, dwell):
        """One simulator call at a position given in the sample frame.

        The command sent is the position minus the estimated drift displacement. The simulator
        refuses any command, or any drifted tip position, outside its stored volume; a refused
        command is pulled back inside by the smallest amount and the call repeated. The position
        actually reached, in the sample frame, is what the instrument then records.
        """
        d = self._comp_v * (self.elapsed_s + 0.5 * dwell)
        limits = [self.bounds["x"], self.bounds["y"], self.bounds["z"]]
        cmd = [min(max(v - d[k], limits[k][0]), limits[k][1]) for k, v in enumerate((x, y, z))]
        tau = self.calibration.tau_z if self.calibration is not None else 0.03
        for _ in range(12):
            try:
                result = self._world_sim.measure(cmd[0], cmd[1], cmd[2], dwell)
                break
            except (ValueError, DataToolError) as error:
                text = str(error)
                if "outside" not in text:
                    raise
                self.range_backoffs += 1
                if text[:2] in ("X=", "Y=", "Z="):
                    k = "XYZ".index(text[0])
                    value = float(text[2:].split()[0])
                    lo, hi = limits[k]
                    # a height command moves the stage only part of the way within one dwell
                    reach = -math.expm1(-dwell / tau) if k == 2 else 1.0
                    cmd[k] += ((lo - value) + 2e-4 if value < lo else (hi - value) - 2e-4) / reach
                else:  # a lookup at the very edge: step every coordinate slightly inwards
                    cmd = [c + 1e-3 * (1 if c - lo_ < hi_ - c else -1) for c, (lo_, hi_) in zip(cmd, limits)]
                cmd = [min(max(c, lo_), hi_) for c, (lo_, hi_) in zip(cmd, limits)]
        else:
            raise RuleViolation("The simulator kept refusing a command at the edge of its stored volume.")
        self._x, self._y, self._z_cmd = cmd[0] + d[0], cmd[1] + d[1], cmd[2] + d[2]
        self._record(result, dwell, cmd[2], self._z_cmd)
        if self.calibration is not None:
            self._z_est = self._z_cmd + (self._z_est - self._z_cmd) * math.exp(-dwell / self.calibration.tau_z)
            if self._z_est - limits[2][0] < 0.1 and (self._best_current is None or self._cur[-1] > self._best_current[0]):
                self._best_current = (self._cur[-1], self._x, self._y)

    def _stay(self, duration, z=None):
        """Read at the current lateral position for `duration`, in calls no longer than max_call_s."""
        z = self._z_cmd if z is None else z
        n = max(1, int(math.ceil(duration / self.max_call_s - 1e-9)))
        for _ in range(n):
            self._measure(self._x, self._y, z, duration / n)
        return n

    def _arrays(self, i0):
        sl = slice(i0, len(self._t))
        return tuple(np.array(v[sl]) for v in (self._t, self._dwell, self._drive, self._phase, self._amp, self._cur))

    def _sigmas(self, dwell, amp):
        cal = self.calibration
        if cal is None or cal.phase_density <= 0.0:
            return None, None
        return cal.phase_density / (np.maximum(amp, 0.05) * np.sqrt(dwell)), cal.thermal_density / np.sqrt(2.0 * dwell)

    # --- the moves an algorithm may make --------------------------------------------------
    def start(self, x, y, z=None):
        """Approach once. z defaults to the top of the height range."""
        if self._started:
            raise RuleViolation("start() can be called only once: the simulator's reset is free and returns true values.")
        self._check_xy(x, y)
        z = self.bounds["z"][1] if z is None else float(z)
        self._started = True
        self._x, self._y, self._z_cmd, self._z_est = float(x), float(y), z, z
        self._record(self._world_sim.reset(x, y, z), self.max_call_s, z, z)
        self.log.append(dict(move="start", x=x, y=y, z=z, t0=0.0, t1=0.0))

    def hold(self, duration):
        """Stay at the current position and read. Returns (time, drive, phase, amplitude, current) arrays."""
        self._require(calibrated=False)
        i0 = len(self._t)
        self._stay(duration)
        t, _, drive, phase, amp, cur = self._arrays(i0)
        return t, drive, phase, amp, cur

    def calibrate(self, static_s=0.3, leg_s=0.25, legs=5, call_s=1e-3, scout_s=0.02, grid=4, step_s=0.15, steps=10,
                  max_rel_se=0.1, min_step_hz=0.6, fallback_steps=20, fallback_step_s=0.2, fallback_height=10.0):
        """Estimate noise levels, the sensor's damping and the stage time constant from readings alone.

        Must be the first thing after start(), while the stage is still exactly where it was
        approached. Four parts:
        1. A static record at the start gives the two noise densities.
        2. An odd number of height legs (down, up, down, ...) over the full range, each a staircase
           that slows near the surface so both directions resolve the same structure.
        3. With the stage settled at the closest plane, a coarse grid of lateral positions is
           visited briefly to find the two with the most different frequency shift; the tip then
           steps back and forth between them. Each step leaves a phase transient, which fixes the
           damping (observer.calibrate_gamma). This uses the simulator's instantaneous lateral
           moves as step excitations; a real instrument would measure Q with a ring-down, which
           the simulator does not offer.
        4. The disagreement between the down and up legs then fixes the stage time constant
           (observer.calibrate_dynamics, with the damping known).
        The tip is left at the closest plane. With the defaults the calibration costs about 3.5 s and
        recovers Q and the time constant to about 1-2% (check_instrument.py). The legs also give
        the vertical drift velocity, because drift makes successive legs in the same direction
        disagree; it is handed to the drift tracker as a first estimate.

        Part 3 needs lateral contrast at the closest plane. Its damping is not used if its relative
        standard error exceeds `max_rel_se` or the median fitted step between the two positions is
        below `min_step_hz`. Measured over 132 calibrations of the CoPc file in every benchmark and
        check world, its three twins and a pentacene test volume: at most 0.026 and at least 2.5 Hz
        (twin sphere, the weakest: 0.0258 and 2.47 Hz over 40 seeds). On a single gold adatom (16
        calibrations, Q 3,000 and 10,000): 0.37-4.2 (or no damping at all) and 0.005-0.17 Hz. The
        limits sit about four times from both. Q then comes from the instrument's `ring_down_q` if
        one was given; otherwise from `fallback_steps` height steps of `fallback_height` at the
        closest plane, `fallback_step_s` each, followed by four legs, all fitted at once with the
        damping free (observer.calibrate_dynamics; 5 s more, which strategies.CALIBRATION_S does not
        count). On the adatom that Q is 2.2% high on average, 2.9% rms and at most 4.8% off at
        Q 3,000 (12 seeds), and 3.2% rms, at most 4.8%, at Q 10,000 (4 seeds); the fit's own error
        is 1.8 and 1.2 times smaller than that, so it is doubled (HEIGHT_STEP_SE_SCALE: 3.2% and 5.3%
        at the median, the errors seen 0.9 and 0.6 times that, rms) before it is compared with the
        lateral steps', tested against `max_rel_se` and returned as gamma_se. A Q error matters: on
        the adatom (the lateral model, 1 A) each 1% of Q costs about 0.4 meV of energy error.
        `fallback_steps=0` leaves Q from the lateral steps, flagged. Either way the result carries a
        DampingFallback (`damping_fallback`). When the test passes nothing is added: no readings, no
        random draws, the same numbers. `steps` must be at least 2.
        """
        self._require(calibrated=False)
        if self.calibration is not None or self.n_calls:
            raise RuleViolation("calibrate() must come directly after start().")
        if int(steps) < 2:
            raise ValueError(f"calibrate() needs at least 2 lateral steps (steps={steps!r}): the damping test compares successive steps")
        z_start, z_lo = self._z_cmd, self.bounds["z"][0]
        for _ in range(int(round(static_s / call_s))):
            self._measure(self._x, self._y, z_start, call_s)
        _, _, drive, phase, _, _ = self._arrays(1)
        if self._world_noise is not None:
            phase_density = float(np.std(phase)) * math.sqrt(call_s)
            thermal_density = float(np.std(drive)) * math.sqrt(2.0 * call_s)
        else:
            phase_density = thermal_density = 0.0

        def sigmas(dwell, amp):
            if phase_density <= 0.0:
                return None, None
            return phase_density / (np.maximum(amp, 0.05) * np.sqrt(dwell)), thermal_density / np.sqrt(2.0 * dwell)

        # 2. height legs: down, up, down, ..., as exponential staircases
        i_legs = len(self._t) - 1
        n_leg = int(round(leg_s / call_s))
        span = z_start - z_lo
        tau_c = leg_s / math.log(span / 0.01)
        down = [z_lo + span * math.exp(-(k + 1) * call_s / tau_c) for k in range(n_leg)]
        up = [z_lo + min(span, 0.01 * math.exp((k + 1) * call_s / tau_c)) for k in range(n_leg)]
        if legs % 2 == 0:
            raise ValueError("legs must be odd, so that the last leg ends at the closest plane")
        commands = sum(([down, up][k % 2] for k in range(legs)), [])
        dwells = [call_s] * len(commands)
        for cmd, dw in zip(commands, dwells):
            self._measure(self._x, self._y, cmd, dw)
        legs = self._arrays(i_legs)
        leg_sig = sigmas(legs[1], legs[4])

        # 3. lateral steps at the closest plane
        self._stay(0.1, z=z_lo)
        (x0, x1), (y0, y1) = self.bounds["x"], self.bounds["y"]
        fractions = (np.arange(grid) + 0.5) / grid
        scouted = []
        for j, fy in enumerate(fractions):
            for fx in (fractions if j % 2 == 0 else fractions[::-1]):
                x, y = x0 + fx * (x1 - x0), y0 + fy * (y1 - y0)
                n_scout = max(1, int(round(scout_s / call_s)))
                for _ in range(n_scout):
                    self._measure(float(x), float(y), z_lo, call_s)
                scouted.append((self._drive[-1], float(x), float(y)))
                self._scouted.append((float(np.mean(self._cur[-n_scout:])), float(x), float(y)))
        low, high = min(scouted)[1:], max(scouted)[1:]
        i_steps = len(self._t) - 1
        ends = []
        for k in range(steps):
            x, y = low if k % 2 == 0 else high
            for _ in range(int(round(step_s / call_s))):
                self._measure(x, y, z_lo, call_s)
            ends.append(len(self._t) - 1 - i_steps)
        st = self._arrays(i_steps)
        st_sig = sigmas(st[1], st[4])
        gamma, gamma_se, shifts = calibrate_gamma(st[0], st[2], st[3], st[4], ends, sigma_phi=st_sig[0], sigma_f=st_sig[1],
                                                  gamma0=20.0, return_shifts=True)
        rel_se = gamma_se / gamma if gamma > 0.0 else float("inf")
        contrast = float(np.median(np.abs(np.diff(shifts))))
        self._damping_test = (rel_se, contrast)
        fallback = None
        if not (rel_se <= max_rel_se and contrast >= min_step_hz):
            reason = (f"lateral steps: relative error of the damping {rel_se:.3g} (limit {max_rel_se:g}), "
                      f"fitted step {contrast:.3g} Hz (limit {min_step_hz:g} Hz)")
            gamma, gamma_se, fallback = self._damping_fallback(
                reason, gamma, gamma_se, rel_se, contrast, low, z_start, z_lo, (up, down), call_s, sigmas, max_rel_se,
                fallback_steps, fallback_step_s, fallback_height)

        # 4. stage time constant, with the damping known
        sent = self._zc[i_legs + 1:i_legs + 1 + len(commands)]  # as sent, after any edge back-off
        dyn = calibrate_dynamics(legs[0], legs[2], legs[3], legs[4], z_start, sent, dwells, z_start,
                                 sigma_phi=leg_sig[0], sigma_f=leg_sig[1], gamma=gamma, fit_drift=True)
        tau = dyn.tau
        self.calibration = Calibration(gamma, math.pi * self.f0_hz / gamma if gamma > 0 else float("inf"), tau,
                                       phase_density, thermal_density, gamma_se, self.elapsed_s, dyn.drift_z, dyn.drift_z_se)
        if fallback is not None:
            object.__setattr__(self.calibration, "damping_fallback", fallback)
        stage = z_start
        for cmd, dw in zip(self._zc[1:], self._dwell[1:]):  # where the stage is now, from every command sent
            stage = cmd + (stage - cmd) * math.exp(-dw / tau)
        self._z_est = stage
        self._drift.add_prior(2, dyn.drift_z, dyn.drift_z_se)
        self._refresh_compensation()
        self.log.append(dict(move="calibrate", x=self._x, y=self._y, t0=0.0, t1=self.elapsed_s))
        return self.calibration

    def _damping_fallback(self, reason, gamma, gamma_se, rel_se, contrast, xy, z_start, z_lo, legs, call_s, sigmas, max_rel_se,
                          n_steps, step_s, height):
        """Part 3 of calibrate() failed its reliability test: Q from the ring-down value, else from height steps.

        The height steps are taken at `xy`, the scouted position with the most negative frequency shift: from
        the closest plane up by `height` and back, `n_steps` times (rounded up to an even number), then up, down,
        up and down over the full range, as one sequence. In it the legs fix the time constant and the curve, and
        after every step, once the stage has settled, the loop's remaining transient fixes the damping.
        Returns (gamma, gamma_se, DampingFallback)."""
        lateral_q = math.pi * self.f0_hz / gamma if gamma > 0.0 else float("inf")
        record = dict(reason=reason, lateral_q=lateral_q, lateral_rel_se=rel_se, step_contrast_hz=contrast)
        if self._ring_down_q is not None:
            return math.pi * self.f0_hz / self._ring_down_q, 0.0, DampingFallback(source="ring-down", reliable=True, **record)
        if n_steps <= 0:
            return gamma, gamma_se, DampingFallback(source="lateral steps", reliable=False, **record)
        t0 = self.elapsed_s
        h = min(float(height), z_start - z_lo)
        per_step = max(1, int(round(step_s / call_s)))
        commands = []
        for k in range(n_steps + n_steps % 2):
            commands += [z_lo + h if k % 2 == 0 else z_lo] * per_step
        up, down = legs
        commands += up + down + up + down
        dwells = [call_s] * len(commands)
        i0 = len(self._t) - 1
        stage = self._zc[-1]   # settled: the closest plane has been commanded for the whole of part 3
        for cmd, dw in zip(commands, dwells):
            self._measure(xy[0], xy[1], cmd, dw)
        seq = self._arrays(i0)
        sig = sigmas(seq[1], seq[4])
        fit = calibrate_dynamics(seq[0], seq[2], seq[3], seq[4], stage, self._zc[i0 + 1:], dwells, z_start,
                                 sigma_phi=sig[0], sigma_f=sig[1], gamma=None, fit_drift=True)
        height_se = HEIGHT_STEP_SE_SCALE * fit.gamma_se   # the fit's own error understates the scatter of Q (calibrate's docstring)
        height_rel = height_se / fit.gamma if fit.gamma > 0.0 else float("inf")
        record.update(height_q=math.pi * self.f0_hz / fit.gamma if fit.gamma > 0.0 else float("inf"), height_rel_se=height_rel,
                      height_step_hz=float(abs(fit.curve(z_lo)[0] - fit.curve(z_lo + h)[0])), time_s=self.elapsed_s - t0)
        if height_rel < rel_se:
            return fit.gamma, height_se, DampingFallback(source="height steps", reliable=height_rel <= max_rel_se, **record)
        return gamma, gamma_se, DampingFallback(source="lateral steps", reliable=False, **record)

    def _go_lateral(self, x, y):
        """A lateral jump, followed by the settling hold (counted in settle_s)."""
        self._check_xy(x, y)
        if math.hypot(x - self._x, y - self._y) < 1e-9:
            return
        self._x, self._y = float(x), float(y)
        settle = self.lateral_settle_s
        if settle > 0.0:
            self._stay(settle)
            self.settle_s += settle

    def _go_height(self, z, tolerance):
        """Command a height and wait until the stage is estimated to be within `tolerance` of it."""
        gap = abs(self._z_est - z)
        if gap > tolerance:
            self._stay(self.calibration.tau_z * math.log(gap / tolerance), z=z)

    def column(self, x, y, z_hi=10.0, duration=0.5, n=100, hold_s=0.02, direction=None, top_share=0.0, n_basis=24):
        """One descent ("down", from z_hi to the closest plane, then a hold) or ascent ("up", with a hold
        of `hold_s` at each end).

        direction=None picks whichever needs no repositioning. top_share is the fraction of the
        time spent in proportion to height, which is what the energy needs; the rest is spent
        evenly per logarithm of height, which is what the frequency shift near the surface needs
        (observer.glide_profile). n_basis is the number of functions the curve is built from:
        more follow the curve more closely and carry more noise. Returns a ColumnResult whose
        `fit` is the frequency shift against height over 0..z_hi with error bars.
        """
        self._require()
        z_lo, z_top = self.bounds["z"]
        if not z_lo < z_hi <= z_top:
            raise RuleViolation(f"z_hi must lie in ({z_lo}, {z_top}].")
        if direction is None:
            direction = "down" if self._z_est > 0.5 * z_hi else "up"
        t0 = self.elapsed_s
        self._go_lateral(x, y)
        self._go_height(z_hi if direction == "down" else z_lo, 0.05 if direction == "down" else 0.01)
        cal = self.calibration
        commands, dwells = glide_commands(z_hi, duration, n, cal.tau_z, direction=direction, hold_s=hold_s,
                                          max_call_s=self.max_call_s, top_hold_s=hold_s, top_share=top_share)
        z_start = self._z_est
        i0 = len(self._t) - 1  # the reading before the glide is the first sample of the fit
        for cmd, dw in zip(commands, dwells):
            self._measure(self._x, self._y, cmd, dw)
        t, dwell, drive, phase, amp, cur = self._arrays(i0)
        t_fine, z_fine, idx = stage_path(z_start, self._zt[i0 + 1:], dwells, cal.tau_z)  # targets as actually reached
        sig_phi, sig_f = self._sigmas(dwell, amp)
        fit = fit_curve(t, drive, phase, amp, cal.gamma, t_fine, z_fine, idx, z_hi, sigma_phi=sig_phi, sigma_f=sig_f, n_basis=n_basis)
        result = ColumnResult(self._x, self._y, z_hi, direction, fit, z_fine[idx], cur, t0, self.elapsed_s, len(commands))
        self.log.append(dict(move="column", x=self._x, y=self._y, z_hi=z_hi, direction=direction, t0=t0, t1=self.elapsed_s))
        return result

    def point(self, x, y, z, wait_s=0.1, read_s=0.03):
        """The conventional measurement: go to (x, y, z), wait, then take the PLL's frequency reading as it is.

        No model of the dynamics is used. The wait lets the stage and the loop settle; the reading
        that follows is averaged over read_s. Whatever lag is left after the wait stays in the
        value as a bias the error bar knows nothing about. This is the step-and-wait baseline;
        `column` and `scan_pass` are the methods that do without the wait.
        """
        self._require()
        z_lo, z_top = self.bounds["z"]
        if not z_lo <= z <= z_top:
            raise RuleViolation(f"z must lie in [{z_lo}, {z_top}].")
        t0, calls = self.elapsed_s, self.n_calls
        self._go_lateral(x, y)
        if wait_s > 0.0:
            self._measure(self._x, self._y, z, wait_s)   # nothing is read during the wait, so one call is enough
        self._measure(self._x, self._y, z, read_s)
        std = self.calibration.thermal_density / math.sqrt(2.0 * read_s)
        return PointResult(self._x, self._y, self._z_cmd, self._drive[-1], std, self._cur[-1], t0, self.elapsed_s, self.n_calls - calls)

    def scan_pass(self, z, points, pixel_dwell=0.03, chunk=200):
        """Visit `points` (n, 2) in the given order at constant height z, spending pixel_dwell on each.

        Neighbouring pixels visited slower than the scan speed limit count as continuous
        scanning; faster moves are jumps and get a settling hold. Returns a PassResult with the
        frequency shift of every pixel and its standard deviation.
        """
        self._require()
        pts = np.atleast_2d(np.asarray(points, dtype=float))
        z_lo, z_top = self.bounds["z"]
        if not z_lo <= z <= z_top:
            raise RuleViolation(f"z must lie in [{z_lo}, {z_top}].")
        t0 = self.elapsed_s
        calls_before = self.n_calls
        self._go_lateral(*pts[0])
        self._go_height(z, 0.002)
        calls = max(1, int(math.ceil(pixel_dwell / self.max_call_s - 1e-9)))
        dw = pixel_dwell / calls
        cal = self.calibration
        shift, std, current, current_se = (np.empty(len(pts)) for _ in range(4))
        reached = np.empty((len(pts), 3))
        for c0 in range(0, len(pts), chunk):
            block = pts[c0:c0 + chunk]
            i0 = len(self._t) - 1
            ends, is_pixel = [], []
            for p, (x, y) in enumerate(block):
                if c0 + p > 0:
                    px, py = pts[c0 + p - 1]
                    jump = math.hypot(x - px, y - py) / pixel_dwell > self.scan_speed_limit
                    self._check_xy(x, y)
                    self._x, self._y = float(x), float(y)
                    if jump and self.lateral_settle_s > 0.0:
                        self._stay(self.lateral_settle_s, z=z)
                        self.settle_s += self.lateral_settle_s
                        ends.append(len(self._t) - 1 - i0)  # the settling interval is fitted as its own segment
                        is_pixel.append(False)
                for _ in range(calls):
                    self._measure(self._x, self._y, z, dw)
                reached[c0 + p] = self._x, self._y, self._z_cmd
                ends.append(len(self._t) - 1 - i0)
                is_pixel.append(True)
            t, dwell, drive, phase, amp, cur = self._arrays(i0)
            sig_phi, sig_f = self._sigmas(dwell, amp)
            est, sd = fit_pixels(t, drive, phase, amp, cal.gamma, ends, sigma_phi=sig_phi, sigma_f=sig_f)
            keep = np.array(is_pixel)
            shift[c0:c0 + len(block)], std[c0:c0 + len(block)] = est[keep], sd[keep]
            edges = np.concatenate([[0], ends])
            means = np.array([cur[a + 1:b + 1].mean() for a, b in zip(edges[:-1], edges[1:])])
            current[c0:c0 + len(block)] = means[keep]
            if calls > 1:
                current_se[c0:c0 + len(block)] = np.array([cur[a + 1:b + 1].std(ddof=1) / math.sqrt(b - a)
                                                           for a, b in zip(edges[:-1], edges[1:])])[keep]
            else:
                current_se[c0:c0 + len(block)] = np.nan
        result = PassResult(float(z), reached[:, :2], shift, std, current, t0, self.elapsed_s, self.n_calls - calls_before,
                            reached[:, 2], current_se)
        self.log.append(dict(move="pass", z=float(z), n=len(pts), pixel_dwell=pixel_dwell, t0=t0, t1=self.elapsed_s))
        return result

    # --- drift ---------------------------------------------------------------------------
    @property
    def drift_velocity(self):
        """Current estimate of the drift velocity (x, y, z) in A/s, and its standard error."""
        return self._drift.velocity.copy(), self._drift.velocity_se.copy()

    def _refresh_compensation(self):
        """Correct commands only for drift that has been measured to be significant (more than three standard errors)."""
        v, se = self._drift.velocity, self._drift.velocity_se
        new = np.where(np.abs(v) > 3.0 * se, v, 0.0)
        if not np.allclose(new, self._comp_v, rtol=0.0, atol=1e-12):
            # the same stage position is now believed to be somewhere else in the sample frame
            self._z_est += (new[2] - self._comp_v[2]) * self.elapsed_s
            self._comp_v = new
            self._comp_history.append((self.elapsed_s, new.copy()))
            if self.calibration is not None and self._started:
                self._stay(3.0 * self.calibration.tau_z)  # let the stage settle on the corrected command

    def position_correction(self, time_s):
        """How far data recorded at `time_s` really were from where they were asked to be, by the present
        drift estimate: add it to their nominal sample-frame position. Zero if the estimate has not changed since."""
        used = next(v for t0, v in reversed(self._comp_history) if t0 <= time_s)
        return (self._drift.velocity - used) * time_s

    def _line_peak(self, z, fixed, along_x, pitch=0.5, pixel_dwell=0.026):
        """Scan one full line at height z and return the coordinate of its largest current."""
        lo, hi = self.bounds["x" if along_x else "y"]
        coords = np.arange(lo + pitch, hi - pitch + 1e-9, pitch)
        if (self._x if along_x else self._y) > 0.5 * (lo + hi):
            coords = coords[::-1]  # start from the nearer end
        points = [(c, fixed) if along_x else (fixed, c) for c in coords]
        res = self.scan_pass(z, points, pixel_dwell=pixel_dwell)
        return float(coords[int(np.argmax(res.current_na))])

    def set_drift_reference(self, x=None, y=None, size=11, pitch=0.25, z=0.3, dz=0.1, pixel_dwell=0.013, margin=2,
                            max_se=0.02):
        """Record the reference that later drift checks are registered against.

        A size x size patch of the current image at height z, and the same patch dz higher, which
        gives each pixel's vertical sensitivity. If no centre (x, y) is given, the instrument starts
        from the largest current it has seen at the closest plane and climbs to a peak of the
        current image with one line scan along x and one along y (about 1 s each).
        The pitch is fine because the current peak is sharp: at 0.5 A the registered shift came out
        up to 60% too large, at 0.25 A it is right to about 0.001 A. `margin` pixels at the rim are
        left out of the comparison, so shifts up to margin x pitch can be registered.
        The reference is usable if one later check is predicted to fix the position to better than
        `max_se` angstrom on every axis; otherwise drift checks are declined and the experiment
        simply runs uncorrected. Costs about 3 s for the two patches. Returns a DriftReference.
        """
        self._require()
        (x0, x1), (y0, y1) = self.bounds["x"], self.bounds["y"]
        half = 0.5 * (size - 1) * pitch
        if x is None or y is None:
            seen = self._scouted + ([self._best_current] if self._best_current is not None else [])
            _, x, y = max(seen)
            x = self._line_peak(z, y, along_x=True)
            y = self._line_peak(z, x, along_x=False)
        xc = min(max(float(x), x0 + half + 0.5), x1 - half - 0.5)
        yc = min(max(float(y), y0 + half + 0.5), y1 - half - 0.5)
        offsets = (np.arange(size) - 0.5 * (size - 1)) * pitch
        xs, ys = xc + offsets, yc + offsets
        order = [(j, i) for j in range(size) for i in (range(size) if j % 2 == 0 else range(size - 1, -1, -1))]
        points = [(xs[i], ys[j]) for j, i in order]
        self._patch = dict(xs=xs, ys=ys, order=order, points=np.array(points), z=z, dz=dz, margin=margin, max_se=max_se,
                           pixel_dwell=pixel_dwell, centre=(xc, yc))
        return self._take_reference()

    def _take_reference(self):
        patch = self._patch
        z, dz = patch["z"], patch["dz"]
        low, low_se, t_low, off_low = self._record_patch(z)
        high, _, _, _ = self._record_patch(z + dz)
        ref = PatchReference(patch["xs"], patch["ys"], low, high, dz, margin=patch["margin"])
        predicted = ref.predicted_se(float(np.nanmedian(low_se)))  # the noise is the same on every pixel at one height
        usable = bool(np.all(np.isfinite(predicted)) and np.max(predicted) <= patch["max_se"])
        # comp_ref: what the commands were already correcting for when the reference was recorded
        patch.update(reference=ref, usable=usable, t_ref=t_low, comp_ref=self._comp_v * t_low - off_low,
                     comp_v_ref=self._comp_v.copy(), noise_se=predicted / math.sqrt(2.0))
        self._drift.set_reference_error(patch["noise_se"])
        xc, yc = patch["centre"]
        summary = DriftReference(xc, yc, z, float(low.max()), predicted, usable, t_low)
        self.log.append(dict(move="drift reference", x=xc, y=yc, z=z, usable=usable, t0=t_low, t1=self.elapsed_s))
        return summary

    def _record_patch(self, z, shift=(0.0, 0.0, 0.0)):
        """One patch, displaced as a whole by `shift`: current image, its standard errors, mid time, and the
        mean offset of the positions reached from the patch's own (undisplaced) positions."""
        patch = self._patch
        (x0, x1), (y0, y1), (z0, z1) = self.bounds["x"], self.bounds["y"], self.bounds["z"]
        points = patch["points"] + np.asarray(shift[:2])
        points[:, 0], points[:, 1] = np.clip(points[:, 0], x0, x1), np.clip(points[:, 1], y0, y1)
        res = self.scan_pass(min(max(z + shift[2], z0), z1), points, pixel_dwell=patch["pixel_dwell"])
        patch["duration"] = res.t_end - res.t_start
        shape = (len(patch["ys"]), len(patch["xs"]))
        image, image_se = np.empty(shape), np.empty(shape)
        for (j, i), value, se in zip(patch["order"], res.current_na, res.current_se_na):
            image[j, i], image_se[j, i] = value, se
        offset = np.append(np.mean(res.points - patch["points"], axis=0), np.mean(res.heights) - z)
        return image, image_se, 0.5 * (res.t_start + res.t_end), offset

    def check_drift(self, max_se=0.05, smear_limit=0.004):
        """Record the reference patch again, register it, and update the drift estimate.

        Costs one patch (about 1.6 s with the defaults). The patch is placed where the present
        estimate says the reference pixels now are, so what the registration sees is only the
        error of that estimate: a null measurement, insensitive to the scale of the registration.
        A registration is not accepted, and the estimate is left alone, if the lateral shift
        exceeded what the patch can register (0.5 A with the defaults) or its standard error is
        above `max_se` angstrom. Check soon after setting the reference and then at growing
        intervals: the patch then stays in register however long the experiment runs.

        A reference recorded while the tip was drifting uncorrected is smeared, by about half the
        drift during one patch. That is carried in the error of the estimate; and if it exceeds
        `smear_limit` angstrom and the drift is now being corrected, the reference is recorded
        afresh (two more patches), with what was learned so far kept as a prior.
        Returns a DriftCheck.
        """
        self._require()
        if self._patch is None or "reference" not in self._patch:
            raise RuleViolation("Call set_drift_reference() first.")
        patch = self._patch
        if not patch["usable"]:
            return DriftCheck(False, self.elapsed_s, np.full(3, np.nan), np.full(3, np.inf), *self.drift_velocity)
        # Where the reference pixels really were, relative to the patch's own positions, by the drift that has been
        # measured to be significant (the same drift the commands are corrected for). A guess that is mostly noise is
        # not used: it would move the patch off the reference instead of onto it.
        aim = self._comp_v * patch["t_ref"] - patch["comp_ref"]
        image, _, t_now, offset = self._record_patch(patch["z"], shift=aim)
        reg = patch["reference"].register(image)
        # the registration's own error, and its scale error, which grows with the size of the shift it had to bridge
        se = np.sqrt(np.diag(reg.cov) + (REGISTRATION_SCALE_ERROR * np.max(np.abs(reg.shift))) ** 2)
        accepted = bool(not reg.clipped and np.all(np.isfinite(se)) and np.max(se) <= max_se)
        renewed = False
        if accepted:
            # displacement since the reference = what the registration sees + what the commands already corrected for
            total = reg.shift - offset + self._comp_v * t_now - patch["comp_ref"]
            elapsed = t_now - patch["t_ref"]
            self._drift.add(elapsed, total, se)
            smear = 0.5 * np.abs(self._drift.velocity - patch["comp_v_ref"]) * patch["duration"]
            self._drift.set_reference_error(np.hypot(patch["noise_se"], smear))
            self._refresh_compensation()
            smear_now = 0.5 * np.abs(self._drift.velocity - self._comp_v) * patch["duration"]
            if np.max(smear) > smear_limit and np.max(smear_now) < 0.5 * np.max(smear):
                self._drift.rebase(extra_se=smear / elapsed)
                self._take_reference()
                renewed = True
        check = DriftCheck(accepted, t_now, reg.shift, se, *self.drift_velocity, renewed)
        self.log.append(dict(move="drift check", accepted=accepted, t0=t_now, t1=self.elapsed_s, residual=reg.shift.tolist()))
        return check
