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

World side and algorithm side are kept apart in the code: attributes starting with `_world`
hold the simulator and the true noise model and are used only to produce readings.
"""
import math
import os
import sys
from dataclasses import dataclass

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fast_reader import DATA_PATH, FastSimulator  # noqa: E402
from noise import NoiseModel  # noqa: E402
from observer import calibrate_dynamics, fit_curve, fit_pixels, glide_commands, stage_path  # noqa: E402

PIXEL_TIME_S = 6.9e-3  # averaging time assumed for the file's current-noise profile (512 x 512 image in 30 min)


class RuleViolation(RuntimeError):
    """An algorithm asked for something the rules do not allow."""


@dataclass(frozen=True)
class Calibration:
    gamma: float            # pi f0 / Q, 1/s
    quality_factor: float
    tau_z: float            # stage time constant, s
    phase_density: float    # detector noise as phase noise, rad/sqrt(Hz)
    thermal_density: float  # thermal frequency noise, Hz/sqrt(Hz)
    gamma_se: float
    time_s: float           # acquisition time the calibration cost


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


@dataclass(frozen=True)
class PassResult:
    z: float
    points: np.ndarray      # (n, 2) lateral positions
    shift_hz: np.ndarray    # frequency shift per pixel
    std_hz: np.ndarray
    current_na: np.ndarray  # mean current per pixel
    t_start: float
    t_end: float
    n_calls: int


class Instrument:
    def __init__(self, data_path=None, *, seed=0, noise=True, temperature_k=5.0, deflection_noise_m_per_rthz=22e-15,
                 lateral_settle_s="auto", scan_speed_limit_a_per_s=20.0, max_call_s=2.5e-3, **simulator_settings):
        """`simulator_settings` go to TipVoxel's Simulator (quality_factor, z_settling_tau_s, PLL gains, drift).

        lateral_settle_s: hold after each lateral jump. "auto" is three stage time constants as
        calibrated (45 ms before calibration); 0 gives the simulator's own rule of free jumps.
        scan_speed_limit_a_per_s: within a pass, neighbouring pixels visited slower than this
        count as continuous scanning and need no settling hold.
        """
        import h5py
        path = DATA_PATH if data_path is None else data_path
        self._world_sim = FastSimulator(path, **simulator_settings)
        settings = self._world_sim.get_settings()
        self._world_noise = (NoiseModel.from_file(path, quality_factor=settings.quality_factor, temperature_k=temperature_k,
                                                  deflection_noise_m_per_rthz=deflection_noise_m_per_rthz) if noise else None)
        with h5py.File(path, "r") as h:
            self._world_current_noise = (h["Noise/Current/zMeasured"][...], h["Noise/Current/sigmaMeasured"][...])
            self.stiffness_n_per_m = float(h.attrs["spring_constant"])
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
    def _record(self, result, dwell):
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

    def _measure(self, x, y, z, dwell):
        self._record(self._world_sim.measure(x, y, z, dwell), dwell)
        self._x, self._y, self._z_cmd = x, y, z
        if self.calibration is not None:
            self._z_est = z + (self._z_est - z) * math.exp(-dwell / self.calibration.tau_z)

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
        self._record(self._world_sim.reset(x, y, z), self.max_call_s)
        self.log.append(dict(move="start", x=x, y=y, z=z, t0=0.0, t1=0.0))

    def hold(self, duration):
        """Stay at the current position and read. Returns (time, drive, phase, amplitude, current) arrays."""
        self._require(calibrated=False)
        i0 = len(self._t)
        self._stay(duration)
        t, _, drive, phase, amp, cur = self._arrays(i0)
        return t, drive, phase, amp, cur

    def calibrate(self, static_s=0.3, leg_s=0.2, legs=4, call_s=1e-3):
        """Estimate noise levels, the sensor's damping and the stage time constant from readings alone.

        Must be the first thing after start(), while the stage is still exactly where it was
        approached. First a static record gives the two noise densities. Then the height is
        commanded to the bottom and back to the start `legs` times; the disagreement between
        down and up legs fixes the damping and the stage time constant (observer.calibrate_dynamics).
        """
        self._require(calibrated=False)
        if self.calibration is not None or self.n_calls:
            raise RuleViolation("calibrate() must come directly after start().")
        z_start = self._z_cmd
        n_static = int(round(static_s / call_s))
        for _ in range(n_static):
            self._measure(self._x, self._y, z_start, call_s)
        _, _, drive, phase, _, _ = self._arrays(1)
        if self._world_noise is not None:
            phase_density = float(np.std(phase)) * math.sqrt(call_s)
            thermal_density = float(np.std(drive)) * math.sqrt(2.0 * call_s)
        else:
            phase_density = thermal_density = 0.0

        i0 = len(self._t) - 1
        n_leg = int(round(leg_s / call_s))
        commands = []
        for leg in range(legs):
            commands += [self.bounds["z"][0] if leg % 2 == 0 else z_start] * n_leg
        dwells = [call_s] * len(commands)
        for cmd, dw in zip(commands, dwells):
            self._measure(self._x, self._y, cmd, dw)
        t, dwell, drive, phase, amp, _ = self._arrays(i0)
        if phase_density > 0.0:
            sig_phi, sig_f = phase_density / (np.maximum(amp, 0.05) * np.sqrt(dwell)), thermal_density / np.sqrt(2.0 * dwell)
        else:
            sig_phi = sig_f = None
        gamma, tau, gamma_se = calibrate_dynamics(t, drive, phase, amp, z_start, commands, dwells, z_start,
                                                  sigma_phi=sig_phi, sigma_f=sig_f)
        self.calibration = Calibration(gamma, math.pi * self.f0_hz / gamma if gamma > 0 else float("inf"), tau,
                                       phase_density, thermal_density, gamma_se, self.elapsed_s)
        self._z_est = float(stage_path(z_start, commands, dwells, tau, substeps=4)[1][-1])
        self.log.append(dict(move="calibrate", x=self._x, y=self._y, t0=0.0, t1=self.elapsed_s))
        return self.calibration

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

    def column(self, x, y, z_hi=10.0, duration=0.5, n=100, hold_s=0.02, direction=None):
        """One descent ("down", from z_hi to the closest plane, then a hold) or ascent ("up", hold first).

        direction=None picks whichever needs no repositioning. Returns a ColumnResult whose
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
                                          max_call_s=self.max_call_s)
        z_start = self._z_est
        i0 = len(self._t) - 1  # the reading before the glide is the first sample of the fit
        for cmd, dw in zip(commands, dwells):
            self._measure(self._x, self._y, cmd, dw)
        t, dwell, drive, phase, amp, cur = self._arrays(i0)
        t_fine, z_fine, idx = stage_path(z_start, commands, dwells, cal.tau_z)
        sig_phi, sig_f = self._sigmas(dwell, amp)
        fit = fit_curve(t, drive, phase, amp, cal.gamma, t_fine, z_fine, idx, z_hi, sigma_phi=sig_phi, sigma_f=sig_f)
        result = ColumnResult(self._x, self._y, z_hi, direction, fit, z_fine[idx], cur, t0, self.elapsed_s, len(commands))
        self.log.append(dict(move="column", x=self._x, y=self._y, z_hi=z_hi, direction=direction, t0=t0, t1=self.elapsed_s))
        return result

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
        self._go_height(z, 0.005)
        calls = max(1, int(math.ceil(pixel_dwell / self.max_call_s - 1e-9)))
        dw = pixel_dwell / calls
        cal = self.calibration
        shift, std, current = np.empty(len(pts)), np.empty(len(pts)), np.empty(len(pts))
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
        result = PassResult(float(z), pts, shift, std, current, t0, self.elapsed_s, self.n_calls - calls_before)
        self.log.append(dict(move="pass", z=float(z), n=len(pts), pixel_dwell=pixel_dwell, t0=t0, t1=self.elapsed_s))
        return result
