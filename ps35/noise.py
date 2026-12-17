"""Measurement noise for FM-AFM readouts: thermal, oscillator and detector noise.

Formulas from Giessibl, Rev. Sci. Instrum. 90, 011101 (2019), Eqs. 12/15, 18 and 21, for a
measurement of bandwidth B (A = amplitude, k = stiffness, n_q = deflection noise density):

    thermal      df = sqrt(kB T f0 B / (pi k A^2 Q))        white in frequency
    oscillator   df = f0 n_q sqrt(B) / (sqrt(2) A Q)        white in frequency
    detector     df = sqrt(2/3) n_q B^1.5 / A               rises with frequency

Where each source enters the readings (this is what `apply` does), from the loop equations

    dphi/dt = 2 pi (df_eq - df_drive) - g sin(phi) / r,      g = pi f0 / Q

- Detector noise is noise on the measured deflection, so it lands on the PHASE and AMPLITUDE
  readings. With c = n_q / A, a reading averaged over a dwell has sigma_phi = c / (r sqrt(dwell)):
  both sidebands fold into the demodulated phase (single-sided density 2 c^2) and a boxcar
  average of length `dwell` has noise bandwidth 1 / (2 dwell).
- The frequency readout is the number the PLL itself applies to the drive, so it carries NO
  detector noise. Solving the loop equation for df_eq with a noisy phase gives an error of
  (d eps/dt + g eps) / (2 pi): the first part is the detector term above, and the second,
  (f0 / 2Q) eps, is exactly the oscillator term. Oscillator noise therefore appears by itself
  and must not be added again.
- Thermal noise is a random force on the sensor. It adds white noise to dphi/dt, i.e. white
  frequency noise. The simulator's dynamics are noise-free, so it is added to the frequency
  readout, where it has the same effect on any estimate of df_eq.

Defaults are the working assumption of the plan (section 9, assumption 1): 5 K, 22 fm/sqrt(Hz)
(the "standard" 4 K value in the review; reported range 16-62), and Q = 10,000 from the
organizers' papers. Pass the simulator's own Q when its dynamics use a different one.
`from_file` reads the sensor constants from a TipVoxel-format file (with pes.py: the frequency
and amplitude attributes are named if missing); the stiffness, which that format does not
require, may be passed in instead (stiffness_n_per_m).
"""
import math
from dataclasses import dataclass

import numpy as np

KB = 1.380649e-23  # J/K


@dataclass(frozen=True)
class NoiseModel:
    f0_hz: float
    stiffness_n_per_m: float
    amplitude_m: float
    quality_factor: float = 10_000.0
    temperature_k: float = 5.0
    deflection_noise_m_per_rthz: float = 22e-15

    @classmethod
    def from_file(cls, h5_path, stiffness_n_per_m=None, **overrides):
        """Sensor constants from a TipVoxel-format file; noise parameters from the defaults or `overrides`.

        The stiffness is the file's 'spring_constant' unless given; one of the two is required (pes.file_stiffness).
        """
        import h5py
        try:
            from pes import file_attribute, file_stiffness
        except ImportError:   # noise.py imported by file path, without its folder on sys.path
            import sys
            from pathlib import Path
            sys.path.insert(0, str(Path(__file__).resolve().parent))
            from pes import file_attribute, file_stiffness
        with h5py.File(h5_path, "r") as h:
            return cls(file_attribute(h.attrs, "resonance_frequency", h5_path), file_stiffness(h.attrs, stiffness_n_per_m, h5_path),
                       file_attribute(h.attrs, "oscillation_amplitude", h5_path) * 1e-12, **overrides)

    # --- spectral densities -------------------------------------------------------------
    @property
    def phase_density(self):
        """c = n_q / A in rad/sqrt(Hz); the single-sided phase-noise density is 2 c^2."""
        return self.deflection_noise_m_per_rthz / self.amplitude_m

    @property
    def thermal_density(self):
        """Thermal frequency noise in Hz/sqrt(Hz)."""
        return math.sqrt(KB * self.temperature_k * self.f0_hz
                         / (math.pi * self.stiffness_n_per_m * self.amplitude_m ** 2 * self.quality_factor))

    @property
    def oscillator_density(self):
        """Oscillator frequency noise in Hz/sqrt(Hz). Reported for checks; `apply` does not add it (see module text)."""
        return self.f0_hz * self.deflection_noise_m_per_rthz / (math.sqrt(2) * self.amplitude_m * self.quality_factor)

    @property
    def white_density(self):
        """Thermal and oscillator noise together, in Hz/sqrt(Hz)."""
        return math.hypot(self.thermal_density, self.oscillator_density)

    @property
    def corner_frequency(self):
        """Modulation frequency (Hz) above which detector noise exceeds the white part."""
        return self.white_density / (math.sqrt(2) * self.phase_density)

    # --- noise of a frequency measurement of bandwidth B ----------------------------------
    def detector_noise(self, bandwidth_hz):
        return math.sqrt(2.0 / 3.0) * self.phase_density * bandwidth_hz ** 1.5

    def total_noise(self, bandwidth_hz):
        """Standard deviation (Hz) of the frequency shift measured with bandwidth B."""
        return math.sqrt(self.white_density ** 2 * bandwidth_hz + self.detector_noise(bandwidth_hz) ** 2)

    def bandwidth_for(self, sigma_hz):
        """Bandwidth (Hz) at which the total noise equals `sigma_hz`."""
        roots = np.roots([(2.0 / 3.0) * self.phase_density ** 2, 0.0, self.white_density ** 2, -sigma_hz ** 2])
        return float(roots[np.isreal(roots) & (roots.real > 0)].real[0])

    # --- noise of one reading averaged over a dwell --------------------------------------
    def phase_sigma(self, dwell_s, amplitude_rel=1.0):
        """Phase-reading noise (rad). `amplitude_rel` is the amplitude over the reference amplitude."""
        return self.phase_density / (np.asarray(amplitude_rel, dtype=float) * np.sqrt(np.asarray(dwell_s, dtype=float)))

    def amplitude_sigma(self, dwell_s):
        """Noise of the amplitude reading, in units of the reference amplitude."""
        return self.phase_density / np.sqrt(np.asarray(dwell_s, dtype=float))

    def frequency_sigma(self, dwell_s):
        """Thermal noise (Hz) on the frequency reading: white density over a boxcar of length `dwell`."""
        return self.thermal_density / np.sqrt(2.0 * np.asarray(dwell_s, dtype=float))

    def apply(self, dwell_s, drive_hz, phase_rad, amplitude_rel, rng):
        """Add noise to arrays of readings. `dwell_s[k]` is the dwell that produced reading k.

        Returns (drive, phase, amplitude_rel, sigma_phase, sigma_frequency). The two sigma
        arrays are what a weighted fit needs (observer.fit_curve / fit_pixels).
        """
        dwell_s = np.asarray(dwell_s, dtype=float)
        amplitude_rel = np.asarray(amplitude_rel, dtype=float)
        sig_phi = self.phase_sigma(dwell_s, amplitude_rel)
        sig_f = self.frequency_sigma(dwell_s)
        n = len(dwell_s)
        phase = np.asarray(phase_rad, dtype=float) + sig_phi * rng.standard_normal(n)
        amp = np.maximum(amplitude_rel + self.amplitude_sigma(dwell_s) * rng.standard_normal(n), 1e-6)
        drive = np.asarray(drive_hz, dtype=float) + sig_f * rng.standard_normal(n)
        return drive, phase, amp, sig_phi, sig_f
