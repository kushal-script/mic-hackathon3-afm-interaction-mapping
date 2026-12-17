# PS 3.5 plan: fast, decomposed potential-energy mapping with TipVoxel

Written 15 Dec 2026, before launch; revised the same day after two outside reviews, a noise test, a run of the probe on the simulator, and a check of the organizers' own papers. Updated through 17 Dec as pieces 1-10, the robustness sweep, the substrate fix and the options for other systems were built (last on 17 Dec, 17:12 IST). Hacking opens 15 Dec at 8:30 PM IST and submissions close 18 Dec at 10:29 AM IST, which gives 62 hours.

## 1. What we are building

One function that drives the TipVoxel simulator and returns the tip-sample potential energy surface (PES) of cobalt phthalocyanine (CoPc) on Au(111):

- in the least simulated acquisition time,
- with an error bar on every value,
- split into three parts: the substrate background, the interaction of the tip body with the molecule, and the interaction of the tip apex with the molecule. The last one is the chemistry the organizers care about.

*As built (section 7, "What piece 9 showed"):* the data cannot fix the split between apex and tip body. The apex is reported under five labelled hypotheses at the force minimum, with the errors kept apart and no validated error bar. The spread of the four apex hypotheses, a median of 46 meV per pixel, is set by how apex and tip body are defined, not by the measurement.

The submission is a code repository with a runnable notebook, a 1-2 page summary and a video of about 2 minutes. There is no official score for this problem, so we also publish the benchmark we measure ourselves against (section 6).

## 2. What the simulator actually does

Checked by reading the TipVoxel v1.1.0 source and documentation.

| Fact | Consequence for us |
|---|---|
| `measure(x, y, z, dwell_s)` returns four numbers at the end of the dwell: tunneling current, the frequency-shift readout of the phase-locked loop (PLL), oscillation amplitude and phase error. | These four numbers are all the algorithm may use. |
| Acquisition time is the sum of the dwell times. Moving costs nothing by itself. | Time is spent only on waiting and averaging. |
| Lateral moves are instantaneous. Height follows the command with a 15 ms time constant. | Path length, path smoothness, piezo hysteresis and creep do not exist in this simulator. A 30 Å descent takes 130 ms and a 1 Å descent 79 ms, so shortening a descent saves little. |
| The cantilever and the PLL are simulated (quality factor 3000, amplitude time constant 33.5 ms). The oscillator and PLL state carries over from one call to the next, including across lateral jumps. | The readout lags the true frequency shift after every change. Measured: after a 2 Å height step it needs 100 ms to come within 0.03 Hz. |
| With its default gains the simulated PLL has a bandwidth of about 9 Hz (−3 dB), from linearising its equations. | Read at face value it cannot follow a fast descent. It is also a natural lower stress case for the noise model. |
| `reset(x, y, z)` costs no time and returns the true equilibrium reading at that position. | A second loophole. We call it once per run and say so. |
| Dynamic measurements carry no noise. The noise profiles in the data file apply only to the separate static point query. | "Statistical confidence" means nothing until we add a noise model (section 5, part A). |
| Positions are confined to the stored volume and there is no tip-crash model. | Safe-exploration machinery is unnecessary. |
| Any file in the TipVoxel HDF5 format is accepted. | We can build a synthetic volume whose three parts are known and run the identical pipeline on it. |
| No force or potential map is provided, and the bundled raster example is labelled "not an official hackathon scoring baseline". | We define our own reference and metric. |

## 3. What the data look like

Measured with `ps35/audit_dataset.py` on the verified Zenodo file (checksum matches).

**Instrument.** Stiffness 2080 N/m, resonance 28,520 Hz, amplitude 40 pm, bias 1 mV. All are stored in the file, so energies are absolute. The file does not state the tip termination.

**Frequency shift.** The whole volume spans only −7.2 to +1.9 Hz, and the noise is 0.034-0.048 Hz per point at every height.

**Where the molecule's signal is.** Molecule-minus-bare-gold contrast by height above the closest plane:

| Height | Contrast | Compared with noise |
|---|---|---|
| 0-1 Å | up to +6.8 and −2.5 Hz | 60-170 times |
| 3 Å | 0.25-0.55 Hz | 7-15 times |
| 5 Å | 0.05-0.12 Hz | 1.5-3 times |
| 7.5 Å and above | 0.03 Hz or less | below noise |

**Current.** It peaks at 98 pA at the molecule centre (x = 9.9, y = 10.0 Å) on the closest plane and is exactly zero from 3 Å upward. At 2 Å only 6% of pixels exceed three times the noise. It is useful for locating the molecule and nothing else above 2 Å.

**Frame.** The molecule fills most of the 20 Å frame. Only the four corners are bare gold, and they sit about 6 Å from the molecule's edge.

**Energies** (Sader-Jarvis conversion):

- Molecule-minus-substrate potential: −87 meV at the molecule centre, where the minimum is not yet reached at the closest plane, and −21 meV at 0.35 Å over the repulsive lobes. The exact conversion gives −95 meV at the same place: Sader-Jarvis is 6% shallow here, and the audit integrated to 30 Å where the reference stops at 10 Å (piece 4, `ps35/check_reference.py`).
- This molecule-specific part barely depends on how far up we integrate: −52.1 meV to 30 Å against −54.4 meV to 10 Å at one test site.
- The substrate background is ten times larger: −847 meV integrating to 30 Å. What lies above 30 Å could add anything from −15 to −313 meV, depending on whether the tail is taken as an exponential, a power law, or a power law with a baseline offset (the last fits best).
- Noise of 0.04 Hz per sample becomes 3.5 meV in the potential when integrating to 30 Å, but only 0.5-0.7 meV when integrating to 7.5-10 Å.

**How sparsely we can sample** (reconstructing the full clean data from a subset):

- Laterally, 0.5 Å spacing reproduces the closest plane to 0.045 Hz, which is the noise level. From 1 Å up, 1 Å spacing is enough; from 2 Å up, 2 Å spacing is enough.
- Vertically, 50 samples clustered toward the surface reproduce a column to within 0.02 Hz. Uniform spacing needs about 200.

**How it was recorded.** The experiment took 38 constant-height images, not 3001. The file lists 38 measured heights, and the height curves have kinks at exactly those heights (about 1000 times the typical level), so the 3001-point axis is interpolated between them. The spacing is 0.1 Å below 1 Å, 0.2 Å up to 2 Å, 0.25-0.5 Å up to 7.5 Å, and only eight planes above that. The top plane is exactly −0.0100 Hz everywhere, a value set in processing and not a measurement.

**What this means.**

1. The chemistry sits in the bottom 3 Å, and fine lateral sampling is needed only in the bottom 1 Å.
2. The only window in which the tip-body term can be seen without the apex term is roughly 3-7 Å, where it is 1-10 times the noise. It is laterally smooth there, so we pool neighbouring positions. *Corrected by the apex-tail test (section 7):* this window is where the tip-body term is largest relative to the apex, but it is not free of the apex, since a CO's own dispersion tail reaches into it. On the real data the window is dominated by an on-axis r⁻⁶ source that the data cannot assign to apex or tip body.
3. The corners are probably not free of the tip-body term. We planned to fit the substrate and tip-body terms together and not subtract a corner curve. *As built:* the reference, the lateral model (since 16 Dec, the plain mean of the 36 extra corner columns) and piece 9 all subtract a corner curve, so whatever tip-body pull the corners feel goes out with the substrate.
4. The absolute total potential is uncertain by a few hundred meV until the organizers say how the tail was treated. Our headline accuracy numbers are for the molecule-specific parts.
5. The molecule-specific parts are converted using data up to about 10 Å only. Going higher adds noise and no signal.
6. Structure between the 38 measured planes is interpolation. Our curve basis and the reference PES should not be finer than those planes, and nothing is gained by resolving the kinks.
7. The experimenters' own spacing matches the height tiers in part B, which they chose knowing the system. Our algorithm still has to find its tiers from its own survey, because it will not have the full volume.

## 4. Sources and what to trust

**The research blueprint (PDF).** Written without access to the simulator.

- Keep: the four-force picture, which I confirmed in the organizers' AVS 2026 abstract (it calls the tip-body-molecule force "the main enemy"); fitting a potential forward to the frequency shift; aiming the acquisition at the apex term; validating on a synthetic volume.
- Drop: piezo hysteresis, creep and path planning; safe Bayesian optimisation; the H100 GPU and neural ensembles; the censored current likelihood and conformal prediction unless time is left.
- Do not use its numbers (495-886 meV Sader-Jarvis error, 0.87 meV, 67.7 times, 100% coverage). They come from a self-made test at 1.0 Å amplitude with the source listed as "unknown_url".

**The two outside reviews (15 Dec).** Both were written without the simulator's equations or the data file, so I checked each point by derivation or on the real data before using it.

- Adopted after checking: never differentiate noisy phase; the detector-noise formula needed a factor of √2 (my first test was that much too optimistic); hold at the bottom of every descent; alternate descents and ascents; keep each simulator call short; an O(N) solver for the noise weighting; error bars from the fit; a closed-form sphere-atom law for the tip-body term; the Sader-Jarvis shortfall is intrinsic; two extra questions for the organizers.
- Do not use their tables. They come from the reviewers' own oscillator models and synthetic curves. Section 5 has the numbers from our scripts on the real data.
- Not adopted: a "20 times" saving from height tiers, which assumes time is proportional to distance descended; by my count the saving is about four times. Also the claim that the substrate tail fit proves a baseline offset in the data: it is the best of three fits, which makes it a question for the organizers, not a finding.

**The organizers' own papers** (read in full, with their supporting information; quotes are theirs).

*How they measure* (Wang et al., ACS Nano 18, 4495 (2024), CoPc on Ag(111); follow-up in J. Phys. Chem. Lett. 2025):

- A CO-terminated tip, at 5 K, with GXSM and a "RedPitaya−PAC-PLL controller". Their abstract on CoPc on Au(111), our system, also describes "a tip functionalized by attaching a CO molecule to its apex".
- Their sensor there: 30,210 Hz, about 1800 N/m, "a quality factor of ∼10,000 when being far away from the surface", amplitude about 60 pm. Ours is a different sensor (28,520 Hz, 2080 N/m, 40 pm).
- Constant-height images, closest plane first, with the closest approach set where "the tunneling current saturated". "A typical scan time for one image with a 512 × 512 pixels resolution was 30 min", and the 14-plane set "took 8 h". Lateral drift was "≈30 pm/hour".

*How they process:*

- Each image is smoothed with "a 5 × 5 averaging kernel".
- Per pixel, the height curve is interpolated, continued upward with a power law Δf = a·z^b, converted to energy with the Sader-Jarvis integral out to 20 Å, and differentiated for force.
- The substrate is removed on the force, using "25 substrate force curves acquired away from the molecule at each corner".
- The tip body is handled inside a per-pixel Lennard-Jones fit in height. The attractive exponent is lowered below 6 because "the metal atoms 'further back' in the tip ... contribute to some degree to the more longer-range attractive forces", with a fixed offset of 3.2-3.65 Å.
- "Experimental data is only reliable up to the point where" the force "is at its minimum"; closer in, the CO tilts.

*What they find for CoPc on silver:* the interaction "maximizes at less than 160 meV", is weakest "at the aromatic hydrogens", and "the strongest interaction is not directly over the Co atom but rather in pockets surrounding it". Equilibrium distances are "all within the first one angstrom".

*What is not public:* the newer correction that removes the tip-body force as a separate term. Their 2025 paper applies none and calls it "future work"; the 2026 abstracts give no formula; Zenodo record 10.5281/zenodo.18805712 holds before-and-after curves but its files are restricted; two searches found no paper or thesis text.

*What their theory partners say* (Ellner, Pou and Pérez, ACS Nano 13, 786 (2019)): the metal part of the tip "is separated >3 Å from the imaged molecule and does not contribute" to the short-range contrast, its van der Waals part "provides negligible atomic contrast", and its electric field "can be well described by a positive electric dipole at the tip apex". Their simulation code contains no metal-body term.

**What we take from this.**

1. **Their 2024 pipeline is our accuracy baseline.** We reproduce it on the full clean volume and compare our molecule-specific energy against it. It is the method the judges published. It cannot test our split, because it describes the whole molecule-specific interaction (section 7, apex-tail test point 5).
2. **Our tip-body model rests on their own premise:** a smooth contribution from metal more than 3 Å back, with no atomic contrast. Our sphere-atom term treats it as a separate, laterally extended term where theirs folds it into one exponent per pixel. The apex dipole is not in our model; it is a stated limitation and a possible extra smooth term. The apex-tail test found that the real 3-7.5 Å signal is not a sphere (section 7).
3. **Score the apex term only down to the force minimum,** as they do.
4. **Use their numbers in the robustness runs:** Q of 10,000 and drift of 30 pm per hour.
5. **The real experiment is the true dense baseline.** At their stated 30 minutes per image, 38 planes is about 19 hours. This is inferred; the image time for our dataset is not stated.

## 5. Approach

Acquisition time is settling overhead plus averaging time. Part A removes the overhead, part B spends the averaging time where it matters, and part C turns frequency shift into a decomposed PES.

### Part A: measure without waiting

The simulator documents its oscillator equation. With φ the phase error, r the amplitude divided by the reference amplitude and γ = π·f0/Q, its imaginary part gives the true frequency shift from quantities every call returns:

    (1)   true shift = PLL readout + (dφ/dt + γ·sin φ / r) / 2π

Integrating once in time removes the derivative:

    (2)   φ(t) + ∫ [2π·PLL readout + γ·sin φ / r] dt = 2π ∫ true shift dt + constant

Equation (2) is linear in the unknown frequency-shift curve, so a smooth curve is fitted to a whole descent by linear least squares. Both are implemented in `ps35/observer.py`.

**The noise model** (`ps35/noise.py`, checked by `ps35/check_noise.py`). Where each source enters follows from the loop equations:

- Detector noise is noise on the measured deflection, so it sits on the phase and amplitude readings.
- The frequency readout is the number the PLL itself applies, so it carries no detector noise. Solving the loop equation with a noisy phase then gives two error terms: the detector term, and a second one equal to the published oscillator-noise formula. Oscillator noise therefore appears without being added.
- Thermal noise is a random force on the sensor and acts as white noise on the frequency.

Simulated readings reproduce all three published formulas to within 2% at bandwidths from 5 to 50 Hz, for each source alone and together. The fit is weighted by the exact noise covariance, in a form that costs time proportional to the number of readings.

**Tested** with `ps35/noise_study.py`: my own integration of the documented equations on real columns from the file, 10 Å descent, 100 samples. Errors are RMS in Hz. Q sets both the dynamics and the noise in each case.

| Descent time | PLL readout at face value, Q 10,000 | Equation (1), no noise | Equation (1), with noise | Equation (2): standard (Q 10,000, 22 fm/√Hz) | simulator's Q (3,000) | noisy sensor (62 fm/√Hz) | quiet reading (5.5 fm/√Hz) |
|---|---|---|---|---|---|---|---|
| 0.13 s | 1.24 | 0.001 | 2.60 | 0.116 | 0.115 | 0.216 | 0.041 |
| 0.25 s | 0.71 | 0.002 | 1.03 | 0.051 | 0.066 | 0.117 | 0.024 |
| 0.5 s | 0.27 | 0.002 | 0.35 | 0.029 | 0.041 | 0.055 | 0.018 |
| 1.0 s | 0.09 | 0.004 | 0.12 | 0.017 | 0.023 | 0.029 | 0.012 |
| 2.0 s | 0.02 | 0.007 | 0.05 | 0.010 | 0.017 | 0.014 | 0.010 |

What the table says:

- Equation (1) is exact without noise and useless with it.
- Equation (2) reaches the file's 0.04 Hz in about 0.35 s in the standard case, 0.5 s with the simulator's Q, 0.7 s with the noisiest reported sensor, and 0.13 s (the fastest possible descent) in the quiet case. The repulsive-lobe column gives the same numbers as the centre.
- Read at face value, the PLL lags. The lag falls below 0.04 Hz only after about 1.5 s at Q = 10,000 and about 4 s at Q = 3,000, because in this simulator the lag is proportional to 1/Q.
- So the gain from part A is about 4 times in the standard case, about 8 times with the simulator's default Q, about 2 times for the noisiest sensor and about 12 times for the quiet one. These ignore the noise of the face-value readout itself, so they are lower bounds. *Measured 16 Dec (section 7, robustness sweep point 3):* against a well-tuned step and wait, not a face-value PLL, the benchmark gives 3.2 / 2.8 / 2.0 / 3.9 times in frequency shift at Q 10,000 / Q 3,000 / noisy / quiet sensor.
- The fit's 95% error bars contain the true value 91-97% of the time.

**Which noise level is realistic.** No paper by this group, and nothing in the GXSM controller source we could read, states the detection bandwidth, the pixel time, or the frequency-shift noise. Two readings of the file's 0.04 Hz both fit the published numbers:

- *It is the raw noise of one pixel.* With the sensor noise reported at 4 K (16-62 fm/√Hz) and Q near 10,000, 0.04 Hz corresponds to a bandwidth of 10-24 Hz. This is the standard case above.
- *It was measured after the 5 × 5 pixel smoothing their 2024 paper describes.* The raw noise would then be up to 0.20 Hz at 29-72 Hz, which is the quiet case above.

Until the organizers answer we use the first reading, set out as assumption 1 in section 9.

Three rules that came out of the same test (standard case):

- **Hold at the bottom.** A descent never quite reaches the closest plane, and the fit is weakest at its end. For a 0.5 s descent the error at the closest plane is 0.07-0.09 Hz with no hold, 0.03-0.04 Hz with a 20 ms hold and about 0.02 Hz with a 50 ms hold. A 0.25 s descent with a 50 ms hold also reaches 0.025 Hz there.
- **Alternate down and up.** After the hold, jump sideways and measure while rising. An ascent that starts with a 20 ms hold is as accurate as a descent (about 0.02 Hz at the closest plane) and removes the 100 ms it would take to retract.
- **Keep each call to 2.5 ms or less.** On a constant-height pass, one 10 ms call per pixel biases the result by 0.03 Hz with no noise at all. Splitting the same dwell into short calls costs no simulated time and cuts the bias below 0.002 Hz. With noise, a pixel reaches 0.19 Hz in 10 ms, 0.07 Hz in 20 ms and 0.03 Hz in 40 ms, before any lateral smoothing.

**Confirmed on TipVoxel itself** with `ps35/dynamics_probe.py` (15 Dec; the noise part re-run under the model above):

- Without noise, equation (1) is within 0.001 Hz of the simulator's true value at 1 ms dwell, for a height step, a full 30 Å descent in 131 ms, and a lateral jump.
- With noise at the simulator's Q of 3,000 and 22 fm/√Hz, a 0.5 s column with a 20 ms bottom hold is within 0.036-0.040 Hz overall and 0.03-0.05 Hz at the closest plane, going down or up, at the molecule centre and over a repulsive lobe. At 0.25 s it is 0.063-0.070 Hz overall.
- With the noisiest reported sensor (62 fm/√Hz) the same 0.5 s column is at 0.063-0.067 Hz, so it needs to be slower there.
- These agree with the table above for the same Q, so the simulator behaves as its documentation says. Both gate 1 targets are met: 0.05 Hz in 0.5 s, and 0.1 Hz at the closest plane.

**Calibrate, do not peek.** The instrument layer (`ps35/instrument.py`) learns the dynamics from readings alone, in about 3.5 s:

- *Noise levels* from a static record at the start.
- *Stage time constant* from height legs run down and up over the same heights. A wrong time constant makes the two directions disagree about the curve. One direction alone cannot do it, because any lag can be absorbed into the unknown curve.
- *Damping (Q)* from stepping sideways between the two positions with the most different frequency shift, at a settled height. Each step leaves a phase transient whose size is proportional to the damping. This uses the simulator's instantaneous lateral moves as step excitations; a real instrument would use a ring-down, which the simulator does not offer. *As built (17 Dec):* this Q is used only if its relative error is at most 0.1 and the fitted step at least 0.6 Hz; otherwise Q comes from a ring-down value passed in (`ring_down_q`) or from height steps at the closest plane (5.0 s more; section 7, "What the options for other systems showed").

Across three different sets of true settings, Q is recovered within 2-5% and the time constant within 1.4%. The simulator's settings, diagnostics and drift are used only for scoring.

**Drift is measured and corrected, not assumed away** (`ps35/drift.py` and the drift moves of the instrument layer, checked by `ps35/check_drift.py`). The simulator moves the tip at a constant velocity relative to its commands. We use the tunneling current as the position gauge, as the experimenters do: its image carries the molecule's shape, which fixes x and y, and it falls about tenfold per ångström, which fixes z.

- *Reference.* Two line scans find a peak of the current image. A small patch around it (11 × 11 pixels, 0.25 Å apart, at 0.3 Å) is recorded once, and again 0.1 Å higher, which gives every pixel's height sensitivity directly, with no model of the decay. Cost 5.4 s, once.
- *Check.* The same patch is recorded again (1.6 s) and registered against the reference in three dimensions. The displacement since the reference, divided by the time since, is the drift velocity. Checks accumulate, so the estimate sharpens as the run goes on.
- *Correction.* Once a velocity is significant (three error bars), every command is shifted by velocity × time, so the tip lands where the algorithm asked. Later checks are then null measurements: the patch is placed where the estimate says the reference now is, and the registration sees only the error of the estimate.
- *Calibration.* The height legs are fitted with vertical drift as a free parameter, so drift cannot bias the stage time constant. The legs alone fix it only to about 0.01 Å/s, so this matters only for very fast drift.
- *Safeguards.* A registration is rejected if the shift exceeds what the patch can register (0.5 Å) or its error bar is large; a patch with too little current structure is declared unusable when it is recorded, and the run then simply continues uncorrected. The registration's 8% scale error and the smearing of a reference recorded while drifting are both carried in the error bar, and a smeared reference is recorded afresh once the correction is on.

Results, for drift from zero to 5 × 10⁻³ Å/s (the published figure is 30 pm per hour, 8 × 10⁻⁵ Å/s):

| True drift (Å/s) | Velocity error after 45 s (Å/s) | Columns below 3 Å, with / without correction (Hz) | Pass at 0.5 Å, with / without (Hz) |
|---|---|---|---|
| 0 | 2 × 10⁻⁵; no correction switched on | 0.036 / 0.039 | 0.063 / 0.054 |
| 8 × 10⁻⁵ (published) | 4 × 10⁻⁵ | not run here: the effect is below the noise within 45 s; on the benchmark see section 7, robustness sweep point 6 | |
| 1 × 10⁻³ | 3 × 10⁻⁵ | 0.036 / 0.095 | 0.065 / 0.109 |
| 2 × 10⁻³ | 4 × 10⁻⁵ | 0.037 / 0.168 | 0.060 / 0.244 |
| 5 × 10⁻³ | 4 × 10⁻⁵ | 0.034 / 0.898 | 0.051 / 1.344 |

Errors are against the truth at the positions the algorithm asked for, about 40 s into a run. With the correction they stay at the no-drift level in every case.

Limits, stated plainly:
- It needs tunneling current with lateral structure, so a conducting sample and a patch within about 2 Å of the closest plane.
- Drift is modelled as a constant velocity, which is exactly what the simulator does and only roughly what a real instrument does.
- The first check must come before the tip has drifted 0.5 Å from the reference. Validated up to 5 × 10⁻³ Å/s; the 0.1-0.5 Å/s used in the simulator's one-second demos is beyond it.
- At the published drift a run must last longer than about 40 s before the drift is even detectable. On the benchmark (section 7, robustness sweep point 6) it does not matter for the 163 s headline run. It does matter in runs of 4 minutes and more once part of it is vertical: step and wait at 2,019 s reads 0.111 Hz untracked against 0.047 tracked, or 0.057 if all 30 pm/h is lateral. The correction earns its 5.4 s plus 1.6 s per check only in long runs or under fast drift, so the strategies decide when to use it.
- The simulator refuses any command whose drifted position leaves the stored volume. A refused command is pulled back inside and repeated, so a run never stops. Upward drift puts the closest plane out of reach for good (the command range is fixed); columns and passes report the heights they actually reached. At 60× drift on the benchmark this placed the corner columns measured last as much as 10.5 Å from where they were asked.
- The refusal message contains the true drifted position. We use it only to pull that one command back inside. It is never fed to the drift estimate, for the same reason we call `reset` once.

**The loopholes we will not use.** Without noise, shrinking the dwell makes the whole volume almost free, and `reset` hands out true values for nothing. We report every result under the noise model, call `reset` once, and tell the organizers on day one.

### Part B: spend the averaging time where it matters

Lateral spacing and depth both depend on height. The algorithm has to find that dependence from its own survey, because in a real experiment the full volume does not exist. The table below is what our audit of the full volume and the experimenters' own spacing suggest. It is used only to check the algorithm's choices afterwards, never as an input.

| Height | Determines | Lateral spacing | Positions |
|---|---|---|---|
| 7.5-30 Å | substrate term | corners and edges only | about 9 |
| 2-7.5 Å | tip-body term | 2 Å | about 120 |
| 1-2 Å | transition | 1 Å over the molecule | about 260 |
| 0-1 Å | apex term | 0.5 Å over the molecule | about 900 |

How the algorithm sets its own tiers: after a coarse survey it estimates, height by height, how well each surveyed column is predicted from its neighbours. Where that prediction error is below the noise, the spacing is already fine enough; where it is above, the spacing is halved. The current channel marks where the molecule is.

1. **Survey.** Full descents on a coarse grid (2 Å to start), plus the frame corners. The current locates the molecule.
2. **Refine.** Halve the spacing wherever the survey says neighbours do not predict a column to within the noise, height by height.
3. **Bottom layer.** Constant-height passes in a serpentine order at a handful of heights below 1 Å. The state carries over between positions, so equation (2) applies along the pass. This is the layer-by-layer mode the Yale group uses. In the standard noise case a pixel needs about 30 ms for 0.04 Hz before any lateral smoothing, so one 900-pixel layer costs roughly half a minute.
4. **Active loop.** Fit a model, then add positions and averaging time wherever the expected drop in apex-PES variance per second is largest, until the time budget or the target error is reached.

Compared with a uniform 0.5 Å grid of full columns, the table needs about four times fewer resolved samples (roughly 19,000 against 80,000). The active loop should add a modest factor on top. Baselines at equal time are the uniform grid and random placement.

**One linear model.** Equation (2) is linear in the frequency-shift field, and the frequency shift is linear in the potential. The whole experiment is therefore one linear map from potential coefficients to accumulated phase, which gives the posterior and the acquisition rule in closed form. Start with per-descent fits; move to the global fit if time allows.

*Superseded (section 7, piece 7 points 4-5):* adaptive placement cost 36% more energy error for 28% less time, and tiers gained nothing on the simulator. The active loop and the global linear model are no longer planned. What is built is fitted columns on a uniform grid, combined by the lateral model; the tiers survive only as a diagnostic.

### Part C: from frequency shift to a decomposed PES

1. **Convert.** Start with a single column: convert it to a potential and check the result on a synthetic well of known depth before touching the 3-D volume. A forward fit through the exact oscillation-averaging integral (Gauss-Chebyshev quadrature; 16 nodes agree with 64 to machine precision here) is the main method, with Sader-Jarvis as the baseline. Sader-Jarvis is intrinsically 6-7% shallow at this amplitude: on a 150 meV test well it returns −140.6 meV for a 0.55 Å decay length and −139.2 meV for 0.80 Å, on a 0.01 Å grid. Show that gap in the summary; the Yale group published on it. Run Sader's inflection-point test on the reference force curves as a diagnostic.
2. **Substrate term.** Depends on height only, plus a slow tilt. It is constrained by the corners and by everything above 7.5 Å. *As built (section 7, robustness sweep point 5):* it is the plain mean of the 36 extra corner columns. Above about 7 Å the rest of the frame still holds the molecule's long-range attraction, and letting it in gave the energy a positive offset in 98 of 99 runs.
3. **Tip-body term.** The dispersion attraction between a metal sphere behind the apex and each of the 57 atoms of CoPc has a closed form:

       U = −C·R³ / [ρ² + h·(h + 2R)]³

   Here R is the sphere radius, ρ the lateral distance to the atom and h the gap between the sphere's surface and the atom's height. It becomes the r⁻⁶ law for a small sphere and the h⁻³ law for a large one. The three free parameters are the strength C, the radius R, and the gap at the closest measured plane. That gap absorbs the unknown absolute height, so it is not the CO standoff by itself. Use a standard planar CoPc geometry, placed and rotated from the current map with a free lateral offset. Fit together with the substrate term in the 3-7.5 Å window and at the frame edges, where the apex is over bare gold but the tip body still feels the molecule.
4. **Use the lateral blur.** A tip body sitting further back sees a more blurred molecule. Fitting the term in three dimensions, not column by column, lets the measured blur width fix the offset from data.
5. **Apex term.** What remains. It must vanish by 4-5 Å and should agree in size and pattern with the group's published CoPc-on-silver result: below 160 meV, strongest in pockets around the cobalt, weakest at the outer hydrogens. It is scored only down to the force minimum, below which the CO tilts.
6. **Honest error bar.** One data channel cannot split two additive terms uniquely. The apex term is reported as a band across all tip-body fits that match the data equally well, including fits that start the window at 2 Å, where some apex signal may leak in.
7. **Current.** Used only to locate and orient the molecule, never tied to the force pixel by pixel.
8. **Organizers' baseline.** Run their published 2024 pipeline on the full clean volume: smoothing, power-law tail, Sader-Jarvis, corner-force subtraction, per-pixel Lennard-Jones fit with a lowered exponent. Report our apex term next to theirs. Built in `ps35/reference.py` (`organizers_pipeline`). The power-law tail and the interpolation between planes are already in the file, whose 3001 heights are their interpolation of 38 planes, so those steps are not repeated.

**Steps 3-6 and 8 are contradicted by the apex-tail test (16 Dec; section 7, "What the apex-tail test showed").**

- The real 3-7.5 Å signal is not a sphere but an on-axis r⁻⁶ source plus a weak off-axis term, and the data cannot say how much of that source is apex (point 3).
- A real CO's own dispersion (α ≈ 0.7-0.9, point 1) means the apex should not vanish by 4-5 Å. That is a physical prior, not something these data show.
- Step 4 cannot settle the split: the data fix the on-axis source's height, not whether it is apex or body.
- Agreement with the paper's numbers and pattern cannot test the split (point 5). In step 8, set their well depths next to our molecule-specific energy, not next to our apex.
- On the tail-free twins the band of step 6 collapses when windows start at 2 Å. On the real data every band is 246 meV wide.
- Piece 9 was rebuilt on the study's recommendation (point 8) and reports the apex under labelled hypotheses (section 7, "What piece 9 showed").

## 6. How we score ourselves

- **Reference** (`ps35/reference.py`, saved as `data/derived/reference.npz`). Three parts, on a lattice of 200 × 200 positions and 100 heights from 0 to 10 Å:
  - *Frequency shift:* the stored volume itself.
  - *Molecule-specific energy and force:* the exact conversion of the frequency shift minus its mean over four 1 Å corner squares (bare gold), with zero at 10 Å. Above 1 Å each image is first averaged with the organizers' own 5 × 5 pixel kernel; at and below 1 Å the stored values are used as they are. These are the defaults: since 17 Dec `Reference.build` also takes a relative or given molecule mask, kernel and corners in Å, any substrate region, another top height and a stiffness, and at CoPc's values gives the same reference bit for bit (`check_reference.py` part 7).
  - *Substrate energy:* the conversion of the corner mean to 30 Å. Total = substrate curve + molecule-specific part.
  - The conversion is one fixed linear map. The same map converts any method's estimate, so an energy error is the map applied to a frequency-shift error and nothing else.
- **Model-free score.** The frequency-shift error at positions the algorithm did not measure, against the full clean volume. It depends on no conversion or decomposition choice, so it is reported next to every potential-energy error.
- **Main figure.** Error of the molecule-specific energy over the molecule (the apex cannot be scored on the real data; piece 9 reports it under labelled hypotheses), in meV, against simulated acquisition time for four methods: step-and-wait on a dense raster, step-and-wait on a sparse grid, fitted descents on a uniform grid, and fitted columns combined by the lateral model (height tiers and the active loop were dropped; section 7, piece 7 points 4-5). We also report the number of measurements. For accuracy the comparison point is the organizers' 2024 pipeline on the full volume; for time it is the real experiment, about 19 hours for 38 planes at their stated image time.
- **Calibration.** The share of reference values inside our 95% intervals should be close to 95%.
- **Decomposition.** Scored only on synthetic volumes. **Gate 3**, as first written: on a generated volume with a different tip shape (the pyramid twins), the true apex term lies inside the band. No share of pixels was stated; the apex-tail test reads it as every pixel. The tail-free twins obey the split's premise by construction, and even on them Gate 3 as written is not met (section 7, apex-tail test point 6). With an apex tail the split is biased shallow (point 1), and a twin in the real regime has not been built (point 9). Piece 9 reports each hypothesis's error against the truth on the three twins ((iii) is rejected on the sphere and pyramid): noise-free, under real-level noise (10 versions of the tail twin), and through 163 s and 578 s acquisitions. In place of a band it reports the share of pixels whose true apex lies inside the hypotheses' range, and it does not claim the gate (section 7, "What piece 9 showed", point 5).
- **Robustness.** Done 16 Dec on the benchmark's 1 Å grid (the lateral model also at 0.5 Å), with three seeds and one factor varied at a time:
  - Q of 3,000 and 10,000;
  - PLL gains halved and doubled;
  - sensor noise of 5.5, 22 and 62 fm/√Hz;
  - drift of 30 pm per hour (24 pm/h along +y and 18 pm/h down) and 60 times that, in that one direction only, with and without tracking, plus 30 pm/h along +y only, without tracking;
  - the three generated volumes, which carry no pixel noise.

  See section 7, "What the robustness sweep showed".

## 7. Build plan

Written 15 Dec at 23:40 IST. Submission closes 18 Dec at 10:29 IST; we submit at 08:30, which leaves about 57 hours.

**Already built and checked.**

| File | What it is | Check |
|---|---|---|
| `fast_reader.py` | TipVoxel on in-memory data | identical readings, 23-34 times faster |
| `observer.py` | equations (1) and (2), descent and pass fits with error bars | probe on TipVoxel: gates 1a and 1b passed |
| `dynamics_probe.py`, `noise_study.py`, `audit_dataset.py`, `check_fast_reader.py` | the checks behind sections 2, 3 and 5 | run |
| `data/copc_geometry/copc.xyz` | the molecule's coordinates | verified |
| `noise.py` (piece 1) | thermal, oscillator and detector noise on the readings; exact weighting for the fits | `check_noise.py`: all checks passed. Rerun 17 Dec with part 5: a file without 'spring_constant' is refused by name and opens with `stiffness_n_per_m` (27 ok lines) |
| `instrument.py` (piece 2) | the only door to the simulator: rules, self-calibration, and the three moves (descent, ascent, pass) | `check_instrument.py`: all checks passed. Columns 0.03-0.04 Hz in 0.5 s; passes 0.04-0.05 Hz per pixel at 30 ms, error bars covering 94-96%. Rerun 17 Dec with part 5, the damping's reliability test: part 2's nine calibrations pass it (relative error at most 0.025, step at least 5.5 Hz, no fallback, 3,410 calls each); with almost no lateral contrast (0.41-0.84, 0.02-0.16 Hz) it fires, and height steps recover Q within 2.2% in 5.0 s more, or a ring-down Q is used with no further reading (18 ok lines) |
| `pes.py` (piece 3) | frequency shift to force gradient, force and energy: exact forward model, smoothest-fit conversion with error bars, Sader-Jarvis baseline | `check_pes.py`: all checks passed. Forward model matches the Bessel formula to 10⁻¹⁴; 150 meV test wells recovered to 0.00%, where Sader-Jarvis is up to 7% shallow; error bars cover 96%. On the simulator a 0.5 s column gives the energy at the closest plane to 5-13 meV. Rerun 17 Dec with part 5: the stiffness from the file or passed in (12 ok lines) |
| `drift.py` and the drift moves in `instrument.py` | drift measured from a reference patch of the current image and corrected in the commands; calibration no longer assumes zero drift | `check_drift.py`: all checks passed. Velocity within 5 × 10⁻⁵ Å/s after 45 s for drift from zero to 5 × 10⁻³ Å/s; errors stay at the no-drift level; no false correction at zero drift |
| `reference.py` (piece 4) | the reference every method is scored against, the scores, and the organizers' 2024 pipeline | `check_reference.py`: all checks passed. Reference reproduces the stored curves to 0.001 Hz and does not move with the fit's settings (0.01 meV); the audit's −86.8 meV reproduced and explained; organizers' pipeline matches four statements of their paper. Rerun 17 Dec with part 7, the options for other systems: kernel 0.5 Å and corners 1.0 Å give the default reference bit for bit; a relative mask at 0.2 of the deepest energy lies below −21.16 meV (65% of the frame, against 66% at −20 meV); an empty mask fails at build and in scoring (27 ok lines) |
| `strategies.py` (piece 5), and the `point` move in `instrument.py` | acquisition methods as interchangeable policies: step and wait, and fitted columns, on any regular grid | `check_strategies.py`: all checks passed. Each returns the frequency shift on the reference lattice with error bars that cover 96-97% of the truth; acquisition time predicted to 1%. Rerun 17 Dec with part 6: on the corner squares the extra columns keep their positions and order; on other regions they fall inside each part, once each, and curves from parts of different sizes are weighted by part size (19 ok lines) |
| `benchmark.py`, `benchmark_figure.py` (piece 6) | runs any policy under the same rules, scores it, caches every run, compares methods at equal error on the same grid, draws the figures | `check_benchmark.py`: all checks passed. 67 runs in three noise cases (16.7 hours of acquisition, 170 minutes of computing); figures in `figures/` |
| `lateral_model.py`, `strategies.ModelledColumns` (piece 7) | columns combined by a Gaussian process across the surface at every height, plus the fine structure the grid cannot resolve recovered near the columns; grid tiers found from the columns alone | `check_lateral_model.py`: all checks passed (16 Dec; rerun at 22:21 after the substrate fix, robustness sweep point 5). Three changes to the check came with the fix: every cached lateral-model run must use the new substrate curve; the 163 s run rebuilt from its saved columns must equal its cached score; and its comparisons now read only the standard and model suites' seed-1 runs, as `check_benchmark.py` does. Without that filter it had failed 4 lines since the robustness runs were cached, before and after the fix. Energy below interpolation at equal time in 14 of 14 runs, both quantities in 13 of 14; below the organizers' 5.8 meV from 163 s (the check reads seed 1, the set the fix was chosen on: 2.1 meV; the mean of three seeds is 2.6 meV, robustness sweep point 2). Rerun 17 Dec with part 5: any substrate region as rectangular blocks; the size-weighted variance of the mean equals the plain formula to 5 × 10⁻¹⁶ (19 ok lines) |
| `twin.py` (piece 8), `data/twins/` | synthetic twins of the CoPc volume, and since 17 Dec of any planar molecule (`--geometry`; parameters for 21 elements filled in from tables), from an analytic substrate, tip body, apex and apex dipole, written exactly like the real file, with every part's true energy, force and frequency shift stored beside it; `twin_sphere` (the plan's fit form) and `twin_pyramid` (a blunt-ridge pyramid with a dipole, the Gate 3 target) | `check_twin.py`: all checks passed (16 Dec, 39 lines, 33 s, 1.7 GB; rerun 17 Dec with part 8, a gold adatom: 42 ok lines, 34 s, 1.71 GB). Loads in TipVoxel, `FastSimulator` and `Instrument`; frequency shift matches `pes` to 4 × 10⁻⁷ of the column; potential to frequency shift and back within 4 × 10⁻⁶ (done when: 1%), molecule-specific energy to 0.002 meV, at 40 and 60 pm; regenerated columns bit-identical; `Reference.build` on the pyramid twin matches its truth to 0.08 meV |
| `benchmark.py --suite robustness`, `benchmark_figure.make_robustness_figure` (robustness sweep) | 11 new cases including the three generated volumes, three seeds, per-variant comparison at equal error, drift tracking in the benchmark | `check_benchmark.py`: all checks passed on the final code; 804 runs, every result copied back and checked by sha256. After the substrate fix (16 Dec, 22:20) the 131 lateral-model runs were rescored from their saved columns and `check_benchmark.py` passes again (42 ok lines; 45 since part 5 on 17 Dec: grid floors on a frame that is not square, an empty molecule mask refused before anything is acquired) |
| `study_apex_tail.py`, `data/twins/twin_pyramid_tail.*` (apex-tail test) | the plan's split on twins whose apex keeps a fraction α of its r⁻⁶ tail, on the real volume, and a null calibration of the bands and tail diagnostics on tail-free twins (`--part all`, `real`, `null`) | Three reviews of the study before its final fix (physics, statistics, reproduction). The reproduction review's own code matched the noise-free twin errors, the placement and the real plain and tail-term fits to the printed digit; the other two re-ran the study's own code. R5 and the null calibration were added after the reviews: the null run matches the statistics reviewer's per-seed values, and R5 reproduces the physics reviewer's CO fits. Rerun locally (16 Dec, 17:13-17:34): `check_locate_molecule.py` passes, and the real and null parts match the final logs line for line and their saved results in all 2,153 and 2,612 values. The twin sweep is run B's, re-reported from its saved results. Figures `figures/apex_tail_study.png`, `figures/apex_tail_real.png`. `check_locate_molecule.py` rerun 17 Dec with part 3, pentacene at four angles with `symmetry=2` and the default 4 refused: 17 ok lines (147 s) |
| `decompose.py`, `check_decompose.py` (piece 9) | the plain split, the tail form and 12 CO-plus-metal grid fits; the apex under five labelled hypotheses at the force minimum and the closest plane, with the errors kept apart (statistical, acquisition, model, spread, placement) and no band; runs on the full volume and end to end on cached lateral-model runs at their own current survey's placement | `check_decompose.py`: all 82 checks passed (16 Dec, rerun 22:21-23:11 after the substrate fix). Reproduces the apex-tail study's real-data values ((i), (ii) and (iv) to 3 × 10⁻⁶ meV, (iii)'s grid fits to 5 × 10⁻⁴ meV) and its twin numbers exactly; rebuilt runs equal their cached scores; an independent recomputation of the 163 s run agrees to 1.5 × 10⁻⁶ meV. Three reviews (physics, statistics, reproduction) before the substrate fix; their 26 must- and should-fix findings, merged into 18, all fixed. **Gate 3** is reported as not met. Figure `figures/decomposition.png`. Rerun 17 Dec (13:56-14:33) on the code with the options for other systems, in a copy of the project so as not to rewrite these outputs: all 82 checks passed (2,199 s, 1.29 GB); real.npz and real_fast_163s.npz identical by sha256, the JSON files differing only in timing and memory fields and in the output paths they record, the figure byte-identical |
| `env.py`, `check_env.py` (piece 10) | the benchmark as an environment: `reset` and `step` over the same instrument, drift tracking and scoring; actions are whole moves (fitted column, step-and-wait column, constant-height pass, finish), the observation holds only what the instrument returns at the asked positions, the reward is error removed per second (or per move minus a time price); the benchmark's three policies as scripted agents; generated volumes for training, the real volume refused | `check_env.py`: all 46 checks passed (17 Dec; 515 s, largest child 1.76 GB, rerun independently after the fix). 11 runs replayed through the environment equal a fresh `run_one` in every record field with bit-identical columns; the cached runs equal them exactly (made on this Mac) or within 9.9 × 10⁻⁹ relative (made on Linux); 1,681 data files unchanged. Three reviews (reproduction, rules, usability), every must- and should-fix finding reproduced and fixed. Figure `figures/env_baselines.png`. Rerun 17 Dec on the code with the options for other systems: all 46 checks passed (584 s, largest child 1.74 GB) |
| `check_generality.py` (other systems, 17 Dec) | the options for other systems end to end on four generated volumes: pentacene (two-fold, 200 × 150 pixels of 0.12 Å, another sensor), a gold adatom, two pentacene rows with no bare corner, pentacene on 0.10 × 0.15 Å pixels | `check_generality.py`: all 53 checks passed (303 s, largest child 1.52 GB). The lateral model at 1 Å, seed 1: 1.38, 0.86, 1.46 and 2.30 meV (1.50, 0.86, 1.38 and 2.02 against the generator's truth). The volumes come from the same generator, so this tests the code, not other physics ("What the options for other systems showed") |
| `make_readme_figures.py`, `export_results.py` (README figures and result tables) | the README's seven figures, `figures/pipeline/pipeline_0_overview.png` to `pipeline_6_energy_3d.png`; the result tables under `results/` | A full figure run takes 50 s and 1.48 GB and redraws figures 0-5 byte for byte. Figure 6 (17 Dec) draws the −10, −20, −50 and −90 meV shells of the reference PES and of the 163 s reconstruction: their footprints overlap by 90-97%, the reconstruction's shells lie 0.02-0.04 Å lower on average, and the deepest energy is −105.8 meV in the reference and −103.7 meV in the reconstruction; the molecule's 3.3 Å gap below the closest plane is assumed, not measured. `export_results.py` writes `results/benchmark/runs.csv` with the 834 runs made with the present code (42 fields each; 64 older records are left out), both benchmark summaries and the decomposition results. The check logs are not exported: the 14 logs, one per check script, are kept in `results/checks/` |

**What the options for other systems showed.** 17 Dec. For the summary and section 9, question 3. `check_generality.py` ("RESULT: all checks passed (53 checks)"; 303 s, largest child 1.52 GB, one child process per job, every volume generated into a temporary folder outside `data/`). The work followed a feasibility test that morning: with the code unchanged a generated pentacene volume on another frame and sensor already worked (the lateral model 1.1-2.1 meV over two seeds in 174 s), but the code failed in the ways of point 1. Six changes were built, each an option or acting only where the old code failed, then reviewed for bit-identity, features and code quality and fixed; the check catches each of five deliberate breaks of the fixed code.

1. *What broke.* Over a single gold adatom, with almost no lateral contrast, Q self-calibration gave 4,584 to 9,913, or no damping at all, against a true 3,000 in nine calibrations (scout grids 4, 6 and 8, seeds 1-3). The absolute −20 meV molecule mask was empty there (the deepest molecule-specific energy is −6.33 meV), and scoring crashed; over a relative mask set by the test the lateral model's energy error was 20.8 meV with the calibrated Q (5,915), against 1.01 meV with the true one. Placement wrapped angles modulo 90°: pentacene at 98° came out at 8°, its atoms 6.37 Å rms off. A file valid in TipVoxel's format need not carry 'spring_constant', which every sensor reader required. `grid_floor` used the x grid for both axes, so a 200 × 150 frame raised an IndexError, and `check_reference.py` took the frame as 200 × 200 pixels.
2. *The six changes.* Every default is unchanged.
   - **Q on weak contrast** (`instrument.calibrate`). The lateral steps' Q is used only if its relative error is at most 0.1 and the fitted step between the two scouted positions at least 0.6 Hz. Over 132 calibrations of the CoPc file, its twins and a pentacene volume the worst were 0.026 and 2.5 Hz (twin sphere: 0.0258 and 2.47 Hz over 40 seeds); over 16 on the adatom, 0.37-4.2 (or no damping) and 0.005-0.17 Hz, so the limits sit about four times from both. Otherwise Q comes from a ring-down value passed in (`ring_down_q`) or from height steps at the closest plane (5.0 s more), whose stated error is the fit's own doubled; the record carries `damping_fallback`.
   - **Molecule mask and sizes** (`Reference.build`). `molecule_fraction` (a fraction of the deepest closest-plane energy, in (0, 1)) or `molecule_mask`; an empty mask is refused at build, and the benchmark and the environment refuse it before acquiring. `kernel_a` and `corner_a` in Å, each axis with its own pixel size, halves rounded up; the noise squares keep their ratio of 1.5 to the corners.
   - **Placement for any symmetry** (`locate(symmetry=n)`), checked against the geometry first: every atom turned by 360°/n must land within 0.05 Å of an atom of its element, else a ValueError names the n the geometry has. CoPc's misfit at n = 4 is 4 × 10⁻¹⁶ Å.
   - **Any substrate region** (`substrate_mask`, a mask or rectangles in Å) in place of the four corner squares. Each connected part gets the extra columns a corner square had (9 with the lateral model, 4 with fitted columns and step and wait), a region of more than four parts shares the corners' total (36 or 16) by part size, curves are weighted by part size over their number, and a generated volume's truth is referred to the same region.
   - **Other geometries** (`twin.py --geometry`, `TwinSpec.geometry_path`): any planar .xyz, with apex, tip-body and current parameters for 21 elements filled in from tables and stored in the file.
   - **Stiffness** (`stiffness_n_per_m`) for files without 'spring_constant', in the instrument, the sensor, the noise model and the reference.
   - With them: `grid_floor` and `check_reference.py` take the frame's own size; a generated volume's case carries its reference options in a world-only `reference` entry that enters every run key and the saved reference's name; truth caches are kept per volume and substrate region; a reference above the truth's 10 Å lattice is refused before any instrument is built.
3. *CoPc and the twins are unchanged.* Old and new code give identical records (computing time aside), key order and all nine saved column arrays for five cached runs (the simulator default with the lateral model and with fitted columns, the pyramid twin with the lateral model and with step and wait, published drift with fitted columns and tracking), and identical extra-column positions, grid positions and predicted times, twin truths (sha256) and run keys for every case. On the final code `check_env.py` reproduces every benchmark run with 0 fields differing, two cached runs rerun equal their records in all 29 shared fields, and the 1,701 files under `data/` (1,700 without a `.DS_Store`, as `check_generality.py` counts them) show 0 differences against the morning's manifest outside the decomposition outputs, in size for all and in sha256 for the 1,694 under 60 MB; the decomposition outputs' arrays are unchanged and their JSON files differ only in timing and memory fields.
4. *Other systems, end to end* (`check_generality.py`). The lateral model on the 1 Å grid, one run each (seed 1); errors are rms, the energy against the volume's own reference and, in brackets, against the generator's truth:

   | Generated volume | Frame | Simulated time | Frequency-shift error | Energy error (against the truth) |
   |---|---|---|---|---|
   | pentacene, two-fold, at 98°; 30,210 Hz, 1,800 N/m, 60 pm, 0.02 Hz pixel noise | 200 × 150 pixels of 0.12 Å | 174.0 s | 0.0383 Hz | 1.38 meV (1.50) |
   | a single gold adatom, Q from height steps (3,048) | 160 × 160 of 0.1 Å | 118.4 s | 0.0175 Hz | 0.86 meV (0.86) |
   | two pentacene rows, no bare corner; substrate the strip between them (1,540 pixels) | 140 × 200 of 0.12 Å | 150.1 s | 0.0616 Hz | 1.46 meV (1.38) |
   | pentacene on anisotropic pixels | 180 × 110 of 0.10 × 0.15 Å | 130.2 s | 0.0540 Hz | 2.30 meV (2.02) |

   - CoPc at the same setting: 2.11 / 2.37 / 3.26 meV over seeds 1-3. On pentacene the energy bars cover 100%; fitted columns on the 2 Å grid give 5.17 meV (5.08 against the truth) and at equal energy error are 3.69 and 2.16 times faster than step and wait. The frequency-shift gain, 4.05 times, rests on errors 1.00-1.05 times the grid's floor.
   - References against the generator's truth: 0.657 meV (pentacene, corners of 8 pixels), 0.006 (adatom, relative mask), 0.577 (layer, strip), 0.897 (anisotropic pixels: kernel 3 × 5 and corners 7 × 10 pixels along y × x). Grid floors on the 200 × 150 frame equal those of the turned frame to 10⁻¹⁵.
   - Calibration: pentacene passes (0.013, 3.43 Hz, Q 2,993, 3,410 calls). The adatom is flagged on two seeds (lateral Q 5,916 and 5,718, relative error 0.49 and 0.51) and height steps give 3,048 and 2,923; `ring_down_q=3000` is used with no further reading (3,410 calls). With the step limit raised to 5 Hz on pentacene, the step criterion alone sends it to the height steps (Q 2,998).
   - Placement: `locate(symmetry=2)` puts pentacene at 98.00°, atoms 0.000 Å off; this is in-model, since the twin's current is the template's own. The default 4 is refused before any fit (after a 90° turn an atom lies 4.71 Å from any atom of its element). With the real file's current noise and a current ramp, four angles are recovered to at most 0.079 Å rms and 0.033° (`check_locate_molecule.py` part 3).
   - Run keys and truths: three sets of reference options for one volume give three run keys and three saved references; a reference put into the benchmark's store by hand is refused before anything runs. Two references of one volume in one process (corner squares and a strip, truths up to 19.8 meV apart) each get their own truth, in the benchmark and in the environment.
   - Refused by name with no reading taken: a file without 'spring_constant' when no stiffness is passed, or without 'resonance_frequency' or 'oscillation_amplitude', or without a current-noise profile with noise on; `molecule_fraction` outside (0, 1); `z_top_molecule` above the data; a `ring_down_q` that is not a positive number; `steps=1`. A reference to 12 Å is refused before any instrument is built (0 built) and when an environment world is made.
   - Substrate regions without a volume: a speckled region of 121 parts gets 36 distinct positions (33 in its one large part); a strip two pixels high plus a single pixel get 10 distinct positions; the corner squares keep their 36 positions and the plain mean.
5. *The height-step Q runs high.* On the adatom at Q 3,000 it is 2.2% high on average over 12 seeds (2.9% rms, at most 4.8%), and at Q 10,000 3.2% rms over 4 seeds (at most 4.8%). The fit's own error was 1.8 and 1.2 times smaller than that scatter, so it is doubled; the errors are then 0.90 and 0.62 times the stated ones (rms), and in all 16 the doubled error stays within the 0.1 limit, so the height-step Q is marked reliable. The cause of the bias was not found, and correcting it on 12 seeds of one file would fit the test. On the adatom a Q 5% or 10% too high raises the lateral model's energy error from 1.01 to 2.86 or 4.04 meV, 0.3-0.4 meV per 1%; a Q 5% too low gives 0.84 meV.
6. *Checks.* All 13 earlier checks were rerun on the final code, one at a time (17 Dec, 14:38-15:05; the decomposition check 13:56-14:33 in a copy of the project, since it rewrites its outputs). Every line of their earlier logs is reproduced apart from timings, memory figures, two unseeded random seeds in `check_env.py` and two notes on where the decomposition ran; new parts add 3 to 12 lines to nine checks. Times and peaks are in the README, section 6. The decomposition's real.npz and real_fast_163s.npz equal the project's by sha256, its JSON files differ only in timing and memory keys and in the output paths they record, and decomposition.png is byte-identical.
7. *Left open.*
   - Every other system is a generated volume from the same twin generator and TipVoxel dynamics, and the pentacene placement is in-model: this tests the code, not other physics. No second real dataset exists. In the layer the generator's molecule terms still average −14.4 meV over the bare strip at the closest plane, the tip body's attraction from both rows (−46.1 meV over the corner squares, which lie on the rows' ends; the CoPc sphere twin's bare corners carry −7.9 meV the same way).
   - Still CoPc-specific: `decompose.py` and `study_apex_tail.py` (the −20 meV mask, the 5- and 10-pixel kernel and corners, angles modulo 90°); `audit_dataset.py` (it needs 'spring_constant'); the placement's symmetry disc and harmonic annulus (sized for CoPc; `symmetry_placement` takes others); the pyramid preset's dipole (a charge for every atom class); the environment's interpolated columns (a plain mean over the substrate region).
   - A region of more than four parts gives its smallest parts no extra column, so they drop out of the policy's substrate mean while the reference averages every pixel.
   - `max_rel_se` stays 0.1: 0.05 would keep a margin of 1.9 times over twin sphere's 0.0258 against 3.9 times now, and at four times the adatom's contrast a lateral Q that passes is 3.7% off, about as far as the height steps.
   - The fallback's 5.0 s is not in `strategies.CALIBRATION_S`, so a policy's predicted time is that much short when it fires.

**What the feasibility tests showed.** 17 Dec, the morning before the options for other systems. For the summary and section 10. Prototypes beside the code as it then stood; none of them changed the benchmark's runs or the headline. The PLL readout is robustness sweep point 7; the pentacene run and the failures that led to the options are in "What the options for other systems showed".

1. *The real file's noise repeats one spatial pattern on every plane from 6.5 Å up.* Its correlation with the 7 Å plane is at least 0.999 up to 25 Å, and only the amplitude changes; the 5.5 and 6 Å planes share most of it (0.83 and 0.88). Passed through the reference's conversion, the file's own substrate residuals give 1.6-1.7 times the per-pixel energy noise of white noise with the same amplitude on each plane (1.71 times at 2.5 Å, 1.60 times at 5 Å). The cause is the repeated pattern on the 5.5-10 Å planes, which the conversion weights most; the 0.72-0.78 correlation between neighbouring planes below 5.5 Å adds only about 1%. A noise model that is white with the same amplitude on each plane, like ours, therefore understates the real per-pixel energy noise by that factor. Open: whether the pattern is measurement noise or comes from the file's processing.
2. *The energy error bars cannot be made both tight and calibrated by one change.* Removing the upper-height white floor from the field term changes one line and only the energy error bars. All 104 lateral-model runs with tracking or no drift were rescored offline from their saved columns: at the median run σ falls from 2.54 to 1.20 times the rms error, and median coverage of the 95% bars from 100% to 98.1% on the real volume at seed 1, 97.4% at seeds 2-3 and 99.9% on the twins. Tuned on real seed 1, the same formula gives 93.5-95.4% on the real volume but 99.0-99.7% on the twins, so 92-96% on both cannot be reached honestly. The change also fails `check_lateral_model.py`'s synthetic coverage test: 71.2% against an accept limit of 85% (97.3% today). The floor makes up 71% of the variance at the 163 s headline; for 0.25 s columns it is scatter between columns beyond their reported noise, not pixel noise (22 mHz even on the noise-free twins). No single formula fits both volumes because the real reference carries about 1 meV of its own noise at the closest plane, against about 0.1 meV on the twins. The bars are kept and described as about 2.5 times wide by construction; the change is future work.
3. *Drift in other directions.* 24 new seed-1 prototype runs, both policies tracked and untracked: 16 at 60× the published drift along −x, +x, −y and upward, plus baselines at the published drift along (−x, −y) and fitted-column runs in the existing direction on the 2 Å grid. With tracking, the lateral model on the 1 Å grid with 0.25 s columns gets 2.36, 2.41, 2.53 and 2.62 meV at 60× along −x, +x, −y and upward, against 2.62-2.91 meV over three seeds in the existing direction, so with tracking the result does not depend on the direction. Upward drift is the one exception in frequency shift: the error doubles (0.130 against 0.059 Hz), all of the excess at 0-1 Å (0.209 against 0.082 Hz), because the command is clamped at the bottom of the volume and the lowest 0.56 Å becomes unreachable. The closest-plane energy is unaffected, and the scoring's vertical-miss figure ignores the clamp, so it under-counts the miss. Without tracking every direction fails: 36.5-37.5 meV laterally and 28.8 meV upward.
4. *A twin in the real regime remains future work.* A prototype scales a CO apex up until it dominates the on-axis source and adds the real file's measured noise. Its tail fit gives C6 50.6 eV Å⁶ at g 3.57 Å, against 50.6 at 3.52 Å on the real data, but only because these were its calibration targets. Statistics it was not calibrated to do not match: the median per-pixel spread of hypotheses (i)-(iv) is 82.8 meV against 46.4 meV on the real data (70.4 meV with the source shared between the CO and the metal, but that variant lands at g 3.81 Å, outside the regime), and the force-minimum offset is 0.18 Å against 0.72 Å.

**What piece 10 showed.** 17 Dec. For the summary and the stretch experiment. `env.py` and `check_env.py` ("RESULT: all checks passed (46 checks)"; 515 s, largest child 1.76 GB, one child process per job). Built from three designs (reproduction first, learning, rules), a decision, the build, three reviews (reproduction, rules, usability) and a fix; every must- and should-fix finding was reproduced on the built code before it was fixed.

1. *What it is.* `TipEnv(world)` with `reset(seed)` and `step(action)` in the gymnasium style, without depending on gymnasium. Actions are whole moves: `Column` (a fitted column, z_hi at least 10 Å), `StepColumn` (step and wait, 4-200 heights covering 0-10 Å), `Pass` (a constant-height pass, at most 60 s of dwell) and `Finish`. The observation carries only what the instrument returns, at the asked positions. The reward is the error removed per second (`reward="rate"`) or per move minus a time price (`reward="delta"`, charged on time after the reset). `BaselineAgent` runs the benchmark's three policies, `RandomAgent` is a template, and `World.generated`, `build_reference` and `training=True` serve learning on generated volumes; the real volume and the benchmark's own references are refused for training and for writing.
2. *It reproduces the benchmark exactly.* 11 runs (fitted columns, step and wait and the lateral model in the simulator default, published drift and tail-twin worlds; fitted columns at untracked 60x drift and, at seed 2, tracked 60x drift) equal a fresh `benchmark.run_one` in every record field, with all column arrays bit-identical. The three runs cached on this Mac are equal in every field (the headline 2.1052 meV, columns bit for bit); the three cached on the Linux machine agree to 9.9 × 10⁻⁹ relative, and their scoring halves exactly or to 4.3 × 10⁻¹³.
3. *The rules hold.* 93 invalid actions of 31 kinds are refused with nothing changed; no observed float equals the true Q, the true stage time constant or a non-zero true drift component. The first build observed reached positions, which leaked the true drift at the frame edge (−0.0185 Å against a true v·t of +0.0183 Å); they are no longer observed (`ENV_VERSION` 2). Two indirect channels remain inside `instrument.py` and are documented: a column's fitted heights are the instrument's belief after a pulled-back command, and a repeat visit after such a command is charged a settling hold.
4. *Costs.* A 0.25 s fitted column takes 55-70 ms of computing, a 32-height step column 150-165 ms, the reward 1-6 ms (it grows with the number of columns), reset 1.7 s (3.47 s simulated, 8.9 s with drift tracking), the 163 s headline episode about 33 s. One environment holds 1.3-1.8 GB; about 1,000 20-column episodes per hour per process.
5. *The rate reward is not the objective.* Summed rate rewards depend on how moves are cut (12 columns at the same positions sum to 154, 58 or 16 with 0.05, 0.5 or 2 s columns) and credit only the interpolated columns (the headline's running error ends at 7.49 meV against its record's 2.105). For learning use `reward="delta"` with a time price or a budget, normalised by each world's E_0.
6. *Left open.* Free agents are scored with interpolated columns, because the lateral model needs a grid; a scattered-column estimator does not exist yet. Step-column error bars are read noise only. The stretch learning experiment has not been run. An observation from the demo, not a result: 60 random 0.25 s columns reached 7.85 meV in 24 s against fitted columns at 8.93 meV in 43 s (one seed, one draw).

**What piece 9 showed.** 16 Dec. For the summary. `decompose.py` and `check_decompose.py` ("RESULT: all checks passed (82 checks)"; 36 minutes when run alone on this Mac; the rerun took 49, doing the same work at a lower clock speed; peak resident memory 1.5 GB); results in `data/derived/decomposition/` (`real.json`, `real_fast_163s.json`, `twins.json`), figure `figures/decomposition.png`. Built as the apex-tail test recommends (its point 8), then reviewed for physics, statistics and reproduction, all with the old substrate curve. The reviews' 26 must- and should-fix findings were merged into 18, all judged real and fixed; the 10 notes were addressed too. The check was rerun after the substrate fix (16 Dec, 22:21-23:11), so every number from a fast run (points 4 and 5) uses the new curve. Those numbers were checked against the rerun's log but have not been reviewed again. The full-volume numbers do not depend on the curve. The fast runs quoted are seed 1 unless stated. On the real volume that is the set the substrate option was chosen on; on the twins it is the clean held-out set.

1. *What it reports.* The apex under five labelled hypotheses, never one number, at the force minimum first and the closest plane second:
   - (i) the plan's split, with a sphere tip body (on the real data the sphere collapses to a point r⁻⁶ source); with (ii), the shallow end, never the central estimate;
   - (ii) the on-axis r⁻⁶ point counted as tip body: no CO dispersion above 3 Å, which no real CO does;
   - (iii) a CO of free-atom strength (25-35 eV Å⁶ at g 2.8-3.7 Å) kept in the apex, with a metal point 1.5-5 Å behind it counted as tip body: the range over those of 12 grid fits whose χ² is within 185 of the tail fit's (one sub-grid spread of the tail term's χ² gain, chosen on the real data), or within 11.8 (the apex-tail test's threshold);
   - (iv) the whole point counted as apex;
   - (v) the molecule-specific energy, for scale: no hypothesis's median or deepest value is deeper (per pixel (iv) is deeper on 12% of the mask, by up to 1.35 meV).

   The errors are kept apart: (a) statistical, (b) acquisition, (c) model (from the twins), (d) the spread between hypotheses and (e) placement. No band is validated, and Gate 3 is reported, not passed. On every acquisition the molecule is placed from a current survey: one pass at the closest plane on a 0.5 Å grid at 30 ms per pixel, which adds 48 s of simulated time to each run. The full stored volumes (point 2 and the noise-free twins) are placed from the stored current, as the study did.
2. *The real data, full stored volume.* Median / deepest over the molecule's 26,296 pixels, in meV. It reproduces the apex-tail study: (i), (ii) and (iv) to 3 × 10⁻⁶ meV, (iii)'s 12 grid fits to 5 × 10⁻⁴ meV, and (v) to its printed digit.

   | Hypothesis | Force minimum | Closest plane |
   |---|---|---|
   | (i) plain split | +6.0 / −5.2 | +42.5 / −5.2 |
   | (ii) point = tip body | +10.2 / −3.2 | +55.3 / −3.2 |
   | (iii) CO plus metal, within χ² 185 (5 of 12 fits) | −29 to −15 / −58 to −33 | −35 to −3 / −73 to −32 |
   | (iii) within χ² 11.8 (3 of 12) | −29 to −23 / −58 to −47 | −35 to −23 / −73 to −52 |
   | (iv) point = apex | −34.2 / −66.5 | −41.7 / −84.9 |
   | (v) molecule-specific | −43.2 / −87.2 | −54.0 / −105.8 |

   - At the force minimum (iv) gives Co −58, the pockets −62, pyrrole N −57, aza N −56 and outer H −31 meV: pockets strongest and outer H weakest, as in every hypothesis with attraction. As the apex-tail test showed (point 5), that pattern tests nothing.
   - (iii) is limited by its box: the metal point sits on a bound of its 1.5-5 Å gap range in 11 of 12 fits, 4 of the 5 accepted among them. With a more physical lower bound of 2.5 Å, 4 of 12 fits are accepted (−29 to −19 / −58 to −41); at 3 Å, 3 of 12 (−29 to −23 / −58 to −47). In both cases the metal point sits on a bound in all 12 fits, so (iii) stays limited by its box.
   - With freer tip bodies (the study's fits, cited, not recomputed) (iv) becomes −35 to −36 / −70 to −73.
   - The closest-plane values of (i), (ii) and (iv) extrapolate an undamped r⁻⁶ term below the force minimum; damping would make the point 17-38 meV weaker there. Lead with the force minimum, 0.72 Å above the closest plane at the median pixel.
3. *Errors on the real data, at the force minimum.*
   - **(d) The spread across (i) to (iv) has a median of 46.4 meV per pixel.** That is the deepest minus the shallowest of them at each pixel, mostly (iv) against (ii): 90th percentile 73.1, median 100.7 at the closest plane. (iv) minus (i) alone is 42.4 meV, and with (v) included the spread is 56 meV. It is by far the largest of the errors measured on the real data, and only a definition of apex and tip body can remove it (section 9, question 7). The model error on the tail twin is of the same order (point 5).
   - (a) The study's 16 disjoint pixel sub-grids give a standard deviation of the median of 0.64 / 0.94 / 0.67 meV for (i) / (ii) / (iv), and 0.88 for (iv)'s deepest pixel. A bootstrap of the full volume under white noise gives 0.5-1.3 times that; if the two spreads were equal, one ratio would fall in 0.47-1.81 95% of the time. Because its noise is white, while the real noise is correlated across the surface and 1.2-1.3 times larger above 6 Å, it is quoted only as a lower bound. Neither is validated against the real noise. (This is not the acquisition bootstrap of point 4.)
   - (e) Over 17 variants of the placement the apex moves by at most 1.26 meV rms per pixel, and its medians by at most 0.76 meV.
   - Placing the molecule from the survey instead of the stored current moves it 0.040 Å and 0.05°, and the apex by at most 0.4 meV rms per pixel.
4. *A fast acquisition.* The 163 s lateral-model run plus the survey, 211 s in all (simulator defaults, seed 1, at its own survey placement). Medians / deepest in meV; (b) is the rms per pixel against the full volume:

   | Hypothesis | Force minimum | Closest plane | (b) | Spread over three seeds (sd of the median) |
   |---|---|---|---|---|
   | (i) | +4.6 / −6.6 | +35.7 / −6.6 | 3.1 | 8.5 (+4.6, +21.5, +11.3) |
   | (ii) | +7.2 / −6.6 | +43.6 / −6.6 | 4.8 | 2.0 |
   | (iii) within χ² 185 (8 of 12; the tolerance is not calibrated on an acquisition) | −31 to −12 / −61 to −27 | −37 to −4 / −77 to −23 | 3.2 (at CO 30, g 3.1 Å) | 1.9 (at the same grid point) |
   | (iv) | −33.8 / −66.4 | −41.8 / −84.4 | 2.8 | 1.3 |
   | (v) | −42.1 / −87.2 | −52.6 / −103.7 | 2.6 | 0.3 |

   - **The acquisition error is small beside the spread between hypotheses, except for (i).** On seed 1 it is 2.6-4.8 meV rms per pixel against 46. Over seeds 1-3 it is 2.6-7.7 for (ii) to (v), but (i) reaches 25.2 on seed 2. At 578 s plus the survey (626 s) it is 2.4-5.0 on seed 1 and 2.3-6.4 over three seeds. On seed 1 the lateral model's energy error barely changes between the two runs (2.1 and 2.0 meV; the means over three seeds are 2.6 and 1.9).
   - (i) is unstable on fast runs: the plain fit lands on different solutions over the three seeds (+4.6, +21.5, +11.3 meV median). At 578 s it is stable (+7.9, +5.0, +5.4).
   - Do not use the acquisition bootstrap, which redraws the columns. It overstates the seed spread of (ii), (iv) and (v) 2-4 times and is not centred on the estimate ((iv) −33.8 against −28.1 over its draws). Quote the spread over seeds, each known to about ±50% from three seeds.
5. *The twins.* Error of the apex against each twin's truth, rms / bias at the force minimum (meV). "Inside" is the share of the molecule's pixels whose true apex lies inside the range of (i), (ii), (iv) and the accepted (iii) fits ((v) left out), at the force minimum:

   | Twin | Noise-free stored volume | Inside | 163 s run plus survey (seed 1) | Inside |
   |---|---|---|---|---|
   | sphere | (i) 0.3 / +0.2; (iv) 3.3 / −3.0; (iii) rejected | 93% | (i) = (iv) 6.1 / −5.7 (the tail term vanished); (iii) rejected | 0% |
   | pyramid | (i) = (iv) 4.5 / −1.2 (the tail term vanished); (iii) rejected | 0% | (i) = (iv) 9.2 / −8.1 (the tail term vanished); (iii) rejected | 0% |
   | pyramid with tail | (i) 37.1 / +32.2; (iii) 12.2 / +9.0; (iv) 5.7 / −3.6 | 76% | (i) 39.9 / +34.4; (iii) 13.7 / +10.6; (iv) 14.2 / +10.9 | 36% |

   - **On the tail twin the tail form is not identified.** Its tail point sits on the 5 Å bound of g in the stored volume and in every acquisition, so (iv)'s noise-free 5.7 meV comes from a compensating fit, not a recovered tail. The three 163 s seeds give (iv) 14.2, 29.0 and 8.6 meV rms (truth inside 36%, 12% and 83%), the 578 s run 22.7. Under real-level noise 9 of 10 versions stay on that bound ((iv) 6.6 meV rms) and one flips to the 2 Å bound (24.5). The tail diagnostic (the χ² drop of the tail term, the apex-tail test's (b), not the acquisition error) fires in all 10 and cannot tell them apart.
   - On the tail-free twins the acquisitions are 6-9 meV rms off, biased deep by 6-8 meV, and the truth is never inside the range. Before the substrate fix they were 4-7 meV off (bias −4 to −6), consistent with the old curve's positive offset having partly cancelled this bias.
   - (v) is 31-35 meV off on every twin, as it must be: it still holds the tip body.
   - **Gate 3 is not met.** Noise-free, the truth is inside the range on 93% of the sphere's pixels, 0% of the pyramid's and 76% of the tail pyramid's; under real-level noise on the tail pyramid, 71% on average (44-89%).
6. *Left open.*
   - Which (a) to quote: the sub-grid spread for the fit part and the full-volume bootstrap's (v) for the energy part. Neither is validated against correlated noise.
   - (iii)'s metal-gap box. The study's 1.5 Å lower bound is reproduced; 2.5-3 Å is more physical and moves the shallow edge from −15 to −19 or −23 meV, with the metal point still on a bound. The tolerance of 185 is in-sample: it accepts 5 of 12 fits on the full volume and 7-8 on the real data's acquisitions.
   - There is still no twin in the real regime, and on the only tail twin the tail form is not identified.
   - Runtime: the check takes 36 minutes when run alone (the rerun took 49 at a lower clock speed), against an aim of 20 minutes. The stand-alone command (`python -I ps35/decompose.py`, three seeds and eight draws) has run only reduced (one seed, two draws); the check regenerates every deliverable itself.
   - Not done: the study's freer-body fits and its damping sensitivity are cited, not recomputed; the 1 Å survey's effect on the apex is not computed; the noise models are white across the surface.

**What the robustness sweep showed.** 16 Dec. For the summary. `benchmark.py --suite robustness --seeds 1 2 3 --report`; figure `figures/robustness.png`; summary `data/derived/benchmark/robustness_summary.json`. Lateral-model numbers are after the substrate fix of 16 Dec, 22:20 (point 5).

1. *What was run.* 14 cases, the 3 standard ones plus 11 new, varying one factor at a time:
   - quiet sensor (5.5 fm/√Hz); PLL gains halved and doubled (both at Q 3,000);
   - drift of 30 pm/h (24 pm/h along +y and 18 pm/h down) and 60 times that, each with and without tracking, plus 30 pm/h all along +y without tracking (all at Q 10,000); drift was tried in this one direction only;
   - the three generated volumes (sphere, pyramid, pyramid with the apex tail), each scored against its own reference. They carry no pixel noise and differ only in the tip, so they are closer to one test than three.

   Every case ran 17-23 settings on the 1 Å grid, plus the lateral model on the 0.5 Å grid, with seeds 1, 2 and 3: 804 runs, 753 of them new. The standard suite's 2 Å and 0.5 Å grids for fitted columns and step and wait were not repeated. The runs took about 63 minutes on a 28-core Linux machine, about 3 h 13 min of machine time in all.

   Every result was copied back and checked by sha256. Of the 1,713 files under data/derived, figures, ps35 and data/twins on the Linux machine (18:35 IST), 1,708 were then identical to the project's. Four of the other five were redrawn on one side from the same records: robustness_summary.json and robustness.png on this Mac, the two Gate 2 figures by the check on the Linux machine. The fifth is ps35/study_apex_tail.py, which is newer on this Mac and not used by the suite. Since the substrate fix (22:20) the project's 131 lateral-model records, both summaries and the figures differ from the machine's copies, which predated it.
2. *The lateral model stays below the organizers' 5.8 meV near 163 s on every real-volume case with drift tracking or no drift* (8 of 8). It gets 2.1-3.4 meV (means over three seeds):

   | Case | meV near 163 s | Before the substrate fix |
   |---|---|---|
   | simulator default | 2.6 | 2.5 |
   | published Q | 2.1 | 2.3 |
   | quiet sensor | 2.2 | 2.2 |
   | noisy sensor | 3.4 | 4.3 |
   | PLL gains halved / doubled | 2.3 / 2.6 | 2.5 / 2.4 |
   | 30 pm/h drift, tracked (178 s) | 2.1 | 2.4 |
   | 60× drift, tracked (178 s) | 2.7 | 3.0 |

   - **Without tracking, every method fails at 60× drift.** The lateral model gets 38.6 meV at 173 s (216 meV on the 0.5 Å grid). Before the fix it got 31 and 149. It is worse now because its substrate curve rests on the corner columns measured last, which the drift has carried furthest from where they were asked. The best run within 190 s is now weighted fitted columns at 31.4 meV, and fitted 2 s columns reach 5,635 meV. Frequency-shift bars cover 27% at the median setting, and the lateral model's energy bars 0%.
   - **At 30 pm/h, tracking does not help this 163 s run.** Untracked it gets 2.0 meV at 164 s (2.0 with the drift all lateral), against 2.1 at 178 s tracked.
3. *Gate 2 holds wherever it can be measured.* Fitted columns against step and wait at equal error on the same grid, best against best, with step and wait at whichever wait serves it better:
   - frequency shift: 2.0-3.9 times (median 3.1) over the 11 cases with tracking or no drift;
   - energy: 1.8-4.9 times (median 2.4) over 10 cases. The top is published Q. 60× drift (4.9 as measured, 3.8 without its misplaced corner columns) is left out as frame-limited (point 6).

   **Margins.** Every single equal-error match, in every pairing, is above 1. The lowest are 1.27 in frequency shift and 1.11 in energy, both plain against plain with the noisy sensor (best against best: 1.32 and 1.51). The ends of the frequency-shift range are the two sensor cases (noisy 2.0, quiet 3.9), where only the fitted methods see the sensor (point 7). At equal time, plain fitted 2 s columns are worse than step and wait in two cases (fast PLL 0.82, noisy sensor 0.85). The stricter "never beaten in both time and error" breaks once, in energy with the noisy sensor.

   **The lateral model against step and wait.** Frequency shift 3.4-7.4 times (median 5.5). In energy, no step-and-wait run reaches the lateral model's error in any of the 8 real-volume cases with tracking or no drift. On the three generated volumes, where one does, the lateral model is 10.0-10.6 times faster. Before the substrate fix the noisy sensor had a match too, and the range was 5.4-9.3 times.
4. *The lateral model against fitted columns.* It holds in 10 of 11 cases for frequency shift, and since the substrate fix in 11 of 11 for energy (9 of 11 before). The frequency-shift break is its 0.5 Å run with the noisy sensor. At equal time fitted columns' energy error is 2.0-2.9 times the lateral model's (median per case; 1.5-2.2 before the fix) and never below 1. Their frequency-shift error is 1.1-1.5 times the lateral model's (median per case); the lowest single ratio is 0.91, for its 0.5 Å run with the noisy sensor.
5. *The substrate fix (16 Dec, 22:20): the energy's positive offset is gone on average, and the substrate curve's own bias falls from +2.1 to +0.6 meV on the real volume (point 8). Given 261 s, the lateral model is now the most accurate method on the generated volumes. It does not improve the 163 s headline, where a net offset of about −0.5 meV remains.*
   - **The cause.** Above about 7 Å the field between the corner squares and the rest of the frame is weaker than the columns' noise. At many of those heights (on average 67% on the real volume and 45% on the generated ones) the lateral model found no signal and returned the frame's mean, which holds the molecule's long-range attraction. Its substrate curve was therefore biased. Weighting it against the 36 extra corner columns by their variances could not see the bias: on average it gave the extra columns 6% of the weight there on the real volume and 13% on the generated ones. Before the fix the energy error carried a positive offset in 98 of the 99 runs with tracking or no drift (mean +1.45 meV on the real volume, +2.53 on the generated ones).
   - **The fix.** The substrate curve is now the plain mean of the 36 extra corner columns (`lateral_model.estimate_volume`, `substrate="extra"`). The old method is kept as `"model+extra"` to reproduce earlier runs. The rule for choosing among five options was written down 36 s after the evaluation started. By its own note the numbers of 4 runs had been seen by then, two of them in the selection set (the simulator default at 1 Å / 0.25 s and the tracked 60× drift at 0.5 Å, both seed 1); the method review allows for 1-2 more per process. The option was picked on the real volume's seed-1 runs; adopting it also required a lower mean on the real volume's seeds 2-3 and on the generated volumes. Two reviews (method, reproduction) found no wrong number. Their corrections to the reporting are applied here, including the extra columns' residual bias (point 8) and the check change (point 10). The 131 lateral-model runs were rescored from their saved columns on this Mac in about 3 minutes, and match an independent rescore in every field.
   - **Evidence, cleanest test first.** Energy error at the closest plane, means:

     | Runs | Their role | Before → after (meV) | Lower |
     |---|---|---|---|
     | generated volumes, seed 1 (9) | not seen before the rule was written; used only in its adoption test | 3.63 → 1.83 (against the truth 3.68 → 1.87) | 9 of 9 |
     | real volume, seeds 2-3 (48) | used only in the adoption test, but looked at for this option earlier | 2.49 → 2.19 | 40 of 48 runs; 6 of 6 seed-and-setting groups |
     | generated volumes, seeds 2-3 (18) | as the row above | 2.66 → 1.67 (against the truth 2.71 → 1.68) | 17 of 18 |
     | real volume, seed 1 (29) | where the option was chosen | 2.71 → 2.12 | 29 of 29 |

     Over the 99 runs with tracking or no drift (11 cases, 3 settings, 3 seeds; the table also holds five extra simulator-default settings at seed 1) the offset is now positive in 51, with a mean of −0.11 meV on the real volume and +0.14 on the generated ones.
   - **Where it helps least.** The 163 s headline, the simulator default on the 1 Å grid with 0.25 s columns: 2.45 → 2.58 meV over three seeds (2.11 / 2.37 / 3.26). On 0.25 s columns the column fit (`observer.py`) reads the upper heights low by an amount common to all of them, about 14 mHz at 7.5-9.5 Å. That puts an offset of about −0.9 meV into the energy through the frequency shift. The old curve, made from the same columns, cancelled it. The new one, from the extra columns, carries less of the same bias (+0.5 meV here) and cancels about half, so about −0.5 meV remains. Even the reference's own substrate curve would give 2.54 meV there. Seed 3 got worse (2.62 to 3.26 meV) on one draw of the extra columns, about one stated σ off (−1.24 against 1.17 meV); the fast PLL and quiet sensor runs on the same seed share that draw. Over the 8 real-volume cases at this setting the mean still falls a little, from 2.71 to 2.49 meV. Of the 104 runs with tracking or no drift, five got worse by more than 0.2 meV: four on seed 3 at this setting and the noisy sensor's 0.5 Å run on seed 2.
   - **What it made worse.** The curve now rests on columns measured last, so it depends on drift tracking (point 2). And piece 9's fast runs on the tail-free twins got worse: their apex is 6-9 meV rms off and biased deep by 6-8 meV, against 4-7 meV (bias −4 to −6) before, consistent with the old curve's positive offset having partly cancelled that bias ("What piece 9 showed", point 5).
   - **The generated volumes.** At 163 s the lateral model is still not below their own pipeline (2.1 / 2.1 / 2.2 against 1.6 / 1.8 / 2.0 meV), whose baseline is easier there because those volumes carry no pixel noise. At 261 s it is: 1.4 / 1.3 / 1.4 meV, the best run of any method on each volume. Before the fix weighted step and wait at 2,019 s was best there (1.8-1.9 meV). At 580 s it gets 1.7 / 1.7 / 1.5.
6. *Drift.* The 30 pm/h vector we assumed has 18 pm/h of vertical drift, and that part drives the run report's "even 30 pm/h needs tracking", in runs of 4 minutes and more. With 30 pm/h all along +y and no tracking, step and wait's longest run (2,019 s) reads 0.057 Hz, against 0.047 tracked and 0.111 for the full vector untracked. The 60× drift energy gain of 4.9 times is limited by the simulator's frame: the corner columns measured last end up as much as 10.5 Å from where they were asked. Without them it is 3.8 times.
7. *What some cases cannot show.* Changing the PLL gains moves the fitted methods by a median of 0.024 meV (at most 1.14 meV, one fitted 0.25 s run); only step and wait feels the loop. In our noise model step and wait reads white thermal noise only, with no detector noise and no filtering by the loop, so the sensor cases cannot test it: its runs there equal the simulator default's. We derived the readout noise of TipVoxel's PI loop and checked it against a 400 s time-domain simulation of the loop (within 0.7% for 10 ms reads and 1.9% for reads up to 100 ms); an independent state-space calculation gives the same values. With the detector noise that passes through the loop added, a 10 ms read becomes noisier with the published Q (31 to 47 mHz), the noisy sensor (56 to 121 mHz) and the fast PLL (56 to 81 mHz). It changes little with the simulator default (56 to 50 mHz) and becomes quieter with the quiet sensor (56 to 29 mHz) and the slow PLL (56 to 31 mHz). The gains are therefore not lower bounds for every sensor: they would rise for the published Q and the noisy sensor and probably fall for the quiet sensor and the slow PLL. The benchmark was not rerun with this readout, so the measured gains are unchanged and the size of each change is not established.
8. *Error bars.* Frequency-shift 95% bars cover 94-98% at the median run (lowest 86%) in the 11 cases with tracking or no drift. The lateral model's energy bars cover 100% at the median run and at least 98.5% in every one of these runs, so they are too wide: their σ is about 2.5 times the rms error (5.6 against 2.2 meV on the real volume, 4.1 against 1.7 on the generated ones), so a 95% bar is about 5 times it. Since the substrate fix their substrate part is no longer too narrow. The substrate curve's error falls within 1.96 σ in 100% of the 104 runs of point 5's table (95% expected), against 3% of the real-volume runs and 0% of the generated ones before. If anything it is now too wide (a stated 1.15 meV against a run-to-run spread of 0.68 meV on the real volume). The extra columns still carry a mean bias of about +0.6 meV from the column fit at 7.5-10 Å (+0.61 real, +0.66 generated, about half a σ), which the bars do not include. What keeps the bars too wide is the field term, which counts the white scatter in full. Before the fix they fell to 87% and 89% on the sphere and pyramid generated volumes at 1 Å / 0.5 s (means over three seeds), partly in runs computed on the Linux machine; coverage differs by up to 2 points between the two platforms.
9. *Seeds.* Near 163 s the lateral model's energy moves by up to 1.3 meV between seeds: fast PLL 2.1 / 2.3 / 3.4, simulator default 2.1 / 2.4 / 3.3, pyramid with tail 1.9 / 1.9 / 2.9 meV. Seed 1's 69% and 76% energy-bar coverage on the sphere and pyramid at 1 Å / 0.5 s came from the substrate curve's bias; after the fix every seed covers at least 99.7% there. The conclusions above use the means over three seeds, except where point 5 says otherwise.
10. *Fixed along the way.*
    - On Linux the worker processes each started 28 math threads; they are now started fresh, with one math thread each.
    - macOS `._*` files crashed `load_records`; they are now skipped.
    - The best-against-best staircase changed the Gate 2 energy numbers ("What piece 6 showed").
    - Six new "published Q" runs had leaked into the standard report; it is now filtered.
    - `check_benchmark.py` passes on the final code ("RESULT: all checks passed", 42 ok lines, on the Linux machine). Existing run keys are unchanged.
    - After the substrate fix both checks pass again on this Mac (16 Dec, 22:21-22:24): `check_benchmark.py` with 42 ok lines, and `check_lateral_model.py`. The latter changed with the fix: it now fails if any cached lateral-model run uses the old curve, it rebuilds the 163 s run from its saved columns, and its comparisons read only the standard and model suites' seed-1 runs. Without that last filter it had failed 4 lines since the robustness runs were cached, before and after the fix.
    - `benchmark.rescore` now keeps each run's `substrate_part_mev`. For the lateral model, `substrate_part_mev` in `robustness_summary.json` now averages seeds 1-3; for fitted columns and step and wait it still averages seeds 2-3, because most of their seed-1 runs were scored before the field existed.

**What the apex-tail test showed.** 16 Dec. For piece 9 and the summary. It replaces point 2 of "What piece 8 showed". Apex values are medians and deepest pixels over reference.npz's molecule mask (below −20 meV).

1. *If the apex keeps its r⁻⁶ tail, the plan's split comes out too shallow, in proportion to the tail.* Twins whose apex Lennard-Jones keeps a fraction α of its tail (α = 0: the switched-off twins; α = 1: plain Lennard-Jones, `twin_pyramid_tail`), split noise-free at the closest plane:

   | α | 0 | 0.25 | 0.5 | 0.75 | 1 |
   |---|---|---|---|---|---|
   | pyramid twin, apex error (meV rms) | 4.9 | 11.3 | 23.4 | 36.2 | 49.7 |
   | sphere twin, apex error (meV rms) | 0.0 | 11.2 | 23.3 | 37.2 | 51.9 |

   With any tail the error is a bias towards shallow (+9 to +44 meV on average); at α = 0 the pyramid's 4.9 meV is the tip shape's error. On the pyramid the fit does not get worse (χ² 1,229 with the full tail against 1,267 without, noise-free at 0.04 Hz), so χ² cannot see the failure there; on the sphere body it can (χ² +25 at α 0.5, +73 at α 1). A CO's own dispersion, from free-atom C6 values, is α ≈ 0.7-0.9 in these units, more with metal behind it. So for a real CO tip the split's apex should be off by at least 35-45 meV rms, about 28-38 meV too shallow on average.
2. *On the real volume the plan's split finds no tip body.* The molecule is placed from the current at (9.939, 9.961) Å, 26.90°. In the 3-7.5 Å window the sphere shrinks to its 0.2 Å lower bound from every start, and in 13 of 16 independent pixel sub-grids. It becomes a point r⁻⁶ source 0.6 Å from the apex axis, K = 81.6 eV Å⁶, 3.95 Å above the molecule plane at the closest plane, with χ²/dof 1.41. Holding R at 4 Å costs χ² +418, at 6 Å +1,129. The point takes 171% of the mean molecule-specific energy at the closest plane, so the apex left over has no attraction: median +6 meV, deepest −5 meV at the force minimum (+42 at the closest plane). A tip-body offset that drifts linearly with height (two more parameters) lowers χ² by only 37 and leaves the median apex unchanged. Piece 8's "30-45 meV left for the apex" is withdrawn: it assumed a sphere-like body, which these data reject.
3. *With unit element weights the data carry a strong on-axis r⁻⁶ term, but χ² cannot say whose it is.* Adding an on-axis r⁻⁶ point at a free gap g lowers χ² by 1,258 (threshold 11.8; 727-1,343 over the 16 sub-grids), with C6 = 48 ± 5 eV Å⁶ and g = 3.5 ± 0.1 Å over the sub-grids (the linearised errors are 2.5 times too small). The fit also needs a weak second attractor 5-8 Å off the axis, on its offset bound: a double or one-sided tip. Given more freedom that body pushes C6 to 61-66 eV Å⁶; boxed within 2 Å of the axis it costs χ² +576 and C6 halves to 23. Whether the on-axis point is apex or tip body is the same model to 10⁻⁸, so the split between them is set by assumption only. Apex at the force minimum:

   | Assumption | Median (meV) | Deepest (meV) |
   |---|---|---|
   | the whole point is tip body (no CO dispersion above 3 Å; no real CO does that) | +10 | −3 |
   | a CO of free-atom strength (25-35 eV Å⁶) at g 3.1-3.4 Å, with a metal point behind it as tip body (see below) | −15 to −29 | −33 to −58 |
   | the whole point is apex (a CO 1.7-2.2 times a free CO molecule's 29.4 eV Å⁶) | −34 | −67 |
   | for scale: the molecule-specific energy, which no apex can exceed | −43 | −87 |

   - With freer tip bodies the third row becomes −35 to −36 / −70 to −73.
   - The second row is the 5 of 12 grid fits (CO 25-35 eV Å⁶ at g 2.8-3.7 Å) that come within 185 of the tail fit's χ², one sub-grid spread of (b); two are below it. Within 11.8, 3 of 12 remain: −23 to −29 / −47 to −58.
   - The size of (b) depends on the point's element weights: 0 to 1,258 over the study's weightings. With free-atom weights and the free atom's Co (2.6 times C) it is 0, and no two-source solution beats the plain split. The data prefer H about as strong as C and a light centre, which is not the footprint of free-atom dispersion. When the point does win, the apex hardly moves (−33 to −34 meV median).
   - The tail form needs an accurate placement. Moving the molecule 0.2 Å costs χ² +5 to +226. At the placement from the 2 Å plane (0.42 Å away) the tail term collapses: C6 5 eV Å⁶, (b) 277, apex median −14 meV at the closest plane against −42. The placement must come from the lowest planes.
   - g ≈ 3.5 Å is where a CO's oxygen would sit, but the absolute height is unknown, so that is a prior, not a test.
4. *Score at the force minimum, not at the closest plane.* On the real data the molecule-specific force minimum lies 0.72 Å above the closest plane at the median pixel, and above it on 73% of the molecule's pixels (twins: 0-0.2 Å). Below it the CO tilts and the subtracted point's energy grows steeply (the tail-term point: −46 meV at the force minimum, −101 at the closest plane), so closest-plane apex numbers mostly measure that extrapolation.
5. *The paper's "less than 160 meV", the organizers' 47 / 94 meV and the "pockets strongest, outer H weakest" pattern cannot test the split.* All three describe the whole molecule-specific interaction, tip body included: the paper applies no tip-body correction and the organizers' pipeline subtracts only the corner force. Our molecule-specific energy is of the same size (force minimum −43 median, −87 deepest; closest plane −54 / −106). Any split that removes a weak, smooth term keeps its pattern: at the closest plane the tail-term apex is 0.79 × the molecule-specific energy + 1 meV, r = 0.90. Part C step 5's agreement check is therefore no check; these numbers only bound the apex depth from above.
6. *Gate 3 as written is not met, even with no tail at all.* All on the pyramid twin. The first three bullets are the null calibration (α = 0, 20 seeds under each of two noise models: white, and correlated between heights); the last two come from the twin sweep (5 seeds, white noise at the real level).
   - At the force minimum, where Gate 3 is scored, the study's 'accepted' band covers 89.0% and 88.2% of the molecule's pixels on average (lowest 67% and 61%). At the closest plane it covers 89.7% and 89.2%, reaches 95% in 2 of the 40 draws and covers every pixel in none.
   - The misses are small and mostly on the molecule's rim (71-78% of them): 8.1-9.4 meV more half-width would cover every pixel in every draw. Such a floor could only be calibrated on this same twin, so it would not be a validation.
   - The 'bracket' band (fixed tails added) reaches 95% in 22 of the 40 draws and every pixel in 6 (closest plane), but its tail coverage on the twins is in-sample: its grid of C6 and g contains the twins' own values. On the real data it accepts every fixed tail, and every band is 246 meV wide.
   - With a tail the 'accepted' band fails outright: 54 / 24 / 12% of the pyramid's pixels at α 0.5 / 0.75 / 1.
   - The plan's own band (step 6 read literally, windows from 2 Å included) is useless on the twins. At α 0-0.25 every 2 Å window collapses and misses the apex by 300-370 meV; with a strong tail (α 0.5-1) it narrows to 43-66 meV under the real noise but covers only 13-55% of the pyramid's pixels (16-87% of the sphere's).
7. *Telling a tail from no tail.*
   - (b), the χ² drop from the free-g tail term against 11.8, fired on none of 80 tail-free sphere draws (95% upper limit 4%), though its largest null value under height-correlated noise, 11.1, is close to the threshold. It finds the sphere's tail from α = 0.25 but the pyramid's only from α = 0.75 (5 seeds each). It shows that an on-axis term fits better with unit weights, not how strong the tail is (point 3).
   - (a), the window-start test divided by max(1, χ²/dof on 5-7.5 Å), against 22. The threshold was set just below the largest of 60 height-correlated null draws (22.1; 95th percentile 19.8), which are about 40 independent noise draws because the two twins share seeds, so its false-positive rate has not been measured out of sample. It detects 4-5 of 5 pyramid draws at α ≥ 0.5 (the sphere 2 of 5 at α 0.5). Real value 26.5, 1.2 times the largest null value.
   - (a′) (a Hausman test) and (c) (lateral sharpness) are useless.
   - The tail-term fit is not a fix. Where there is a tail it halves the error on the sphere and cuts it to 0.7-0.15 of the plain split's on the pyramid at α 0.5-1, but does nothing on the pyramid at α 0.25 or with a weaker body (the matched case). It leaves 5-27 meV rms (up to 46 meV at single pixels), gets C6 up to 4.6 times too large (pyramid) or 8-9 times too small (sphere), and adds noise when there is no tail.
8. *What piece 9 should do* (the study's recommendation after review). Fit both the plain split and the tail form (sphere plus an on-axis point with free g). Report the apex as the labelled assumptions of point 3, at the force minimum first and the closest plane second, with the 0.72 Å offset stated. The plain split's apex is only the shallow end, never the central estimate. The labelled values carry the tail term's own model error on the twins, 5-27 meV rms (up to 46 meV at single pixels), on top of their spread. Say plainly that no band is validated and Gate 3 is not met, and do not show the study's bands as the error bar. Report (b) and (a). Do not cite the paper, the organizers' numbers or the pattern as support for any split.
9. *Not done, and why the rates above are optimistic for piece 9.*
   - No twin in the real regime: an on-axis r⁻⁶ source of about 50 eV Å⁶ at about 3.5 Å shared between a CO and the metal behind it, a weak body 5-8 Å off the axis, and noise as the real file has it.
   - Both twin noise models are white across the surface; the real file's noise is correlated across the surface and 1.2-1.3 times the pixel-noise estimate above 6 Å.
   - The study fit the full stored volume and took the molecule-specific energy as exact. Piece 9 now also fits lateral-model runs (163 s and 578 s), whose columns have correlated errors and whose energy has its own error of 1.6-3.3 meV (means over three seeds on the real volume: 2.6 at 163 s and 1.9 at 578 s; "What piece 9 showed", point 4).
   - The twins used their true placement, their noisy fits started from the noise-free optima, seeds 0-4 of the null calibration are the twin sweep's own, and the rates with a tail rest on 5 seeds per level.
   - Only spheres and points were tried for the body. The CO and metal are unit-weight points at one height each, with approximate free-atom C6. The reference's own noise (about 1-2 meV) is not propagated.
10. *Cost and reproducibility.* The twin sweep takes 41-49 minutes with four workers (0.9-1.0 GB each); the real part 8-9 minutes and the null calibration 7-9 minutes, at most 1.1 GB. Two full twin runs agree to every printed digit, and two runs each of the real and null parts agree in every saved value.

**What piece 8 showed.** For pieces 9 and 10, and for the summary.

1. *The plan's split assumes the apex is gone by 3 Å; plain Lennard-Jones is not.* In the first version of the twins the apex's r⁻⁶ tail outweighed the tip body in the 3-7.5 Å window up to about 5 Å (0.34 against 0.16 Hz of contrast at 3 Å, 0.064 against 0.050 at 5 Å). The plan's split, done noise-free, then put about 60 meV of the apex into the tip body, whatever the tip shape. Three independent reviews found this; the build's own check could not see it. The twins now switch each apex pair off smoothly between 3.5 and 6.5 Å, so the apex is zero from 3.2 Å and the twins obey the premise. A narrower switch made the columns rougher than real ones. Preset `pyramid_tail` keeps the tail; it has since been generated and the premise tested (see "What the apex-tail test showed"). On the twins a CO-strength tail puts the split 35-45 meV rms off. The real data reject a sphere-like body. Whether the real apex reaches above 3 Å cannot be told from the data.
2. *Withdrawn by the apex-tail test (its points 2 and 5): the real data reject the sphere-like body this prediction assumed, and the comparison set an apex against a molecule-specific well depth.* Kept for the record. *What this implies for the real data.* With no apex signal above 3 Å, any sphere-like tip body that gives 0.30-0.35 Hz of contrast at 3 Å carries 60-76 meV of energy contrast at the closest plane, for any radius (4-20 Å) and gap (5-10 Å). The real volume has 0.25-0.65 Hz at 3 Å and −106 meV of molecule-specific energy at its deepest. So on the real data the split will give most of the molecule-specific energy to the tip body and leave about 30-45 meV for the apex, below the 50-160 meV the paper reports, unless the real apex reaches above 3 Å. This must be shown, not hidden, when the split is presented.
3. *What Gate 3 asks.* Noise-free, the plan's split recovers the sphere twin exactly (C, R and h0) and misses the pyramid twin's apex by 4.9 meV rms (9.4 max) at the closest plane, 4.7 of it from the tip's shape alone. That is 8 times the substrate tilt left in the reference (0.6 meV). Piece 9 reports no band: on this twin the truth lies inside the range of its hypotheses on 0% of pixels ("What piece 9 showed", point 5; apex-tail test point 6: the study's bands do not cover it either). Per pixel the sphere's misfit in the window is 0.010 Hz, below the 0.04 Hz noise; pooled over the window it is detectable (χ² about 1,100-1,270 over 16,875 values).
4. *The real file is a cubic spline between its 38 planes, not linear.* Its columns sit 2-7 × 10⁻⁴ Hz from a not-a-knot spline through the planes and 4-6 × 10⁻³ Hz from straight lines. The twins' optional `plane_interpolation` and `pixel_noise` follow the spline. The noise they add, measured with the reference's own estimator, is 0.92-0.98 of the real file's.
5. *Traps.*
   - Score piece 9 against `Truth` part `"apex_total"` (apex plus dipole) in reference.py's convention (zero at 10 Å, corners subtracted).
   - The check's split uses the true molecule placement; piece 9 must find it from the current.
   - `benchmark.py` calls `Reference.get()`, which pointed at a twin would overwrite `data/derived/reference.npz`; piece 10 must use `Reference.build(twin_path)`.
   - The twins are noise-free unless generated with `--pixel-noise`.
   - Their absolute numbers differ from the real volume: deepest molecule-specific energy −125 and −133 meV against −106; the pyramid's corner squares differ by 0.19 Hz against 0.07.
6. *Cost.* Each twin is about 250 MB plus a 110-155 MB truth file and takes 25-40 s and 1.5 GB of memory to generate; the two use 730 MB. The `.h5` files use the real file's shuffle filter, which halved them.

**What piece 7 showed.** For the summary and for pieces 9 and 10.

1. *The headline.* Fitted columns combined by the lateral model reach 2.6 meV in 163 s on a 1 Å grid, 2.1 meV in 261 s on the same grid and 1.9 meV in 580 s on a 0.5 Å grid (simulator defaults, means over three seeds, after the substrate fix of 16 Dec; robustness sweep point 5). That compares with the organizers' 5.8 meV from the full volume and the real experiment's 19 hours. Seed 1 alone, the set on which the fix was chosen, gives 2.1 meV at 163 s and 1.7 meV at 969 s. At equal time the energy error is below that of interpolated columns in 14 of 14 runs; in the standard case it is about half or less (1.5-2.7 against 3.9-5.5 meV over its 8 runs, seed 1). *Robustness sweep, 16 Dec:* over 11 cases and three seeds, fitted columns' energy error at equal time is 2.0-2.9 times the lateral model's (median per case) and never below 1. In frequency shift the per-case median is 1.1-1.5, and one run falls below 1: the lateral model's 0.5 Å run with the noisy sensor (0.91). The lateral model stays below 5.8 meV near 163 s in all 8 real-volume cases with drift tracking or no drift. On the generated volumes it is not below their own pipeline at 163 s but is at 261 s (point 5 there). Before the fix the 163 s headline was 2.4 meV on seed 1 and 2.5 as a mean of three seeds; the fix does not help at that setting.
2. *First version lost on frequency shift on the 1 A grid* (9 of 14 runs won both quantities). The cause: below about 1 A the 1 A grid is too coarse, the smooth field cannot follow the structure, and the fit put it in the scatter (0.19 Hz at the closest plane, against 0.03-0.06 Hz of column noise) and threw it away even 0.1 A from a measured column. Fixed by `fine_structure`: the share of each residual that is real structure, (white - floor) / (white + noise), with the floor the scatter left high up where the field is resolved, is interpolated back near the columns. Offline on the 1 A grid: 0.058 to 0.050 Hz, energy unchanged. On the simulator: 13 of 14 runs now win both quantities. Recovering the whole residual, without the floor, gained as much in frequency shift but raised the energy error by 40-90%.
3. *The one run that still loses* (noisy sensor, 0.5 A grid, 0.25 s columns: 0.067 against 0.059 Hz; energy still wins, 3.0 against 5.6 meV, 4.5 before the substrate fix) loses in the 1-3 A band to a bias that every column shares: +0.03 Hz at 1.0-1.4 A and -0.03 Hz at 2.0-2.3 A in the standard case, +/-0.055 Hz with the noisy sensor and 0.25 s columns, measured from the saved columns against the stored volume. No lateral model can average away a bias common to all columns. It comes from the 24-function column basis, which cannot follow the curve's knee near 1-2 A; it is not the smoothing weight: cutting the fit's smoothing to 0.1 or 0.01 of the cross-validated choice lowered the 1-3 A bias a little, raised everything else and broke the error bars (coverage 67-87%), so it was not adopted. Interpolated columns carry the same bias; their best run at that time used 1 s columns, which have a third of it.
4. *Adaptive placement does not pay* (`study_adaptive_placement.py`): 28% less time for 36% more energy error. The energy needs many positions everywhere over the molecule to average out pixel-scale noise. What wins is the model on a uniform grid of short columns.
5. *Columns of different heights (tiers) gain nothing on the simulator* (check part 3): a short 0-1.5 A column is no more efficient below 1 A than a full one. The tiers survive as a diagnostic: from the columns alone, a 2 A grid is too coarse below 0.7-1.4 A and a 1 A grid below 0.2-1.0 A, matching the check table.
6. *Benchmark speed.* A run alone costs about 0.13 s of computing per column; the first model suite took 4.7 hours because five processes, each holding the 1 GB volume, swapped on 16 GB. With three processes and one math thread each the 14-run suite takes 9 minutes. Runs now save their columns (`<key>.npz`), and `benchmark.py --rescore` scores them again after a change to how columns are combined, without the simulator.

**What piece 6 showed. Gate 2: met; the predicted speed-up is met only at Q 10,000 and roughly for the noisy sensor (point 1).** On the same grid at equal error, fitted columns are faster than step and wait in every case and for both quantities. That holds in the three standard cases and in all 11 robustness cases with tracking or no drift (robustness sweep point 3). The error-against-time figure exists (`figures/gate2_error_vs_time.png`, and `..._cases.png` for the three noise cases).

1. *How much faster, at equal error on the same grid.* Step and wait was given its best wait (50 ms) and, in our noise model, reads white thermal noise only. With the detector noise that passes through the PLL added (robustness sweep point 7), its 10 ms read noise rises with the published Q (31 to 47 mHz) and the noisy sensor (56 to 121 mHz), changes little with the simulator default (56 to 50 mHz) and falls with the quiet sensor (56 to 29 mHz). So these numbers lean towards step and wait for the published Q and the noisy sensor, but they are not lower bounds for every sensor.

   | Case | Frequency shift (plain against plain / best against best) | Energy (best against best) | Plan's prediction |
   |---|---|---|---|
   | Simulator default, Q 3,000 | 3.8 / 3.8 times | 3.1 times | about 8 |
   | Published Q, 10,000 | 3.4 / 3.4 times | 5.0 times | about 4 |
   | Noisy sensor, 62 fm/√Hz | 1.7 / 2.1 times | 1.8 times | about 2 |

   *Corrected 16 Dec by the robustness sweep's review.* The energy column read 3.7 / 5.6 / 2.4 until then. Plain and weighted step and wait take the same time to 10⁻¹⁰ s, and a rounding difference turned step and wait's best-against-best front into a staircase. Each variant is now interpolated along its own runs (`benchmark.py`, `family_time_to_reach`). The prediction holds at Q 10,000 and roughly for the noisy sensor. At the simulator's Q we get less than half of what we predicted: that prediction compared against a PLL read at face value during a glide, and a well-tuned step and wait is a stronger baseline than that. These are seed 1 on all three grids. On the 1 Å grid with three seeds (robustness sweep point 3) the same three cases give 2.8 / 3.2 / 2.0 times in frequency shift and 2.4 / 4.9 / 1.8 times in energy, about a third of the prediction at the simulator's Q. The summary must quote one set and name it.
2. *Where a column spends its time matters as much as how it is read.* A plain descent spends 67% of its time below 1 Å; the energy weights each height by the height. Giving half of the time in proportion to height halves the energy noise per column (worth four times the acquisition time) at 1.65 times more frequency-shift noise below 1 Å. Both methods were given this option ("weighted").
3. *Against the organizers' pipeline (5.8 meV with the full volume):* weighted fitted columns get below it in 129 s on a 2 Å grid; step and wait needs 565 s.
4. *A fault found and fixed in the column move.* In fast ascents the stage was still up to 4 Å below its command when the glide ended, so the top of the curve was extrapolated, with errors up to 40 Hz in about 1% of columns. Ascents now hold at the top until the stage has arrived, and descents start with a short hold. Error above 3 Å for 0.25 s columns fell from 0.37 to 0.06 Hz rms.
5. *Plain interpolation has floors that time does not lower:* 0.037 Hz and about 4 to 7 meV, even after 30 minutes on the 0.5 Å grid. Lowering them is piece 7.
6. *Error bars* cover 96% at the median run, 86% at the worst (long dwells on the 1 Å grid, whose positions fall between stored pixels).

**What piece 5 showed.** For the benchmark (piece 6).

1. *Interface.* `policy.run(instrument, lattice)` returns an `Estimate`: frequency shift and error bars on the lattice, the substrate curve, the positions measured, time on both counts, and the number of calls. `policy.expected_time_s(...)` predicts the time to 1%, so budgets can be set before running.
2. *Step and wait needs 50 ms of waiting, not 100.* The reading's error against the truth for waits of 0 / 20 / 50 / 100 ms is 0.23 / 0.08 / 0.033 / 0.030 Hz, against a stated noise of 0.031 Hz. A point then costs 81 ms. The benchmark must give the baseline its best wait, or the comparison flatters us.
3. *On the same 2 Å grid both methods score what the grid allows* (0.162 and 0.161 Hz; exact values give 0.158), and step and wait takes 7.0 times as long at its default wait (about 4.5 times at its best).
4. *In energy, a 0.5 s column is not enough.* On that grid fitted columns give 9.8 meV in 70 s and step and wait 7.0 meV in 491 s; exact values give 7.3. The difference is noise above 3 Å (0.055 against 0.036 Hz), which the double integral weights most. So the comparison has to be made at equal time, with longer columns, and the real remedy is the tiers of piece 7: few, long measurements of the upper heights, pooled across the surface.
5. *Error bars.* Measurement noise plus a cross-validated term (each column predicted from its neighbours). Coverage is 90-97% for grids of 0.5, 1 and 2 Å, with and without noise. The term is one number per height, so it is too wide over bare gold and about right over the molecule.
6. *Computing cost.* Fitted columns on a 1 Å grid: 242 s of acquisition, 38 s of computing. Step and wait on a 0.5 Å grid: about 1.9 hours of acquisition, about 8 minutes of computing.

**What piece 4 showed.** Four things the later pieces must use.

1. *The reference is fixed by the data.* Changing the basis size or the smoothing over eight orders of magnitude moves the energy by 0.01 meV. At the current maximum it is −95.3 meV; the deepest site is −105.8 meV at (8.9, 8.1); the substrate is −862 meV at the closest plane. Moving the upper limit from 10 Å to 12.5 or 15 Å changes it by 1 meV.
2. *Sader-Jarvis is 6% shallow on the real data too*, and it is Sader-Jarvis that is wrong: pushed back through the measurement formula, the exact conversion reproduces the stored curves to 0.001 Hz and the Sader-Jarvis force only to 0.18 Hz.
3. *Accuracy baseline.* The organizers' pipeline on the full volume differs from the reference by 5.8 meV rms over the molecule (3.8 meV from the method, the rest from integrating above 10 Å). A method that reaches about 6 meV with a fraction of the data matches the published processing of all of it. Their fitted equilibrium energy has a median of 47 meV and a maximum of 94 meV, with exponent 4.2.
4. *The stored volume has its own pixel noise, about 0.02 Hz, and it sets two floors.* In frequency shift no method that skips pixels can score below about 0.03 Hz, so the score also reports the error against the smoothed values. In energy, exact values on a 0.5 Å grid, interpolated, still score 5.6 meV, because each column carries its pixel's noise through the double integral; pooling the heights above 1 Å over 1.5 Å brings the same samples to 2.1 meV. Longer dwell cannot lower this floor, only lateral pooling can. So the simple policies of piece 5 will level off near 6 meV, and piece 7 is what gets below the organizers' baseline.

**What piece 3 showed.** The energy error of a single 0.5 s column (5-13 meV) comes mostly from the noisy upper heights, because energy is a double integral from the top down. So the upper tiers must be pooled across the surface before conversion, which is what part B does. This is now a requirement on piece 7, not an option.

**To build.** All files go in `ps35/`. Each has a `check_*.py` script that prints pass or fail, and a piece is done only when its check passes.

| # | File | What it does | Needs | Done when |
|---|---|---|---|---|
| 11 | Notebook, README, summary, video | The submission | all | Notebook runs top to bottom on a clean checkout |

**Order and timing (IST).** Pieces on the same line are independent and are built in parallel.

| By | Build | Result |
|---|---|---|
| done | 1 to 8 and drift | One column converted and checked on a test well; drift measured and corrected; reference PES and scores; baseline policies; **Gate 2** benchmark and figure; lateral model, 2.6 meV in 163 s (mean of three seeds); two synthetic twins (16 Dec, 11:20, ahead of the 17 Dec 08:00 target); the tail twin `twin_pyramid_tail` and the apex-tail test (16 Dec, 17:30) |
| done, 16 Dec 18:35 | robustness sweep | 14 cases including the three generated volumes, three seeds, every result copied back and checked |
| done, 16 Dec 22:24 | substrate fix | The lateral model's substrate curve from the extra corner columns; 131 lateral-model runs rescored on this Mac; reports, figures and the lateral-model and benchmark checks redone by 22:24, piece 9's check rerun by 23:11 (robustness sweep point 5) |
| done, 16 Dec 23:11 | 9 (redesigned 16 Dec; target was 17 Dec 18:00) | The apex under five labelled hypotheses with separate error components; Gate 3 as written is not met and is reported, not passed ("What piece 9 showed") |
| done, 17 Dec 02:15 | 10 (target was 17 Dec 23:59) | The benchmark as an environment; 11 runs reproduce the benchmark exactly; three reviews, every finding fixed ("What piece 10 showed") |
| done, 17 Dec 15:05 | options for other systems | Six changes, each an option or acting only where the old code failed: Q from height steps or a ring-down value where lateral contrast is too weak, a relative or given molecule mask, sizes in Å, any substrate region, placement for any n-fold molecule, other geometries in the twins, files without 'spring_constant'. CoPc results unchanged bit for bit; every check passes again, and `check_generality.py` passes 53 checks on four generated volumes ("What the options for other systems showed") |
| 18 Dec, 02:00-08:00 | 11 | Figures frozen, notebook, summary, video; submit 08:30 |

**If something slips.** If the layer misses its accuracy target, lengthen the descents; nothing downstream depends on the speed. Gate 3 as written has already failed (apex-tail test point 6; piece 9 point 5). Do not present any band as the apex's error bar; piece 9 presents the apex as labelled hypotheses with separate errors. Cut order when short of time: the RL experiment, then the environment (piece 10). The robustness sweep and the generated-volume runs are done (16 Dec); the active rule was dropped (piece 7 point 4). Pieces 1-6 alone are a complete submission.

**Decided: the lateral model's substrate curve** (robustness sweep point 5). Since 16 Dec it is taken from the 36 extra corner columns. The 131 lateral-model runs were rescored on this Mac in about 3 minutes.

**Stretch, only if piece 10 finishes early** (it finished on 17 Dec at 02:15). One small learning experiment in the environment, on generated volumes so it cannot memorise the real one. It would have been reported as an experiment, not as the method. It was not run: 17 Dec went to the feasibility tests, the options for other systems and the README, and piece 11 is the only step left.

## 8. How pieces are built

- **Decisions, designs, reviews and acceptance** come first. Every piece is reviewed against its "done when" before the next one starts on top of it.
- **Building and testing** go one piece at a time, each given the file's purpose, its inputs, and its check.
- **Simple tasks** (figure formatting, README text, tidying) come last.
- Three tracks run in parallel: instrument (1, 2), physics (3, 4, 8, 9), and sampling and evaluation (5, 6, 7, 10).

## 9. Working assumptions and open questions

Seven questions can only be settled by the organizers (the seventh was added after the apex-tail test). Until they answer, we work under the six assumptions below. Each follows from how the instrument works, from a published number, or from a property of the mathematics, and the numerical claims were checked with our own code.

**How the measurement works: the facts the assumptions rest on.**

- *A stiff sensor with a small swing.* The quartz sensor (2080 N/m) oscillates with a 40 pm amplitude. The tip-sample force gradient acts as a small extra spring, and the resonance shifts in proportion. The largest gradient in our data is about 1 N/m, 0.05% of the sensor's stiffness, so first-order theory holds and the tip cannot snap into contact.
- *The shift is the force averaged over the swing.* The frequency shift at a height depends on the force between that height and 0.8 Å above it, and the relation is linear. For a force varying sinusoidally with height the response is proportional to the Bessel function J1(2π·amplitude / wavelength). For slow variations this is the familiar force-gradient rule. At a 1 Å wavelength the response has fallen to 39% of that rule, and at 0.66 Å and 0.36 Å it is zero: the measurement is blind to those.
- *Some things produce no shift at all.* A constant force gives none, so a constant plus a term linear in height can be added to the potential without changing the data.
- *Three noise sources* (Giessibl, Rev. Sci. Instrum. 90, 011101 (2019)): thermal motion of the sensor and oscillator noise, both constant in frequency, and detector noise, which rises with frequency and so grows as bandwidth^1.5.
- *Height is relative.* Zero is the closest plane measured, where their tunneling current saturated. Whether a height names the middle of the swing or its lowest point only shifts the axis by 0.4 Å.

**1. Noise: three physical sources with published parameters, no free bandwidth.**

- Noise has to be added. Without it the shortest acquisition time is zero and the problem has no answer.
- Parameters: 5 K; detector noise 22 fm/√Hz, the "standard" value at 4 K in Giessibl's review (reported range 16-62); Q of 10,000 from the group's papers, with the simulator's 3,000 as a variant.
- Resulting densities: thermal 4.3 mHz/√Hz and oscillator 1.1 mHz/√Hz at Q = 10,000 (7.9 and 3.7 at Q = 3,000). Detector noise dominates above about 6 Hz.
- Where each source enters: detector noise on the phase and amplitude readings, thermal noise on the frequency, and none added for the oscillator term, which appears by itself (part A).
- Three independent checks agree on a bandwidth near 20 Hz for the experiment. These noise sources give the file's 0.04 Hz at 18 Hz. A filter matched to the group's 6.9 ms pixel time has 23 Hz. Their scan speed of 10 Å/s over 0.5 Å features modulates the signal at 20 Hz.
- So we read 0.04 Hz as the raw noise of one pixel. It is also the cautious reading: if the figure was taken after smoothing, we are faster than we claim.
- Built and checked. A 10 Å column reaches 0.04 Hz in about 0.35 s, roughly 4 times faster than reading the PLL at face value; with the simulator's default Q it is 0.5 s and roughly 8 times.

**2. Time: the simulator's definition, with lateral moves that settle like vertical ones.**

- Official time is the cumulative dwell, as TipVoxel's documentation states. `reset` is called once, as the initial approach.
- The group's 10 Å/s scan speed is a bandwidth limit, not a mechanical one: it is the speed at which 0.5 Å features modulate at 20 Hz. Our noise model already imposes that limit on continuous passes, so no separate speed limit is added there.
- A jump between positions is different. The simulator makes it instantaneous and says it omits lateral settling. A scanner is a linear system, so we assume the lateral stage settles like the vertical one, with the same 15 ms time constant whatever the distance. Each jump is charged three time constants, 45 ms, before its data count.
- Positions are visited in nearest-neighbour order. Both times are reported: the simulator's and the one with the settling charge.
- Built: the instrument layer holds for the settling time after every jump and counts it separately, so one run gives both times. Within a pass, neighbours visited slower than 20 Å/s count as continuous scanning.

**3. Evaluation: assume other volumes and unknown settings.**

- Assuming the stricter case costs little and is safe under either answer.
- Nothing from the audit is hard-coded. The molecule is found from the survey and the tiers from the data. Since 17 Dec the CoPc values that were fixed in the code (the −20 meV molecule mask, the 5- and 10-pixel kernel and corners, four-fold placement, four bare corners, a stored stiffness) are defaults with options for other systems, checked end to end on generated volumes (`check_generality.py`); `decompose.py` and `study_apex_tail.py` remain CoPc-specific.
- Q and the stage time constant are measured from the readings, as described under "Calibrate, do not peek" in part A. Built and checked: within 2-5% and 1.4% for three different sets of true settings.

**4. Reference: none exists outside the data, so we define it.**

- The dataset states that it includes no force or potential map, and nothing is published for gold.
- Total potential: the data fix it except for two things the measurement cannot see. One is the constant-plus-linear term, settled by assumption 5. The other is structure near the blind wavelengths (0.66 Å and shorter), which any conversion has to regularise. We take the smoothest potential consistent with the data. With only 38 measured planes, nothing finer is in the data anyway.
- Split: one channel cannot fix it, since any smooth function can be moved between terms. We define the substrate term as the part independent of lateral position, the tip-body term as the sphere-atom form, and the apex term as the remainder.
- The split is scored on synthetic volumes. *Corrected by the apex-tail test (section 7, points 2-6):* the real data reject the sphere-atom form for the tip body, and they cannot say how much of the on-axis r⁻⁶ source they show is apex. No band is validated, and Gate 3 as written is not met. The organizers' pipeline and their silver results describe the whole molecule-specific interaction, so they bound the apex depth from above but cannot test a split. Piece 9 reports the apex on the real data under five labelled hypotheses. The spread of (i)-(iv), a median of 46 meV per pixel at the force minimum, is far larger than the statistical, placement and acquisition errors on the real data (about 1, at most 1.3, and 2.3-7.7 meV per pixel over three seeds; the plain split on fast runs excepted, which reaches 25 meV). The model error measured on the tail twin is of the same order: up to 29 meV rms for (iv) and 37-50 for (i) (section 7, "What piece 9 showed").

**5. Baseline: zero of energy and force at the top of the measured range.**

- The frequency shift is taken as given in the file. By their own definition f0 is the frequency far from the surface.
- We integrate to 30 Å only, which sets energy and force to zero there.
- What this leaves out is exactly the invisible constant-plus-linear term, and it is the same at every lateral position (the lateral spread at 25 Å is 0.001 Hz). It belongs to the substrate term alone and cancels exactly in the molecule-specific parts.
- A reference at infinity is not available even in principle. The experiment ran at 1 mV bias, so any contact potential difference between tip and gold leaves an electrostatic force that falls only as 1/distance. For a 5 nm tip and 0.3 V it overtakes the van der Waals force beyond about 10 nm, and its energy does not converge.
- The file's own tail cannot be extrapolated. A free power law fitted to the measured planes from 3 to 25 Å needs an exponent of 4.2-4.8, steeper than a sphere (3), a cone (2) or electrostatics (2), which points to processing and not to a physical law. The fits put the missing part anywhere from about −140 meV to −620 meV at the closest plane. The substrate term is reported with that as a systematic uncertainty.

**6. Their restricted files: assume no access.**

- Geometry: `data/copc_geometry/copc.xyz`, 57 atoms, built from a neutron-diffraction crystal structure (Crystallography Open Database entry 2100746; Reynolds et al., Acta Cryst. B 47, 899 (1991)), flattened and made four-fold symmetric, which moved atoms by 0.04 Å on average. Co-N is 1.915 Å and the molecule spans 15.1 Å. An independent X-ray structure agrees to 0.01 Å. Position and rotation on the surface are fitted from the current map.
- Low accuracy is enough for a sphere 6 Å or more from the atoms: a 0.1 Å error in an atom's position changes its contribution by about 2%. *Corrected by the apex-tail test (section 7, point 3):* the real 3-7.5 Å signal is an on-axis point about 3.5-4 Å above the molecule plane, and the tail form is sensitive to placement (χ² +5 to +226 for a 0.2 Å shift; at the 2 Å plane's placement, 0.42 Å off, it collapses). Placement must come from the lowest planes.
- Method: our sphere-atom model, with their published per-pixel fit as the baseline.

**Still worth asking** (the first three change the headline or the scope):

1. Is the file's 0.04 Hz the raw noise of one pixel, or measured after smoothing, and what were the pixel time and PLL bandwidth?
2. Is acquisition time the cumulative dwell, and how should free lateral jumps and `reset` be treated?
3. Will solutions be run on other volumes, or with non-default Q, gains or drift?
4. Is there a reference PES or split for CoPc on Au(111)?
5. How was the frequency-shift baseline at 30 Å set?
6. Could we have access to the files of Zenodo record 18805712?
7. In your split, does the CO's own dispersion with the molecule count as apex, and does metal directly behind the CO count as bulk tip? (Added after the apex-tail test: the data cannot decide this, so the split's answer rests on the definition.)

Answered from their papers and abstracts, to be confirmed in passing: "bulk tip" includes the tip body's pull on the molecule; the tip is CO-terminated; amplitude and phase are channels they record; the region of interest is the molecule.

## 10. Risks and current state

**Risks.**

- **The noise level is not published.** Part A predicted a gain of about 2 times (noisiest reported sensor) to 12 times (file's figure taken after smoothing), against a PLL read at face value. Measured on the benchmark against a tuned step and wait (1 Å grid, three seeds; section 7, robustness sweep point 3), the gain at equal frequency-shift error is 2.0 times (noisy sensor) to 3.9 times (quiet sensor): 2.8 times at the simulator's Q and 3.2 times at Q 10,000. At equal energy error it is 1.8 to 4.9 times. We report all cases until the organizers answer. The real file's noise also repeats one spatial pattern on every plane from 6.5 Å up, so a white noise model of the same amplitude understates its per-pixel energy noise 1.6-1.7 times ("What the feasibility tests showed", point 1).
- **The lateral model's energy bars are too wide, and one offset remains.** Its bars cover 100% at the median run, and their σ is about 2.5 times the error; since the substrate fix of 16 Dec their substrate part is no longer too narrow. On 0.25 s columns the column fit (`observer.py`) puts an energy offset of about −0.9 meV in through the frequency shift. The old substrate curve cancelled it; the new one cancels about half, leaving about −0.5 meV. With the simulator's defaults at 163 s the fix therefore gains nothing (2.6 meV, 2.5 before; seed 3 got worse on one draw of the extra columns). The substrate curve now rests on the extra columns measured last, so it needs drift tracking (section 7, robustness sweep points 2, 5 and 8). Dropping the upper-height floor would tighten the bars but cannot calibrate them on the real volume and the twins at once ("What the feasibility tests showed", point 2).
- **Robustness has limits.** In the benchmark drift was tried along +y and down only (prototype runs along −x, +x, −y and upward give about the same energy error with tracking, and upward drift doubles the frequency-shift error, all of the excess at 0-1 Å; section 7, "What the feasibility tests showed", point 3), and at 60× the corner columns leave the simulator's frame. The generated volumes carry no pixel noise and differ only in the tip. Factors were varied one at a time. Other systems (17 Dec) were run only on volumes from the same generator (pentacene, a gold adatom, two molecule rows, anisotropic pixels), which tests the code, not other physics; the pentacene placement is in-model.
- **Computing time, solved.** With TipVoxel's own reader one call costs 11-31 ms of computing, and the probe needed more than ten minutes for about 5 s of simulated time. `ps35/fast_reader.py` holds both volumes in memory (1.5 s to load, about 1 GB) and runs TipVoxel's own reader, dynamics and Simulator code on them. A call now costs 0.5-0.9 ms, 23-34 times faster, and 100,000 calls take about a minute. `ps35/check_fast_reader.py` confirmed identical readings: 0 of 3,620 lookups and 0 of 10,902 measurement values differ, including a run with drift and non-default settings. Use `FastSimulator` everywhere from here on.
- **The split is not unique, and the band does not handle it.** The data cannot say how much of the on-axis r⁻⁶ source is apex. No band is validated: on the real data they are 246 meV wide, and Gate 3 as written is not met (section 7, apex-tail test). Piece 9 therefore reports five labelled hypotheses. The spread of (i)-(iv), a median of 46 meV per pixel at the force minimum, is far larger than the statistical, placement and acquisition errors on the real data ((i) on fast runs excepted, up to 25 meV), but of the same order as the model error on the tail twin (up to 29 meV rms for (iv)). Only a definition of apex and tip body can narrow it (section 9, question 7).

**Cut order if time runs short:** as in section 7, "If something slips". The global linear model, the active loop, the height tiers and the 3-D blur fit are no longer planned (piece 7 points 4-5; apex-tail test). The robustness sweep was done on 16 Dec on the benchmark's 1 Å grid. Fitted columns combined by the lateral model on a uniform 1 Å grid are already a result.

**Set up and working.**

- `.venv/` with numpy, scipy, h5py and matplotlib. Its versions are pinned in `requirements-lock.txt` (Python 3.11.9, numpy 2.4.6, scipy 1.17.1, h5py 3.16.0, matplotlib 3.11.2). It reproduces the apex-tail study's fits bit for bit.
- The robustness sweep ran on a 28-core Linux machine (about 3 h 13 min of machine time in all); every result was copied back and checked by sha256.
- `vendor/TipVoxel/` at v1.1.0.
- `data/zenodo_25105350/CoPc_Current_FrequencyShift_clean.h5`, checksum verified.
- `ps35/audit_dataset.py`, run; its numbers are in section 3.
- `ps35/observer.py` and `ps35/noise_study.py`, run; their numbers are in parts A and B.
- `ps35/dynamics_probe.py`, run on the simulator; gates 1a and 1b passed.
- `ps35/fast_reader.py` (`FastSimulator`, same API as TipVoxel's `Simulator`) and `ps35/check_fast_reader.py`, run; readings identical.
- `data/copc_geometry/copc.xyz`, the molecule's coordinates, rebuilt and checked by `ps35/make_copc_geometry.py`; raw sources in `data/copc_source/`.

**To repeat the probe** (allow more than ten minutes):

    .venv/bin/python -I ps35/dynamics_probe.py vendor/TipVoxel data/zenodo_25105350/CoPc_Current_FrequencyShift_clean.h5

It prints the computing time per call, how long a conventional scan must wait, whether state carries across a lateral jump, and the errors of equations (1) and (2) against the simulator's true values. Sections A-F decide Gate 1a. Section G decides Gate 1b: it runs descents and ascents with a bottom hold at the molecule centre and over a repulsive lobe, at 10 and 20 Hz.

**Next.** Piece 11 only: the notebook, a 1-2 page summary and a video of about 2 minutes, 18 Dec 02:00-08:00; submit 08:30.
