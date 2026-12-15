# PS 3.5 plan: fast, decomposed potential-energy mapping with TipVoxel

Written 15 Dec 2026, before launch; revised the same day after a second review and a noise test. Hacking opens 15 Dec at 8:30 PM IST and submissions close 18 Dec at 10:29 AM IST, which gives 62 hours.

## 1. What we are building

One function that drives the TipVoxel simulator and returns the tip-sample potential energy surface (PES) of cobalt phthalocyanine (CoPc) on Au(111):

- in the least simulated acquisition time,
- with an error bar on every value,
- split into three parts: the substrate background, the interaction of the tip body with the molecule, and the interaction of the tip apex with the molecule. The last one is the chemistry the organizers care about.

The submission is a code repository with a runnable notebook, a 1-2 page summary and a video of about 2 minutes. There is no official score for this problem, so we also publish the benchmark we measure ourselves against (section 6).

## 2. What the simulator actually does

Checked by reading the TipVoxel v1.1.0 source and documentation.

| Fact | Consequence for us |
|---|---|
| `measure(x, y, z, dwell_s)` returns four numbers at the end of the dwell: tunneling current, the frequency-shift readout of the phase-locked loop (PLL), oscillation amplitude and phase error. | These four numbers are all the algorithm may use. |
| Acquisition time is the sum of the dwell times. Moving costs nothing by itself. | Time is spent only on waiting and averaging. |
| Lateral moves are instantaneous. Height follows the command with a 15 ms time constant. | Path length, path smoothness, piezo hysteresis and creep do not exist in this simulator. A 30 Å descent takes 130 ms and a 1 Å descent 79 ms, so shortening a descent saves little. |
| The cantilever and the PLL are simulated (quality factor 3000, amplitude time constant 33.5 ms). The oscillator and PLL state carries over from one call to the next, including across lateral jumps. | The readout lags the true frequency shift after every change. |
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

- Molecule-minus-substrate potential: −87 meV at the molecule centre, where the minimum is not yet reached at the closest plane, and −21 meV at 0.35 Å over the repulsive lobes.
- This molecule-specific part barely depends on how far up we integrate: −52.1 meV to 30 Å against −54.4 meV to 10 Å at one test site.
- The substrate background is ten times larger: −847 meV integrating to 30 Å. What lies above 30 Å could add anything from −15 to −313 meV, depending on whether the tail is taken as an exponential, a power law, or a power law with a baseline offset (the last fits best).
- Noise of 0.04 Hz per sample becomes 3.5 meV in the potential when integrating to 30 Å, but only 0.5-0.7 meV when integrating to 7.5-10 Å.

**How sparsely we can sample** (reconstructing the full clean data from a subset):

- Laterally, 0.5 Å spacing reproduces the closest plane to 0.045 Hz, which is the noise level. From 1 Å up, 1 Å spacing is enough; from 2 Å up, 2 Å spacing is enough.
- Vertically, 50 samples clustered toward the surface reproduce a column to within 0.02 Hz. Uniform spacing needs about 200.

**What this means.**

1. The chemistry sits in the bottom 3 Å, and fine lateral sampling is needed only in the bottom 1 Å.
2. The only window in which the tip-body term can be seen without the apex term is roughly 3-7 Å, where it is 1-10 times the noise. It is laterally smooth there, so we pool neighbouring positions.
3. The corners are probably not free of the tip-body term. We fit the substrate and tip-body terms together and do not subtract a corner curve.
4. The absolute total potential is uncertain by a few hundred meV until the organizers say how the tail was treated. Our headline accuracy numbers are for the molecule-specific parts.
5. The molecule-specific parts are converted using data up to about 10 Å only. Going higher adds noise and no signal.

## 4. Sources and what to trust

**The research blueprint (PDF).** Written without access to the simulator.

- Keep: the four-force picture, which I confirmed in the organizers' AVS 2026 abstract (it calls the tip-body-molecule force "the main enemy"); fitting a potential forward to the frequency shift; aiming the acquisition at the apex term; validating on a synthetic volume.
- Drop: piezo hysteresis, creep and path planning; safe Bayesian optimisation; the H100 GPU and neural ensembles; the censored current likelihood and conformal prediction unless time is left.
- Do not use its numbers (495-886 meV Sader-Jarvis error, 0.87 meV, 67.7 times, 100% coverage). They come from a self-made test at 1.0 Å amplitude with the source listed as "unknown_url".

**The second review (15 Dec).** Written without the simulator's equations or the data file.

- Adopted: never differentiate noisy phase (part A); vary lateral spacing and depth by height (part B); use the lateral blur of the tip-body term to constrain the tip geometry (part C); two extra questions for the organizers.
- Its inversion formula is the same as ours written differently. Ours needs no derivative of the amplitude.
- Do not use its tables. Its "20 times" saving from height tiers assumes time is proportional to the distance descended, which is not how the stage behaves here; by my count the saving is about four times. Its "0.125 Hz" error for noise-free inversion is 0.001 Hz in my test. Its molecule-only truncation bias of 4.7 meV is not visible in the data.

**The organizers' own correction.** Zenodo record 10.5281/zenodo.18805712 (Wang, Zahl, Altman, Schwarz and co-authors, May 2026) exists and its description lists experimental force curves before and after a "Lennard Jones correction", plus CoPc coordinates. It is for CoPc on Ag(111), not Au(111). The files are access-restricted, so we ask for them (section 9). The judges' model of the tip-body term is a Lennard-Jones term, and ours should be the same kind.

## 5. Approach

Acquisition time is settling overhead plus averaging time. Part A removes the overhead, part B spends the averaging time where it matters, and part C turns frequency shift into a decomposed PES.

### Part A: measure without waiting

The simulator documents its oscillator equation. With φ the phase error, r the amplitude divided by the reference amplitude and γ = π·f0/Q, its imaginary part gives the true frequency shift from quantities every call returns:

    (1)   true shift = PLL readout + (dφ/dt + γ·sin φ / r) / 2π

Integrating once in time removes the derivative:

    (2)   φ(t) + ∫ [2π·PLL readout + γ·sin φ / r] dt = 2π ∫ true shift dt + constant

Equation (2) is linear in the unknown frequency-shift curve, so a smooth curve is fitted to a whole descent by linear least squares. Both are implemented in `ps35/observer.py`.

**Tested** with `ps35/noise_study.py`: my own integration of the documented equations, on the real centre column, 10 Å descent, 100 samples. Errors are RMS in Hz. The noise model is white detector noise scaled so that a 20 Hz PLL gives the file's 0.04 Hz; that 20 Hz is an assumption.

| Descent time | PLL readout at face value | (1) without noise | (1) with noise | (2) with noise |
|---|---|---|---|---|
| 0.13 s | 1.18 | 0.001 | 1.84 | 0.095 |
| 0.25 s | 0.76 | 0.002 | 0.71 | 0.049 |
| 0.5 s | 0.41 | 0.002 | 0.25 | 0.029 |
| 1.0 s | 0.20 | 0.004 | 0.09 | 0.019 |
| 2.0 s | 0.09 | 0.007 | 0.04 | 0.013 |

What the table says:

- Equation (1) is exact without noise and useless with it. Taking more samples makes it worse.
- Equation (2) reaches the file's noise level in a 0.25-0.5 s descent, and its accuracy does not depend on the number of samples, so 100 simulator calls per descent are enough.
- Read at face value, the PLL is still 0.09 Hz off after a 2 s descent. The gain from part A is therefore about ten times, not thousands.
- If 0.04 Hz corresponds to a 100 Hz bandwidth instead, the fastest descent (0.13 s) already gives 0.015 Hz. The reference bandwidth is the most important number to get from the organizers.

**Not yet tested against TipVoxel itself.** `ps35/dynamics_probe.py` repeats these checks on the real simulator (section 10).

**Calibrate, do not peek.** We obtain Q from a ring-down and the stage time constant from one height step. The simulator's diagnostics and its drift setting are used only for scoring.

**The loopholes we will not use.** Without noise, shrinking the dwell makes the whole volume almost free, and `reset` hands out true values for nothing. We report every result under the noise model, call `reset` once, and tell the organizers on day one.

### Part B: spend the averaging time where it matters

Lateral spacing and depth both depend on height:

| Height | Determines | Lateral spacing | Positions |
|---|---|---|---|
| 7.5-30 Å | substrate term | corners and edges only | about 9 |
| 2-7.5 Å | tip-body term | 2 Å | about 120 |
| 1-2 Å | transition | 1 Å over the molecule | about 260 |
| 0-1 Å | apex term | 0.5 Å over the molecule | about 900 |

1. **Survey.** The top two rows: full descents at the corners, descents from 7.5 Å on the 2 Å grid. The current locates the molecule.
2. **Refine.** The third row.
3. **Bottom layer.** Constant-height passes in a serpentine order at a handful of heights below 1 Å. Lateral jumps are free and the state carries over, so equation (2) applies along the pass. This is the layer-by-layer mode the Yale group uses.
4. **Active loop.** Fit a model, then add positions and averaging time wherever the expected drop in apex-PES variance per second is largest, until the time budget or the target error is reached.

Compared with a uniform 0.5 Å grid of full columns, the table needs about four times fewer resolved samples (roughly 19,000 against 80,000). The active loop should add a modest factor on top. Baselines at equal time are the uniform grid and random placement.

**One linear model.** Equation (2) is linear in the frequency-shift field, and the frequency shift is linear in the potential. The whole experiment is therefore one linear map from potential coefficients to accumulated phase, which gives the posterior and the acquisition rule in closed form. Start with per-descent fits; move to the global fit if time allows.

### Part C: from frequency shift to a decomposed PES

1. **Convert.** A forward fit through the exact oscillation-averaging integral (Gauss-Chebyshev quadrature) is the main method, with Sader-Jarvis as the baseline. My Sader-Jarvis self-test on a 150 meV well at 40 pm amplitude returned −140.8 meV, 6% low. Run Sader's inflection-point test on the reference force curves as a diagnostic.
2. **Substrate term.** Depends on height only, plus a slow tilt. It is constrained by the corners and by everything above 7.5 Å.
3. **Tip-body term.** A Lennard-Jones-type pairwise sum between a metal sphere a few ångström behind the apex and the atoms of CoPc, with three free parameters: strength, offset behind the apex, and radius. It is fitted together with the substrate term in the 3-7.5 Å window and at the frame edges, where the apex is over bare gold but the tip body still feels the molecule.
4. **Use the lateral blur.** A tip body sitting further back sees a more blurred molecule. Fitting the term in three dimensions, not column by column, lets the measured blur width fix the offset from data.
5. **Apex term.** What remains. It must vanish by 4-5 Å and should agree in size with the group's published CoPc values, which are below 160 meV.
6. **Honest error bar.** One data channel cannot split two additive terms uniquely. The apex term is reported as a band across all tip-body fits that match the data equally well, including fits that start the window at 2 Å, where some apex signal may leak in.
7. **Current.** Used only to locate and orient the molecule, never tied to the force pixel by pixel.

## 6. How we score ourselves

- **Reference.** The PES obtained from the full clean volume by the same conversion.
- **Main figure.** Error of the apex PES over the molecule, in meV, against simulated acquisition time for four methods: step-and-wait on a dense raster, step-and-wait on a sparse grid, fitted descents on a uniform grid, and fitted descents with height tiers and the active loop. We also report the number of measurements.
- **Calibration.** The share of reference values inside our 95% intervals should be close to 95%.
- **Decomposition.** Scored only on the synthetic volume, which is generated with a different model from the one we fit.
- **Robustness.** Non-zero drift, different Q and PLL gains, and two noise bandwidths.

## 7. Schedule and gates (IST)

| By | Result | Gate |
|---|---|---|
| Today, before 8:30 PM | Probe script run; questions sent to the organizers | **Gate 1a:** on TipVoxel, equation (1) within 0.02 Hz of the truth without noise |
| 16 Dec, 8:30 AM | Measurement layer: instrument wrapper, descent and pass primitives, noise model, equation (2) fit | **Gate 1b:** on TipVoxel with noise, a 10 Å column within 0.05 Hz in 0.5 s or less |
| 16 Dec, 8:30 PM | Reference PES; first end-to-end error-versus-time curve on a uniform grid | **Gate 2:** a complete, submittable result exists |
| 17 Dec, 8:30 AM | Height tiers and active loop beating the uniform grid at equal time | |
| 17 Dec, 8:30 PM | Three-part split; synthetic-volume validation | **Gate 3:** the true apex term lies inside our band on the synthetic volume |
| 18 Dec, 2:30 AM | Uncertainty checks, robustness runs, figures frozen | |
| 18 Dec, 8:30 AM | Summary, video and repository submitted, two hours early | |

If Gate 1a fails, the simulator differs from its documentation and we fit its equations to short bursts of readings instead. If Gate 1b fails, lengthen the descents; parts B and C do not depend on how fast part A is. If Gate 3 fails, present the split as a bounded range and say so.

## 8. Who does what

Three tracks that can run in parallel after Gate 1a:

- **Instrument and dynamics:** part A, then drift and robustness.
- **Physics:** part C and the synthetic volume.
- **Sampling and evaluation:** part B, the benchmark harness, uncertainty and all figures.

For one person the order is part A, part C steps 1-2, the uniform-grid benchmark, the height tiers, the active loop, then part C steps 3-6.

## 9. Questions to send the organizers at launch

1. Is the time metric the cumulative simulated dwell? Lateral jumps are instantaneous and `reset` returns a true reading at no cost; how should we treat both?
2. May the algorithm use the amplitude and phase-error readouts and the instrument settings? We assume the diagnostics are off limits.
3. Dynamic readings have no noise. Should we add the file's noise profile, and what bandwidth or averaging time per point does its 0.04 Hz correspond to?
4. Will solutions be run on hidden volumes, or with non-default Q, gains or drift?
5. Is the tip CO-terminated? How was the frequency-shift baseline at 30 Å set?
6. Does "bulk tip" in the problem statement include the force between the tip body and the molecule, or only the substrate background?
7. What do you treat as ground truth for the split, and is a reference PES available for scoring?
8. Is the region of interest the whole volume or the molecule?
9. Could we have access to the files of Zenodo record 18805712, in particular the Lennard-Jones correction notebook and the CoPc coordinates?

## 10. Risks and current state

**Risks.**

- **The noise bandwidth is a guess.** Every time figure scales with it. We report results at two bandwidths until the organizers answer.
- **Computing time.** Each simulator call integrates an equation and reads compressed data from disk, so 100,000 calls may take most of an hour. If the probe confirms this, serve the two volumes from memory behind the same reader interface and check it gives identical values.
- **The split is not unique.** Handled by the band in part C and Gate 3.

**Cut order if time runs short:** the global linear model, drift robustness, the active loop, the 3-D blur fit. Fitted descents with height tiers are already a result.

**Set up and working.**

- `.venv/` with numpy, scipy, h5py and matplotlib.
- `vendor/TipVoxel/` at v1.1.0.
- `data/zenodo_25105350/CoPc_Current_FrequencyShift_clean.h5`, checksum verified.
- `ps35/audit_dataset.py`, run; its numbers are in section 3.
- `ps35/observer.py` and `ps35/noise_study.py`, run; their numbers are in part A.

**Not yet run.** `ps35/dynamics_probe.py` needs the simulator and has not been run yet. Run it with:

    .venv/bin/python -I ps35/dynamics_probe.py vendor/TipVoxel data/zenodo_25105350/CoPc_Current_FrequencyShift_clean.h5

It prints the computing time per call, how long a conventional scan must wait, whether state carries across a lateral jump, and the errors of equations (1) and (2) against the simulator's true values. Sections A-F decide Gate 1a and section G decides Gate 1b.
