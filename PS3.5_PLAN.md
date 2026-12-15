# PS 3.5 plan: fast, decomposed potential-energy mapping with TipVoxel

Written 15 Dec 2026, before launch. Hacking opens 15 Dec at 8:30 PM IST and submissions close 18 Dec at 10:29 AM IST, which gives 62 hours.

## 1. What we are building

One function that drives the TipVoxel simulator and returns the tip-sample potential energy surface (PES) of cobalt phthalocyanine (CoPc) on Au(111):

- in the least simulated acquisition time,
- with an error bar on every value,
- split into three parts: the substrate background, the interaction of the tip body with the molecule, and the interaction of the tip apex with the molecule. The last one is the chemistry the organizers care about.

The submission is a code repository with a runnable notebook, a 1-2 page summary and a video of about 2 minutes. There is no official score for this problem, so we also publish the benchmark we measure ourselves against (section 6).

## 2. What the simulator actually does

Checked by reading the TipVoxel v1.1.0 source and documentation. The research blueprint (the PDF) was written without access to the simulator, so several of its assumptions do not hold.

| Fact | Consequence for us |
|---|---|
| `measure(x, y, z, dwell_s)` returns four numbers at the end of the dwell: tunneling current, the frequency-shift readout of the phase-locked loop (PLL), oscillation amplitude and phase error. | These four numbers are all the algorithm may use. |
| Acquisition time is the sum of the dwell times. Moving costs nothing by itself. | Time is spent only on waiting, so the plan is about waiting less. |
| Lateral moves are instantaneous. Height follows the command with a 15 ms time constant. | Path length, path smoothness, piezo hysteresis and creep do not exist in this simulator. |
| The cantilever and the PLL are simulated (quality factor 3000, amplitude time constant 33.5 ms). After any change, the readout lags behind the true frequency shift. | A conventional scan has to wait at every point, probably around 100 ms. This wait is the main cost. |
| Dynamic measurements carry no noise. The noise profiles in the data file apply only to the separate static point query. | "Statistical confidence" means nothing until we add a noise model (section 5, part A). |
| Positions are confined to the stored volume and there is no tip-crash model. | Safe-exploration machinery is unnecessary. |
| Any file in the TipVoxel HDF5 format is accepted. | We can build a synthetic volume whose three parts are known and run the identical pipeline on it. |
| No force or potential map is provided, and the bundled raster example is labelled "not an official hackathon scoring baseline". | We define our own reference and metric. |

## 3. What the data look like

Measured with `ps35/audit_dataset.py` on the verified Zenodo file (checksum matches).

**Instrument.** Stiffness 2080 N/m, resonance 28,520 Hz, amplitude 40 pm, bias 1 mV. The stiffness is stored in the file, so energies are absolute. The file does not state the tip termination.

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

**Energies** (Sader-Jarvis conversion, stiffness from the file):

- Molecule-minus-substrate potential: −87 meV at the molecule centre, where the minimum is not yet reached at the closest plane, and −21 meV at 0.35 Å over the repulsive lobes.
- This molecule-specific part barely depends on how far up we integrate: −52.1 meV to 30 Å against −54.4 meV to 10 Å at one test site.
- The substrate background is ten times larger and does depend on it: −847 meV integrating to 30 Å, −764 meV to 20 Å.

**How sparsely we can sample** (reconstructing the full clean data from a subset):

- Laterally, 0.5 Å spacing reproduces the closest plane to 0.045 Hz, which is the noise level. From 1 Å up, 1 Å spacing is enough; from 2 Å up, 2 Å spacing is enough.
- Vertically, 50 samples clustered toward the surface reproduce a column to within 0.02 Hz. Uniform spacing needs about 200.

**What this means.**

1. The chemistry sits in the bottom 3 Å, and fine lateral sampling is needed only in the bottom 1 Å.
2. The only window in which the tip-body term can be seen without the apex term is roughly 3-7 Å, where it is 1-10 times the noise. It is laterally smooth there, so we pool neighbouring positions.
3. The corners are probably not free of the tip-body term. We fit the substrate and tip-body terms together and do not subtract a corner curve.
4. The absolute total potential depends on how the tail above 30 Å is treated. Our headline accuracy numbers are for the molecule-specific parts, and the total is reported with its tail assumption stated.

## 4. How this changes the research blueprint

**Keep.**

- The four-force picture. I confirmed it in the organizers' AVS 2026 abstract, which names the four forces and calls the tip-body-molecule force "the main enemy". The same abstract says they already have a post-processing correction that removes it, so the judges know what a correct split looks like.
- Fitting a potential forward to the frequency shift. My self-test of Sader-Jarvis on a 150 meV well at 40 pm amplitude returned −140.8 meV, 6% low, so a forward fit is worth having.
- Aiming the acquisition at the apex term, and validating on a synthetic volume as well as the real data.

**Drop.**

- Piezo hysteresis, creep compensation and spline or travelling-salesman path planning. None of it is in the simulator.
- Safe Bayesian optimisation.
- The H100 GPU, neural ensembles and epistemic networks. The problem fits on a laptop.
- The censored current likelihood and conformal prediction, unless time is left over.

**Do not rely on.** The blueprint's numbers (495-886 meV Sader-Jarvis error, 0.87 meV error, 67.7 times improvement, 100% coverage). They come from a self-made test whose source is listed as "unknown_url", run at 1.0 Å amplitude where the data use 0.4 Å, and fitted with the same model that generated it. The large Sader-Jarvis error applies to the total potential; for the molecule-specific part the audit shows about 2 meV. A 95% interval that covers 100% of cases is too wide, not well calibrated.

**Missing from the blueprint.** The two ideas in part A below, which are where most of the time saving is.

## 5. Approach

Acquisition time is settling overhead plus averaging time. Part A removes the overhead, part B spends the averaging time where it matters, and part C turns frequency shift into a decomposed PES.

### Part A: measure without waiting

**Invert the oscillator instead of waiting for it.** The simulator documents its oscillator equation. Its imaginary part gives the true frequency shift from quantities returned by every call:

    true shift = PLL readout + (dφ/dt + γ·sin φ / r) / 2π

Here φ is the phase error, r is the amplitude divided by the reference amplitude, and γ = π·f0/Q. Two readings a fraction of a millisecond apart give dφ/dt, so the PLL never has to settle.

**Measure while the stage moves.** One command from the top of the range to the bottom makes the stage glide down along a known exponential. Sampling during the glide gives a whole frequency-shift-versus-height column in about 0.13 s, and the samples cluster toward the surface, which is the spacing the audit says we need.

**Status: derived from the documented equations, not yet run.** `ps35/dynamics_probe.py` tests both ideas against the simulator's hidden true values. Running it is the first job (section 10).

**Calibrate, do not peek.** We obtain Q from a ring-down and the stage time constant from one height step. The simulator's diagnostics and its drift setting are used only for scoring.

**The loophole we will not use.** With no noise and instantaneous lateral moves, shrinking the dwell makes the entire volume almost free. Experimentalist judges would rightly dismiss that. We add noise to the raw readouts, anchored so that a reference averaging time reproduces the file's 0.04 Hz, and the estimator becomes a Kalman filter. Shorter dwells then cost accuracy, and every result is reported under that model. We tell the organizers on day one and ask for their rule.

### Part B: spend the averaging time where it matters

Each acquisition is either a height sweep at one lateral position or a constant-height patch near the surface. The second is the layer-by-layer mode the Yale group uses.

1. **Survey.** Full-height sweeps on a 2 Å grid, 100 positions. This fixes the substrate tail and the 3-7 Å window, and the current locates the molecule.
2. **Refine.** Short sweeps from 3 Å down on a 1 Å grid.
3. **Active loop.** Fit a model, then place the next batch at 0.4-0.5 Å spacing wherever the expected drop in apex-PES variance per second is largest, and repeat until the time budget or the target error is reached.

The model is a Gaussian process over lateral position on the coefficients of a small basis of column shapes. Baselines at equal time are a uniform grid and random placement.

Expect the active loop to give a modest factor, perhaps 2-4, over a well-chosen uniform grid. The large factor comes from part A.

### Part C: from frequency shift to a decomposed PES

1. **Convert.** A forward fit through the exact oscillation-averaging integral is the main method, with Sader-Jarvis as the baseline.
2. **Substrate term.** Depends on height only, plus a slow tilt. It is constrained by the corners and by everything above 7.5 Å.
3. **Tip-body term.** A pairwise dispersion sum between a metal sphere a few ångström behind the apex and the 57 atoms of CoPc, with three free parameters: strength, offset and radius. It is fitted together with the substrate term, using the 3-7 Å window and the frame edges, where the apex is over bare gold but the tip body still feels the molecule.
4. **Apex term.** What remains. It must vanish by 4-5 Å and should agree in size with the group's published CoPc values, which are below 160 meV.
5. **Honest error bar.** One data channel cannot split two additive terms uniquely. The apex term is reported as a band across all tip-body fits that match the data equally well.

## 6. How we score ourselves

- **Reference.** The PES obtained from the full clean volume by the same conversion.
- **Main figure.** Error of the apex PES over the molecule, in meV, against simulated acquisition time for four methods: dense step-and-wait raster, sparse step-and-wait, fast sweeps on a uniform grid, and fast sweeps with the active loop. We also report the number of measurements.
- **Calibration.** The share of reference values inside our 95% intervals should be close to 95%.
- **Decomposition.** Scored only on the synthetic volume, which is generated with a different model from the one we fit.
- **Robustness.** Non-zero drift and different Q and PLL gains.

## 7. Schedule and gates (IST)

| By | Result | Gate |
|---|---|---|
| Today, before 8:30 PM | Probe script run; questions sent to the organizers | |
| 16 Dec, 8:30 AM | Measurement layer: instrument wrapper, estimator, sweep primitive, noise model | **Gate 1:** estimator within 0.02 Hz of the truth at dwells of 2 ms or less |
| 16 Dec, 8:30 PM | Reference PES; first end-to-end error-versus-time curve on a uniform grid | **Gate 2:** a complete, submittable result exists |
| 17 Dec, 8:30 AM | Active loop beating the uniform grid at equal time | |
| 17 Dec, 8:30 PM | Three-part split; synthetic-volume validation | **Gate 3:** the true apex term lies inside our band on the synthetic volume |
| 18 Dec, 2:30 AM | Uncertainty checks, robustness runs, figures frozen | |
| 18 Dec, 8:30 AM | Summary, video and repository submitted, two hours early | |

If Gate 1 fails, fit the documented equations to a short burst of readings by least squares. If that also fails, optimise the settling dwell and carry on, because parts B and C do not depend on part A. If Gate 3 fails, present the split as a bounded range and say so.

## 8. Who does what

Three tracks that can run in parallel after Gate 1:

- **Instrument and dynamics:** part A, then drift and robustness.
- **Physics:** part C and the synthetic volume.
- **Sampling and evaluation:** part B, the benchmark harness, uncertainty and all figures.

For one person the order is part A, part C steps 1-2, the uniform-grid benchmark, the active loop, then part C steps 3-5.

## 9. Questions to send the organizers at launch

1. Is the time metric the cumulative simulated dwell? Is there a penalty for lateral jumps, which the simulator treats as instantaneous?
2. May the algorithm use the amplitude and phase-error readouts and the instrument settings? We assume the diagnostics are off limits.
3. Dynamic readings have no noise. Should we add the file's noise profile, and what averaging time per point does that profile correspond to?
4. Will solutions be evaluated with non-default Q, gains or drift?
5. Is the tip CO-terminated? How was the frequency-shift baseline at 30 Å set?
6. What do you treat as ground truth for the apex and tip-body split, and is a reference PES available for scoring?
7. Is the region of interest the whole volume or the molecule?

## 10. Risks and current state

**Risks.**

- **The estimator looks too good without noise.** Handled by the noise model in part A and by disclosing the loophole.
- **Computing time.** Each simulator call integrates an equation and reads compressed data from disk, so 100,000 calls may take most of an hour. If the probe confirms this, serve the two volumes from memory behind the same reader interface and check it gives identical values.
- **The split is not unique.** Handled by the band in part C and Gate 3.

**Cut order if time runs short:** probe-particle cross-check, drift robustness, the current channel in the model, the active loop. The uniform grid with fast sweeps is already a result.

**Set up and working.**

- `.venv/` with numpy, scipy, h5py and matplotlib.
- `vendor/TipVoxel/` at v1.1.0.
- `data/zenodo_25105350/CoPc_Current_FrequencyShift_clean.h5`, checksum verified.
- `ps35/audit_dataset.py`, run; its numbers are in section 3.

**Not yet run.** `ps35/dynamics_probe.py` has not been run yet. Run it with:

    .venv/bin/python -I ps35/dynamics_probe.py vendor/TipVoxel data/zenodo_25105350/CoPc_Current_FrequencyShift_clean.h5

It prints the computing time per call, how long a conventional scan must wait, and the estimator's error against the true values, which decides Gate 1.
