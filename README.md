# Chemical interaction mapping of surfaces with AFM

Machine Learning for Microscopy Hackathon 3, challenge 3.5 (Eric Altman, Yunus Dogan, Yale). Simulator: [TipVoxel](https://github.com/yunusedogan/TipVoxel) v1.1.0. Data: cobalt phthalocyanine (CoPc) on Au(111), [Zenodo 25105350](https://doi.org/10.5281/zenodo.25105350).

This repository contains an imaging algorithm that drives the simulated atomic force microscope and reconstructs the quantitative tip-sample potential energy surface (PES). It does four things:

- it measures whole frequency-shift columns without waiting for the phase-locked loop (PLL) to settle;
- it combines a uniform grid of short columns with a lateral Gaussian-process model;
- it converts frequency shift exactly to force and energy, with an error bar on every value;
- it reports the tip apex against the bulk tip under labelled hypotheses.

**Headline:** the molecule-specific energy at the closest plane to **2.6 meV rms (mean of three seeds; 2.1 meV on seed 1) from 163 s of simulated acquisition**. For comparison, the organizers' own processing of the full stored volume (a 19-hour experiment) is 5.8 meV from the same reference.

The full research log, with every number and where it comes from, is [PS3.5_PLAN.md](PS3.5_PLAN.md).

**Submission materials**
- Explanation video (2 min 41 s): [explanation_video.mp4 on Google Drive](https://drive.google.com/file/d/1Gx-gbVN4mMMygzj3UgW2CI54osvXhyOc/view?usp=sharing)
- Project summary: [summary.pdf on Google Drive](https://drive.google.com/file/d/1qlsOSv2L1gSPWJl022x2hOG89frNoaNg/view?usp=sharing)

![The pipeline](figures/pipeline/pipeline_0_overview.png)

## Contents

1. [The challenge, point by point](#1-the-challenge-point-by-point)
2. [Results at a glance](#2-results-at-a-glance)
3. [The imaging algorithm, end to end](#3-the-imaging-algorithm-end-to-end)
4. [Benchmarks](#4-benchmarks)
5. [Time and space complexity](#5-time-and-space-complexity)
6. [Supporting artefacts](#6-supporting-artefacts)
7. [Reproduce](#7-reproduce)
8. [Limitations and open questions](#8-limitations-and-open-questions)
9. [Repository layout](#9-repository-layout)

## 1. The challenge, point by point

| The challenge asks for | How this repository answers it | Evidence |
|---|---|---|
| An imaging algorithm that reconstructs the quantitative tip-sample PES | Fitted columns, a lateral model and an exact conversion give the molecule-specific energy and force at every pixel and height of a 200 x 200 x 100 lattice (0-10 Å), with substrate, tip body and apex terms kept apart | 2.1 meV rms at the closest plane on seed 1 (2.6 meV, mean of three seeds), [figure 4](#37-the-reconstruction) |
| As few measurements as possible, in the shortest possible time | 436 columns (63,870 simulator calls) in 163 s of simulated time. Methods are compared at equal error on the same grid | 2.0-3.9 times faster than tuned step and wait in frequency shift and 1.8-4.9 times in energy; below the organizers' 5.8 meV in 163 s, where step and wait needs 565 s (on the coarser 2 Å grid) |
| High statistical confidence | An explicit noise model on every reading; an error bar on every column, frequency shift and energy; coverage measured against the truth over 804 runs | frequency-shift 95% bars cover 94-98% at the median run; energy bars are conservative ([section 4.6](#46-error-bars)) |
| Account for microscope dynamics | Equation (2) reads the true frequency shift from the PLL readout, phase and amplitude, so no waiting is needed; Q and the stage time constant are learned from readings; drift is measured from the current and corrected | [figure 2](#33-measuring-without-waiting); Q within 2-5%, time constant within 1.4%; drift velocity to 5e-5 Å/s |
| Distinguish the contributions to the interaction potential | The substrate comes from bare-gold corner columns. Apex and tip body are separated under five labelled hypotheses with separate error components, and the method is tested on synthetic twins whose parts are known | [figure 5](#38-apex-against-bulk-tip); Gate 3 is not met: the data alone cannot fix the split, and this is reported as such |
| Input: frequency and tunnelling current as functions of x, y, z, with the dynamics of the microscope and scanner | The current places the molecule and gauges drift; the frequency shift carries the PES; every reading goes through the simulated cantilever, PLL and stage | [figure 1](#31-the-input) |

## 2. Results at a glance

| Quantity | Value |
|---|---|
| Energy error at the closest plane, 163 s, 1 Å grid | 2.6 meV rms, mean of seeds 1-3 (2.1 / 2.4 / 3.3) |
| Energy error, 261 s (1 Å grid) / 580 s (0.5 Å grid) | 2.1 / 1.9 meV, means of three seeds |
| Organizers' 2024 pipeline on the full 19-hour volume | 5.8 meV |
| Frequency shift at unmeasured pixels, 163 s run | 0.061 Hz rms, 95% bars covering 97.8% |
| One 0.5 s column on TipVoxel (Gate 1) | 0.036-0.040 Hz overall, 0.03-0.05 Hz at the closest plane |
| Fitted columns against step and wait at equal error (Gate 2) | 2.0-3.9 times faster in frequency shift (median 3.1, 11 cases), 1.8-4.9 times in energy (median 2.4, 10 cases) |
| Robustness: 14 cases, 3 seeds, 804 runs | below 5.8 meV near 163 s in all 8 real-volume cases with drift tracking or no drift (2.1-3.4 meV) |
| Apex at the force minimum, full volume (median / deepest pixel) | from +6.0 / -5.2 meV (plain split) to -34.2 / -66.5 meV (on-axis point counted as apex) |
| Spread between apex hypotheses | median 46.4 meV per pixel, set by definition, not by the measurement |
| Error a 211 s acquisition adds to the apex | 2.8-4.8 meV rms per pixel for hypotheses (i)-(iv), 2.6 meV for (v) (seed 1) |
| The benchmark as an environment | 11 runs replayed step by step equal a fresh benchmark run in every field, with bit-identical columns |
| Other systems, generated volumes (lateral model, 1 Å grid) | 1.38 / 0.86 / 1.46 / 2.30 meV (one run each, seed 1) on pentacene, a gold adatom, two molecule rows with no bare corner and 0.10 x 0.15 Å pixels; every CoPc result unchanged ([section 4.7](#47-beyond-copc)) |

## 3. The imaging algorithm, end to end

### 3.1 The input

![The input](figures/pipeline/pipeline_1_data.png)

The stored volume holds the tunnelling current and the frequency shift on a 200 x 200 grid over 20 Å x 20 Å, from the closest plane up to 30 Å (`ps35/audit_dataset.py`). The audit measures:

- **Instrument:** stiffness 2080 N/m, resonance 28,520 Hz, amplitude 40 pm.
- **Frequency shift:** it spans only -7.2 to +1.9 Hz, with 0.034-0.048 Hz of noise per point.
- **Molecule's contrast:** 60-170 times the noise at 0-1 Å, 7-15 times at 3 Å, and below the noise from about 7 Å.
- **Current:** it peaks at 98 pA and is zero from 3 Å, so it serves to place the molecule and gauge drift.
- **Substrate background:** -847 meV, ten times the molecule-specific -87 meV (Sader-Jarvis integrated to 30 Å at the molecule centre; the exact conversion to 10 Å gives -95.3 meV there, [section 3.6](#36-from-frequency-shift-to-energy)). It has to be removed, not fitted.

Placement from the current at the lowest planes puts the molecule at (9.939, 9.961) Å, rotated 26.90 degrees (`ps35/locate_molecule.py`). Its geometry was rebuilt from two crystal structures (`ps35/make_copc_geometry.py`, `data/copc_geometry/copc.xyz`).

### 3.2 The instrument: rules, self-calibration, drift

`ps35/instrument.py` is the only door to the simulator.

**Rules.** The simulator is reset once. Every reading carries noise, and every dwell and settling hold is charged. The simulator's true settings are used only for scoring.

**Noise** (`ps35/noise.py`). Detector noise goes on phase and amplitude and thermal noise on frequency; oscillator noise arises through the loop. Simulated readings reproduce the three published noise formulas to within 2% at bandwidths of 5-50 Hz.

**Self-calibration** takes 3.47 s of simulated time:
- noise levels from a static record;
- the stage time constant from height legs run down and up (a wrong constant makes the two directions disagree);
- Q from the phase transients of lateral steps.

Over three sets of true settings, Q is recovered within 2-5% and the time constant within 1.4%. In the headline run it finds Q = 2,988 against 3,000 and τ = 14.8 ms against 15.0 ms.

**Drift** (`ps35/drift.py`). An 11 x 11 patch of the current image, recorded at two heights, is registered in three dimensions.
- The reference costs 5.4 s once; each check costs 1.6 s.
- Once a velocity is significant, every command is shifted so the tip lands where it was asked.
- At drifts from 0 to 5e-3 Å/s the velocity is known to 5e-5 Å/s after 45 s. Corrected columns stay at the no-drift error: 0.034 Hz at 5e-3 Å/s, against 0.898 Hz uncorrected.

### 3.3 Measuring without waiting

![Measuring without waiting](figures/pipeline/pipeline_2_dynamics.png)

The PLL readout lags the true frequency shift: after a 2 Å height step it needs 100 ms to come within 0.03 Hz. The simulator documents its oscillator equation. With φ the phase error, r the relative amplitude and γ = π f0 / Q:

    (1)   true shift = PLL readout + (dφ/dt + γ sin φ / r) / 2π
    (2)   φ(t) + ∫ [2π PLL readout + γ sin φ / r] dt = 2π ∫ true shift dt + constant

Equation (2) is linear in the unknown curve, so a smooth curve is fitted to a whole descent by weighted least squares (`ps35/observer.py`). The noise covariance becomes tridiagonal after differencing, so the exact weighting costs linear time.

| | 0.25 s descent | 0.5 s descent |
|---|---|---|
| PLL readout at face value, rms | 0.74 Hz | 0.39 Hz |
| Equation (2) fit, rms | 0.053 Hz | 0.035 Hz |
| Share of readings inside the fit's 95% band | 96% | 100% |

On TipVoxel itself, without noise, equation (1) is within 0.001 Hz of the truth at 1 ms dwell. With noise, a 0.5 s column with a 20 ms bottom hold is within 0.036-0.040 Hz, the stored volume's own noise level. That passes Gate 1: 0.05 Hz in 0.5 s, and 0.1 Hz at the closest plane.

Three rules come from the noise study (`ps35/noise_study.py`):
- hold 20-50 ms at the bottom;
- alternate descents and ascents;
- keep each call at 2.5 ms or less.

### 3.4 Where to measure

![The 163 s headline run](figures/pipeline/pipeline_3_acquisition.png)

The headline run (policy `ModelledColumns` in `ps35/strategies.py`) measures:
- a uniform 1 Å grid of 400 fitted columns of 0.25 s, a quarter of each weighted towards the upper heights, which the energy weights most;
- 36 longer columns in the four bare-gold corner squares, which define the substrate curve.

Of its 163.0 s:

| Item | Time |
|---|---|
| Calibration | 3.5 s |
| Grid columns | 120.7 s |
| Their lateral settling | 17.7 s |
| Corner columns and their settling | 21.1 s |

Placing columns adaptively, refining only where a coarser grid fails, does not pay (`ps35/study_adaptive_placement.py`). It saves 28% of the time for 36% more energy error, because the energy needs many positions everywhere over the molecule.

### 3.5 Combining columns: the lateral model

`ps35/lateral_model.py` fits one Gaussian process per height, with a separable Matern 5/2 kernel applied in the eigenbasis of its two factors, so no G x G system is ever solved.

- **Fine structure.** Below about 1 Å the 1 Å grid cannot resolve the molecule. The share of each residual that is real structure is restored near the columns (`fine_structure`): 0.058 to 0.050 Hz, energy unchanged.
- **Substrate.** The substrate curve is the plain mean of the 36 corner columns. The model's own substrate estimate carried the molecule's long-range attraction and biased the energy positive in 98 of 99 runs ([section 4.5](#45-the-substrate-fix)).

### 3.6 From frequency shift to energy

`ps35/pes.py` inverts the exact forward model, the Bessel-weighted average of the force gradient over the oscillation, by a smoothest-curve fit with error bars.
- It recovers 150 meV test wells to 0.00%, where the standard Sader-Jarvis formula is up to 7% shallow.
- On the real data Sader-Jarvis is 6% shallow. Pushed back through the measurement formula, the exact conversion reproduces the stored curves to 0.001 Hz; Sader-Jarvis reproduces them only to 0.18 Hz.

The reference PES is the full stored volume converted the same way (`ps35/reference.py`).
- Zero is at 10 Å, with the bare-gold corners subtracted.
- It does not move with the fit's settings: 0.01 meV over eight orders of magnitude of smoothing.
- It is -95.3 meV at the current maximum and -105.8 meV at the deepest site.

### 3.7 The reconstruction

![The reconstruction](figures/pipeline/pipeline_4_reconstruction.png)

Rebuilt from the 163 s run's saved columns, the reconstruction is 2.105 meV rms from the reference over the molecule's 26,296 pixels, equal to the cached record to 1e-15. The offset is +0.52 meV and the largest error 8.47 meV.

| Site | Reference | Reconstruction | Stated 1-sigma |
|---|---|---|---|
| Co centre | -95.3 meV | -93.8 meV | 6.2 meV |
| Deepest pixel | -105.8 meV | -100.8 meV | 6.2 meV |
| Arm | -49.3 meV | -48.9 meV | 6.2 meV |

The stated error bars are about three times the actual error: conservative, not tight ([section 4.6](#46-error-bars)).

![The energy in three dimensions](figures/pipeline/pipeline_6_energy_3d.png)

Figure 6 shows the same comparison in three dimensions. Each shell marks the highest tip height at which the molecule-specific energy falls to -10, -20, -50 or -90 meV, in the reference PES from the full stored volume (a) and in the reconstruction from the 163 s run (b); heights are tip heights above the closest plane, drawn at twice the lateral scale. The reconstruction reaches every level, and its shells lie slightly lower than the reference's: by 0.02-0.04 Å on average over each shared footprint (rms 0.06-0.20 Å), and by about 0.2 Å within 3 Å of the Co at -10 meV. The footprints overlap by 90-97%, and the reconstruction's -90 meV footprint is 6% smaller. The deepest energy is -105.8 meV in the reference and -103.7 meV in the reconstruction. The molecule is drawn on the closest plane; its placement puts it 3.3 Å below that plane, a gap that is assumed, not measured.

### 3.8 Apex against bulk tip

![The apex under four hypotheses](figures/pipeline/pipeline_5_apex.png)

One frequency-shift channel cannot separate additive terms. On the real data the plan's one-sphere tip body collapses to a point r⁻⁶ source on the apex axis, and that point could equally be apex or tip body: the two models are the same to 1e-8 in χ². `ps35/decompose.py` therefore reports the apex under five labelled hypotheses, at the molecule-specific force minimum first (0.72 Å above the closest plane at the median pixel):

| Hypothesis | Force minimum, median / deepest (meV) | Closest plane (meV) |
|---|---|---|
| (i) plain split, sphere tip body | +6.0 / -5.2 | +42.5 / -5.2 |
| (ii) on-axis point counted as tip body | +10.2 / -3.2 | +55.3 / -3.2 |
| (iii) CO of free-atom strength plus a metal point behind it | -29 to -15 / -58 to -33 | -35 to -3 / -73 to -32 |
| (iv) on-axis point counted as apex | -34.2 / -66.5 | -41.7 / -84.9 |
| (v) whole molecule-specific energy, for scale | -43.2 / -87.2 | -54.0 / -105.8 |

The errors are kept apart:

| Error | Size |
|---|---|
| (a) statistical, 16 sub-grids | 0.6-0.9 meV |
| (b) acquisition, 211 s run (163 s plus a 48 s placement survey) | 2.8-4.8 meV rms per pixel for the apex hypotheses (i)-(iv); 2.6 meV for (v) |
| (c) model, from the twins | below |
| (d) spread between hypotheses | median 46.4 meV per pixel |
| (e) placement, 17 variants | at most 1.3 meV rms |

**Synthetic twins.** These are volumes generated with known substrate, tip body, apex and dipole (`ps35/twin.py`). Noise-free, the truth lies inside the hypothesis range on 93% of the sphere twin's pixels, 0% of the pyramid's and 76% of the pyramid with an apex dispersion tail. **Gate 3 is not met**, and no band is presented as the apex's error bar.

The apex-tail study (`ps35/study_apex_tail.py`) shows why. If the apex keeps a fraction α of its r⁻⁶ tail, the plan's split comes out too shallow in proportion: the apex error on the pyramid twin is 4.9 meV rms at α 0 and 49.7 meV at α 1. On the pyramid, χ² cannot see the failure.

| Study figure | Shows |
|---|---|
| ![Apex-tail study](figures/apex_tail_study.png) | the split's error as the apex keeps more of its tail |
| ![Apex tail on the real volume](figures/apex_tail_real.png) | the tail fit on the real volume |
| ![Decomposition](figures/decomposition.png) | the five hypotheses with every error component |

**Why these data cannot split apex from tip body, and what would.** This is a limit of the data, not of the code. The frequency shift measures only their sum, and the on-axis point above fits as either. Their distance laws differ, but the stored tail looks processed: its top plane, at 30 Å, is exactly -0.0100 Hz at every pixel, so it cannot calibrate the tip body. The current, zero from 3 Å up, places the molecule but says nothing about the tip body. TipVoxel's amplitude and phase only replay the stored frequency shift through its cantilever and PLL. Other measurements, none made here, could split them:
- the same tip over the molecule before and after picking up a CO, compared at the same scanner height: the tip body cancels in the difference, leaving the change at the apex;
- unprocessed long-range curves over bare gold, contact potential compensated, to fit the tip body and subtract its pull;
- the same tip over an adsorbate of known interaction.

### 3.9 The benchmark as an environment

![The baselines in the environment](figures/env_baselines.png)

`ps35/env.py` exposes the same instrument and scoring through `reset` and `step`, in the gymnasium style, without depending on gymnasium.

**Actions** are whole moves:
- a fitted column;
- a step-and-wait column (4-200 heights covering 0-10 Å);
- a constant-height pass (at most 60 s);
- finish.

**Observations** carry only what the instrument returns, at the asked positions. **The reward** is the error removed per second, or per move minus a time price.

**Agents and worlds.** The benchmark's three policies run as scripted agents. Generated volumes are provided for training, and the real volume is refused for training.

**Reproduction.** Eleven runs equal a fresh benchmark run in every record field, with bit-identical columns:
- three policies in the simulator default, published drift and tail-twin worlds;
- untracked 60 times drift;
- tracked 60 times drift at seed 2.

Runs cached on this Mac match exactly; those cached on a Linux machine agree to 1e-8 relative.

**Costs.** A 0.25 s column move takes 55-70 ms of computing, and a reward 1-6 ms.

```python
import sys; sys.path.insert(0, "ps35")
from env import TipEnv, Column, Finish, replay
env = TipEnv("simulator default")
obs, info = env.reset(seed=1)
obs, reward, terminated, truncated, info = env.step(Column(10.0, 10.0, duration=0.25, top_share=0.25))
obs, reward, terminated, truncated, info = env.step(Finish())
print(info["record"]["energy"]["rms_closest_plane_mev"])
episode = replay("simulator default", ("FittedColumns", dict(pitch=2.0, duration=0.25, top_share=0.5)))
env.close()
```

## 4. Benchmarks

### 4.1 Scoring

There is no official score, so the benchmark (`ps35/benchmark.py`) defines one.
- **Every run gets the same treatment:** one policy and one set of settings on a fresh instrument, under the same rules, scored against the reference PES.
- **Scores:** energy rms over the molecule mask at the closest plane; frequency-shift rms at held-out pixels; the coverage of the 95% error bars.
- **Floors:** the stored volume has about 0.02 Hz of pixel noise of its own. So no method that skips pixels can score below about 0.03 Hz, and plain interpolation levels off near 4-7 meV however long it measures.
- **Storage:** every run is cached by a hash of its settings, so a suite resumes and a report costs nothing. All 834 current runs are in `results/benchmark/runs.csv`.

### 4.2 Fitted columns against step and wait (Gate 2)

![Error against time](figures/gate2_error_vs_time.png)

On the same grid and at equal error, best variant against best variant: the median gain over the equal-error matches on the 1 Å grid with seeds 1-3 (robustness sweep), the set quoted throughout this README and in the pipeline figure. Step and wait was given its best wait (50 ms). In this noise model it reads white thermal noise only. Adding the detector noise that passes through the PLL would raise its 10 ms read noise with the published Q (31 to 47 mHz) and the noisy sensor (56 to 121 mHz) but lower it with the quiet sensor (56 to 29 mHz), so the comparison leans towards step and wait in those two cases and is not a lower bound for every sensor.

| Case | Frequency shift | Energy |
|---|---|---|
| Simulator default, Q 3,000 | 2.8 times faster | 2.4 times |
| Published Q, 10,000 | 3.2 times | 4.9 times |
| Noisy sensor, 62 fm/√Hz | 2.0 times | 1.8 times |
| All 11 robustness cases with tracking or no drift | 2.0-3.9 times (median 3.1) | 1.8-4.9 times (median 2.4, 10 cases) |

The standard suite, run first on seed 1 only but over the 0.5, 1 and 2 Å grids, gives 3.8 / 3.4 / 2.1 times in frequency shift and 3.1 / 5.0 / 1.8 times in energy for the same three cases; the two sets are not mixed. Every single equal-error match is above 1: the lowest best-against-best matches are 1.32 in frequency shift and 1.51 in energy (1.27 and 1.11 across all pairings, plain against plain, both with the noisy sensor). Weighted fitted columns get below the organizers' 5.8 meV in 129 s on a 2 Å grid; step and wait needs 565 s. The figure `figures/gate2_error_vs_time_cases.png` repeats the comparison for each noise case.

### 4.3 Every method at equal time

Simulator default. The best energy error each method reaches within a time budget, from `results/benchmark/runs.csv`. Each entry is the mean of seeds 1-3 where all three were run, and seed 1 otherwise.

| Budget | Lateral model | Fitted columns | Step and wait |
|---|---|---|---|
| 165 s | **2.58 meV** (163 s, 1 Å, 0.25 s, 3 seeds) | 5.46 meV (129 s, 2 Å, 1 s, seed 1) | no run fits |
| 265 s | **2.11 meV** (261 s, 1 Å, 0.5 s, 3 seeds) | 4.97 meV (245 s, 2 Å, 2 s, seed 1) | 8.00 meV (231 s, 2 Å, seed 1) |
| 600 s | **1.85 meV** (580 s, 0.5 Å, 3 seeds); 1.50 meV on seed 1 with weighted columns | 4.48 meV (455 s, 1 Å, 1 s, 3 seeds) | 5.04 meV (565 s, 2 Å, seed 1) |
| 2,100 s | 1.50 meV (572 s, seed 1) | 3.86 meV (871 s, 1 Å, 2 s, 3 seeds) | 3.68 meV (2,019 s, 1 Å, 3 seeds) |

The organizers' pipeline, given the full 19-hour volume, is 5.8 meV. At equal time the lateral model's energy error is below that of interpolated columns in 14 of 14 runs.

### 4.4 Robustness

![Robustness](figures/robustness.png)

There are 14 cases:
- the simulator default, published Q, and the noisy and quiet sensors;
- PLL gains halved and doubled;
- drift of 30 pm/h and 60 times that, each with and without tracking, plus lateral-only drift;
- three generated volumes, each scored against its own reference.

Each case ran with seeds 1-3, 804 runs in all. The lateral model's energy error near 163 s (means of three seeds):

| Case | meV |
|---|---|
| Simulator default | 2.6 |
| Published Q | 2.1 |
| Quiet sensor | 2.2 |
| Noisy sensor | 3.4 |
| PLL gains halved / doubled | 2.3 / 2.6 |
| 30 pm/h drift, tracked (178 s) | 2.1 |
| 60 times drift, tracked (178 s) | 2.7 |
| 60 times drift, untracked | 38.6 (every method fails) |

On the generated volumes, at 261 s, the lateral model is the best run of any method: 1.4 / 1.3 / 1.4 meV.

### 4.5 The substrate fix

The substrate curve used to come from the lateral model itself. It now comes from the 36 corner columns. The option was chosen on the real volume's seed-1 runs and adopted only if it also lowered the error on the held-out sets:

| Runs | Role | Before -> after (meV) | Lower in |
|---|---|---|---|
| Generated volumes, seed 1 (9) | held out | 3.63 -> 1.83 | 9 of 9 |
| Real volume, seeds 2-3 (48) | held out | 2.49 -> 2.19 | 40 of 48 |
| Generated volumes, seeds 2-3 (18) | held out | 2.66 -> 1.67 | 17 of 18 |
| Real volume, seed 1 (29) | where it was chosen | 2.71 -> 2.12 | 29 of 29 |

The energy offset was positive in 98 of 99 runs before; it is positive in 51 now. The headline at 163 s barely moves (2.45 -> 2.58 meV over three seeds), because about -0.5 meV of column-fit offset is no longer cancelled.

### 4.6 Error bars

- **Frequency shift.** The 95% bars cover 94-98% at the median run (lowest 86%) over the 11 cases with tracking or no drift.
- **Energy.** The lateral model's bars cover 100% at the median run and at least 98.5% in every run, so they are too wide: σ is about 2.5 times the rms error (5.6 against 2.2 meV on the real volume).
- **Substrate part.** It falls within 1.96 σ in 100% of 104 runs, against 3% before the substrate fix.

### 4.7 Beyond CoPc

The code was written for one volume and assumed CoPc in six places: Q from lateral contrast, a fixed molecule mask and sizes in pixels, four-fold placement, four bare corners, the CoPc geometry in the twin generator, and a stiffness stored in the file. A feasibility test on generated volumes, with the code unchanged, showed what that cost. Over a single gold adatom, which gives almost no lateral contrast, Q self-calibration returned 4,584 to 9,913, or no damping at all, against a true 3,000. The -20 meV molecule mask was empty for so weak an adsorbate, and scoring crashed; scored over a relative mask set by the test, the lateral model's energy was 20.8 meV off with the calibrated Q (5,915) and 1.01 meV off with the true one. Placement wrapped angles modulo 90 degrees, so pentacene at 98 degrees came out at 8 degrees with its atoms 6.37 Å off.

Six changes now cover these cases. Each is an option, or acts only where the old code failed, so every CoPc and twin result is unchanged bit for bit: run keys are unchanged, and old and new code give identical records and saved columns for five cached runs.

| Change | What it does | On generated volumes (`ps35/check_generality.py`) |
|---|---|---|
| 1. Q on weak contrast (`instrument.py`) | The lateral steps' Q is used only if the fit's relative error on the damping is at most 0.1 and the fitted step between the two positions at least 0.6 Hz. Otherwise Q comes from a ring-down value passed in (`ring_down_q`) or from height steps at the closest plane (5.0 s more), and the run's record carries `damping_fallback` | Pentacene passes (0.013 and 3.43 Hz; Q 2,993 against 3,000). The adatom is flagged on both seeds (lateral Q 5,916 and 5,718), and height steps give 3,048 and 2,923; a ring-down Q is used with no extra reading. CoPc passes with room (at most 0.025 and at least 5.5 Hz over nine calibrations in `check_instrument.py`) |
| 2. Molecule mask and sizes (`reference.py`) | A relative mask (`molecule_fraction` of the deepest closest-plane energy) or a given one (`molecule_mask`); an empty mask is refused at build and before any acquisition. Kernel and corner squares in Å (`kernel_a`, `corner_a`), each axis with its own pixel size | On the adatom the default -20 meV mask is refused (deepest -6.33 meV); a fraction of 0.2 gives a reference 0.006 meV from the generator's truth. On 0.10 x 0.15 Å pixels the 0.5 Å kernel is 5 x 3 pixels and the 1 Å corners 10 x 7 (x by y); that reference is 0.897 meV from its truth |
| 3. Placement for any symmetry (`locate_molecule.py`) | `locate(symmetry=n)` treats the molecule as n-fold and reports angles modulo 360/n. The geometry is checked first: every atom turned by 360/n must land within 0.05 Å of an atom of its element | Pentacene at 98 degrees with `symmetry=2`: 98.00 degrees, atoms 0.000 Å off. The default 4 is refused before any fit (after a 90-degree turn an atom lies 4.71 Å from any atom of its element), naming n = 1, 2 |
| 4. Any substrate region (`reference.py`, `strategies.py`, `lateral_model.py`) | `substrate_mask`, a mask or rectangles in Å, replaces the four bare corner squares. Each connected part gets the extra columns a corner square had (9 with the lateral model, 4 with fitted columns or step and wait), a region of more than four parts shares the four squares' total (36 or 16) by size, curves are weighted by part size, and a generated volume's truth is referred to the same region | Two pentacene rows whose ends cover all four corners: with the bare strip between them as the region (1,540 pixels), the 9 extra columns all fall inside it and the reference is 0.577 meV from the truth. A speckled region of 121 parts gets the lateral model's 36 positions, all distinct |
| 5. Other geometries (`twin.py`) | `--geometry any.xyz` generates a volume for any planar molecule; parameters for elements the spec lacks come from tables of 21 elements and are stored in the file | Pentacene (C22H14), the adatom (Au1) and the layer (C44H28) pass TipVoxel's validation; where 0.02 Hz of pixel noise was asked for, the stored frequency shift is 0.0201-0.0202 Hz from the sum of the true parts |
| 6. Stiffness (`pes.py`, `noise.py`, `instrument.py`, `reference.py`) | `stiffness_n_per_m` for a file without 'spring_constant', which TipVoxel's format does not require | Refused by name without it; with 1,800 N/m the instrument calibrates (Q 3,024 against 3,000) and a column gives -5.076 Hz at the closest plane against -5.000 stored |

Two fixed sizes went with these. `grid_floor` used the x grid for both axes, so a 200 x 150 frame raised an IndexError, and `check_reference.py` took the frame as 200 x 200 pixels; the grid floors on that frame now equal those of the same frame turned by 90 degrees to 1e-15. A generated volume's reference options are now part of every run key and of the saved reference's name, so two references of one volume share neither a cached run nor a truth, in the benchmark or the environment (in the test their truths differ by up to 19.8 meV).

End to end, with the lateral model on the 1 Å grid, one run each (seed 1). Errors are rms; the energy is against the volume's own reference and, in brackets, against the generator's truth:

| Generated volume | Frame | Simulated time | Frequency-shift error | Energy error (against the truth) |
|---|---|---|---|---|
| Pentacene, two-fold, at 98 degrees, with another sensor (30,210 Hz, 1,800 N/m, 60 pm) and 0.02 Hz pixel noise | 200 x 150 pixels of 0.12 Å | 174.0 s | 0.0383 Hz | 1.38 meV (1.50) |
| A single gold adatom, Q from height steps (3,048) | 160 x 160 of 0.1 Å | 118.4 s | 0.0175 Hz | 0.86 meV (0.86) |
| Two pentacene rows with no bare corner, the strip between them as substrate | 140 x 200 of 0.12 Å | 150.1 s | 0.0616 Hz | 1.46 meV (1.38) |
| Pentacene on anisotropic pixels | 180 x 110 of 0.10 x 0.15 Å | 130.2 s | 0.0540 Hz | 2.30 meV (2.02) |

The same setting on CoPc gives 2.11 / 2.37 / 3.26 meV over seeds 1-3. On pentacene the energy bars cover 100%, and on the 2 Å grid fitted columns are 3.69 and 2.16 times faster than step and wait at equal energy error; the frequency-shift gain, 4.05 times, rests on errors only 1.00-1.05 times the grid's floor.

**Refusals.** What cannot work is refused by name before any reading is taken: a file without 'spring_constant' when no stiffness is passed, or without 'resonance_frequency' or 'oscillation_amplitude', or without a current-noise profile when noise is on; a molecule fraction outside (0, 1); a top height above the data, or above the 10 Å lattice of a generated volume's truth (before any instrument is built); a ring-down Q that is not a positive number; fewer than two lateral steps; a reference put into the benchmark's store by hand, whose options its run key would not hold; the default mask on the adatom; four-fold placement of pentacene.

**What this does not show, and what stays CoPc-specific.** Every volume above comes from the same twin generator and TipVoxel dynamics as the CoPc twins, and the pentacene placement uses the template's own current model. So this shows the code working on other frames, sensors, molecules and substrate regions, not the physics of other materials; no second real dataset exists to test that. The height-step Q runs high, +2.2% on average at Q 3,000 over 12 seeds (2.9% rms, at most 4.8%), for a reason not yet found, so its stated error is the fit's own doubled. `decompose.py` and `study_apex_tail.py` keep the -20 meV molecule mask, the 5- and 10-pixel kernel and corners and angles modulo 90 degrees; `audit_dataset.py` still needs 'spring_constant'; and the placement's symmetry disc and harmonic annulus are sized for CoPc ([section 8](#8-limitations-and-open-questions)).

## 5. Time and space complexity

Two clocks are kept apart. **Simulated acquisition time** is the simulator's total dwell plus a settling hold of three stage time constants (about 45 ms) after every lateral jump; lateral moves and all computing cost nothing on it, and it is the quantity the challenge minimises. **Computing time** is wall-clock time on the host: integrating the probe dynamics, fitting, the lateral model and scoring.

For fitted columns on a grid of pitch h, acquisition is 3.47 s of calibration + G x t_col + 36 x t_extra, with G = (floor(19.9/h) + 1)^2 and t_col = 0.347 s for 0.25 s columns (the duration plus about 0.1 s of holds and settling). It grows as d/h^2. Where the lateral steps cannot fix Q ([section 4.7](#47-beyond-copc)), height steps add 5.0 s to the calibration; with another substrate region the lateral model's 36 extra columns become 9 per connected part, and a region of more than four parts shares the 36 by size (fitted columns and step and wait: 4 per part, 16 shared). Computing is dominated by simulator calls: a column always makes 116-126 glide calls plus 18 settling calls whatever its duration, because a glide is 100 commands and a longer column only lengthens each call. So computing grows as 1/h^2 but hardly with d. Step and wait is the other extreme: 2.6 s of simulated time per 32-height column for 150-165 ms of computing.

Symbols: L = 200 x 200 = 40,000 lattice pixels; n_z = 100 heights over 0-10 Å; V = 200 x 200 x 3,001 stored values per channel (two channels); G = n^2 grid columns (n = 10 / 20 / 40 at 2 / 1 / 0.5 Å) plus 36 corner columns; N = simulator calls in one move; k = map lookups per call; p = 25 column-fit parameters; q = 40 conversion basis functions; s = 11, the drift patch side; A = 57 atoms; C_f = 625 fit columns; n_q = 54-67 quadrature nodes; F = least-squares runs; C = columns taken so far in an episode; M <= C distinct positions; L_mol = 26,296 molecule pixels; R = cached runs.

Sources of the measured numbers: (P) the research log `PS3.5_PLAN.md`; (C) derived from the code; (M) micro-benchmark on synthetic arrays on this Mac with two math threads, under load from another job, so they lean slow; (L) a check's saved log; (E) the cost note in `env.py`, measured by `check_env.py`.

| Stage | Time | Space | Measured | Dominant operation |
|---|---|---|---|---|
| 1. Simulator call (`fast_reader.FastSimulator`) | O(k log N_z) per call: each of the k RK45 right-hand sides is one 2x2x2 trilinear lookup per channel after three binary searches; k is about 9 for the shortest calls and grows with the dwell. TipVoxel's own reader makes the same lookups but decodes a compressed (40, 40, 64) chunk for each | O(V) per process, read once; O(1) per call added to a call history | 0.5-0.9 ms per call against 11-31 ms with TipVoxel's reader, 23-34 times faster; 1.5 s and about 1 GB to load (P). One lookup costs 31 µs from memory and 750-860 µs from compressed chunks (M) | `solve_ivp` right-hand sides; Python overhead per lookup, not the volume's size |
| 2. One fitted column (`observer.fit_curve`, `noise.py`) | O(N) simulator calls with N = 116-126 + 18 at every duration; the fit is O(20N p + N p^2 + 31 p^3) (a basis on a 20 times finer time grid, whitening, the normal matrix, a 31-step GCV scan). The noise covariance costs O(N p): differencing the accumulated phase makes it tridiagonal, so a banded Cholesky whitens it exactly. Pass pixels: O(c B^2) per chunk of B = 200 | O(20N p) for the basis | 0.25 s column move 55-70 ms (E); the fit itself 1.3 ms at N = 117 for every duration from 0.25 to 2 s; whitening 0.23-0.25 µs per reading from N = 10^3 to 10^5, where a dense Cholesky takes 20-144 ms at N = 1,000-2,000 (M) | the simulator calls; within the fit, the normal matrix and the GCV scan |
| 3. Self-calibration and drift (`instrument.calibrate`, `drift.py`) | Calibration: 3,410 calls, then a search for the stage time constant of up to about 450 evaluations, each O(4 N_leg p + N_leg p^2) with N_leg = 1,250. Drift check: one patch of s^2 pixels at 6 calls each, a dense patch fit O(c s^6), 8 Gauss-Newton steps; checks at 4, 8, 16 ... s up to 256 s, so O(log T) per run | O(calls) for the readings, O(s^2) for the patch | calibration 3.47 s simulated (C), 2-3 s of computing (L); drift reference 5.4 s once, each check 1.6 s (P); tracking added about 3 s of computing to a 45 s run with 3 checks (L) | simulator calls, then the time-constant search |
| 4. Frequency shift to energy (`pes.py`, `reference.py`) | Conversion matrix O(n_z 32 q + 4000 q + q^3 + n_z^2 q), built once; applying it is O(L n_z^2). One column's smoothest fit: up to 73 smoothing weights x O(q^3) plus O(q n_z^2) for its errors. Reference: O(V) to read, O(L n_z) to sample and filter, O(L n_z^2) to convert | O(n_z^2) for the matrix; the reference build holds 480 MB of float32 frequency shift, then O(L n_z) float64 fields of 32 MB each | matrix built in 3 ms and applied to 200 x 200 x 100 in 6 ms (M); a twin's reference about 2 s and 0.9 GB (E) | reading the volume, then one [L, n_z] x [n_z, n_z] product |
| 5. Combining columns (`lateral_model.estimate_volume`) | One Gaussian process per height with a separable kernel K_y ⊗ K_x (Matern 5/2), applied in the factors' eigenbasis, so there is no solve of size G. Per height: 22 eigendecompositions of n x n, about 1,200-1,300 likelihood evaluations of O(G), prediction O(L n), fine structure O(G + L). Total O(n_z (22 n^3 + 1,300 G + L n)) + O(G n_z^2) + O(L n_z^2) for the energy error bars; a plain GP would be O(n_z G^3) | O(L n_z) per output field (mean, variance, fine structure, std); O(n_z n^2) eigenvectors | 1.6 / 1.9 / 2.6 s for 10^2 / 20^2 / 40^2 columns onto 200 x 200 x 100; 10.6-20.3 ms per height to fit, of which 0.5-2.5 ms eigendecompositions; error bars 0.55 s (M); the 163 s run's estimate 2.4 s (E); a rescore 2.8 s (L) | the Nelder-Mead likelihood search, then the O(L n_z^2) error-bar contraction |
| 6. Benchmark run (`benchmark.run_one`, `rescore`) | stage 3 + (G + 36) x stage 2 + stage 5 + scoring O(L n_z^2) + held-out distances O(L log M) with a k-d tree; rescore is stage 5 + scoring with no simulator; equal-error curves O(R log R) each; a cache lookup O(1) by a sha1 key | O(V) + the reference + the call history per process; O(G n_z) saved columns per run on disk | 163 s run: about 63,900 calls (C) and about 32 s of computing (E); 67-run suite: 16.7 h simulated in 170 min of computing (P); about 1.2 GB per process (C) | simulator calls, about 87% of the 32 s |
| 7. Placement and decomposition (`locate_molecule.py`, `decompose.py`) | Placement: 8 starts x up to 200 evaluations x O(n_h A N_pix) with N_pix = 10,000, n_h = 3; the spread runs 18 of these. Decomposition: F x up to 300 evaluations x O(A C_f n_q), with F = 33-36 shape fits + 48 CO grid fits; maps O(A L) per hypothesis; each bootstrap draw O(L n_z (38 + 2 n_z)) plus about 20 warm fits and 30 maps | O(A C_f n_q) per fit array (19 MB); O(A L) per map array (18 MB) | placement 3.3 s, 17 variants 66 s; survey pass 48 s simulated, 9 s of computing; decomposition 48 s on the full volume and 50-61 s on 163 s runs; draws 12-20 s each (L); whole check 36 min alone (P), 37 min and 1.29 GB in the logged rerun (L) | inverse-sixth-power and sphere sums over atoms x columns x nodes inside `least_squares` |
| 8. Environment (`env.py`) | step = the move (stage 2) + the reward O(C n_z + M log M + L_mol log M); the reward is recomputed from all columns each step, so an episode's rewards cost O(C^2 n_z + C L_mol log M); reset = stage 3 | O(V) + the reference + O(C n_z) column buffers (doubled when full) | column move 55-70 ms; 32-height step column 150-165 ms; reward 1-6 ms (2.0-3.7 ms below 120 columns, 5-6 ms at 416-436); reset 1.7 s; the 163 s episode about 32 s; 1.5-1.8 GB with a fresh benchmark run in the same process (E) | the move's simulator calls; for the reward, Delaunay triangulation and point location at 26,296 pixels |

**How a full run scales.**

- *The 163 s headline* (1 Å grid, 0.25 s columns, 36 corner columns of 0.5 s): 3.47 + 400 x 0.347 + 36 x 0.587 = 163.5 s simulated and about 63,900 simulator calls (C), with about 32 s of computing, 2.4 s of it the estimate (E). Computing is about a fifth of acquisition.
- *Grid pitch.* Halving h quadruples G: at 0.25 s columns, 2 / 1 / 0.5 Å give 59.3 / 163.5 / 580.2 s (C). Column computing scales the same way. The lateral model does not: 1.6 to 2.6 s from 10^2 to 40^2 columns (M), because at n <= 40 its cost is the likelihood search at each height, not the O(n^3) factorisations.
- *Column duration.* 0.25 to 0.5 s takes 163.5 to 261.0 s on the 1 Å grid and 580.2 to 970.4 s on the 0.5 Å grid (C). The number of calls is fixed and the fit costs 1.3 ms at any duration (M), so computing barely changes.
- *Number of columns.* Everything per column is linear on both clocks, except the environment's reward, recomputed from all columns at each step: about quadratic, 3.4 s summed over 436 columns (M).
- *Heights.* n_z costs no acquisition time, because the lattice heights are read off each fitted curve. Computing grows linearly with n_z in the lateral model and quadratically in the conversion, scoring and energy error bars (O(L n_z^2)); memory grows as O(L n_z), 32 MB per float64 field at n_z = 100.
- *Drift tracking* adds 5.4 s once and 1.6 s per check; the interval doubles from 4 s to 256 s, so a run of a few minutes makes O(log T) checks. The tracked headline takes 178 s (P).

**What limits memory.**

- *The stored volume*: 200 x 200 x 3,001 values x 2 channels x 4 bytes = 960 MB, read whole by each process. Processes do not share it, so each benchmark worker holds about 1.2 GB; five workers swapped on a 16 GB machine and took 4.7 h for a suite that three finish in 9 minutes (P).
- *Lattice fields* are O(L n_z): 32 MB per float64 [200, 200, 100] array. The reference keeps three, the lateral model's output four.
- *Call histories* grow with every call and are never trimmed: about 920 bytes per call, about 59 MB for the 163 s run (M).
- *Peaks*: 1.5-1.8 GB per process for an episode plus a fresh run (E), 1.29 GB for the decomposition check (L); `check_env.py` fails any child above 2.0 GB.

Code locations for each claim: simulator lookup `vendor/TipVoxel/TipVoxel_1_1.py` (searchsorted and the 2x2x2 hyperslab) and `probe_dynamics.py` (one lookup per right-hand side); column fit `observer.fit_curve` and `observer.whiten` (banded Cholesky); calibration `instrument.calibrate` and `observer.calibrate_dynamics`; conversion `pes.conversion_matrices`; lateral model `lateral_model` (separable kernel eigendecompositions, Nelder-Mead, error-bar contraction); scoring and the k-d tree `reference.py`; decomposition `decompose.py` and `study_apex_tail.py` (fit step 8, at most 300 evaluations, CO grid 3 x 4); environment `env.py` (column buffers, reward).

## 6. Supporting artefacts

| Path | Contents |
|---|---|
| `results/benchmark/runs.csv` | every current benchmark run (834 rows): case, policy, settings, seed, simulated and computing time, simulator calls, calibrated Q and τ, frequency-shift and energy errors, error-bar coverage, drift-tracking statistics, and the truth scores on generated volumes |
| `results/benchmark/summary.json` | the standard suite: floors, the organizers' baseline, per-case comparisons |
| `results/benchmark/robustness_summary.json` | the robustness sweep: per-case rankings, equal-error gains, seed ranges |
| `results/decomposition/real.json` | the apex hypotheses on the full volume, every error component, placement variants |
| `results/decomposition/real_fast_163s.json` | the same from the 163 s run plus its survey |
| `results/decomposition/twins.json` | the decomposition on the three synthetic twins against their truth |
| `results/checks/*.log` | the output of every check script, including `check_generality.py` for other systems, each ending in its pass line |
| `figures/pipeline/*.png` | the seven end-to-end figures above, 0-6 (`ps35/make_readme_figures.py`) |
| `figures/*.png` | the benchmark, robustness, apex-tail, decomposition and environment figures |
| `data/copc_geometry/copc.xyz`, `data/copc_source/*.cif` | the molecule's coordinates and the two crystal structures they come from |

Every check was run again on 17 Dec (14:38-15:05 IST) on the final code, which adds the options for other systems ([section 4.7](#47-beyond-copc)), one at a time with two math threads. The decomposition check ran on the same code from 13:56 to 14:33 in a copy of the project, because it rewrites the decomposition results and figure in place; its saved arrays equal the earlier ones by sha256, its JSON results differ only in timing and memory fields and in the output paths they record, and its figure is byte-identical. Every line of the earlier logs is reproduced apart from timings, memory, two unseeded random seeds in `check_env.py` and two notes in `check_decompose.py` on where it ran. Computing times and resident peaks vary between runs: `check_fast_reader.py`, `check_drift.py` and `check_env.py`, which gained no new part, took 13-14% longer than in the earlier logs (19 to 22 s, 183 to 209 s, 515 to 584 s), and the decomposition check 26% less (2,959 to 2,199 s). The computing costs quoted in sections 3.9, 5 and 9 were measured on the earlier runs; these logs give 58-79 ms per column move, 167-184 ms per step column, 2.2-6.5 ms per reward and a reader 22-29 times faster than TipVoxel's (0.55-1.14 against 12.6-33.4 ms per call). Time is wall-clock, memory the peak resident size reported by `/usr/bin/time -l` (for `check_env.py` and `check_generality.py`, which run each job in a child process, the largest child); the count in brackets is the number of ok lines in the log.

| Check | What it verifies | Result | Time | Peak memory |
|---|---|---|---|---|
| `check_fast_reader.py` | FastSimulator gives readings identical to TipVoxel's own Simulator | identical readings | 22 s | 1.10 GB |
| `check_noise.py` | the noise model reproduces the three published noise formulas within 2%; a file without 'spring_constant' is refused by name and opens with `stiffness_n_per_m` | all checks passed (27 checks) | 1 s | 0.23 GB |
| `check_instrument.py` | column and pass accuracy and error bars on the simulator; self-calibration, its damping test, and the height-step and ring-down fallbacks on a file with almost no lateral contrast | all checks passed (18 checks) | 46 s | 1.11 GB |
| `check_pes.py` | the exact forward model and conversion on 150 meV test wells; a simulator column's energy; the stiffness from the file or passed in | all checks passed (12 checks) | 6 s | 1.13 GB |
| `check_drift.py` | drift velocity and corrected errors for drift from 0 to 5e-3 Å/s | all checks passed (18 checks) | 209 s | 1.12 GB |
| `check_reference.py` | the reference PES against the stored curves, the audit and the organizers' pipeline; the options for other systems, bit-identical to the default at CoPc's values | all checks passed (27 checks) | 15 s | 2.34 GB |
| `check_strategies.py` | the policies' error bars and time predictions; extra columns over any substrate region | all checks passed (19 checks) | 121 s | 1.51 GB |
| `check_twin.py` | the synthetic twins' format, forward model, parts and determinism; another geometry (a gold adatom) | all checks passed (42 checks) | 34 s | 1.71 GB |
| `check_locate_molecule.py` | molecule placement from the current on twins and the real volume; a two-fold molecule (pentacene) at four angles, and the default four-fold symmetry refused for it | all checks passed (17 checks, 147 s) | 148 s | 0.17 GB |
| `check_lateral_model.py` | the lateral model against interpolation; every run scored with the corner substrate curve; blocks and weights for any substrate region | all checks passed (19 checks) | 24 s | 1.92 GB |
| `check_benchmark.py` | the cache, scoring, equal-error comparisons and figures; grid floors on a frame that is not square; an empty molecule mask refused before anything is acquired | all checks passed (45 checks) | 75 s | 2.94 GB |
| `check_decompose.py` | the decomposition reproduces the apex-tail study; rebuilt runs equal their cached scores | all checks passed (82 checks) | 2,199 s | 1.29 GB |
| `check_env.py` | the environment reproduces the benchmark run for run; rules, leaks and costs | all checks passed (46 checks) | 584 s | 1.74 GB |
| `check_generality.py` | the options for other systems end to end on four generated volumes (pentacene, a gold adatom, two molecule rows with no bare corner, anisotropic pixels): references, Q calibration, benchmark runs and run keys, placement, the environment, substrate regions, and contents or options that must be refused | all checks passed (53 checks) | 303 s | 1.52 GB |

## 7. Reproduce

```bash
git clone https://github.com/yunusedogan/TipVoxel vendor/TipVoxel
git -C vendor/TipVoxel checkout v1.1.0
python3.11 -m venv .venv
.venv/bin/pip install -r requirements-lock.txt
```

Download `CoPc_Current_FrequencyShift_clean.h5` from [Zenodo 25105350](https://doi.org/10.5281/zenodo.25105350) into `data/zenodo_25105350/`. Run everything from the repository root with `.venv/bin/python -I`. Setting `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS` and `VECLIB_MAXIMUM_THREADS` to 2 keeps each process near one core pair.

| Step | Command | Cost |
|---|---|---|
| Twins (synthetic volumes) | `ps35/twin.py --name twin_sphere --preset sphere` (also `pyramid`, `pyramid_tail`; `--geometry other.xyz` for another planar molecule) | 25-40 s and 1.5 GB each |
| Benchmark suites | `ps35/benchmark.py`, `--suite model`, `--suite robustness --seeds 1 2 3` | the standard suite took 170 minutes of computing |
| Benchmark report and figures | `ps35/benchmark.py --report` | seconds, from the cache |
| Decomposition | `ps35/decompose.py` | about 36 minutes with every draw |
| Figures in this README | `ps35/make_readme_figures.py` (figures 0-6; `--only N` for figure N) | 50 s, 1.48 GB |
| Result tables | `ps35/export_results.py` | seconds |
| Checks | `ps35/check_<name>.py`, one at a time | see the table in section 6 |
| Environment check | `ps35/check_env.py` (`--quick` for a short version) | about 10 minutes (584 s in the logged run; 2-3 with `--quick`) |
| Generality check | `ps35/check_generality.py` (its volumes go to a temporary folder outside `data/`) | about 5 minutes (303 s in the logged run; largest child 1.52 GB) |

The reference (`data/derived/reference.npz`) is built on first use. Generated data (the benchmark cache, the decomposition outputs, the twins) stays in `data/` and is not stored in this repository. Most scripts need up to about 2 GB of memory; `check_benchmark.py`, which runs the benchmark inside its own process, peaks at about 3 GB (2.94 GB in the logged run, 3.28 GB in the one before); `check_reference.py` needs 2.3 GB and `check_lateral_model.py` up to 2.6 GB (1.92 GB in the logged run, 2.55 GB in the one before).

## 8. Limitations and open questions

- **Apex against tip body is not resolved by the data.** The spread between hypotheses (46 meV per pixel) is set by how apex and tip body are defined, and no twin yet reproduces the real regime: an on-axis r⁻⁶ source of about 50 eV Å⁶ shared between a CO and the metal behind it. Gate 3 as written is not met; [section 3.8](#38-apex-against-bulk-tip) says why these data cannot meet it and what data could.
- **Energy error bars are conservative.** They are about 2.5-3 times the actual error, because the field term counts white scatter in full. The extra corner columns keep a +0.6 meV bias from the column fit at 7.5-10 Å.
- **The noise model is white across the surface.** The real file's noise is correlated across the surface and 1.2-1.3 times larger above 6 Å. Step and wait reads white thermal noise only in this model. With the detector noise that passes through the PLL added, its 10 ms read noise rises with the published Q (31 to 47 mHz) and the noisy sensor (56 to 121 mHz) but falls with the quiet sensor (56 to 29 mHz) and the slow PLL (56 to 31 mHz). The gains therefore lean towards step and wait in some cases and against it in others. The benchmark has not been rerun with this readout.
- **In the benchmark drift was tested in one direction** (+y and down), and tracking is what keeps the corner columns, measured last, where they were asked. Prototype runs outside the benchmark (seed 1, 60 times drift, the lateral model on the 1 Å grid with 0.25 s columns), with the lateral drift along -x, +x or -y or the vertical drift upward, give 2.36-2.62 meV with tracking, against 2.62-2.91 meV over three seeds in the benchmark's direction. Upward drift doubles the frequency-shift error (0.130 against 0.059 Hz), all of the excess at 0-1 Å (`PS3.5_PLAN.md`, "What the feasibility tests showed", point 3).
- **The environment scores free agents with interpolated columns.** The lateral model needs a grid, and no scattered-column estimator exists yet. Step-column error bars are read noise only.
- **Other systems are tested on generated volumes only.** Every volume in [section 4.7](#47-beyond-copc) comes from the same generator and dynamics as the CoPc twins, and the pentacene placement is in-model, so they test the code, not other physics. In the two-row layer the generator's molecule terms still average -14.4 meV over the bare strip at the closest plane, the tip body's attraction from both rows; the corner squares it replaces lie on the rows' ends and carry -46.1 meV.
- **The Q fallback is biased.** Height-step Q is 2.2% high on average at Q 3,000 (12 seeds, at most 4.8%), and on the adatom a Q 5% or 10% too high raises the lateral model's energy error from 1.01 to 2.86 or 4.04 meV, 0.3-0.4 meV per 1% (a Q 5% too low gives 0.84 meV). Its stated error is the fit's own doubled, after which the errors are 0.90 times the stated ones (rms). Its 5.0 s are not in the policies' predicted times.
- **Some parts remain CoPc-specific.** `decompose.py` and `study_apex_tail.py` (the -20 meV mask, the 5- and 10-pixel kernel and corners, angles modulo 90 degrees), `audit_dataset.py` (it needs 'spring_constant'), the placement's symmetry disc and harmonic annulus (sized for CoPc; `symmetry_placement` takes others), the pyramid twin's dipole (it needs a charge for every atom class of a new molecule) and the environment's interpolated columns (a plain mean over the substrate region). A substrate region of more than four parts gives its smallest parts no extra column, so they drop out of the policy's substrate mean while the reference averages every pixel.
- **Simulator loopholes we do not use.** Without noise the dwell can shrink to nothing, and `reset` returns true values for free. Every result here is under the noise model with a single reset.

## 9. Repository layout

| Path | Contents |
|---|---|
| `ps35/fast_reader.py` | TipVoxel on an in-memory volume: identical readings, 23-34 times faster |
| `ps35/observer.py`, `ps35/noise.py` | equations (1) and (2), column and pass fits with error bars; the noise model |
| `ps35/instrument.py`, `ps35/drift.py` | the only door to the simulator: rules, self-calibration (Q from height steps or a supplied ring-down value where lateral contrast is too weak), moves, drift correction |
| `ps35/pes.py`, `ps35/reference.py` | frequency shift to force and energy; the reference PES, the scores, the organizers' pipeline; options for other systems (a relative or given molecule mask, kernel and corners in Å, any substrate region, another top height, a stiffness for files without one) |
| `ps35/strategies.py`, `ps35/lateral_model.py` | acquisition policies and the lateral Gaussian-process model; extra columns and the substrate curve over any substrate region |
| `ps35/benchmark.py`, `ps35/benchmark_figure.py` | every policy under the same rules, cached runs, equal-error comparisons, figures; a generated volume's reference options in its run key |
| `ps35/twin.py`, `ps35/locate_molecule.py`, `ps35/make_copc_geometry.py` | synthetic volumes with known parts, of CoPc or any planar molecule (`--geometry`); molecule placement for any n-fold molecule (`symmetry`, checked against the geometry); the CoPc geometry |
| `ps35/study_apex_tail.py`, `ps35/decompose.py` | the apex-tail study and the decomposition into labelled hypotheses |
| `ps35/env.py` | the benchmark as a step-by-step environment |
| `ps35/audit_dataset.py`, `ps35/dynamics_probe.py`, `ps35/noise_study.py`, `ps35/study_adaptive_placement.py` | the measurements behind the plan's sections 2-5 |
| `ps35/make_readme_figures.py`, `ps35/export_results.py` | the figures and result tables in this README |
| `ps35/check_*.py` | the checks in section 6, each printing pass or fail; `check_generality.py` runs the options for other systems end to end on generated volumes |
| `PS3.5_PLAN.md` | the research log: plan, every result, decisions and open questions |
