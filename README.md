# Chemical interaction mapping of surfaces with AFM

Machine Learning for Microscopy Hackathon 3, challenge 3.5: fast, decomposed potential-energy mapping of CoPc on Au(111) with the TipVoxel simulator.

The task is to reconstruct the quantitative tip-sample potential energy surface (PES) in as little simulated acquisition time as possible, with an error bar on every value, while accounting for the microscope's dynamics and separating the tip apex from the rest of the tip. TipVoxel offers no official score, so this repository also contains the benchmark the methods are measured against. The full research log, with every number and its provenance, is [PS3.5_PLAN.md](PS3.5_PLAN.md).

## Results

All energies are rms errors over the molecule at the closest plane against the reference built from the full stored volume (`ps35/reference.py`), unless stated otherwise. Times are simulated acquisition time.

**Headline.** Fitted columns combined by a lateral Gaussian-process model (`ps35/lateral_model.py`, policy `ModelledColumns`) reach:

| Acquisition | Grid | Energy error (mean of seeds 1-3) |
|---|---|---|
| 163 s | 1 Å, 0.25 s columns | 2.6 meV (2.1 / 2.4 / 3.3) |
| 261 s | 1 Å | 2.1 meV |
| 580 s | 0.5 Å | 1.9 meV |

For comparison, the organizers' own processing of the full stored volume (a 19-hour experiment) is 5.8 meV from the same reference. At equal time the lateral model's energy error is below that of interpolated columns in 14 of 14 runs (1.5-2.7 against 3.9-5.5 meV in the standard case).

**Measuring without waiting (Gate 1).** The PLL readout lags the true frequency shift. Equation (2) in `ps35/observer.py` integrates the oscillator equation once, so a whole descent becomes a linear least-squares fit. On TipVoxel itself, a 0.5 s noisy column with a 20 ms bottom hold is within 0.036-0.040 Hz (0.03-0.05 Hz at the closest plane), against the stored volume's 0.034-0.048 Hz noise. The instrument layer learns the noise levels, the stage time constant (to 1.4%) and Q (to 2-5%) from readings alone in about 3.5 s.

**Against step and wait (Gate 2).** Same grid, equal error, best variant against best variant:

- frequency shift 2.0-3.9 times faster (median 3.1) over the 11 cases with drift tracking or no drift;
- energy 1.8-4.9 times faster (median 2.4) over 10 cases.

Every single equal-error match is above 1. Step and wait was given its best wait (50 ms), and it reads thermal noise only in this noise model, so the comparison leans towards it.

**Robustness.** 14 cases (quiet and noisy sensor, PLL gains halved and doubled, drift of 30 pm/h and 60 times that with and without tracking, three generated volumes), seeds 1-3, 804 runs.

- The lateral model stays below 5.8 meV near 163 s in all 8 real-volume cases with tracking or no drift (2.1-3.4 meV).
- Without tracking, every method fails at 60 times the published drift (the lateral model: 38.6 meV).
- Frequency-shift 95% error bars cover 94-98% at the median run. The lateral model's energy bars are too wide: σ is about 2.5 times the rms error.

**The substrate curve.** Taking the lateral model's substrate curve from 36 extra bare-gold corner columns, instead of from the model itself, removed a positive energy offset. That offset had been present in 98 of 99 runs; it is now positive in 51. On the held-out generated volumes (seed 1) the energy error fell from 3.63 to 1.83 meV.

**Apex against tip body (Gate 3: not met).** One frequency-shift channel cannot separate additive terms, and on the real data the plan's one-sphere tip body collapses to a point r⁻⁶ source on the apex axis. `ps35/decompose.py` therefore reports the apex under five labelled hypotheses at the molecule-specific force minimum. Values are median / deepest pixel over the molecule, in meV, from the full stored volume:

| Hypothesis | Force minimum | Closest plane |
|---|---|---|
| (i) plain split | +6.0 / −5.2 | +42.5 / −5.2 |
| (ii) on-axis point counted as tip body | +10.2 / −3.2 | +55.3 / −3.2 |
| (iii) CO of free-atom strength plus a metal point behind it | −29 to −15 / −58 to −33 | −35 to −3 / −73 to −32 |
| (iv) on-axis point counted as apex | −34.2 / −66.5 | −41.7 / −84.9 |
| (v) whole molecule-specific energy, for scale | −43.2 / −87.2 | −54.0 / −105.8 |

- The spread across (i)-(iv) has a median of 46.4 meV per pixel. Only a definition of apex and tip body can remove it.
- The errors stay separate rather than merged into one band. A 211 s acquisition (the 163 s headline run plus a 48 s placement survey) adds 2.6-4.8 meV rms per pixel (seed 1), statistical errors are 0.6-0.9 meV, and placement moves the apex by at most 1.3 meV rms.
- On synthetic twins with known parts, the noise-free truth lies inside the hypothesis range on 93% of the sphere twin's pixels, 0% of the pyramid's and 76% of the pyramid with an apex tail.

**The benchmark as an environment.** `ps35/env.py` exposes the instrument through `reset` and `step`: a step is one move (a column, a step-and-wait column, a constant-height pass, or finish), and the reward is the error removed per second. The benchmark's policies run as scripted agents. Ten runs replayed step by step (three policies in three worlds, plus untracked 60 times drift) match a fresh benchmark run in every record field, with bit-identical columns. A reward costs 2-6 ms to compute. Nothing about the true volume or the simulator's settings reaches the agent.

## Figures

| File | Shows |
|---|---|
| `figures/gate2_error_vs_time.png`, `figures/gate2_error_vs_time_cases.png` | error against acquisition time for every method, standard and noise cases |
| `figures/robustness.png` | the robustness sweep, per case and seed |
| `figures/apex_tail_study.png`, `figures/apex_tail_real.png` | how an apex dispersion tail breaks the split, on twins and on the real volume |
| `figures/decomposition.png` | the apex under the five hypotheses, with its error components |
| `figures/env_baselines.png` | each baseline policy's running error over simulated time inside the environment, with its final estimate |

![Error against time](figures/gate2_error_vs_time.png)

## Layout

| Path | Contents |
|---|---|
| `ps35/fast_reader.py` | TipVoxel on an in-memory volume: identical readings, 23-34 times faster |
| `ps35/observer.py`, `ps35/noise.py` | equations (1) and (2), column and pass fits with error bars; thermal, oscillator and detector noise |
| `ps35/instrument.py`, `ps35/drift.py` | the only door to the simulator: rules, self-calibration, moves, drift measured from the current and corrected |
| `ps35/pes.py`, `ps35/reference.py` | frequency shift to force and energy; the reference PES, the scores and the organizers' pipeline |
| `ps35/strategies.py`, `ps35/lateral_model.py` | acquisition policies (step and wait, fitted columns, modelled columns) and the lateral model |
| `ps35/benchmark.py`, `ps35/benchmark_figure.py` | every policy under the same rules, cached runs, equal-error comparisons, figures |
| `ps35/twin.py`, `ps35/locate_molecule.py` | synthetic volumes with known parts; molecule placement from the current |
| `ps35/study_apex_tail.py`, `ps35/decompose.py` | the apex-tail study and the decomposition into labelled hypotheses |
| `ps35/env.py` | the benchmark as a step-by-step environment |
| `ps35/check_*.py` | one check per piece; each prints pass or fail |
| `data/copc_geometry/`, `data/copc_source/` | CoPc coordinates rebuilt from two COD crystal structures |

## Reproduce

```bash
git clone https://github.com/yunusedogan/TipVoxel vendor/TipVoxel
git -C vendor/TipVoxel checkout v1.1.0
python3.11 -m venv .venv
.venv/bin/pip install -r requirements-lock.txt
```

Download `CoPc_Current_FrequencyShift_clean.h5` from [Zenodo 25105350](https://doi.org/10.5281/zenodo.25105350) into `data/zenodo_25105350/`. Run everything from the repository root with `.venv/bin/python -I`:

```bash
.venv/bin/python -I ps35/check_instrument.py
.venv/bin/python -I ps35/benchmark.py --report
.venv/bin/python -I ps35/decompose.py
.venv/bin/python -I ps35/check_env.py --quick
```

The reference (`data/derived/reference.npz`) is built on first use. The synthetic volumes are generated with `ps35/twin.py --name twin_pyramid --preset pyramid` (presets `sphere`, `pyramid`, `pyramid_tail`). Everything the scripts generate (the benchmark's run records in `data/derived/benchmark/`, the decomposition results in `data/derived/decomposition/`, the reference and the twins) is regenerated locally and not stored here. Each process needs up to about 2 GB of memory.

## Status

Status on 17 Dec: pieces 1-9 are built and checked, together with the robustness sweep and the substrate fix. The environment (piece 10) is built, and its check passes. Still to come: the notebook, the summary and the video.
