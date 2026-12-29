# Maximum Independent Set on 8 neutral atoms with QoolQit

A small, self-contained demo: encode a graph problem in the positions of Rydberg atoms, drive them with an adiabatic pulse, emulate the result, and check it against a classical brute-force answer.

**Run it:** `pip install qoolqit==1.8.0 pandas matplotlib`, then `python mis_qoolqit.py`. It takes a few seconds on a laptop and writes everything to `out/`. Tested here with qoolqit 1.8.0, which installs pulser 1.10.2.

## What it does

1. **Graph and register.** Eight atoms on a patch of triangular lattice, nearest-neighbour spacing 1 (QoolQit's dimensionless units; 1 unit = 5 µm on QoolQit's `AnalogDevice`). Graph edges are unit-disk edges of radius 1.2, so only nearest neighbours are joined (13 edges). Built with `DataGraph.from_coordinates`, `set_ud_edges` and `Register.from_graph`.
2. **Classical answer.** Brute force over all 256 subsets: the MIS has size 3, with **6 different solutions**.
3. **Pulse.** Amplitude ramps 0 → 0.2 → 0 (10 % / 80 % / 10 % of the duration). Detuning holds at −1, sweeps to +0.6, then holds. At Ω = 0.2 the blockade radius Ω^(−1/6) ≈ 1.31 sits between the nearest-neighbour distance (1) and the next one (√3 ≈ 1.73), which is what makes the atoms' ground state at the end an MIS. Built with `PiecewiseLinearWaveform`, `Drive` and `QuantumProgram`, then `compile_to(AnalogDevice())`.
4. **Emulation.** `LocalEmulator(backend_type="qutip", num_shots=2000)`, which runs Pulser's QuTiP backend. Noiseless state-vector emulation.

![Register](out/register.png)

The register. Lines are graph edges; filled atoms are the most frequent emulated bitstring, {0, 3, 7}, which is one of the six MIS. The dashed circle is the blockade radius around atom 5.

## Results

![Results](out/results.png)

(a) The 8 most common bitstrings at duration 5.4 µs, 2000 shots. (b) The fraction of shots that are an MIS, and that are any independent set, against pulse duration.

From `out/duration_sweep.csv` (one run of the script; shot noise moves these by about ±0.01 between runs, since sampling is not seeded):

| Duration (µs) | P(MIS) | P(any independent set) |
|---|---|---|
| 0.36 | 0.36 | 0.75 |
| 0.90 | 0.59 | 0.88 |
| 1.80 | 0.91 | 0.98 |
| 3.61 | 0.99 | 0.99 |
| 5.42 | 0.997 | 0.997 |
| 5.99 (device max) | 0.997 | 0.997 |

`out/duration_sweep.csv`

What this shows:

- **The adiabatic picture holds.** Fast sweeps leave the system in excited states (non-maximal or broken sets); from about 3.6 µs up, essentially every shot is a maximum independent set.
- **The six MIS are not sampled equally.** At 5.4 µs, 10010001 = {0, 3, 7} takes 1178 of 2000 shots while 01000011 = {1, 6, 7} takes 25. This is expected rather than a bug: the six do not have equal energy. The weak 1/r⁶ repulsion between non-neighbours splits them, so only 10010001 is the true ground state at the end of the pulse (energies at Ω = 0, δ = 0.6, in the dimensionless units above):

  | Bitstring | Energy | Counts (of 2000) |
  |---|---|---|
  | 10010001 | −1.780 | 1178 |
  | 10100001 | −1.753 | 255 |
  | 10000011 | −1.744 | 321 |
  | 01010001 | −1.744 | 154 |
  | 10010100 | −1.725 | 60 |
  | 01000011 | −1.689 | 25 |

  The lowest-energy set is the most sampled and the highest the least, but the order in between does not match exactly, so energy probably explains much of the bias, not all of it. If you need all solutions, this matters.

## With hardware-like noise (`mis_noise.py`)

**Run it:** `python mis_noise.py` (about 20 minutes on one CPU core) or `python mis_noise.py --quick` (about 4 minutes, larger error bars). It solves the same problem with the same pulse, adds a noise model, and writes `out/noise_results.csv`, `out/noise_bitstrings_T300.csv` and `out/noise_results.png`. `mis_qoolqit.py` is unchanged.

**How noise is added.** QoolQit 1.8.0 has no noise class of its own, and its `AnalogDevice` carries no default noise model (checked: the wrapped Pulser device's `noise_model` is `None`). The script therefore builds a Pulser `NoiseModel` and passes it in a `pulser_simulation.QutipConfig` as `LocalEmulator(emulation_config=...)`, which QoolQit accepts. Every value is a choice made here, not a QoolQit or device default.

### Noise parameters and where they come from

The values are Pulser's own former default noise values (`pulser.noise_model._LEGACY_DEFAULTS` in pulser 1.10.2, the defaults of its older `SimConfig`). Pulser does not cite a source for them. I compared each against measurements on a single-atom Rydberg setup in de Léséleuc et al., *Phys. Rev. A* 97, 053803 (2018), [arXiv:1802.10424](https://arxiv.org/abs/1802.10424):

| Parameter | Value used | de Léséleuc et al. 2018 | Comment |
|---|---|---|---|
| `state_prep_error` (atom not prepared) | 0.005 | η < 0.005 (upper bound) | matches |
| `p_false_pos` (ground read as 1) | 0.01 | ε ≈ 1–2 % | at the low end |
| `p_false_neg` (Rydberg read as 0) | 0.05 | ε′ < 0.05 for n > 50 | at the upper bound |
| `temperature` (Doppler shifts) | 50 µK | about 30 µK | a bit pessimistic |
| `laser_waist` | 175 µm | blue beam 24 × 50 µm, red 50 × 200 µm | different setup; for this 15 µm wide register 175 µm gives under 1 % amplitude drop |
| `amp_sigma` (shot-to-shot amplitude) | 5 % | below 0.2 % rms | much more pessimistic than that paper |
| `relaxation_rate` (Rydberg decay) | 0.01 /µs (T₁ = 100 µs) | Rydberg lifetime > 100 µs for n > 50 | consistent |
| `dephasing_rate` | 0.05 /µs (T₂* = 20 µs) | no single number given | **assumption** (Pulser's old default) |

Not modelled: laser phase noise (the paper reports a frequency-noise spectrum, not one number), atom-position jitter (`trap_waist`/`trap_depth`), leakage, and high-frequency detuning noise. Real Pasqal device noise models are only available through a Pasqal Cloud connection (`fetch_available_devices()`), which was not used here, so **these results are not a prediction for any specific machine.**

### Results

![Noise results](out/noise_results.png)

(a) P(MIS) at 5.4 µs with each group of noise sources switched on alone, then all together. (b) P(MIS) against pulse duration, noiseless and with all noise. Error bars are ±1 standard error.

From `out/noise_results.csv` (200 noise trajectories × 10 shots = 2000 shots per noisy point):

| Duration (µs) | P(MIS) noiseless | P(MIS) all noise |
|---|---|---|
| 0.36 | 0.35 | 0.27 ± 0.02 |
| 0.90 | 0.60 | 0.48 ± 0.01 |
| 1.80 | 0.90 | 0.68 ± 0.01 |
| 3.61 | 0.98 | 0.74 ± 0.02 |
| 5.42 | 0.995 | 0.71 ± 0.02 |

At 5.4 µs, by source: SPAM only 0.83 ± 0.005, laser + thermal only 0.996 ± 0.002, decoherence only 0.87 ± 0.02, all together 0.71 ± 0.02.

What this shows, for this noise model:

- **P(MIS) drops from 0.995 to about 0.71 at 5.4 µs.** Most of the bitstrings that are no longer an MIS are still independent sets (P(any independent set) is 0.92), so the main failure is losing an atom from the solution rather than breaking the blockade.
- **Readout errors are the biggest single cost.** SPAM alone takes P(MIS) to 0.83. A simple estimate gives the same: an MIS string has 3 ones and 5 zeros, so it survives readout with probability 0.95³ × 0.99⁵ ≈ 0.82, times the noiseless 0.995 ≈ 0.81. The script prints this check.
- **Decoherence is second** (0.87), from Rydberg dephasing and decay during the pulse.
- **Laser amplitude, waist and Doppler noise did almost nothing here** (0.996), even with a 5 % amplitude jitter. My guess, not tested, is that a slow adiabatic sweep tolerates small static errors in Ω and detuning.
- **Longer is no longer better.** Without noise, P(MIS) keeps rising with duration. With noise it levels off at about 0.7 from roughly 2–4 µs; the difference between 3.6 µs (0.74) and 5.4 µs (0.71) is within about one standard error, so this run does not show a real optimum, only that the gain stops.

**Caveats.** The error bars come from the spread between 5 independent batches of 40 trajectories, so they are themselves rough. Seeding numpy does not make reruns exact (QuTiP's Monte Carlo solver may draw from its own RNG). Results depend directly on the assumed parameters above, especially the readout errors and the dephasing rate.

**Implementation notes (checked in the pulser 1.10.2 source).** With shot-to-shot noise, `n_trajectories` noise realisations are simulated and `num_shots` bitstrings are sampled from *each*; with collapse-operator noise only ("Decoherence only"), one Monte Carlo run averages `n_trajectories` jump trajectories and `num_shots` is the *total*. The script sets shots so every point gets 2000. It forces `Solver.MCSOLVER`, because the default master-equation solver took about 8 minutes for a single point.

## Limits, stated plainly

- **Noise is modelled, not measured.** `mis_qoolqit.py` is noiseless. `mis_noise.py` adds an assumed noise model (see above); it is still an emulation, not hardware.
- **Tiny problem.** 8 atoms is easy for brute force and for exact emulation. It demonstrates the workflow, not any advantage.
- **Hand-picked parameters.** Ω, the detuning range and the 10/80/10 shape were chosen by reasoning about the blockade radius, not optimised. The graph was chosen to be exactly a unit-disk graph, so the embedding is exact; general graphs need QoolQit's embedding tools, which this demo does not use.
- **Library versions.** All API calls were checked against the installed qoolqit 1.8.0 (its docstrings), not from memory. QoolQit is young and has already deprecated some imports (e.g. `DataGraph` from the top-level package), so names may change in later versions.

## Files

- `mis_qoolqit.py` — the noiseless demo
- `mis_noise.py` — the same problem with a noise model
- `out/noise_results.png`, `out/noise_results.csv` — noisy vs noiseless P(MIS), by noise source and by duration
- `out/noise_bitstrings_T300.csv` — all bitstrings and counts at 5.4 µs with all noise
- `out/register.png`, `out/results.png` — figures
- `out/duration_sweep.csv` — P(MIS) per duration
- `out/bitstrings_T300.csv` — all bitstrings and counts at 5.4 µs
