"""Same 8-atom MIS problem as mis_qoolqit.py, emulated with a hardware-like noise model.

Tested with qoolqit 1.8.0 (installs pulser 1.10.2), plus numpy, pandas, matplotlib.
    pip install qoolqit==1.8.0 pandas matplotlib
    python mis_noise.py            # full run, ~25 min on one CPU core; writes ./out/noise_*
    python mis_noise.py --quick    # ~3 min, fewer trajectories, larger error bars

The noise model is Pulser's `pulser.NoiseModel`, passed through QoolQit's
`emulation_config` of `LocalEmulator` (a `pulser_simulation.QutipConfig`). QoolQit 1.8.0 has no
noise class of its own, and its `AnalogDevice` carries no default noise model, so every value
below is chosen here. They are Pulser's own former default values (pulser.noise_model.
_LEGACY_DEFAULTS in pulser 1.10.2), which match the measurements in de Léséleuc et al.,
Phys. Rev. A 97, 053803 (2018), arXiv:1802.10424, for most parameters. See README.md for the
parameter-by-parameter sources and caveats. This is an emulation with an assumed noise model,
not a prediction of any specific machine's performance.
"""
import argparse
import itertools
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pulser import NoiseModel

from qoolqit import AnalogDevice, Drive, PiecewiseLinearWaveform, QuantumProgram, Register
from pulser.backend.default_observables import BitStrings
from pulser_simulation import QutipConfig, Solver
from qoolqit.execution import LocalEmulator
from qoolqit.graphs import DataGraph

ap = argparse.ArgumentParser()
ap.add_argument("--quick", action="store_true", help="fewer trajectories (larger error bars)")
args = ap.parse_args()

OUT = Path(__file__).resolve().parent / "out"
OUT.mkdir(exist_ok=True)
np.random.seed(2026)  # Pulser draws its noise from numpy's global RNG; QuTiP's mcsolve may not
                      # follow this seed, so reruns can still differ within the error bars.

# ---- Problem: identical to mis_qoolqit.py ------------------------------------------------
h = np.sqrt(3) / 2
pts = [(0, 0), (1, 0), (2, 0), (3, 0), (0.5, h), (1.5, h), (2.5, h), (1, 2 * h)]
graph = DataGraph.from_coordinates(pts)
graph.set_ud_edges(radius=1.2)
nodes, edges = list(graph.nodes), list(graph.sorted_edges)


def is_independent(S):
    return all(not (u in S and v in S) for u, v in edges)


for k in range(len(nodes), 0, -1):
    sols = [set(S) for S in itertools.combinations(nodes, k) if is_independent(set(S))]
    if sols:
        break
mis_strings = {"".join("1" if i in S else "0" for i in range(len(nodes))) for S in sols}
print(f"Brute force: MIS size {k}, {len(sols)} solutions")


def make_program(T, Omega=0.2, d0=-1.0, d1=0.6, f=0.1):
    t1 = f * T
    t2 = T - 2 * t1
    amp = PiecewiseLinearWaveform([t1, t2, t1], [0.0, Omega, Omega, 0.0])
    det = PiecewiseLinearWaveform([t1, t2, t1], [d0, d0, d1, d1])
    prog = QuantumProgram(Register.from_graph(graph), Drive(amplitude=amp, detuning=det))
    prog.compile_to(device)
    return prog


device = AnalogDevice()

# ---- Noise parameters (physical units, as pulser.NoiseModel expects) --------------------
SPAM = dict(state_prep_error=0.005,  # P(atom not prepared / lost before the pulse), per atom
            p_false_pos=0.01,        # P(a ground-state atom is read out as "1")
            p_false_neg=0.05)        # P(a Rydberg atom is read out as "0")
LASER = dict(temperature=50.0,       # µK: Doppler detuning shifts (shot to shot)
             laser_waist=175.0,      # µm: Gaussian beam, atoms off-centre see less amplitude
             amp_sigma=0.05)         # 5 % rms shot-to-shot amplitude fluctuation
DECOH = dict(relaxation_rate=0.01,   # 1/µs: Rydberg -> ground decay (T1 = 100 µs)
             dephasing_rate=0.05)    # 1/µs: Rydberg dephasing (T2* = 20 µs)
MODELS = {
    "SPAM only": NoiseModel(**SPAM),
    "Laser + thermal only": NoiseModel(**LASER),
    "Decoherence only": NoiseModel(**DECOH),
    "All noise": NoiseModel(**SPAM, **LASER, **DECOH),
}

# How Pulser 1.10.2's QuTiP backend uses n_trajectories (read from pulser_simulation source):
#  * models with shot-to-shot randomness (state-prep error, temperature, amp_sigma, laser waist
#    combined with them): n_trajectories random noise realisations, each with one Monte Carlo
#    (mcsolve) trajectory for the collapse operators; num_shots bitstrings sampled from EACH.
#  * "Decoherence only" has collapse operators but no shot-to-shot randomness: one mcsolve call
#    averaging n_trajectories quantum-jump trajectories, and num_shots bitstrings IN TOTAL.
# Solver.MCSOLVER is forced because the default for the second case, the master-equation solver,
# took ~8 min per point here. Shots from one trajectory are correlated, so the error bar is the
# spread between N_BATCH independent batches, not a binomial error.
N_BATCH = 5
TRAJ_PER_BATCH = 8 if args.quick else 40
SHOTS_PER_TRAJ = 10


def fractions(counts):
    n = sum(counts.values())
    p_mis = sum(c for b, c in counts.items() if b in mis_strings) / n
    p_ind = sum(c for b, c in counts.items()
                if is_independent({i for i, ch in enumerate(b) if ch == "1"})) / n
    return p_mis, p_ind


def run_noiseless(T, shots=2000):
    counts = LocalEmulator(backend_type="qutip", num_shots=shots).run(make_program(T)).results().final_bitstrings
    p_mis, p_ind = fractions(counts)
    return dict(P_MIS=p_mis, P_MIS_err=np.sqrt(p_mis * (1 - p_mis) / shots),
                P_independent=p_ind, P_independent_err=np.sqrt(p_ind * (1 - p_ind) / shots),
                shots=shots, trajectories=0), counts


def run_noisy(T, model, shot_to_shot=True):
    shots = SHOTS_PER_TRAJ if shot_to_shot else SHOTS_PER_TRAJ * TRAJ_PER_BATCH
    cfg = QutipConfig(observables=(BitStrings(num_shots=shots),), noise_model=model,
                      n_trajectories=TRAJ_PER_BATCH, solver=Solver.MCSOLVER)
    emu = LocalEmulator(backend_type="qutip", emulation_config=cfg, num_shots=shots)
    prog = make_program(T)
    per_batch, total = [], None
    for _ in range(N_BATCH):
        c = emu.run(prog).results().final_bitstrings
        per_batch.append(fractions(c))
        total = c if total is None else total + c
    pb = np.array(per_batch)
    p_mis, p_ind = fractions(total)
    se = pb.std(axis=0, ddof=1) / np.sqrt(N_BATCH)
    return dict(P_MIS=p_mis, P_MIS_err=se[0], P_independent=p_ind, P_independent_err=se[1],
                shots=sum(total.values()), trajectories=N_BATCH * TRAJ_PER_BATCH), total


rows = []
T_REF = 300  # 5.4 µs, the reference duration of the noiseless demo
DURATIONS = [20, 50, 100, 200, 300]

# (1) Which noise source costs what, at the reference duration.
ref_counts = {}
r, ref_counts["Noiseless"] = run_noiseless(T_REF)
rows.append(dict(model="Noiseless", T_dimless=T_REF, **r))
for name, model in MODELS.items():
    t0 = time.time()
    r, ref_counts[name] = run_noisy(T_REF, model, shot_to_shot=(name != "Decoherence only"))
    rows.append(dict(model=name, T_dimless=T_REF, **r))
    print(f"T={T_REF} {name:22s} P(MIS)={r['P_MIS']:.3f} ± {r['P_MIS_err']:.3f}  ({time.time() - t0:.0f} s)")

# (2) Duration sweep, noiseless vs all noise.
for T in DURATIONS:
    if T == T_REF:
        continue
    r, _ = run_noiseless(T)
    rows.append(dict(model="Noiseless", T_dimless=T, **r))
    t0 = time.time()
    r, _ = run_noisy(T, MODELS["All noise"])
    rows.append(dict(model="All noise", T_dimless=T, **r))
    print(f"T={T} All noise P(MIS)={r['P_MIS']:.3f} ± {r['P_MIS_err']:.3f}  ({time.time() - t0:.0f} s)")

df = pd.DataFrame(rows)
df.insert(2, "T_us", (df.T_dimless * device.converter.time).round(3))
df = df.sort_values(["model", "T_dimless"]).reset_index(drop=True)
print(df.round(4).to_string(index=False))
df.round(4).to_csv(OUT / "noise_results.csv", index=False)
c = ref_counts["All noise"]
pd.DataFrame([(b, n, b in mis_strings) for b, n in c.most_common()],
             columns=["bitstring", "count", "is_MIS"]).to_csv(OUT / "noise_bitstrings_T300.csv", index=False)

# Cross-check: readout errors alone, applied to the noiseless MIS probability. An MIS string
# (3 ones, 5 zeros) survives readout with probability (1-p_fn)^3 (1-p_fp)^5. State-prep errors
# and readout errors that happen to land on another MIS are ignored, so this is approximate.
p0 = df[(df.model == "Noiseless") & (df.T_dimless == T_REF)].P_MIS.iloc[0]
est = p0 * (1 - SPAM["p_false_neg"]) ** k * (1 - SPAM["p_false_pos"]) ** (len(nodes) - k)
print(f"Readout-only estimate at T={T_REF}: {est:.3f} (compare 'SPAM only' row)")

# ---- Figure -------------------------------------------------------------------------------
order = ["Noiseless", "SPAM only", "Laser + thermal only", "Decoherence only", "All noise"]
ref = df[df.T_dimless == T_REF].set_index("model").loc[order]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 3.0), gridspec_kw=dict(width_ratios=[1.1, 1]))
colors = ["#555555", "#4C72B0", "#55A868", "#8172B2", "#C0392B"]
a1.barh(range(len(order))[::-1], ref.P_MIS, xerr=ref.P_MIS_err, color=colors, capsize=2)
a1.set_yticks(range(len(order))[::-1]); a1.set_yticklabels(order)
for y, v in zip(range(len(order))[::-1], ref.P_MIS):
    a1.text(v + 0.03, y, f"{v:.2f}", va="center", fontsize=8)
a1.set_xlim(0, 1.15); a1.set_xlabel("P(MIS), fraction of shots")
a1.set_title(f"Effect of each noise source (T = {ref.T_us.iloc[0]:.1f} µs)", loc="left", fontsize=10)
for name, col, mk in [("Noiseless", "#555555", "s"), ("All noise", "#C0392B", "o")]:
    s = df[df.model == name].sort_values("T_dimless")
    a2.errorbar(s.T_us, s.P_MIS, yerr=s.P_MIS_err, fmt=mk + "-", color=col, capsize=2,
                mfc="white" if name == "Noiseless" else col, label=name)
a2.set_xlabel("Pulse duration (µs)"); a2.set_ylabel("P(MIS)"); a2.set_ylim(0, 1.05)
a2.set_title("Noise caps the gain from slower sweeps", loc="left", fontsize=10)
a2.legend(loc="lower right", fontsize=8, frameon=False)
for a in (a1, a2):
    a.spines["top"].set_visible(False); a.spines["right"].set_visible(False)
fig.tight_layout(); fig.savefig(OUT / "noise_results.png", dpi=300, bbox_inches="tight"); plt.close(fig)
print("Wrote out/noise_results.csv, out/noise_bitstrings_T300.csv, out/noise_results.png")
