"""Maximum Independent Set on an 8-atom register with QoolQit (neutral atoms).

Tested with qoolqit 1.8.0 (which installs pulser 1.10.2), plus numpy, pandas, matplotlib.
    pip install qoolqit==1.8.0 pandas matplotlib
    python mis_qoolqit.py            # writes outputs next to this file in ./out/

All quantities in the program are QoolQit's dimensionless units: distances in units
where the interaction between two atoms at distance r is 1/r^6, so the nearest
neighbour pair (r = 1) has interaction 1. On QoolQit's AnalogDevice, 1 distance unit
= 5 um and 1 time unit ~ 0.018 us (printed by the script from device.converter).
"""
import itertools
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from qoolqit import AnalogDevice, Drive, PiecewiseLinearWaveform, QuantumProgram, Register
from qoolqit.execution import LocalEmulator
from qoolqit.graphs import DataGraph

OUT = Path(__file__).resolve().parent / "out"
OUT.mkdir(exist_ok=True)

# 1. Graph: 8 atoms on a triangular-lattice patch (nearest-neighbour spacing 1).
h = np.sqrt(3) / 2
pts = [(0, 0), (1, 0), (2, 0), (3, 0), (0.5, h), (1.5, h), (2.5, h), (1, 2 * h)]
graph = DataGraph.from_coordinates(pts)
graph.set_ud_edges(radius=1.2)  # unit-disk edges: only nearest neighbours (r = 1) are joined
nodes, edges = list(graph.nodes), list(graph.sorted_edges)


def is_independent(S):
    return all(not (u in S and v in S) for u, v in edges)


# 2. Classical brute-force MIS (2^8 subsets, trivial at this size).
for k in range(len(nodes), 0, -1):
    sols = [set(S) for S in itertools.combinations(nodes, k) if is_independent(set(S))]
    if sols:
        break
mis_strings = {"".join("1" if i in S else "0" for i in range(len(nodes))) for S in sols}
print(f"Brute force: MIS size {k}, {len(sols)} solutions: {sorted(mis_strings)}")


# 3. Adiabatic drive. Omega = 0.2 is below AnalogDevice's max amplitude (~0.227) and gives a
#    blockade radius Omega^(-1/6) ~ 1.31: neighbours (r = 1) are blockaded, next-nearest
#    (r = sqrt(3) ~ 1.73) are not. Detuning sweeps from -1 to +0.6, between the
#    next-nearest interaction (1/27 ~ 0.04) and the nearest-neighbour one (1).
def make_program(T, Omega=0.2, d0=-1.0, d1=0.6, f=0.1):
    t1 = f * T
    t2 = T - 2 * t1
    amp = PiecewiseLinearWaveform([t1, t2, t1], [0.0, Omega, Omega, 0.0])
    det = PiecewiseLinearWaveform([t1, t2, t1], [d0, d0, d1, d1])
    return QuantumProgram(Register.from_graph(graph), Drive(amplitude=amp, detuning=det))


device = AnalogDevice()
print("Device specs (dimensionless):", device.specs)
print("Unit converter:", device.converter)

rows, all_counts = [], {}
for T in [20, 50, 100, 200, 300, 332]:  # 332 ~ AnalogDevice max duration
    prog = make_program(T)
    prog.compile_to(device)
    counts = LocalEmulator(backend_type="qutip", num_shots=2000).run(prog).results().final_bitstrings
    all_counts[T] = counts
    n = sum(counts.values())
    rows.append(dict(
        T_dimless=T,
        T_us=round(T * device.converter.time, 3),
        shots=n,
        P_MIS=sum(c for b, c in counts.items() if b in mis_strings) / n,
        P_independent=sum(c for b, c in counts.items()
                          if is_independent({i for i, ch in enumerate(b) if ch == "1"})) / n,
        top=counts.most_common(1)[0][0],
    ))
sweep = pd.DataFrame(rows)
print(sweep.to_string(index=False))
sweep.to_csv(OUT / "duration_sweep.csv", index=False)
c300 = all_counts[300]
pd.DataFrame([(b, c, b in mis_strings) for b, c in c300.most_common()],
             columns=["bitstring", "count", "is_MIS"]).to_csv(OUT / "bitstrings_T300.csv", index=False)

# 4. Figures.
coords = np.array(pts)
top_set = {i for i, ch in enumerate(c300.most_common(1)[0][0]) if ch == "1"}
rb = 0.2 ** (-1 / 6)
fig, ax = plt.subplots(figsize=(3.5, 3.0))
for u, v in edges:
    ax.plot(*coords[[u, v]].T, color="#9A9A9A", lw=1, zorder=1)
for i, (x, y) in enumerate(coords):
    on = i in top_set
    ax.scatter(x, y, s=260, color="#C0392B" if on else "white", edgecolor="#333333", lw=1.2, zorder=2)
    ax.text(x, y, str(i), ha="center", va="center", color="white" if on else "black", zorder=3)
ax.add_patch(plt.Circle(coords[5], rb, fill=False, ls="--", color="#555555", lw=0.8))
ax.set_aspect("equal"); ax.margins(0.12)
ax.set_xlabel("x (units of 5 µm)"); ax.set_ylabel("y (units of 5 µm)")
ax.set_title(f"Register; filled = top bitstring {sorted(top_set)}")
ax.legend(handles=[Line2D([], [], ls="--", color="#555555", lw=0.8,
                          label=f"blockade radius around atom 5 ({rb:.2f})")],
          loc="upper right", bbox_to_anchor=(1.0, -0.22), fontsize=7, frameon=False)
fig.savefig(OUT / "register.png", dpi=300, bbox_inches="tight"); plt.close(fig)

fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 2.9), gridspec_kw=dict(width_ratios=[1.3, 1]))
top8 = c300.most_common(8)
labs, vals = [b for b, _ in top8], [c for _, c in top8]
for i, (b, v) in enumerate(top8):
    if b in mis_strings:
        a1.bar(i, v, color="#C0392B")
    else:
        a1.bar(i, v, color="white", edgecolor="#555555", hatch="///")
a1.set_xticks(range(len(labs))); a1.set_xticklabels(labs, rotation=60, family="monospace")
a1.set_xlabel("Bitstring (atom 0 … 7)"); a1.set_ylabel("Counts (of 2000 shots)")
a1.set_title("All MIS appear, unevenly (T = 5.4 µs)", loc="left")
a1.legend(handles=[plt.Rectangle((0, 0), 1, 1, color="#C0392B", label="maximum independent set"),
                   plt.Rectangle((0, 0), 1, 1, facecolor="white", edgecolor="#555555", hatch="///",
                                 label="not an MIS")], loc="upper right", fontsize=7, frameon=False)
a2.plot(sweep.T_us, sweep.P_MIS, "o-", color="#C0392B", label="P(MIS)")
a2.plot(sweep.T_us, sweep.P_independent, "s--", color="#555555", mfc="white", label="P(any independent set)")
a2.set_xlabel("Pulse duration (µs)"); a2.set_ylabel("Fraction of shots"); a2.set_ylim(0, 1.05)
a2.set_title("Slower sweeps find the MIS", loc="left"); a2.legend(loc="lower right", fontsize=7, frameon=False)
for s in ("top", "right"):
    a1.spines[s].set_visible(False); a2.spines[s].set_visible(False); ax.spines[s].set_visible(False)
fig.tight_layout(); fig.savefig(OUT / "results.png", dpi=300, bbox_inches="tight"); plt.close(fig)
print("Wrote", sorted(p.name for p in OUT.iterdir()))
