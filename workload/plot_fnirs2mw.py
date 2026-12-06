"""Figure for the fNIRS2MW results (run fnirs2mw.py first).

    .venv/bin/python -I workload/plot_fnirs2mw.py public_datasets/fnirs2mw_whole

Left: balanced accuracy for each held-out person (68), Open-Motion-like vs full fNIRS, no calibration.
Right: total haemoglobin per n-back level (z within person), the Open-Motion BVI equivalent.
"""
import runpy
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
lib = runpy.run_path(str(HERE / "fnirs2mw.py"), run_name="lib")
pp = pd.read_csv(HERE / "results" / "fnirs2mw_per_person.csv")
pp = pp[pp["mode"] == "no calibration"]

fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 5), constrained_layout=True, gridspec_kw={"width_ratios": [1.5, 1]})
tasks = list(lib["TASKS"])
colors = {"openmotion": "#2a78d6", "full": "#eb6834"}
labels = {"openmotion": "Open-Motion-like (total haemoglobin only)", "full": "full fNIRS (8 signals)"}
rng = np.random.default_rng(0)
for t, task in enumerate(tasks):
    chance = 1 / len(set(lib["TASKS"][task].values()))
    a1.hlines(chance, t - 0.4, t + 0.4, color="#52514e", ls="--", lw=1)
    for k, sig in enumerate(("openmotion", "full")):
        v = pp[(pp.signals == sig) & (pp.task == task)].acc.to_numpy()
        x = t + (k - 0.5) * 0.36
        a1.scatter(x + rng.uniform(-0.08, 0.08, len(v)), v, s=10, color=colors[sig], alpha=0.5,
                   label=labels[sig] if t == 0 else None)
        a1.hlines(v.mean(), x - 0.14, x + 0.14, color="#0b0b0b", lw=2.5)
        a1.text(x, 0.02, f"{v.mean():.2f}", ha="center", fontsize=10, color="#0b0b0b")
a1.set_xticks(range(len(tasks)), tasks)
a1.set_ylim(0, 1)
a1.set_ylabel("balanced accuracy, held-out person")
a1.set_title("fNIRS2MW, 68 people, leave-one-person-out (dots = people, bar = mean, dashes = chance)",
             loc="left", fontsize=10)
a1.legend(frameon=False, loc="upper right", fontsize=9)
a1.spines[["top", "right"]].set_visible(False)

W = lib["build"](Path(sys.argv[1]), "openmotion")
for loc, c in (("AB", "#2a78d6"), ("CD", "#1baf7a")):
    d = W.groupby(["subject", "level"])[f"HbT_{loc}_mean"].mean().unstack()
    med = d.median()
    q1, q3 = d.quantile(0.25), d.quantile(0.75)
    a2.errorbar(np.arange(4) + (0.08 if loc == "CD" else -0.08), med, yerr=[med - q1, q3 - med], color=c,
                lw=2, marker="o", ms=8, capsize=3, label=f"forehead location {loc}")
a2.axhline(0, color="#52514e", lw=0.8)
a2.set_xticks(range(4), [f"{n}-back" for n in range(4)])
a2.set_ylabel("total haemoglobin, z within person")
a2.set_title("More blood under higher load (median, middle 50% of people)\n"
             "= less light at 785 nm = Open-Motion BVI up", loc="left", fontsize=10)
a2.legend(frameon=False, fontsize=9)
a2.spines[["top", "right"]].set_visible(False)
fig.savefig(HERE / "results" / "fnirs2mw_results.png", dpi=120)
print("saved", HERE / "results" / "fnirs2mw_results.png")
