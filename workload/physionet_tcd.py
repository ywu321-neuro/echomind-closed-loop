"""Brain blood-flow velocity (transcranial Doppler) vs n-back load, PhysioNet mental-fnirs dataset.

    .venv/bin/python -I workload/physionet_tcd.py public_datasets/physionet_mental_fnirs_tcd_summary/Summary-statistics_MCA.csv

Open-Motion's BFI tracks TCD blood-flow velocity (R = 0.79, Openwater validation paper), so this is
the closest public stand-in for "what would BFI do under load". Block order was fixed for everyone:
0-back, 1-back, 0-back, 2-back. The repeated 0-back measures drift over time, so load is judged
against the neighbouring 0-back: 2-back vs the 0-back just before it.
Data: PhysioNet mental-fnirs v1.0 (14 people; TCD recorded in a separate session from the fNIRS).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

BLOCKS = ["0-back(1)", "1-back", "0-back(2)", "2-back"]

d = pd.read_csv(sys.argv[1], encoding="utf-8-sig")
d = d[d["Participant#"].astype(str).str.startswith("SUBJ")]
out = []
for measure in ("Average Blood Flow Velocity", "Average Pulsatility index"):
    v = d[[f"{b} {measure}" for b in BLOCKS]].astype(float).dropna()
    v.columns = BLOCKS
    pct = 100 * v.sub(v["0-back(1)"], axis=0).div(v["0-back(1)"], axis=0)
    print(f"\n{measure} ({len(v)} people), % change from the first 0-back block, median:")
    print("  " + " | ".join(f"{b} {pct[b].median():+.1f}%" for b in BLOCKS))
    for a, b, what in [("0-back(2)", "2-back", "load: 2-back vs the 0-back just before it"),
                       ("0-back(1)", "1-back", "load: 1-back vs the 0-back just before it"),
                       ("0-back(1)", "0-back(2)", "drift: second 0-back vs first (same task)")]:
        diff = 100 * (v[b] - v[a]) / v[a]
        k = int((diff > 0).sum())
        p = stats.wilcoxon(v[b], v[a]).pvalue
        print(f"  {what:44s} median {diff.median():+.1f}% | up in {k}/{len(v)} | Wilcoxon p={p:.3f}")
        out.append({"measure": measure, "comparison": what, "median_pct": diff.median(), "up": k, "n": len(v), "p": p})
    pct.assign(person=d.loc[v.index, "Participant#"].values).to_csv(
        Path(__file__).resolve().parent / "results" / f"tcd_{measure.split()[1].lower()}_pct.csv", index=False)
pd.DataFrame(out).to_csv(Path(__file__).resolve().parent / "results" / "physionet_tcd.csv", index=False)

# figure: each person's flow velocity across the four blocks
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

pct = pd.read_csv(Path(__file__).resolve().parent / "results" / "tcd_blood_pct.csv")
fig, ax = plt.subplots(figsize=(7, 5), constrained_layout=True)
for _, r in pct.iterrows():
    ax.plot(range(4), r[BLOCKS].values, color="#c9c8c2", lw=1, marker="o", ms=4)
ax.plot(range(4), pct[BLOCKS].median().values, color="#2a78d6", lw=3, marker="o", ms=9, label="median of 14 people")
ax.axhline(0, color="#52514e", lw=0.8)
ax.set_xticks(range(4), ["0-back", "1-back", "0-back again", "2-back"])
ax.set_ylabel("brain blood-flow velocity, % change from first block")
ax.set_title("Transcranial Doppler during n-back (PhysioNet, 14 people)\n"
             "2-back > the 0-back before it in 13/14 people; same-task repeat drifts down", loc="left", fontsize=10)
ax.legend(frameon=False)
ax.spines[["top", "right"]].set_visible(False)
fig.savefig(Path(__file__).resolve().parent / "results" / "physionet_tcd.png", dpi=120)
