#!/usr/bin/env python3
"""One figure across injection_test.py runs (2, 4, 6 movements per block): how often added movement flips
the easy/hard call, filter off vs on, plus the AUC table printed for slides.

    .venv/bin/python nback_task/plot_injection_summary.py

Reads nback_task/results_injection{,_4per_block,_6per_block}/{results.csv, shifts.csv};
writes nback_task/results_injection_summary.png.
"""
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RUNS = [(2, HERE / "results_injection"), (4, HERE / "results_injection_4per_block"),
        (6, HERE / "results_injection_6per_block")]
COLORS = {"on": "#2a78d6", "off": "#eb6834"}  # categorical slots 1-2, fixed order


def main():
    flips, aucs = [], []
    for k, d in RUNS:
        if not (d / "shifts.csv").exists():
            continue
        Sh = pd.read_csv(d / "shifts.csv")
        per = Sh.groupby(["filter", "person"])["calls flipped"].mean()
        for f in ("off", "on"):
            flips.append({"per_block": k, "filter": f, "mean": per[f].mean(), "people": per[f].to_dict()})
        R = pd.read_csv(d / "results.csv")
        a = R.groupby(["condition", "person"])["calibrated auc"].mean().unstack()
        a["mean"] = a.mean(axis=1)
        aucs.append((k, a))
    F = pd.DataFrame(flips)
    print("Easy/hard calls flipped by movement, in windows that contain one (mean over people):")
    for k, g in F.groupby("per_block"):
        print(f"  {k} per block: off {g[g['filter'] == 'off']['mean'].iloc[0]:.0%}, on {g[g['filter'] == 'on']['mean'].iloc[0]:.0%}")
    print("\nCalibrated AUC (0.5 = chance):")
    for k, a in aucs:
        print(f"  {k} per block:\n" + a.round(2).to_string())

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(9, 4.6), constrained_layout=True)
    ks = sorted(F.per_block.unique())
    w = 0.36
    for j, f in enumerate(("off", "on")):
        g = F[F["filter"] == f].set_index("per_block")
        x = np.arange(len(ks)) + (j - 0.5) * (w + 0.02)
        ax.bar(x, 100 * g.loc[ks, "mean"], width=w, color=COLORS[f], label=f"filter {f}")
        for xi, k in zip(x, ks):
            top = max(g.loc[k, "mean"], *g.loc[k, "people"].values())
            ax.text(xi, 100 * top + 1.0, f"{100 * g.loc[k, 'mean']:.0f}%", ha="center", fontsize=11, weight="bold")
            for v in g.loc[k, "people"].values():
                ax.scatter(xi, 100 * v, s=18, color="#13202B", alpha=0.45, zorder=3, lw=0)
    ax.set_xticks(range(len(ks)), [f"{k} movements per 80 s block" for k in ks])
    ax.set_ylabel("easy/hard calls flipped (%)")
    ax.set_title("Windows that contain an added movement: how often the engagement call flips\n"
                 "(bars = mean of 4 people, dots = each person)", loc="left", fontsize=11)
    ax.legend(frameon=False, loc="upper left")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(alpha=0.2, axis="y")
    out = HERE / "results_injection_summary.png"
    fig.savefig(out, dpi=150)
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
