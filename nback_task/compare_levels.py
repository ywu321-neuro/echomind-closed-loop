#!/usr/bin/env python3
"""Put several analyze_levels.py results side by side (one line per person) and say what replicates.

    .venv/bin/python nback_task/compare_levels.py nback_task/results_levels:Amy nback_task/results_levels_sophie:Sophie

Each argument is DIR:NAME, DIR holding the levels.csv that analyze_levels.py wrote.
Writes nback_task/results_levels_compare.png and prints, for each measure, whether it rises at
every level for every person.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
MEASURES = [("rated mental demand", "rated mental demand (0-100)"),
            ("engagement, gate off", "engagement score (68-person model)"),
            ("BVI vs baseline (SD)", "blood volume vs rest trend (SD)"),
            ("BVI vs rest before+after (SD)", "blood volume vs rest before/after (SD)"),
            ("heart rate vs rest (bpm)", "heart rate vs rest (bpm)"),
            ("heart rate vs rest before+after (bpm)", "heart rate vs rest before/after (bpm)"),
            ("BFI vs baseline (SD)", "blood flow vs rest trend (SD)"),
            ("BFI vs rest before+after (SD)", "blood flow vs rest before/after (SD)")]
COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]  # categorical slots 1-4, fixed order


def main():
    people = []
    for arg in sys.argv[1:]:
        d, name = arg.rsplit(":", 1)
        people.append((name, pd.read_csv(Path(d) / "levels.csv")))
    print("Rises at every level (0 → 3-back, missing values skipped)?")
    for col, lab in MEASURES:
        verdicts = []
        for name, R in people:
            v = R.set_index("n-back")[col].dropna()
            steps = np.diff(v.values)
            verdicts.append(f"{name}: {'yes' if len(steps) and (steps > 0).all() else 'no'} ({', '.join(f'{x:.2f}' for x in v.values)})")
        print(f"  {lab:42s} " + " | ".join(verdicts))
    print("\nHard (2/3-back) minus easy (0/1-back), averaging the levels each person has:")
    for col, lab in MEASURES:
        diffs = []
        for name, R in people:
            v = R.set_index("n-back")[col]
            diffs.append((name, v.loc[[2, 3]].mean() - v.loc[[0, 1]].mean()))
        up = sum(d > 0 for _, d in diffs if np.isfinite(d))
        n = sum(np.isfinite(d) for _, d in diffs)
        print(f"  {lab:42s} higher when hard in {up}/{n}: " + ", ".join(f"{p} {d:+.2f}" for p, d in diffs))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 4, figsize=(17, 7.5), constrained_layout=True)
    for ax, (col, lab) in zip(axes.flat, MEASURES):
        for k, (name, R) in enumerate(people):
            v = R.set_index("n-back")[col]
            ax.plot(v.index, v.values, color=COLORS[k], lw=2, marker="o", ms=8, label=name)
        ax.axhline(0, color="#52514e", lw=0.8)
        ax.set_xticks(range(4), [f"{n}-back" for n in range(4)])
        ax.set_title(lab, loc="left", fontsize=10)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=0.2, axis="y")
    axes.flat[0].legend(frameon=False)
    fig.suptitle("Open-Motion n-back, one block per level, rising order (each line = one person)", x=0.01, ha="left", fontsize=11)
    out = HERE / "results_levels_compare.png"
    fig.savefig(out, dpi=120)
    print(f"Wrote {out}")

    # four headline panels for a slide
    fig, axes = plt.subplots(2, 2, figsize=(11, 5.9), constrained_layout=True)
    keep = ["rated mental demand", "engagement, gate off", "BFI vs rest before+after (SD)",
            "heart rate vs rest before+after (bpm)"]
    for ax, col in zip(axes.flat, keep):
        lab = dict(MEASURES)[col]
        for k, (name, R) in enumerate(people):
            v = R.set_index("n-back")[col]
            ax.plot(v.index, v.values, color=COLORS[k], lw=2, marker="o", ms=7, label=name)
        ax.axhline(0, color="#52514e", lw=0.8)
        ax.set_xticks(range(4), [f"{n}-back" for n in range(4)])
        ax.set_title(lab, loc="left", fontsize=11)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=0.2, axis="y")
    axes.flat[0].legend(frameon=False, ncol=2)
    out = HERE / "results_levels_compare_slide.png"
    fig.savefig(out, dpi=150)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
