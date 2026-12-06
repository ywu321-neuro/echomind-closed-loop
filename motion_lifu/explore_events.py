"""Exploration: what does each protocol event do to the signal, and is it the same in every person?

    python -m motion_lifu.explore_events

For each person and event block (switch times from labels.find_boundaries), compared with that
person's own still baseline (15 s to the first switch):
  HR            heart rate from the BFI pulse (only windows where the pulse is clean)
  BFI_L/R, BVI_L/R   % change of the block mean vs baseline
  fast          3-15 Hz power share (shaking / tremor)
  asym          left-vs-right motion energy (log ratio; + = left moves more)
Writes runs/event_signatures.csv and runs/event_signatures.png (one cell per event x measure:
how many people go up vs down).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import signal

from .data import EVENTS, FS_HZ, SUBJECTS, load_any
from .features import extract_scan
from .labels import find_boundaries

PKG_RUNS = __import__("pathlib").Path(__file__).resolve().parent / "runs"
L, R = [1, 2, 5, 6], [1, 2, 5, 6]


def _bp(x, lo, hi):
    b, a = signal.butter(3, [lo / (FS_HZ / 2), hi / (FS_HZ / 2)], "band")
    return signal.filtfilt(b, a, x, axis=0)


def _hr(x: np.ndarray) -> float:
    """Heart rate (bpm) from 8 s windows whose pulse is clean; NaN if none."""
    n = int(8 * FS_HZ)
    out = []
    for s in range(0, len(x) - n + 1, n // 2):
        seg = x[s:s + n] - x[s:s + n].mean()
        f, p = signal.welch(seg, FS_HZ, nperseg=n, nfft=8192)
        m = (f > 0.8) & (f < 2.5)
        pk = f[m][np.argmax(p[m])]
        # clean pulse: the +-0.1 Hz around the peak holds a good share of 0.5-5 Hz power
        if p[np.abs(f - pk) <= 0.1].sum() / p[(f > 0.5) & (f < 5)].sum() > 0.25:
            out.append(60 * pk)
    return float(np.median(out)) if out else np.nan


def block_stats(t, bfi, bvi, a, b) -> dict:
    m = (t >= a) & (t < b)
    side = lambda x, s: np.nanmean(x[m, s][:, L if s == 0 else R], axis=1)
    z = np.nanmean(bfi[m][:, :, L].reshape(m.sum(), -1), axis=1)
    z = np.where(np.isfinite(z), z, np.nanmean(z))
    f, p = signal.welch(z - z.mean(), FS_HZ, nperseg=min(256, m.sum()))
    fast = p[(f >= 3) & (f <= 15)].sum() / p[(f >= 0.5) & (f <= 15)].sum()
    d = np.abs(np.diff(bfi[m], axis=0))
    asym = np.log(np.nanmean(d[:, 0, L]) / np.nanmean(d[:, 1, R]))
    return {"BFI_L": np.nanmean(side(bfi, 0)), "BFI_R": np.nanmean(side(bfi, 1)),
            "BVI_L": np.nanmean(side(bvi, 0)), "BVI_R": np.nanmean(side(bvi, 1)),
            "fast": fast, "asym": asym, "HR": _hr(_bp(z, 0.7, 3.0))}


def main() -> None:
    rows = []
    for subject, paths in SUBJECTS.items():
        for i, path in enumerate(paths):
            scan = load_any(path, f"{subject}{i + 1}")
            t, X, ready = extract_scan(scan)
            bounds = find_boundaries(t, X)
            raw_t = scan.t
            bfi = np.where(np.isfinite(scan.bfi), scan.bfi, np.nan)
            bvi = np.where(np.isfinite(scan.bvi), scan.bvi, np.nan)
            # still baseline; the first switch can come as early as ~13 s
            base = block_stats(raw_t, bfi, bvi, min(5.0, bounds[1] - 8), bounds[1])
            for e in range(1, len(EVENTS)):
                a, b = bounds[e], bounds[e + 1]
                s = block_stats(raw_t, bfi, bvi, a, b)
                r = {"subject": subject, "scan": scan.name, "event": EVENTS[e]}
                for k in ("BFI_L", "BFI_R", "BVI_L", "BVI_R"):
                    r[k] = 100 * (s[k] - base[k]) / base[k]
                r["fast"] = s["fast"] - base["fast"]
                r["asym"] = s["asym"] - base["asym"]
                r["HR"] = s["HR"] - base["HR"]
                rows.append(r)
    df = pd.DataFrame(rows)
    # Dan's three scans -> one value per person
    per = df.groupby(["subject", "event"]).mean(numeric_only=True).reset_index()
    PKG_RUNS.mkdir(exist_ok=True)
    per.to_csv(PKG_RUNS / "event_signatures.csv", index=False)

    measures = ["HR", "BFI_L", "BFI_R", "BVI_L", "BVI_R", "fast", "asym"]
    events = list(EVENTS[1:])
    up = np.zeros((len(events), len(measures))); dn = np.zeros_like(up); med = np.full_like(up, np.nan)
    pd.set_option("display.width", 250)
    print("median across people (count up/down of 5)")
    for i, e in enumerate(events):
        sub = per[per.event == e]
        line = f"  {e:15s}"
        for j, mname in enumerate(measures):
            v = sub[mname].dropna()
            up[i, j], dn[i, j], med[i, j] = (v > 0).sum(), (v < 0).sum(), v.median()
            line += f" | {mname} {v.median():+6.2f} ({int(up[i, j])}↑{int(dn[i, j])}↓)"
        print(line)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cons = up - dn  # +5 = everyone up, -5 = everyone down
    fig, ax = plt.subplots(figsize=(8, 6), constrained_layout=True)
    ax.imshow(cons, cmap="RdBu_r", vmin=-5, vmax=5)
    for i in range(len(events)):
        for j in range(len(measures)):
            ax.text(j, i, f"{int(up[i, j])}↑ {int(dn[i, j])}↓\n{med[i, j]:+.1f}", ha="center", va="center",
                    fontsize=8, color="#ffffff" if abs(cons[i, j]) >= 4 else "#0b0b0b")
    ax.set_xticks(range(len(measures)), measures)
    ax.set_yticks(range(len(events)), [e.replace("_", " ") for e in events])
    ax.set_title("Each event vs the person's own still baseline\n"
                 "people going up/down (of 5), median change below; dark = all agree", loc="left", fontsize=10)
    fig.savefig(PKG_RUNS / "event_signatures.png", dpi=120)
    print(f"saved {PKG_RUNS / 'event_signatures.png'}")


if __name__ == "__main__":
    main()
