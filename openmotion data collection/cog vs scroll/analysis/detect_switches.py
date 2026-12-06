"""Find the actual task-switch times in the SWITCH recordings.

Two cues, computed at 1 Hz from all 8 channels (BFI, BVI, raw intensity, contrast), each z-scored within the recording:
  - movement: summed |derivative| of the raw signals -- reaching for the mouse / phone shows up as a spike
  - level shift: distance between the mean of the 15 s before and the 15 s after each second
The combined score is searched around each nominal switch (60 s, 120 s, and 180 s for end of rest).
"""
import sys, json, numpy as np, pandas as pd
from scipy import signal
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

D, OUTDIR = sys.argv[1], sys.argv[2]
FS = 40.0
CH = ["l2", "l3", "l6", "l7", "r2", "r3", "r6", "r7"]
SWITCH = {"switch1": "20261024_201517_owAMYSWITCH_export.csv",
          "switch2": "20261024_202002_owAMYSWITCH_export.csv"}
NOMINAL = [60, 120, 180]
SEARCH = 25   # +/- s around each nominal switch
HALF = 15     # s on each side for the level-shift score
STARTUP = 10  # s ignored at scan start (sensor settling)


def lp(x, hi):
    b, a = signal.butter(3, hi / (FS / 2), "low")
    return signal.filtfilt(b, a, x, axis=0)


found = {}
fig, ax = plt.subplots(len(SWITCH), 1, figsize=(13, 7), constrained_layout=True)
for k, (rec, f) in enumerate(SWITCH.items()):
    df = pd.read_csv(f"{D}/{f}")
    t = df.timestamp_s.values - df.timestamp_s.values[0]
    X = np.hstack([df[[f"{p}_{c}" for c in CH]].interpolate(limit_direction="both").values
                   for p in ("bfi", "bvi", "mean", "contrast")])
    X = lp(X, 0.5)
    X = (X - X[t > STARTUP].mean(0)) / X[t > STARTUP].std(0)
    sec = np.arange(0, int(t[-1]))
    Xs = np.array([X[(t >= s) & (t < s + 1)].mean(0) for s in sec])  # 1 Hz

    move = np.r_[0, np.abs(np.diff(Xs, axis=0)).mean(1)]
    shift = np.zeros(len(sec))
    for i in range(HALF, len(sec) - HALF):
        shift[i] = np.linalg.norm(Xs[i - HALF:i].mean(0) - Xs[i:i + HALF].mean(0)) / np.sqrt(Xs.shape[1])
    zs = lambda v: (v - np.median(v[sec > STARTUP])) / v[sec > STARTUP].std()
    score = zs(move) + zs(shift)
    score[sec < STARTUP] = np.nan

    picks = []
    for nom in NOMINAL:
        m = (sec >= nom - SEARCH) & (sec <= min(nom + SEARCH, sec[-1] - 5))
        if m.sum() == 0:
            continue
        i = np.nanargmax(np.where(m, score, np.nan))
        picks.append({"nominal": nom, "found": int(sec[i]), "score": round(float(score[i]), 2),
                      "move_z": round(float(zs(move)[i]), 2), "shift_z": round(float(zs(shift)[i]), 2),
                      # how much the pick stands out from everything else in its search window
                      "peak_vs_window_median": round(float(score[i] - np.nanmedian(score[m])), 2)})
    found[rec] = picks
    print(rec, f"(dur {t[-1]:.0f}s)")
    for p in picks:
        print("  ", p)

    a = ax[k]
    a.plot(sec, zs(move), color="#2a78d6", lw=1.2, label="movement")
    a.plot(sec, zs(shift), color="#eb6834", lw=1.2, label="level shift")
    a.plot(sec, score, color="#0b0b0b", lw=2, label="combined")
    for nom in NOMINAL:
        a.axvspan(nom - SEARCH, nom + SEARCH, color="#52514e", alpha=0.07, lw=0)
        a.axvline(nom, color="#52514e", ls=":", lw=1)
    for p in picks:
        a.axvline(p["found"], color="#e34948", lw=2)
        a.annotate(f"{p['found']} s", (p["found"], np.nanmax(score)), xytext=(4, 0), textcoords="offset points",
                   color="#0b0b0b", fontsize=10)
    a.set_title(f"{rec}: switch-detection score (dotted = nominal, red = detected, grey = search window)",
                loc="left", fontsize=10)
    a.legend(frameon=False, ncol=3, loc="upper right"); a.set_xlabel("time (s)")
    a.spines[["top", "right"]].set_visible(False); a.grid(alpha=0.2)
fig.savefig(f"{OUTDIR}/switch_detection.png", dpi=120)
json.dump(found, open(f"{OUTDIR}/switch_times.json", "w"), indent=2)
