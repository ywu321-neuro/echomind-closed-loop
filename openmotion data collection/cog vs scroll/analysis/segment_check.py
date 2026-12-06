"""Cross-check for detect_switches.py: best split of each SWITCH recording into 3 blocks (each >= 30 s)
by minimising within-block variance of the slow (<0.1 Hz) BFI+BVI signals, ignoring movement."""
import sys, numpy as np, pandas as pd
from scipy import signal
D = sys.argv[1]; FS = 40.0
CH = ["l2", "l3", "l6", "l7", "r2", "r3", "r6", "r7"]
SWITCH = {"switch1": "20261024_201517_owAMYSWITCH_export.csv", "switch2": "20261024_202002_owAMYSWITCH_export.csv"}
b, a = signal.butter(3, 0.1 / (FS / 2), "low")
for rec, f in SWITCH.items():
    df = pd.read_csv(f"{D}/{f}"); t = df.timestamp_s.values - df.timestamp_s.values[0]
    X = np.hstack([df[[f"{p}_{c}" for c in CH]].interpolate(limit_direction="both").values for p in ("bfi", "bvi")])
    X = signal.filtfilt(b, a, X, axis=0)
    for t0 in (10, 20):
        sec = np.arange(t0, min(int(t[-1]) - 5, 190))
        Xs = np.array([X[(t >= s) & (t < s + 1)].mean(0) for s in sec]); Xs = (Xs - Xs.mean(0)) / Xs.std(0)
        cs = np.vstack([np.zeros(Xs.shape[1]), np.cumsum(Xs, 0)]); cs2 = np.r_[0, np.cumsum((Xs ** 2).sum(1))]
        sse = lambda i, j: cs2[j] - cs2[i] - ((cs[j] - cs[i]) ** 2).sum() / (j - i)
        n = len(sec); best = []
        for i in range(30, n - 60):
            for j in range(i + 30, n - 30 + 1):
                best.append((sse(0, i) + sse(i, j) + sse(j, n), sec[i], sec[j]))
        best.sort(); c0 = best[0][0]
        near = [(s1, s2) for c, s1, s2 in best if c < c0 * 1.03]
        print(f"{rec} (from {t0}s): best split at {best[0][1]}s and {best[0][2]}s; "
              f"within 3% of best: first {min(x for x,_ in near)}-{max(x for x,_ in near)}s, second {min(y for _,y in near)}-{max(y for _,y in near)}s")
