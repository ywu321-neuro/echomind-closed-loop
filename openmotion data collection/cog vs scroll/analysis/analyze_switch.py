"""Within-recording comparison of scroll / cognitive task / rest in the two SWITCH recordings,
plus heart rate across every recording (incl. drawing).

Labels are not stored in the CSVs. Protocol was ~1 min scroll -> ~1 min cognitive task -> ~1 min rest,
but the real switch times were located from the signal (detect_switches.py + segment_check.py):
  switch1: scroll->task 69 s (clear), task->rest ~160 s (clear)
  switch2: scroll->task ~60-79 s (weak), task->rest ~114 s (clear)
SPANS below keep only the stretches we are confident about: start-up movement, 5 s before and
10 s after each switch, uncertain zones and end-of-scan artifacts are excluded.

    python analyze_switch.py <data dir> <analysis dir> [--clean] [--switch2-at-64]

--clean          drop every 10 s window in which the Part 1 motion model (flag_motion.py, run
                 first) saw >= MAX_MOVING_S of movement.
--switch2-at-64  switch2's scroll->task switch at ~64 s, where the motion model flags movement
                 (instead of leaving 60-79 s out as uncertain).
"""
import sys, numpy as np, pandas as pd
from scipy import signal, stats
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import balanced_accuracy_score, confusion_matrix

D, OUTDIR = sys.argv[1], sys.argv[2]
CLEAN = "--clean" in sys.argv[3:]
SWITCH2_AT_64 = "--switch2-at-64" in sys.argv[3:]
TAG = ("_clean" if CLEAN else "") + ("_sw2at64" if SWITCH2_AT_64 else "")
FS = 40.0
CH = ["l2", "l3", "l6", "l7", "r2", "r3", "r6", "r7"]
L, R = [0, 1, 2, 3], [4, 5, 6, 7]
WIN = 10.0
MAX_MOVING_S = 1.0
HOP_S = 0.25  # flag_motion.py: one flag per 0.25 s
SPANS = {"switch1": [("scroll", 20, 64), ("cog", 79, 155), ("rest", 170, 205)],
         "switch2": [("scroll", 25, 59 if SWITCH2_AT_64 else 60), ("cog", 74 if SWITCH2_AT_64 else 84, 109),
                     ("rest", 124, 184)]}
SWITCH = {"switch1": "20261024_201517_owAMYSWITCH_export.csv",
          "switch2": "20261024_202002_owAMYSWITCH_export.csv"}
SINGLE = {"scroll": "20261024_195300_owAMYTASKVSSCROLLING_export.csv",
          "leaf": "20261024_195921_owAMYTASK_export.csv",
          "math": "20261024_200207_owAMYTASK_export.csv",
          "draw": "20261024_200805_owAMYDRAW_export.csv"}
COL = {"scroll": "#2a78d6", "cog": "#eb6834", "rest": "#1baf7a"}


def bp(x, lo, hi):
    b, a = signal.butter(3, [lo / (FS / 2), hi / (FS / 2)], "band")
    return signal.filtfilt(b, a, x, axis=0)


def lp(x, hi):
    b, a = signal.butter(3, hi / (FS / 2), "low")
    return signal.filtfilt(b, a, x, axis=0)


def load(f):
    df = pd.read_csv(f"{D}/{f}")
    t = df.timestamp_s.values - df.timestamp_s.values[0]
    get = lambda p: df[[f"{p}_{c}" for c in CH]].interpolate(limit_direction="both").values
    return t, get("bfi"), get("bvi"), get("mean")


def window_features(t, bfi, bvi, raw, spans, moving_t=None):
    """spans: list of (label, start_s, end_s). Returns one row per non-overlapping WIN-s window.
    moving_t: times flagged as movement; windows with >= MAX_MOVING_S of it are skipped."""
    z = (bfi - bfi.mean(0)) / bfi.std(0)
    pulse = bp(z.mean(1), 0.7, 3.0)
    card, slow = bp(bfi, 0.7, 3.0), lp(bfi, 0.15)
    n = int(WIN * FS)
    rows = []
    for lab, a, b in spans:
        s = np.searchsorted(t, a)
        while s + n <= np.searchsorted(t, b):
            seg = slice(s, s + n)
            if moving_t is not None:
                moved = np.sum((moving_t >= t[s]) & (moving_t < t[s] + WIN)) * HOP_S
                if moved >= MAX_MOVING_S:
                    print(f"  dropped {lab} window at {t[s]:.0f}-{t[s] + WIN:.0f} s ({moved:.2f} s of movement)")
                    s += n
                    continue
            fr, p = signal.welch(pulse[seg], FS, nperseg=n, nfft=8192)
            m = (fr > 0.8) & (fr < 2.5)
            r = {"label": lab, "t0": t[s], "HR": 60 * fr[m][np.argmax(p[m])]}
            mu = bfi[seg].mean(0)
            for side, idx in (("L", L), ("R", R)):
                r[f"BFI_{side}"] = bfi[seg][:, idx].mean()
                r[f"BVI_{side}"] = bvi[seg][:, idx].mean()
                r[f"raw_{side}"] = raw[seg][:, idx].mean()
                r[f"pulseAmp_{side}"] = (card[seg][:, idx].std(0) / mu[idx]).mean()
                r[f"slowVar_{side}"] = (slow[seg][:, idx].std(0) / mu[idx]).mean()
            rows.append(r)
            s += n
    return pd.DataFrame(rows)


FEATS = ["HR", "BFI_L", "BFI_R", "BVI_L", "BVI_R", "raw_L", "raw_R",
         "pulseAmp_L", "pulseAmp_R", "slowVar_L", "slowVar_R"]

# ---------- switch recordings ----------
frames = []
for rec, f in SWITCH.items():
    t, bfi, bvi, raw = load(f)
    moving_t = pd.read_csv(f"{OUTDIR}/motion_flags_{rec}.csv").query("moving").t.values if CLEAN else None
    W = window_features(t, bfi, bvi, raw, SPANS[rec], moving_t)
    W["rec"] = rec
    # within-recording z-score removes placement offsets between recordings
    W[[c + "_z" for c in FEATS]] = (W[FEATS] - W[FEATS].mean()) / W[FEATS].std()
    # linear-detrended version: controls for slow drift, since block order was identical in both trials
    for c in FEATS:
        res = W[c] - np.polyval(np.polyfit(W.t0, W[c], 1), W.t0)
        W[c + "_dt"] = (res - res.mean()) / res.std()
    frames.append(W)
S = pd.concat(frames, ignore_index=True)
print("windows:", S.groupby(["rec", "label"]).size().unstack().to_dict("index"))

pd.set_option("display.width", 220)
print("\nRaw HR (bpm) per block:")
print(S.groupby(["rec", "label"]).HR.mean().unstack()[["scroll", "cog", "rest"]].round(1))

print("\nWithin-recording z-scored feature means (does the pattern replicate across trials?)")
Zm = S.groupby(["rec", "label"])[[c + "_z" for c in FEATS]].mean()
tab = []
for c in FEATS:
    row = {"feature": c}
    for rec in SWITCH:
        for lab in ("scroll", "cog", "rest"):
            row[f"{rec[-1]}:{lab}"] = Zm.loc[(rec, lab), c + "_z"]
        g = [S[(S.rec == rec) & (S.label == lab)][c + "_z"] for lab in ("scroll", "cog", "rest")]
        row[f"KW_p{rec[-1]}"] = stats.kruskal(*g).pvalue
    # replication: same sign of (cog - scroll) and (cog - rest) in both recordings
    dcs = [Zm.loc[(r, "cog"), c + "_z"] - Zm.loc[(r, "scroll"), c + "_z"] for r in SWITCH]
    dcr = [Zm.loc[(r, "cog"), c + "_z"] - Zm.loc[(r, "rest"), c + "_z"] for r in SWITCH]
    row["cog-scroll"] = "same" if np.sign(dcs[0]) == np.sign(dcs[1]) else "FLIP"
    row["cog-rest"] = "same" if np.sign(dcr[0]) == np.sign(dcr[1]) else "FLIP"
    tab.append(row)
T = pd.DataFrame(tab).set_index("feature")
print(T.round(2))

print("\nCross-recording classifier (train on one switch trial, test on the other). chance: 3-class 0.33, 2-class 0.50")
def xrec(suffix, labels, feats=FEATS):
    cols = [c + suffix for c in feats]
    accs = []
    for tr, te in (("switch1", "switch2"), ("switch2", "switch1")):
        A = S[(S.rec == tr) & S.label.isin(labels)]
        B = S[(S.rec == te) & S.label.isin(labels)]
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=0.5))
        clf.fit(A[cols], A.label)
        pr = clf.predict(B[cols])
        accs.append(balanced_accuracy_score(B.label, pr))
        if len(labels) == 3 and suffix == "_z" and feats is FEATS:
            print(f"  confusion {tr}->{te} (rows true scroll/cog/rest):\n",
                  confusion_matrix(B.label, pr, labels=["scroll", "cog", "rest"]))
    return accs
for name, labs in (("3-class scroll/cog/rest", ["scroll", "cog", "rest"]),
                   ("cog vs scroll", ["scroll", "cog"]), ("cog vs rest", ["cog", "rest"]),
                   ("scroll vs rest", ["scroll", "rest"])):
    a = xrec("_z", labs); b = xrec("_dt", labs); h = xrec("_z", labs, ["HR"])
    print(f"  {name:24s} z-scored: {a[0]:.2f}/{a[1]:.2f}   drift-removed: {b[0]:.2f}/{b[1]:.2f}   HR only: {h[0]:.2f}/{h[1]:.2f}")

# ---------- heart rate across every recording (placement-independent) ----------
hr_rows = []
for name, f in SINGLE.items():
    t, bfi, bvi, raw = load(f)
    end = t[-1] - 12 if name == "draw" else t[-1] - 5  # drawing ends with a headset-removal artifact
    W = window_features(t, bfi, bvi, raw, [(name, 10, end)])
    hr_rows.append(W.assign(src=name))
for rec in SWITCH:
    for lab in ("scroll", "cog", "rest"):
        hr_rows.append(S[(S.rec == rec) & (S.label == lab)][["HR"]].assign(src=f"{rec}:{lab}"))
H = pd.concat(hr_rows)
print("\nHeart rate across all recordings (bpm, mean ± sd of 10 s windows):")
print(H.groupby("src", sort=False).HR.agg(["mean", "std", "count"]).round(1))

# ---------- figure ----------
fig, ax = plt.subplots(2, 3, figsize=(15, 8), constrained_layout=True)
show = ["HR", "BVI_L", "raw_L", "BFI_R", "pulseAmp_R", "slowVar_L"]
for a, c in zip(ax.flat, show):
    for k, rec in enumerate(SWITCH):
        for j, lab in enumerate(("scroll", "cog", "rest")):
            v = S[(S.rec == rec) & (S.label == lab)][c + "_z"]
            x = j + (k - 0.5) * 0.3
            a.scatter(np.full(len(v), x) + np.random.uniform(-0.05, 0.05, len(v)), v, s=36,
                      color=COL[lab], alpha=0.85 if k == 0 else 0.5, edgecolor="white", lw=1)
            a.hlines(v.mean(), x - 0.12, x + 0.12, color="#0b0b0b", lw=2)
    a.set_xticks([0, 1, 2], ["scroll", "cog", "rest"])
    a.set_title(f"{c} (z within recording)\nleft dot of each pair = trial 1, right = trial 2", loc="left", fontsize=10)
    a.axhline(0, color="#52514e", lw=0.8)
    a.spines[["top", "right"]].set_visible(False); a.grid(alpha=0.2, axis="y")
fig.savefig(f"{OUTDIR}/switch_blocks{TAG}.png", dpi=120)
S.to_csv(f"{OUTDIR}/switch_windows{TAG}.csv", index=False)
print("saved figure + windows csv")
