import sys, numpy as np, pandas as pd
from scipy import signal, stats
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

D, OUT = sys.argv[1], sys.argv[2]
FS = 40.0
CH = ["l2", "l3", "l6", "l7", "r2", "r3", "r6", "r7"]
files = {"scroll": "20261024_195300_owAMYTASKVSSCROLLING_export.csv",
         "leaf": "20261024_195921_owAMYTASK_export.csv",
         "math": "20261024_200207_owAMYTASK_export.csv"}
COL = {"scroll": "#2a78d6", "leaf": "#eb6834", "math": "#1baf7a"}
WIN, TRIM = 10.0, 5.0  # s

def bp(x, lo, hi):
    b, a = signal.butter(3, [lo / (FS / 2), hi / (FS / 2)], "band")
    return signal.filtfilt(b, a, x)

def lp(x, hi):
    b, a = signal.butter(3, hi / (FS / 2), "low")
    return signal.filtfilt(b, a, x)

data, rows = {}, []
for cond, f in files.items():
    df = pd.read_csv(f"{D}/{f}")
    t = df.timestamp_s.values - df.timestamp_s.values[0]
    bfi = df[[f"bfi_{c}" for c in CH]].interpolate(limit_direction="both").values
    bvi = df[[f"bvi_{c}" for c in CH]].interpolate(limit_direction="both").values
    data[cond] = (t, bfi, bvi)
    # global (all-channel) pulse signal for heart rate
    z = (bfi - bfi.mean(0)) / bfi.std(0)
    pulse = bp(z.mean(1), 0.7, 3.0)
    n = int(WIN * FS)
    for s in range(int(TRIM * FS), len(t) - int(TRIM * FS) - n + 1, n):
        seg = slice(s, s + n)
        f_, p_ = signal.welch(pulse[seg], FS, nperseg=n)
        m = (f_ >= 0.7) & (f_ <= 3.0)
        r = {"cond": cond, "t0": t[s], "HR_bpm": 60 * f_[m][np.argmax(p_[m])]}
        for side, idx in (("L", [0, 1, 2, 3]), ("R", [4, 5, 6, 7])):
            x = bfi[seg][:, idx]
            v = bvi[seg][:, idx]
            r[f"BFI_{side}"] = x.mean()
            r[f"BVI_{side}"] = v.mean()
            # relative pulsatility (cardiac amplitude) and slow fluctuation, per channel then averaged
            r[f"pulseAmp_{side}"] = np.mean([bp(bfi[:, i], 0.7, 3.0)[seg].std() / bfi[seg, i].mean() for i in idx])
            r[f"slowVar_{side}"] = np.mean([lp(bfi[:, i], 0.15)[seg].std() / bfi[seg, i].mean() for i in idx])
        r["BFI_LminusR"] = r["BFI_L"] - r["BFI_R"]
        rows.append(r)

W = pd.DataFrame(rows)
W["group"] = np.where(W.cond == "scroll", "scroll", "cog")
feats = [c for c in W.columns if c not in ("cond", "t0", "group")]
pd.set_option("display.width", 200)
print("windows per cond:", W.cond.value_counts().to_dict())
print("\nPer-condition means:")
print(W.groupby("cond")[feats].mean().T.round(4))

def d(a, b):
    return (a.mean() - b.mean()) / np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)

print("\nScroll vs cognitive (leaf+math), and leaf vs math. Cohen d, Mann-Whitney p (10s windows)")
out = []
for ft in feats:
    s, c = W[W.group == "scroll"][ft], W[W.group == "cog"][ft]
    l, m = W[W.cond == "leaf"][ft], W[W.cond == "math"][ft]
    out.append({"feature": ft,
                "d_cog_vs_scroll": d(c, s), "p": stats.mannwhitneyu(c, s).pvalue,
                "d_math_vs_leaf": d(m, l), "p2": stats.mannwhitneyu(m, l).pvalue})
R = pd.DataFrame(out).set_index("feature")
print(R.round(4))

# quick classifier sanity check: scroll vs cog using block CV (contiguous chunks so neighbours don't leak)
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GroupKFold, cross_val_score
W["block"] = W.groupby("cond").cumcount() * 4 // W.groupby("cond").t0.transform("size")
W["blk"] = W.cond + W.block.astype(str)
X, y = W[feats].values, (W.group == "cog").values
for name, cols in (("all features", feats), ("HR only", ["HR_bpm"]),
                   ("relative only (no absolute BFI/BVI)", ["HR_bpm", "pulseAmp_L", "pulseAmp_R", "slowVar_L", "slowVar_R"])):
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, class_weight="balanced"))
    sc = cross_val_score(clf, W[cols].values, y, groups=W.block, cv=GroupKFold(4), scoring="balanced_accuracy")
    print(f"block-CV balanced acc [{name}]: {sc.mean():.2f} ± {sc.std():.2f}")

# figure
fig, ax = plt.subplots(2, 2, figsize=(12, 7.5), constrained_layout=True)
off = 0
for cond, (t, bfi, bvi) in data.items():
    tl = t + off
    ax[0, 0].plot(tl, lp(bfi[:, :4].mean(1), 0.2), color=COL[cond], lw=2, label=cond)
    ax[0, 1].plot(tl, lp(bfi[:, 4:].mean(1), 0.2), color=COL[cond], lw=2, label=cond)
    off = tl[-1] + 10
for a, ttl in ((ax[0, 0], "Left BFI (4-ch mean, <0.2 Hz)"), (ax[0, 1], "Right BFI (4-ch mean, <0.2 Hz)")):
    a.set_title(ttl, loc="left"); a.set_xlabel("time (s, recordings placed back-to-back)"); a.legend(frameon=False)
for cond in files:
    w = W[W.cond == cond]
    ax[1, 0].plot(w.t0 + WIN / 2, w.HR_bpm, "o-", color=COL[cond], lw=2, ms=8, label=cond)
ax[1, 0].set_title("Heart rate per 10 s window (from BFI pulse)", loc="left"); ax[1, 0].set_xlabel("time within recording (s)"); ax[1, 0].set_ylabel("bpm"); ax[1, 0].legend(frameon=False)
top = R.reindex(R.d_cog_vs_scroll.abs().sort_values().index)
ax[1, 1].barh(top.index, top.d_cog_vs_scroll, color="#2a78d6", height=0.6)
ax[1, 1].axvline(0, color="#52514e", lw=1)
ax[1, 1].set_title("Effect size: cognitive vs scroll (Cohen's d)", loc="left")
for a in ax.flat:
    a.spines[["top", "right"]].set_visible(False); a.grid(alpha=0.2)
fig.savefig(OUT, dpi=130)
W.to_csv(OUT.replace(".png", "_windows.csv"), index=False)
print("saved", OUT)
