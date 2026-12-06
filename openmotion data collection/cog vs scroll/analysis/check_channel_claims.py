"""Is the 'BFI differs on L6/L7, BVI differs on R6/R7' finding (scroll recording vs leaf recording) real?

Three checks:
  1. Null comparison: the same condition (scrolling) recorded in different sessions. If a sample-level
     t-test calls that 'significant' too, the test cannot tell task from session.
  2. Does the difference just follow raw light intensity? BVI is a linear rescale of raw intensity, and
     BFI (speckle contrast) gets noisier/biased when light is low -- L6/L7 receive ~10x less light than R.
  3. Within-session: scroll vs cognitive blocks inside the SWITCH recordings (same headset placement).
"""
import sys, numpy as np, pandas as pd
from scipy import signal, stats

D = sys.argv[1]
FS = 40.0
CH = ["l2", "l3", "l6", "l7", "r2", "r3", "r6", "r7"]
REC = {"scroll_rec": ("20261024_195300_owAMYTASKVSSCROLLING_export.csv", None),
       "leaf_rec": ("20261024_195921_owAMYTASK_export.csv", None),
       "math_rec": ("20261024_200207_owAMYTASK_export.csv", None),
       "draw_rec": ("20261024_200805_owAMYDRAW_export.csv", (10, 185)),
       "sw1_scroll": ("20261024_201517_owAMYSWITCH_export.csv", (20, 64)),
       "sw1_cog": ("20261024_201517_owAMYSWITCH_export.csv", (79, 155)),
       "sw1_rest": ("20261024_201517_owAMYSWITCH_export.csv", (170, 205)),
       "sw2_scroll": ("20261024_202002_owAMYSWITCH_export.csv", (25, 60)),
       "sw2_cog": ("20261024_202002_owAMYSWITCH_export.csv", (84, 109)),
       "sw2_rest": ("20261024_202002_owAMYSWITCH_export.csv", (124, 184))}

cache, seg = {}, {}
for name, (f, span) in REC.items():
    if f not in cache:
        df = pd.read_csv(f"{D}/{f}")
        df["t"] = df.timestamp_s - df.timestamp_s.iloc[0]
        cache[f] = df
    df = cache[f]
    lo, hi = span if span else (5, df.t.iloc[-1] - 5)
    seg[name] = df[(df.t >= lo) & (df.t < hi)]

pd.set_option("display.width", 220)

print("Per-channel means (raw intensity / BFI / BVI)")
rows = []
for name, s in seg.items():
    r = {"segment": name}
    for c in ["l6", "l7", "r6", "r7"]:
        r[f"raw_{c}"] = s[f"mean_{c}"].mean(); r[f"bfi_{c}"] = s[f"bfi_{c}"].mean(); r[f"bvi_{c}"] = s[f"bvi_{c}"].mean()
    rows.append(r)
M = pd.DataFrame(rows).set_index("segment")
print(M.round(2))


def sample_t(a, b, col):
    """What a 'raw data' comparison does: every 25 ms frame treated as an independent sample."""
    return stats.ttest_ind(seg[a][col].dropna(), seg[b][col].dropna(), equal_var=False).pvalue


def eff_n(x):
    """Effective number of independent samples given lag-1..k autocorrelation (Bartlett)."""
    x = np.asarray(x.dropna()); x = x - x.mean(); n = len(x)
    ac = np.correlate(x, x, "full")[n - 1:] / (x.var() * n)
    k = np.argmax(ac < 0.05) or n
    return n / (1 + 2 * ac[1:k].sum())


print("\n1) Teammate-style test (frame-level Welch t-test). 'real' = different task, 'null' = SAME task, different session")
pairs = [("real", "scroll_rec", "leaf_rec"), ("real", "scroll_rec", "math_rec"),
         ("null", "scroll_rec", "sw1_scroll"), ("null", "scroll_rec", "sw2_scroll"), ("null", "sw1_scroll", "sw2_scroll"),
         ("null", "leaf_rec", "math_rec")]
out = []
for kind, a, b in pairs:
    r = {"kind": kind, "comparison": f"{a} vs {b}"}
    for col in ["bfi_l6", "bfi_l7", "bvi_r6", "bvi_r7"]:
        d = seg[b][col].mean() - seg[a][col].mean()
        sd = np.sqrt((seg[a][col].var() + seg[b][col].var()) / 2)
        r[f"{col} d"] = d / sd
        r[f"{col} p"] = sample_t(a, b, col)
    out.append(r)
T = pd.DataFrame(out).set_index(["kind", "comparison"])
with pd.option_context("display.float_format", "{:.2g}".format):
    print(T)
print("   frames per segment ~", int(np.median([len(s) for s in seg.values()])),
      "| effective independent samples for bfi_l6 in scroll_rec ~", round(eff_n(seg["scroll_rec"]["bfi_l6"])),
      "| for bvi_r6 ~", round(eff_n(seg["scroll_rec"]["bvi_r6"])))

print("\n2) Does BFI/BVI just track raw light? correlation across all 10 segments (segment means)")
for c in ["l6", "l7", "r6", "r7"]:
    rb = stats.pearsonr(M[f"raw_{c}"], M[f"bfi_{c}"]); rv = stats.pearsonr(M[f"raw_{c}"], M[f"bvi_{c}"])
    print(f"   {c}: raw vs BFI r={rb[0]:+.2f} (p={rb[1]:.3f})   raw vs BVI r={rv[0]:+.2f}")
# within a recording, second by second
df = cache[REC["scroll_rec"][0]]
for c in ["l6", "l7"]:
    x = df[[f"mean_{c}", f"bfi_{c}", f"contrast_{c}"]].dropna().rolling(40).mean().iloc[::40].dropna()
    print(f"   scroll_rec {c}, 1-s means: raw vs BFI r={stats.pearsonr(x.iloc[:, 0], x.iloc[:, 1])[0]:+.2f}")
print("   raw intensity by channel (scroll_rec):", {c: round(df[f'mean_{c}'].mean(), 1) for c in CH})

print("\n3) Within-session, scroll vs cog block (same placement). change relative to scroll block, in units of the")
print("   scroll block's own 10-s-window SD; raw-light change shown alongside")
def win_means(s, col, w=400):
    v = s[col].dropna().values
    return np.array([v[i:i + w].mean() for i in range(0, len(v) - w + 1, w)])
for sw in ["sw1", "sw2"]:
    line = []
    for c, kind in [("l6", "bfi"), ("l7", "bfi"), ("r6", "bvi"), ("r7", "bvi"), ("r6", "bfi"), ("r7", "bfi")]:
        a, b = win_means(seg[f"{sw}_scroll"], f"{kind}_{c}"), win_means(seg[f"{sw}_cog"], f"{kind}_{c}")
        ra, rb = seg[f"{sw}_scroll"][f"mean_{c}"].mean(), seg[f"{sw}_cog"][f"mean_{c}"].mean()
        line.append(f"{kind}_{c}: {(b.mean() - a.mean()) / a.std(ddof=1):+.1f}sd (raw {100 * (rb - ra) / ra:+.0f}%)")
    print(f"   {sw}: " + " | ".join(line))

# ---------- figure for the team ----------
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
fig, ax = plt.subplots(1, 3, figsize=(16, 5), constrained_layout=True)
for a, c, kind in ((ax[0], "l6", "bfi"), (ax[1], "r6", "bvi")):
    x, y = M[f"raw_{c}"], M[f"{kind}_{c}"]
    a.scatter(x, y, s=60, color="#2a78d6", edgecolor="white", lw=2, zorder=3)
    for name in M.index:
        a.annotate(name, (x[name], y[name]), xytext=(5, 3), textcoords="offset points", fontsize=8, color="#52514e")
    r = stats.pearsonr(x, y)[0]
    a.set_xscale("log" if c == "l6" else "linear")
    a.set_xlabel(f"raw light intensity on {c.upper()} (counts{', log scale' if c == 'l6' else ''})")
    a.set_ylabel(f"{kind.upper()} {c.upper()}")
    a.set_title(f"{kind.upper()} {c.upper()} follows light level (r = {r:+.2f}, 10 segments)", loc="left", fontsize=11)
lab = [f"{a.replace('_rec', '')} vs {b.replace('_rec', '')}" for _, a, b in pairs]
dd = T[["bfi_l6 d", "bvi_r6 d"]].abs().values
yy = np.arange(len(pairs))
ax[2].barh(yy - 0.18, dd[:, 0], height=0.34, color="#2a78d6", label="BFI L6")
ax[2].barh(yy + 0.18, dd[:, 1], height=0.34, color="#eb6834", label="BVI R6")
tag = lambda k, a, b: "TASK vs SCROLL  " if k == "real" else ("BOTH COG  " if "leaf" in a else "SAME TASK  ")
ax[2].set_yticks(yy, [tag(k, a, b) + l for (k, a, b), l in zip(pairs, lab)], fontsize=9)
ax[2].invert_yaxis()
ax[2].set_xlabel("|Cohen's d|  (nearly all p < 0.001 frame-level)")
ax[2].set_title("Session differences beat task differences", loc="left", fontsize=11)
ax[2].legend(frameon=False, loc="lower right")
for a in ax:
    a.spines[["top", "right"]].set_visible(False); a.grid(alpha=0.2)
fig.savefig(f"{D}/analysis/channel_claims_check.png", dpi=120)
