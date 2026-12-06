"""Apply the fNIRS2MW total-haemoglobin workload model (68 people) to Open-Motion switch recordings.

    .venv/bin/python -I workload/transfer_openmotion.py public_datasets/fnirs2mw_whole "openmotion data collection/cog vs scroll"

Training: all 68 fNIRS2MW people, total haemoglobin at the two forehead spots (AB, CD), 30 s windows,
0-back = low (0), 2-back = high (1). Same features and model as fnirs2mw.py.

Open-Motion BVI -> the same kind of signal:
  - BVI rises when less light returns, i.e. when there is more blood: same sign as total haemoglobin.
  - average the usable cameras per side (mean light >= 10 counts), low-pass 0.3 Hz (fNIRS2MW is
    filtered below ~0.3 Hz), resample 40 -> 5.2 Hz, z-score over the recording (as for fNIRS2MW).
  - "detrended": also remove a straight-line trend first. Light creeps up during every recording,
    which would make the last block (rest) look low-load for the wrong reason.
  - fNIRS2MW does not say which spot is left or right, so every mapping is tried.
Blocks: switch times found earlier (switch2 scroll->task at ~64 s, see analyze_switch.py).
"""
import runpy
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import signal
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
lib = runpy.run_path(str(HERE / "fnirs2mw.py"), run_name="lib")
FS_OM, FS = 40.0, lib["FS"]
N, STEP = int(lib["WIN_S"] * FS), int(lib["STRIDE_S"] * FS)
MIN_LIGHT = 10.0
SWITCH = {"switch1": ("20261024_201517_owAMYSWITCH_export.csv",
                      [("scroll", 20, 64), ("task", 79, 155), ("rest", 170, 205)]),
          "switch2": ("20261024_202002_owAMYSWITCH_export.csv",
                      [("scroll", 25, 59), ("task", 74, 109), ("rest", 124, 184)])}
MAPPINGS = {"left=AB, right=CD": ("L", "R"), "right=AB, left=CD": ("R", "L"), "both = L+R average": ("LR", "LR")}
CH = {"L": ["l2", "l3", "l6", "l7"], "R": ["r2", "r3", "r6", "r7"]}


def train(fnirs_dir: Path):
    W = lib["build"](fnirs_dir, "openmotion")
    W = W[W.level.isin([0, 2])]
    feats = [c for c in W.columns if c not in ("subject", "block", "level")]
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000, class_weight="balanced"))
    return clf.fit(W[feats], (W.level == 2).astype(int)), feats


def side_signal(df: pd.DataFrame, side: str, detrend: bool, region: tuple[float, float]) -> np.ndarray:
    """region: (start, end) s used for detrending and z-scoring. Start-up and the headset coming
    off at the end are huge and would squash everything else (fNIRS2MW is z-scored on task data)."""
    cols = [c for s in side for c in CH[s] if df[f"mean_{c}"].mean() >= MIN_LIGHT]
    x = df[[f"bvi_{c}" for c in cols]].interpolate(limit_direction="both").mean(axis=1).to_numpy()
    b, a = signal.butter(3, 0.3 / (FS_OM / 2), "low")
    x = signal.resample_poly(signal.filtfilt(b, a, x), 13, 100)  # 40 Hz * 13/100 = 5.2 Hz
    t = np.arange(len(x)) / FS
    m = (t >= region[0]) & (t < region[1])
    if detrend:
        x = x - np.polyval(np.polyfit(t[m], x[m], 1), t)
    return (x - x[m].mean()) / x[m].std()


def main() -> None:
    fnirs_dir, om_dir = Path(sys.argv[1]), Path(sys.argv[2])
    model, feats = train(fnirs_dir)
    rows = []
    for rec, (f, spans) in SWITCH.items():
        df = pd.read_csv(om_dir / f)
        dropped = [c for s in "LR" for c in CH[s] if df[f"mean_{c}"].mean() < MIN_LIGHT]
        if dropped:
            print(f"{rec}: dropped dark channels {dropped}")
        for detrend in (False, True):
            for mname, (ab, cd) in MAPPINGS.items():
                region = (spans[0][1], spans[-1][2])
                sig = {"HbT_AB": side_signal(df, ab, detrend, region), "HbT_CD": side_signal(df, cd, detrend, region)}
                for lab, a, b in spans:
                    for s in range(int(a * FS), int(b * FS) - N + 1, STEP):
                        r = {}
                        for k, v in sig.items():
                            for name, val in zip(("mean", "sd", "slope", "range", "dabs"),
                                                 lib["window_features"](v[s:s + N])):
                                r[f"{k}_{name}"] = val
                        p = model.predict_proba(pd.DataFrame([r])[feats])[0, 1]
                        rows.append({"rec": rec, "detrended": detrend, "mapping": mname, "block": lab,
                                     "t0": s / FS, "p_high": p})
    R = pd.DataFrame(rows)
    out = HERE / "results"
    R.to_csv(out / "transfer_openmotion.csv", index=False)

    pd.set_option("display.width", 200)
    print("\nP(high load) per block, mean over 30 s windows (n windows in brackets)")
    for detrend in (False, True):
        print(f"\n== {'detrended' if detrend else 'raw'} ==")
        for mname in MAPPINGS:
            line = f"  {mname:20s}"
            for rec in SWITCH:
                g = R[(R.rec == rec) & (R.detrended == detrend) & (R.mapping == mname)].groupby("block").p_high
                m, n = g.mean(), g.size()
                verdict = "task highest" if m["task"] > max(m["scroll"], m["rest"]) else \
                          "task > scroll" if m["task"] > m["scroll"] else "task > rest" if m["task"] > m["rest"] else "task lowest"
                line += f" | {rec}: scroll {m['scroll']:.2f}({n['scroll']}) task {m['task']:.2f}({n['task']}) rest {m['rest']:.2f}({n['rest']}) -> {verdict}"
            print(line)




def plot(R: pd.DataFrame, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    col = {"scroll": "#2a78d6", "task": "#eb6834", "rest": "#1baf7a"}
    marker = dict(zip(MAPPINGS, ("o", "s", "^")))
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.6), sharey=True, constrained_layout=True)
    for ax, rec in zip(axes, SWITCH):
        for lab, a, b in SWITCH[rec][1]:
            ax.axvspan(a, b, color=col[lab], alpha=0.12, lw=0)
            ax.text(a + 1, 0.95, lab, color="#52514e", fontsize=10)
        for mname in MAPPINGS:
            r = R[(R.rec == rec) & R.detrended & (R.mapping == mname)]
            ax.scatter(r.t0 + lib["WIN_S"] / 2, r.p_high, marker=marker[mname], s=40,
                       c=[col[b] for b in r.block], edgecolor="#0b0b0b", lw=0.5,
                       label=mname if rec == "switch1" else None)
        ax.axhline(0.5, color="#52514e", lw=0.8, ls="--")
        ax.set_ylim(0, 1)
        ax.set_xlabel("time (s), window centre")
        ax.set_title(f"{rec}: P(high load) from the 68-person fNIRS2MW model, Open-Motion BVI (drift removed)",
                     loc="left", fontsize=10)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("P(high load), 30 s windows")
    axes[0].legend(frameon=False, fontsize=8, loc="lower left", title="which side = which fNIRS spot",
                   title_fontsize=8)
    fig.savefig(out, dpi=120)


if __name__ == "__main__":
    if "--plot-only" not in sys.argv:  # --plot-only: redraw from results/transfer_openmotion.csv
        main()
    plot(pd.read_csv(HERE / "results" / "transfer_openmotion.csv"), HERE / "results" / "transfer_openmotion.png")
