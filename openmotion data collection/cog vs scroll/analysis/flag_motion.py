"""Run the Part 1 body-state model (motion_lifu, 4 classes) over the cognitive SWITCH recordings
and save a movement flag every 0.25 s, so analyze_switch.py --clean can drop moving windows.

    python flag_motion.py <cog vs scroll dir> <analysis dir>

Writes motion_flags_<rec>.csv (t, state, p_rest, moving) and motion_flags.png.
Low-light cameras are kept here (min_light=0) so the model sees the same 8 cameras it was
trained on; movement shows up even on dim channels. The BFI analysis itself still drops them.
"""
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

D, OUTDIR = Path(sys.argv[1]), Path(sys.argv[2])
ROOT = Path(__file__).resolve().parents[3]  # "Neurotech Hack"
sys.path.insert(0, str(ROOT))
from motion_lifu.data import load_any  # noqa: E402
from motion_lifu.features import extract_scan  # noqa: E402

SWITCH = {"switch1": "20261024_201517_owAMYSWITCH_export.csv",
          "switch2": "20261024_202002_owAMYSWITCH_export.csv"}
# same blocks as analyze_switch.py, for the plot
SPANS = {"switch1": [("scroll", 20, 64), ("cog", 79, 155), ("rest", 170, 205)],
         "switch2": [("scroll", 25, 60), ("cog", 84, 109), ("rest", 124, 184)]}
SWITCH_TIMES = {"switch1": [69, 160], "switch2": [79, 114]}
COL = {"scroll": "#2a78d6", "cog": "#eb6834", "rest": "#1baf7a"}
STATE_COL = {"rest": "#c9c8c2", "small": "#2a78d6", "big": "#eb6834", "headset": "#1baf7a"}

bundle = joblib.load(ROOT / "motion_lifu" / "models" / "state_classifier_4class.joblib")
model, states = bundle["model"], bundle["states"]

fig, axes = plt.subplots(len(SWITCH), 1, figsize=(14, 2.6 * len(SWITCH)), sharex=True, constrained_layout=True)
for ax, (rec, f) in zip(axes, SWITCH.items()):
    scan = load_any(D / f, rec, min_light=0)
    t, X, ready = extract_scan(scan, extended=True)
    proba = np.zeros((len(X), len(states)))
    proba[:, model.classes_] = model.predict_proba(X)
    state = np.array(states)[proba.argmax(1)]
    out = pd.DataFrame({"t": t, "state": state, "p_rest": proba[:, states.index("rest")],
                        "moving": (state != "rest") & ready, "ready": ready})
    out.to_csv(OUTDIR / f"motion_flags_{rec}.csv", index=False)

    r = out[out.ready]
    print(f"{rec}: moving {r.moving.mean():.0%} of the time | states "
          + ", ".join(f"{s}={(r.state == s).mean():.0%}" for s in states))
    for lab, a, b in SPANS[rec]:
        m = (r.t >= a) & (r.t < b)
        print(f"   {lab:6s} {a:>3}-{b:<3}s moving {r.moving[m].mean():.0%}")
    for ts in SWITCH_TIMES[rec]:
        m = (r.t >= ts - 5) & (r.t <= ts + 5)
        print(f"   within 5 s of switch at {ts}s: moving {r.moving[m].mean():.0%}")

    for lab, a, b in SPANS[rec]:
        ax.axvspan(a, b, ymin=0.55, ymax=1, color=COL[lab], alpha=0.15, lw=0)
        ax.text(a + 1, 1.12, lab, fontsize=9, color="#52514e")
    ax.plot(t, 1 - out.p_rest, color="#0b0b0b", lw=1, label="P(moving)")
    for s in states[1:]:
        m = out.state == s
        ax.scatter(t[m], np.full(m.sum(), -0.12), s=6, color=STATE_COL[s], label=f"predicted {s}")
    for ts in SWITCH_TIMES[rec]:
        ax.axvline(ts, color="#e34948", lw=1.5, ls="--")
    ax.set_ylim(-0.25, 1.25)
    ax.set_title(f"{rec}: Part 1 motion model on the cognitive recording "
                 "(red dashes = task switches found earlier, shaded = blocks used)", loc="left", fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
axes[0].legend(frameon=False, ncol=4, fontsize=8, loc="upper right", bbox_to_anchor=(1, 1.35))
axes[-1].set_xlabel("time (s)")
fig.savefig(OUTDIR / "motion_flags.png", dpi=110)
