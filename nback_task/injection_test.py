#!/usr/bin/env python3
"""Does rejecting movement protect the workload reading? A semi-synthetic test.

    .venv/bin/python nback_task/injection_test.py [--seeds 10]

The n-back sessions (Amy, Sophie, Hazel, Eliza; 0/1/2/3-back) have no prompted movements, so known movements
are added: real movement artifacts (sneeze, head turn, nod, yawn, body adjustment, talking) cut from
the motion-protocol recordings of 5 people, 2 per task block at random times, added to every camera's
BFI and BVI as the change from the 2 s before the movement. The reading is then scored as low (0/1-back)
vs high (2/3-back) load with the 68-person fNIRS2MW model on BVI (30 s windows every 10 s, from 10 s
into each block; drift line from rest periods; the same normalisation in every condition).

Conditions: clean / added movements, each with the filter off and on.
Filter on: the 4-state motion model flags movement every 0.25 s; flagged stretches (plus 1 s each side)
are cut out of the 40 Hz BVI and bridged by straight lines before anything else. Whole windows are not
dropped: in real sessions the model flags 30-60% of the time for two of three people, which would
leave nothing.
No leakage: artifacts from person P are detected by a motion model trained without P.
Score: within-person AUC of high vs low windows (0.5 = chance). People differ in direction (Hazel's
reading falls with load), so "calibrated" AUC flips each person to the direction their clean recording
shows, as the loop's per-person calibration would.
Reading shift: in windows that contain an added movement, how far the score moves from the clean
recording's score (same filter setting), and how often the easy/hard call flips, with the call's threshold
set midway between the person's clean easy and hard means (what an easy + hard calibration block gives).
Writes nback_task/results_injection/{results.csv, shifts.csv, report.md, injection_test.png}.
"""
import argparse
import contextlib
import io
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import signal
from sklearn.metrics import roc_auc_score

import analyze_session as A
from motion_lifu.data import EVENTS, SUBJECTS, Scan, load_any
from motion_lifu.features import extract_scan
from motion_lifu.states import build_dataset, fit

DATA = A.ROOT / "openmotion data collection" / "nback test"
SESSIONS = [("Amy", "20261025_171835_owAMYNBACKTEST_export.csv", "P01_AMY_S02_events_converted.csv"),
            ("Sophie", "20261025_174046_owSOPHIENBACKTEST_export.csv", "P02_SOPHIE_S03_events_converted.csv"),
            ("Hazel", "20261025_180038_owHAZELNBACKTEST_export.csv", "P04_HAZEL_S04_events_converted.csv"),
            ("Eliza", "20261025_190804_owELIZANBACKTEST_export.csv", "P05_ELIZA_S05_events_converted.csv")]
MOVES = {EVENTS.index(e) for e in ("sneeze", "head_turn", "nod", "yawn", "body_adjust", "talking")}
PER_BLOCK, PAD_S, FS = 2, 1.0, A.FS
WIN, STRIDE, SKIP = 30.0, 10.0, 10.0
OUT = A.HERE / "results_injection"


def artifact_bank(motion):
    """{subject: [(bfi_delta, bvi_delta, event)]} from labelled movement bursts, each (T, 2, 8)."""
    bank = {}
    for name, s in motion.items():
        path = SUBJECTS[s["subject"]][int(name[-1]) - 1 if name[-1].isdigit() else 0]
        raw = load_any(path, name)
        ev, t = s["event"], s["t"]
        k = 0
        while k < len(ev):
            if ev[k] in MOVES:
                j = k
                while j + 1 < len(ev) and ev[j + 1] == ev[k] and t[j + 1] - t[j] < 0.3:
                    j += 1
                if t[j] - t[k] >= 1.0:
                    a = t[k] - 2.5
                    e = min(t[j] + 0.5, a + 8.0)
                    seg = (raw.t >= a) & (raw.t < e)
                    pre = (raw.t >= a - 2) & (raw.t < a)
                    if seg.sum() > 40 and pre.sum() > 40:
                        d = [np.nan_to_num(x[seg] - np.nanmedian(x[pre], axis=0)) for x in (raw.bfi, raw.bvi)]
                        bank.setdefault(s["subject"], []).append((d[0], d[1], EVENTS[ev[k]]))
                k = j + 1
            else:
                k += 1
    return bank


def gate_flags(model, t, X, ready):
    proba = np.zeros((len(X), 4))
    proba[:, model.classes_] = model.predict_proba(X)
    return t, (proba.argmax(1) != 0) & ready  # state 0 = rest


def bvi_series(scan, flags_t=None, flags=None):
    """Mean BVI over cameras at 40 Hz; with flags, flagged stretches (+-PAD_S) are cut and bridged."""
    x = np.nanmean(scan.bvi.reshape(len(scan.t), -1), axis=1)
    if flags is not None:
        bad = np.zeros(len(x), bool)
        for tf in flags_t[flags]:
            bad |= (scan.t >= tf - 0.25 - PAD_S) & (scan.t < tf + PAD_S)
        if bad.any() and (~bad).sum() > 10:
            x = x.copy()
            x[bad] = np.interp(scan.t[bad], scan.t[~bad], x[~bad])
    return x


class Scorer:
    """Windows and 68-person P(high) for one session, with everything fixed from the clean recording."""

    def __init__(self, s, scan, model, feats):
        self.s, self.scan, self.model, self.feats = s, scan, model, feats
        t = scan.t + s.t[0]  # scan clock -> session clock
        self.t = t
        x = bvi_series(scan)
        slow, ts = self._slow(x)
        base = np.zeros(len(ts), bool)
        for a, e, ph, *_ in s.phases:
            if ph in ("rest", "instruction", "beep"):
                base |= (ts >= max(a, 15)) & (ts < e)
        self.trend = np.polyfit(ts[base], slow[base], 1)
        r = (ts > 15) & (ts < s.blocks[-1]["end"] + 20)
        resid = slow - np.polyval(self.trend, ts)
        self.mu, self.sd = resid[r].mean(), resid[r].std()
        self.windows = [(b["block"], b["n"], w0) for b in s.blocks
                        for w0 in np.arange(b["start"] + SKIP, b["end"] - WIN + 1e-6, STRIDE)]

    def _slow(self, x):
        slow = signal.resample_poly(A.lp(x, 0.3), 13, 100)
        return slow, self.s.t[0] + np.arange(len(slow)) / A.FS_SLOW

    def score(self, x):
        slow, ts = self._slow(x)
        z = (slow - np.polyval(self.trend, ts) - self.mu) / self.sd
        rows = []
        for blk, n, w0 in self.windows:
            seg = z[(ts >= w0) & (ts < w0 + WIN)]
            f = {}
            for loc in ("AB", "CD"):
                f.update({f"HbT_{loc}_{k}": v for k, v in
                          zip(("mean", "sd", "slope", "range", "dabs"), A.FNIRS["window_features"](seg))})
            rows.append(f)
        return self.model.predict_proba(pd.DataFrame(rows)[self.feats])[:, 1]

    def labels(self):
        return np.array([int(n >= 2) for _, n, _ in self.windows])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--per-block", type=int, default=2, help="movements added per task block")
    args = ap.parse_args()
    global PER_BLOCK, OUT
    PER_BLOCK = args.per_block
    if PER_BLOCK != 2:
        OUT = OUT.with_name(f"{OUT.name}_{PER_BLOCK}per_block")
    OUT.mkdir(exist_ok=True)

    with contextlib.redirect_stdout(io.StringIO()):
        motion = build_dataset()
    bank = artifact_bank(motion)
    people = sorted(bank)
    print("artifacts per source person:", {p: len(v) for p, v in bank.items()})
    gates = {p: fit(motion, [n for n, s in motion.items() if s["subject"] != p], "4", True) for p in people}
    wl_model, wl_feats = A.TRANSFER["train"](A.ROOT / "public_datasets" / "fnirs2mw_whole")

    sess = []
    for name, scan_f, ev_f in SESSIONS:
        with contextlib.redirect_stdout(io.StringIO()):
            s = A.Session(DATA / scan_f, DATA / ev_f, 0.0, "utc", levels=(0, 1, 2, 3))
        scan = load_any(DATA / scan_f, name, min_light=0)
        tg, X, ready = extract_scan(scan, extended=True)
        sc = Scorer(s, scan, wl_model, wl_feats)
        sess.append({"name": name, "s": s, "scan": scan, "clean_X": (tg, X, ready), "scorer": sc})

    rows, detect, shifts = [], [], []
    for seed in range(args.seeds):
        rng = np.random.default_rng(seed)
        src = people[seed % len(people)]
        gate = gates[src]
        for S in sess:
            scan, sc, s = S["scan"], S["scorer"], S["s"]
            y = sc.labels()
            # clean
            ft, fl = gate_flags(gate, *S["clean_X"])
            clean_off = sc.score(bvi_series(scan))
            clean_on = sc.score(bvi_series(scan, ft, fl))
            # add movements
            bfi, bvi = scan.bfi.copy(), scan.bvi.copy()
            placed = []
            for b in s.blocks:
                lo, hi = b["start"] + SKIP - s.t[0], b["end"] - 10 - s.t[0]
                starts, gap, tries = [], min(12.0, (hi - lo) / (PER_BLOCK + 1)), 0
                while len(starts) < PER_BLOCK:
                    c = rng.uniform(lo, hi)
                    tries += 1
                    if all(abs(c - x) > gap for x in starts):
                        starts.append(c)
                    elif tries > 200:  # early picks left no room: start this block again
                        starts, tries = [], 0
                for c in starts:
                    dfi, dvi, kind = bank[src][rng.integers(len(bank[src]))]
                    i0 = np.searchsorted(scan.t, c)
                    i1 = min(i0 + len(dfi), len(scan.t))
                    bfi[i0:i1] += dfi[:i1 - i0]
                    bvi[i0:i1] += dvi[:i1 - i0]
                    placed.append((c + s.t[0], (i1 - i0) / FS, kind))
            noisy = Scan(name=scan.name, t=scan.t, bfi=bfi, bvi=bvi)
            nt, nX, nr = extract_scan(noisy, extended=True)
            ft2, fl2 = gate_flags(gate, nt + s.t[0], nX, nr)
            ft2 = ft2 - s.t[0]  # back to scan clock for cutting
            mov_off = sc.score(bvi_series(noisy))
            mov_on = sc.score(bvi_series(noisy, ft2, fl2))
            touched = np.array([any(c < w0 + WIN and c + dur > w0 for c, dur, _ in placed)
                                for _, _, w0 in sc.windows])
            for filt, clean, mov in (("off", clean_off, mov_off), ("on", clean_on, mov_on)):
                thr = (clean[y == 0].mean() + clean[y == 1].mean()) / 2
                shifts.append({"seed": seed, "person": S["name"], "filter": filt, "windows": int(touched.sum()),
                               "mean shift": np.abs(mov - clean)[touched].mean(),
                               "calls flipped": ((mov > thr) != (clean > thr))[touched].mean()})
            for c, dur, kind in placed:
                hit = np.any(fl2 & (ft2 + s.t[0] >= c) & (ft2 + s.t[0] < c + dur + 2))
                detect.append({"seed": seed, "person": S["name"], "kind": kind, "caught": bool(hit)})
            for cond, p in (("clean, filter off", clean_off), ("clean, filter on", clean_on),
                            ("movements added, filter off", mov_off), ("movements added, filter on", mov_on)):
                rows.append({"seed": seed, "source": src, "person": S["name"], "condition": cond,
                             "auc": roc_auc_score(y, p)})
        print(f"seed {seed} (artifacts from {src}) done")

    R = pd.DataFrame(rows)
    ref = R[R.condition == "clean, filter off"].groupby("person").auc.mean()
    direction = np.sign(ref - 0.5).replace(0, 1)
    R["calibrated auc"] = np.where(R.person.map(direction) > 0, R.auc, 1 - R.auc)
    R.to_csv(OUT / "results.csv", index=False)
    Sh = pd.DataFrame(shifts)
    Sh.to_csv(OUT / "shifts.csv", index=False)
    shift_tab = Sh.groupby(["filter", "person"])[["mean shift", "calls flipped"]].mean().unstack(0)
    Dt = pd.DataFrame(detect)
    order = ["clean, filter off", "clean, filter on", "movements added, filter off", "movements added, filter on"]
    tab = R.groupby(["condition", "person"])["calibrated auc"].mean().unstack().reindex(order)
    tab["mean"] = tab.mean(axis=1)
    raw = R.groupby(["condition", "person"]).auc.mean().unstack().reindex(order)
    pd.set_option("display.width", 200)
    lines = ["# Movement-injection test", "",
             f"{args.seeds} placements x {len(SESSIONS)} sessions; {PER_BLOCK} real movement artifacts per task block; "
             f"each detected by a motion model that never saw its source person.", "",
             "Calibrated AUC, high (2/3-back) vs low (0/1-back) windows, mean over placements (0.5 = chance):", "",
             A_md(tab), "", "Raw AUC (no direction flip):", "", A_md(raw), "",
             f"Added movements caught by the motion check: {Dt.caught.mean():.0%} "
             + "(" + ", ".join(f"{k} {g.caught.mean():.0%}" for k, g in Dt.groupby("kind")) + ")", "",
             f"Reading shift in the {Sh[Sh['filter'] == 'off'].windows.mean():.0f} windows per session that contain an added "
             "movement (score 0-1; flipped = easy/hard call changes vs the clean recording):", "",
             "| person | mean shift, filter off | mean shift, filter on | calls flipped, filter off | calls flipped, filter on |",
             "|---|---|---|---|---|"]
    for person, r in shift_tab.iterrows():
        lines.append(f"| {person} | {r[('mean shift', 'off')]:.3f} | {r[('mean shift', 'on')]:.3f} | "
                     f"{r[('calls flipped', 'off')]:.0%} | {r[('calls flipped', 'on')]:.0%} |")
    m = shift_tab.mean()
    lines.append(f"| mean | {m[('mean shift', 'off')]:.3f} | {m[('mean shift', 'on')]:.3f} | "
                 f"{m[('calls flipped', 'off')]:.0%} | {m[('calls flipped', 'on')]:.0%} |")
    (OUT / "report.md").write_text("\n".join(lines))
    print("\n".join(lines))
    plot(R, order, Sh)


def A_md(df):
    cols = list(df.columns)
    out = ["| condition | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
    for idx, row in df.iterrows():
        out.append(f"| {idx} | " + " | ".join(f"{v:.2f}" for v in row.values) + " |")
    return "\n".join(out)


def plot(R, order, Sh):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cols = {"Amy": "#2a78d6", "Sophie": "#eb6834", "Hazel": "#1baf7a", "Eliza": "#eda100"}
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(15, 5), width_ratios=(2, 1), constrained_layout=True)
    for k, cond in enumerate(order):
        g = R[R.condition == cond]
        m = g.groupby("person")["calibrated auc"].mean()
        ax.bar(k, m.mean(), width=0.6, color="#c9d6e3")
        ax.text(k, 0.03, f"{m.mean():.2f}", ha="center", fontsize=11)
        for j, (p, v) in enumerate(m.items()):
            ax.scatter(k + (j - 1.5) * 0.12, v, s=60, color=cols[p], edgecolor="white", lw=1.5, zorder=3,
                       label=p if k == 0 else None)
    ax.axhline(0.5, color="#52514e", ls="--", lw=1)
    ax.set_xticks(range(len(order)), [c.replace(", ", "\n") for c in order])
    ax.set_ylim(0, 1)
    ax.set_ylabel("calibrated AUC, low vs high load (0.5 = chance)")
    ax.set_title("Real movement artifacts added to real n-back recordings: does cutting out flagged movement help?",
                 loc="left", fontsize=10)
    ax.legend(frameon=False, loc="upper right")
    ax.spines[["top", "right"]].set_visible(False)
    flips = Sh.groupby(["filter", "person"])["calls flipped"].mean()
    for k, filt in enumerate(("off", "on")):
        ax2.bar(k, 100 * flips[filt].mean(), width=0.6, color="#c9d6e3")
        ax2.text(k, 1, f"{100 * flips[filt].mean():.0f}%", ha="center", fontsize=11)
        for j, (p, v) in enumerate(flips[filt].items()):
            ax2.scatter(k + (j - 1.5) * 0.12, 100 * v, s=60, color=cols[p], edgecolor="white", lw=1.5, zorder=3)
    ax2.set_xticks([0, 1], ["filter off", "filter on"])
    ax2.set_ylabel("easy/hard calls flipped by movement (%)")
    ax2.set_title("Windows containing an added movement", loc="left", fontsize=10)
    ax2.spines[["top", "right"]].set_visible(False)
    fig.savefig(OUT / "injection_test.png", dpi=120)


if __name__ == "__main__":
    main()
