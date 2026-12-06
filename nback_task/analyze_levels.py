#!/usr/bin/env python3
"""Dose-response analysis for an Open-Motion session with ONE task block per n-back level
(e.g. the team app's 0 → 1 → 2 → 3-back run). With one block per level nothing can be trained and
tested inside the session; instead this asks whether each measure rises with the level, the way the
participant's own ratings did.

    .venv/bin/python nback_task/analyze_levels.py SCAN_export.csv EVENTS.csv [--out DIR]

EVENTS is in tufts_nback.html's format (convert_events.py makes it from the team app's file).
Because the levels come in a fixed rising order, device drift also rises with the level. So every
signal's trend is fitted on the NON-task stretches only (rest, instructions, countdown; after the
15 s warm-up; moments the motion gate flags left out) and each block is measured against it, in
units of that baseline's spread. Each block is scored from 10 s after its start.

Per block: BFI (blood flow), BVI (blood volume), heart rate and pulse amplitude vs baseline, the
68-person fNIRS2MW engagement score (30 s windows every 10 s; gate on = windows with >= 1 s of
flagged movement dropped), movement share, and the participant's ratings when the events have them.
"""
import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import signal, stats

import analyze_session as A

SKIP_S, WARMUP_S = 10.0, 15.0


def trend_removed(x, t, base):
    """x minus a straight line fitted on the baseline samples, in units of the baseline's spread."""
    fit = np.polyfit(t[base], x[base], 1)
    r = x - np.polyval(fit, t)
    return r / r[base].std()


def heart_rate(pulse, fs=A.FS):
    f, p = signal.welch(pulse, fs, nperseg=min(len(pulse), 1024), nfft=8192)
    band = (f > 0.8) & (f < 2.5)
    return 60 * f[band][np.argmax(p[band])]


def md_table(df):
    fmt = lambda v: f"{v:.2f}" if isinstance(v, float) else str(v)
    head = "| " + " | ".join(df.columns) + " |"
    return "\n".join([head, "|" + "---|" * len(df.columns)] +
                     ["| " + " | ".join(fmt(v) for v in row) + " |" for row in df.itertuples(index=False)])


def ratings(events_csv):
    out = {}
    for _, r in pd.read_csv(events_csv).iterrows():
        if r["phase"] == "tlx" and r["event"] == "phase_end" and isinstance(r["detail"], str):
            out[int(r["block"])] = {k: v for k, v in re.findall(r"(\w+)=([^;]+)", r["detail"])}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("scan")
    ap.add_argument("events")
    ap.add_argument("--tz", choices=("auto", "utc", "local"), default="utc")
    ap.add_argument("--out", type=Path, default=A.HERE / "results_levels")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    s = A.Session(Path(args.scan), Path(args.events), 0.0, args.tz, levels=(0, 1, 2, 3))
    t = s.t
    moving40 = np.interp(t, s.gate_t, s.moving.astype(float), left=1, right=1) > 0.5
    in_task = np.zeros(len(t), bool)
    for b in s.blocks:
        in_task |= (t >= b["start"]) & (t < b["end"])
    labelled = np.zeros(len(t), bool)
    for a, e, *_ in s.phases:
        labelled |= (t >= a) & (t < e)
    base = labelled & ~in_task & (t > WARMUP_S) & ~moving40
    rest_mask = np.zeros(len(t), bool)
    rests = [(a, e) for a, e, ph, *_ in s.phases if ph == "rest"]
    for a, e in rests:
        rest_mask |= (t >= a) & (t < e)

    cols = lambda kind: s.df[[f"{kind}_{c}" for c in s.usable]].interpolate(limit_direction="both").mean(axis=1).to_numpy()
    bfi, bvi = cols("bfi"), cols("bvi")
    bfi_slow, bvi_slow = A.lp(bfi, 0.1), A.lp(bvi, 0.1)
    sig = {"BFI": trend_removed(bfi_slow, t, base), "BVI": trend_removed(bvi_slow, t, base)}
    pulse = A.bp((bfi - bfi.mean()) / bfi.std(), 0.7, 3.0)

    # engagement: the 68-person model on BVI, trend removed from the baseline only, z over the session
    slow = signal.resample_poly(A.lp(bvi, 0.3), 13, 100)
    ts = t[0] + np.arange(len(slow)) / A.FS_SLOW
    base_s = np.interp(ts, t, base.astype(float)) > 0.5
    hbt = slow - np.polyval(np.polyfit(ts[base_s], slow[base_s], 1), ts)
    region = (ts > WARMUP_S) & (ts < s.blocks[-1]["end"] + 20)
    hbt = (hbt - hbt[region].mean()) / hbt[region].std()
    model, feats = A.TRANSFER["train"](A.ROOT / "public_datasets" / "fnirs2mw_whole")

    rest_hr = np.mean([heart_rate(pulse[(t >= a) & (t < e)]) for a, e, ph, *_ in s.phases
                       if ph == "rest" and e - a >= 15 and a > WARMUP_S])
    rest_amp = pulse[rest_mask & ~moving40].std()
    rate = ratings(args.events)
    rows, win_rows = [], []
    for b in s.blocks:
        m = (t >= b["start"] + SKIP_S) & (t < b["end"])
        mc = m & ~moving40
        r = {"block": b["block"], "n-back": b["n"], "moving %": 100 * moving40[m].mean()}
        for k, x in sig.items():
            r[f"{k} vs baseline (SD)"] = x[mc].mean()
        # drift check without any trend fit: block vs the average of the 20 s rest before and the rest after
        # it (averaging both sides cancels a steady drift; one side alone swings with warm-up)
        before = [x for x in rests if x[1] <= b["start"]]
        after = [x for x in rests if x[0] >= b["end"]]
        for k, x in (("BVI", bvi_slow), ("BFI", bfi_slow)):
            if before and after:
                bracket = np.mean([x[(t >= a) & (t < e)].mean() for a, e in (before[-1], after[0])])
                r[f"{k} vs rest before+after (SD)"] = (x[m].mean() - bracket) / x[t > WARMUP_S].std()
            else:
                r[f"{k} vs rest before+after (SD)"] = np.nan
        r["heart rate (bpm)"] = heart_rate(pulse[m])
        r["heart rate vs rest (bpm)"] = r["heart rate (bpm)"] - rest_hr
        # same drift check as for BVI: vs the 20 s rests just before and after this block
        if before and after:
            local = np.mean([heart_rate(pulse[(t >= a) & (t < e)]) for a, e in (before[-1], after[0])])
            r["heart rate vs rest before+after (bpm)"] = r["heart rate (bpm)"] - local
        else:
            r["heart rate vs rest before+after (bpm)"] = np.nan
        r["pulse amplitude vs rest"] = pulse[mc].std() / rest_amp
        for w0 in np.arange(b["start"] + SKIP_S, b["end"] - 30 + 1e-6, 10.0):
            seg = hbt[(ts >= w0) & (ts < w0 + 30)]
            f = {}
            for loc in ("AB", "CD"):
                f.update({f"HbT_{loc}_{k}": v for k, v in
                          zip(("mean", "sd", "slope", "range", "dabs"), A.FNIRS["window_features"](seg))})
            mv = A.HOP_S * np.sum(s.moving & (s.gate_t >= w0) & (s.gate_t < w0 + 30))
            win_rows.append({"block": b["block"], "n": b["n"], "t0": w0, "moving_s": mv,
                             "p_engaged": model.predict_proba(pd.DataFrame([f])[feats])[0, 1]})
        W = pd.DataFrame([w for w in win_rows if w["block"] == b["block"]])
        r["engagement, gate off"] = W.p_engaged.mean()
        clean = W[W.moving_s < A.MAX_MOVING_S]
        r["engagement, gate on"] = clean.p_engaged.mean() if len(clean) else np.nan
        r["windows dropped"] = f"{len(W) - len(clean)}/{len(W)}"
        if b["block"] in rate:
            r["rated mental demand"] = float(rate[b["block"]].get("mental", np.nan))
        rows.append(r)
    R = pd.DataFrame(rows)
    numeric = [c for c in R.columns if c not in ("block", "n-back", "windows dropped") and R[c].dtype != object]
    rho = {c: stats.spearmanr(R["n-back"], R[c], nan_policy="omit").statistic for c in numeric if R[c].notna().sum() >= 3}

    pd.set_option("display.width", 200)
    lines = ["# Open-Motion n-back levels report", "",
             f"{s.name}: {len(s.blocks)} task blocks (levels {[b['n'] for b in s.blocks]}), "
             f"cameras used {', '.join(s.usable)}, too dark: {', '.join(c for c, v in s.light.items() if v < A.MIN_LIGHT) or 'none'}. "
             f"Baseline for the trend: {base.sum() / A.FS:.0f} s of non-task signal. Rest heart rate {rest_hr:.0f} bpm.", "",
             md_table(R), "",
             "Rank correlation with the n-back level (4 points: 1.0 = rises at every step; cannot be significant on its own):", ""]
    lines += [f"- {c}: {v:+.2f}" for c, v in rho.items()]
    # signal quality over time: an irregular pulse is read as movement by the motion model.
    # (Amy's was irregular for ~4 min; Sophie's sensor warmed the same way but her pulse was clean
    # from the start, so warm-up alone does not explain it.)
    temps = [c for c in s.df.columns if c.startswith("temp_") and s.df[c].notna().mean() > 0.5]
    minutes = range(int(t[-1] // 60) + 1)
    temp = [s.df.loc[(t >= 60 * k) & (t < 60 * k + 60), temps].mean().mean() for k in minutes]
    reg = [np.median(s.pulse_regularity[(s.gate_t >= 60 * k) & (s.gate_t < 60 * k + 60)]) for k in minutes]
    mov = [100 * s.moving[(s.gate_t >= 60 * k) & (s.gate_t < 60 * k + 60)].mean() for k in minutes]
    lines += ["", "Signal check, per minute of the scan (the motion model reads an irregular pulse as movement):", "",
              "| minute | " + " | ".join(str(k) for k in minutes) + " |", "|---|" + "---|" * len(minutes),
              "| sensor temp (°C) | " + " | ".join(f"{v:.1f}" for v in temp) + " |",
              "| pulse regularity (≈0.45+ when settled) | " + " | ".join(f"{v:.2f}" for v in reg) + " |",
              "| flagged as moving (%) | " + " | ".join(f"{v:.0f}" for v in mov) + " |"]
    (args.out / "report.md").write_text("\n".join(lines))
    R.to_csv(args.out / "levels.csv", index=False)
    pd.DataFrame(win_rows).to_csv(args.out / "windows.csv", index=False)
    plot(s, t, sig, moving40, R, pd.DataFrame(win_rows), args.out / "summary.png")
    print("\n".join(lines))


def plot(s, t, sig, moving40, R, W, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    lvl = {0: "#cde2fb", 1: "#86b6ef", 2: "#3987e5", 3: "#184f95"}  # one hue, light -> dark = easy -> hard
    fig = plt.figure(figsize=(15, 8.5), constrained_layout=True)
    gs = fig.add_gridspec(2, 5, height_ratios=[1.3, 1])
    a = fig.add_subplot(gs[0, :])
    for b in s.blocks:
        a.axvspan(b["start"], b["end"], color=lvl[b["n"]], alpha=0.35, lw=0)
        a.text(b["start"] + 2, 3.3, f"{b['n']}-back", fontsize=10, color="#0b0b0b")
    for st, e, ph, *_ in s.phases:
        if ph == "rest":
            a.axvspan(st, e, color="#c9c8c2", alpha=0.35, lw=0)
    a.plot(t[::8], np.clip(sig["BFI"][::8], -4, 4), color="#eb6834", lw=1.4, label="BFI blood flow")
    a.plot(t[::8], np.clip(sig["BVI"][::8], -4, 4), color="#1baf7a", lw=1.4, label="BVI blood volume")
    mv = s.gate_t[s.moving]
    a.scatter(mv, np.full(len(mv), -3.7), s=5, color="#d03b3b", label="motion gate: movement")
    a.axhline(0, color="#52514e", lw=0.8)
    a.set_ylim(-4, 3.8); a.set_xlim(0, t[-1])
    a.set_ylabel("vs baseline trend (SD)")
    a.set_title(f"{s.name}: signals after removing the trend fitted on rest and instruction periods (grey = rest)",
                loc="left", fontsize=10)
    a.legend(frameon=False, ncol=3, fontsize=9, loc="lower right", bbox_to_anchor=(1, 1))
    a.set_xlabel("scan time (s)")
    panels = [("BFI vs baseline (SD)", "blood flow (SD)"), ("BVI vs baseline (SD)", "blood volume (SD)"),
              ("heart rate vs rest (bpm)", "heart rate vs rest (bpm)"),
              ("engagement, gate off", "engagement (68-person model, all windows)"),
              ("rated mental demand", "her rating (0-100)")]
    for k, (col, lab) in enumerate(panels):
        ax = fig.add_subplot(gs[1, k])
        if col in R:
            ax.bar(R["n-back"], R[col], color=[lvl[n] for n in R["n-back"]], width=0.6)
            for x, y in zip(R["n-back"], R[col]):
                ax.text(x, y, f"{y:.2f}" if abs(y) < 10 else f"{y:.0f}", ha="center",
                        va="bottom" if y >= 0 else "top", fontsize=9)
        ax.axhline(0, color="#52514e", lw=0.8)
        ax.set_xticks(range(4), [f"{n}-back" for n in range(4)], fontsize=9)
        ax.set_title(lab, loc="left", fontsize=10)
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(out, dpi=110)


if __name__ == "__main__":
    main()
