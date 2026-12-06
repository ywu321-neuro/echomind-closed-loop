#!/usr/bin/env python3
"""One-command analysis of Open-Motion n-back sessions (short 0/2-back protocol of tufts_nback.html).

    .venv/bin/python nback_task/analyze_session.py SCAN1_export.csv EVENTS1.csv [SCAN2 EVENTS2 ...] [--out DIR]

For each session (one app export + the events CSV the task page downloaded):
  1. Label every frame with phase / block / level / movement prompt (label_scan.py).
  2. Quality check: light per camera (below 10 counts is too dark for BFI), light drift, sensor temperature.
  3. Motion gate: the 5-person body-state model (motion_lifu) every 0.25 s, checked against the logged prompts.
  4. Workload windows inside task blocks (30 s, every 10 s, from 10 s in): BVI as a total-haemoglobin
     stand-in (fNIRS2MW features), BFI level and slope, heart rate, pulse amplitude.
  5. 0-back vs 2-back decoding, each with the motion gate off and on (gate on = drop windows with
     >= 1 s of flagged movement):
       public68     the 68-person fNIRS2MW model on BVI, nothing trained on our data
       person BVI   leave-one-block-out inside each session, BVI features only
       person all   same, BVI + BFI + heart rate + pulse amplitude
       team BVI/all leave-one-person-out across sessions (only with 2+ people)
     Scores are summarised per block: "absolute" calls a block 2-back when its mean score > 0.5;
     "relative" calls the top half of a session's blocks 2-back (no threshold needed). Blocks with
     and without movement prompts are reported separately.
Writes <out>/report.md, windows.csv, summary.png. Small numbers: 8 blocks per person.
For a dry run before real data: fake_events.py writes made-up events for any export
(use --win 10 --stride 5 --skip 2 with its short blocks).
"""
import argparse
import runpy
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy import signal
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
import label_scan as ls  # noqa: E402
from motion_lifu.data import MIN_LIGHT, load_any  # noqa: E402
from motion_lifu.features import extract_scan, feature_names  # noqa: E402

TRANSFER = runpy.run_path(str(ROOT / "workload" / "transfer_openmotion.py"), run_name="lib")
FNIRS = TRANSFER["lib"]
STATE_MODEL = ROOT / "motion_lifu" / "models" / "state_classifier_4class.joblib"
FS = 40.0
FS_SLOW = FNIRS["FS"]  # 5.2 Hz, as fNIRS2MW
HOP_S = 0.25
MAX_MOVING_S = 1.0
HBT_FEATS = [f"HbT_{loc}_{k}" for loc in ("AB", "CD") for k in ("mean", "sd", "slope", "range", "dabs")]
EXTRA_FEATS = ["BFI_mean", "BFI_slope", "HR", "pulse_amp"]


def bp(x, lo, hi):
    b, a = signal.butter(3, [lo / (FS / 2), hi / (FS / 2)], "band")
    return signal.filtfilt(b, a, x)


def lp(x, hi, fs=FS):
    b, a = signal.butter(3, hi / (fs / 2), "low")
    return signal.filtfilt(b, a, x)


def zscore_in(x, t, region, detrend=True):
    m = (t >= region[0]) & (t < region[1])
    if detrend:
        x = x - np.polyval(np.polyfit(t[m], x[m], 1), t)
    return (x - x[m].mean()) / x[m].std()


class Session:
    def __init__(self, scan_csv: Path, events_csv: Path, offset: float, tz: str, levels=(0, 2)):
        """levels: the n-back levels whose task blocks are kept (analyze_levels.py keeps 0-3)."""
        self.scan_csv = scan_csv
        df = pd.read_csv(scan_csv)
        tcol = ls.time_column(list(df.columns))
        if tcol != "timestamp_s":
            sys.exit(f"{scan_csv.name}: analyze_session.py reads app exports (*_export.csv)")
        intervals, taps, cues = ls.load_events(events_csv)
        self.participant = pd.read_csv(events_csv, usecols=["participant"]).participant.iloc[0]
        self.name = f"{self.participant} ({scan_csv.name[:15]})"
        t = df[tcol].to_numpy()
        t0, self.tz = ls.pick_start(ls.scan_start_candidates(scan_csv), t[-1], intervals, tz, "utc")
        t0 += offset  # scan time = epoch - t0
        self.df, self.t = df, t
        self.cues = [(c - t0, k) for c, k in cues]
        self.taps = [x - t0 for x in taps]
        # every labelled phase in scan time: (start, end, phase, block, n)
        self.phases = [(a - t0, e - t0, phase, b, n) for a, e, phase, b, n in intervals]
        self.blocks = [{"block": int(b), "n": int(n), "start": a - t0, "end": e - t0,
                        "cued": any(a - t0 <= c < e - t0 for c, _ in self.cues)}
                       for a, e, phase, b, n in intervals if phase == "task" and int(n) in levels
                       and e - t0 > 0 and a - t0 < t[-1]]
        if not self.blocks:
            sys.exit(f"{self.name}: no task blocks at levels {levels} fall inside the scan")
        self.region = (self.blocks[0]["start"], self.blocks[-1]["end"])
        active = [c[4:] for c in df.columns if c.startswith("bfi_") and df[c].notna().mean() > 0.5]
        task = np.zeros(len(t), bool)
        for b in self.blocks:
            task |= (t >= b["start"]) & (t < b["end"])
        self.light = {c: float(df.loc[task, f"mean_{c}"].mean()) for c in active}
        self.usable = [c for c in active if self.light[c] >= MIN_LIGHT]
        if not self.usable:
            sys.exit(f"{self.name}: every camera is below {MIN_LIGHT} light counts")
        self._qc(task)
        self._gate()
        self._signals()

    def _qc(self, task):
        tt = self.t[task]
        first, last = task & (self.t < tt[0] + 60), task & (self.t > tt[-1] - 60)
        self.drift = {c: 100 * (self.df.loc[last, f"mean_{c}"].mean() / self.df.loc[first, f"mean_{c}"].mean() - 1)
                      for c in self.usable}
        temps = [c for c in self.df.columns if c.startswith("temp_") and self.df[c].notna().mean() > 0.5]
        self.temp = (float(self.df.loc[first, temps].mean().mean()), float(self.df.loc[last, temps].mean().mean())) \
            if temps else (np.nan, np.nan)

    def _gate(self):
        bundle = joblib.load(STATE_MODEL)
        scan = load_any(self.scan_csv, self.name, min_light=0)  # same cameras the model was trained on
        tg, X, ready = extract_scan(scan, extended=True)
        proba = np.zeros((len(X), len(bundle["states"])))
        proba[:, bundle["model"].classes_] = bundle["model"].predict_proba(X)
        self.gate_t = tg + self.t[0]  # load_any starts its clock at the first frame
        self.gate_state = np.array(bundle["states"])[proba.argmax(1)]
        self.moving = (self.gate_state != "rest") & ready
        self.pulse_regularity = X[:, feature_names(extended=True).index("bfi_pulse_ac")]

    def _signals(self):
        d, t = self.df, self.t
        cols = lambda kind: d[[f"{kind}_{c}" for c in self.usable]].interpolate(limit_direction="both").mean(axis=1).to_numpy()
        bvi = signal.resample_poly(lp(cols("bvi"), 0.3), 13, 100)  # 40 Hz -> 5.2 Hz
        self.t_slow = t[0] + np.arange(len(bvi)) / FS_SLOW
        self.hbt = zscore_in(bvi, self.t_slow, self.region)
        bfi = cols("bfi")
        self.bfi_level = zscore_in(lp(bfi, 0.1), t, self.region)
        self.pulse = bp(zscore_in(bfi, t, self.region, detrend=False), 0.7, 3.0)

    def windows(self, win, stride, skip) -> pd.DataFrame:
        rows = []
        for b in self.blocks:
            s = b["start"] + skip
            while s + win <= b["end"] + 1e-6:
                e = s + win
                r = {"session": self.name, "participant": self.participant, "block": b["block"], "n": b["n"],
                     "y": int(b["n"] == 2), "cued": b["cued"], "t0": s, "t_mid": s + win / 2}
                hb = self.hbt[(self.t_slow >= s) & (self.t_slow < e)]
                for loc in ("AB", "CD"):  # both sides averaged into both fNIRS spots (mapping did not matter)
                    r.update({f"HbT_{loc}_{k}": v for k, v in
                              zip(("mean", "sd", "slope", "range", "dabs"), FNIRS["window_features"](hb))})
                m = (self.t >= s) & (self.t < e)
                lvl = self.bfi_level[m]
                r["BFI_mean"] = lvl.mean()
                r["BFI_slope"] = np.polyfit(np.arange(len(lvl)) / FS, lvl, 1)[0]
                f, p = signal.welch(self.pulse[m], FS, nperseg=min(m.sum(), 1024), nfft=8192)
                band = (f > 0.8) & (f < 2.5)
                r["HR"] = 60 * f[band][np.argmax(p[band])]
                r["pulse_amp"] = self.pulse[m].std()
                r["moving_s"] = HOP_S * np.sum(self.moving & (self.gate_t >= s) & (self.gate_t < e))
                rows.append(r)
                s += stride
        return pd.DataFrame(rows)

    def cue_check(self):
        """Prompts the gate caught (movement within the prompt window) and flags outside prompts."""
        hit = [bool(np.any(self.moving & (self.gate_t >= c) & (self.gate_t < c + ls.CUE_WINDOW_S))) for c, _ in self.cues]
        in_task = np.zeros(len(self.gate_t), bool)
        for b in self.blocks:
            in_task |= (self.gate_t >= b["start"]) & (self.gate_t < b["end"])
        near_cue = np.zeros(len(self.gate_t), bool)
        for c, _ in self.cues:
            near_cue |= (self.gate_t >= c - 2) & (self.gate_t < c + ls.CUE_WINDOW_S + 2)
        quiet = in_task & ~near_cue
        per_min = self.moving[quiet].sum() * HOP_S / max(quiet.sum() * HOP_S / 60, 1e-9)
        return sum(hit), len(hit), per_min


# ---------------- decoders ----------------

def logreg():
    return make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=2000, class_weight="balanced"))


def zwithin(W, feats):
    """Each feature z-scored within its session (no labels used)."""
    Z = W.copy()
    Z[feats] = W.groupby("session")[feats].transform(lambda v: (v - v.mean()) / (v.std() + 1e-9))
    return Z


def person_lobo(W, feats):
    """Leave-one-block-out inside each session."""
    Z, out = zwithin(W, feats), pd.Series(np.nan, index=W.index)
    for _, g in Z.groupby("session"):
        for b in g.block.unique():
            tr, te = g[g.block != b], g[g.block == b]
            if tr.y.nunique() == 2:
                out[te.index] = logreg().fit(tr[feats], tr.y).predict_proba(te[feats])[:, 1]
    return out


def team_lopo(W, feats):
    """Leave-one-person-out across sessions."""
    Z, out = zwithin(W, feats), pd.Series(np.nan, index=W.index)
    for p in Z.participant.unique():
        tr, te = Z[Z.participant != p], Z[Z.participant == p]
        if tr.y.nunique() == 2:
            out[te.index] = logreg().fit(tr[feats], tr.y).predict_proba(te[feats])[:, 1]
    return out


def block_scores(W, score):
    """Per block: mean score, label, prompted or not."""
    B = W.assign(score=score).dropna(subset=["score"]).groupby(["session", "block"]).agg(
        y=("y", "first"), cued=("cued", "first"), score=("score", "mean")).reset_index()
    B["abs_pred"] = (B.score > 0.5).astype(int)
    B["rel_pred"] = B.groupby("session").score.transform(lambda s: (s.rank(method="first") > len(s) / 2).astype(int))
    return B


def summarise(B):
    out = {}
    for subset, m in (("all blocks", np.ones(len(B), bool)), ("prompted blocks", B.cued.values),
                      ("unprompted blocks", ~B.cued.values)):
        b = B[m]
        if len(b) == 0:
            continue
        aucs = [roc_auc_score(g.y, g.score) for _, g in b.groupby("session") if g.y.nunique() == 2]
        out[subset] = {"blocks": len(b), "absolute": (b.abs_pred == b.y).mean(), "relative": (b.rel_pred == b.y).mean(),
                       "AUC": np.mean(aucs) if aucs else np.nan}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pairs", nargs="+", help="SCAN_export.csv EVENTS.csv [SCAN2 EVENTS2 ...]")
    ap.add_argument("--offset", type=float, nargs="*", help="sync-tap offset per session (s)")
    ap.add_argument("--tz", choices=("auto", "utc", "local"), default="auto")
    ap.add_argument("--win", type=float, default=30.0)
    ap.add_argument("--stride", type=float, default=10.0)
    ap.add_argument("--skip", type=float, default=10.0, help="seconds skipped at each block start")
    ap.add_argument("--out", type=Path, default=HERE / "results")
    args = ap.parse_args()
    if len(args.pairs) % 2:
        sys.exit("Give scan and events files in pairs.")
    pairs = list(zip(args.pairs[::2], args.pairs[1::2]))
    offsets = args.offset or [0.0] * len(pairs)
    args.out.mkdir(parents=True, exist_ok=True)

    sessions = [Session(Path(s), Path(e), o, args.tz) for (s, e), o in zip(pairs, offsets)]
    W = pd.concat([s.windows(args.win, args.stride, args.skip) for s in sessions], ignore_index=True)
    model, feats = TRANSFER["train"](ROOT / "public_datasets" / "fnirs2mw_whole")
    W["public68"] = model.predict_proba(W[feats])[:, 1]
    gated = W.moving_s < MAX_MOVING_S
    multi = W.participant.nunique() >= 2

    decoders = {"public68 (BVI)": lambda D: D.public68,
                "person BVI": lambda D: person_lobo(D, HBT_FEATS),
                "person BVI+BFI+heart": lambda D: person_lobo(D, HBT_FEATS + EXTRA_FEATS)}
    if multi:
        decoders["team BVI"] = lambda D: team_lopo(D, HBT_FEATS)
        decoders["team BVI+BFI+heart"] = lambda D: team_lopo(D, HBT_FEATS + EXTRA_FEATS)

    lines = ["# Open-Motion n-back session report", "",
             f"{len(sessions)} session(s), {W.participant.nunique()} participant(s), "
             f"{len(W)} windows of {args.win:g} s in {W.groupby(['session', 'block']).ngroups} task blocks.", "",
             "## Quality and motion gate", "",
             "| Session | Clock | Too dark (<10 counts) | Light drift (median) | Sensor temp start → end | Prompts caught | Flags/min outside prompts | Windows dropped by gate |",
             "|---|---|---|---|---|---|---|---|"]
    for s in sessions:
        caught, n_cues, per_min = s.cue_check()
        dark = [c for c, v in s.light.items() if v < MIN_LIGHT]
        dropped = int((~gated[W.session == s.name]).sum())
        lines.append(f"| {s.name} | {s.tz} | {', '.join(dark) or 'none'} | {np.median(list(s.drift.values())):+.1f}% | "
                     f"{s.temp[0]:.1f} → {s.temp[1]:.1f} | {caught}/{n_cues} | {per_min:.1f} s | "
                     f"{dropped}/{int((W.session == s.name).sum())} |")
    lines += ["", "## 0-back vs 2-back", "",
              "Block accuracy: *absolute* = block mean score > 0.5; *relative* = top half of each session's blocks "
              "called 2-back. AUC = how well block scores rank 2-back above 0-back within a session (0.5 = chance).", "",
              "| Decoder | Gate | Blocks | Absolute | Relative | AUC | Prompted blocks: relative | Unprompted: relative |",
              "|---|---|---|---|---|---|---|---|"]
    results = []
    for name, fn in decoders.items():
        for gate in ("off", "on"):
            D = W[gated] if gate == "on" else W
            B = block_scores(D, fn(D))
            S = summarise(B)
            a = S.get("all blocks", {})
            pr, un = S.get("prompted blocks", {}), S.get("unprompted blocks", {})
            lines.append(f"| {name} | {gate} | {a.get('blocks', 0)} | {a.get('absolute', np.nan):.2f} | "
                         f"{a.get('relative', np.nan):.2f} | {a.get('AUC', np.nan):.2f} | "
                         f"{pr.get('relative', np.nan):.2f} | {un.get('relative', np.nan):.2f} |")
            results.append({"decoder": name, "gate": gate, **{f"{k}_{m}": v for k, d in S.items() for m, v in d.items()}})
    lines += ["", "Chance is 0.50 throughout. With 8 blocks per person, one block is 12.5 points.", ""]
    (args.out / "report.md").write_text("\n".join(lines))
    W.to_csv(args.out / "windows.csv", index=False)
    pd.DataFrame(results).to_csv(args.out / "decoders.csv", index=False)
    plot(sessions, W, args.out / "summary.png")
    print("\n".join(lines))
    print(f"\nWrote {args.out / 'report.md'}, windows.csv, decoders.csv, summary.png")


def plot(sessions, W, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    lvl_col = {0: "#2a78d6", 2: "#eb6834"}
    fig, axes = plt.subplots(2 * len(sessions), 1, figsize=(15, 4.6 * len(sessions)), constrained_layout=True,
                             gridspec_kw={"height_ratios": [2, 1] * len(sessions)})
    for k, s in enumerate(sessions):
        a1, a2 = axes[2 * k], axes[2 * k + 1]
        for b in s.blocks:
            for a in (a1, a2):
                a.axvspan(b["start"], b["end"], color=lvl_col[b["n"]], alpha=0.10, lw=0)
            a1.text(b["start"] + 1, 2.6, f"{b['n']}-back", fontsize=8, color="#52514e")
        a1.plot(s.t_slow, s.hbt, color="#2a78d6", lw=1.2, label="BVI (total haemoglobin stand-in)")
        a1.plot(s.t[::8], s.bfi_level[::8], color="#eb6834", lw=1.2, label="BFI level")
        for c, kind in s.cues:
            a1.axvline(c, color="#52514e", ls=":", lw=1)
        mv = s.gate_t[s.moving]
        a1.scatter(mv, np.full(len(mv), -2.6), s=4, color="#d03b3b", label="gate: movement")
        a1.set_ylim(-3, 3)
        a1.set_title(f"{s.name}: signals (z within session), blocks shaded, prompts dotted", loc="left", fontsize=10)
        a1.legend(frameon=False, fontsize=8, ncol=3, loc="lower right", bbox_to_anchor=(1, 1))
        for a in (a1, a2):
            a.set_xlim(s.region[0] - 15, s.region[1] + 15)
        w = W[W.session == s.name]
        a2.scatter(w.t_mid, w.public68,
                   c=[lvl_col[n] for n in w.n], s=36, edgecolor=np.where(w.moving_s >= MAX_MOVING_S, "#d03b3b", "#ffffff"),
                   linewidth=1.5)
        a2.axhline(0.5, color="#52514e", ls="--", lw=0.8)
        a2.set_ylim(0, 1)
        a2.set_ylabel("P(2-back)")
        a2.set_title("68-person model per window (red ring = gate would drop it)", loc="left", fontsize=10)
        for a in (a1, a2):
            a.spines[["top", "right"]].set_visible(False)
    axes[-1].set_xlabel("scan time (s)")
    fig.savefig(out, dpi=110)


if __name__ == "__main__":
    main()
