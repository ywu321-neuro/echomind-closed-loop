"""Mental-workload decoding on the Tufts fNIRS2MW dataset (68 people, forehead fNIRS, n-back),
restricted to what Open-Motion can also measure.

    .venv/bin/python -I workload/fnirs2mw.py public_datasets/fnirs2mw_whole

Data: band_pass_filtered/whole_data, one CSV per person, 5.2 Hz, 16 n-back blocks of ~80 s in
the order 0123 1230 2301 3012 (same for everyone, balanced across the session). Filtered below
~0.3 Hz by Tufts, so there is no heartbeat in it, only slow blood changes.

Signal sets:
  openmotion  total haemoglobin (oxy + deoxy, intensity-based) at the two forehead locations.
              Open-Motion's laser is 785 nm, close to where oxy and deoxy absorb equally, so its
              BVI tracks total haemoglobin; it cannot separate oxy from deoxy.
  full        all 8 fNIRS signals (oxy/deoxy x intensity/phase x 2 locations): upper bound.

Each signal is z-scored per person over the whole session (needs no labels, so it is allowed for
a new person too). Features per 30 s window (stride 10 s, inside one block): mean, sd, slope,
range, mean |change|. Evaluation: leave-one-person-out, balanced accuracy per held-out person,
also by majority vote over each block's windows.
Data: Huang et al., NeurIPS 2021 Datasets & Benchmarks, CC-BY-4.0.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FS = 5.2
WIN_S, STRIDE_S = 30.0, 10.0
SIGNALS = {
    "openmotion": {"HbT_AB": ("AB_I_O", "AB_I_DO"), "HbT_CD": ("CD_I_O", "CD_I_DO")},
    "full": {c: (c,) for c in ["AB_I_O", "AB_PHI_O", "AB_I_DO", "AB_PHI_DO",
                               "CD_I_O", "CD_PHI_O", "CD_I_DO", "CD_PHI_DO"]},
}
TASKS = {
    "0 vs 2-back": {0: 0, 2: 1},
    "low (0,1) vs high (2,3)": {0: 0, 1: 0, 2: 1, 3: 1},
    "4 levels": {0: 0, 1: 1, 2: 2, 3: 3},
}


def window_features(x: np.ndarray) -> list[float]:
    t = np.arange(len(x)) / FS
    return [x.mean(), x.std(), np.polyfit(t, x, 1)[0], x.max() - x.min(), np.abs(np.diff(x)).mean()]


def build(data_dir: Path, signal_set: str) -> pd.DataFrame:
    rows = []
    n, step = int(WIN_S * FS), int(STRIDE_S * FS)
    for f in sorted(data_dir.glob("sub_*.csv"), key=lambda p: int(p.stem.split("_")[1])):
        d = pd.read_csv(f)
        sig = {k: d[list(cols)].sum(axis=1).to_numpy() for k, cols in SIGNALS[signal_set].items()}
        sig = {k: (v - v.mean()) / v.std() for k, v in sig.items()}
        lab = d["label"].to_numpy()
        starts = np.r_[0, np.flatnonzero(np.diff(lab) != 0) + 1]
        ends = np.r_[starts[1:], len(lab)]
        for b, (a, e) in enumerate(zip(starts, ends)):
            for s in range(a, e - n + 1, step):
                r = {"subject": f.stem, "block": b, "level": int(lab[a])}
                for k, v in sig.items():
                    for name, val in zip(("mean", "sd", "slope", "range", "dabs"), window_features(v[s:s + n])):
                        r[f"{k}_{name}"] = val
                rows.append(r)
    return pd.DataFrame(rows)


CALIB_BLOCKS = 4  # --calibrate: the new person's first 4 blocks (0,1,2,3-back once, ~5.5 min)


def loso(W: pd.DataFrame, mapping: dict, calibrate: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """calibrate: also train on the held-out person's first CALIB_BLOCKS blocks, test on the rest."""
    W = W[W.level.isin(mapping)].copy()
    W["y"] = W.level.map(mapping)
    feats = [c for c in W.columns if c not in ("subject", "block", "level", "y")]
    win_acc, blk_acc = [], []
    for s in W.subject.unique():
        tr, te = W[W.subject != s], W[W.subject == s]
        if calibrate:
            tr = pd.concat([tr] + [te[te.block < CALIB_BLOCKS]] * 10)  # weight the person's own data
            te = te[te.block >= CALIB_BLOCKS]
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000, class_weight="balanced"))
        clf.fit(tr[feats], tr.y)
        pred = clf.predict(te[feats])
        win_acc.append(balanced_accuracy_score(te.y, pred))
        votes = pd.DataFrame({"block": te.block, "y": te.y, "p": pred}).groupby("block")
        blk = votes.agg(y=("y", "first"), p=("p", lambda v: np.bincount(v).argmax()))
        blk_acc.append(balanced_accuracy_score(blk.y, blk.p))
    return np.array(win_acc), np.array(blk_acc)


def main() -> None:
    data_dir = Path(sys.argv[1])
    results, per_person = [], []
    for signal_set in SIGNALS:
        W = build(data_dir, signal_set)
        for calibrate in (False, True):
            for task, mapping in TASKS.items():
                win, blk = loso(W, mapping, calibrate)
                chance = 1 / len(set(mapping.values()))
                mode = "with 5-min calibration" if calibrate else "no calibration"
                results.append({"signals": signal_set, "mode": mode, "task": task, "chance": chance,
                                "window acc": win.mean(), "window sd": win.std(), "block acc": blk.mean(),
                                "people above chance (window)": f"{(win > chance).sum()}/{len(win)}"})
                per_person += [{"signals": signal_set, "mode": mode, "task": task, "person": i, "acc": a}
                               for i, a in enumerate(win)]
                print(f"{signal_set:10s} {mode:22s} {task:24s} chance {chance:.2f} | window {win.mean():.3f} ± {win.std():.3f}"
                      f" | block vote {blk.mean():.3f} | above chance {(win > chance).sum()}/{len(win)}")
    out = Path(__file__).resolve().parent / "results"
    out.mkdir(exist_ok=True)
    pd.DataFrame(results).to_csv(out / "fnirs2mw_loso.csv", index=False)
    pd.DataFrame(per_person).to_csv(out / "fnirs2mw_per_person.csv", index=False)


if __name__ == "__main__":
    main()
