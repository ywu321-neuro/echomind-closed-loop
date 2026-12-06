"""Can the 0-back vs 2-back decoder (fnirs2mw.py, 0.64) do better? Same 68 people, same
Open-Motion-like signal (total haemoglobin at 2 forehead spots), leave-one-person-out throughout.

    .venv/bin/python -I workload/fnirs2mw_variants.py public_datasets/fnirs2mw_whole

Variants:
  baseline        30 s windows from block start, logistic regression (= fnirs2mw.py)
  skip 10 s       only windows starting >= 10 s into a block (blood responds with a delay)
  whole block     one feature row per 80 s block (from 10 s in)
  boosted trees   whole-block features, gradient-boosted trees instead of logistic regression
  relative        whole-block model scores, then within each person the 4 highest-scoring of
                  their 8 blocks are called 2-back. Needs no labels from that person, only a
                  session that contains both easy and hard stretches (the closed-loop question:
                  "is load higher now than earlier in this session?")
"""
import runpy
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

lib = runpy.run_path(str(Path(__file__).resolve().parent / "fnirs2mw.py"), run_name="lib")
FS = lib["FS"]
NAMES = ("mean", "sd", "slope", "range", "dabs")


def logreg():
    return make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000, class_weight="balanced"))


def windows(data_dir: Path, skip_s: float) -> pd.DataFrame:
    n, step = int(lib["WIN_S"] * FS), int(lib["STRIDE_S"] * FS)
    rows = []
    for f, sig, lab, starts, ends in _sessions(data_dir):
        for b, (a, e) in enumerate(zip(starts, ends)):
            if lab[a] not in (0, 2):
                continue
            for s in range(a + int(skip_s * FS), e - n + 1, step):
                rows.append(_row(f.stem, b, lab[a], {k: v[s:s + n] for k, v in sig.items()}))
    return pd.DataFrame(rows)


def blocks(data_dir: Path, skip_s: float = 10.0) -> pd.DataFrame:
    rows = []
    for f, sig, lab, starts, ends in _sessions(data_dir):
        for b, (a, e) in enumerate(zip(starts, ends)):
            if lab[a] in (0, 2):
                rows.append(_row(f.stem, b, lab[a], {k: v[a + int(skip_s * FS):e] for k, v in sig.items()}))
    return pd.DataFrame(rows)


def _sessions(data_dir: Path):
    for f in sorted(data_dir.glob("sub_*.csv"), key=lambda p: int(p.stem.split("_")[1])):
        d = pd.read_csv(f)
        sig = {k: d[list(c)].sum(axis=1).to_numpy() for k, c in lib["SIGNALS"]["openmotion"].items()}
        sig = {k: (v - v.mean()) / v.std() for k, v in sig.items()}
        lab = d["label"].to_numpy()
        starts = np.r_[0, np.flatnonzero(np.diff(lab) != 0) + 1]
        yield f, sig, lab, starts, np.r_[starts[1:], len(lab)]


def _row(subject, block, level, segs) -> dict:
    r = {"subject": subject, "block": block, "y": int(level == 2)}
    for k, x in segs.items():
        r.update({f"{k}_{nm}": val for nm, val in zip(NAMES, lib["window_features"](x))})
    return r


def loso_scores(D: pd.DataFrame, make) -> pd.Series:
    """Out-of-person P(2-back) for every row."""
    feats = [c for c in D.columns if c not in ("subject", "block", "y")]
    p = pd.Series(np.nan, index=D.index)
    for s in D.subject.unique():
        tr, te = D[D.subject != s], D[D.subject == s]
        p[te.index] = make().fit(tr[feats], tr.y).predict_proba(te[feats])[:, 1]
    return p


def report(name: str, D: pd.DataFrame, p: pd.Series, relative: bool = False) -> None:
    acc, auc = [], []
    for s, g in D.groupby("subject"):
        pr = p[g.index]
        if relative:  # top half of this person's blocks = 2-back
            pred = (pr.rank(method="first") > len(pr) / 2).astype(int)
        else:
            pred = (pr > 0.5).astype(int)
        acc.append(balanced_accuracy_score(g.y, pred))
        auc.append(roc_auc_score(g.y, pr))
    acc, auc = np.array(acc), np.array(auc)
    print(f"  {name:34s} accuracy {acc.mean():.3f} (above chance {int((acc > 0.5).sum())}/68)"
          f" | within-person ranking (AUC) {auc.mean():.3f}")


def main() -> None:
    data_dir = Path(sys.argv[1])
    print("0-back vs 2-back, leave-one-person-out, chance 0.50")
    for skip in (0.0, 10.0):
        W = windows(data_dir, skip)
        report("baseline" if skip == 0 else "skip first 10 s of each block", W, loso_scores(W, logreg))
    B = blocks(data_dir)
    pb = loso_scores(B, logreg)
    report("whole block", B, pb)
    hgb = lambda: HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=7,
                                                 min_samples_leaf=20, l2_regularization=1.0, random_state=0)
    report("whole block, boosted trees", B, loso_scores(B, hgb))
    report("whole block, relative within person", B, pb, relative=True)


if __name__ == "__main__":
    main()
