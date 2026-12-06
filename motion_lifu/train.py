"""Train and evaluate the motion classifier that drives the LIFU gate.

    python -m motion_lifu.train [--data-dir owDANMOVEMENT022526] [--out motion_lifu/models]

The model predicts the *action* the ultrasound should take (allow / pause / hold /
abort, see policy.py) rather than the exact event name. With three scans there are
only two training examples of each event per fold, which is too few to tell a nod from
a yawn reliably (we tried: ~0.4 balanced accuracy over 9 classes), but enough to learn
the four action groups.

Evaluation is leave-one-scan-out: train on two scans, test on the third, three times.
Three scans of one subject is a feasibility signal, not a validation.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, confusion_matrix
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .data import DEFAULT_DATA_DIR, EVENTS, block_event, find_scans, load_scan
from .features import extract_scan, feature_names
from .labels import refine_labels
from .policy import EVENT_ACTION, HOP_S, P_SEIZURE_ABORT, SEIZURE_ABORT_S, Action

ACTIONS = list(Action)
EVENT_TO_ACTION = np.array([ACTIONS.index(EVENT_ACTION[e]) for e in EVENTS])
ALLOW, ABORT = ACTIONS.index(Action.ALLOW), ACTIONS.index(Action.ABORT)
SEIZURE = EVENTS.index("seizure")


def make_model() -> VotingClassifier:
    """Average of a boosted tree model and a linear model; better than either alone here."""
    return VotingClassifier(voting="soft", estimators=[
        ("hgb", HistGradientBoostingClassifier(
            max_iter=300, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=10,
            l2_regularization=1.0, class_weight="balanced", random_state=0)),
        ("logreg", make_pipeline(StandardScaler(), LogisticRegression(
            C=0.1, class_weight="balanced", max_iter=3000))),
    ])


def predict_actions(model, X: np.ndarray) -> np.ndarray:
    """P(action) for all four actions, even ones absent from a training fold."""
    proba = np.zeros((len(X), len(ACTIONS)))
    proba[:, model.classes_] = model.predict_proba(X)
    return proba


def abort_fired(p_abort: np.ndarray) -> np.ndarray:
    """Same rule as the live gate: P(abort) >= threshold, sustained."""
    need = int(round(SEIZURE_ABORT_S / HOP_S))
    run, fired = 0, np.zeros(len(p_abort), bool)
    for i, p in enumerate(p_abort):
        run = run + 1 if p >= P_SEIZURE_ABORT else 0
        fired[i] = run >= need
    return fired


def build_dataset(data_dir: Path) -> dict[str, dict[str, np.ndarray]]:
    scans = {}
    for path in find_scans(data_dir):
        scan = load_scan(path)
        t, X, ready = extract_scan(scan)
        y = refine_labels(t, X, ready)
        scans[scan.name] = {"t": t, "X": X, "event": y,
                            "action": np.where(y >= 0, EVENT_TO_ACTION[np.maximum(y, 0)], -1)}
        counts = np.bincount(y[y >= 0], minlength=len(EVENTS))
        print(f"{scan.name}: {len(t)} windows, labelled: "
              + ", ".join(f"{e}={c}" for e, c in zip(EVENTS, counts)))
    return scans


def fit(scans: dict, names: list[str]):
    X = np.vstack([scans[n]["X"][scans[n]["action"] >= 0] for n in names])
    y = np.concatenate([scans[n]["action"][scans[n]["action"] >= 0] for n in names])
    return make_model().fit(X, y)


def evaluate(scans: dict) -> dict:
    names = sorted(scans)
    yt, yp, events = [], [], []
    for held_out in names:
        model = fit(scans, [n for n in names if n != held_out])
        s = scans[held_out]
        proba = predict_actions(model, s["X"])
        pred = proba.argmax(1)
        keep = s["action"] >= 0
        yt.append(s["action"][keep])
        yp.append(pred[keep])

        fired = abort_fired(proba[:, ABORT])
        block = block_event(s["t"])
        for ev in range(1, len(EVENTS)):
            burst = keep & (s["event"] == ev)
            moving = pred[burst][pred[burst] != ALLOW]
            guess = int(np.bincount(moving, minlength=len(ACTIONS)).argmax()) if len(moving) else ALLOW
            in_block = fired & (block == ev)
            events.append({
                "scan": held_out, "event": EVENTS[ev],
                "expected": ACTIONS[EVENT_TO_ACTION[ev]].value, "predicted": ACTIONS[guess].value,
                "sonication_stopped": bool(len(moving)),
                "aborted": bool(in_block.any()),
                "abort_after_s": round(float(s["t"][in_block][0] - ev * 20), 2) if in_block.any() else None,
            })
        print(f"held out {held_out}: action balanced accuracy "
              f"{balanced_accuracy_score(s['action'][keep], pred[keep]):.2f}")

    yt, yp = np.concatenate(yt), np.concatenate(yp)
    moving = yt != ALLOW
    seiz = [e for e in events if e["event"] == "seizure"]
    other = [e for e in events if e["event"] != "seizure"]
    return {
        "windows": {
            "balanced_accuracy": round(balanced_accuracy_score(yt, yp), 3),
            "confusion (rows=true, cols=pred; allow,pause,hold,abort)":
                confusion_matrix(yt, yp, labels=range(len(ACTIONS))).tolist(),
            "motion_windows_allowed": round(float((yp[moving] == ALLOW).mean()), 3),
            "still_windows_blocked": round(float((yp[~moving] != ALLOW).mean()), 3),
        },
        "events": {
            "sonication_stopped": f"{sum(e['sonication_stopped'] for e in events)}/{len(events)}",
            "right_action": f"{sum(e['predicted'] == e['expected'] for e in events)}/{len(events)}",
            "seizures_aborted": f"{sum(e['aborted'] for e in seiz)}/{len(seiz)}",
            "false_aborts": f"{sum(e['aborted'] for e in other)}/{len(other)}",
        },
        "per_event": events,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "models")
    args = ap.parse_args()

    scans = build_dataset(args.data_dir)
    report = evaluate(scans)
    model = fit(scans, sorted(scans))

    args.out.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "feature_names": feature_names(), "actions": [a.value for a in ACTIONS]},
                args.out / "motion_classifier.joblib")
    (args.out / "loso_report.json").write_text(json.dumps(report, indent=2))

    print("\nLeave-one-scan-out results")
    for section in ("windows", "events"):
        for k, v in report[section].items():
            print(f"  {k}: {v}")
    print("\n  scan  event           expected  predicted  stopped  aborted (s after onset)")
    for e in report["per_event"]:
        print(f"  {e['scan']:<5} {e['event']:<15} {e['expected']:<9} {e['predicted']:<10} "
              f"{str(e['sonication_stopped']):<8} {e['abort_after_s'] if e['aborted'] else '-'}")
    print(f"\nModel saved to {args.out / 'motion_classifier.joblib'}")


if __name__ == "__main__":
    main()
