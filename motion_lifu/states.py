"""Body-state classifier: rest / small movement / big movement / headset adjustment.

    python -m motion_lifu.states                    # 4 states, extended features, report + model
    python -m motion_lifu.states --classes 3        # rest / small / big (headset counted as big)
    python -m motion_lifu.states --classes shake    # rest / motion / seizure-like shaking
    python -m motion_lifu.states --compare          # every grouping x base vs extended features
    python -m motion_lifu.states --plot         # also save label timelines to runs/

Five people ran the same motion protocol (Test Annotations.md). Events map to states:

  rest      still baseline, and the quiet stretches inside every block
  small     sneeze, head turn, nod, yawn, talking    (head / face movement)
  big       seizure-like shaking, body adjustment    (whole-body movement)
  headset   headset adjustment                       (sensor contact changes; "big" in 3 classes)

Switch times are found from the signal near each 20 s mark (labels.find_boundaries).
Evaluation is leave-one-person-out: train on four people, test on the fifth, five times.
Dan's three scans stay in the same fold, so the test person is never seen in training.

Same caveat as train.py: which windows count as moving comes partly from two of the
model's own features (labels.py), so rest vs moving is partly built in. Which *kind* of
movement it is comes only from the protocol.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import balanced_accuracy_score, confusion_matrix

from .data import BLOCK_S, EVENTS, SUBJECTS, load_any
from .features import extract_scan, feature_names
from .labels import find_boundaries, motion_score, refine_labels
from .train import make_model

EVENT_STATE = {
    "still": "rest", "sneeze": "small", "head_turn": "small", "nod": "small", "seizure": "big",
    "yawn": "small", "body_adjust": "big", "headset_adjust": "headset", "talking": "small",
}
# "shake": what the signal turned out to support. From the forehead, body and headset
# adjustments look like head movement; only the seizure-like shaking has its own signature.
GROUPINGS = {
    "4": ("rest", "small", "big", "headset"),
    "3": ("rest", "small", "big"),
    "shake": ("rest", "motion", "shaking"),
}
PKG = Path(__file__).resolve().parent
N_BASE = len(feature_names())

# How the 4-state model drives MotionLifuController, which expects P(allow / pause / hold / abort).
# "big" is mostly the seizure-like shaking (body adjustments come out as "small"), and the
# controller only aborts after P(abort) >= 0.5 for a full second.
STATE_ACTION = {"rest": "allow", "small": "pause", "headset": "hold", "big": "abort"}


class ActionAdapter:
    """Wraps a 4-state model (grouping "4") so it looks like the controller's action model."""

    def __init__(self, model, states):
        from .policy import Action
        actions = [a.value for a in Action]
        self.model = model
        self._cols = [actions.index(STATE_ACTION[states[c]]) for c in model.classes_]
        self.classes_ = np.arange(len(actions))

    def predict_proba(self, X):
        p = self.model.predict_proba(X)
        out = np.zeros((len(X), len(self.classes_)))
        for j, col in enumerate(self._cols):
            out[:, col] += p[:, j]
        return out


def state_map(grouping: str) -> tuple[tuple[str, ...], np.ndarray]:
    """State names and, for each entry of EVENTS, the index of its state."""
    states = GROUPINGS[grouping]
    if grouping == "shake":
        names = ["rest" if e == "still" else "shaking" if e == "seizure" else "motion" for e in EVENTS]
    else:
        names = [EVENT_STATE[e] if EVENT_STATE[e] in states else "big" for e in EVENTS]
    return states, np.array([states.index(n) for n in names])


def build_dataset() -> dict[str, dict]:
    """Extended features for every scan; the base set is the first N_BASE columns."""
    scans = {}
    for subject, paths in SUBJECTS.items():
        for i, path in enumerate(paths):
            name = subject if len(paths) == 1 else f"{subject}{i + 1}"
            scan = load_any(path, name)
            t, X, ready = extract_scan(scan, extended=True)
            bounds = find_boundaries(t, X)
            ev = refine_labels(t, X, ready, bounds)
            scans[name] = {"subject": subject, "t": t, "X": X, "event": ev, "bounds": bounds}
            counts = np.bincount(ev[ev >= 0], minlength=len(EVENTS))
            shifts = np.round(bounds[1:] - BLOCK_S * np.arange(1, len(EVENTS) + 1), 1)
            print(f"{name:7s} {len(t)} windows | " + ", ".join(f"{e}={c}" for e, c in zip(EVENTS, counts))
                  + f" | switch offsets vs 20 s marks (s): {shifts.tolist()}")
    return scans


def _xy(scans: dict, names: list[str], to_state: np.ndarray, n_feat: int):
    X = np.vstack([scans[n]["X"][scans[n]["event"] >= 0, :n_feat] for n in names])
    y = np.concatenate([to_state[scans[n]["event"][scans[n]["event"] >= 0]] for n in names])
    return X, y


def fit(scans: dict, names: list[str], grouping: str = "4", extended: bool = True):
    _, to_state = state_map(grouping)
    return make_model().fit(*_xy(scans, names, to_state, feature_count(extended)))


def feature_count(extended: bool) -> int:
    return len(feature_names(extended=True)) if extended else N_BASE


def predict_states(model, X: np.ndarray, n_classes: int) -> np.ndarray:
    proba = np.zeros((len(X), n_classes))
    proba[:, model.classes_] = model.predict_proba(X[:, :model.n_features_in_])
    return proba.argmax(1)


def evaluate(scans: dict, grouping: str = "4", extended: bool = True, verbose: bool = True) -> dict:
    states, to_state = state_map(grouping)
    n_classes = len(states)
    rest = states.index("rest")
    subjects = sorted({s["subject"] for s in scans.values()})
    yt, yp, per_person, events = [], [], {}, []
    for held_out in subjects:
        test = [n for n, s in scans.items() if s["subject"] == held_out]
        model = fit(scans, [n for n in scans if n not in test], grouping, extended)
        t_true, t_pred = [], []
        for n in test:
            s = scans[n]
            pred = predict_states(model, s["X"], n_classes)
            keep = s["event"] >= 0
            t_true.append(to_state[s["event"][keep]]); t_pred.append(pred[keep])
            # one verdict per event: the most common non-rest prediction during its burst
            for ev in range(1, len(EVENTS)):
                burst = keep & (s["event"] == ev)
                expected = states[to_state[ev]]
                if not burst.any():
                    events.append({"scan": n, "event": EVENTS[ev], "expected": expected,
                                   "predicted": "no burst labelled"})
                    continue
                moving = pred[burst][pred[burst] != rest]
                guess = int(np.bincount(moving, minlength=n_classes).argmax()) if len(moving) else rest
                events.append({"scan": n, "event": EVENTS[ev], "expected": expected, "predicted": states[guess]})
        a, b = np.concatenate(t_true), np.concatenate(t_pred)
        per_person[held_out] = round(balanced_accuracy_score(a, b), 3)
        yt.append(a); yp.append(b)
        if verbose:
            print(f"held out {held_out:7s} balanced accuracy {per_person[held_out]:.2f}")

    yt, yp = np.concatenate(yt), np.concatenate(yp)
    cm = confusion_matrix(yt, yp, labels=range(n_classes))
    scored = [e for e in events if e["predicted"] != "no burst labelled"]
    return {
        "classes": list(states),
        "features": "extended" if extended else "base",
        "chance_balanced_accuracy": round(1 / n_classes, 3),
        "balanced_accuracy_per_person": per_person,
        "balanced_accuracy_mean": round(float(np.mean(list(per_person.values()))), 3),
        "recall_per_state": {s: round(float(cm[i, i] / cm[i].sum()), 3) for i, s in enumerate(states)},
        "confusion (rows=true, cols=pred)": cm.tolist(),
        "events_right_state": f"{sum(e['predicted'] == e['expected'] for e in scored)}/{len(scored)}",
        "events_missing_burst": sum(e["predicted"] == "no burst labelled" for e in events),
        "per_event": events,
    }


def compare(scans: dict) -> dict:
    """Every grouping x base vs extended features, same labels and folds."""
    out = {}
    for grouping in GROUPINGS:
        for extended in (False, True):
            r = evaluate(scans, grouping, extended, verbose=False)
            key = f"{'/'.join(r['classes'])}, {r['features']} features"
            out[key] = r
            print(f"{key:42s} mean {r['balanced_accuracy_mean']:.2f} (chance {r['chance_balanced_accuracy']:.2f})"
                  f" | per person {list(r['balanced_accuracy_per_person'].values())}"
                  f" | recall {r['recall_per_state']} | events {r['events_right_state']}")
    return out


def plot_results(results: dict, out: Path) -> None:
    """Accuracy per grouping (dots = held-out people) and confusion matrices, extended features."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(16, 4.8), constrained_layout=True)
    gs = fig.add_gridspec(1, 1 + len(GROUPINGS), width_ratios=[1.6] + [1] * len(GROUPINGS))
    ax = fig.add_subplot(gs[0])
    feat_color = {"base": "#2a78d6", "extended": "#eb6834"}
    labels = []
    for g, grouping in enumerate(GROUPINGS):
        for k, feats in enumerate(("base", "extended")):
            r = next(v for v in results.values() if v["classes"] == list(GROUPINGS[grouping]) and v["features"] == feats)
            x = g + (k - 0.5) * 0.36
            ax.bar(x, r["balanced_accuracy_mean"], width=0.32, color=feat_color[feats],
                   label=f"{feats} features" if g == 0 else None)
            pp = list(r["balanced_accuracy_per_person"].values())
            ax.scatter(np.full(len(pp), x), pp, s=22, color="#0b0b0b", zorder=3)
            ax.text(x, 0.03, f"{r['balanced_accuracy_mean']:.2f}",
                    ha="center", va="bottom", fontsize=10, color="#ffffff")
        chance = 1 / len(GROUPINGS[grouping])
        ax.hlines(chance, g - 0.4, g + 0.4, color="#52514e", ls="--", lw=1)
        labels.append(" / ".join(GROUPINGS[grouping]))
    ax.set_xticks(range(len(GROUPINGS)), labels, fontsize=9)
    ax.set_ylim(0, 1)
    ax.set_ylabel("balanced accuracy, held-out person")
    ax.set_title("Leave-one-person-out (dots = each held-out person, dashes = chance)", loc="left", fontsize=10)
    ax.legend(frameon=False, loc="upper right", fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)

    for g, grouping in enumerate(GROUPINGS):
        r = next(v for v in results.values() if v["classes"] == list(GROUPINGS[grouping]) and v["features"] == "extended")
        cm = np.array(r["confusion (rows=true, cols=pred)"], float)
        cm = cm / cm.sum(1, keepdims=True)
        a = fig.add_subplot(gs[g + 1])
        a.imshow(cm, cmap="Blues", vmin=0, vmax=1)
        for i in range(len(cm)):
            for j in range(len(cm)):
                a.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center", fontsize=9,
                       color="#ffffff" if cm[i, j] > 0.55 else "#0b0b0b")
        st = GROUPINGS[grouping]
        a.set_xticks(range(len(st)), st, fontsize=8, rotation=30)
        a.set_yticks(range(len(st)), st, fontsize=8)
        a.set_xlabel("predicted", fontsize=9)
        a.set_title(f"{' / '.join(st)}\n(rows = true, share of windows)", loc="left", fontsize=9)
    fig.savefig(out, dpi=120)
    print(f"results figure saved to {out}")


def plot_labels(scans: dict, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    _, to_state = state_map("4")
    colors = {-1: "#ffffff", 0: "#c9c8c2", 1: "#2a78d6", 2: "#eb6834", 3: "#1baf7a"}
    fig, axes = plt.subplots(len(scans), 1, figsize=(15, 1.9 * len(scans)), sharex=True,
                             constrained_layout=True)
    for ax, (name, s) in zip(axes, scans.items()):
        state = np.where(s["event"] >= 0, to_state[np.maximum(s["event"], 0)], -1)
        k = 8
        score = np.convolve(motion_score(s["X"]), np.ones(k) / k, mode="same")
        top = max(3.0, np.percentile(score, 99))
        for i in range(len(s["t"]) - 1):
            ax.axvspan(s["t"][i], s["t"][i + 1], ymin=0, ymax=0.12, color=colors[state[i]], lw=0)
        ax.plot(s["t"], np.clip(score, None, top), color="#0b0b0b", lw=1)
        ax.axhline(1, color="#52514e", lw=0.6, ls="--")
        for i, b in enumerate(s["bounds"]):
            ax.axvline(BLOCK_S * i, color="#52514e", lw=0.8, ls=":")
            ax.axvline(b, color="#e34948", lw=1.5)
            if i < len(EVENTS):
                ax.text(b + 0.5, top * 0.92, EVENTS[i].replace("_", " "), fontsize=8, color="#52514e")
        ax.set_ylim(-top * 0.15, top)
        ax.set_title(f"{name}: motion score (black), detected switch (red), 20 s mark (dotted); "
                     "strip = label (grey rest, blue small, orange big, green headset, white unused)",
                     loc="left", fontsize=9)
        ax.spines[["top", "right"]].set_visible(False)
    axes[-1].set_xlabel("time (s)")
    fig.savefig(out, dpi=100)
    print(f"label timelines saved to {out}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--classes", choices=list(GROUPINGS), default="4")
    ap.add_argument("--base-features", action="store_true", help="leave out the extended features")
    ap.add_argument("--compare", action="store_true", help="evaluate all four feature/class combinations")
    ap.add_argument("--plot", action="store_true", help="save label timelines to runs/state_labels.png")
    ap.add_argument("--labels-only", action="store_true", help="stop after building labels")
    ap.add_argument("--out", type=Path, default=PKG / "models")
    args = ap.parse_args()

    scans = build_dataset()
    if args.plot:
        (PKG / "runs").mkdir(exist_ok=True)
        plot_labels(scans, PKG / "runs" / "state_labels.png")
    if args.labels_only:
        return
    args.out.mkdir(parents=True, exist_ok=True)
    if args.compare:
        results = compare(scans)
        (args.out / "states_comparison.json").write_text(json.dumps(results, indent=2))
        (PKG / "runs").mkdir(exist_ok=True)
        plot_results(results, PKG / "runs" / "states_results.png")
        return

    extended = not args.base_features
    report = evaluate(scans, args.classes, extended)
    tag = args.classes if args.classes == "shake" else f"{args.classes}class"
    joblib.dump({"model": fit(scans, list(scans), args.classes, extended),
                 "feature_names": feature_names(extended=extended), "states": report["classes"]},
                args.out / f"state_classifier_{tag}.joblib")
    (args.out / f"states_report_{tag}.json").write_text(json.dumps(report, indent=2))

    print("\nLeave-one-person-out results")
    for k, v in report.items():
        if k != "per_event":
            print(f"  {k}: {v}")
    print("\n  scan     event           expected  predicted")
    for e in report["per_event"]:
        print(f"  {e['scan']:<8} {e['event']:<15} {e['expected']:<9} {e['predicted']}")


if __name__ == "__main__":
    main()
