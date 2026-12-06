"""Does a personal calibration recording help? Dan did the motion protocol three times.

    .venv/bin/python -m motion_lifu.personalize

For each of Dan's scans used as his calibration, test on his other two with three models:
the other people only (what a new user gets before calibrating), the other people plus the calibration
scan (the personalised model), and the calibration scan alone.
Writes motion_lifu/models/personalize_report.json.
"""
import contextlib
import io
import json
import logging

import numpy as np
from sklearn.metrics import balanced_accuracy_score, recall_score

from .states import PKG, build_dataset, fit, state_map

PERSON, REPEATS = "dan", ("dan1", "dan2", "dan3")


def score(model, scan, to_state, big):
    k = scan["event"] >= 0
    y = to_state[scan["event"][k]]
    p = np.zeros((k.sum(), 4))
    p[:, model.classes_] = model.predict_proba(scan["X"][k])
    pred = p.argmax(1)
    return {"4-state balanced accuracy": balanced_accuracy_score(y, pred),
            "rest vs moving balanced accuracy": balanced_accuracy_score(y > 0, pred > 0),
            "big-movement recall": recall_score(y == big, pred == big)}


def main():
    logging.disable(logging.WARNING)
    with contextlib.redirect_stdout(io.StringIO()):
        scans = build_dataset()
    states, to_state = state_map("4")
    others = [n for n, s in scans.items() if s["subject"] != PERSON]
    rows = {"others only": [], "others + own calibration": [], "own calibration only": []}
    for calib in REPEATS:
        for label, names in (("others only", others), ("others + own calibration", others + [calib]),
                             ("own calibration only", [calib])):
            model = fit(scans, names, "4", True)
            rows[label] += [score(model, scans[t], to_state, states.index("big")) for t in REPEATS if t != calib]
    report = {}
    for label, r in rows.items():
        report[label] = {k: round(float(np.mean([x[k] for x in r])), 3) for k in r[0]}
        report[label]["pairs"] = len(r)
        print(f"{label:26s} " + " | ".join(f"{k} {v}" for k, v in report[label].items()))
    (PKG / "models" / "personalize_report.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
