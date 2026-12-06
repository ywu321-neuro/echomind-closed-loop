#!/usr/bin/env python3
"""Convert the team's other n-back app's events (P01_AMY_S02_events: type, task_time_s,
browser_epoch_ms, block_index, n_back, ...) into tufts_nback.html's events format, so label_scan.py
and the analysis scripts read it.

    python3 convert_events.py P01_AMY_S02_events.csv -o converted_events.csv --scan SCAN_export.csv --align 200.9995=11

Input: the app's CSV, or a .numbers file if the numbers-parser package is installed.
--align TASK=SCAN pins one moment: task_time_s TASK happened at SCAN seconds into the Open-Motion scan
(e.g. the first block_start seen in the signal). Times are then written so that label_scan.py with
--tz utc puts every event at the right scan time. Without --align the app's own browser clock is kept.

Phases written: instruction, beep (the app's countdown), task, tlx (ratings, with mental/effort/
frustration in detail), rest. Trials are not copied.
"""
import argparse
import csv
from pathlib import Path

from label_scan import scan_start_candidates

COLS = ["participant", "session", "epoch_ms", "iso_utc", "t_session_s", "phase", "event",
        "block", "n", "trial", "digit", "is_target", "response", "correct", "rt_ms", "detail"]
# app event -> (phase, phase_start / phase_end)
MAP = {"instruction_start": ("instruction", "phase_start"), "countdown_start": ("beep", "phase_start"),
       "block_start": ("task", "phase_start"), "block_end": ("task", "phase_end"),
       "ratings_start": ("tlx", "phase_start"), "ratings_submitted": ("tlx", "phase_end"),
       "rest_start": ("rest", "phase_start"), "rest_end": ("rest", "phase_end")}
# the app has no explicit end for instruction and countdown: they end when the next phase starts
IMPLICIT_END = {"instruction": "countdown_start", "beep": "block_start"}


def read_rows(path: Path):
    if path.suffix == ".numbers":
        from numbers_parser import Document  # pip install numbers-parser
        rows = Document(str(path)).sheets[0].tables[0].rows(values_only=True)
        return [dict(zip(rows[0], r)) for r in rows[1:]]
    return list(csv.DictReader(open(path, newline="")))


def num(v):
    return None if v in (None, "") else float(v)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("events")
    ap.add_argument("-o", "--out", required=True)
    ap.add_argument("--scan", help="the Open-Motion export, needed with --align")
    ap.add_argument("--align", help="TASK_S=SCAN_S, e.g. 200.9995=11")
    ap.add_argument("--participant", default="")
    args = ap.parse_args()

    rows = read_rows(Path(args.events))
    pid = args.participant or Path(args.events).stem.split("_events")[0]
    if args.align:
        task_s, scan_s = (float(x) for x in args.align.split("="))
        t0 = scan_start_candidates(args.scan)["utc"]
        epoch = lambda r: (t0 + scan_s + num(r["task_time_s"]) - task_s) * 1000
    else:
        epoch = lambda r: num(r["browser_epoch_ms"])

    out, open_phase = [], {}
    def emit(r, phase, event, detail=""):
        out.append({"participant": pid, "session": "", "epoch_ms": f"{epoch(r):.1f}",
                    "t_session_s": f"{num(r['task_time_s']):.3f}", "phase": phase, "event": event,
                    "block": int(num(r["block_index"])), "n": int(num(r["n_back"])), "detail": detail})
    for r in rows:
        kind = r["type"]
        for phase, closer in IMPLICIT_END.items():
            if kind == closer and open_phase.get(phase):
                emit(r, phase, "phase_end"); open_phase[phase] = False
        if kind not in MAP or num(r.get("block_index")) is None:
            continue
        phase, event = MAP[kind]
        detail = ""
        if kind == "ratings_submitted":
            detail = ";".join(f"{k}={r.get(k)}" for k in ("mental", "effort", "frustration", "headset_moved"))
        emit(r, phase, event, detail)
        open_phase[phase] = event == "phase_start"
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLS)
        w.writeheader()
        w.writerows(out)
    blocks = sorted({(o["block"], o["n"]) for o in out if o["phase"] == "task"})
    print(f"Wrote {args.out}: {len(out)} events, task blocks {blocks}")


if __name__ == "__main__":
    main()
