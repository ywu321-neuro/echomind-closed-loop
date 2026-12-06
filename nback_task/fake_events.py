#!/usr/bin/env python3
"""Write a FAKE short-protocol events CSV over an existing Open-Motion export, to dry-run
label_scan.py and analyze_session.py before real n-back data exists. The labels mean nothing.

    python3 fake_events.py SCAN_export.csv -o fake_events.csv [--participant TEST]

Blocks are shortened to fit a ~3 min scan: 8 blocks in the short order (0 2 2 0 2 0 0 2), each
5 s rest + 15 s task, starting 20 s in; prompts at 4 s and 10 s into blocks 2, 4, 5, 7.
Times come from the file name read as UTC, as the app's exports appear to use.
"""
import argparse
import csv

from label_scan import scan_start_candidates

ORDER = [0, 2, 2, 0, 2, 0, 0, 2]
CUE_BLOCKS = {2: ("nod", "turn"), 4: ("turn", "nod"), 5: ("nod", "turn"), 7: ("turn", "nod")}
COLS = ["participant", "session", "epoch_ms", "iso_utc", "t_session_s", "phase", "event",
        "block", "n", "trial", "digit", "is_target", "response", "correct", "rt_ms", "detail"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("scan_csv")
    ap.add_argument("-o", "--out", required=True)
    ap.add_argument("--participant", default="TEST")
    ap.add_argument("--start-s", type=float, default=20.0)
    ap.add_argument("--rest-s", type=float, default=5.0)
    ap.add_argument("--task-s", type=float, default=15.0)
    args = ap.parse_args()

    t0 = scan_start_candidates(args.scan_csv)["utc"]
    rows = []
    def ev(t, phase, event, **kw):
        rows.append({"participant": args.participant, "session": "fake", "epoch_ms": f"{(t0 + t) * 1000:.1f}",
                     "t_session_s": f"{t:.3f}", "phase": phase, "event": event, **kw})
    ev(0, "setup", "app_start", detail="FAKE events for a pipeline dry run; protocol=short")
    for i, tap in enumerate((5.0, 9.0, 13.0), 1):
        ev(tap, "sync", "sync_tap", trial=i)
    t = args.start_s
    for b, n in enumerate(ORDER, 1):
        ev(t, "rest", "phase_start", block=b, n=n); t += args.rest_s; ev(t, "rest", "phase_end", block=b, n=n)
        ev(t, "task", "phase_start", block=b, n=n)
        for k, off in zip(CUE_BLOCKS.get(b, ()), (4.0, 10.0)):
            ev(t + off, "task", "movement_cue", block=b, n=n, detail=k)
        t += args.task_s; ev(t, "task", "phase_end", block=b, n=n)
    rows.sort(key=lambda r: float(r["epoch_ms"]))
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLS)
        w.writeheader()
        w.writerows(rows)
    print(f"Wrote {args.out}: {len(ORDER)} fake blocks, ends {t:.0f} s into the scan")


if __name__ == "__main__":
    main()
