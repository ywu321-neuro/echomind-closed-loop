#!/usr/bin/env python3
"""Label an Open-Motion scan with the n-back phase/block/level from tufts_nback.html.

Every row of the scan gets four new columns:
    phase  instruction | beep | rest | task | tlx | practice | intro | sync | none
    block  1-16 (0 for practice, blank outside blocks)
    n      n-back level 0-3 (blank outside blocks)
    cue    nod | turn for CUE_WINDOW_S after a movement prompt (short protocol), else blank

Two scan formats are read:
    app export   <YYYYMMDD_HHMMSS>_<id>_export.csv, time column timestamp_s
    bfi_results  scan_<id>_<YYYYMMDD_HHMMSS>_bfi_results.csv, time column time_s
Each row is at scan start + time. The scan start comes from the file name, 1 s resolution.
The app's export names look like UTC (a scan named 19:53 was on disk at 13:04 Pacific), the older
bfi_results names like local time; --tz auto (default) picks whichever puts the task inside the
scan. Run the task on the same computer as the Open-Motion app. For sub-second alignment, find the
3 sync-tap spikes in the BFI trace, compare them with the "expected tap times" this script prints,
and pass the difference as --offset (positive if the spikes appear later than expected).

Usage:
    python3 label_scan.py SCAN.csv nback_S01_s1_short_events.csv [-o out.csv] [--offset 0.4] [--tz auto]
"""
import argparse
import bisect
import csv
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

CUE_WINDOW_S = 6.0  # prompt shows 4 s; the movement itself can run a little past it


def time_column(fieldnames):
    for c in ("timestamp_s", "time_s"):
        if c in fieldnames:
            return c
    sys.exit(f"No timestamp_s or time_s column in the scan (columns: {fieldnames[:6]}...)")


def scan_start_candidates(path, override=None):
    """{'utc': epoch, 'local': epoch} from the YYYYMMDD_HHMMSS in the file name."""
    stamp = override
    if not stamp:
        m = re.search(r"(?:^|_)(\d{8}_\d{6})_", Path(path).name)
        if not m:
            sys.exit("Could not find YYYYMMDD_HHMMSS in the scan filename; pass --scan-start.")
        stamp = m.group(1)
    naive = datetime.strptime(stamp, "%Y%m%d_%H%M%S")
    return {"utc": naive.replace(tzinfo=timezone.utc).timestamp(), "local": naive.timestamp()}


def load_events(events_path):
    rows = list(csv.DictReader(open(events_path, newline="")))
    open_phases, intervals = {}, []
    for r in rows:
        key = (r["phase"], r["block"], r["n"])
        t = float(r["epoch_ms"]) / 1000
        if r["event"] == "phase_start":
            open_phases[key] = t
        elif r["event"] == "phase_end" and key in open_phases:
            intervals.append((open_phases.pop(key), t, r["phase"], r["block"], r["n"]))
    intervals.sort()
    taps = [float(r["epoch_ms"]) / 1000 for r in rows if r["event"] == "sync_tap"]
    cues = sorted((float(r["epoch_ms"]) / 1000, r["detail"]) for r in rows if r["event"] == "movement_cue")
    return intervals, taps, cues


def scan_duration(scan_csv, tcol):
    last = 0.0
    with open(scan_csv, newline="") as f:
        for row in csv.DictReader(f):
            last = max(last, float(row[tcol]))
    return last


def pick_start(candidates, duration, intervals, tz, default):
    """Scan start epoch. 'auto': the candidate under which most task time falls inside the scan."""
    if tz != "auto":
        return candidates[tz], tz
    tasks = [(a, b) for a, b, phase, *_ in intervals if phase == "task"] or [(a, b) for a, b, *_ in intervals]
    def overlap(t0):
        return sum(max(0.0, min(b, t0 + duration) - max(a, t0)) for a, b in tasks)
    scores = {k: overlap(v) for k, v in candidates.items()}
    best = max(scores, key=scores.get)
    if scores[best] == 0:
        print(f"WARNING: the task does not overlap the scan in UTC or local time; using {default}. "
              "Check that both were recorded on the same computer, or pass --scan-start.")
        best = default
    return candidates[best], best


class Labeler:
    def __init__(self, intervals, cues):
        self.intervals, self.starts = intervals, [iv[0] for iv in intervals]
        self.cues, self.cue_t = cues, [c[0] for c in cues]

    def __call__(self, t):
        """(phase, block, n, cue) at epoch time t."""
        i = bisect.bisect_right(self.starts, t) - 1
        phase, block, n = ("none", "", "")
        if i >= 0 and t < self.intervals[i][1]:
            _, _, phase, block, n = self.intervals[i]
        j = bisect.bisect_right(self.cue_t, t) - 1
        cue = self.cues[j][1] if j >= 0 and t - self.cue_t[j] < CUE_WINDOW_S else ""
        return phase, block, n, cue


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("scan_csv", help="Open-Motion *_export.csv or *_bfi_results.csv")
    ap.add_argument("events_csv", help="*_events.csv downloaded from tufts_nback.html")
    ap.add_argument("-o", "--out", help="output CSV (default: <scan>_labeled.csv)")
    ap.add_argument("--offset", type=float, default=0.0, help="seconds added to scan time (from sync taps)")
    ap.add_argument("--scan-start", help="override scan start YYYYMMDD_HHMMSS (interpreted per --tz)")
    ap.add_argument("--tz", choices=("auto", "utc", "local"), default="auto",
                    help="time zone of the file-name stamp (default: auto)")
    args = ap.parse_args()

    with open(args.scan_csv, newline="") as f:
        tcol = time_column(csv.DictReader(f).fieldnames)
    intervals, taps, cues = load_events(args.events_csv)
    default = "utc" if tcol == "timestamp_s" else "local"
    t_scan0, tz = pick_start(scan_start_candidates(args.scan_csv, args.scan_start),
                             scan_duration(args.scan_csv, tcol), intervals, args.tz, default)
    print(f"Scan start from file name read as {tz}")
    if taps:
        print("Expected sync-tap times in scan time:", ", ".join(f"{t - t_scan0 - args.offset:.2f}" for t in taps))
    if cues:
        print(f"{len(cues)} movement prompts at scan time:",
              ", ".join(f"{t - t_scan0 - args.offset:.1f} ({k})" for t, k in cues))

    label = Labeler(intervals, cues)
    out = args.out or str(Path(args.scan_csv).with_name(Path(args.scan_csv).stem + "_labeled.csv"))
    counts = Counter()
    with open(args.scan_csv, newline="") as fin, open(out, "w", newline="") as fout:
        reader = csv.DictReader(fin)
        writer = csv.DictWriter(fout, fieldnames=reader.fieldnames + ["phase", "block", "n", "cue"])
        writer.writeheader()
        for row in reader:
            phase, block, n, cue = label(t_scan0 + float(row[tcol]) + args.offset)
            row.update(phase=phase, block=block, n=n, cue=cue)
            writer.writerow(row)
            counts[phase] += 1

    print(f"Wrote {out}")
    print("Rows per phase:", dict(counts))
    if counts["task"] == 0:
        print("WARNING: no scan rows fall inside a task block. Check that the scan and the task "
              "overlap in time and were recorded on the same computer.")


if __name__ == "__main__":
    main()
