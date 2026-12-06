"""Replay a recorded scan through the closed loop, as if it were streaming live.

    # dry run on S3 with a model that never saw S3, write a log and a plot
    python -m motion_lifu.closed_loop --scan S3 --holdout --plot

    # drive SlicerOpenLIFU (needs the modified OpenLIFUSonicationControl listener)
    python -m motion_lifu.closed_loop --scan S3 --backend slicer --speed 1

--speed 1 replays in real time (use this with real hardware), 0 replays as fast as possible.
"""

from __future__ import annotations

import argparse
import csv
import logging
import time
from pathlib import Path

import joblib

from .controller import MotionLifuController
from .data import BLOCK_S, DEFAULT_DATA_DIR, EVENTS, find_scans, load_scan
from .lifu import DryRunLifu, SlicerLifu

HERE = Path(__file__).resolve().parent


def resolve_scan(arg: str, data_dir: Path) -> Path:
    p = Path(arg)
    if p.exists():
        return p
    matches = [s for s in find_scans(data_dir) if f"{arg}_" in s.name]
    if len(matches) != 1:
        raise SystemExit(f"Can't find a single scan matching {arg!r} in {data_dir}")
    return matches[0]


def holdout_model(scan_name: str, data_dir: Path):
    """Train on every scan except the one being replayed, so the replay is honest."""
    from .train import build_dataset, fit
    scans = build_dataset(data_dir)
    return fit(scans, [n for n in scans if n != scan_name])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scan", required=True, help="path to a *_bfi_results.csv, or a short name like S3")
    ap.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    ap.add_argument("--model", type=Path, default=HERE / "models" / "motion_classifier.joblib")
    ap.add_argument("--holdout", action="store_true", help="retrain without this scan first")
    ap.add_argument("--backend", choices=("dryrun", "slicer"), default="dryrun")
    ap.add_argument("--slicer-port", type=int, default=18946)
    ap.add_argument("--speed", type=float, default=0.0, help="1 = real time, 0 = as fast as possible")
    ap.add_argument("--burst-s", type=float, default=10.0, help="length of one sonication burst")
    ap.add_argument("--log", type=Path, help="decision log CSV (default: motion_lifu/runs/<scan>.csv)")
    ap.add_argument("--plot", action="store_true", help="also save a PNG of the run")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    path = resolve_scan(args.scan, args.data_dir)
    scan = load_scan(path)
    model = holdout_model(scan.name, args.data_dir) if args.holdout else joblib.load(args.model)["model"]
    lifu = SlicerLifu(port=args.slicer_port) if args.backend == "slicer" else DryRunLifu()
    ctrl = MotionLifuController(model, lifu, burst_s=args.burst_s)

    out = args.log or HERE / "runs" / f"{scan.name}{'_holdout' if args.holdout else ''}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    decisions = []
    wall0 = time.monotonic()
    try:
        for i in range(len(scan.t)):
            if args.speed > 0:
                lag = scan.t[i] / args.speed - (time.monotonic() - wall0)
                if lag > 0:
                    time.sleep(lag)
            d = ctrl.push_frame(scan.t[i], scan.bfi[i], scan.bvi[i])
            if d is not None:
                decisions.append(d)
    finally:
        ctrl.close()

    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t", "annotated_block", *[f"p_{k}" for k in decisions[0].proba], "predicted",
                    "lifu_on", "blocked_by", "events"])
        for d in decisions:
            w.writerow([f"{d.t:.3f}", EVENTS[min(int(d.t // BLOCK_S), len(EVENTS) - 1)], *d.proba.values(),
                        d.predicted, int(d.lifu_on), ";".join(d.blocked_by), " | ".join(d.events)])
    on_s = sum(d.lifu_on for d in decisions) * 0.25
    print(f"\n{scan.name}: {ctrl.burst_count} bursts, {on_s:.1f} s sonicating, aborted={ctrl.aborted}")
    print(f"Decision log: {out}")
    if args.plot:
        png = out.with_suffix(".png")
        plot_run(scan, decisions, png)
        print(f"Plot: {png}")


def plot_run(scan, decisions, png: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    t = np.array([d.t for d in decisions])
    P = np.array([list(d.proba.values()) for d in decisions])
    on = np.array([d.lifu_on for d in decisions])
    fig, (a0, a1, a2) = plt.subplots(3, 1, figsize=(16, 8), sharex=True,
                                     gridspec_kw={"height_ratios": [3, 2, 0.6]})
    a0.plot(scan.t, np.nanmean(scan.bfi, axis=(1, 2)), lw=0.6, color="#333")
    a0.set_ylabel("mean BFI")
    a0.set_ylim(np.nanpercentile(np.nanmean(scan.bfi, axis=(1, 2))[600:], [0.5, 99.5]) + [-0.3, 0.3])
    colors = {"allow": "#2a9d8f", "pause": "#e9c46a", "hold": "#f4a261", "abort": "#e63946"}
    a1.stackplot(t, P.T, labels=list(decisions[0].proba), colors=list(colors.values()), alpha=0.85)
    a1.set_ylabel("P(action)")
    a1.legend(loc="upper left", ncol=4, fontsize=8)
    a2.fill_between(t, 0, on, step="post", color="#264653")
    a2.set_ylabel("LIFU on")
    a2.set_yticks([])
    for d in decisions:
        if any(e.startswith("ABORT") for e in d.events):
            for a in (a0, a1, a2):
                a.axvline(d.t, color="#e63946", lw=2)
    for a in (a0, a1, a2):
        for b in range(len(EVENTS)):
            a.axvline(b * BLOCK_S, color="k", lw=0.5, alpha=0.5)
    for b, name in enumerate(EVENTS):
        a0.text(b * BLOCK_S + 0.5, a0.get_ylim()[1], name, va="bottom", fontsize=8)
    a2.set_xlabel("time (s)")
    fig.suptitle(f"Scan {scan.name}: motion-gated LIFU (dry run)", y=0.995)
    fig.tight_layout()
    fig.savefig(png, dpi=90)


if __name__ == "__main__":
    main()
