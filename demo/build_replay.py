"""Build the closed-loop replay demo: real Open-Motion recordings run through the real controller.

    .venv/bin/python demo/build_replay.py [ID ...]   # IDs: rebuild only those, keep the rest of replay_data.json

For each recording below, frame by frame at 40 Hz:
  - motion_lifu's MotionLifuController (dry-run backend: no ultrasound) driven by the body-state model.
    Calibration recordings use the model RETRAINED WITHOUT THIS PERSON (the generic model a new user
    starts with). Sessions marked "personal" use the other people plus this person's own motion-protocol
    recording (their calibration, recorded the day before); people without one get the generic model.
    Its movement verdicts every 0.25 s, and this run with movement rules only, are the "Safety test" view;
  - engagement: the 68-person fNIRS2MW model on BVI, a 30 s window every 2 s, after the movement filter
    tested in nback_task/injection_test.py (flagged stretches +-1 s cut out and bridged). Each reading
    carries the share of its window that was cut; above MAX_CUT it is not trusted. For n-back sessions
    the direction is calibrated per person (flipped if the 2-back block reads lower than 0-back), as
    the loop's calibration step would;
  - prompts: when trusted engagement stayed below LOW for LOW_FOR_S, the person is asked to choose
    Enhance or Rest for the next CHOICE_S. For each prompt, a controller run where a burst may only
    start inside that window (the Enhance outcome); Rest means no stimulation;
  - the protocol blocks as recorded.
Writes demo/replay_data.json and demo/closed_loop_replay.html (template + data inlined).
"""
import json
import logging
import runpy
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import signal

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from motion_lifu.controller import MotionLifuController  # noqa: E402
from motion_lifu.data import EVENTS, MIN_LIGHT, SUBJECTS, load_any  # noqa: E402
from motion_lifu.lifu import DryRunLifu  # noqa: E402
from motion_lifu.policy import Action  # noqa: E402
from motion_lifu.states import STATE_ACTION, ActionAdapter, build_dataset, fit  # noqa: E402

sys.path.insert(0, str(ROOT / "nback_task"))
import label_scan as ls  # noqa: E402

TRANSFER = runpy.run_path(str(ROOT / "workload" / "transfer_openmotion.py"), run_name="lib")
FS = 40.0
DATA = ROOT / "openmotion data collection"
NB = DATA / "nback test"
NBACK_NOTE = "0-, 1-, 2- and 3-back, 80 s each, ratings and rest between"
MOTION_NOTE = "the 9 calibration movements, 20 s each, recorded the day before her session"
RECORDINGS = [
    {"id": "motion", "person": "amy", "stage": "calibrate", "title": "Movement calibration · Amy",
     "subtitle": f"Amy: {MOTION_NOTE}", "file": DATA / "20261024_192856_owAMY_export.csv"},
    {"id": "motion_sophie", "person": "sophie", "stage": "calibrate", "title": "Movement calibration · Sophie",
     "subtitle": f"Sophie: {MOTION_NOTE}", "file": SUBJECTS["sophie"][0]},
    {"id": "motion_eliza", "person": "eliza", "stage": "calibrate", "title": "Movement calibration · Eliza",
     "subtitle": f"Eliza: {MOTION_NOTE}", "file": SUBJECTS["eliza"][0]},
    {"id": "nback_amy", "person": "amy", "personal": True, "title": "N-back · Amy",
     "subtitle": f"Amy: {NBACK_NOTE} (her rated mental demand 0, 30, 80, 90)",
     "file": NB / "20261025_171835_owAMYNBACKTEST_export.csv", "events": NB / "P01_AMY_S02_events_converted.csv"},
    {"id": "nback_sophie", "person": "sophie", "personal": True, "title": "N-back · Sophie",
     "subtitle": f"Sophie: {NBACK_NOTE} (her rated mental demand 0, 40, 60, 90)",
     "file": NB / "20261025_174046_owSOPHIENBACKTEST_export.csv", "events": NB / "P02_SOPHIE_S03_events_converted.csv"},
    {"id": "nback_hazel", "person": "hazel", "title": "N-back · Hazel",
     "subtitle": f"Hazel: {NBACK_NOTE} (her rated mental demand 0, 30, 60, 80)",
     "file": NB / "20261025_180038_owHAZELNBACKTEST_export.csv", "events": NB / "P04_HAZEL_S04_events_converted.csv"},
    {"id": "nback_eliza", "person": "eliza", "personal": True, "title": "N-back · Eliza",
     "subtitle": f"Eliza: {NBACK_NOTE} (her rated mental demand 0, 50, 70, 100)",
     "file": NB / "20261025_190804_owELIZANBACKTEST_export.csv", "events": NB / "P05_ELIZA_S05_events_converted.csv"},
    {"id": "seizure_sophie", "person": "sophie", "stage": "seizure", "title": "Seizure capture · Sophie",
     "subtitle": "Sophie: sitting still, then a simulated seizure (shaking) from 20 s; a new 30 s recording the model "
                 "never saw. Stimulation stops within 0.5 s and stays off, but the shaking reads as the headset "
                 "moving, so no seizure alert: a miss",
     "file": NB / "20261025_193534_owSOPHIENBACKMOVE_export.csv",
     "truth": [("still", 0, 20), ("simulated seizure", 20, None)]},
]
PHASE_LABEL = {"instruction": "instructions", "beep": "countdown", "tlx": "ratings", "rest": "rest"}
ACTION_STATE = {v: k for k, v in STATE_ACTION.items()}
PAD_S = 1.0       # cut this much on each side of a flagged stretch
MAX_CUT = 0.5     # a reading with more than half its window cut is not trusted
LOW = 0.45        # engagement below this counts as low concentration
LOW_FOR_S = 60.0  # ...for this long before the person is asked
CHOICE_S = 120.0  # an Enhance or Rest choice covers this long


def b_lp(x, hi):
    b, a = signal.butter(3, hi / (FS / 2), "low")
    return signal.filtfilt(b, a, x)


class Controllers:
    """Per person: the generic model (everyone else's motion recordings) or, with personal=True, everyone
    else plus the person's own calibration recording."""

    def __init__(self, scans):
        self.scans, self.models = scans, {}

    def make(self, person, brain_state=None, personal=False):
        key = (person, personal)
        if key not in self.models:
            names = [n for n, s in self.scans.items() if s["subject"] != person or personal]
            self.models[key] = fit(self.scans, names, "4", True)
        return MotionLifuController(ActionAdapter(self.models[key], ("rest", "small", "big", "headset")),
                                    DryRunLifu(), burst_s=10.0, extended=True, brain_state=brain_state)


def run(ctrl, scan, keep=None):
    """Decisions every 0.25 s; keep=(a, b) stores only that stretch, without the motion probabilities."""
    dec = []
    for i in range(len(scan.t)):
        d = ctrl.push_frame(scan.t[i], scan.bfi[i], scan.bvi[i])
        if d is None or (keep and not keep[0] <= d.t < keep[1]):
            continue
        row = {"t": round(float(d.t), 2), "on": int(d.lifu_on), "blocked": d.blocked_by, "events": d.events}
        if keep is None:
            row.update(p=[round(d.proba[a.value], 3) for a in Action], state=ACTION_STATE[d.predicted])
        dec.append(row)
    return dec, {"bursts": ctrl.burst_count, "aborted": ctrl.aborted}


def usable_cams(df):
    return [c[4:] for c in df.columns if c.startswith("bfi_") and df[c].notna().mean() > 0.5
            and df[f"mean_{c[4:]}"].mean() >= MIN_LIGHT]


def traces(df, t):
    out = {}
    keep = (t >= 15) & (t <= t[-1] - 5)
    for kind in ("bfi", "bvi"):
        x = df[[f"{kind}_{c}" for c in usable_cams(df)]].interpolate(limit_direction="both").mean(axis=1).to_numpy()
        x = b_lp(x, 2.0)
        med = np.median(x[keep])
        mad = np.median(np.abs(x[keep] - med)) * 1.4826 or 1.0
        out[kind] = np.clip((x - med) / mad, -6, 6)
    return out


def cut_mask(t, decisions):
    """40 Hz samples inside a flagged stretch (+-PAD_S)."""
    dt = np.array([d["t"] for d in decisions])
    mv = np.array([d["state"] != "rest" for d in decisions])
    bad = np.zeros(len(t), bool)
    k = 0
    while k < len(mv):
        if mv[k]:
            j = k
            while j + 1 < len(mv) and mv[j + 1]:
                j += 1
            bad |= (t >= dt[k] - 0.25 - PAD_S) & (t < dt[j] + PAD_S)
            k = j + 1
        else:
            k += 1
    return bad


def engagement(df, t, decisions, model, feats, baseline=None):
    """[(end_t, P(engaged), share cut)] for 30 s windows every 2 s, after cutting flagged movement."""
    x = df[[f"bvi_{c}" for c in usable_cams(df)]].interpolate(limit_direction="both").mean(axis=1).to_numpy()
    bad = cut_mask(t, decisions)
    if bad.any() and (~bad).sum() > 10:
        x = x.copy()
        x[bad] = np.interp(t[bad], t[~bad], x[~bad])
    fs = TRANSFER["FS"]
    slow = signal.resample_poly(b_lp(x, 0.3), 13, 100)
    ts = np.arange(len(slow)) / fs
    region = (20.0, t[-1] - 5)
    r = (ts >= region[0]) & (ts < region[1])
    m = r.copy()
    if baseline is not None:  # fixed rising order: fit the drift on non-task stretches only
        m = np.zeros(len(ts), bool)
        for a, e in baseline:
            m |= (ts >= max(a, region[0])) & (ts < e)
    resid = slow - np.polyval(np.polyfit(ts[m], slow[m], 1), ts)
    z = (resid - resid[r].mean()) / resid[r].std()
    bad_slow = np.interp(ts, t, bad.astype(float))
    rows = []
    for end in np.arange(region[0] + 30, region[1], 2.0):
        w = (ts >= end - 30) & (ts < end)
        f = {}
        for loc in ("AB", "CD"):
            f.update({f"HbT_{loc}_{k}": v for k, v in
                      zip(("mean", "sd", "slope", "range", "dabs"), TRANSFER["lib"]["window_features"](z[w]))})
        p = float(model.predict_proba(pd.DataFrame([f])[feats])[0, 1])
        rows.append([round(float(end), 2), round(p, 3), round(float(bad_slow[w].mean()), 2)])
    return rows


def calibrate(rows, phases):
    """Per-person direction: flip if the 2-back block reads lower than the 0-back block."""
    def block_mean(level):
        spans = [(a, e) for a, e, ph, n in phases if ph == "task" and str(n) == str(level)]
        v = [p for tt, p, c in rows if c <= MAX_CUT and any(a + 30 <= tt <= e for a, e in spans)]
        return np.mean(v) if v else np.nan
    lo, hi = block_mean(0), block_mean(2)
    flip = bool(np.isfinite(lo) and np.isfinite(hi) and hi < lo)
    if flip:
        rows = [[tt, round(1 - p, 3), c] for tt, p, c in rows]
    return rows, flip


def prompts(rows, duration):
    """Times to ask Enhance or Rest: trusted engagement below LOW for LOW_FOR_S."""
    out, next_ok = [], 0.0
    for tt, _, _ in rows:
        if tt < max(next_ok, LOW_FOR_S):
            continue
        recent = [(a, p) for a, p, c in rows if tt - LOW_FOR_S < a <= tt and c <= MAX_CUT]
        if len(recent) >= 10 and recent[0][0] <= tt - 0.75 * LOW_FOR_S and np.mean([p for _, p in recent]) < LOW:
            out.append((tt, min(tt + CHOICE_S, duration)))
            next_ok = tt + CHOICE_S
    return out


def main():
    logging.disable(logging.WARNING)
    scans = build_dataset()
    ctrls = Controllers(scans)
    wl_model, wl_feats = TRANSFER["train"](ROOT / "public_datasets" / "fnirs2mw_whole")
    only = set(sys.argv[1:])
    old = {}
    if only:
        old = {r["id"]: r for r in json.loads((HERE / "replay_data.json").read_text())["recordings"]}
    out = []
    for rec in RECORDINGS:
        if only and rec["id"] not in only:
            if rec["id"] in old:
                out.append({**old[rec["id"]], "person": rec["person"], "stage": rec.get("stage", "session"),
                            "personal": old[rec["id"]].get("personal", False)})
            continue
        scan = load_any(rec["file"], rec["id"], min_light=0)
        personal = rec.get("personal", False) and rec["person"] in {s["subject"] for s in scans.values()}
        dec, summary = run(ctrls.make(rec["person"], personal=personal), scan)
        df = pd.read_csv(rec["file"])
        t = (df.timestamp_s - df.timestamp_s.iloc[0]).to_numpy()
        baseline, phases = None, None
        if "events" in rec:  # task-page events: protocol phases on the scan clock
            intervals, _, _ = ls.load_events(rec["events"])
            t0, _ = ls.pick_start(ls.scan_start_candidates(rec["file"]), t[-1], intervals, "utc", "utc")
            phases = [(a - t0, min(e - t0, float(t[-1])), ph, n) for a, e, ph, b, n in intervals if a - t0 < t[-1]]
            baseline = [(a, e) for a, e, ph, _ in phases if ph in ("rest", "instruction", "beep")]
        wl = engagement(df, t, dec, wl_model, wl_feats, baseline)
        flipped = False
        if phases is not None:
            wl, flipped = calibrate(wl, phases)
        asks = []
        for a, b in prompts(wl, float(t[-1])):
            d_enh, _ = run(ctrls.make(rec["person"], brain_state=lambda tt, a=a, b=b: a <= tt < b, personal=personal),
                           scan, keep=(a, b + 12))
            asks.append({"t": a, "end": b, "enhance": d_enh})
        tr = traces(df, t)
        step = int(FS / 10)  # 10 Hz for display
        if phases is not None:
            truth = [{"label": f"{n}-back" if ph == "task" else PHASE_LABEL.get(ph, ph),
                      "start": round(max(a, 0.0), 2), "end": round(e, 2)} for a, e, ph, n in phases]
        elif "truth" in rec:
            truth = [{"label": lab, "start": a, "end": e if e is not None else float(t[-1])} for lab, a, e in rec["truth"]]
        else:
            bounds = scans[rec["person"]]["bounds"]
            truth = [{"label": EVENTS[k].replace("_", " ").replace("seizure", "seizure-like shaking"),
                      "start": round(float(bounds[k]), 2), "end": round(float(bounds[k + 1]), 2)}
                     for k in range(len(EVENTS))]
        subtitle = rec["subtitle"] + (". Her reading falls with load, so the per-person calibration flips it" if flipped else "")
        out.append({"id": rec["id"], "person": rec["person"], "stage": rec.get("stage", "session"),
                    "personal": personal, "title": rec["title"], "subtitle": subtitle, "flipped": flipped,
                    "duration": round(float(t[-1]), 2), "truth": truth,
                    "trace": {"t": np.round(t[::step], 2).tolist(), "bfi": np.round(tr["bfi"][::step], 2).tolist(),
                              "bvi": np.round(tr["bvi"][::step], 2).tolist()},
                    "decisions": dec, "workload": wl, "prompts": asks, "summary": summary})
        trusted = sum(c <= MAX_CUT for _, _, c in wl)
        moving = np.mean([d["state"] != "rest" for d in dec])
        print(f"{rec['id']}: personal={personal} | flagged moving {moving:.0%} | safety test {summary} | trusted engagement readings {trusted}/{len(wl)} | "
              f"flipped={flipped} | prompts at {[round(a['t']) for a in asks]} | enhance bursts "
              f"{[sum('START burst' in e for d in a['enhance'] for e in d['events']) for a in asks]}")
    payload = {"actions": [a.value for a in Action], "states": [ACTION_STATE[a.value] for a in Action],
               "low": LOW, "low_for_s": LOW_FOR_S, "choice_s": CHOICE_S, "max_cut": MAX_CUT, "recordings": out}
    (HERE / "replay_data.json").write_text(json.dumps(payload, separators=(",", ":")))
    template = (HERE / "replay_template.html").read_text()
    html = template.replace("/*REPLAY_DATA*/null", json.dumps(payload, separators=(",", ":")))
    (HERE / "closed_loop_replay.html").write_text(html)
    print(f"Wrote {HERE / 'closed_loop_replay.html'} ({len(html) / 1e3:.0f} kB)")


if __name__ == "__main__":
    main()
