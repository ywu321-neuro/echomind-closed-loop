# Motion-gated LIFU

| Field | Value |
|-------|-------|
| **Status** | `prototype` |
| **Created** | 2026-10-24 |
| **Target graduation** | exploratory (Neurotech Hack) |

> **Research use only.** Not evaluated by the FDA, not for treatment or diagnosis.
> Thresholds come from three scans of one subject and are not validated.

## What it does

Open-Motion (blood flow, BFI/BVI from 16 cameras at 40 Hz) watches the head while
OpenLIFU sonicates. A classifier reads the last 2 s of signal every 0.25 s and decides
what the ultrasound should do:

| Detected | Events in the training data | LIFU action |
|---|---|---|
| still | baseline | **ALLOW**: sonication may run |
| transient motion | sneeze, nod, yawn, talking | **PAUSE**: stop now, resume after 2 s still |
| displacement | head turn, body adjust, headset adjust | **HOLD**: stop now, need 5 s still, flag "re-check targeting" (the transducer may have moved) |
| seizure-like | seizure | **ABORT**: stop, HV off, locked for the rest of the session |

Any motion stops a running burst right away. The class only decides how long to wait
before resuming, and whether to stop for good.

```
Open-Motion frames ─► features.py ─► classifier ─► policy.py gate ─► lifu.py ─► OpenLIFU
 (2×8 BFI/BVI, 40 Hz)   (causal, 2 s      P(allow/pause/   (7 fail-closed      start_trigger /
                         window, 0.25 s)   hold/abort)       conditions)        stop_trigger / HV off
```

The gate follows Openwater's own closed-loop reference
([openlifu-closed-loop-eeg](https://github.com/OpenwaterHealth/openlifu-closed-loop-eeg),
`triggers/conditions.py`). Sonication is allowed only when **all** of these hold:
warmed up (15 s), cameras delivering data, subject confidently still, settled long
enough since the last motion, not aborted, 15 s cooldown since the last burst, and
under the 10-burst session cap.

## Results (leave one scan out: train on 2 scans, test on the 3rd)

From `models/loso_report.json`:

| | |
|---|---|
| Motion events that stopped sonication | **24/24** |
| Motion windows the model would have allowed | 1.0% |
| Still windows wrongly blocked | 0.3% |
| Seizures aborted (2–3 s after onset) | **3/3** |
| False aborts on other events | **0/21** |
| Events given the right action (pause vs hold vs abort) | 18/24 |
| Window-level balanced accuracy, 4 actions | 0.78 |

Closed-loop replays (`runs/S*_holdout.png`): LIFU was on during labelled motion in
1 of 232 sonicating windows, and stopped within 0–0.25 s of the labelled onset.

**Read these with care:**
- **3 scans, 1 subject, 1 session.** Every event was done in the same order at the
  same time, so a new subject or a different order may behave differently.
- **Labels partly come from the features.** The annotations give 20 s blocks, but each
  movement lasts only 2–10 s. We find the burst inside each block using two of the
  model's own input features (`labels.py`), so detecting *that* something moved is
  partly built in. Telling *which* action it is (pause, hold, or abort) comes only from the annotations.
- **The abort rule was picked from about 36 options** (P ≥ 0.5 sustained 1 s, using the
  average of the two models), using the same 3 seizures, so 3/3 is optimistic.
- **Exact event names are not reliable** (about 0.4 balanced accuracy over 9 classes), so the
  model predicts the 4 actions instead. Pause↔hold mix-ups are the main error, and
  both of them stop sonication.

## Run it

```bash
cd "Neurotech Hack"
python3 -m venv .venv && .venv/bin/pip install -r motion_lifu/requirements.txt

# train + leave-one-scan-out report -> motion_lifu/models/
.venv/bin/python -m motion_lifu.train

# replay a scan through the closed loop with a model that never saw it (dry run)
.venv/bin/python -m motion_lifu.closed_loop --scan S3 --holdout --plot

# tests for the gate, controller, Open-Motion adapter and Slicer backend
.venv/bin/python -m pytest motion_lifu/tests -q
```

## Body-state classifier (5 people)

`states.py` predicts **rest / small / big / headset** from the same features, across five
people on the same protocol: Eliza, Bruno, Sophie, Amy (Oct 24 app exports in
`openmotion data collection/`) and Dan (the three scans above).

| State | Events |
|---|---|
| rest | still, and quiet stretches inside every block |
| small | sneeze, head turn, nod, yawn, talking |
| big | seizure-like shaking, body adjustment |
| headset | headset adjustment |

- The exports only record cameras 2/3/6/7 per side, so every person (Dan too) is cut to
  those four cameras. Cameras with mean light below 10 counts would be dropped.
- People did not switch exactly on the 20 s marks: each switch is moved to the quietest
  moment within 7 s of its mark (`labels.find_boundaries`). Check `runs/state_labels.png`.
- `features.py` has an optional extended set (`extended=True`, used here only; the LIFU
  model above is unchanged): did the level shift *and stay shifted* versus 12-32 s ago, do
  the cameras disagree on the direction, and BVI vs BFI motion energy.

Leave-one-person-out (train on 4 people, test on the 5th; Dan's 3 scans stay together),
balanced accuracy, `runs/states_results.png`:

| Classes | Chance | Base features | Extended features |
|---|---|---|---|
| rest / small / big / headset | 0.25 | 0.60 | **0.63** (0.53-0.74 per person) |
| rest / small / big (headset = big) | 0.33 | 0.71 | **0.74** (0.63-0.85) |
| rest / motion / shaking | 0.33 | 0.75 | 0.73 |

What the signal does and does not support (one verdict per event, 4 classes):
- Rest vs moving: ~99% of windows (partly built in, see the label caveat above).
- Sneeze, head turn, nod: called "small" almost every time.
- Seizure-like shaking: called "big" in 6 of 7 events (high-frequency 3-15 Hz power).
- Body adjustment and headset adjustment: mostly called "small". From the forehead they
  look like head movement; no feature separates them consistently across the 5 people.
- Only 5 people, and the groupings and features were compared on the same 5 folds, so
  expect a bit lower on new people.

The 4-state model can drive the controller directly: `MotionLifuController.from_model_file(
"motion_lifu/models/state_classifier_4class.joblib", lifu)` wraps it so rest → allow, small → pause,
headset → hold, big → abort (big is mostly the seizure-like shaking; abort still needs 1 s sustained).
`demo/` replays recordings through it.

The gate's dropout check (`signal_ok`) now counts only cameras that have delivered data. Before, the app
exports' 8 switched-off camera slots read as 50% missing and the gate never allowed sonication.

```bash
.venv/bin/python -m motion_lifu.states --plot      # 4 classes: labels, timelines, report, model
.venv/bin/python -m motion_lifu.states --classes 3 # rest / small / big
.venv/bin/python -m motion_lifu.states --compare   # all groupings x feature sets + figure (~3 min)
```

## Connecting to OpenLIFU

`lifu.py` has three backends with the same `start / stop / abort` calls:

- **`DryRunLifu`**: logs only (default).
- **`SlicerLifu`**: sends `run` / `stop` over TCP to `127.0.0.1:18946`, the listener that
  openlifu-closed-loop-eeg adds to SlicerOpenLIFU's `OpenLIFUSonicationControl`
  (`third_party/SlicerOpenLIFU`). Slicer owns the transducer, target and solution. This
  path cannot turn HV off, so on abort it logs a critical alert for the operator.
  `--backend slicer --speed 1` on the replay script.
- **`HardwareLifu(interface)`**: wraps an `openlifu.io.LIFUInterface.LIFUInterface` you
  have already connected and loaded a solution into (`interface.set_solution(...)`, see
  `init_hardware` in openlifu-closed-loop-eeg's `main_pipeline.py`). Maps to
  `interface.txdevice.start_trigger()` / `stop_trigger()`; abort also calls
  `interface.hvcontroller.turn_hv_off()`. If a stop fails, it escalates to an abort.

```python
from motion_lifu.controller import MotionLifuController
from motion_lifu.lifu import HardwareLifu
ctrl = MotionLifuController.from_model_file("motion_lifu/models/motion_classifier.joblib",
                                            HardwareLifu(interface), burst_s=10)
decision = ctrl.push_frame(t, bfi_2x8, bvi_2x8)   # every frame; a Decision every 0.25 s
```

## Live data from the Open-Motion app

`openmotion_sink.py` has `MotionLifuSink`, a sink with the same interface as
`_LivePlotSink` in `openmotion-bloodflow-app/motion_connector.py` (subscribes to the
`live` channel, rebuilds 2×8 frames from `FrameBatch.bfi_live / bvi_live`). Register it
next to `_LivePlotSink`. It is tested against fake batches only, **not against the live app.**

## Files

| File | |
|---|---|
| `data.py` | load `*_bfi_results.csv` into (time, side, camera) arrays, event schedule |
| `features.py` | causal online feature extractor (same code offline and live) |
| `labels.py` | 20 s annotation blocks → per-window labels |
| `train.py` | leave-one-scan-out evaluation, final model → `models/` |
| `states.py` | 4-state body classifier, leave-one-person-out over 5 people → `models/` |
| `policy.py` | **safety gate**: actions, thresholds, one predicate per condition |
| `controller.py` | the loop: frames in, start/stop/abort out |
| `lifu.py` | OpenLIFU backends |
| `closed_loop.py` | replay a scan through the loop, log CSV + plot → `runs/` |
| `openmotion_sink.py` | adapter for the live Open-Motion pipeline |

## Next steps

- More subjects and sessions, with events in shuffled order, so the model can't learn
  timing, and with event start/end marked during recording (e.g. a key press, like the
  n-back task's sync taps).
- Add the raw histogram files (`*_maskFF.csv`): mean intensity and speckle contrast per
  camera may help separate contact changes (headset adjust) from head motion.
- Test `MotionLifuSink` inside the running app, then on OpenLIFU in a water tank before any
  sonication with a person.
