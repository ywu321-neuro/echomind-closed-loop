# Tufts fNIRS2MW n-back replica for Open-Motion

Tufts never published their stimulus program (only data and classifier code), so this is a
re-implementation from the paper (Huang et al., NeurIPS 2021, Sec. 4.2, App. C.3, Fig. C.2) and the
instruction graphics on their dataset page.

| | Tufts | This task |
|---|---|---|
| Stimulus | digit 0-9, 0.5 s on, 1.5 s off | same (measured 500 ± 1 ms / 2000 ± 2 ms) |
| Block | 40 trials = 80 s, one n per block | same |
| Order | 0123 1230 2301 3012, same for all subjects | same |
| Keys | ← target, → not a target | same |
| 0-back rule | every digit is a target | same |
| Per block | instruction (5/10/15/15 s) → beep (3 s) → rest (20/20/30/40 s) → trials → NASA-TLX | same |
| Target rate (n ≥ 1) | not reported | 12 of 40, fixed seed so every participant sees identical digits |
| Intro | tutorial video | text screen with the same instructions (stay seated, no talking, don't touch sensors) |
| Practice | "trained to perform n-back" | optional 12 trials per level with feedback |

Total is about 45–55 min with TLX.

## Running a session

1. Run everything on **the same computer as the Open-Motion app** so both share one clock.
2. Open `tufts_nback.html` in Chrome or Edge. Enter the participant ID and press Start (it goes fullscreen).
3. After the practice round, the task waits on "make sure the Open-Motion scan is RECORDING": start the
   scan, then press Space.
4. Sync taps: tap the sensor firmly each time **TAP** appears (3×). These create spikes in BFI for precise alignment.
5. At the end, three CSVs download (events, task accuracy, NASA-TLX). Esc ends early and keeps the partial data.
   If a download gets lost, use "Download data from last unfinished run" on the setup screen.

Make sure the Open-Motion scan is long enough to cover the whole task (~55 min). If you have to record several
shorter scans instead, label each one separately: the labeler works on any scan that overlaps the task.

## Short protocol for Open-Motion (0-back vs 2-back, with movement prompts)

Pick **Short** under Protocol on the setup screen: 8 blocks of 80 s in the order 0 2 2 0 2 0 0 2, 20 s
rest before each, NASA-TLX off, about 17 minutes with practice. In blocks 2, 4, 5 and 7 (two of each
level) a blue **MOVE** prompt appears twice (nod 3 times, or turn the head once), at the same seeded trials
for everyone. Each prompt is logged as a `movement_cue` event, so we know exactly when people moved and
can test whether the motion gate improves workload decoding. Files end in `_short_events.csv`.

## Recording day checklist

1. Same laptop for the task page and the Open-Motion app. Turn the device on 3 minutes before the first
   scan (it drifts while warming up).
2. Fit check in the app: every camera at 10 light counts or more (dimmer cameras get dropped).
3. Start the scan, open `tufts_nback.html`, participant ID = the person's name, Protocol = Short, keep sync
   taps on. Type the participant's name in the scan notes too.
4. Keep the scan running until the task's end screen; download the events CSV (it also downloads itself).
5. Keep each export and its events CSV together, e.g. `nback_data/<name>/`.

## Labeling a scan

```bash
python3 label_scan.py <YYYYMMDD_HHMMSS>_<id>_export.csv nback_S01_s1_short_events.csv
```

Reads app exports (`timestamp_s`) and the older `*_bfi_results.csv` (`time_s`). Adds `phase`, `block`,
`n` and `cue` (nod/turn for 6 s after a prompt) to every row. The time stamp in the file name is read as
UTC or local time, whichever puts the task inside the scan (`--tz` forces one): the app's exports look like
UTC. It prints the expected sync-tap times; if the BFI spikes appear e.g. 0.4 s later, re-run with `--offset 0.4`.

## Analysis (one command)

```bash
.venv/bin/python nback_task/analyze_session.py SCAN1_export.csv EVENTS1.csv [SCAN2 EVENTS2 ...]
```

Writes `nback_task/results/report.md`, `windows.csv`, `decoders.csv`, `summary.png`: light check, how many
prompts the motion gate caught, and 0-back vs 2-back decoding with the gate off and on, for the 68-person
public model, a per-person model (BVI only vs BVI + BFI + heart rate), and a team model when 2+ people
are recorded. With 8 blocks per person, one block is 12.5 points, so read it as a demo, not a result.

### Sessions from the team's other n-back app

That app writes `P01_..._events` (type, task_time_s, block_index, n_back, ratings...). Convert it, pinning
one moment you know (e.g. the first block start seen at 11 s into the scan), then analyse:

```bash
.venv/bin/python nback_task/convert_events.py P01_AMY_S02_events.csv -o converted.csv --scan SCAN_export.csv --align 200.9995=11
.venv/bin/python nback_task/analyze_levels.py SCAN_export.csv converted.csv
```

`convert_events.py` also reads the `.numbers` file directly if `numbers-parser` is installed.
`analyze_levels.py` is for one block per level (0 → 1 → 2 → 3-back): it cannot train and test inside the
session, so it reports whether each measure rises with the level, with drift fitted on rest periods only,
plus a per-minute signal table (sensor temperature, pulse regularity, movement flags).
`compare_levels.py DIR:NAME ...` puts several people side by side (`results_levels_compare.png`).

Oct 25, four people, 0 / 1 / 2 / 3-back:

| | Amy | Sophie | Hazel | Eliza |
|---|---|---|---|---|
| rated mental demand | 0 / 30 / 80 / 90 | 0 / 40 / 60 / 90 | 0 / 30 / 60 / 80 | 0 / 50 / 70 / 100 |
| flagged as moving (%) | 66 / 47 / 32 / 10 | 21 / 25 / 17 / 33 | 1 / 11 / 1 / 7 | 6 / 7 / 2 / 4 |
| engagement score (68-person model, all windows) | 0.29 / 0.34 / 0.73 / 0.76 | 0.30 / 0.53 / 0.56 / 0.59 | 0.64 / 0.58 / 0.47 / 0.44 | 0.38 / 0.64 / 0.31 / 0.57 |
| blood flow vs rest trend (SD) | +0.57 / −0.52 / +0.32 / +0.49 | +0.23 / +1.21 / +1.58 / +0.97 | +0.76 / +0.17 / +0.92 / +0.99 | −1.20 / −0.16 / −0.00 / −0.47 |
| blood flow vs rest before+after (SD) | – / −0.23 / +0.01 / −0.03 | – / +1.04 / +1.49 / +1.01 | – / +0.44 / +0.59 / +0.62 | – / −0.30 / +0.44 / −0.01 |
| blood volume vs rest before+after (SD) | – / 0.00 / +0.79 / +1.05 | – / −0.01 / +0.33 / −0.11 | – / +0.92 / −0.63 / +0.50 | – / −0.65 / −1.28 / −0.92 |
| heart rate vs rest (bpm) | +0.3 / +5.9 / +7.3 / +0.6 | −6.2 / +0.3 / +7.6 / +0.3 | −0.3 / −0.6 / +2.1 / +0.9 | −7.1 / −6.5 / −4.8 / −4.2 |
| heart rate vs rest before+after (bpm) | – / +6.2 / +5.4 / +0.3 | – / +4.1 / +4.3 / −3.5 | – / +1.0 / +2.8 / −0.7 | – / −3.5 / +2.6 / −7.2 |

Hard (2/3-back) minus easy (0/1-back), per person (`compare_levels.py` prints this):

| measure | higher when hard | Amy / Sophie / Hazel / Eliza |
|---|---|---|
| rated mental demand | 4 / 4 | +70 / +55 / +55 / +60 |
| engagement score | 2 / 4 | +0.43 / +0.16 / −0.15 / −0.07 |
| blood flow vs rest trend (SD) | 4 / 4 | +0.38 / +0.55 / +0.49 / +0.44 |
| blood flow vs rest before+after (SD) | 4 / 4 | +0.22 / +0.21 / +0.16 / +0.52 |
| blood volume vs rest before+after (SD) | 2 / 4 | +0.92 / +0.12 / −0.99 / −0.45 |
| heart rate vs rest (bpm) | 4 / 4 | +0.9 / +6.9 / +1.9 / +2.3 |
| heart rate vs rest before+after (bpm) | 1 / 4 | −3.3 / −3.7 / 0.0 / +1.3 |

The engagement score rises at every level for Amy and Sophie, falls for Hazel and zigzags for Eliza,
although Hazel's and Eliza's signals are the cleanest. Blood flow is the one signal higher in the hard
blocks for all four, with both drift checks (the "before+after" columns compare each block with the
average of the 20 s rests either side, which cancels a steady drift; the 0-back block has no rest before
it). It is small (0.2-0.5 SD) and was found while looking at several measures, so treat it as a lead to
retest with shuffled block order, and as a reason to feed blood flow into the engagement model. Heart
rate is higher in hard blocks than in the session's rests, but not than the rests right next to them, so
that rise is most likely drift over time in the fixed rising order. The movement check flagged up to 66%
of a block for Amy (irregular pulse for her first ~4 minutes; Sophie's sensor warmed up the same way with
a clean pulse, so it is not warm-up alone), so these use all windows. Task accuracy from that app is not
usable: in the harder blocks most non-targets were marked as targets, so check its key instructions.

### Does rejecting movement help? (`injection_test.py`)

The n-back sessions have no prompted movements, so the test adds known ones: real movement artifacts
(sneeze, head turn, nod, yawn, body adjustment, talking) cut from the 5 motion-protocol recordings,
2 (or `--per-block` 4, 6) per task block at random times, over 10 random placements. Each artifact is
detected by a motion model trained without its source person. The filter cuts flagged stretches (+-1 s)
out of BVI and bridges them; whole windows are not dropped (in real sessions the movement check flags
up to 66% of a block for Amy). Score: within-person AUC of 2/3-back vs 0/1-back windows,
"calibrated" = flipped to each person's direction on the clean recording. Results in `results_injection*/`.

```bash
.venv/bin/python nback_task/injection_test.py --seeds 10 --per-block 2   # also 4, 6
.venv/bin/python nback_task/plot_injection_summary.py                    # results_injection_summary.png
```

Results, 4 people, 10 placements (all added movements caught at every level):

| movements per 80 s block | 2 | 4 | 6 |
|---|---|---|---|
| easy/hard calls flipped in windows with a movement, filter off → on | 20% → 3% | 31% → 6% | 37% → 12% |
| mean shift of the engagement score there, off → on | 0.13 → 0.03 | 0.21 → 0.04 | 0.24 → 0.07 |
| easy vs hard AUC, filter off → on (clean: 0.79 off, 0.77 on) | 0.76 → 0.76 | 0.70 → 0.75 | 0.69 → 0.69 |

The filter protects the moment-to-moment reading in all four people. Whole-session AUC gains only at
moderate movement (mostly Amy); at 6 per block cutting removes too much. Eliza's reading does not
separate easy from hard even when clean (0.58).

Dry run before real data (made-up labels over an existing recording):

```bash
.venv/bin/python nback_task/fake_events.py "openmotion data collection/20261024_192856_owAMY_export.csv" -o fake_events.csv
.venv/bin/python nback_task/analyze_session.py "openmotion data collection/20261024_192856_owAMY_export.csv" fake_events.csv --win 10 --stride 5 --skip 2 --out fake_results
```

To match Tufts' benchmark, keep rows with `phase == task`, then cut 30 s windows with a 0.6 s stride within each block.
Never split windows from one block across train and test.

Exclusions: Tufts dropped participants with abnormally low or high n-back accuracy. Check `*_task_accuracy.csv`.
