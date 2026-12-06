# Closed-loop replay demo

**▶ [Open the live demo](https://ywu321-neuro.github.io/echomind-closed-loop/demo/closed_loop_replay.html)** (GitHub shows `.html` files as source code; this link runs the page). Or download `closed_loop_replay.html` and open it in any browser, offline.

`closed_loop_replay.html` plays real Open-Motion recordings through the actual controller code
(`motion_lifu`, dry-run backend: no ultrasound) and shows what the sensor sees, what the movement check
detects every 0.25 s, the engagement reading, and the ultrasound decision. One self-contained file: open
it in any browser, no internet or device needed on stage.

Pick a person (Sophie opens first) and a setting, then walk the steps:

1. **Calibrate movement**: the 9-movement motion protocol (20 s each) recorded the day before; the
   generic model (trained without this person) is shown while it plays. Amy, Sophie, Eliza.
2. **Capture seizures** (Clinic setting only): Sophie's simulated seizure (30 s, from 0:20).
3. **Calibrate engagement**: the 0-back and 2-back blocks of the person's n-back session set the
   direction of their reading (Hazel and Eliza are flipped).
4. **Session**: the n-back session, movement check = other people + the person's own calibration
   (Hazel has none, so hers is generic). When trusted engagement stays below 45% for 60 s the replay
   asks: *Enhance* (openLIFU may stimulate in 10 s bursts for 2 minutes, only while still), *Rest*, or
   *Ask for help* (messages a clinician or caregiver). In the Clinic setting a seizure watch sits next
   to the engagement reading.
- **Safety test**: the movement rules alone on the calibration recording, stimulating whenever still,
  so the sneeze stop and the shaking abort are visible.

Seizure watch, in the Session and seizure steps: a pop-up when the shaking rule aborts (P(big) >= 0.5 for
1 s), or an "Are you OK?" check-in when movement or headset displacement (P(headset) + P(big) >= 0.5)
lasts 5 s without a break after warm-up. The check-in was added after seeing Sophie's seizure recording,
which the shaking rule misses (it reads as the headset moving); it fires there at 0:25.7 and in none of
the 4 n-back sessions. False alarms are labelled as such in the replay (Amy at 2:53 during 1-back with
her personal model; Hazel at 2:02 during rest).

## Engagement

The 68-person fNIRS2MW model on BVI, a 30 s window every 2 s, after the movement filter tested in
`nback_task/injection_test.py`: flagged stretches (+-1 s) are cut out and bridged. A reading with more
than half its window cut is not trusted (greyed; the last trusted one is held). For n-back sessions the
direction is calibrated per person: Hazel's and Eliza's readings fall with load, so they are flipped, as
the loop's calibration step (one easy and one hard block) would.

## Rebuild

```bash
.venv/bin/python demo/build_replay.py   # several minutes: one controller pass per recording and per prompt
```

`replay_template.html` is the page; `build_replay.py` writes the data into it as `closed_loop_replay.html`.
