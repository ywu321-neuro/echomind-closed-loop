# ECHOMIND · closed-loop Open-Motion × Open-LIFU

A closed-loop system that monitors your cognitive state with Open-Motion and leaves the choice to you:
**enhance** with Open-LIFU focused ultrasound, **rest**, or **ask for help**.
The hard part we tackled: rejecting the movement artifacts that fool non-invasive brain signals.

Built at a neurotech hackathon, October 24–25, 2026, by **Amy Wu, Sophie Hsu, Eliza Yang and Burcu Kucukoglu**,
with our hackathon sponsor **[Openwater](https://github.com/OpenwaterHealth)**. Both devices are Openwater products:

- **Open-Motion**: a wearable forehead sensor that reads blood flow (BFI) and blood volume (BVI) with laser light
  ([Open-Motion app](https://github.com/OpenwaterHealth/openmotion-bloodflow-app))
- **Open-LIFU**: low-intensity focused ultrasound that stimulates a chosen brain spot without surgery

**Try it online:** [project page](https://ywu321-neuro.github.io/echomind-closed-loop/) · [replay demo](https://ywu321-neuro.github.io/echomind-closed-loop/demo/closed_loop_replay.html) · [pitch page](https://ywu321-neuro.github.io/echomind-closed-loop/pitch/closed_loop_pitch.html) · [slides (PDF)](https://ywu321-neuro.github.io/echomind-closed-loop/pitch/Closed-Loop%20LIFU%20Deck_final_v3.pdf)

> **Research prototype.** No ultrasound was fired: the controller runs in dry-run mode on recorded
> data. Not a medical device, not evaluated for diagnosis or treatment. Results come from a handful
> of people and are leads, not findings.

## Why

1. Concentration slips under high cognitive load.
2. Minds wander for about half of waking hours, and we rarely notice it ourselves.
3. For some people with epilepsy, demanding mental work can itself trigger seizures, directly (for
   example sustained reading) or through fatigue and stress.

Three settings: personal cognitive enhancement day to day; cognitive monitoring and ultrasound during
cognitive training for people with cognitive decline; and safer demanding tasks for people with
epilepsy (a rest reminder when attention drifts, a seizure alert when shaking is detected).

## How the loop works

```
Open-Motion (BFI = blood flow, BVI = blood volume, 2×8 cameras, 40 Hz)
  → signal check (drop dark channels)
  → movement check every 0.25 s: rest / small / big movement / headset moved
      big movement held → seizure alert; any movement → stop stimulation
  → engagement read only from movement-free signal (flagged stretches cut ±1 s and bridged)
  → low engagement for a minute → the person chooses: Enhance · Rest · Ask for help
  → Open-LIFU (dry run): 10 s bursts, only while still
```

Before use: a 3-minute **movement calibration** (rest, small and big movements) builds a personal
movement model, and an easy and a hard task block set the direction of the engagement reading.
In a clinic, seizures captured by the care team would be added to the model (proposed).

## What we found

| Question | Result | Where |
|---|---|---|
| Does movement contaminate Open-Motion? | Every movement raised the blood-flow reading, in 5 of 5 people (shaking +10%, headset adjustment +9%, talking +7%) | `motion_lifu/runs/event_signatures.png` |
| Can movement be detected in someone new? | Leave-one-person-out: ~99% rest vs moving, 74% for 3 states, 63% for 4 states (chance 25%); acted shaking caught in 6 of 7 events | `motion_lifu/models/` |
| Does a personal calibration help? | One teammate who did the protocol 3 times: 4-state accuracy 58% → 70% with his own calibration added | `motion_lifu/personalize.py` |
| Can these signals carry workload? | Public data: 0- vs 2-back at 64% in 68 new people from total haemoglobin alone (the Open-Motion-like signal); Doppler blood flow up under load in 13 of 14 people | `workload/` |
| Does rejecting movement help? | Real movements added to 4 real n-back sessions: the easy/hard call flipped in 20% of affected windows without the filter, 3% with it (31→6%, 37→12% with more movement); every added movement caught. Whole-session AUC 0.70 → 0.75 at moderate movement, no gain at the heaviest | `nback_task/injection_test.py` |
| Our own n-back pilot (4 people) | All rated harder levels harder; the public model's engagement score followed that in 2 of 4 (so the loop calibrates per person); blood flow higher in hard blocks in 4 of 4 (post hoc, to retest) | `nback_task/` |
| Seizure alert | On a new simulated seizure, stimulation stopped 0.5 s after onset, but the shaking rule read it as the headset moving; a 5 s "possible seizure" check-in (set after seeing that recording) caught it. False shaking alarms in 2 of 4 n-back sessions | `demo/` |

## Repository

| Path | What it is |
|---|---|
| `motion_lifu/` | Movement classifier, safety policy and closed-loop controller (dry-run Open-LIFU backend), tests |
| `workload/` | Workload decoders on public data (Tufts fNIRS2MW, PhysioNet mental-fnirs) and transfer to Open-Motion |
| `nback_task/` | Browser n-back task with movement prompts, labelling, per-session analysis, the movement-injection test |
| `demo/` | Replay demo: real recordings through the controller, with calibration, choice and seizure-watch steps. Open `demo/closed_loop_replay.html` in a browser (works offline) or online via the link above |
| `openmotion data collection/cog vs scroll/analysis/` | First pilot: scrolling vs a cognitive task vs rest |
| `pitch/` | The final slides (`Closed-Loop LIFU Deck_final_v3.pptx` / `.pdf`) and the pitch page (`closed_loop_pitch.html`: story, evidence, script, judge Q&A) |

Each folder's README has the exact commands.

## Running it

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest motion_lifu/tests
```

**Data is not included.** The raw Open-Motion recordings of the people in this project stay private, so
the analysis scripts need your own recordings: Open-Motion app exports (`*_export.csv`) placed in
`openmotion data collection/` (see `motion_lifu/data.py` for the expected names), and for the motion
protocol, 9 movements of 20 s each: still, sneeze, head turn, nod, acted shaking, yawn, body
adjustment, headset adjustment, talking. Results, figures and the demo in this repo were produced from
those recordings.

Public datasets, downloaded into `public_datasets/`:
[Tufts fNIRS2MW](https://tufts-hci-lab.github.io/code_and_datasets/fNIRS2MW.html) (CC-BY-4.0) and
[PhysioNet mental-fnirs](https://www.physionet.org/content/mental-fnirs/1.0/).

## Acknowledgements

Openwater, our hackathon sponsor, for Open-Motion, Open-LIFU and the hackathon hardware; the Tufts HCI Lab (fNIRS2MW,
Huang et al., NeurIPS 2021) and PhysioNet for open data; and everyone who wore the headset for us.

## License

MIT, see [LICENSE](LICENSE).
