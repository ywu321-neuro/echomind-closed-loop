# Mental workload from public data (for Open-Motion)

Two public n-back datasets, analysed only with signals Open-Motion can also produce:

| Open-Motion signal | Public stand-in | Why |
|---|---|---|
| BVI (light level at 785 nm) | total haemoglobin (oxy + deoxy) | 785 nm is close to where oxy and deoxy absorb equally ([Openwater validation](https://pmc.ncbi.nlm.nih.gov/articles/PMC10923543/)) |
| BFI (speckle blood flow) | transcranial Doppler blood-flow velocity | BFI tracked TCD with R = 0.79 in the same paper |

## Results

**fNIRS2MW, 68 people, forehead headband** (`fnirs2mw.py`, `plot_fnirs2mw.py` → `results/fnirs2mw_results.png`)

Leave-one-person-out, balanced accuracy, 30 s windows, logistic regression:

| Task | Chance | Open-Motion-like (total haemoglobin, 2 spots) | Full fNIRS (8 signals) |
|---|---|---|---|
| 0-back vs 2-back | 0.50 | **0.64** (55/68 people above chance) | 0.64 |
| low (0,1) vs high (2,3) | 0.50 | 0.61 | 0.63 |
| 4 levels | 0.25 | 0.33 | 0.36 |

- Shuffled-label control: 0.51, so the 0.64 is not a leak.
- Total haemoglobin is higher in 2-back than 0-back in 45/68 and 48/68 people (two spots,
  sign test p = 0.01 and 0.0009): more blood under load, which Open-Motion would see as BVI up.
- A 5-minute calibration on the new person barely helps (0.64 → 0.65).
- Data is filtered below ~0.3 Hz, so no heartbeat features.

**PhysioNet mental-fnirs, 14 people, transcranial Doppler** (`physionet_tcd.py` → `results/physionet_tcd.png`)

- Brain blood-flow velocity: 2-back is **+3.0%** over the 0-back just before it, up in **13/14**
  people (Wilcoxon p < 0.001). Repeating 0-back drifts **−2.0%** (down in 12/14), so the rise is
  against the drift, not because of it. 1-back: no clear change (+0.9%, 8/14).
- Pulsatility index also +3.1% for 2-back (12/13).
- Block order was fixed (0, 1, 0, 2-back) and TCD was recorded in a separate session from the fNIRS.

**Transfer to Open-Motion** (`transfer_openmotion.py` → `results/transfer_openmotion.png`)

The 0-vs-2-back total-haemoglobin model, trained on all 68 people, applied to Open-Motion BVI from the
two switch recordings (one person). BVI is low-passed to 0.3 Hz, resampled to 5.2 Hz and z-scored
over the analysed stretch only (start-up and headset removal would otherwise squash every window).

P(high load) per block, 30 s windows (stride 10 s, so neighbouring windows overlap):

| | Switch 1: scroll / task / rest | Switch 2: scroll / task / rest |
|---|---|---|
| raw | 0.74 / 0.50 / 0.23-0.31 | 0.62-0.70 / 0.67-0.73 / 0.29-0.31 |
| drift removed, movement windows dropped (mean of 3 mappings) | 0.63 / **0.65** / 0.31 | 0.23 / **0.65** / 0.38 |

- Rest scores lowest in all 12 versions (2 recordings x 3 left/right mappings x drift on/off).
- Task vs scroll is fragile: only with drift removal and movement windows dropped does task come out
  highest in both recordings, by 0.02 in switch 1, with 1-3 windows per block.
- The model's "low load" was 0-back, which is still a task, and it never saw rest or scrolling, so
  "active vs resting" is what it can be expected to see. A proper test needs Open-Motion n-back
  recordings (`nback_task/`).

## Run

```bash
.venv/bin/python -I workload/fnirs2mw.py public_datasets/fnirs2mw_whole
.venv/bin/python -I workload/plot_fnirs2mw.py public_datasets/fnirs2mw_whole
.venv/bin/python -I workload/physionet_tcd.py public_datasets/physionet_mental_fnirs_tcd_summary/Summary-statistics_MCA.csv
.venv/bin/python -I workload/transfer_openmotion.py public_datasets/fnirs2mw_whole "openmotion data collection/cog vs scroll"
```

## Data

- `public_datasets/fnirs2mw_whole/`: Tufts fNIRS2MW, `band_pass_filtered/whole_data`, 68 qualified
  people, 75 MB, from the [dataset page](https://tufts-hci-lab.github.io/code_and_datasets/fNIRS2MW.html).
  CC-BY-4.0; cite Huang et al., NeurIPS 2021 Datasets & Benchmarks.
- `public_datasets/physionet_mental_fnirs_tcd_summary/`: `TCD_data/Summary-statistics_MCA.csv` from
  [PhysioNet mental-fnirs 1.0](https://www.physionet.org/content/mental-fnirs/1.0/), PhysioNet
  Contributor Review Health Data License 1.5.0.
- `public_datasets/physionet_mental_fnirs/`: the full PhysioNet zip (raw fNIRS + TCD), not used yet.

Downloaded files are data only; scripts here run with `python -I` and take the data folder as an argument.
