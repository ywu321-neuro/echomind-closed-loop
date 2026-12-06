# Open-Motion n-back levels report

SOPHIE (20261025_174046): 4 task blocks (levels [0, 1, 2, 3]), cameras used l2, l3, l6, l7, r2, r3, r6, r7, too dark: none. Baseline for the trend: 127 s of non-task signal. Rest heart rate 73 bpm.

| block | n-back | moving % | BFI vs baseline (SD) | BVI vs baseline (SD) | BVI vs rest before+after (SD) | BFI vs rest before+after (SD) | heart rate (bpm) | heart rate vs rest (bpm) | heart rate vs rest before+after (bpm) | pulse amplitude vs rest | engagement, gate off | engagement, gate on | windows dropped | rated mental demand |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 0 | 20.64 | 0.23 | -1.68 | nan | nan | 66.50 | -6.15 | nan | 1.02 | 0.30 | nan | 5/5 | 0.00 |
| 2 | 1 | 24.93 | 1.21 | 0.02 | -0.01 | 1.04 | 72.95 | 0.29 | 4.10 | 0.97 | 0.53 | nan | 5/5 | 40.00 |
| 3 | 2 | 17.04 | 1.58 | 0.00 | 0.33 | 1.49 | 80.27 | 7.62 | 4.25 | 0.96 | 0.56 | nan | 4/4 | 60.00 |
| 4 | 3 | 33.43 | 0.97 | 0.25 | -0.11 | 1.01 | 72.95 | 0.29 | -3.52 | 1.08 | 0.59 | nan | 5/5 | 90.00 |

Rank correlation with the n-back level (4 points: 1.0 = rises at every step; cannot be significant on its own):

- moving %: +0.40
- BFI vs baseline (SD): +0.40
- BVI vs baseline (SD): +0.80
- BVI vs rest before+after (SD): -0.50
- BFI vs rest before+after (SD): -0.50
- heart rate (bpm): +0.63
- heart rate vs rest (bpm): +0.63
- heart rate vs rest before+after (bpm): -0.50
- pulse amplitude vs rest: +0.20
- engagement, gate off: +1.00
- rated mental demand: +1.00

Signal check, per minute of the scan (the motion model reads an irregular pulse as movement):

| minute | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---|---|---|---|---|---|---|---|---|---|
| sensor temp (°C) | 56.5 | 68.1 | 70.8 | 72.3 | 73.3 | 74.0 | 74.6 | 75.1 | 75.5 | 75.7 |
| pulse regularity (≈0.45+ when settled) | 0.45 | 0.44 | 0.49 | 0.46 | 0.50 | 0.56 | 0.50 | 0.48 | 0.51 | 0.49 |
| flagged as moving (%) | 15 | 46 | 23 | 40 | 26 | 14 | 41 | 38 | 20 | 60 |