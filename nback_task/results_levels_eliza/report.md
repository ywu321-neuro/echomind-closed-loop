# Open-Motion n-back levels report

ELIZA (20261025_190804): 4 task blocks (levels [0, 1, 2, 3]), cameras used l2, l3, l6, l7, r2, r3, r6, r7, too dark: none. Baseline for the trend: 138 s of non-task signal. Rest heart rate 79 bpm.

| block | n-back | moving % | BFI vs baseline (SD) | BVI vs baseline (SD) | BVI vs rest before+after (SD) | BFI vs rest before+after (SD) | heart rate (bpm) | heart rate vs rest (bpm) | heart rate vs rest before+after (bpm) | pulse amplitude vs rest | engagement, gate off | engagement, gate on | windows dropped | rated mental demand |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 0 | 5.54 | -1.20 | -1.37 | nan | nan | 72.07 | -7.10 | nan | 1.23 | 0.38 | 0.35 | 2/5 | 0.00 |
| 2 | 1 | 6.89 | -0.16 | -0.11 | -0.65 | -0.30 | 72.66 | -6.52 | -3.52 | 0.99 | 0.64 | nan | 5/5 | 50.00 |
| 3 | 2 | 2.00 | -0.00 | -1.35 | -1.28 | 0.44 | 74.41 | -4.76 | 2.64 | 0.90 | 0.31 | 0.34 | 2/4 | 70.00 |
| 4 | 3 | 3.68 | -0.47 | -0.63 | -0.92 | -0.01 | 75.00 | -4.17 | -7.18 | 0.95 | 0.57 | 0.56 | 2/5 | 100.00 |

Rank correlation with the n-back level (4 points: 1.0 = rises at every step; cannot be significant on its own):

- moving %: -0.60
- BFI vs baseline (SD): +0.40
- BVI vs baseline (SD): +0.40
- BVI vs rest before+after (SD): -0.50
- BFI vs rest before+after (SD): +0.50
- heart rate (bpm): +1.00
- heart rate vs rest (bpm): +1.00
- heart rate vs rest before+after (bpm): -0.50
- pulse amplitude vs rest: -0.80
- engagement, gate off: +0.00
- engagement, gate on: +0.50
- rated mental demand: +1.00

Signal check, per minute of the scan (the motion model reads an irregular pulse as movement):

| minute | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|---|
| sensor temp (°C) | 54.6 | 66.6 | 69.5 | 71.2 | 72.5 | 73.3 | 73.9 | 74.6 | 75.1 |
| pulse regularity (≈0.45+ when settled) | 0.53 | 0.53 | 0.52 | 0.54 | 0.54 | 0.55 | 0.54 | 0.55 | 0.56 |
| flagged as moving (%) | 3 | 20 | 12 | 14 | 12 | 2 | 20 | 5 | 47 |