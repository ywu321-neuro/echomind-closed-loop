# Open-Motion n-back levels report

AMY (20261025_171835): 4 task blocks (levels [0, 1, 2, 3]), cameras used l2, l3, l6, l7, r2, r3, r6, r7, too dark: none. Baseline for the trend: 88 s of non-task signal. Rest heart rate 77 bpm.

| block | n-back | moving % | BFI vs baseline (SD) | BVI vs baseline (SD) | BVI vs rest before+after (SD) | BFI vs rest before+after (SD) | heart rate (bpm) | heart rate vs rest (bpm) | heart rate vs rest before+after (bpm) | pulse amplitude vs rest | engagement, gate off | engagement, gate on | windows dropped | rated mental demand |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 0 | 66.00 | 0.57 | -0.09 | nan | nan | 77.05 | 0.29 | nan | 0.94 | 0.29 | nan | 5/5 | 0.00 |
| 2 | 1 | 47.25 | -0.52 | 0.01 | 0.00 | -0.23 | 82.62 | 5.86 | 6.15 | 0.82 | 0.34 | nan | 4/4 | 30.00 |
| 3 | 2 | 31.61 | 0.32 | 1.13 | 0.79 | 0.01 | 84.08 | 7.32 | 5.42 | 0.92 | 0.73 | nan | 4/4 | 80.00 |
| 4 | 3 | 10.39 | 0.49 | 1.28 | 1.05 | -0.03 | 77.34 | 0.59 | 0.29 | 0.83 | 0.76 | 0.76 | 4/5 | 90.00 |

Rank correlation with the n-back level (4 points: 1.0 = rises at every step; cannot be significant on its own):

- moving %: -1.00
- BFI vs baseline (SD): -0.20
- BVI vs baseline (SD): +1.00
- BVI vs rest before+after (SD): +1.00
- BFI vs rest before+after (SD): +0.50
- heart rate (bpm): +0.40
- heart rate vs rest (bpm): +0.40
- heart rate vs rest before+after (bpm): -1.00
- pulse amplitude vs rest: -0.40
- engagement, gate off: +1.00
- rated mental demand: +1.00

Signal check, per minute of the scan (the motion model reads an irregular pulse as movement):

| minute | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---|---|---|---|---|---|---|---|---|---|
| sensor temp (°C) | 57.7 | 68.0 | 70.5 | 72.0 | 73.0 | 73.8 | 74.5 | 75.0 | 75.4 | 75.6 |
| pulse regularity (≈0.45+ when settled) | 0.22 | 0.28 | 0.31 | 0.35 | 0.45 | 0.45 | 0.41 | 0.48 | 0.38 | 0.18 |
| flagged as moving (%) | 53 | 69 | 56 | 57 | 41 | 30 | 51 | 12 | 54 | 100 |