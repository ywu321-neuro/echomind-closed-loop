# Open-Motion n-back levels report

HAZEL (20261025_180038): 4 task blocks (levels [0, 1, 2, 3]), cameras used l2, l3, l6, l7, r2, r3, r6, r7, too dark: none. Baseline for the trend: 120 s of non-task signal. Rest heart rate 56 bpm.

| block | n-back | moving % | BFI vs baseline (SD) | BVI vs baseline (SD) | BVI vs rest before+after (SD) | BFI vs rest before+after (SD) | heart rate (bpm) | heart rate vs rest (bpm) | heart rate vs rest before+after (bpm) | pulse amplitude vs rest | engagement, gate off | engagement, gate on | windows dropped | rated mental demand |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 0 | 0.96 | 0.76 | 0.95 | nan | nan | 55.66 | -0.29 | nan | 1.07 | 0.64 | 0.64 | 0/5 | 0.00 |
| 2 | 1 | 10.96 | 0.17 | 0.82 | 0.92 | 0.44 | 55.37 | -0.59 | 1.03 | 1.05 | 0.58 | nan | 5/5 | 30.00 |
| 3 | 2 | 1.32 | 0.92 | 0.21 | -0.63 | 0.59 | 58.01 | 2.05 | 2.78 | 0.92 | 0.47 | 0.46 | 1/4 | 60.00 |
| 4 | 3 | 6.86 | 0.99 | 0.43 | 0.50 | 0.62 | 56.84 | 0.88 | -0.73 | 0.83 | 0.44 | 0.38 | 4/5 | 80.00 |

Rank correlation with the n-back level (4 points: 1.0 = rises at every step; cannot be significant on its own):

- moving %: +0.40
- BFI vs baseline (SD): +0.80
- BVI vs baseline (SD): -0.80
- BVI vs rest before+after (SD): -0.50
- BFI vs rest before+after (SD): +1.00
- heart rate (bpm): +0.60
- heart rate vs rest (bpm): +0.60
- heart rate vs rest before+after (bpm): -0.50
- pulse amplitude vs rest: -1.00
- engagement, gate off: -1.00
- engagement, gate on: -1.00
- rated mental demand: +1.00

Signal check, per minute of the scan (the motion model reads an irregular pulse as movement):

| minute | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|---|
| sensor temp (°C) | 56.8 | 68.6 | 71.2 | 72.6 | 73.6 | 74.4 | 75.0 | 75.5 | 75.9 |
| pulse regularity (≈0.45+ when settled) | 0.46 | 0.46 | 0.43 | 0.46 | 0.44 | 0.47 | 0.46 | 0.46 | 0.44 |
| flagged as moving (%) | 0 | 14 | 35 | 12 | 31 | 2 | 20 | 8 | 46 |