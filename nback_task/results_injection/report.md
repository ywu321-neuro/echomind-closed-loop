# Movement-injection test

10 placements x 4 sessions; 2 real movement artifacts per task block; each detected by a motion model that never saw its source person.

Calibrated AUC, high (2/3-back) vs low (0/1-back) windows, mean over placements (0.5 = chance):

| condition | Amy | Eliza | Hazel | Sophie | mean |
|---|---|---|---|---|---|
| clean, filter off | 1.00 | 0.58 | 0.77 | 0.80 | 0.79 |
| clean, filter on | 1.00 | 0.53 | 0.74 | 0.80 | 0.77 |
| movements added, filter off | 0.86 | 0.59 | 0.79 | 0.79 | 0.76 |
| movements added, filter on | 1.00 | 0.50 | 0.76 | 0.79 | 0.76 |

Raw AUC (no direction flip):

| condition | Amy | Eliza | Hazel | Sophie |
|---|---|---|---|---|
| clean, filter off | 1.00 | 0.42 | 0.23 | 0.80 |
| clean, filter on | 1.00 | 0.47 | 0.26 | 0.80 |
| movements added, filter off | 0.86 | 0.41 | 0.21 | 0.79 |
| movements added, filter on | 1.00 | 0.50 | 0.24 | 0.79 |

Added movements caught by the motion check: 100% (body_adjust 100%, head_turn 100%, nod 100%, sneeze 100%, talking 100%, yawn 100%)

Reading shift in the 17 windows per session that contain an added movement (score 0-1; flipped = easy/hard call changes vs the clean recording):

| person | mean shift, filter off | mean shift, filter on | calls flipped, filter off | calls flipped, filter on |
|---|---|---|---|---|
| Amy | 0.194 | 0.019 | 22% | 1% |
| Eliza | 0.170 | 0.024 | 30% | 0% |
| Hazel | 0.115 | 0.035 | 14% | 6% |
| Sophie | 0.045 | 0.022 | 15% | 4% |
| mean | 0.131 | 0.025 | 20% | 3% |