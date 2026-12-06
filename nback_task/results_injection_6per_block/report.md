# Movement-injection test

10 placements x 4 sessions; 6 real movement artifacts per task block; each detected by a motion model that never saw its source person.

Calibrated AUC, high (2/3-back) vs low (0/1-back) windows, mean over placements (0.5 = chance):

| condition | Amy | Eliza | Hazel | Sophie | mean |
|---|---|---|---|---|---|
| clean, filter off | 1.00 | 0.58 | 0.77 | 0.80 | 0.79 |
| clean, filter on | 1.00 | 0.53 | 0.74 | 0.80 | 0.77 |
| movements added, filter off | 0.78 | 0.58 | 0.69 | 0.71 | 0.69 |
| movements added, filter on | 0.76 | 0.48 | 0.81 | 0.71 | 0.69 |

Raw AUC (no direction flip):

| condition | Amy | Eliza | Hazel | Sophie |
|---|---|---|---|---|
| clean, filter off | 1.00 | 0.42 | 0.23 | 0.80 |
| clean, filter on | 1.00 | 0.47 | 0.26 | 0.80 |
| movements added, filter off | 0.78 | 0.42 | 0.31 | 0.71 |
| movements added, filter on | 0.76 | 0.52 | 0.19 | 0.71 |

Added movements caught by the motion check: 100% (body_adjust 100%, head_turn 100%, nod 100%, sneeze 100%, talking 100%, yawn 100%)

Reading shift in the 19 windows per session that contain an added movement (score 0-1; flipped = easy/hard call changes vs the clean recording):

| person | mean shift, filter off | mean shift, filter on | calls flipped, filter off | calls flipped, filter on |
|---|---|---|---|---|
| Amy | 0.349 | 0.075 | 39% | 16% |
| Eliza | 0.262 | 0.066 | 43% | 6% |
| Hazel | 0.249 | 0.075 | 30% | 19% |
| Sophie | 0.113 | 0.055 | 35% | 9% |
| mean | 0.243 | 0.068 | 37% | 12% |