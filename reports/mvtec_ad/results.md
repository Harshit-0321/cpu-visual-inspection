# Held-out evaluation: MVTec AD capsule (real data)

CPU: Intel64 Family 6 Model 154 Stepping 4, GenuineIntel | torch threads: 10 | Python 3.11.9 | Windows-10-10.0.26300-SP0

## Condition: clean

| metric | template | patch | pca | edge | colour | padim | ensemble |
|---|---|---|---|---|---|---|---|
| defect recall (Review or Flag) | 43/109 (39.4%) | 72/109 (66.1%) | 52/109 (47.7%) | 53/109 (48.6%) | 43/109 (39.4%) | 63/109 (57.8%) | 50/109 (45.9%) |
| defect recall (Flag only) | 27/109 (24.8%) | 22/109 (20.2%) | 29/109 (26.6%) | 35/109 (32.1%) | 32/109 (29.4%) | 39/109 (35.8%) | 27/109 (24.8%) |
| good images sent to Review or Flag | 5/23 (21.7%) | 6/23 (26.1%) | 5/23 (21.7%) | 4/23 (17.4%) | 2/23 (8.7%) | 2/23 (8.7%) | 2/23 (8.7%) |
| image AUROC | 0.630 | 0.762 | 0.765 | 0.800 | 0.689 | 0.901 | 0.766 |
| pixel AP (all test images) | 0.218 | 0.228 | 0.311 | 0.194 | 0.314 | 0.469 | 0.298 |
| pixel AP (defective images only) | 0.238 | 0.253 | 0.325 | 0.207 | 0.333 | 0.473 | 0.318 |
| model time, median / p95 ms | 0.6 / 0.9 | 24.5 / 27.5 | 2.3 / 3.0 | 1.0 / 1.2 | 3.0 / 3.5 | 28.8 / 37.7 | 21.9 / 23.1 |
| detector call (preprocess + model), median / p95 ms | 9.0 / 10.8 | 45.0 / 50.4 | 13.8 / 16.7 | 11.2 / 12.9 | 14.0 / 16.6 | 50.0 / 62.1 | 55.8 / 58.2 |

Misses (Pass) per defect type:

| defect | tested | template misses | patch misses | pca misses | edge misses | colour misses | padim misses | ensemble misses |
|---|---|---|---|---|---|---|---|---|
| crack | 23 | 14 | 5 | 9 | 9 | 12 | 6 | 12 |
| faulty_imprint | 22 | 18 | 7 | 16 | 19 | 19 | 17 | 16 |
| poke | 21 | 16 | 8 | 14 | 11 | 17 | 13 | 15 |
| scratch | 23 | 17 | 6 | 18 | 17 | 18 | 10 | 15 |
| squeeze | 20 | 1 | 11 | 0 | 0 | 0 | 0 | 1 |

## Condition: blur_sigma_2

| metric | template | patch | pca | edge | colour | padim | ensemble |
|---|---|---|---|---|---|---|---|
| defect recall (Review or Flag) | 37/109 (33.9%) | 39/109 (35.8%) | 47/109 (43.1%) | 48/109 (44.0%) | 43/109 (39.4%) | 61/109 (56.0%) | 37/109 (33.9%) |
| defect recall (Flag only) | 21/109 (19.3%) | 8/109 (7.3%) | 27/109 (24.8%) | 32/109 (29.4%) | 31/109 (28.4%) | 39/109 (35.8%) | 21/109 (19.3%) |
| good images sent to Review or Flag | 1/23 (4.3%) | 4/23 (17.4%) | 3/23 (13.0%) | 3/23 (13.0%) | 2/23 (8.7%) | 2/23 (8.7%) | 0/23 (0.0%) |
| image AUROC | 0.685 | 0.705 | 0.786 | 0.791 | 0.701 | 0.899 | 0.787 |
| pixel AP (all test images) | 0.222 | 0.185 | 0.321 | 0.185 | 0.317 | 0.462 | 0.277 |
| pixel AP (defective images only) | 0.241 | 0.208 | 0.333 | 0.198 | 0.336 | 0.465 | 0.295 |

Misses (Pass) per defect type:

| defect | tested | template misses | patch misses | pca misses | edge misses | colour misses | padim misses | ensemble misses |
|---|---|---|---|---|---|---|---|---|
| crack | 23 | 15 | 11 | 11 | 10 | 12 | 6 | 13 |
| faulty_imprint | 22 | 19 | 17 | 18 | 20 | 19 | 17 | 19 |
| poke | 21 | 17 | 16 | 14 | 13 | 17 | 13 | 19 |
| scratch | 23 | 20 | 13 | 19 | 18 | 18 | 12 | 20 |
| squeeze | 20 | 1 | 13 | 0 | 0 | 0 | 0 | 1 |

## Condition: darker_0_8

| metric | template | patch | pca | edge | colour | padim | ensemble |
|---|---|---|---|---|---|---|---|
| defect recall (Review or Flag) | 56/109 (51.4%) | 45/109 (41.3%) | 44/109 (40.4%) | 46/109 (42.2%) | 104/109 (95.4%) | 61/109 (56.0%) | 48/109 (44.0%) |
| defect recall (Flag only) | 28/109 (25.7%) | 13/109 (11.9%) | 24/109 (22.0%) | 30/109 (27.5%) | 28/109 (25.7%) | 36/109 (33.0%) | 28/109 (25.7%) |
| good images sent to Review or Flag | 10/23 (43.5%) | 6/23 (26.1%) | 2/23 (8.7%) | 1/23 (4.3%) | 23/23 (100.0%) | 1/23 (4.3%) | 5/23 (21.7%) |
| image AUROC | 0.593 | 0.714 | 0.764 | 0.799 | 0.656 | 0.914 | 0.672 |
| pixel AP (all test images) | 0.141 | 0.206 | 0.294 | 0.186 | 0.219 | 0.466 | 0.221 |
| pixel AP (defective images only) | 0.153 | 0.229 | 0.308 | 0.198 | 0.232 | 0.469 | 0.241 |

Misses (Pass) per defect type:

| defect | tested | template misses | patch misses | pca misses | edge misses | colour misses | padim misses | ensemble misses |
|---|---|---|---|---|---|---|---|---|
| crack | 23 | 8 | 9 | 11 | 10 | 1 | 7 | 12 |
| faulty_imprint | 22 | 12 | 11 | 18 | 20 | 2 | 17 | 15 |
| poke | 21 | 14 | 16 | 16 | 14 | 1 | 13 | 14 |
| scratch | 23 | 16 | 13 | 20 | 19 | 1 | 11 | 17 |
| squeeze | 20 | 3 | 15 | 0 | 0 | 0 | 0 | 3 |

## Condition: brighter_1_2

| metric | template | patch | pca | edge | colour | padim | ensemble |
|---|---|---|---|---|---|---|---|
| defect recall (Review or Flag) | 97/109 (89.0%) | 91/109 (83.5%) | 69/109 (63.3%) | 80/109 (73.4%) | 96/109 (88.1%) | 70/109 (64.2%) | 94/109 (86.2%) |
| defect recall (Flag only) | 33/109 (30.3%) | 46/109 (42.2%) | 39/109 (35.8%) | 42/109 (38.5%) | 42/109 (38.5%) | 44/109 (40.4%) | 33/109 (30.3%) |
| good images sent to Review or Flag | 20/23 (87.0%) | 8/23 (34.8%) | 7/23 (30.4%) | 5/23 (21.7%) | 16/23 (69.6%) | 5/23 (21.7%) | 17/23 (73.9%) |
| image AUROC | 0.661 | 0.791 | 0.789 | 0.833 | 0.739 | 0.892 | 0.685 |
| pixel AP (all test images) | 0.154 | 0.234 | 0.283 | 0.180 | 0.253 | 0.460 | 0.218 |
| pixel AP (defective images only) | 0.166 | 0.257 | 0.296 | 0.192 | 0.263 | 0.464 | 0.237 |

Misses (Pass) per defect type:

| defect | tested | template misses | patch misses | pca misses | edge misses | colour misses | padim misses | ensemble misses |
|---|---|---|---|---|---|---|---|---|
| crack | 23 | 2 | 3 | 6 | 5 | 0 | 4 | 4 |
| faulty_imprint | 22 | 4 | 4 | 11 | 12 | 7 | 16 | 6 |
| poke | 21 | 3 | 4 | 8 | 5 | 2 | 11 | 2 |
| scratch | 23 | 3 | 4 | 15 | 7 | 4 | 8 | 3 |
| squeeze | 20 | 0 | 3 | 0 | 0 | 0 | 0 | 0 |

## Frozen cutoffs

- **template** (template-a569cac6): Review >= 52.53620, Flag >= 70.78996. Review = 90th percentile, Flag = 98th percentile of 44 good validation scores.
- **patch** (patch-7425d340): Review >= 0.66215, Flag >= 0.70401. Review = 90th percentile, Flag = 98th percentile of 44 good validation scores.
- **pca** (pca-d1017a9a): Review >= 22.15582, Flag >= 36.20741. Review = 90th percentile, Flag = 98th percentile of 44 good validation scores.
- **edge** (edge-e5e47686): Review >= 6.13215, Flag >= 10.60046. Review = 90th percentile, Flag = 98th percentile of 44 good validation scores.
- **colour** (colour-2cd04927): Review >= 4.41312, Flag >= 6.10480. Review = 90th percentile, Flag = 98th percentile of 44 good validation scores.
- **padim** (padim-dfc0e8b1): Review >= 24.02597, Flag >= 35.34131. Review = 90th percentile, Flag = 98th percentile of 44 good validation scores.
- **ensemble** (ensemble-59763f82): Review >= 1.06894, Flag >= 1.34745. Review = 90th percentile, Flag = 98th percentile of 44 good validation scores.

## Examples (clean condition)

- template / correct_detection: `test/faulty_imprint/003` (faulty_imprint), score 71.9183, Flag - median-scoring detected defect. Figure: `outputs/mvtec_ad/examples/template_correct_detection.png`
- template / false_alarm: `test/good/014` (good), score 60.8494, Review - highest-scoring good image sent to Review/Flag. Figure: `outputs/mvtec_ad/examples/template_false_alarm.png`
- template / missed_defect: `test/poke/009` (poke), score 25.7170, Pass - lowest-scoring missed defect. Figure: `outputs/mvtec_ad/examples/template_missed_defect.png`
- patch / correct_detection: `test/crack/017` (crack), score 0.6896, Review - median-scoring detected defect. Figure: `outputs/mvtec_ad/examples/patch_correct_detection.png`
- patch / false_alarm: `test/good/020` (good), score 0.7050, Flag - highest-scoring good image sent to Review/Flag. Figure: `outputs/mvtec_ad/examples/patch_false_alarm.png`
- patch / missed_defect: `test/faulty_imprint/004` (faulty_imprint), score 0.5230, Pass - lowest-scoring missed defect. Figure: `outputs/mvtec_ad/examples/patch_missed_defect.png`
- pca / correct_detection: `test/squeeze/005` (squeeze), score 38.0296, Flag - median-scoring detected defect. Figure: `outputs/mvtec_ad/examples/pca_correct_detection.png`
- pca / false_alarm: `test/good/002` (good), score 31.5156, Review - highest-scoring good image sent to Review/Flag. Figure: `outputs/mvtec_ad/examples/pca_false_alarm.png`
- pca / missed_defect: `test/scratch/011` (scratch), score 8.8706, Pass - lowest-scoring missed defect. Figure: `outputs/mvtec_ad/examples/pca_missed_defect.png`
- edge / correct_detection: `test/squeeze/012` (squeeze), score 16.0258, Flag - median-scoring detected defect. Figure: `outputs/mvtec_ad/examples/edge_correct_detection.png`
- edge / false_alarm: `test/good/002` (good), score 8.7340, Review - highest-scoring good image sent to Review/Flag. Figure: `outputs/mvtec_ad/examples/edge_false_alarm.png`
- edge / missed_defect: `test/faulty_imprint/005` (faulty_imprint), score 2.1374, Pass - lowest-scoring missed defect. Figure: `outputs/mvtec_ad/examples/edge_missed_defect.png`
- colour / correct_detection: `test/crack/002` (crack), score 8.1221, Flag - median-scoring detected defect. Figure: `outputs/mvtec_ad/examples/colour_correct_detection.png`
- colour / false_alarm: `test/good/002` (good), score 5.6189, Review - highest-scoring good image sent to Review/Flag. Figure: `outputs/mvtec_ad/examples/colour_false_alarm.png`
- colour / missed_defect: `test/faulty_imprint/007` (faulty_imprint), score 1.4567, Pass - lowest-scoring missed defect. Figure: `outputs/mvtec_ad/examples/colour_missed_defect.png`
- padim / correct_detection: `test/poke/011` (poke), score 40.5988, Flag - median-scoring detected defect. Figure: `outputs/mvtec_ad/examples/padim_correct_detection.png`
- padim / false_alarm: `test/good/002` (good), score 31.4656, Review - highest-scoring good image sent to Review/Flag. Figure: `outputs/mvtec_ad/examples/padim_false_alarm.png`
- padim / missed_defect: `test/faulty_imprint/019` (faulty_imprint), score 11.2655, Pass - lowest-scoring missed defect. Figure: `outputs/mvtec_ad/examples/padim_missed_defect.png`
- ensemble / correct_detection: `test/crack/019` (crack), score 1.3583, Flag - median-scoring detected defect. Figure: `outputs/mvtec_ad/examples/ensemble_correct_detection.png`
- ensemble / false_alarm: `test/good/014` (good), score 1.1582, Review - highest-scoring good image sent to Review/Flag. Figure: `outputs/mvtec_ad/examples/ensemble_false_alarm.png`
- ensemble / missed_defect: `test/faulty_imprint/004` (faulty_imprint), score 0.7898, Pass - lowest-scoring missed defect. Figure: `outputs/mvtec_ad/examples/ensemble_missed_defect.png`

Timing boundaries: decode_ms = file read + decode; preprocess_ms = foreground mask + crop + resize; model_ms = difference map or CNN features + nearest-neighbour search + image score; total_ms = preprocess_ms + model_ms (detector call). Warm-up images not timed.
