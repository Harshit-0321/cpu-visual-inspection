# Photo-quality gate

Reference from 175 fit images: sharpness min 6.6, background brightness 196.0-230.0. Retake if sharpness < 0.6 x min, or brightness outside the range +/- 10%.

| images | good photos asked to retake | defect photos asked to retake | reasons |
|---|---|---|---|
| validation (good) | 0/44 (0.0%) | n/a | none |
| test / clean | 0/23 (0.0%) | 0/109 (0.0%) | none |
| test / blur_sigma_2 | 23/23 (100.0%) | 109/109 (100.0%) | Photo looks blurry: 132 |
| test / darker_0_8 | 23/23 (100.0%) | 109/109 (100.0%) | Photo is darker than the calibration photos: 132 |
| test / brighter_1_2 | 3/23 (13.0%) | 5/109 (4.6%) | Photo is brighter than the calibration photos: 8 |
