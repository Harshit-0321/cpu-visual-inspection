# Portfolio handout: CPU-First Visual Inspection for Manufacturing

*Drafts only. Nothing here has been posted. Numbers marked ✅ were measured on the real MVTec AD capsule test set
(2026-12-15, cloud Xeon CPU). Laptop timings were measured on your own laptop on 2026-12-15/16. Section 6 covers version 2 (seven methods, photo-quality gate).*

---

## 1. 90-second demo outline

| time | show | say |
|---|---|---|
| 0:00–0:15 | README diagram | "Factories have plenty of good parts and very few labelled defects. So I built an anomaly detector that learns what *good* looks like and runs on a laptop CPU." |
| 0:15–0:35 | Streamlit: upload `test/squeeze/000.png`, template detector | "One photo in. The app crops the capsule, compares it with a median reference image and gives a score, a heatmap and Pass / Review / Flag." |
| 0:35–0:55 | Switch to the MobileNet patch detector, upload a crack image | "Method B uses a pretrained MobileNetV3-Small. Fitting only stores 5,000 normal patch features, and every patch is compared with its nearest normal one. Here the crack lights up." |
| 0:55–1:10 | Click *Confirmed defect* → *Review saved* → history table | "The reviewer's verdict goes to MySQL, separately from the model's recommendation, so I can measure overrides per model version." |
| 1:10–1:30 | README results table | "On the held-out test set the patch model caught 72 of 109 defects against 43 for OpenCV, with AUROC 0.76 against 0.63. OpenCV is about 2× faster and catches squeezes better. 22–26% of good capsules still go to review, which is the next thing I'd fix." |

Backup if the live demo fails: `outputs/mvtec_ad/examples/*.png` and `reports/mvtec_ad/results.md`.

---

## 2. LinkedIn post (draft)

> I built a CPU-only visual inspection prototype for manufacturing as part of my MSc AI at the University of Surrey. 🔍
>
> The problem: factories have thousands of good parts and only a handful of labelled defects. So instead of a classifier, I used **anomaly detection**: learn what "good" looks like, then flag anything unusual.
>
> I compared two detectors on the MVTec AD *capsule* benchmark:
> • an OpenCV template baseline (median reference image + pixel difference)
> • a PatchCore-inspired detector using a pretrained MobileNetV3-Small and a 5,000-patch memory bank
>
> On 132 held-out test images, with thresholds frozen on validation data first:
> ✅ the MobileNet detector sent 72/109 defects to review (OpenCV: 43/109), image AUROC 0.76 vs 0.63
> ✅ OpenCV was ~2× faster and better at squeezed capsules (1 miss vs 11)
> ⚠️ about a quarter of good capsules were still sent to review, so there is plenty left to improve
>
> It includes a FastAPI service, a Streamlit reviewer screen and MySQL review history. Everything runs locally on a laptop CPU at about 37–50 ms per image for the deep models.
>
> What I learned: honest evaluation (no test-set tuning), heatmap checks and failure analysis taught me more than the headline number.
>
> Code: `[GitHub link]` · Data: MVTec AD (CC BY-NC-SA 4.0)
> #ComputerVision #AnomalyDetection #MachineLearning #MLOps #Manufacturing

---

## 3. CV bullet template

- Built a CPU-only visual inspection prototype (Python, OpenCV, PyTorch, scikit-learn, FastAPI, Streamlit, MySQL) comparing an OpenCV template baseline with a PatchCore-inspired MobileNetV3-Small detector on MVTec AD capsule. The detector reached image AUROC 0.76 vs 0.63 and sent 72/109 vs 43/109 held-out defects to review, at about 37 ms per image on a laptop CPU.
- **Version 2 option:** Extended it to seven CPU detectors (OpenCV template, PCA, Sobel edge, Lab colour, PatchCore-style, PaDiM-style multi-layer MobileNetV3, ensemble) plus a blur/brightness photo-quality gate, all evaluated on one frozen protocol. The PaDiM-style model raised image AUROC from 0.76 to 0.90 and pixel AP from 0.23 to 0.47 while cutting good-part false alarms from 6/23 to 2/23, at about 50 ms per image on a laptop CPU.
- Designed a leakage-safe evaluation: seeded 80/20 fit/validation split, thresholds frozen in git before testing, pixel-level AP at mask resolution, blur and brightness stress tests, and documented failure cases.

---

## 4. Interview questions with sample answers

**Q1. Why anomaly detection instead of a defect classifier?**
Defects are rare and varied. The MVTec capsule training set has 219 good images and *no* defect images. A classifier needs examples of every
defect type, while anomaly detection only needs good parts, which a factory produces every day. The trade-off: it flags anything unusual,
including harmless variation like the logo rotating, so it suits a *review* workflow better than automatic rejection.

**Q2. How does the OpenCV baseline work?**
Crop each capsule the same way, convert to grey and resize to 256 × 256. The pixel-wise median of 175 good crops is the reference. For a new image I take
the absolute difference, blur it 3 × 3, and average the top 1% of pixels inside the capsule mask. It's fast (0.5 ms model step) and
explainable, but any misalignment or normal print variation also shows up as a difference.

**Q3. How does the MobileNet detector work?**
The CNN is pretrained and frozen. I take the output of `features[3]`, a 24 × 32 × 32 map, so each of 1,024 positions is a 24-number description
of a 31 × 31 px area. I L2-normalise those vectors, keep 5,000 random ones from good fit images as a memory bank, and at test time score each
patch by its Euclidean distance to the nearest bank patch. The image score is the mean of the top 1% of patch distances.
It is "PatchCore-inspired": PatchCore uses a bigger backbone, two layers, local averaging and a coreset instead of random sampling.

**Q4. Why MobileNetV3-Small?**
It is built for CPUs and phones: about 10 MB of weights, and I only run its first four blocks, which takes about 13 ms here. Early layers capture
texture and edges, which is what scratches and pokes change. The cost is weaker features than a WideResNet, which is why my AUROC (0.76)
is far below published PatchCore numbers (around 0.98). That gap is a deliberate speed and hardware trade-off that I can measure and discuss.

**Q5. How did you prevent data leakage?**
Fitting used only the 175 "fit" images. Cutoffs and preprocessing checks used only the 44 "validation" images. Both came from `train/good`
with seed 42, saved in `splits.csv`. The crop size came from fit images only. I committed the frozen settings and cutoffs to git before the first
test run, so there's a timestamped record that I didn't tune on test. The per-defect AUROCs I quote were computed afterwards for analysis only.

**Q6. How do thresholds change recall and workload?**
The Review cutoff is the 90th percentile of good validation scores, so by design about 10% of good parts go to a human. Lower it and you
catch more defects but reviewers see more good parts. On test the patch model caught 66% of defects but sent 6 of 23 good capsules
(26%) to review, more than designed, because 44 validation images is a small basis for a 90th or 98th percentile. In a factory I'd
choose the cutoff from the cost of a missed defect versus the cost of a reviewer minute.

**Q7. How did you check the heatmaps are meaningful?**
Three ways. (1) A sanity test: I drew a synthetic scratch on a validation image. Both scores went up and the hottest pixels sat on the
line. The template still said Pass, which was a useful warning. (2) Pixel-level average precision against the ground-truth masks, after
mapping each map back to the original 1000 × 1000 coordinates with the stored crop transform. (3) Looking at specific successes and failures with
the mask outline drawn on. I also fixed the colour range per method so heatmaps are comparable between images.

**Q8. What failed?**
Missing print (`faulty_imprint/004`): every patch looks like plain orange body, so a local method can't tell that something is *absent*.
Template on dark pokes: dark damage on a black cap barely changes grey levels (poke AUROC 0.47). False alarms came from the seam and end
cap shifting a few pixels (template) and the logo in an unusual position (patch). I also caught my own bug: the memory bank used a tighter
mask than scoring, so edge patches had no normal neighbours and lit up on good images. I fixed it before calibrating.

**Q9. How would you validate this in a real factory?**
Fixed camera, lighting and jig first. Then a shadow-mode trial: run on hundreds or thousands of production parts while inspectors work as
normal, record both, and measure defect recall and review workload with confidence intervals. Track the reviewer override rate per model version
(the database already stores both), monitor score drift, and recalibrate when lighting or supplier changes. Only after that would I
consider automatic rejection for the Flag band.

**Q10. What would you do next?**
Measure ONNX Runtime and OpenVINO against PyTorch on the laptop, choose a coreset or multi-layer features on validation data, combine both
detectors, and test a second product (e.g. MVTec `pill`) to see whether the settings generalise.

---

## 5. Numbers to memorise

| | Template | MobileNet patch |
|---|---|---|
| Defects sent to Review or Flag | 43/109 ✅ | 72/109 ✅ |
| Good sent to Review or Flag | 5/23 ✅ | 6/23 ✅ |
| Image AUROC | 0.630 ✅ | 0.762 ✅ |
| Pixel AP | 0.218 ✅ | 0.228 ✅ |
| Detector call median (cloud Xeon) | 10.3 ms ✅ | 23.2 ms ✅ |
| Detector call median (your laptop) | 10.9 ms ✅ | 36.6 ms ✅ |

---

## 6. Version 2: more methods (2026-12-16, measured on your laptop)

| | Template | Patch | PCA | Edge | Colour | PaDiM | Ensemble |
|---|---|---|---|---|---|---|---|
| Image AUROC | 0.630 | 0.762 | 0.765 | 0.800 | 0.689 | **0.901** ✅ | 0.766 |
| Defects sent to Review or Flag | 43/109 | **72/109** | 52/109 | 53/109 | 43/109 | 63/109 ✅ | 50/109 |
| Good sent to Review or Flag | 5/23 | 6/23 | 5/23 | 4/23 | 2/23 | **2/23** ✅ | 2/23 |
| Pixel AP | 0.218 | 0.228 | 0.311 | 0.194 | 0.314 | **0.469** ✅ | 0.298 |
| Squeeze misses (of 20) | 1 | 11 | 0 | 0 | 0 | **0** ✅ | 1 |
| Detector call median | 9 ms | 45 ms | 14 ms | 11 ms | 14 ms | 50 ms | 56 ms |

Photo-quality gate: 0/44 validation and 0/132 clean test photos asked to retake; 132/132 blurred and 132/132 darkened photos caught; only 8/132 brighter photos caught.

**Q. Your first model missed faint scratches. What did you do about it?**
I treated it as two problems. First, the photo: I added a quality gate that checks sharpness and lighting against the calibration photos and
asks for a retake instead of giving a confident Pass. It caught every blurred and darkened test photo without rejecting a single clean one.
Second, the model: I added five detectors behind the same interface and evaluated them on the same frozen protocol. A PaDiM-style model that
combines three depths of MobileNetV3 (fine texture up to larger shapes) raised AUROC from 0.76 to 0.90 and halved scratch misses compared with OpenCV.

**Q. Why did PaDiM beat the patch-memory model?**
The capsule is aligned, so each grid cell always shows the same part of the capsule. PaDiM learns a separate "normal" distribution per cell,
so a logo in the wrong place is unusual even though logos are normal somewhere else. The memory bank only asks "has any normal patch looked like
this?", which is why it missed squeezes. PaDiM also uses earlier layers, which keep finer detail.

**Q. Is PaDiM strictly better?**
No. At its cutoff it caught 63 defects versus 72 for the patch model, and it is weak on missing print (17 of 22 missed). It sends far fewer good
parts to review (2 vs 6 of 23). Which is better depends on what a missed defect costs compared with a human check.

**Q. Did the ensemble help?**
Not as I built it. Each member's score was divided by its own cutoff and the maximum was recalibrated, which raised the combined cutoff and
lowered recall to 50/109. I report it as a negative result. The next thing to try is "Review if either member is above its own cutoff".

**Q. Isn't adding methods after seeing the test results a form of leakage?**
Partly, and I say so. The settings were fixed before the test run and nothing was tuned on test scores, but the choice of what to try was
influenced by earlier failures. The honest next step is to confirm the ranking on a second MVTec category the models have never been tested on.
