# CPU-First Visual Inspection for Manufacturing

A local prototype that inspects **one photo of one capsule**. It highlights unusual regions on the capsule, gives the photo an
**anomaly score** and recommends **Pass, Review or Flag**. A human reviewer then records **Good, Confirmed defect or Unsure**.
Everything runs on a laptop CPU: no GPU, no cloud, and no paid libraries.

The benchmark uses the `capsule` category of **MVTec AD**, with test defect types `crack`, `faulty_imprint`, `poke`, `scratch` and `squeeze`.
Two detectors share one interface:

| | Method A: OpenCV template baseline | Method B: PatchCore-inspired detector using MobileNetV3-Small |
|---|---|---|
| "Fitting" | pixel-wise median of good crops → reference image | pretrained CNN features of good crops → memory bank of 5,000 normal patch vectors |
| Inspection | \|crop − reference\|, 3×3 blur | distance from each patch to its nearest normal patch |
| Image score | mean of top 1% of pixels inside the capsule | mean of top 1% of patches inside the capsule |

> Status: all results below come from the **real MVTec AD capsule data** and were measured on 2026-12-15 on a cloud
> Intel Xeon @ 2.10 GHz (4 threads). Rerun `evaluate` on your own laptop to get your own timing numbers.

---

## Screenshots

**Inspection page.** One capsule photo gets an anomaly heatmap, a score against the Review and Flag limits, and a Pass, Review or Flag recommendation.

![Inspection page](docs/images/ui_inspection.jpg)

**Compare models.** The same image run through all seven detectors, with score, limits, result and time per model.

![Compare models](docs/images/ui_compare_models.jpg)

**Benchmark table.** AUROC, defects caught, good parts held back, pixel AP and median CPU time for each model on the MVTec AD capsule test set.

![Models benchmark](docs/images/ui_models_benchmark.jpg)

**Example detections from the PaDiM-style model** (left: photo with the annotated defect outlined in green; right: heatmap). The first is a correct detection of a poke defect; the other two show a false alarm and a missed defect, discussed in section 4.4.

![Correct detection](docs/images/padim_correct_detection.jpg)
![False alarm](docs/images/padim_false_alarm.jpg)
![Missed defect](docs/images/padim_missed_defect.jpg)

*The images above are screenshots and figures made from MVTec AD capsule photos (© MVTec Software GmbH, CC BY-NC-SA 4.0). They are shared here for non-commercial, educational purposes with attribution. The rest of the dataset is not included.*

---

## 1. How it works, from upload to review

```
 photo upload (Streamlit)
        │  HTTP multipart
        ▼
 FastAPI POST /inspect ── validate & decode file ──► "Could not read this file as an image" (HTTP 422)
        │
        ▼
 Preprocess (shared): Otsu foreground mask → 960×440 crop centred on the capsule → resize 256×256
        │                (the crop box is remembered so the heatmap can be mapped back)
        ▼
 Detector A or B → raw anomaly map (256×256 or 32×32) + image score + timings
        │
        ▼
 Cutoffs frozen from validation images:  score < Review → Pass | Review ≤ score < Flag → Review | score ≥ Flag → Flag
        │
        ▼
 Heatmap mapped back to the original 1000×1000 photo (fixed colour range per method)
        │
        ├──► MySQL `inspections` (id, time, detector version, score, recommendation, latency)
        ▼
 Streamlit shows photo | heatmap, score, recommendation, model, time
        │
        ▼
 Reviewer chooses Good / Confirmed defect / Unsure → POST /reviews → MySQL `reviews`
        → "Review saved" is shown only after the database confirms the row
```

The **score measures unusual appearance**, not "defect probability". The model's recommendation and the reviewer's verdict are stored
in **separate tables**, so you can later measure how often reviewers overrule the model.

---

## 2. Setup on Windows (PowerShell, from the repository root)

### 2.1 Get the data (one time)

1. Open the official page <https://www.mvtec.com/company/research/datasets/mvtec-ad>, go to *Downloads* and read the licence.
   MVTec AD is licensed under **CC BY-NC-SA 4.0**. That means non-commercial use only, give attribution, and share derivatives
   under the same licence. If you use it, cite Bergmann et al., CVPR 2019.
2. Download **Capsule** (`capsule.tar.xz`, about 385 MB) and extract it, for example to `C:\data\mvtec_anomaly_detection\capsule\...`.
   Windows 10/11 can extract it with `tar -xf capsule.tar.xz -C C:\data\mvtec_anomaly_detection`.
3. Keep the images **out of git**. `.gitignore` already excludes `data/`, `*.tar.xz` and every generated image.

### 2.2 Environment

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
# If activation is blocked: Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
python -m pip install --upgrade pip
pip install torch==2.15.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
Copy-Item .env.example .env      # then edit .env (MySQL password, MVTEC_ROOT)
```

The first run of Method B downloads the pretrained MobileNetV3-Small weights (about 10 MB) from download.pytorch.org into
`%USERPROFILE%\.cache\torch`. After that, everything runs offline.

### 2.3 Run the pipeline

```powershell
$DATA = "C:\data\mvtec_anomaly_detection"          # folder that contains 'capsule'

python -m inspection inspect-data   --data-root $DATA   # counts, mask checks, previews, artifacts\mvtec_ad\splits.csv
python -m inspection fit            --data-root $DATA --method both    # reference image + memory bank (fit images only)
python -m inspection calibrate      --data-root $DATA --method both    # cutoffs from validation images, then frozen
python -m inspection sanity-scratch --data-root $DATA --method both    # good image vs. same image with a drawn scratch
python -m inspection evaluate       --data-root $DATA --method both    # official test split + stress tests
python -m inspection describe-features                                 # MobileNet feature-map shape & receptive field
python -m pytest                                                       # 17 tests (MySQL test is skipped if no DB)

# Version 2: all seven methods (template, patch, pca, edge, colour, padim, ensemble) + photo-quality gate
python -m inspection fit            --data-root $DATA --method all
python -m inspection calibrate      --data-root $DATA --method all
python -m inspection evaluate       --data-root $DATA --method all
python -m inspection quality-check  --data-root $DATA
```

Results are written to `reports\mvtec_ad\` (tables, CSV and JSON, small enough to commit) and `outputs\mvtec_ad\` (preview grids, heatmaps and
example figures, derived from dataset images; only a small selection is committed under `docs/images/`).

**No dataset? Workflow check with synthetic data:**

```powershell
python -m inspection make-synthetic --out data\synthetic
python -m inspection inspect-data --data-root data\synthetic
# ...same fit / calibrate / evaluate commands with --data-root data\synthetic
```

Synthetic outputs go to `artifacts\synthetic\` and `reports\synthetic\` and are labelled **SYNTHETIC** in every report. They are not benchmark results.

### 2.4 MySQL (review history)

Install MySQL Community Server 8.x, then:

```powershell
# edit sql\setup_database.sql: replace CHANGE_ME with your password (same value as MYSQL_PASSWORD in .env)
Get-Content sql\setup_database.sql | mysql -u root -p
python -m inspection init-db          # creates the inspections and reviews tables from sql\schema.sql
```

### 2.5 Start the app (two PowerShell windows, both with the venv activated)

```powershell
uvicorn api.main:app --host 127.0.0.1 --port 8000
```

```powershell
streamlit run app\streamlit_app.py
```

**Web app (recommended):** with only the API running, open <http://127.0.0.1:8000>. It is a plain HTML/CSS/JS front end in `web/`, served by
FastAPI, with Inspection, Results log and Models pages. Inspection uses the PaDiM-style model (best overall); the other six are under
"Advanced: compare models", which runs all of them on the same image side by side. It also shows the photo-quality warning. The Streamlit screen below still works.

Open <http://localhost:8501>. API docs are at <http://127.0.0.1:8000/docs>. If MySQL is not running, inspection still works and the history panel
shows "History is unavailable". Optional: `python scripts\bench_api.py --images $DATA\capsule\test\good` measures end-to-end request time.

---

## 3. Backend walkthrough

### 3.1 Data and leakage control (`inspection/data.py`, `inspect_data.py`)
- `discover()` walks `train/` and `test/`. Folder names and counts are read from disk, not hard-coded.
- `make_splits()` shuffles the 219 `train/good` file names with `numpy.random.default_rng(42)`, giving **175 fit** and **44 validation** images.
  The 132 official test images are never used for fitting or cutoffs. The assignment is saved in `artifacts/mvtec_ad/splits.csv` (committed).
- The crop size (960 × 440) was chosen from capsule bounding boxes measured on **fit images only** (width 851–887 px, height 293–309 px).
- Settings and cutoffs were committed in git *before* the first test-set evaluation (`reports/mvtec_ad/frozen/`).

### 3.2 Shared preprocessing (`inspection/preprocess.py`)
1. Otsu threshold on a 256-px grey copy → largest blob → capsule mask. The capsule is darker than the light background, and the mask was plausible on 100% of fit images.
2. A 960 × 440 box centred on the capsule's bounding box, resized to 256 × 256. A `CropTransform` stores `x0, y0, crop_w, crop_h`.
3. `CropTransform.to_original()` resizes any map back to 960 × 440 and pastes it at `(x0, y0)` into a 1000 × 1000 canvas. That puts it in the same coordinates as the ground-truth masks.
4. Scoring region = (this capsule's mask ∪ the reference capsule mask), dilated by 7 px. The union keeps a squeezed outline inside the region.

### 3.3 Method A: template (`inspection/detectors/template.py`)
Good images → grey 256 × 256 crops → **pixel-wise median** = reference (`artifacts/mvtec_ad/models/template/reference.png`).
New image → same preparation → `|gray − reference|` → 3 × 3 Gaussian blur → mean of the top 1% of pixels in the scoring region.

### 3.4 Method B: PatchCore-inspired detector using MobileNetV3-Small (`inspection/detectors/patch.py`)
- The network is **pretrained on ImageNet and is never trained here**. "Fitting" only builds a memory bank of normal patch features.
- Input: 256 × 256 RGB crop with ImageNet mean/std normalisation, CPU, `eval()` mode, `torch.inference_mode()`.
- Feature layer: output of `model.features[3]`, **verified shape 24 × 32 × 32** (`reports/feature_map.txt`). Each grid step is 8 input pixels.
  The measured receptive field of one cell is **31 × 31 input pixels**, matching the theory for strides 2, 2, 2, 1. Block `features[1]` contains
  squeeze-and-excitation, which adds a weak global influence. On the original photo one step is ≈ 30 px horizontally and ≈ 14 px vertically.
- Each of the 32 × 32 positions becomes a 24-d vector and is L2-normalised. Patches from the scoring regions of the 175 fit images
  (116,286 candidates) are randomly subsampled with seed 42 to a **5,000-patch memory bank** (`memory_bank.npy`).
- Inspection: `NearestNeighbors(n_neighbors=1, metric="euclidean")`. Each patch's distance to its closest normal patch fills a 32 × 32 anomaly map.
  Image score = mean of the top 1% of valid patches (at least one).
- **Why a scratch scores higher than a smooth or printed patch.** Smooth orange body and the printed "500" occur on every good capsule, so the bank holds
  many close matches and the distance is small. A thin bright line at a new angle produces a feature combination (edge orientation and contrast)
  that no normal patch has, so even its nearest neighbour is far away.
- Saved with it: feature layer, input size, bank size, seed, preprocessing and cutoffs (`model_config.json`). The `version` field (e.g. `patch-8a3d6172`) is a hash of all of these and is stored with every inspection.

### 3.5 Decisions (`inspection/scoring.py`)
For each detector separately: Review cutoff = 90th percentile and Flag cutoff = 98th percentile of the 44 **good validation** scores. If the two cutoffs are within
0.1% of each other, Flag is dropped and the note says why (that did not happen here). The fixed heatmap colour range per method is
[0, largest map value seen on any validation image], so red means "hotter than anything seen on a good validation capsule".

---

## 4. Results on the real MVTec AD capsule test set

Test set: 132 images (23 good, 109 defective), the same images for both methods, with cutoffs frozen beforehand. Full tables: `reports/mvtec_ad/results.md`,
per-image rows: `reports/mvtec_ad/results_per_image.csv`.

### 4.1 Clean test images

| metric | Template (A) | MobileNet patch (B) |
|---|---|---|
| Defect recall, Review or Flag | 43/109 (39.4%) | **72/109 (66.1%)** |
| Defect recall, Flag only | **27/109 (24.8%)** | 22/109 (20.2%) |
| Good images sent to Review or Flag | **5/23 (21.7%)** | 6/23 (26.1%) |
| Image AUROC | 0.630 | **0.762** |
| Pixel AP (all 132 test images) | 0.218 | **0.228** |
| Model step, median / p95 | **0.5 / 0.7 ms** | 13.5 / 18.3 ms |
| Detector call (preprocess + model), median / p95 | **10.3 / 12.5 ms** | 23.2 / 28.4 ms |
| API request (decode + inspect + heatmap PNG), median / p95, 20 requests | 104.6 / 113.4 ms | 115.9 / 122.7 ms |

Misses (recommended Pass) per defect type:

| defect | tested | Template misses | Patch misses |
|---|---|---|---|
| crack | 23 | 14 | **5** |
| faulty_imprint | 22 | 18 | **7** |
| poke | 21 | 16 | **8** |
| scratch | 23 | 17 | **6** |
| squeeze | 20 | **1** | 11 |

**Pixel AP** is computed at the masks' own 1000 × 1000 resolution over every pixel of every test image. Good images contribute only negative
pixels, so false heat on good capsules lowers precision. Pixels outside the crop or the scoring region get the map's minimum value. The metric uses a
streaming 20,000-bin histogram so it fits in laptop memory, and it matches scikit-learn's `average_precision_score` (see `tests/test_core.py`).
Restricted to defective images only, pixel AP is 0.238 (A) and 0.253 (B).

**Timing boundaries:** *model step* = difference map, or CNN features + nearest-neighbour search + image score. *Detector call* adds foreground
mask, crop and resize. File decoding (about 33 ms for a 1000 × 1000 PNG) is measured separately. Three warm-up images are not timed.
*API request* is measured inside FastAPI from receipt of the upload to the response, including heatmap overlay and PNG encoding.
Measured on an Intel Xeon @ 2.10 GHz cloud CPU with 4 PyTorch threads, **not** on the target laptop.

### 4.2 Controlled stress tests (fixed in the config before evaluation; same images)

| condition | Template recall R/F | Template good→R/F | Template AUROC | Patch recall R/F | Patch good→R/F | Patch AUROC |
|---|---|---|---|---|---|---|
| clean | 43/109 | 5/23 | 0.630 | 72/109 | 6/23 | 0.762 |
| Gaussian blur σ = 2 px | 37/109 | 1/23 | 0.685 | 39/109 | 4/23 | 0.705 |
| brightness × 0.8 | 56/109 | 10/23 | 0.593 | 45/109 | 6/23 | 0.714 |
| brightness × 1.2 | 97/109 | 20/23 | 0.661 | 91/109 | 8/23 | 0.791 |

Read stress results through AUROC *and* the good-image alarm rate together. Brighter photos raise everyone's score, so "recall" rises,
but the template then sends 20 of 23 good capsules to review. The cutoffs belong to the lighting they were calibrated under.

### 4.3 Where OpenCV wins, and the trade-off
- **Speed:** the template's model step is about 25× faster (0.5 vs 13.5 ms). Per detector call it is about 2× faster, because preprocessing dominates.
- **Squeeze:** template misses 1/20, patch misses 11/20. A squeeze changes the **outline**, and a whole-image pixel comparison sees that immediately.
  A 31 × 31 px patch of a squeezed edge still looks locally like some normal curved edge.
- **Flag-only recall** is slightly higher for the template (27 vs 22).
- The patch detector is better at small surface defects: crack, poke, scratch and faulty imprint. Its AUROC is also more stable under lighting changes.
  A practical system could run both and send an image to review if *either* is unusual. That idea is untested here, so it stays a hypothesis.

### 4.4 Failure analysis (figures: `outputs/mvtec_ad/examples/`)

| example | what happened | where the evidence points |
|---|---|---|
| Template, false alarm `test/good/014` (score 60.8, Review) | Heat along the left end cap and the black/orange seam | The seam and end positions vary by a few pixels between capsules. A per-pixel difference turns that into bright edges. **Hypothesis:** better sub-pixel alignment, or scoring away from edges, would cut these alarms but could also hide squeeze defects. |
| Template, missed `test/poke/009` (25.7, Pass) | Two small pokes on the **black** cap, almost no heat | Dark damage on a dark cap gives a tiny grey-level difference. A post-hoc per-defect AUROC for template on poke is 0.47, no better than chance. |
| Patch, correct `test/crack/017` (0.690, Review) | Hottest region on the crack at the top edge | Heatmap and mask agree. The print "500" is also warm, which is normal variation. |
| Patch, false alarm `test/good/020` (0.705, Flag) | Warm patches on the fully visible "actavis" logo and the print | The logo appears at many positions as the capsule rotates. With only 5,000 of 116k patches kept, rare logo positions may be missing from the bank. **Hypothesis:** a greedy coreset (as in PatchCore) or a larger bank would reduce this. |
| Patch, missed `test/faulty_imprint/004` (0.523, Pass) | The whole "500" print is **missing**. The capsule just looks plain orange. | Every patch looks like normal plain orange body, so the local nearest-neighbour has no way to know that something is absent. This is a limitation of local patch methods. |

Post-hoc per-defect AUROC (computed after the frozen evaluation, for analysis only):
template crack 0.654, faulty_imprint 0.508, poke 0.468, scratch 0.561, squeeze 0.987.
Patch crack 0.822, faulty_imprint 0.737, poke 0.743, scratch 0.783, squeeze 0.717.

**False-alarm rate vs. design:** the 90th-percentile cutoff should send about 10% of good images to review, but on the test set it sent 22–26%.
Two reasons: the cutoffs come from only 44 validation images (the 98th percentile is close to their maximum), and the 23 test good images are a
tiny sample: the exact (Clopper–Pearson) 95% interval is 7.5–43.7% for 5/23 and 10.2–48.4% for 6/23. Treat these rates as rough.

**Context:** published PatchCore (WideResNet-50, multi-layer features, coreset) reports capsule image AUROC around 0.98. This prototype
uses a much smaller backbone, a single early layer and random subsampling to stay CPU-first. The gap is expected and is the main area of future work.

### 4.5 Scratch sanity check (validation image `train/good/007`, synthetic line drawn on the orange half)

| | score good → scratched | recommendation | heatmap |
|---|---|---|---|
| Template | 34.1 → 51.5 | Pass → **Pass** (just below Review 52.5) | peak on the scratch; 41% of the hottest 1% of pixels within 15 px of it |
| Patch | 0.630 → 0.687 | Pass → **Review** | peak about 20 px from the line (one patch cell is about 30 px wide); 52% of the hottest pixels within 15 px |

### 4.6 Version 2: five more methods and a photo-quality gate (added 2026-12-16)

Five detectors were added behind the same `Detector` interface (`fit`, `inspect`, `save`, `load`). Each is fitted on the same 175 fit images,
gets cutoffs from the same 44 validation images (90th / 98th percentile) and is scored on the same 132 test images. Settings were written in
`configs/default.json` before the test run and were **not tuned on test results**. Run them with `--method all`.

| method | idea | code |
|---|---|---|
| PCA reconstruction | rebuild the grey 256×256 crop from up to 50 principal components of good crops; error = \|x − x̂\| | `detectors/classic.py` |
| Edge z-score | Sobel gradient magnitude, per-pixel z-score against good crops | `detectors/classic.py` |
| Colour z-score | CIE Lab, per-pixel z-score per channel, combined | `detectors/classic.py` |
| **PaDiM-style** | MobileNetV3-Small `features[1]+[3]+[6]` → 80-d vector per cell of a 32×32 grid; one Gaussian per cell; Mahalanobis distance | `detectors/padim.py` |
| Ensemble | template + patch; each score ÷ its own Review cutoff, take the max (tests the hypothesis in 4.3) | `detectors/ensemble.py` |

Clean test set, measured on the target laptop (Intel Core, 10 PyTorch threads, Windows 11):

| metric | Template | Patch | PCA | Edge | Colour | **PaDiM** | Ensemble |
|---|---|---|---|---|---|---|---|
| Image AUROC | 0.630 | 0.762 | 0.765 | 0.800 | 0.689 | **0.901** | 0.766 |
| Defects sent to Review or Flag | 43/109 | **72/109** | 52/109 | 53/109 | 43/109 | 63/109 | 50/109 |
| Defects Flagged | 27/109 | 22/109 | 29/109 | 35/109 | 32/109 | **39/109** | 27/109 |
| Good images sent to Review or Flag | 5/23 | 6/23 | 5/23 | 4/23 | **2/23** | **2/23** | **2/23** |
| Pixel AP (all test images) | 0.218 | 0.228 | 0.311 | 0.194 | 0.314 | **0.469** | 0.298 |
| Detector call median, ms | **9.0** | 45.0 | 13.8 | 11.2 | 14.0 | 50.0 | 55.8 |

Misses (recommended Pass) per defect type:

| defect | tested | Template | Patch | PCA | Edge | Colour | PaDiM | Ensemble |
|---|---|---|---|---|---|---|---|---|
| crack | 23 | 14 | **5** | 9 | 9 | 12 | 6 | 12 |
| faulty_imprint | 22 | 18 | **7** | 16 | 19 | 19 | 17 | 16 |
| poke | 21 | 16 | **8** | 14 | 11 | 17 | 13 | 15 |
| scratch | 23 | 17 | **6** | 18 | 17 | 18 | 10 | 15 |
| squeeze | 20 | 1 | 11 | **0** | **0** | **0** | **0** | 1 |

What this shows:
- **PaDiM-style is the best overall ranker** (AUROC 0.90 vs 0.76), has the best heatmaps (pixel AP 0.47 vs 0.23), catches every squeeze and sends only
  2 of 23 good capsules to review. Its AUROC also stays at 0.89–0.91 under blur and both lighting changes. It is the default model in the web app.
- **The MobileNet patch detector still catches the most defects at its cutoff** (72 vs 63), especially missing or wrong print (7 misses vs 17), but at
  three times the false alarms. Neither is strictly better: the cutoff decides the trade-off.
- **Simple OpenCV methods are fast and useful for shape**: edge, colour and PCA catch all 20 squeezes in 11–14 ms, but miss most scratches and pokes.
- **The ensemble hypothesis from 4.3 did not hold up as built.** Recalibrating the combined score pushed its cutoff up, so it caught fewer defects
  (50) than the patch detector alone (72). A better rule (for example "Review if either member is above its own cutoff") is untested.
- **Caveat:** these methods were added after the original test results were known. Their settings were fixed before this test run and not tuned,
  but choosing *which* methods to try was influenced by what failed before. Treat the comparison as indicative and confirm on a second category.

Full tables, including the blur and lighting stress tests: `reports/mvtec_ad/results.md`.

**Photo-quality gate** (`inspection/quality.py`, `python -m inspection quality-check`). Before trusting a Pass, the API measures sharpness
(variance of the Laplacian inside the capsule's box) and background brightness, and compares them with the range seen on the 175 fit photos.
Retake if sharpness < 0.6 × the lowest fit value or brightness is more than 10% outside the fit range. The detector score is not changed.

| images | good photos asked to retake | defect photos asked to retake |
|---|---|---|
| validation (good) | 0/44 | n/a |
| test, clean | 0/23 | 0/109 |
| test, blur σ = 2 px | 23/23 | 109/109 |
| test, brightness × 0.8 | 23/23 | 109/109 |
| test, brightness × 1.2 | 3/23 | 5/109 |

The gate catches every blurred and every darkened photo without rejecting any clean one. It misses most of the brighter photos, because the light
background is already near white and saturates, so the background median barely rises. A brightness check on the capsule itself would help.

---

## 5. Limits of this one-category prototype
- One product, one camera setup, one lighting setup. Expect a different capsule, background or angle to break the cutoffs.
- Cutoffs come from 44 good validation images. The good-image test sample (23) is too small for a reliable false-alarm rate.
- 256 × 256 squeezes the 960 × 440 crop about 3.75× horizontally, so thin scratches become 1–3 px lines.
- Local patch features cannot detect *missing* content, such as a missing print.
- Timings were measured on a cloud CPU, not the target laptop. Intel integrated graphics is **not** used. Everything runs on the CPU.
- No authentication, no image storage, single-user local app.

## 6. Future scope
- **Second product**: rerun the same pipeline on another MVTec category (e.g. `pill`) to test whether the settings generalise.
- **Fixed-camera setup**: jig, fixed lighting and a colour reference card, then recalibrate cutoffs with hundreds of good parts.
- **Detector improvements, chosen on validation data only**: greedy coreset bank, multi-layer features (`features[3]` + `features[6]`),
  local 3 × 3 neighbourhood averaging, non-square input (e.g. 512 × 224), and combining A + B.
- **CPU optimisation, measured**: export the backbone to ONNX and compare ONNX Runtime and OpenVINO (which can also target Intel iGPUs)
  against PyTorch with the same timing boundaries. Try FAISS for the nearest-neighbour search.
- **Operations**: track reviewer overrule rate by detector version, drift alerts on score distributions, and periodic recalibration.

## 7. Project structure

```
configs/default.json          all settings (frozen into each saved model)
inspection/                   the package: data, preprocess, detectors/, scoring, metrics, pipeline, cli, db, viz, synthetic
inspection/detectors/         template, patch, classic (pca/edge/colour), padim, ensemble
inspection/quality.py         photo-quality gate (blur, brightness)
api/main.py                   FastAPI service (loads models once, serves web/ at /app)
web/                          product-style web front end (index.html, app.js, styles.css)
app/streamlit_app.py          reviewer screen (calls the API only)
sql/                          schema.sql, setup_database.sql
scripts/bench_api.py          end-to-end request timing
tests/                        pytest: core maths, synthetic workflow, API, MySQL persistence
docs/data_worksheet.md        data inspection worksheet with real-image notes
docs/portfolio_handout.md     demo outline, LinkedIn draft, CV bullet, interview Q&A
reports/                      committed metrics (no images)
docs/images/                  selected screenshots and example figures used in this README
artifacts/, outputs/          generated models and full figure sets (not committed)
```

## Licence and attribution
Code: MIT licence (see `LICENSE`). Data: MVTec AD, © MVTec Software GmbH, CC BY-NC-SA 4.0 (non-commercial use only). The dataset itself is not included; the screenshots in `docs/images/` are derived from it and carry the same CC BY-NC-SA 4.0 terms.
Paul Bergmann, Michael Fauser, David Sattlegger, Carsten Steger, "MVTec AD: A Comprehensive Real-World Dataset for Unsupervised Anomaly Detection", CVPR 2019.
