# Data inspection worksheet: MVTec AD `capsule`

Fill one row per thing you look at. The first column of notes was written from the real
MVTec AD images on 2026-12-15 (fit-split previews from `python -m inspection inspect-data`,
plus two images per defect type viewed after the 256 × 256 crop). Add your own notes in the
right-hand column when you look at the previews yourself.

Previews: `outputs/mvtec_ad/data_inspection/preview_train_good_original.png` and
`preview_train_good_cropped_256.png`.

| Aspect | What I saw on the real images | Your notes |
|---|---|---|
| **Position** | Very consistent. Over the 175 fit images the capsule's bounding-box centre moves only x 506–510 px and y 496–506 px in a 1000 × 1000 photo. Alignment barely changes anything on this dataset, but it protects against a shifted camera or part. | |
| **Orientation** | Always horizontal, black cap on the left, orange body on the right. The capsule *does* rotate about its long axis: the "actavis" logo appears at different heights or not at all, and "500" sits slightly higher or lower. This is normal variation that the template baseline will see as a difference. | |
| **Background** | Light grey, uniform, slightly different tint between photos (some pinkish, some bluish-grey). Occasional dust specks on the background. Capsule is clearly darker than the background, so Otsu thresholding gives a reliable foreground mask (plausible on 100% of fit images). | |
| **Glare** | A horizontal highlight band runs along the upper part of the capsule, and the dark cap shows a thin reflective ridge. Its brightness varies a little between photos. | |
| **Printing variation** | "500" is always present on good capsules but shifts with the rotation; the "actavis" logo on the black cap is visible, partly visible or hidden. `faulty_imprint` defects include missing or damaged digits. | |
| **Do small marks survive resizing?** | The crop (960 × 440 px) is squeezed to 256 × 256, so x shrinks ~3.75× and y ~1.7×. Large defects (squeeze, big pokes, missing print) stay obvious. Thin scratches and small cracks become faint lines 1–3 px wide, and the smallest poke mask is ~1,000 px in the original (a few dozen pixels after resize). Expect these to be the hardest to catch. | |

## Facts from `inspect-data` (real data)

- 219 `train/good`; test: 23 good, 23 crack, 22 faulty_imprint, 21 poke, 23 scratch, 20 squeeze.
- All 351 images are 1000 × 1000 × 3. Every defective test image has a non-empty mask; no orphan masks.
- Split with seed 42: 175 fit, 44 validation (from `train/good`), 132 test.

## Questions to think about

1. Would a non-square input (e.g. 512 × 224) keep thin scratches better than 256 × 256?
2. Which "normal" variations (logo position, glare) would a template method confuse with a defect?
