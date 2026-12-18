"""Method A: OpenCV template baseline.

Fit:      median of aligned grayscale crops of good images  -> reference image
Inspect:  |crop - reference| -> 3x3 Gaussian blur -> mean of top 1% inside the capsule region
"""
from __future__ import annotations

import hashlib
import time
from pathlib import Path

import cv2
import numpy as np

from ..preprocess import prepare, scoring_region
from ..scoring import top_fraction_mean
from .base import Detector, Inspection


class TemplateDetector(Detector):
    method = "template"
    display_name = "OpenCV template baseline"

    def __init__(self, settings: dict):
        super().__init__(settings)
        self.reference: np.ndarray | None = None       # (256, 256) float32 grayscale
        self.reference_mask: np.ndarray | None = None  # (256, 256) bool capsule area

    def _gray(self, crop_bgr: np.ndarray) -> np.ndarray:
        return cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)

    def fit(self, images, image_ids=None) -> None:
        pp = self.settings["preprocess"]
        grays, masks = [], []
        for img in images:
            p = prepare(img, pp)
            grays.append(self._gray(p.crop_bgr))
            masks.append(p.fg_mask)
        # Pixel-wise median: robust to one-off marks or glare in a few training photos.
        self.reference = np.median(np.stack(grays), axis=0).astype(np.float32)
        self.reference_mask = np.median(np.stack(masks).astype(np.float32), axis=0) >= 0.5
        ids = sorted(image_ids or [])
        self.fit_info = {
            "n_fit_images": len(images),
            "fit_ids_hash": hashlib.sha256("|".join(ids).encode()).hexdigest()[:8],
            "reference_shape": list(self.reference.shape),
        }

    def _inspect(self, bgr):
        if self.reference is None:
            raise RuntimeError("Template detector is not fitted.")
        t0 = time.perf_counter()
        p = prepare(bgr, self.settings["preprocess"])
        t1 = time.perf_counter()

        diff = np.abs(self._gray(p.crop_bgr) - self.reference)
        k = int(self.settings["template"]["blur_ksize"])
        diff = cv2.GaussianBlur(diff, (k, k), 0)
        valid = scoring_region(p.fg_mask, self.reference_mask, p.fg_ok, int(self.settings["preprocess"]["foreground_dilate_px"]))
        score = top_fraction_mean(diff[valid], float(self.settings["template"]["top_fraction"]))
        t2 = time.perf_counter()

        return Inspection(
            anomaly_map=diff,
            valid_mask=valid,
            score=score,
            transform=p.transform,
            timings_ms={"preprocess_ms": (t1 - t0) * 1000, "model_ms": (t2 - t1) * 1000},
        )

    def _save_arrays(self, folder: Path) -> None:
        np.save(folder / "reference.npy", self.reference)
        np.save(folder / "reference_mask.npy", self.reference_mask)
        cv2.imwrite(str(folder / "reference.png"), np.clip(self.reference, 0, 255).astype(np.uint8))

    def _load_arrays(self, folder: Path) -> None:
        self.reference = np.load(folder / "reference.npy")
        self.reference_mask = np.load(folder / "reference_mask.npy")
