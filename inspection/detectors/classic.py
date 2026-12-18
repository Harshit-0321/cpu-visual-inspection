"""Classical per-pixel detectors that share the template detector's preprocessing and scoring rule.

All three are "fitted" on good fit images only and produce a 256 x 256 anomaly map:

    PCA      grayscale crop -> PCA reconstruction from the main modes of good capsules -> |x - x_hat|
    Edge     Sobel gradient magnitude -> per-pixel z-score against good capsules
    Colour   CIE Lab colour -> per-pixel z-score against good capsules (3 channels combined)

Image score = mean of the top 1% of map values inside the scoring region (same rule as Method A).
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


class _PixelDetector(Detector):
    """Shared fit / inspect loop. Subclasses define `_fit_stats` and `_map`."""

    section = "base"

    def __init__(self, settings: dict):
        super().__init__(settings)
        self.reference_mask: np.ndarray | None = None
        self.arrays: dict[str, np.ndarray] = {}

    @property
    def cfg(self) -> dict:
        return self.settings[self.section]

    # subclasses -----------------------------------------------------------
    def _fit_stats(self, crops: list[np.ndarray]) -> dict: ...
    def _map(self, crop_bgr: np.ndarray) -> np.ndarray: ...

    # shared ---------------------------------------------------------------
    def fit(self, images, image_ids=None) -> None:
        pp = self.settings["preprocess"]
        prepared = [prepare(img, pp) for img in images]
        self.reference_mask = np.median(np.stack([p.fg_mask for p in prepared]).astype(np.float32), axis=0) >= 0.5
        info = self._fit_stats([p.crop_bgr for p in prepared])
        ids = sorted(image_ids or [])
        self.fit_info = {"n_fit_images": len(images),
                         "fit_ids_hash": hashlib.sha256("|".join(ids).encode()).hexdigest()[:8], **(info or {})}

    def _inspect(self, bgr):
        if not self.arrays:
            raise RuntimeError(f"{self.method} detector is not fitted.")
        pp = self.settings["preprocess"]
        t0 = time.perf_counter()
        p = prepare(bgr, pp)
        t1 = time.perf_counter()
        amap = self._map(p.crop_bgr).astype(np.float32)
        k = int(self.cfg.get("blur_ksize", 0))
        if k > 1:
            amap = cv2.GaussianBlur(amap, (k, k), 0)
        valid = scoring_region(p.fg_mask, self.reference_mask, p.fg_ok, int(pp["foreground_dilate_px"]))
        score = top_fraction_mean(amap[valid], float(self.cfg["top_fraction"]))
        t2 = time.perf_counter()
        return Inspection(anomaly_map=amap, valid_mask=valid, score=score, transform=p.transform,
                          timings_ms={"preprocess_ms": (t1 - t0) * 1000, "model_ms": (t2 - t1) * 1000})

    def _save_arrays(self, folder: Path) -> None:
        np.save(folder / "reference_mask.npy", self.reference_mask)
        np.savez_compressed(folder / "stats.npz", **self.arrays)

    def _load_arrays(self, folder: Path) -> None:
        self.reference_mask = np.load(folder / "reference_mask.npy")
        with np.load(folder / "stats.npz") as z:
            self.arrays = {k: z[k] for k in z.files}


def _gray(crop_bgr: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)


def _zscore_stats(stack: np.ndarray, floor_quantile: float) -> tuple[np.ndarray, np.ndarray, float]:
    """Per-pixel mean and std; the std is floored so flat areas do not explode the z-score."""
    mean = stack.mean(axis=0)
    std = stack.std(axis=0)
    floor = float(np.quantile(std, floor_quantile))
    return mean.astype(np.float32), std.astype(np.float32), max(floor, 1e-3)


# ---------------------------------------------------------------------------
class PCADetector(_PixelDetector):
    method = "pca"
    section = "pca"
    display_name = "PCA reconstruction (grayscale)"

    def _fit_stats(self, crops):
        X = np.stack([_gray(c).ravel() for c in crops]).astype(np.float64)   # N x 65,536
        mean = X.mean(axis=0)
        _, s, vt = np.linalg.svd(X - mean, full_matrices=False)
        var = s ** 2 / (s ** 2).sum()
        k = int(np.searchsorted(np.cumsum(var), float(self.cfg["explained_variance"])) + 1)
        k = max(1, min(k, int(self.cfg["max_components"])))
        self.arrays = {"mean": mean.astype(np.float32), "components": vt[:k].astype(np.float32)}
        return {"n_components": k, "explained_variance": round(float(var[:k].sum()), 4)}

    def _map(self, crop_bgr):
        g = _gray(crop_bgr)
        x = g.ravel() - self.arrays["mean"]
        comps = self.arrays["components"]
        recon = comps.T @ (comps @ x)
        return np.abs(x - recon).reshape(g.shape)


class EdgeDetector(_PixelDetector):
    method = "edge"
    section = "edge"
    display_name = "Edge map z-score (Sobel)"

    def _edges(self, crop_bgr):
        g = cv2.GaussianBlur(_gray(crop_bgr), (3, 3), 0)
        gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
        return cv2.magnitude(gx, gy)

    def _fit_stats(self, crops):
        mean, std, floor = _zscore_stats(np.stack([self._edges(c) for c in crops]), float(self.cfg["std_floor_quantile"]))
        self.arrays = {"mean": mean, "std": std, "floor": np.float32(floor)}
        return {"std_floor": round(floor, 4)}

    def _map(self, crop_bgr):
        a = self.arrays
        return np.abs(self._edges(crop_bgr) - a["mean"]) / np.maximum(a["std"], float(a["floor"]))


class ColourDetector(_PixelDetector):
    method = "colour"
    section = "colour"
    display_name = "Colour z-score (CIE Lab)"

    def _lab(self, crop_bgr):
        return cv2.cvtColor(crop_bgr.astype(np.float32) / 255.0, cv2.COLOR_BGR2Lab)

    def _fit_stats(self, crops):
        stack = np.stack([self._lab(c) for c in crops])                   # N, H, W, 3
        q = float(self.cfg["std_floor_quantile"])
        means, stds, floors = [], [], []
        for ch in range(3):
            m, s, f = _zscore_stats(stack[..., ch], q)
            means.append(m); stds.append(s); floors.append(f)
        self.arrays = {"mean": np.stack(means, -1), "std": np.stack(stds, -1), "floor": np.array(floors, np.float32)}
        return {"std_floor_lab": [round(f, 4) for f in floors]}

    def _map(self, crop_bgr):
        a = self.arrays
        z = np.abs(self._lab(crop_bgr) - a["mean"]) / np.maximum(a["std"], a["floor"].reshape(1, 1, 3))
        return np.sqrt((z ** 2).mean(axis=-1))
