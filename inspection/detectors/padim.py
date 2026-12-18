"""PaDiM-style detector using multi-layer MobileNetV3-Small features (CPU).

PaDiM (Defard et al., 2020) models every spatial position of an aligned object with its own Gaussian.
Here:
  * features from three depths of the same pretrained, frozen network are stacked into one vector per
    position: features[1] (16 ch, 64x64, average-pooled to 32x32), features[3] (24 ch, 32x32) and
    features[6] (40 ch, 16x16, upsampled to 32x32) -> 80-d vector on a 32 x 32 grid. Early layers see
    fine texture such as thin scratches, later layers see larger shapes.
  * fit: per position, mean and covariance of the 175 good fit images (+ eps * I), stored as the inverse.
  * inspect: Mahalanobis distance of each position to its own Gaussian -> 32 x 32 map, Gaussian smoothing,
    image score = mean of the top 1% of valid positions.
The aligned crop makes "same position = same part of the capsule" a reasonable assumption.
"""
from __future__ import annotations

import hashlib
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

from ..preprocess import prepare, scoring_region
from ..scoring import top_fraction_mean
from .base import Detector, Inspection


class PadimDetector(Detector):
    method = "padim"
    display_name = "PaDiM-style multi-layer Gaussian (MobileNetV3-Small)"

    def __init__(self, settings: dict):
        super().__init__(settings)
        weights = MobileNet_V3_Small_Weights.DEFAULT
        self.layers = [int(i) for i in settings["padim"]["layers"]]
        self.backbone = mobilenet_v3_small(weights=weights).features[: max(self.layers) + 1].eval()
        tf = weights.transforms()
        self.mean_rgb = torch.tensor(tf.mean, dtype=torch.float32).view(1, 3, 1, 1)
        self.std_rgb = torch.tensor(tf.std, dtype=torch.float32).view(1, 3, 1, 1)
        self.weights_name = str(weights)
        self.mu: np.ndarray | None = None        # (h*w, C)
        self.inv_cov: np.ndarray | None = None   # (h*w, C, C)
        self.grid: tuple[int, int] | None = None
        self.reference_mask: np.ndarray | None = None

    def features(self, crops_bgr: list[np.ndarray]) -> np.ndarray:
        """(N, h, w, C) stacked multi-layer features on the grid of `grid_size`."""
        rgb = np.stack([cv2.cvtColor(c, cv2.COLOR_BGR2RGB) for c in crops_bgr]).astype(np.float32) / 255.0
        x = (torch.from_numpy(rgb).permute(0, 3, 1, 2) - self.mean_rgb) / self.std_rgb
        g = int(self.settings["padim"]["grid_size"])
        outs = []
        with torch.inference_mode():
            for i, layer in enumerate(self.backbone):
                x = layer(x)
                if i in self.layers:
                    if x.shape[-1] > g:
                        outs.append(F.adaptive_avg_pool2d(x, g))
                    elif x.shape[-1] < g:
                        outs.append(F.interpolate(x, size=(g, g), mode="bilinear", align_corners=False))
                    else:
                        outs.append(x)
        return torch.cat(outs, dim=1).permute(0, 2, 3, 1).contiguous().numpy()

    def _patch_valid(self, region_256: np.ndarray) -> np.ndarray:
        h, w = self.grid
        frac = cv2.resize(region_256.astype(np.float32), (w, h), interpolation=cv2.INTER_AREA)
        return frac >= float(self.settings["padim"]["min_foreground_overlap"])

    def fit(self, images, image_ids=None) -> None:
        pp, cfg = self.settings["preprocess"], self.settings["padim"]
        prepared = [prepare(img, pp) for img in images]
        self.reference_mask = np.median(np.stack([p.fg_mask for p in prepared]).astype(np.float32), axis=0) >= 0.5
        bs = int(cfg["batch_size"])
        feats = np.concatenate([self.features([p.crop_bgr for p in prepared[i:i + bs]])
                                for i in range(0, len(prepared), bs)]).astype(np.float64)   # N, h, w, C
        n, h, w, c = feats.shape
        self.grid = (h, w)
        f = feats.reshape(n, h * w, c)
        mu = f.mean(axis=0)                                                   # P, C
        d = f - mu
        cov = np.einsum("npc,npd->pcd", d, d) / max(n - 1, 1)
        cov += float(cfg["cov_eps"]) * np.eye(c)[None]
        self.mu = mu.astype(np.float32)
        self.inv_cov = np.linalg.inv(cov).astype(np.float32)
        ids = sorted(image_ids or [])
        self.fit_info = {
            "n_fit_images": len(images),
            "fit_ids_hash": hashlib.sha256("|".join(ids).encode()).hexdigest()[:8],
            "weights": self.weights_name, "layers": self.layers,
            "feature_grid_hwc": [h, w, c], "cov_eps": float(cfg["cov_eps"]),
        }

    def _inspect(self, bgr):
        if self.mu is None:
            raise RuntimeError("PaDiM detector is not fitted.")
        pp, cfg = self.settings["preprocess"], self.settings["padim"]
        t0 = time.perf_counter()
        p = prepare(bgr, pp)
        t1 = time.perf_counter()
        f = self.features([p.crop_bgr])[0]
        h, w, c = f.shape
        d = f.reshape(h * w, c) - self.mu
        m2 = np.einsum("pc,pcd,pd->p", d, self.inv_cov, d)
        amap = np.sqrt(np.maximum(m2, 0)).reshape(h, w).astype(np.float32)
        sigma = float(cfg["smooth_sigma"])
        if sigma > 0:
            amap = cv2.GaussianBlur(amap, (0, 0), sigma)
        region = scoring_region(p.fg_mask, self.reference_mask, p.fg_ok, int(pp["foreground_dilate_px"]))
        valid = self._patch_valid(region) if p.fg_ok else np.ones((h, w), bool)
        if not valid.any():
            valid = np.ones((h, w), bool)
        score = top_fraction_mean(amap[valid], float(cfg["top_fraction"]))
        t2 = time.perf_counter()
        return Inspection(anomaly_map=amap, valid_mask=valid, score=score, transform=p.transform,
                          timings_ms={"preprocess_ms": (t1 - t0) * 1000, "model_ms": (t2 - t1) * 1000})

    def _save_arrays(self, folder: Path) -> None:
        np.save(folder / "reference_mask.npy", self.reference_mask)
        np.savez(folder / "gaussians.npz", mu=self.mu, inv_cov=self.inv_cov, grid=np.array(self.grid))

    def _load_arrays(self, folder: Path) -> None:
        self.reference_mask = np.load(folder / "reference_mask.npy")
        with np.load(folder / "gaussians.npz") as z:
            self.mu, self.inv_cov, self.grid = z["mu"], z["inv_cov"], tuple(int(v) for v in z["grid"])
