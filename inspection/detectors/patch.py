"""Method B: PatchCore-inspired detector using MobileNetV3-Small.

The network is pretrained on ImageNet and never trained here. "Fitting" means:
run good images through the first blocks of the network, cut the feature map into
patch vectors (one per spatial cell), L2-normalise them and keep up to 5,000 of them
as a memory bank of what normal capsule patches look like.

At inspection time every patch of the new image is compared with its nearest
normal patch; a large distance means "nothing like this was seen on good capsules".
"""
from __future__ import annotations

import hashlib
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from sklearn.neighbors import NearestNeighbors
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

from ..preprocess import prepare, scoring_region
from ..scoring import top_fraction_mean
from .base import Detector, Inspection


class PatchDetector(Detector):
    method = "patch"
    display_name = "PatchCore-inspired detector (MobileNetV3-Small)"

    def __init__(self, settings: dict):
        super().__init__(settings)
        weights = MobileNet_V3_Small_Weights.DEFAULT  # one-time download, then cached by torch
        block = int(settings["patch"]["feature_block"])
        full = mobilenet_v3_small(weights=weights)
        # Keep blocks features[0] .. features[block]; the output of features[block] is our feature map.
        self.backbone = full.features[: block + 1].eval()
        self.device = torch.device("cpu")
        tf = weights.transforms()
        self.mean = torch.tensor(tf.mean, dtype=torch.float32).view(1, 3, 1, 1)
        self.std = torch.tensor(tf.std, dtype=torch.float32).view(1, 3, 1, 1)
        self.weights_name = str(weights)
        self.bank: np.ndarray | None = None
        self.nn: NearestNeighbors | None = None
        self.reference_mask: np.ndarray | None = None  # capsule area on the 256x256 crop

    # ----- features -----------------------------------------------------
    def _to_tensor(self, crops_bgr: list[np.ndarray]) -> torch.Tensor:
        rgb = np.stack([cv2.cvtColor(c, cv2.COLOR_BGR2RGB) for c in crops_bgr]).astype(np.float32) / 255.0
        x = torch.from_numpy(rgb).permute(0, 3, 1, 2)  # N, 3, H, W
        return (x - self.mean) / self.std              # ImageNet channel normalisation only

    def features(self, crops_bgr: list[np.ndarray]) -> np.ndarray:
        """Return L2-normalised feature maps, shape (N, h, w, C)."""
        with torch.inference_mode():
            fmap = self.backbone(self._to_tensor(crops_bgr))  # N, C, h, w
        f = fmap.permute(0, 2, 3, 1).contiguous().numpy()     # N, h, w, C
        norms = np.linalg.norm(f, axis=-1, keepdims=True)
        return f / np.maximum(norms, 1e-12)

    def _patch_fg(self, mask_256: np.ndarray, grid_hw: tuple[int, int]) -> np.ndarray:
        """Fraction of each patch cell covered by the capsule -> bool per patch."""
        h, w = grid_hw
        frac = cv2.resize(mask_256.astype(np.float32), (w, h), interpolation=cv2.INTER_AREA)
        return frac >= float(self.settings["patch"]["min_foreground_overlap"])

    # ----- fit ----------------------------------------------------------
    def fit(self, images, image_ids=None) -> None:
        pp, ps = self.settings["preprocess"], self.settings["patch"]
        prepared = [prepare(img, pp) for img in images]
        self.reference_mask = np.median(np.stack([p.fg_mask for p in prepared]).astype(np.float32), axis=0) >= 0.5

        all_patches = []
        grid_shape = None
        bs = int(ps["batch_size"])
        for i in range(0, len(prepared), bs):
            batch = prepared[i : i + bs]
            f = self.features([p.crop_bgr for p in batch])
            grid_shape = f.shape[1:3]
            for p, fi in zip(batch, f):
                # Same region rule as at inspection time, so every patch we may score has
                # normal examples in the bank. Background patches far from the capsule are left out.
                region = scoring_region(p.fg_mask, self.reference_mask, p.fg_ok, int(pp["foreground_dilate_px"]))
                keep = self._patch_fg(region, grid_shape) if p.fg_ok else np.ones(grid_shape, bool)
                all_patches.append(fi[keep])
        patches = np.concatenate(all_patches, axis=0).astype(np.float32)

        rng = np.random.default_rng(int(self.settings["seed"]))
        n_keep = min(int(ps["bank_size"]), len(patches))
        idx = rng.choice(len(patches), size=n_keep, replace=False)  # random subsample, seed 42
        self.bank = patches[idx]
        self._build_index()

        ids = sorted(image_ids or [])
        self.fit_info = {
            "n_fit_images": len(images),
            "fit_ids_hash": hashlib.sha256("|".join(ids).encode()).hexdigest()[:8],
            "weights": self.weights_name,
            "feature_block": int(ps["feature_block"]),
            "feature_map_shape_hwc": [int(grid_shape[0]), int(grid_shape[1]), int(self.bank.shape[1])],
            "input_size": int(pp["output_size"]),
            "candidate_patches": int(len(patches)),
            "bank_size": int(n_keep),
            "seed": int(self.settings["seed"]),
        }

    def _build_index(self) -> None:
        self.nn = NearestNeighbors(n_neighbors=1, metric="euclidean").fit(self.bank)

    # ----- inspect ------------------------------------------------------
    def _inspect(self, bgr):
        if self.nn is None:
            raise RuntimeError("Patch detector is not fitted.")
        pp = self.settings["preprocess"]
        t0 = time.perf_counter()
        p = prepare(bgr, pp)
        t1 = time.perf_counter()

        f = self.features([p.crop_bgr])[0]                     # h, w, C
        h, w, c = f.shape
        dist, _ = self.nn.kneighbors(f.reshape(-1, c), n_neighbors=1)
        amap = dist.reshape(h, w).astype(np.float32)           # distance to closest normal patch

        region_256 = scoring_region(p.fg_mask, self.reference_mask, p.fg_ok, int(pp["foreground_dilate_px"]))
        valid = self._patch_fg(region_256, (h, w)) if p.fg_ok else np.ones((h, w), bool)
        if not valid.any():
            valid = np.ones((h, w), bool)
        score = top_fraction_mean(amap[valid], float(self.settings["patch"]["top_fraction"]))
        t2 = time.perf_counter()

        return Inspection(
            anomaly_map=amap,
            valid_mask=valid,
            score=score,
            transform=p.transform,
            timings_ms={"preprocess_ms": (t1 - t0) * 1000, "model_ms": (t2 - t1) * 1000},
        )

    # ----- persistence --------------------------------------------------
    def _save_arrays(self, folder: Path) -> None:
        np.save(folder / "memory_bank.npy", self.bank)
        np.save(folder / "reference_mask.npy", self.reference_mask)

    def _load_arrays(self, folder: Path) -> None:
        self.bank = np.load(folder / "memory_bank.npy")
        self.reference_mask = np.load(folder / "reference_mask.npy")
        self._build_index()
