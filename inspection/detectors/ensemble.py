"""Ensemble: send a part to review if EITHER member detector finds it unusual.

This tests the hypothesis stated in the original README (section 4.3): the template is strong on
shape changes (squeeze) and the patch detector on small surface defects, so combine them.

Each member's score is divided by that member's own frozen Review cutoff (from the validation images),
so 1.0 means "exactly at that member's Review line". Ensemble score = max over members.
The ensemble then gets its own cutoffs from the same validation images, like every other detector.
Members must be fitted and calibrated first; they are loaded from the sibling model folders.
"""
from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np

from .base import Detector, Inspection


class EnsembleDetector(Detector):
    method = "ensemble"
    display_name = "Ensemble: template + MobileNet patch"

    def __init__(self, settings: dict):
        super().__init__(settings)
        self.members: dict[str, Detector] = {}

    def _load_members(self, models_dir: Path) -> None:
        from . import load
        self.members = {}
        for m in self.settings["ensemble"]["members"]:
            det = load(m, models_dir)
            if det.cutoffs is None:
                raise RuntimeError(f"Ensemble member '{m}' is not calibrated. Run calibrate for it first.")
            self.members[m] = det

    def fit(self, images, image_ids=None, models_dir: Path | None = None) -> None:
        if models_dir is None:
            raise RuntimeError("Ensemble needs models_dir to find its fitted members.")
        self._load_members(Path(models_dir))
        self.fit_info = {
            "members": {m: d.version for m, d in self.members.items()},
            "fit_ids_hash": "+".join(d.fit_info.get("fit_ids_hash", "?") for d in self.members.values()),
            "note": "no fitting of its own; member scores are normalised by member Review cutoffs",
        }

    def _inspect(self, bgr):
        t0 = time.perf_counter()
        results = {m: d.inspect(bgr) for m, d in self.members.items()}
        ratios = {m: r.score / float(self.members[m].cutoffs["review"]) for m, r in results.items()}
        # Combined map on the finest grid: each member map divided by its Review cutoff, then max.
        first = max(results.values(), key=lambda r: r.anomaly_map.shape[0])
        size = first.anomaly_map.shape[::-1]
        maps = []
        for m, r in results.items():
            mm = r.masked_map() / float(self.members[m].cutoffs["review"])
            maps.append(cv2.resize(mm, size, interpolation=cv2.INTER_LINEAR) if mm.shape != first.anomaly_map.shape else mm)
        amap = np.maximum.reduce(maps).astype(np.float32)
        t1 = time.perf_counter()
        pre = sum(r.timings_ms.get("preprocess_ms", 0.0) for r in results.values())
        return Inspection(anomaly_map=amap, valid_mask=first.valid_mask, score=float(max(ratios.values())),
                          transform=first.transform,
                          timings_ms={"preprocess_ms": pre, "model_ms": (t1 - t0) * 1000 - pre})

    def _save_arrays(self, folder: Path) -> None:
        pass

    def _load_arrays(self, folder: Path) -> None:
        self._load_members(folder.parent)
