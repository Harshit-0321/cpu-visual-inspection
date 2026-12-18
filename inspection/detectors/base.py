"""The interface both detectors share.

    detector.fit(list_of_bgr_images)       -> builds a reference / memory bank from good images
    detector.inspect(bgr_image)            -> Inspection(raw map, score, timings, transform)
    detector.save(folder) / load(folder)   -> reuse across app requests
"""
from __future__ import annotations

import json
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..config import settings_hash
from ..preprocess import CropTransform
from ..scoring import Cutoffs, recommend


@dataclass
class Inspection:
    anomaly_map: np.ndarray        # raw map on the model grid (256x256 for A, 32x32 for B)
    valid_mask: np.ndarray         # same grid; True where pixels/patches were scored
    score: float                   # image anomaly score (higher = more unusual)
    transform: CropTransform       # maps the grid back to original pixels
    timings_ms: dict = field(default_factory=dict)  # preprocess_ms, model_ms, total_ms

    def masked_map(self) -> np.ndarray:
        """Raw map with unscored cells set to the lowest value (used for display and pixel AP)."""
        m = self.anomaly_map.astype(np.float32).copy()
        if self.valid_mask.any():
            m[~self.valid_mask] = float(self.anomaly_map[self.valid_mask].min())
        return m

    def map_in_original(self) -> np.ndarray:
        """Masked map resized and pasted into original image coordinates."""
        return self.transform.to_original(self.masked_map())


class Detector(ABC):
    method: str = "base"
    display_name: str = "base"

    def __init__(self, settings: dict):
        # `settings` holds preprocess + method settings; it is saved with the model.
        self.settings = settings
        self.cutoffs: dict | None = None        # filled by calibration on validation images
        self.display_range: list[float] | None = None
        self.fit_info: dict = {}

    # ----- to implement -------------------------------------------------
    @abstractmethod
    def fit(self, images: list[np.ndarray], image_ids: list[str] | None = None) -> None: ...

    @abstractmethod
    def _inspect(self, bgr: np.ndarray) -> Inspection: ...

    @abstractmethod
    def _save_arrays(self, folder: Path) -> None: ...

    @abstractmethod
    def _load_arrays(self, folder: Path) -> None: ...

    # ----- shared -------------------------------------------------------
    def inspect(self, bgr: np.ndarray) -> Inspection:
        t0 = time.perf_counter()
        result = self._inspect(bgr)
        result.timings_ms["total_ms"] = (time.perf_counter() - t0) * 1000.0
        return result

    def recommend(self, score: float) -> str:
        if self.cutoffs is None:
            raise RuntimeError(f"{self.method}: no cutoffs yet. Run the 'calibrate' command first.")
        return recommend(score, self.cutoffs)

    def set_cutoffs(self, cutoffs: Cutoffs, display_range: list[float]) -> None:
        self.cutoffs = cutoffs.as_dict()
        self.display_range = [float(display_range[0]), float(display_range[1])]

    @property
    def version(self) -> str:
        """Fingerprint of settings + cutoffs, so every stored result says exactly which model made it."""
        return f"{self.method}-{settings_hash({'settings': self.settings, 'cutoffs': self.cutoffs, 'fit': self.fit_info.get('fit_ids_hash')})}"

    def save(self, folder: str | Path) -> None:
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        self._save_arrays(folder)
        meta = {
            "method": self.method,
            "display_name": self.display_name,
            "settings": self.settings,
            "cutoffs": self.cutoffs,
            "display_range": self.display_range,
            "fit_info": self.fit_info,
            "version": self.version,
        }
        (folder / "model_config.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, folder: str | Path) -> "Detector":
        folder = Path(folder)
        meta = json.loads((folder / "model_config.json").read_text(encoding="utf-8"))
        det = cls(meta["settings"])
        det.cutoffs = meta.get("cutoffs")
        det.display_range = meta.get("display_range")
        det.fit_info = meta.get("fit_info", {})
        det._load_arrays(folder)
        return det
