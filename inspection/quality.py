"""Photo-quality gate: is this photo good enough to trust a Pass?

Two checks, each compared with the range seen on the 175 good FIT photos (no test data involved):
  * sharpness  = variance of the Laplacian inside the capsule's bounding box (full resolution).
                 Below `sharpness_ratio_min` x the lowest fit value -> "blurry".
  * brightness = median grey level of the background (everything outside the capsule).
                 Outside [min - margin, max + margin] of the fit range (margin relative) -> "too dark" / "too bright".
  * the capsule must be found at all (plausible foreground mask).
The gate does not change the detector score. It adds a "retake the photo" warning, because a blurry or
badly lit photo can hide a defect and still score as Pass.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from .preprocess import foreground_mask


def measure(bgr: np.ndarray) -> dict:
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    mask, ok = foreground_mask(bgr)
    if ok:
        ys, xs = np.nonzero(mask)
        roi = gray[ys.min(): ys.max() + 1, xs.min(): xs.max() + 1]
        bg = gray[~cv2.dilate(mask.astype(np.uint8), np.ones((15, 15), np.uint8)).astype(bool)]
    else:
        roi, bg = gray, gray.ravel()
    sharp = float(cv2.Laplacian(roi, cv2.CV_64F).var())
    bright = float(np.median(bg)) if bg.size else float(np.median(gray))
    return {"sharpness": sharp, "brightness": bright, "capsule_found": bool(ok)}


def reference(images: list[np.ndarray]) -> dict:
    m = [measure(i) for i in images]
    s = np.array([x["sharpness"] for x in m]); b = np.array([x["brightness"] for x in m])
    return {"n_images": len(m),
            "sharpness": {"min": float(s.min()), "median": float(np.median(s)), "max": float(s.max())},
            "brightness": {"min": float(b.min()), "median": float(np.median(b)), "max": float(b.max())}}


def check(bgr: np.ndarray, ref: dict, settings: dict) -> dict:
    q = measure(bgr)
    issues = []
    if not q["capsule_found"]:
        issues.append("No capsule found. Check framing and background.")
    if q["sharpness"] < float(settings["sharpness_ratio_min"]) * ref["sharpness"]["min"]:
        issues.append("Photo looks blurry. Check focus and motion, then retake.")
    lo = ref["brightness"]["min"] * (1 - float(settings["brightness_margin"]))
    hi = ref["brightness"]["max"] * (1 + float(settings["brightness_margin"]))
    if q["brightness"] < lo:
        issues.append("Photo is darker than the calibration photos. Check lighting, then retake.")
    elif q["brightness"] > hi:
        issues.append("Photo is brighter than the calibration photos. Check lighting, then retake.")
    return {**q, "ok": not issues, "issues": issues,
            "limits": {"sharpness_min": float(settings["sharpness_ratio_min"]) * ref["sharpness"]["min"],
                       "brightness_range": [lo, hi]}}


def save_reference(ref: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(ref, indent=2), encoding="utf-8")


def load_reference(path: Path) -> dict | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
