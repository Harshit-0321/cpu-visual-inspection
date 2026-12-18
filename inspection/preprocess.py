"""Shared preprocessing: foreground mask, aligned crop, resize, and the inverse mapping.

Both detectors use exactly this code, so a heatmap from either one can be mapped
back to the original photo (and to the MVTec ground-truth masks) the same way.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import cv2
import numpy as np

# Foreground detection runs on a small copy of the photo for speed.
_FG_WORK_SIZE = 256


@dataclass
class CropTransform:
    """Everything needed to map a model-grid map back to original pixel coordinates."""

    orig_h: int
    orig_w: int
    x0: int          # top-left corner of the crop in the original image (may be < 0)
    y0: int
    crop_w: int
    crop_h: int
    out_size: int    # the crop is resized to out_size x out_size
    aligned: bool    # True if the crop was centred on the detected capsule

    def to_original(self, grid_map: np.ndarray, fill: float | None = None) -> np.ndarray:
        """Resize a (h, w) map to the crop size and paste it into an image-sized canvas.

        Pixels outside the crop get `fill` (default: the map's minimum, i.e. "not unusual").
        cv2.resize uses pixel-centre alignment, so cell (i, j) of a 32x32 map lands on the
        centre of the corresponding 8x8 block of the 256x256 crop.
        """
        grid_map = grid_map.astype(np.float32)
        up = cv2.resize(grid_map, (self.crop_w, self.crop_h), interpolation=cv2.INTER_LINEAR)
        fill_value = float(grid_map.min()) if fill is None else float(fill)
        canvas = np.full((self.orig_h, self.orig_w), fill_value, dtype=np.float32)
        ix0, iy0 = max(self.x0, 0), max(self.y0, 0)
        ix1, iy1 = min(self.x0 + self.crop_w, self.orig_w), min(self.y0 + self.crop_h, self.orig_h)
        if ix1 > ix0 and iy1 > iy0:
            canvas[iy0:iy1, ix0:ix1] = up[iy0 - self.y0 : iy1 - self.y0, ix0 - self.x0 : ix1 - self.x0]
        return canvas

    def as_dict(self) -> dict:
        return asdict(self)


@dataclass
class Prepared:
    crop_bgr: np.ndarray       # (out_size, out_size, 3) uint8
    fg_mask: np.ndarray        # (out_size, out_size) bool, True on the capsule
    fg_ok: bool                # False if the foreground looked implausible
    transform: CropTransform


def foreground_mask(bgr: np.ndarray) -> tuple[np.ndarray, bool]:
    """Capsule pixels are darker than the light-grey background, so Otsu thresholding works.

    Returns a full-resolution bool mask (largest blob, holes filled) and a plausibility flag.
    """
    h, w = bgr.shape[:2]
    scale = _FG_WORK_SIZE / max(h, w)
    small = cv2.resize(bgr, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=cv2.INTER_AREA)
    gray = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    mask_small = np.zeros_like(binary)
    ok = False
    if contours:
        largest = max(contours, key=cv2.contourArea)
        cv2.drawContours(mask_small, [largest], -1, 255, thickness=cv2.FILLED)
        area_frac = cv2.contourArea(largest) / float(binary.size)
        ok = 0.02 <= area_frac <= 0.60  # a capsule fills roughly 15-25% of an MVTec photo
    mask = cv2.resize(mask_small, (w, h), interpolation=cv2.INTER_NEAREST) > 0
    return mask, ok


def _crop_with_padding(img: np.ndarray, x0: int, y0: int, cw: int, ch: int) -> np.ndarray:
    """Crop that may extend past the image border; the border is replicated."""
    h, w = img.shape[:2]
    pad_l, pad_t = max(0, -x0), max(0, -y0)
    pad_r, pad_b = max(0, x0 + cw - w), max(0, y0 + ch - h)
    if pad_l or pad_t or pad_r or pad_b:
        img = cv2.copyMakeBorder(img, pad_t, pad_b, pad_l, pad_r, cv2.BORDER_REPLICATE)
    return img[y0 + pad_t : y0 + pad_t + ch, x0 + pad_l : x0 + pad_l + cw]


def prepare(bgr: np.ndarray, settings: dict) -> Prepared:
    """Detect the capsule, crop a fixed-size box around it and resize to out_size x out_size."""
    h, w = bgr.shape[:2]
    cw, ch = int(settings["crop_width"]), int(settings["crop_height"])
    out = int(settings["output_size"])
    full_mask, fg_ok = foreground_mask(bgr)

    if settings.get("align_to_foreground", True) and fg_ok:
        ys, xs = np.nonzero(full_mask)
        cx, cy = (xs.min() + xs.max()) / 2.0, (ys.min() + ys.max()) / 2.0  # bounding-box centre
        aligned = True
    else:
        cx, cy = w / 2.0, h / 2.0  # fall back to a centred crop
        aligned = False
    x0, y0 = int(round(cx - cw / 2.0)), int(round(cy - ch / 2.0))

    crop = _crop_with_padding(bgr, x0, y0, cw, ch)
    crop = cv2.resize(crop, (out, out), interpolation=cv2.INTER_AREA)
    mask_crop = _crop_with_padding(full_mask.astype(np.uint8), x0, y0, cw, ch)
    mask_crop = cv2.resize(mask_crop, (out, out), interpolation=cv2.INTER_NEAREST) > 0

    t = CropTransform(orig_h=h, orig_w=w, x0=x0, y0=y0, crop_w=cw, crop_h=ch, out_size=out, aligned=aligned)
    return Prepared(crop_bgr=crop, fg_mask=mask_crop, fg_ok=fg_ok, transform=t)


def scoring_region(fg_mask: np.ndarray, ref_mask: np.ndarray | None, fg_ok: bool, dilate_px: int) -> np.ndarray:
    """Where we are allowed to score: union of this capsule and the reference capsule, slightly grown.

    The union matters for 'squeeze' defects, where the outline itself is wrong.
    If the foreground looked implausible we score the whole crop instead of trusting the mask.
    """
    if not fg_ok:
        return np.ones_like(fg_mask, dtype=bool)
    region = fg_mask.copy()
    if ref_mask is not None:
        region |= ref_mask
    if dilate_px > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dilate_px + 1, 2 * dilate_px + 1))
        region = cv2.dilate(region.astype(np.uint8), k) > 0
    return region
