"""Heatmap overlays and figures. Display only: raw scores are never changed here."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def heatmap_overlay(bgr: np.ndarray, map_original: np.ndarray, display_range, alpha: float = 0.45) -> np.ndarray:
    """Colour the map with a FIXED range per method so heatmaps are comparable between images.

    display_range = [low, high]: values <= low are transparent-ish blue, values >= high are full red.
    """
    lo, hi = float(display_range[0]), float(display_range[1])
    norm = np.clip((map_original - lo) / max(hi - lo, 1e-12), 0.0, 1.0)
    colour = cv2.applyColorMap((norm * 255).astype(np.uint8), cv2.COLORMAP_JET)
    weight = (alpha * norm)[..., None]  # stronger tint where the map is higher
    out = bgr.astype(np.float32) * (1 - weight) + colour.astype(np.float32) * weight
    return np.clip(out, 0, 255).astype(np.uint8)


def draw_mask_outline(bgr: np.ndarray, mask: np.ndarray, colour=(0, 255, 0), thickness: int = 3) -> np.ndarray:
    out = bgr.copy()
    if mask is not None and mask.any():
        contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, contours, -1, colour, thickness)
    return out


def preview_grid(images: list[np.ndarray], cols: int = 5, tile: int = 240, labels: list[str] | None = None) -> np.ndarray:
    rows = int(np.ceil(len(images) / cols))
    grid = np.full((rows * tile, cols * tile, 3), 255, np.uint8)
    for i, img in enumerate(images):
        r, c = divmod(i, cols)
        t = cv2.resize(img, (tile, tile), interpolation=cv2.INTER_AREA)
        if labels:
            cv2.putText(t, labels[i], (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1, cv2.LINE_AA)
        grid[r * tile : (r + 1) * tile, c * tile : (c + 1) * tile] = t
    return grid


def save_png(path: str | Path, img: np.ndarray) -> None:
    """cv2.imwrite fails silently on some Windows paths; imencode + tofile does not."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(path.suffix or ".png", img)
    if not ok:
        raise IOError(f"Could not encode {path}")
    buf.tofile(str(path))


def example_figure(path, bgr, map_original, display_range, mask, title_lines: list[str]) -> None:
    """Image (with true-defect outline if any) | heatmap overlay, plus a text block."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    left = draw_mask_outline(bgr, mask)
    right = heatmap_overlay(bgr, map_original, display_range)
    fig, axes = plt.subplots(1, 2, figsize=(10, 5.4))
    axes[0].imshow(cv2.cvtColor(left, cv2.COLOR_BGR2RGB))
    axes[0].set_title("Photo (green = annotated defect mask)" if mask is not None and mask.any() else "Photo (no defect mask)")
    axes[1].imshow(cv2.cvtColor(right, cv2.COLOR_BGR2RGB))
    axes[1].set_title(f"Heatmap, fixed range [{display_range[0]:.3g}, {display_range[1]:.3g}]")
    for a in axes:
        a.axis("off")
    fig.suptitle("\n".join(title_lines), fontsize=9)
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110)
    plt.close(fig)
