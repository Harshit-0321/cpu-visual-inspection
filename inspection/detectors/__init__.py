"""Detector registry: build or load a detector by its method name."""
from __future__ import annotations

from pathlib import Path

from .base import Detector, Inspection

# Order matters: the ensemble is last because it loads the fitted template and patch models.
METHODS = ("template", "patch", "pca", "edge", "colour", "padim", "ensemble")
ORIGINAL_METHODS = ("template", "patch")


def detector_class(method: str):
    if method == "template":
        from .template import TemplateDetector
        return TemplateDetector
    if method == "patch":
        from .patch import PatchDetector  # imports torch only when needed
        return PatchDetector
    if method in ("pca", "edge", "colour"):
        from .classic import ColourDetector, EdgeDetector, PCADetector
        return {"pca": PCADetector, "edge": EdgeDetector, "colour": ColourDetector}[method]
    if method == "padim":
        from .padim import PadimDetector
        return PadimDetector
    if method == "ensemble":
        from .ensemble import EnsembleDetector
        return EnsembleDetector
    raise ValueError(f"Unknown method '{method}'. Choose from {METHODS}.")


def settings_for(method: str, config: dict) -> dict:
    """The subset of the config that defines a detector. Saved with the model."""
    return {
        "method": method,
        "category": config["category"],
        "seed": config["seed"],
        "preprocess": config["preprocess"],
        method: config[method],
    }


def build(method: str, config: dict) -> Detector:
    return detector_class(method)(settings_for(method, config))


def load(method: str, models_dir: str | Path) -> Detector:
    folder = Path(models_dir) / method
    if not (folder / "model_config.json").exists():
        raise FileNotFoundError(f"No fitted '{method}' model in {folder}. Run the 'fit' command first.")
    return detector_class(method).load(folder)


__all__ = ["Detector", "Inspection", "METHODS", "ORIGINAL_METHODS", "build", "load", "settings_for", "detector_class"]
