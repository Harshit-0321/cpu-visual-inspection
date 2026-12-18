"""The added detectors (PCA, edge, colour, PaDiM-style, ensemble) and the photo-quality gate, on SYNTHETIC data."""
import cv2
import numpy as np

from inspection import detectors, quality
from inspection.data import read_image
from inspection.pipeline import calibrate, fit

NEW = ("pca", "edge", "colour", "padim")


def test_new_detectors_fit_calibrate_and_inspect(synthetic_ws):
    for m in NEW:
        fit(synthetic_ws, m)
        calibrate(synthetic_ws, m)
    calibrate(synthetic_ws, "ensemble")      # members template + patch are fitted by the shared fixture
    img = read_image(synthetic_ws.path(synthetic_ws.subset("test").iloc[0]["relpath"]))
    for m in NEW + ("ensemble",):
        det = detectors.load(m, synthetic_ws.models_dir)
        assert det.cutoffs is not None
        res = det.inspect(img)
        assert np.isfinite(res.score)
        assert res.anomaly_map.shape == res.valid_mask.shape
        assert det.recommend(res.score) in ("Pass", "Review", "Flag")
        assert res.map_in_original().shape == img.shape[:2]


def test_quality_gate_flags_blur_and_darkness(synthetic_ws):
    rows = synthetic_ws.subset("fit")
    imgs = [read_image(synthetic_ws.path(p)) for p in rows["relpath"]]
    ref = quality.reference(imgs)
    settings = {"sharpness_ratio_min": 0.6, "brightness_margin": 0.1}
    assert quality.check(imgs[0], ref, settings)["ok"]
    blurred = cv2.GaussianBlur(imgs[0], (0, 0), 6)
    assert not quality.check(blurred, ref, settings)["ok"]
    dark = cv2.convertScaleAbs(imgs[0], alpha=0.5)
    assert any("darker" in i for i in quality.check(dark, ref, settings)["issues"])
