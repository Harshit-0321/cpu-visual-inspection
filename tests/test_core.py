import numpy as np
import pytest
from sklearn.metrics import average_precision_score

from inspection.data import ImageReadError, decode_image_bytes
from inspection.metrics import StreamingPixelAP
from inspection.preprocess import CropTransform
from inspection.scoring import FLAG, PASS, REVIEW, compute_cutoffs, recommend, top_fraction_mean


def test_top_fraction_mean_uses_at_least_one_value():
    assert top_fraction_mean(np.array([1.0, 5.0, 3.0]), 0.01) == 5.0
    assert top_fraction_mean(np.arange(200.0), 0.01) == pytest.approx((199 + 198) / 2)


def test_cutoffs_and_recommendation_boundaries():
    c = compute_cutoffs(np.arange(1, 101), 90, 98)
    assert not c.collapsed and c.review < c.flag
    assert recommend(c.review - 1e-9, c) == PASS
    assert recommend(c.review, c) == REVIEW        # "reaches" the Review cutoff
    assert recommend(c.flag, c) == FLAG


def test_collapsed_cutoffs_fall_back_to_pass_review():
    c = compute_cutoffs([0.5] * 40, 90, 98)
    assert c.collapsed and c.flag is None
    assert recommend(10.0, c) == REVIEW


def test_transform_maps_grid_back_to_original_pixels():
    t = CropTransform(orig_h=100, orig_w=200, x0=50, y0=20, crop_w=80, crop_h=40, out_size=8, aligned=True)
    grid = np.zeros((8, 8), np.float32)
    grid[:, :4] = 1.0  # left half of the crop is "hot"
    full = t.to_original(grid)
    assert full.shape == (100, 200)
    assert full[40, 60] == pytest.approx(1.0)   # inside crop, left half
    assert full[40, 125] == pytest.approx(0.0)  # inside crop, right half
    assert full[5, 5] == 0.0                    # outside crop -> fill (map minimum)


def test_streaming_pixel_ap_matches_sklearn_on_quantised_scores():
    rng = np.random.default_rng(0)
    s = np.round(rng.random(50000), 3)
    y = rng.random(50000) < (0.05 + 0.5 * s ** 3)
    ap = StreamingPixelAP(0.0, 1.0001, 1000)
    ap.add(s, y)
    assert ap.value() == pytest.approx(average_precision_score(y, s), abs=1e-6)


@pytest.mark.parametrize("payload", [b"", b"not an image", b"\x89PNG\r\n\x1a\nbroken"])
def test_invalid_bytes_raise_clear_error(payload):
    with pytest.raises(ImageReadError):
        decode_image_bytes(payload)
