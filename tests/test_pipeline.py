"""End-to-end workflow on SYNTHETIC data (a plumbing check, not a benchmark)."""
import json

from inspection import detectors
from inspection.pipeline import evaluate, sanity_scratch


def test_splits_are_disjoint_and_reproducible(synthetic_ws):
    from inspection.data import discover, make_splits
    df = synthetic_ws.splits()
    fit_ids, val_ids = set(df[df.subset == "fit"].image_id), set(df[df.subset == "val"].image_id)
    assert fit_ids and val_ids and not (fit_ids & val_ids)
    assert not (set(df[df.subset == "test"].image_id) & (fit_ids | val_ids))
    again = make_splits(discover(synthetic_ws.data_root), seed=42)
    assert list(again.sort_values("image_id").subset) == list(df.sort_values("image_id").subset)


def test_models_reload_with_frozen_cutoffs(synthetic_ws):
    for m in ("template", "patch"):
        det = detectors.load(m, synthetic_ws.models_dir)
        assert det.cutoffs is not None and det.display_range is not None
    cfg = json.loads((synthetic_ws.models_dir / "patch" / "model_config.json").read_text())
    assert cfg["fit_info"]["feature_map_shape_hwc"] == [32, 32, 24]
    assert cfg["fit_info"]["seed"] == 42


def test_evaluate_and_sanity_are_labelled_synthetic(synthetic_ws):
    s = evaluate(synthetic_ws, ["template", "patch"], with_stress=False)
    assert s["data_source"] == "synthetic"
    assert "SYNTHETIC" in (synthetic_ws.reports / "results.md").read_text()
    res = sanity_scratch(synthetic_ws, ["template"])
    assert "template" in res["methods"]
