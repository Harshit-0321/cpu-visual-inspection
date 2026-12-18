"""Shared fixtures: a small SYNTHETIC dataset with fitted + calibrated detectors in a temp folder."""
import copy

import pytest

from inspection.config import load_config
from inspection.inspect_data import run as inspect_data
from inspection.pipeline import Workspace, calibrate, fit
from inspection.synthetic import generate


@pytest.fixture(scope="session")
def synthetic_ws(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("synthetic")
    data_root = generate(tmp / "data", n_train=20, n_test_good=4, n_per_defect=2, seed=1)
    cfg = copy.deepcopy(load_config())
    cfg["artifacts_dir"] = str(tmp / "artifacts")
    cfg["reports_dir"] = str(tmp / "reports")
    cfg["outputs_dir"] = str(tmp / "outputs")
    cfg["evaluation"]["warmup_images"] = 1
    ws = Workspace.create(cfg, data_root)
    inspect_data(str(data_root), cfg, ws.splits_csv, ws.outputs / "data_inspection", ws.reports / "data_inspection.md")
    for m in ("template", "patch"):
        fit(ws, m)
        calibrate(ws, m)
    return ws
