"""API checks: valid upload, invalid upload, review persistence, and behaviour with MySQL down."""
import importlib

import cv2
import pytest
from fastapi.testclient import TestClient

from inspection.db import ReviewStore


def _client(monkeypatch, ws, mysql_port=None):
    monkeypatch.setenv("MODELS_DIR", str(ws.models_dir))
    if mysql_port is not None:
        monkeypatch.setenv("MYSQL_PORT", str(mysql_port))
    import api.main
    importlib.reload(api.main)
    return TestClient(api.main.app)


def _png(ws):
    path = sorted((ws.data_root / "capsule" / "test" / "scratch").glob("*.png"))[0]
    return path.name, path.read_bytes()


def test_invalid_upload_gives_clear_message(monkeypatch, synthetic_ws):
    with _client(monkeypatch, synthetic_ws) as c:
        r = c.post("/inspect", files={"file": ("notes.txt", b"hello", "text/plain")}, data={"detector": "template"})
        assert r.status_code == 422
        assert "Could not read this file as an image" in r.json()["detail"]
        r = c.post("/inspect", files={"file": ("x.png", b"", "image/png")}, data={"detector": "patch"})
        assert r.status_code == 422


def test_unknown_detector_rejected(monkeypatch, synthetic_ws):
    name, data = _png(synthetic_ws)
    with _client(monkeypatch, synthetic_ws) as c:
        r = c.post("/inspect", files={"file": (name, data, "image/png")}, data={"detector": "resnet"})
        assert r.status_code == 400


def test_inspection_works_and_history_reports_db_down(monkeypatch, synthetic_ws):
    name, data = _png(synthetic_ws)
    with _client(monkeypatch, synthetic_ws, mysql_port=1) as c:  # nothing listens on port 1
        r = c.post("/inspect", files={"file": (name, data, "image/png")}, data={"detector": "patch"})
        assert r.status_code == 200
        body = r.json()
        assert body["recommendation"] in ("Pass", "Review", "Flag")
        assert body["saved_to_history"] is False
        assert c.get("/inspections").status_code == 503
        r = c.post("/reviews", json={"inspection_id": body["inspection_id"], "outcome": "good"})
        assert r.status_code == 503 and "NOT saved" in r.json()["detail"]


def _test_db_name():
    import os
    from inspection.db import _load_dotenv
    _load_dotenv()
    return os.environ.get("MYSQL_DATABASE", "capsule_inspection") + "_test"


def _test_store():
    store = ReviewStore.from_env()
    store.params["database"] = _test_db_name()
    try:
        store.init_schema()
        return store
    except Exception:
        return None


@pytest.mark.skipif(_test_store() is None, reason="MySQL test database (<MYSQL_DATABASE>_test) not reachable")
def test_review_persists_in_mysql(monkeypatch, synthetic_ws):
    """Uses the separate *_test database so real review history is never touched."""
    name, data = _png(synthetic_ws)
    monkeypatch.setenv("MYSQL_DATABASE", _test_db_name())
    with _client(monkeypatch, synthetic_ws) as c:
        body = c.post("/inspect", files={"file": (name, data, "image/png")}, data={"detector": "template"}).json()
        assert body["saved_to_history"] is True
        r = c.post("/reviews", json={"inspection_id": body["inspection_id"], "outcome": "confirmed_defect"})
        assert r.status_code == 201 and r.json()["saved"] is True
        rows = c.get("/inspections", params={"limit": 50}).json()["inspections"]
        mine = [x for x in rows if x["inspection_id"] == body["inspection_id"]]
        assert mine and mine[0]["reviewer_outcome"] == "confirmed_defect"
        assert c.post("/reviews", json={"inspection_id": "no-such-id", "outcome": "good"}).status_code == 404
        assert c.post("/reviews", json={"inspection_id": body["inspection_id"], "outcome": "maybe"}).status_code == 422
