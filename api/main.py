"""FastAPI service. Start from the repository root:

    uvicorn api.main:app --host 127.0.0.1 --port 8000

Fitted models are loaded ONCE at start-up and reused for every request.
Inspection works even when MySQL is down; history and reviews then return 503.
"""
from __future__ import annotations

import base64
import logging
import os
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import cv2
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from inspection import detectors
from inspection.config import resolve
from inspection.data import ImageReadError, decode_image_bytes
from inspection.db import DatabaseUnavailable, ReviewStore, _load_dotenv, utc_now
from inspection.viz import heatmap_overlay

log = logging.getLogger("inspection.api")
MAX_UPLOAD_BYTES = 20 * 1024 * 1024
PROTOTYPE_NOTE = ("Prototype: expects one capsule per photo, under conditions similar to the MVTec AD benchmark "
                  "(light background, capsule horizontal, similar lighting).")
STATE: dict = {"detectors": {}, "store": None}


@asynccontextmanager
async def lifespan(app: FastAPI):
    _load_dotenv()
    models_dir = resolve(os.environ.get("MODELS_DIR", "artifacts/mvtec_ad/models"))
    for method in detectors.METHODS:
        try:
            det = detectors.load(method, models_dir)
            if det.cutoffs is None:
                raise RuntimeError("not calibrated")
            STATE["detectors"][method] = det
            log.info("Loaded %s (%s)", method, det.version)
        except Exception as e:  # a missing model should not stop the other one from serving
            log.warning("Detector '%s' not loaded from %s: %s", method, models_dir, e)
    STATE["store"] = ReviewStore.from_env()
    from inspection import quality
    from inspection.config import load_config
    STATE["quality_ref"] = quality.load_reference(models_dir / "quality_reference.json")
    STATE["quality_settings"] = load_config().get("quality")
    yield
    STATE["detectors"].clear()


app = FastAPI(title="CPU-First Visual Inspection", version="0.1.0", lifespan=lifespan)


class ReviewIn(BaseModel):
    inspection_id: str
    outcome: Literal["good", "confirmed_defect", "unsure"]


@app.get("/health")
def health():
    store: ReviewStore = STATE["store"]
    return {
        "detectors": {m: {"name": d.display_name, "version": d.version} for m, d in STATE["detectors"].items()},
        "database_available": bool(store and store.available()),
        "note": PROTOTYPE_NOTE,
    }


@app.post("/inspect")
def inspect(file: UploadFile = File(...), detector: str = Form("patch")):
    t_start = time.perf_counter()
    if detector not in STATE["detectors"]:
        raise HTTPException(400, f"Detector '{detector}' is not available. Loaded: {sorted(STATE['detectors'])}")
    data = file.file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "File is larger than 20 MB.")
    try:
        image = decode_image_bytes(data)
    except ImageReadError as e:
        raise HTTPException(422, f"Could not read this file as an image: {e} Please upload a PNG or JPEG photo of one capsule.")

    det = STATE["detectors"][detector]
    result = det.inspect(image)                       # same code path as the benchmark
    photo_quality = None
    if STATE.get("quality_ref") and STATE.get("quality_settings"):
        from inspection import quality
        t_q = time.perf_counter()
        photo_quality = quality.check(image, STATE["quality_ref"], STATE["quality_settings"])
        photo_quality["check_ms"] = (time.perf_counter() - t_q) * 1000
    recommendation = det.recommend(result.score)
    overlay = heatmap_overlay(image, result.map_in_original(), det.display_range)
    scale = 800 / max(overlay.shape[:2])
    if scale < 1:
        overlay = cv2.resize(overlay, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    ok, png = cv2.imencode(".png", overlay)
    latency_ms = (time.perf_counter() - t_start) * 1000  # decode + inspect + heatmap (excludes upload transfer)

    record = {
        "inspection_id": str(uuid.uuid4()),
        "created_at": utc_now(),
        "image_name": (file.filename or "")[:255],
        "detector_name": detector,
        "detector_version": det.version,
        "score": float(result.score),
        "recommendation": recommendation,
        "review_cutoff": float(det.cutoffs["review"]),
        "flag_cutoff": det.cutoffs.get("flag"),
        "latency_ms": latency_ms,
        "model_ms": float(result.timings_ms["model_ms"]),
    }
    try:
        STATE["store"].save_inspection(record)
        saved, history_status = True, "saved"
    except DatabaseUnavailable as e:
        saved, history_status = False, f"History unavailable: {e}"

    return {
        **{k: v for k, v in record.items() if k != "created_at"},
        "created_at": record["created_at"].isoformat() + "Z",
        "detector_display_name": det.display_name,
        "timings_ms": {**result.timings_ms, "request_ms": latency_ms},
        "display_range": det.display_range,
        "heatmap_png_base64": base64.b64encode(png.tobytes()).decode("ascii") if ok else None,
        "saved_to_history": saved,
        "history_status": history_status,
        "photo_quality": photo_quality,
        "note": PROTOTYPE_NOTE,
    }


@app.post("/reviews", status_code=201)
def save_review(review: ReviewIn):
    try:
        row = STATE["store"].save_review(review.inspection_id, review.outcome)
    except KeyError:
        raise HTTPException(404, "Unknown inspection_id (it may not have been saved because the database was down).")
    except DatabaseUnavailable as e:
        raise HTTPException(503, f"Review NOT saved: database unavailable ({e}).")
    return {"saved": True, "review": {**row, "reviewed_at": row["reviewed_at"].isoformat() + "Z"}}


@app.get("/inspections")
def recent_inspections(limit: int = Query(20, ge=1, le=200)):
    try:
        rows = STATE["store"].recent(limit)
    except DatabaseUnavailable as e:
        raise HTTPException(503, f"History unavailable: {e}")
    for r in rows:
        for k in ("created_at", "reviewed_at"):
            if r.get(k) is not None:
                r[k] = r[k].isoformat() + "Z"
    return {"inspections": rows}


@app.get("/benchmarks")
def benchmarks():
    """Clean test-set results per detector from the last 'evaluate' run (reports/mvtec_ad/metrics.json)."""
    import json
    path = resolve("reports/mvtec_ad/metrics.json")
    if not path.exists():
        return {"available": False, "methods": {}}
    s = json.loads(path.read_text(encoding="utf-8"))
    out = {}
    for m, v in s.get("methods", {}).items():
        c = v["conditions"]["clean"]
        out[m] = {"version": v["version"], "image_auroc": c["image_auroc"],
                  "defect_recall": c["defect_recall_review_or_flag"], "good_alarms": c["good_sent_to_review_or_flag"],
                  "pixel_ap": c["pixel_ap_all_test_images"], "detector_ms_median": c["timing_ms"]["total_ms"]["median"]}
    return {"available": True, "label": s.get("label"), "cpu": s.get("environment", {}).get("cpu"), "methods": out}


# ---- web front end (web/index.html, app.js, styles.css); it only calls the endpoints above ----
WEB_DIR = Path(__file__).resolve().parent.parent / "web"
if WEB_DIR.is_dir():
    app.mount("/app", StaticFiles(directory=WEB_DIR, html=True), name="web")

    @app.get("/", include_in_schema=False)
    def root():
        return RedirectResponse("/app/")
