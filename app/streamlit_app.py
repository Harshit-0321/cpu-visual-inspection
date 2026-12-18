"""Streamlit reviewer screen. It only talks to the FastAPI service; no model code runs here.

    streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import base64
import os

import pandas as pd
import requests
import streamlit as st

API_URL = os.environ.get("API_URL", "http://127.0.0.1:8000").rstrip("/")
OUTCOME_LABELS = {"Good": "good", "Confirmed defect": "confirmed_defect", "Unsure": "unsure"}
REC_COLOURS = {"Pass": "green", "Review": "orange", "Flag": "red"}

st.set_page_config(page_title="Capsule inspection", layout="wide")
st.title("CPU-First Visual Inspection: capsule prototype")
st.caption("The score measures how unusual the capsule looks compared with good capsules. It is a recommendation, "
           "not a verdict: the reviewer's decision is recorded separately.")

# ---- service status --------------------------------------------------------
try:
    health = requests.get(f"{API_URL}/health", timeout=5).json()
except requests.RequestException:
    st.error(f"Cannot reach the inspection API at {API_URL}. Start it with: uvicorn api.main:app --port 8000")
    st.stop()
available = health["detectors"]
if not available:
    st.error("The API is running but no fitted detector is loaded. Run the fit and calibrate commands first.")
    st.stop()
st.info(health["note"])

# ---- upload + detector -----------------------------------------------------
left, right = st.columns([2, 1])
with left:
    upload = st.file_uploader("Photo of one capsule", type=None)
with right:
    names = {m: f"{v['name']} ({v['version']})" for m, v in available.items()}
    method = st.selectbox("Detector", list(names), format_func=names.get,
                          index=list(names).index("patch") if "patch" in names else 0)
    run = st.button("Inspect", type="primary", disabled=upload is None)

if run and upload is not None:
    files = {"file": (upload.name, upload.getvalue(), upload.type or "application/octet-stream")}
    resp = requests.post(f"{API_URL}/inspect", files=files, data={"detector": method}, timeout=60)
    if resp.status_code == 200:
        st.session_state["last"] = resp.json()
        st.session_state["last_image"] = upload.getvalue()
    else:
        st.session_state.pop("last", None)
        st.error(resp.json().get("detail", resp.text))

# ---- result ----------------------------------------------------------------
res = st.session_state.get("last")
if res:
    c1, c2 = st.columns(2)
    c1.image(st.session_state["last_image"], caption="Original photo", width="stretch")
    if res["heatmap_png_base64"]:
        c2.image(base64.b64decode(res["heatmap_png_base64"]),
                 caption=f"Heatmap (fixed range {res['display_range'][0]:.3g} to {res['display_range'][1]:.3g}; red = most unusual)",
                 width="stretch")
    rec = res["recommendation"]
    flag_txt = f"{res['flag_cutoff']:.4g}" if res["flag_cutoff"] is not None else "n/a (Pass/Review only)"
    st.markdown(f"### Recommendation: :{REC_COLOURS[rec]}[{rec}]")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Anomaly score", f"{res['score']:.4g}")
    m2.metric("Cutoffs (Review / Flag)", f"{res['review_cutoff']:.4g} / {flag_txt}")
    m3.metric("Model", res["detector_name"], help=f"{res['detector_display_name']} - {res['detector_version']}")
    m4.metric("Processing time", f"{res['timings_ms']['request_ms']:.0f} ms",
              help=f"model {res['timings_ms']['model_ms']:.1f} ms, preprocessing {res['timings_ms']['preprocess_ms']:.1f} ms")

    st.subheader("Reviewer verdict")
    if not res["saved_to_history"]:
        st.warning(f"This inspection was not stored, so a review cannot be saved. {res['history_status']}")
    else:
        verdict = st.radio("What did you see?", list(OUTCOME_LABELS), horizontal=True, key=f"v_{res['inspection_id']}")
        if st.button("Save review"):
            r = requests.post(f"{API_URL}/reviews", json={"inspection_id": res["inspection_id"],
                                                         "outcome": OUTCOME_LABELS[verdict]}, timeout=10)
            if r.status_code == 201 and r.json().get("saved"):
                st.success("Review saved")       # shown only after the database confirmed the row
            else:
                st.error(r.json().get("detail", f"Review not saved (HTTP {r.status_code})."))

# ---- history ---------------------------------------------------------------
st.subheader("Recent inspections")
h = requests.get(f"{API_URL}/inspections", params={"limit": 20}, timeout=10)
if h.status_code == 200:
    rows = h.json()["inspections"]
    if rows:
        df = pd.DataFrame(rows)[["created_at", "image_name", "detector_name", "detector_version", "score",
                                 "recommendation", "reviewer_outcome", "latency_ms"]]
        st.dataframe(df, width="stretch", hide_index=True)
    else:
        st.write("No inspections stored yet.")
else:
    st.warning(f"History is unavailable right now (database not connected). Inspection still works. "
               f"Details: {h.json().get('detail', h.status_code)}")
