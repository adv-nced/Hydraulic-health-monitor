"""
streamlit_app.py
Hydraulic System Health Monitor - Web App (hosted version)

Same models, same simulator, same SHAP explanations as the desktop app
(app.py) - just a browser-based UI instead of Tkinter, so it works on any
OS (Mac, Windows, Linux) via a plain link, no installs needed.

Run locally with:   streamlit run streamlit_app.py
Deploy for free on Streamlit Community Cloud (see README) to get a public URL.
"""
import os
import io
import numpy as np
import pandas as pd
import joblib
import streamlit as st
import plotly.graph_objects as go

from simulator import SENSORS, CYCLE_LEN, generate_cycle, real_cycles_available
from features import engineer_features
from model_config import TARGETS
from explain import explain_prediction

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")

GOOD, WARN, BAD = "#33d17a", "#f5b942", "#ef5757"

st.set_page_config(page_title="Hydraulic System Health Monitor", layout="wide", page_icon="🔧")


# ---------------- caching ----------------
@st.cache_resource
def load_models():
    pipelines = {}
    for key in TARGETS:
        pipelines[key] = joblib.load(os.path.join(MODELS_DIR, f"{key}.joblib"))
    return pipelines


def severity_color(n_classes, class_idx, reversed_severity=False):
    frac = class_idx / (n_classes - 1) if n_classes > 1 else 1.0
    if reversed_severity:
        frac = 1.0 - frac
    if frac <= 0.15:
        return BAD
    elif frac < 0.99:
        return WARN
    else:
        return GOOD


def predict_all(feat_df, pipelines):
    results = {}
    for key, cfg in TARGETS.items():
        results[key] = explain_prediction(pipelines[key], cfg["features"], feat_df)
    return results


def render_card(col, key, cfg, res):
    labels = cfg["labels"]
    reversed_sev = cfg.get("reversed_severity", False)
    pred = res["pred_class"]
    proba = res["proba"]
    color = severity_color(len(labels), pred, reversed_sev)

    with col:
        st.subheader(cfg["display_name"])
        st.markdown(f"<div style='font-size:22px;font-weight:700;color:{color}'>{labels[pred].upper()}</div>",
                    unsafe_allow_html=True)
        st.caption(f"Confidence: {proba[pred]*100:.1f}%")

        colors = [severity_color(len(labels), i, reversed_sev) for i in range(len(labels))]
        short_labels = [l if len(l) <= 18 else l[:17] + "…" for l in labels]
        fig = go.Figure(go.Bar(x=proba, y=short_labels, orientation="h", marker_color=colors))
        fig.update_layout(
            height=140, margin=dict(l=0, r=0, t=0, b=0),
            xaxis=dict(range=[0, 1], visible=False),
            yaxis=dict(autorange="reversed"),
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#e6ecf5", size=11),
        )
        st.plotly_chart(fig, width='stretch', config={"displayModeBar": False})

        top_sensors = res["top_sensors"]
        st.markdown("**Most influential sensors**")
        st.write("  ".join(s for s, _ in top_sensors) or "—")

        st.markdown("**Why (feature-level detail)**")
        for fe in res["feature_explanations"][:3]:
            st.write("• " + fe["text"])


# ---------------- sidebar ----------------
st.title("🔧 Hydraulic System Health Monitor")

pipelines = None
load_error = None
try:
    pipelines = load_models()
except Exception as e:
    load_error = str(e)
    st.error(f"Could not load models from `{MODELS_DIR}`. Run `train_real_v2.py` first.\n\nDetails: {e}")

with st.sidebar:
    st.header("Data source")
    mode = st.radio("Choose input", ["Simulate", "Upload Excel"], index=0)

    rng_seed = st.session_state.setdefault("rng_seed", np.random.randint(0, 1_000_000))
    rng = np.random.default_rng(rng_seed)

    uploaded_df = None
    if mode == "Simulate":
        st.caption("Dial in fault severities, then generate a cycle. "
                   + ("Real recorded cycles are used." if real_cycles_available()
                      else "(Falling back to synthetic data - real_cycles.npz not found.)"))
        cooler = st.select_slider("Cooler health", options=[0, 1, 2],
                                   value=2, format_func=lambda i: ["Failing", "Reduced", "Full eff."][i])
        valve = st.select_slider("Valve health", options=[0, 1, 2, 3],
                                  value=3, format_func=lambda i: ["Failing", "Sev. lag", "Small lag", "Optimal"][i])
        pump = st.select_slider("Pump leakage", options=[0, 1, 2],
                                 value=0, format_func=lambda i: ["No leak", "Weak", "Severe"][i])
        accum = st.select_slider("Accumulator health", options=[0, 1, 2, 3],
                                  value=3, format_func=lambda i: ["Failing", "Sev. low", "Slight low", "Optimal"][i])
        run_btn = st.button("▶ Generate cycle & predict", type="primary", width='stretch')
    else:
        st.caption("Upload a .xlsx with 60 rows and columns named exactly: " + ", ".join(SENSORS))
        up = st.file_uploader("Excel file", type=["xlsx", "xls"])
        if up is not None:
            try:
                uploaded_df = pd.read_excel(up)
                st.success(f"Loaded {len(uploaded_df)} rows.")
            except Exception as e:
                st.error(f"Could not read file: {e}")

        # sample template download
        sample_cycle = generate_cycle(2, 3, 0, 3, rng=np.random.default_rng(0))
        sample_df = pd.DataFrame({s: sample_cycle[s] for s in SENSORS})
        sample_df.insert(0, "second", range(1, CYCLE_LEN + 1))
        buf = io.BytesIO()
        sample_df.to_excel(buf, index=False)
        st.download_button("Save sample Excel template", data=buf.getvalue(),
                            file_name="hydraulic_sample_template.xlsx", width='stretch')

        run_btn = st.button("▶ Process first 60-row cycle & predict", type="primary", width='stretch') \
            if uploaded_df is not None else False

# ---------------- main area ----------------
if pipelines is None:
    st.stop()

if "last_results" not in st.session_state:
    st.session_state.last_results = None

if mode == "Simulate" and run_btn:
    with st.spinner("Generating 60-second cycle..."):
        cycle = generate_cycle(cooler, valve, pump, accum, rng=rng)
        feats = pd.DataFrame([engineer_features(cycle)])
        st.session_state.last_results = predict_all(feats, pipelines)

elif mode == "Upload Excel" and run_btn and uploaded_df is not None:
    missing = [s for s in SENSORS if s not in uploaded_df.columns]
    if missing:
        st.error(f"Missing required sensor columns: {', '.join(missing)}")
    elif len(uploaded_df) < CYCLE_LEN:
        st.error(f"File has only {len(uploaded_df)} rows; need at least {CYCLE_LEN}.")
    else:
        with st.spinner("Processing cycle..."):
            block = uploaded_df.iloc[:CYCLE_LEN]
            cycle = {s: block[s].to_numpy(dtype=float) for s in SENSORS}
            feats = pd.DataFrame([engineer_features(cycle)])
            st.session_state.last_results = predict_all(feats, pipelines)

if st.session_state.last_results is None:
    st.info("Set your inputs on the left, then click the button to run a prediction cycle.")
else:
    results = st.session_state.last_results
    c1, c2 = st.columns(2)
    c3, c4 = st.columns(2)
    render_card(c1, "cooler", TARGETS["cooler"], results["cooler"])
    render_card(c2, "valve", TARGETS["valve"], results["valve"])
    render_card(c3, "pump", TARGETS["pump"], results["pump"])
    render_card(c4, "accumulator", TARGETS["accumulator"], results["accumulator"])
