"""PyStructTwin — Interactive Structural Health Monitoring (SHM) Digital Twin."""

from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from src.physics_engine.building_fem import ShearBuildingTwin
from src.modal_analysis.fdd import extract_modes_fdd
from src.dataset.generate_scenarios import extract_damage_features
from src.ml.damage_diagnoser import StructuralDamageDiagnoser
from src.validation.benchmark_validator import quantize_mems_accel


st.set_page_config(
    page_title="PyStructTwin | Structural Digital Twin",
    page_icon="🏗️",
    layout="wide",
)


@st.cache_resource
def load_twin_and_model():
    twin = ShearBuildingTwin()
    base = twin.solve_eigen(temperature_c=20.0)
    model = StructuralDamageDiagnoser.load(ROOT / "models" / "pystructtwin_diagnoser.joblib")
    return twin, base, model


twin, base, model = load_twin_and_model()
base_freqs = base.frequencies_hz[:3]
base_modes = base.mode_shapes[:, :3]

st.title("🏗️ PyStructTwin — Structural Health Monitoring Digital Twin")
st.caption(
    "Physics-Informed Operational Modal Analysis (FDD / SSI-COV) + Hierarchical AI Damage Diagnostics "
    "| Resilient to MENA Thermal Cycles & 16-Bit MEMS Sensor Quantization"
)

# Sidebar Controls
st.sidebar.header("🎛️ Twin Simulation Controls")
temp_c = st.sidebar.slider("Ambient Temperature (°C)", min_value=5.0, max_value=45.0, value=20.0, step=1.0)
damaged_story = st.sidebar.selectbox(
    "Inject Structural Damage at Story",
    options=[0] + list(range(1, 11)),
    format_func=lambda s: "0 — None (Healthy Structure)" if s == 0 else f"Story {s}",
)
severity_pct = st.sidebar.slider(
    "Stiffness Loss Severity (%)",
    min_value=0,
    max_value=50,
    value=0 if damaged_story == 0 else 28,
    step=2,
    disabled=(damaged_story == 0),
)
use_mems_16bit = st.sidebar.checkbox("Simulate 16-Bit MEMS ADC (ADXL355 ±2g)", value=True)
seed = st.sidebar.number_input("Ambient Excitation Seed", min_value=1, max_value=9999, value=42)

# Run Simulation + OMA + AI Diagnosis
damage_factors = np.ones(10)
if damaged_story > 0 and severity_pct > 0:
    damage_factors[damaged_story - 1] = 1.0 - (severity_pct / 100.0)

sim = twin.simulate_ambient(
    duration_s=120.0,
    fs_hz=100.0,
    damage_factors=damage_factors,
    temperature_c=temp_c,
    seed=int(seed),
)
accel = quantize_mems_accel(sim["accel_noisy"]) if use_mems_16bit else sim["accel_noisy"]
fdd_res = extract_modes_fdd(accel, fs_hz=100.0, n_modes=3, nperseg=4096)
feats = extract_damage_features(fdd_res.peak_freqs_hz, fdd_res.mode_shapes, base_freqs, base_modes)
report = model.predict_single(feats)

# Top Status Banner
if report.is_damaged:
    st.error(
        f"🚨 **STRUCTURAL DAMAGE DETECTED** — Localized at **Story {report.damaged_story}** "
        f"(Confidence: **{report.damage_probability * 100:.1f}%**, "
        f"Estimated Stiffness Loss: **{report.predicted_severity_pct:.1f}%**)"
    )
else:
    st.success(
        f"✅ **STRUCTURE HEALTHY** — No local stiffness anomaly detected at **{temp_c:.0f}°C** "
        f"(Damage Probability: **{report.damage_probability * 100:.1f}%**)"
    )

# KPI Metrics Row
c1, c2, c3, c4 = st.columns(4)
df1_pct = ((fdd_res.peak_freqs_hz[0] - base_freqs[0]) / base_freqs[0]) * 100.0
c1.metric("Identified Mode 1 (f₁)", f"{fdd_res.peak_freqs_hz[0]:.3f} Hz", f"{df1_pct:+.2f}% vs 20°C Ref")
c2.metric("Identified Mode 2 (f₂)", f"{fdd_res.peak_freqs_hz[1]:.3f} Hz")
c3.metric("Curvature Spike Ratio", f"{feats['curv_spike_ratio_m1']:.2f}x", "Thermal-Invariant Indicator")
c4.metric(
    "AI Diagnosis",
    f"Story {report.damaged_story}" if report.is_damaged else "Intact",
    f"{report.predicted_severity_pct:.1f}% loss" if report.is_damaged else "0.0% loss",
)

tab_twin, tab_oma, tab_audit = st.tabs(
    ["🏢 10-Story Mode Shape & Curvature", "📈 FDD Spectral Peaks & Acceleration", "🛡️ Benchmark & Hardware Audit"]
)

with tab_twin:
    stories = np.arange(1, 11)
    curv_shifts = np.array([feats[f"dcurv_m1_s{s}"] for s in stories])

    m1_curr = fdd_res.mode_shapes[:, 0].copy()
    if np.dot(m1_curr, base_modes[:, 0]) < 0:
        m1_curr = -m1_curr

    fig_struct = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=(
            "Mode 1 Normalized Lateral Profile (φ₁)",
            "Inter-Story Curvature Shift (|Δφ₁''|) — Localizes Damage",
        ),
    )
    fig_struct.add_trace(
        go.Scatter(
            x=np.insert(base_modes[:, 0], 0, 0.0),
            y=np.arange(0, 11),
            mode="lines+markers",
            name="20°C Healthy Baseline",
            line=dict(dash="dash", color="#64748b"),
        ),
        row=1,
        col=1,
    )
    fig_struct.add_trace(
        go.Scatter(
            x=np.insert(m1_curr, 0, 0.0),
            y=np.arange(0, 11),
            mode="lines+markers",
            name="Current Twin State",
            line=dict(color="#ef4444" if report.is_damaged else "#10b981", width=3),
        ),
        row=1,
        col=1,
    )
    fig_struct.add_trace(
        go.Bar(
            x=curv_shifts,
            y=stories,
            orientation="h",
            name="Curvature Shift",
            marker_color=["#ef4444" if (report.is_damaged and s == report.damaged_story) else "#3b82f6" for s in stories],
        ),
        row=1,
        col=2,
    )
    fig_struct.update_yaxes(title_text="Story Level (0 = Base)", dtick=1)
    fig_struct.update_layout(height=460, margin=dict(t=50, b=30))
    st.plotly_chart(fig_struct, use_container_width=True)

with tab_oma:
    sv1_db = 10.0 * np.log10(np.maximum(fdd_res.singular_values[:, 0], 1e-16))
    fig_psd = go.Figure()
    fig_psd.add_trace(go.Scatter(x=fdd_res.freqs_hz, y=sv1_db, mode="lines", name="1st Singular Value (SV₁)"))
    for idx, pf in enumerate(fdd_res.peak_freqs_hz, start=1):
        fig_psd.add_vline(x=pf, line_dash="dot", line_color="#ef4444", annotation_text=f"Mode {idx}: {pf:.2f} Hz")
    fig_psd.update_xaxes(range=[0.2, 6.5], title_text="Frequency (Hz)")
    fig_psd.update_yaxes(title_text="Singular Value Magnitude (dB)")
    fig_psd.update_layout(title="Frequency Domain Decomposition (Welch CPSD SVD)", height=360)
    st.plotly_chart(fig_psd, use_container_width=True)

    t_slice = np.arange(min(1000, accel.shape[0])) / 100.0
    fig_acc = go.Figure()
    fig_acc.add_trace(go.Scatter(x=t_slice, y=accel[: len(t_slice), 9], mode="lines", name="Roof (Story 10)"))
    fig_acc.add_trace(go.Scatter(x=t_slice, y=accel[: len(t_slice), 4], mode="lines", name="Mid-Height (Story 5)"))
    fig_acc.update_layout(
        title="Simulated Ambient Floor Accelerations (First 10 Seconds)",
        xaxis_title="Time (s)",
        yaxis_title="Acceleration (m/s²)",
        height=300,
    )
    st.plotly_chart(fig_acc, use_container_width=True)

with tab_audit:
    summary_path = ROOT / "reports" / "validation_summary.json"
    if summary_path.exists():
        audit = json.loads(summary_path.read_text())
        k1, k2, k3 = st.columns(3)
        k1.metric("Holdout Detection Accuracy", f"{audit['holdout_detection_accuracy'] * 100:.1f}%")
        k2.metric("Holdout Story Localization", f"{audit['holdout_story_accuracy'] * 100:.1f}%")
        k3.metric("LANL 3-Story Benchmark", "PASSED" if audit["lanl_3story_benchmark"]["localization_passed"] else "CHECK")
        st.json(audit)
    else:
        st.info("Run `python -m src.validation.benchmark_validator` to generate the audit report.")
