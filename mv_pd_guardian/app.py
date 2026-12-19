from __future__ import annotations

import io
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from core.database import (
    get_all_assets,
    get_diagnostic_logs,
    init_db,
    record_diagnostic_result,
    register_asset,
)
from core.maintenance_engine import compute_health_and_maintenance
from core.ml_pipeline import (
    CLASS_NAMES,
    MODEL_SAVE_PATH,
    load_model_bundle,
    predict_from_features,
    run_unsupervised_analysis,
    save_model_bundle,
    train_and_evaluate_models,
)
from core.signal_processing import (
    FEATURE_NAMES,
    build_benchmark_dataset,
    decompose_and_extract_features,
    generate_power_cycle_waveform,
    segment_pd_pulses,
)
from data.sample_schema import build_sample_csv_bytes

st.set_page_config(
    page_title="MV-PD Guardian | AI Condition Monitoring & Predictive Maintenance",
    page_icon="⚡",
    layout="wide",
)

HUMAN_IN_THE_LOOP_TEXT = (
    "Electrical isolation, switching, and equipment replacement decisions must "
    "remain strictly under qualified utility personnel and approved SOPs. "
    "AI/diagnostic outputs never independently authorize field actions."
)
def _validate_and_tag_waveform(
    df_wave: pd.DataFrame,
    grid_freq_hz: float,
    source_name: str,
    is_uploaded: bool,
) -> Tuple[pd.DataFrame, str, List[str]]:
    warnings: List[str] = []
    out = df_wave.copy()

    if "hfct_signal" not in out.columns:
        raise ValueError("Uploaded CSV must contain a 'hfct_signal' column.")

    out["hfct_signal"] = pd.to_numeric(out["hfct_signal"], errors="coerce").fillna(0.0)
    n = len(out)

    if "time_ms" not in out.columns:
        period_ms = 1000.0 / max(1.0, float(grid_freq_hz))
        out["time_ms"] = np.linspace(0.0, period_ms, n, endpoint=False)
        warnings.append("Missing 'time_ms' column; synthesized phase-reference timeline from grid frequency.")
    else:
        out["time_ms"] = pd.to_numeric(out["time_ms"], errors="coerce").ffill().bfill().fillna(0.0)

    if "voltage_kv" not in out.columns:
        t_s = out["time_ms"].to_numpy(dtype=np.float64) / 1e3
        out["voltage_kv"] = np.sin(2.0 * np.pi * float(grid_freq_hz) * t_s)
        warnings.append("Missing 'voltage_kv' column; using unit sine reference for PRPD phase mapping.")

    dataset_source = "uploaded_real_or_external_csv" if is_uploaded else "synthetic_simulation"
    out["dataset_source"] = dataset_source
    return out, source_name, warnings


def _build_prpd_figure(
    df_wave: pd.DataFrame,
    pulse_indices: List[int],
    grid_freq_hz: float,
) -> go.Figure:
    time_ms = df_wave["time_ms"].to_numpy(dtype=np.float64)
    hfct = df_wave["hfct_signal"].to_numpy(dtype=np.float64)
    period_ms = 1000.0 / max(1.0, float(grid_freq_hz))

    valid_idx = [i for i in pulse_indices if 0 <= i < len(hfct)]
    phases_deg = ((time_ms[valid_idx] % period_ms) / period_ms) * 360.0 if valid_idx else np.array([])
    amps_pu = np.abs(hfct[valid_idx]) if valid_idx else np.array([])

    phase_grid = np.linspace(0.0, 360.0, 360)
    voltage_ref = np.sin(np.deg2rad(phase_grid))

    fig = make_subplots(specs=[[{"secondary_y": True}]])
    if len(valid_idx):
        fig.add_trace(
            go.Scatter(
                x=phases_deg,
                y=amps_pu,
                mode="markers",
                name="PRPD Pulses (|HFCT| p.u.)",
                marker=dict(size=6, opacity=0.75),
            ),
            secondary_y=False,
        )

    fig.add_trace(
        go.Scatter(
            x=phase_grid,
            y=voltage_ref,
            mode="lines",
            name="Phase Reference (sin φ)",
            line=dict(dash="dash"),
        ),
        secondary_y=True,
    )

    fig.update_layout(
        title="Phase-Resolved Partial Discharge (PRPD) Pattern",
        height=380,
        margin=dict(l=20, r=20, t=45, b=20),
    )
    fig.update_xaxes(title_text="Phase Angle (degrees, 0°–360°)", range=[0, 360])
    fig.update_yaxes(title_text="Pulse Amplitude (p.u.)", secondary_y=False)
    fig.update_yaxes(title_text="Reference Voltage (norm.)", secondary_y=True, showgrid=False)
    return fig

# --- Top Helpers ---
def _field(obj: Any, key: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _compute_severity_index(peak_amp_pu: float, pulse_rate_pps: float) -> float:
    """Uncalibrated 0-100 proxy until IEC 60270 reference calibration is established."""
    amp_term = min(1.0, max(0.0, float(peak_amp_pu) / 0.15))
    rate_term = min(1.0, max(0.0, float(pulse_rate_pps) / 2000.0))
    return round(100.0 * (0.65 * amp_term + 0.35 * rate_term), 2)


def _safe_predict(
    bundle: Any,
    features: Dict[str, float],
    fallback_label: str = "Internal",
) -> Tuple[str, float]:
    if bundle is None:
        return fallback_label, 0.0
    try:
        feature_df = pd.DataFrame(
            [[float(features.get(col, 0.0)) for col in FEATURE_NAMES]],
            columns=FEATURE_NAMES,
        )
        res = predict_from_features(bundle, feature_df)
    except TypeError:
        try:
            res = predict_from_features(bundle, features)
        except Exception:
            return fallback_label, 0.0
    except Exception:
        return fallback_label, 0.0

    if isinstance(res, dict):
        label = str(res.get("predicted_class", res.get("label", fallback_label)))
        conf = float(res.get("confidence", res.get("probability", 0.0)))
        return label, conf
    if isinstance(res, (tuple, list)) and len(res) >= 2:
        return str(res[0]), float(res[1] or 0.0)
    if isinstance(res, (pd.Series, np.ndarray, list)) and len(res) > 0:
        return str(res[0]), 0.0
    return str(res), 0.0


def _safe_register_asset(
    asset_id: str,
    asset_type: str,
    voltage_kv: float,
    age_years: float,
    lat: float,
    lon: float,
    location_label: str,
) -> Tuple[bool, str]:
    clean_id = asset_id.strip()
    if not clean_id:
        return False, "Asset ID cannot be empty."

    existing = get_all_assets()
    if isinstance(existing, pd.DataFrame) and not existing.empty:
        id_col = "asset_id" if "asset_id" in existing.columns else existing.columns[0]
        if clean_id in set(existing[id_col].astype(str)):
            return False, f"Asset ID '{clean_id}' already exists. Use a unique ID to avoid silent overwrite."

    try:
        res = register_asset(
            asset_id=clean_id,
            asset_type=asset_type,
            voltage_kv=voltage_kv,
            age_years=age_years,
            lat=lat,
            lon=lon,
            location_label=location_label,
            allow_overwrite=False,
        )
    except TypeError:
        try:
            res = register_asset(
                asset_id=clean_id,
                asset_type=asset_type,
                voltage_kv=voltage_kv,
                age_years=age_years,
                lat=lat,
                lon=lon,
                location_label=location_label,
            )
        except TypeError:
            register_asset(clean_id, asset_type, voltage_kv, age_years, lat, lon)
            return True, f"Registered asset '{clean_id}'."

    if isinstance(res, dict):
        return bool(res.get("ok", True)), str(res.get("message", f"Registered asset '{clean_id}'."))
    if isinstance(res, (tuple, list)) and len(res) >= 2:
        return bool(res[0]), str(res[1])
    return True, f"Registered asset '{clean_id}'."

def _build_waveform_figure(df_wave: pd.DataFrame, pulse_indices: List[int]) -> go.Figure:
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.08,
        subplot_titles=("Power-Cycle Voltage (kV)", "HFCT Signal & Detected Pulses (p.u.)"),
    )
    x_axis = df_wave["time_ms"] if "time_ms" in df_wave.columns else np.arange(len(df_wave))

    if "voltage_kv" in df_wave.columns:
        fig.add_trace(
            go.Scatter(x=x_axis, y=df_wave["voltage_kv"], name="Voltage (kV)", mode="lines"),
            row=1,
            col=1,
        )

    hfct = df_wave["hfct_signal"].to_numpy(dtype=np.float64)
    fig.add_trace(
        go.Scatter(x=x_axis, y=hfct, name="HFCT (p.u.)", mode="lines"),
        row=2,
        col=1,
    )

    if pulse_indices:
        valid_idx = [i for i in pulse_indices if 0 <= i < len(hfct)]
        if valid_idx:
            px = [x_axis.iloc[i] if hasattr(x_axis, "iloc") else x_axis[i] for i in valid_idx]
            py = [hfct[i] for i in valid_idx]
            fig.add_trace(
                go.Scatter(
                    x=px,
                    y=py,
                    name="Segmented Pulses",
                    mode="markers",
                    marker=dict(size=7, symbol="circle-open"),
                ),
                row=2,
                col=1,
            )

    fig.update_layout(height=480, margin=dict(l=20, r=20, t=40, b=20))
    fig.update_xaxes(title_text="Time (ms)", row=2, col=1)
    return fig


def _render_assessment_metrics(
    assessment: Any,
    estimated_severity_index: float,
    pulse_rate_pps: float,
) -> None:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Est. Severity Index", f"{estimated_severity_index:.1f} / 100")
    c2.metric("Pulse Rate (PPS)", f"{pulse_rate_pps:.1f} pulses/s")

    pdiv_ratio = _field(assessment, "measured_pdiv_ratio")
    c3.metric(
        "Measured PDIV Ratio",
        f"{pdiv_ratio:.3f}" if isinstance(pdiv_ratio, (int, float)) else "Not measured",
    )

    hi_val = _field(assessment, "health_index", "-")
    rul_val = _field(
        assessment,
        "heuristic_remaining_life_years",
        _field(assessment, "remaining_useful_life_years", 0.0),
    )
    c4.metric(
        "Health Index / Heuristic Life",
        f"HI {hi_val}/5 · {float(rul_val or 0.0):.1f} yr",
    )

    st.caption(
        "Severity Index is an uncalibrated proxy (not IEC 60270 pC). "
        "Remaining life is a heuristic estimate (age baseline + HI cap), not a validated predictive RUL model."
    )

    notes = _field(assessment, "notes", [])
    action = _field(assessment, "recommended_action", "Review waveform and escalate to utility engineering.")
    sensor = _field(assessment, "recommended_sensor", "HFCT / UHF / Acoustic")
    st.write(f"**Recommended Sensor:** {sensor}")
    st.write(f"**Recommended Action:** {action}")

    checklist = _field(assessment, "checklist", [])
    if checklist:
        st.markdown("**Engineering Verification Checklist**")
        for item in checklist:
            st.markdown(f"- {item}")

    guardrail_text = notes[-1] if isinstance(notes, (list, tuple)) and notes else HUMAN_IN_THE_LOOP_TEXT
    st.info(guardrail_text)


# --- Initialization ---
init_db()
if "model_bundle" not in st.session_state:
    st.session_state["model_bundle"] = load_model_bundle(MODEL_SAVE_PATH) if MODEL_SAVE_PATH else None


# --- Sidebar Controls ---
st.sidebar.title("MV-PD Guardian")
st.sidebar.caption("Prototype diagnostic workbench — synthetic demo seed data unless real captures are uploaded.")

asset_type = st.sidebar.selectbox("Asset Type", ["MV Cable", "MV Switchgear"])
defect_mode = st.sidebar.selectbox(
    "Simulated Defect Profile",
    list(CLASS_NAMES) if CLASS_NAMES else ["Internal", "Surface", "Corona"],
)
grid_freq_hz = st.sidebar.selectbox("Grid Frequency (Hz)", [50.0, 60.0], index=0)
cycles = st.sidebar.slider("Power Cycles", min_value=1, max_value=5, value=1)
age_years = st.sidebar.number_input("Asset Age (years)", min_value=0.0, max_value=60.0, value=9.0, step=0.5)

operating_voltage_kv = st.sidebar.number_input(
    "Operating Voltage (kV)",
    min_value=0.1,
    max_value=132.0,
    value=11.0,
    step=0.5,
)
has_measured_pdiv = st.sidebar.checkbox(
    "Measured PDIV available (step-voltage / off-line test)",
    value=False,
)
measured_pdiv_kv: Optional[float] = (
    st.sidebar.number_input(
        "Measured PDIV (kV)",
        min_value=0.1,
        max_value=132.0,
        value=12.0,
        step=0.5,
    )
    if has_measured_pdiv
    else None
)

pulse_threshold = st.sidebar.slider("Pulse Segmentation Threshold (p.u.)", 0.005, 0.20, 0.025, 0.005)
seed = st.sidebar.number_input("Random Seed", min_value=0, max_value=99999, value=42, step=1)

# --- Header ---
st.title("MV-PD Guardian — AI Condition Monitoring Prototype")
st.caption(
    "Metrological P0-aligned prototype: anti-aliased waveform resampling, PPS = N/T, "
    "Estimated Signal Severity Index, explicit PDIV gating, and heuristic remaining-life framing."
)

tab_diag, tab_ml, tab_assets = st.tabs(
    ["Waveform & Diagnostics", "ML Benchmark & Clustering", "Assets, Logs & GIS"]
)

# --- Tab 1: Waveform & Diagnostics ---
with tab_diag:
    uploaded_csv = st.file_uploader("Upload HFCT Waveform CSV (optional)", type=["csv"])
    st.download_button(
        "Download Sample CSV Schema",
        data=build_sample_csv_bytes(),
        file_name="mv_pd_sample_schema.csv",
        mime="text/csv",
    )

    if uploaded_csv is not None:
        df_wave = pd.read_csv(io.BytesIO(uploaded_csv.getvalue()))
        source_label = f"Uploaded CSV ({uploaded_csv.name})"
    else:
        df_wave = generate_power_cycle_waveform(
            defect_type=defect_mode,
            grid_freq_hz=float(grid_freq_hz),
            cycles=int(cycles),
            samples_per_cycle=25_000,
            voltage_kv=float(operating_voltage_kv),
            seed=int(seed),
        )
        source_label = f"Synthetic Simulation ({defect_mode})"
        is_uploaded_csv = uploaded_csv is not None
        raw_source_name = (
            f"Uploaded CSV ({uploaded_csv.name})"
            if is_uploaded_csv
            else f"Synthetic Simulation ({defect_mode})"
        )
        try:
            df_wave, source_label, wave_warnings = _validate_and_tag_waveform(
                df_wave,
                grid_freq_hz=float(grid_freq_hz),
                source_name=raw_source_name,
                is_uploaded=is_uploaded_csv,
            )
        except ValueError as exc:
            st.error(str(exc))
            st.stop()

        if is_uploaded_csv:
            st.info("Dataset Source: **External / Uploaded CSV** — kept separate from synthetic benchmark training.")
        else:
            st.caption("Dataset Source: **Synthetic Simulation** — prototype waveform, not a field capture.")

        for w in wave_warnings:
            st.warning(w)
    hfct_signal = df_wave["hfct_signal"].to_numpy(dtype=np.float64)
    pulse_indices = segment_pd_pulses(hfct_signal, threshold_pu=float(pulse_threshold))

    if "time_ms" in df_wave.columns and len(df_wave) > 1:
        duration_s = max(1e-9, float((df_wave["time_ms"].iloc[-1] - df_wave["time_ms"].iloc[0]) / 1e3))
    else:
        duration_s = float(cycles) / float(grid_freq_hz)

    pulse_rate_pps = len(pulse_indices) / duration_s
    peak_amp_pu = float(np.max(np.abs(hfct_signal))) if len(hfct_signal) else 0.0
    estimated_severity_index = _compute_severity_index(peak_amp_pu, pulse_rate_pps)

    _, dwt_features = decompose_and_extract_features(hfct_signal, wavelet="sym7", level=4)
    predicted_class, confidence = _safe_predict(
        st.session_state.get("model_bundle"),
        dwt_features,
        fallback_label=defect_mode,
    )

    st.subheader(f"Active Source: {source_label}")
    st.plotly_chart(_build_waveform_figure(df_wave, pulse_indices), use_container_width=True)
    st.plotly_chart(
            _build_prpd_figure(df_wave, pulse_indices, grid_freq_hz=float(grid_freq_hz)),
            use_container_width=True,
        )
    st.markdown(
        f"**Classification Status:** `{predicted_class}` "
        + (f"(confidence: {confidence:.2f})" if confidence > 0 else "(no trained bundle loaded; showing profile)")
    )

    assets_df = get_all_assets()
    asset_ids = (
        assets_df["asset_id"].astype(str).tolist()
        if isinstance(assets_df, pd.DataFrame) and not assets_df.empty and "asset_id" in assets_df.columns
        else ["DEMO-MV-01"]
    )
    selected_asset_id = st.selectbox("Target Asset ID for Assessment", asset_ids)

    try:
        assessment = compute_health_and_maintenance(
            asset_id=selected_asset_id,
            asset_type=asset_type,
            pd_type=predicted_class,
            estimated_severity_index=estimated_severity_index,
            pulse_rate_pps=pulse_rate_pps,
            age_years=float(age_years),
            operating_voltage_kv=float(operating_voltage_kv),
            measured_pdiv_kv=measured_pdiv_kv,
        )
    except TypeError:
        assessment = compute_health_and_maintenance(
            selected_asset_id,
            asset_type,
            predicted_class,
            estimated_severity_index,
            pulse_rate_pps,
            float(age_years),
            float(operating_voltage_kv),
        )

    _render_assessment_metrics(assessment, estimated_severity_index, pulse_rate_pps)

    if st.button("Save Diagnostic Snapshot to SQLite Log"):
        pdiv_ratio_val = _field(assessment, "measured_pdiv_ratio")
        pdiv_ratio_db = float(pdiv_ratio_val) if isinstance(pdiv_ratio_val, (int, float)) else 0.0
        rul_db = float(
            _field(
                assessment,
                "heuristic_remaining_life_years",
                _field(assessment, "remaining_useful_life_years", 0.0),
            )
            or 0.0
        )
        action_text = str(
            _field(assessment, "recommended_action", "Review waveform and escalate.")
        )
        classifier_label = (
            "Loaded Bundle" if st.session_state.get("model_bundle") is not None else "Profile Fallback"
        )

        try:
            record_diagnostic_result(
                asset_id=selected_asset_id,
                pd_type=predicted_class,
                confidence=float(confidence),
                apparent_charge_pc=estimated_severity_index,
                pulse_rate_pps=float(pulse_rate_pps),
                pdiv_ratio=pdiv_ratio_db,
                health_index=int(_field(assessment, "health_index", 3)),
                rul_years=rul_db,
                classifier_used=classifier_label,
                action_summary=f"{action_text} | {source_label} | PDIV_meas={measured_pdiv_kv}",
            )
            st.success("Diagnostic log saved (local SQLite).")
        except Exception as exc:
            st.warning(f"Could not save log with current schema: {exc}")

# --- Tab 2: ML Benchmark & Clustering ---
with tab_ml:
    st.warning(
        "Benchmark dataset below is generated synthetically for controlled prototyping. "
        "High synthetic scores do not establish real-field PD classification accuracy."
    )
    pulses_per_class = st.slider("Synthetic Pulses per Class", 20, 150, 60, 10)

    if st.button("Run Synthetic Benchmark & Train Models"):
        bench_df = build_benchmark_dataset(pulses_per_class=int(pulses_per_class), seed=int(seed))
        metrics, bundle = train_and_evaluate_models(bench_df)
        st.session_state["model_bundle"] = bundle
        try:
            save_model_bundle(bundle, MODEL_SAVE_PATH)
        except Exception:
            pass
        st.dataframe(
            pd.DataFrame(metrics) if not isinstance(metrics, pd.DataFrame) else metrics,
            use_container_width=True,
        )

    if st.button("Run Unsupervised Clustering Preview"):
        bench_df = build_benchmark_dataset(pulses_per_class=int(pulses_per_class), seed=int(seed))
        cluster_out = run_unsupervised_analysis(bench_df)
        if isinstance(cluster_out, dict) and "embedding_df" in cluster_out:
            emb_df = cluster_out["embedding_df"]
            color_col = "kmeans_cluster" if "kmeans_cluster" in emb_df.columns else emb_df.columns[-1]
            fig_c = go.Figure(
                data=[
                    go.Scatter(
                        x=emb_df.iloc[:, 0],
                        y=emb_df.iloc[:, 1],
                        mode="markers",
                        marker=dict(color=emb_df[color_col], showscale=True),
                    )
                ]
            )
            fig_c.update_layout(title="Unsupervised Projection (Color by Cluster Assignment)")
            st.plotly_chart(fig_c, use_container_width=True)
        else:
            st.info("Clustering output generated; inspect ml_pipeline return schema for custom plotting.")

# --- Tab 3: Assets, Logs & GIS ---
with tab_assets:
    st.caption("Demo seed records are synthetic. Local SQLite persistence on cloud containers may reset across rebuilds.")

    assets_df = get_all_assets()
    st.subheader("Registered Assets")
    st.dataframe(assets_df, use_container_width=True)

    if isinstance(assets_df, pd.DataFrame) and {"lat", "lon"}.issubset(assets_df.columns):
        st.subheader("Asset Point Map (Demo Coordinates)")
        st.map(assets_df[["lat", "lon"]].dropna())

    with st.expander("Register New Asset (Duplicate ID Protected)"):
        new_id = st.text_input("Asset ID", value="QTA-FDR-06")
        new_type = st.selectbox("New Asset Type", ["MV Cable", "MV Switchgear"], key="new_asset_type")
        new_kv = st.number_input("Nominal Voltage (kV)", min_value=0.1, max_value=132.0, value=11.0, step=0.5, key="new_kv")
        new_age = st.number_input("Age (years)", min_value=0.0, max_value=60.0, value=5.0, step=0.5, key="new_age")
        new_lat = st.number_input("Latitude (demo default: Quetta)", value=30.1798, format="%.4f")
        new_lon = st.number_input("Longitude (demo default: Quetta)", value=66.9750, format="%.4f")
        new_loc = st.text_input("Location Label", value="Quetta Feeder (Demo)")

        if st.button("Register Asset"):
            ok, msg = _safe_register_asset(
                new_id,
                new_type,
                float(new_kv),
                float(new_age),
                float(new_lat),
                float(new_lon),
                new_loc,
            )
            (st.success if ok else st.error)(msg)

    st.subheader("Diagnostic Logs")
    st.dataframe(get_diagnostic_logs(), use_container_width=True)
