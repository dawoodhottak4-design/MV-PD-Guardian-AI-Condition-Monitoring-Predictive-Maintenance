import os
import io
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from core.database import (
    init_db,
    get_all_assets,
    register_asset,
    record_diagnostic_result,
    get_diagnostic_logs,
)
from core.signal_processing import (
    FEATURE_NAMES,
    generate_power_cycle_waveform,
    segment_pd_pulses,
    decompose_and_extract_features,
    build_benchmark_dataset,
)
from core.ml_pipeline import (
    CLASS_NAMES,
    run_unsupervised_analysis,
    train_and_evaluate_models,
    save_model_bundle,
    load_model_bundle,
    predict_from_features,
    MODEL_SAVE_PATH,
)
from core.maintenance_engine import compute_health_and_maintenance
from data.sample_schema import build_sample_csv_bytes

# -----------------------------------------------------------------------------
# Page Configuration & Industrial Grid Theme
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="MV-PD Guardian | AI Condition Monitoring & Predictive Maintenance",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    .stApp {
        background-color: #070B14;
        color: #E2E8F0;
    }
    section[data-testid="stSidebar"] {
        background-color: #0B1120;
        border-right: 1px solid #1E293B;
    }
    .kpi-card {
        background: linear-gradient(145deg, #0F172A 0%, #111827 100%);
        border: 1px solid #1E293B;
        border-radius: 10px;
        padding: 14px 16px;
        margin-bottom: 8px;
    }
    .kpi-label {
        font-size: 0.78rem;
        color: #94A3B8;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    .kpi-value {
        font-size: 1.55rem;
        font-weight: 700;
        color: #F8FAFC;
        margin-top: 2px;
    }
    .kpi-sub {
        font-size: 0.78rem;
        color: #38BDF8;
        margin-top: 2px;
    }
    .health-banner {
        border-radius: 10px;
        padding: 14px 18px;
        border-left: 6px solid;
        background-color: #0F172A;
        margin: 10px 0 14px 0;
    }
</style>
""", unsafe_allow_html=True)

init_db()

# Session state initialization
if "benchmark_results" not in st.session_state:
    st.session_state["benchmark_results"] = None
if "benchmark_df" not in st.session_state:
    st.session_state["benchmark_df"] = None
if "active_bundle" not in st.session_state:
    st.session_state["active_bundle"] = load_model_bundle(MODEL_SAVE_PATH)
if "last_diag" not in st.session_state:
    st.session_state["last_diag"] = None


def ensure_trained_bundle(wavelet_name="sym7", use_fs=True, n_feat=12, use_tuned=True, apply_aug=False):
    """Trains and saves a default model bundle if none exists yet."""
    if st.session_state["active_bundle"] is not None:
        return st.session_state["active_bundle"]
    df_bench, _ = build_benchmark_dataset(
        n_corona=110, n_surface=110, n_internal=110,
        wavelet_name=wavelet_name, apply_augmentation=apply_aug, seed=42
    )
    res = train_and_evaluate_models(
        df_bench, FEATURE_NAMES,
        use_feature_selection=use_fs,
        n_selected_features=n_feat,
        use_tuned_params=use_tuned,
        seed=42
    )
    save_model_bundle(res["bundle"], MODEL_SAVE_PATH)
    st.session_state["benchmark_df"] = df_bench
    st.session_state["benchmark_results"] = res
    st.session_state["active_bundle"] = res["bundle"]
    return res["bundle"]


# -----------------------------------------------------------------------------
# Sidebar Controls
# -----------------------------------------------------------------------------
with st.sidebar:
    st.markdown("## ⚡ MV-PD Guardian")
    st.caption("Condition Monitoring & Predictive Maintenance for MV Cables & Switchgear")
    st.markdown("---")

    page = st.radio(
        "Navigation",
        [
            "1. Fleet & SCADA/GIS Overview",
            "2. Live PD Signal & DWT Studio",
            "3. ML & Wavelet Benchmarking",
            "4. Asset Health & PdM Planner",
        ],
        index=0,
    )

    st.markdown("---")
    st.markdown("### Signal & Wavelet Settings")
    wavelet_choice = st.selectbox("Symlet Wavelet", ["sym7", "sym9"], index=0)
    grid_freq = st.selectbox("Grid Frequency (Hz)", [50.0, 60.0], index=0)
    noise_level = st.slider("HFCT Background Noise (p.u.)", 0.0005, 0.0150, 0.0025, step=0.0005, format="%.4f")

    st.markdown("---")
    st.caption("IEC 60270 / IEC 62478 • Edge-to-SCADA/GIS • SQLite Persistent")


# -----------------------------------------------------------------------------
# PAGE 1: Fleet & SCADA/GIS Overview
# -----------------------------------------------------------------------------
if page == "1. Fleet & SCADA/GIS Overview":
    st.title("⚡ MV Grid Fleet & SCADA/GIS Condition Overview")
    st.caption("Real-time visibility across Medium Voltage (MV) underground cables and metal-clad switchgear bays.")

    assets_df = get_all_assets()
    logs_df = get_diagnostic_logs()

    c1, c2, c3, c4 = st.columns(4)
    total_assets = len(assets_df)
    crit_assets = int((assets_df["health_index"] <= 2).sum()) if total_assets else 0
    avg_hi = round(float(assets_df["health_index"].mean()), 2) if total_assets else 0.0
    total_logs = len(logs_df)

    with c1:
        st.markdown(f'<div class="kpi-card"><div class="kpi-label">Monitored MV Assets</div><div class="kpi-value">{total_assets}</div><div class="kpi-sub">Cables & Switchgear Bays</div></div>', unsafe_allow_html=True)
    with c2:
        st.markdown(f'<div class="kpi-card"><div class="kpi-label">Critical / High Risk (HI ≤ 2)</div><div class="kpi-value" style="color:#EF4444;">{crit_assets}</div><div class="kpi-sub">Immediate / Planned Action</div></div>', unsafe_allow_html=True)
    with c3:
        st.markdown(f'<div class="kpi-card"><div class="kpi-label">Fleet Avg Health Index</div><div class="kpi-value">{avg_hi} / 5.0</div><div class="kpi-sub">1 = Critical, 5 = As-New</div></div>', unsafe_allow_html=True)
    with c4:
        st.markdown(f'<div class="kpi-card"><div class="kpi-label">Diagnostic Events Logged</div><div class="kpi-value">{total_logs}</div><div class="kpi-sub">SQLite Audit Trail</div></div>', unsafe_allow_html=True)

    col_map, col_table = st.columns([1.15, 1.35])

    with col_map:
        st.subheader("🗺️ Substation & Feeder GIS Map")
        if not assets_df.empty:
            map_df = assets_df[["latitude", "longitude"]].copy()
            st.map(map_df, size=180, color="#00E5FF")
            st.caption("Plotted coordinates correspond to monitored MV substations, underground cable routes, and switchgear bays.")

    with col_table:
        st.subheader("📋 Monitored Asset Register")
        filter_type = st.multiselect("Filter by Asset Type", ["MV Cable", "MV Switchgear"], default=["MV Cable", "MV Switchgear"])
        view_df = assets_df[assets_df["asset_type"].isin(filter_type)] if filter_type else assets_df
        st.dataframe(
            view_df[[
                "asset_id", "name", "asset_type", "voltage_kv",
                "health_index", "rul_years", "last_pd_type", "substation"
            ]],
            use_container_width=True,
            hide_index=True,
        )

    st.markdown("---")
    st.subheader("🕒 Recent Diagnostic & Maintenance Logs")
    st.dataframe(logs_df.head(15), use_container_width=True, hide_index=True)


# -----------------------------------------------------------------------------
# PAGE 2: Live PD Signal & DWT Studio
# -----------------------------------------------------------------------------
elif page == "2. Live PD Signal & DWT Studio":
    st.title("📡 Live PD Signal Acquisition, Segmentation & DWT Studio")
    st.caption("Dual-mode ingestion: physics-informed power-cycle simulation OR CSV oscilloscope/DAQ upload, with 4-level Symlet DWT.")

    assets_df = get_all_assets()
    asset_options = assets_df["asset_id"].tolist() if not assets_df.empty else ["MV-CBL-101"]

    top_c1, top_c2, top_c3 = st.columns([1.2, 1.2, 1.6])
    with top_c1:
        selected_asset_id = st.selectbox("Target Grid Asset", asset_options)
    with top_c2:
        input_mode = st.radio("Waveform Source", ["Simulated Power Cycle", "Upload CSV Waveform"], horizontal=True)
    with top_c3:
        sim_pd_type = st.selectbox("Simulated PD Defect Mechanism", ["Internal", "Surface", "Corona"], disabled=(input_mode != "Simulated Power Cycle"))

    uploaded_df = None
    if input_mode == "Upload CSV Waveform":
        dl_col, up_col = st.columns([1, 2])
        with dl_col:
            sample_bytes = build_sample_csv_bytes(pd_type=sim_pd_type, freq_hz=grid_freq, n_points=8000, seed=101)
            st.download_button(
                label="⬇️ Download Sample CSV",
                data=sample_bytes,
                file_name=f"sample_pd_{sim_pd_type.lower()}_{int(grid_freq)}hz.csv",
                mime="text/csv",
            )
        with up_col:
            up_file = st.file_uploader("Upload CSV with `hfct_signal` (optional `time_ms`, `voltage_kv`)", type=["csv"])
            if up_file is not None:
                uploaded_df = pd.read_csv(up_file)

    seg_c1, seg_c2, seg_c3 = st.columns(3)
    with seg_c1:
        seg_threshold = st.slider("Pulse Segmentation Threshold", 0.005, 0.050, 0.015, step=0.002, format="%.3f")
    with seg_c2:
        pulse_win = st.selectbox("Pulse Window Length (samples)", [500, 1000, 1500], index=1)
    with seg_c3:
        model_choice_live = st.selectbox("Classifier for Inference", ["Best Saved Model", "XGBoost (Tuned)", "Random Forest (Tuned)", "SVM (Medium Gaussian RBF)", "KNN (Tuned Uniform)"])

    # Acquire waveform
    if input_mode == "Simulated Power Cycle":
        t_ms, v_kv, hfct_sig = generate_power_cycle_waveform(
            pd_type=sim_pd_type,
            freq_hz=grid_freq,
            n_points=25000,
            applied_kv=13.5,
            noise_level=noise_level,
            seed=42,
        )
    else:
        if uploaded_df is not None and "hfct_signal" in uploaded_df.columns:
            hfct_sig = uploaded_df["hfct_signal"].astype(float).to_numpy()
            n_pts = len(hfct_sig)
            t_ms = uploaded_df["time_ms"].astype(float).to_numpy() if "time_ms" in uploaded_df.columns else np.linspace(0, 1000.0 / grid_freq, n_pts)
            v_kv = uploaded_df["voltage_kv"].astype(float).to_numpy() if "voltage_kv" in uploaded_df.columns else 13.5 * np.sin(2 * np.pi * grid_freq * (t_ms / 1000.0))
        else:
            t_ms, v_kv, hfct_sig = generate_power_cycle_waveform(
                pd_type=sim_pd_type, freq_hz=grid_freq, n_points=8000, applied_kv=13.5, noise_level=noise_level, seed=101
            )
            if input_mode == "Upload CSV Waveform":
                st.info("No CSV uploaded yet — displaying default preview waveform. Download the sample CSV or upload your own to test ingestion.")

    # Plot full power cycle + phase reference
    fig_wf = make_subplots(
        rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08,
        subplot_titles=("Applied MV Reference Waveform (kV)", "Acquired HFCT / PD Current Signal (p.u.)")
    )
    fig_wf.add_trace(go.Scatter(x=t_ms, y=v_kv, name="Voltage (kV)", line=dict(color="#38BDF8", width=2)), row=1, col=1)
    fig_wf.add_trace(go.Scatter(x=t_ms, y=hfct_sig, name="HFCT Signal", line=dict(color="#00E5FF", width=1.2)), row=2, col=1)
    fig_wf.add_hline(y=seg_threshold, line_dash="dot", line_color="#F59E0B", row=2, col=1)
    fig_wf.add_hline(y=-seg_threshold, line_dash="dot", line_color="#F59E0B", row=2, col=1)
    fig_wf.update_layout(height=420, template="plotly_dark", paper_bgcolor="#070B14", plot_bgcolor="#0F172A", margin=dict(l=20, r=20, t=40, b=20))
    st.plotly_chart(fig_wf, use_container_width=True)

    # Segment pulses & extract 20 DWT features
    pulses = segment_pd_pulses(hfct_sig, threshold=seg_threshold, window_width=int(pulse_win), pre_trigger=50)
    st.markdown(f"**Segmented PD Pulses Detected:** `{len(pulses)}` (Window: `{pulse_win}` samples, Wavelet: `{wavelet_choice}`)")

    if len(pulses) > 0:
        feat_matrix = []
        subbands_first = None
        for idx, p in enumerate(pulses):
            f_vec, bands = decompose_and_extract_features(p, wavelet_name=wavelet_choice, level=4)
            feat_matrix.append(f_vec)
            if idx == 0:
                subbands_first = bands
        feat_matrix = np.vstack(feat_matrix)

        bundle = ensure_trained_bundle(wavelet_name=wavelet_choice)
        chosen_clf = None if model_choice_live == "Best Saved Model" else model_choice_live
        pred_labels, probs = predict_from_features(feat_matrix, bundle, model_name=chosen_clf)

        # Majority vote across segmented pulses
        counts_series = pd.Series(pred_labels).value_counts()
        dominant_pd = str(counts_series.index[0])
        mean_conf = float(np.mean(np.max(probs, axis=1)))

        # Physical summary metrics for maintenance engine
        peak_amp = float(np.max(np.abs(hfct_sig)))
        est_charge_pc = round(float(np.clip(peak_amp * 4200.0 + len(pulses) * 4.5, 5.0, 650.0)), 1)
        period_s = max(1e-4, (t_ms[-1] - t_ms[0]) / 1000.0) if len(t_ms) > 1 else (1.0 / grid_freq)
        pulse_rate_pps = round(float((len(pulses) / period_s) * grid_freq), 1)
        pdiv_ratio = round(float(np.clip(0.95 + (est_charge_pc / 600.0) * 0.9, 0.85, 1.95)), 2)

        asset_row = assets_df[assets_df["asset_id"] == selected_asset_id].iloc[0]
        maint_info = compute_health_and_maintenance(
            asset_type=asset_row["asset_type"],
            pd_type=dominant_pd,
            apparent_charge_pc=est_charge_pc,
            pulse_rate_pps=pulse_rate_pps,
            pdiv_ratio=pdiv_ratio,
            install_year=int(asset_row["install_year"]),
            voltage_kv=float(asset_row["voltage_kv"]),
        )

        r1, r2, r3, r4 = st.columns(4)
        r1.metric("Predicted PD Mechanism", dominant_pd)
        r2.metric("Mean Classifier Confidence", f"{mean_conf * 100:.1f}%")
        r3.metric("Est. Apparent Charge", f"{est_charge_pc} pC")
        r4.metric("Health Index / RUL", f"HI {maint_info['health_index']}/5 ({maint_info['rul_years']} yrs)")

        # DWT Sub-band decomposition chart on first pulse
        st.subheader(f"🔬 4-Level Symlet (`{wavelet_choice}`) Sub-Band Decomposition — Pulse #1")
        band_names = ["cD1", "cD2", "cD3", "cD4", "cA4"]
        fig_dwt = make_subplots(rows=5, cols=1, shared_xaxes=False, vertical_spacing=0.04, subplot_titles=band_names)
        for i, bname in enumerate(band_names, start=1):
            arr = subbands_first[bname]
            fig_dwt.add_trace(
                go.Scatter(y=arr, name=bname, line=dict(width=1.2, color="#00E5FF" if i < 5 else "#F59E0B")),
                row=i, col=1
            )
        fig_dwt.update_layout(height=520, template="plotly_dark", paper_bgcolor="#070B14", plot_bgcolor="#0F172A", showlegend=False, margin=dict(l=20, r=20, t=30, b=20))
        st.plotly_chart(fig_dwt, use_container_width=True)

        # Extracted 20-D feature table
        with st.expander("View Extracted 20-Dimensional DWT Feature Matrix (Mean, Std, Skewness, Kurtosis)"):
            feat_df = pd.DataFrame(feat_matrix, columns=FEATURE_NAMES)
            feat_df.insert(0, "Pulse_Idx", range(1, len(pulses) + 1))
            feat_df.insert(1, "Predicted_PD", pred_labels)
            st.dataframe(feat_df, use_container_width=True, hide_index=True)

        if st.button("💾 Save Diagnostic & Update Asset Health in SQLite", type="primary"):
            used_clf_name = bundle["best_model_name"] if chosen_clf is None else chosen_clf
            record_diagnostic_result(
                asset_id=selected_asset_id,
                pd_type=dominant_pd,
                confidence=round(mean_conf, 4),
                apparent_charge_pc=est_charge_pc,
                pulse_rate_pps=pulse_rate_pps,
                pdiv_ratio=pdiv_ratio,
                health_index=maint_info["health_index"],
                rul_years=maint_info["rul_years"],
                classifier_used=used_clf_name,
                action_summary=maint_info["action_summary"],
            )
            st.success(f"Diagnostic recorded for **{selected_asset_id}**! Health Index updated to **HI {maint_info['health_index']}/5**.")
    else:
        st.warning("No pulses exceeded the selected threshold. Lower the threshold slider slightly to segment PD pulses.")


# -----------------------------------------------------------------------------
# PAGE 3: ML & Wavelet Benchmarking
# -----------------------------------------------------------------------------
elif page == "3. ML & Wavelet Benchmarking":
    st.title("🤖 Unsupervised Clustering, Feature Selection & Classifier Benchmarking")
    st.caption("Evaluate PCA vs. t-SNE + K-Means clustering, RFE + Mutual Information feature selection, and XGBoost / RF / SVM / KNN performance.")

    b_c1, b_c2, b_c3, b_c4 = st.columns(4)
    with b_c1:
        samples_per_class = st.slider("Pulses per PD Class", 60, 220, 110, step=10)
    with b_c2:
        use_fs = st.checkbox("Apply RFE + Mutual Info Selection", value=True)
    with b_c3:
        n_sel_feat = st.slider("Selected Top Features", 6, 20, 12, disabled=not use_fs)
    with b_c4:
        use_tuned = st.checkbox("Use Tuned Hyperparameters", value=True)

    apply_aug = st.checkbox("Enable Imbalanced Class Augmentation (Noise + Amplitude Scaling + Jitter)", value=False)
    if apply_aug:
        aug_c1, aug_c2, aug_c3 = st.columns(3)
        n_cor = aug_c1.number_input("Corona Raw Pulses", 20, 200, 120)
        n_sur = aug_c2.number_input("Surface Raw Pulses", 10, 200, 45)
        n_int = aug_c3.number_input("Internal Raw Pulses", 10, 200, 30)
    else:
        n_cor = n_sur = n_int = samples_per_class

    if st.button("🚀 Run Full ML & Wavelet Benchmark", type="primary"):
        with st.spinner("Extracting 20-D Symlet DWT features, running clustering, and benchmarking classifiers..."):
            df_bench, _ = build_benchmark_dataset(
                n_corona=int(n_cor),
                n_surface=int(n_sur),
                n_internal=int(n_int),
                wavelet_name=wavelet_choice,
                noise_level=noise_level,
                apply_augmentation=apply_aug,
                seed=42,
            )
            unsup = run_unsupervised_analysis(df_bench, FEATURE_NAMES, seed=42)
            sup = train_and_evaluate_models(
                df_bench, FEATURE_NAMES,
                use_feature_selection=use_fs,
                n_selected_features=int(n_sel_feat),
                use_tuned_params=use_tuned,
                seed=42,
            )
            save_model_bundle(sup["bundle"], MODEL_SAVE_PATH)
            st.session_state["benchmark_df"] = df_bench
            st.session_state["benchmark_results"] = {"unsup": unsup, "sup": sup}
            st.session_state["active_bundle"] = sup["bundle"]

    if st.session_state["benchmark_results"] is not None:
        unsup = st.session_state["benchmark_results"]["unsup"]
        sup = st.session_state["benchmark_results"]["sup"]

        st.subheader("📊 Supervised Classifier Benchmark")
        st.dataframe(sup["metrics_df"], use_container_width=True, hide_index=True)
        st.info(f"**Active Saved Model Bundle:** `{sup['bundle']['best_model_name']}` (saved to `{MODEL_SAVE_PATH}`)")

        cm_col, feat_col = st.columns([1.1, 1.2])
        with cm_col:
            st.subheader("Confusion Matrix")
            selected_cm_model = st.selectbox("Select Classifier", list(sup["confusion_matrices"].keys()))
            cm = sup["confusion_matrices"][selected_cm_model]
            fig_cm = go.Figure(data=go.Heatmap(
                z=cm,
                x=CLASS_NAMES,
                y=CLASS_NAMES,
                colorscale="Blues",
                text=cm,
                texttemplate="%{text}",
                showscale=False,
            ))
            fig_cm.update_layout(
                title=f"Confusion Matrix — {selected_cm_model}",
                xaxis_title="Predicted Class",
                yaxis_title="True Class",
                height=340,
                template="plotly_dark",
                paper_bgcolor="#070B14",
                plot_bgcolor="#0F172A",
            )
            st.plotly_chart(fig_cm, use_container_width=True)

        with feat_col:
            st.subheader("Feature Ranking (RFE + Mutual Info)")
            st.dataframe(sup["ranking_df"], use_container_width=True, hide_index=True)

        st.markdown("---")
        st.subheader("🧭 Unsupervised Clustering: PCA + K-Means vs. t-SNE + K-Means")
        u_c1, u_c2 = st.columns(2)
        true_labels_str = [CLASS_NAMES[i] for i in unsup["y_true"]]

        with u_c1:
            fig_pca = go.Figure()
            for cname in CLASS_NAMES:
                mask = np.array(true_labels_str) == cname
                fig_pca.add_trace(go.Scatter(
                    x=unsup["X_pca"][mask, 0],
                    y=unsup["X_pca"][mask, 1],
                    mode="markers",
                    name=cname,
                    marker=dict(size=7, opacity=0.85),
                ))
            fig_pca.update_layout(
                title=f"PCA + K-Means (Bal. Acc: {unsup['acc_pca']:.3f}, Var: {unsup['pca_var_ratio']:.2%})",
                xaxis_title="PC 1", yaxis_title="PC 2",
                height=360, template="plotly_dark", paper_bgcolor="#070B14", plot_bgcolor="#0F172A"
            )
            st.plotly_chart(fig_pca, use_container_width=True)

        with u_c2:
            fig_tsne = go.Figure()
            for cname in CLASS_NAMES:
                mask = np.array(true_labels_str) == cname
                fig_tsne.add_trace(go.Scatter(
                    x=unsup["X_tsne"][mask, 0],
                    y=unsup["X_tsne"][mask, 1],
                    mode="markers",
                    name=cname,
                    marker=dict(size=7, opacity=0.85),
                ))
            fig_tsne.update_layout(
                title=f"t-SNE + K-Means (Bal. Acc: {unsup['acc_tsne']:.3f})",
                xaxis_title="t-SNE 1", yaxis_title="t-SNE 2",
                height=360, template="plotly_dark", paper_bgcolor="#070B14", plot_bgcolor="#0F172A"
            )
            st.plotly_chart(fig_tsne, use_container_width=True)


# -----------------------------------------------------------------------------
# PAGE 4: Asset Health & PdM Planner
# -----------------------------------------------------------------------------
elif page == "4. Asset Health & PdM Planner":
    st.title("🛠️ Asset Health Index (1–5), RUL & Predictive Maintenance Planner")
    st.caption("Tailored decision support for MV Underground Cables and MV Metal-Clad Switchgear.")

    assets_df = get_all_assets()
    asset_ids = assets_df["asset_id"].tolist() if not assets_df.empty else []

    tab_eval, tab_reg = st.tabs(["📈 Evaluate Asset Health & PdM Plan", "➕ Register New MV Asset"])

    with tab_eval:
        if asset_ids:
            chosen_id = st.selectbox("Select Asset", asset_ids)
            row = assets_df[assets_df["asset_id"] == chosen_id].iloc[0]

            c1, c2, c3 = st.columns(3)
            with c1:
                pd_mech = st.selectbox("Dominant PD Mechanism", ["Internal", "Surface", "Corona"], index=["Internal", "Surface", "Corona"].index(row["last_pd_type"]) if row["last_pd_type"] in ["Internal", "Surface", "Corona"] else 0)
                q_pc = st.slider("Apparent Charge q (pC)", 1.0, 600.0, 240.0, step=5.0)
            with c2:
                rate_pps = st.slider("Pulse Repetition Rate (pulses/s)", 1.0, 800.0, 220.0, step=5.0)
                pdiv_rat = st.slider("Applied Voltage / PDIV Ratio", 0.70, 2.00, 1.35, step=0.02)
            with c3:
                inst_yr = st.number_input("Installation Year", 1975, 2026, int(row["install_year"]))
                volt_kv = st.number_input("Nominal Voltage (kV)", 3.3, 66.0, float(row["voltage_kv"]), step=0.5)

            res_m = compute_health_and_maintenance(
                asset_type=row["asset_type"],
                pd_type=pd_mech,
                apparent_charge_pc=float(q_pc),
                pulse_rate_pps=float(rate_pps),
                pdiv_ratio=float(pdiv_rat),
                install_year=int(inst_yr),
                voltage_kv=float(volt_kv),
            )

            st.markdown(
                f"""
                <div class="health-banner" style="border-left-color: {res_m['status_color']};">
                    <div style="font-size: 1.25rem; font-weight: 700; color: {res_m['status_color']};">
                        Health Index: {res_m['health_index']} / 5 — {res_m['status_text']}
                    </div>
                    <div style="margin-top: 4px; color: #E2E8F0;">
                        <strong>Recommended Action:</strong> {res_m['action_summary']}
                    </div>
                    <div style="margin-top: 4px; font-size: 0.9rem; color: #94A3B8;">
                        Estimated RUL: <strong>{res_m['rul_years']} years</strong> | Risk Score: <strong>{res_m['risk_score']}/100</strong> | Recommended Sensor: <strong>{res_m['recommended_sensor']}</strong>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            st.markdown("**Actionable Maintenance Checklist:**")
            for step in res_m["detailed_steps"]:
                st.markdown(f"- {step}")

            if st.button("📌 Commit Health Update to Asset Record", type="primary"):
                record_diagnostic_result(
                    asset_id=chosen_id,
                    pd_type=pd_mech,
                    confidence=0.95,
                    apparent_charge_pc=float(q_pc),
                    pulse_rate_pps=float(rate_pps),
                    pdiv_ratio=float(pdiv_rat),
                    health_index=res_m["health_index"],
                    rul_years=res_m["rul_years"],
                    classifier_used="PdM Rule + Physics Engine",
                    action_summary=res_m["action_summary"],
                )
                st.success(f"Updated **{chosen_id}** to Health Index **{res_m['health_index']}/5**.")

    with tab_reg:
        with st.form("register_asset_form"):
            f1, f2, f3 = st.columns(3)
            new_id = f1.text_input("Asset ID", placeholder="MV-CBL-405")
            new_name = f2.text_input("Asset Name", placeholder="Feeder West-09 XLPE Cable")
            new_type = f3.selectbox("Asset Type", ["MV Cable", "MV Switchgear"])

            f4, f5, f6 = st.columns(3)
            new_kv = f4.number_input("Voltage (kV)", 3.3, 66.0, 20.0, step=0.5)
            new_ins = f5.text_input("Insulation Type", value="XLPE")
            new_yr = f6.number_input("Install Year", 1975, 2026, 2018)

            f7, f8, f9 = st.columns(3)
            new_sub = f7.text_input("Substation", value="Substation Alpha")
            new_lat = f8.number_input("Latitude", -90.0, 90.0, 63.0950, format="%.4f")
            new_lon = f9.number_input("Longitude", -180.0, 180.0, 21.6160, format="%.4f")

            new_sensor = st.text_input("Recommended Sensor", value="HFCT + UHF Coupler")
            submitted = st.form_submit_button("Register Asset", type="primary")
            if submitted:
                if new_id.strip() and new_name.strip():
                    register_asset(
                        asset_id=new_id.strip(),
                        name=new_name.strip(),
                        asset_type=new_type,
                        voltage_kv=float(new_kv),
                        insulation_type=new_ins.strip(),
                        install_year=int(new_yr),
                        substation=new_sub.strip(),
                        latitude=float(new_lat),
                        longitude=float(new_lon),
                        recommended_sensor=new_sensor.strip(),
                    )
                    st.success(f"Asset **{new_id.strip()}** registered in baseline state (HI 5/5).")
                else:
                    st.error("Please enter both an Asset ID and Asset Name.")
