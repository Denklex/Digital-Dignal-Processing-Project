"""
app.py
------
Aplikasi Web Interaktif (Streamlit) untuk:
"Rancang Bangun Sistem Deteksi Anomali Getaran Mesin Sepeda Motor
Menggunakan Sensor MPU-6050 Berbasis Analisis Spektrum Fast Fourier Transform (FFT)"

Selaras 100% dengan notebook final `Project_PengolahanSinyalDigital.ipynb`:
- Mendukung langsung `model_final_Autoencoder.joblib` (Model Terbaik, F1=0.984, AUC=1.000),
  `model_final_Gabungan.joblib` (F1=0.978), `model_final_IForest.joblib` (AUC=0.997),
  serta pembanding DSP murni (`normal_baseline_model.npz` — Spectral Residual / MSE).

Cara menjalankan secara lokal di laptop:
    pip install -r requirements.txt
    streamlit run app.py
"""

from __future__ import annotations

import io
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from dsp_pipeline import (
    AXIS_NAMES,
    DEFAULT_BAND_EDGES,
    EDGE_SECONDS_DEFAULT,
    FFT_SIZE_DEFAULT,
    FILTER_ORDER_DEFAULT,
    FIR_NUMTAPS_DEFAULT,
    FS_DEFAULT,
    HIGHCUT_DEFAULT,
    LOWCUT_DEFAULT,
    OVERLAP_DEFAULT,
    SEGMENT_SECONDS_DEFAULT,
    SENSITIVITY_DEFAULT,
    apply_digital_filter,
    build_spectral_baseline,
    compute_dominant_frequency,
    compute_spectral_residual_metrics,
    export_baseline_npz_bytes,
    generate_demo_csv_bytes,
    load_baseline_npz,
    load_raw_csv,
    remove_dc_offset,
    segment_and_fft,
)
from model_loader import (
    load_model_bundle,
    predict_with_dsp_baseline,
    predict_with_model,
)

# ==============================================================================
# KONFIGURASI HALAMAN & STYLE
# ==============================================================================
st.set_page_config(
    page_title="Deteksi Anomali Getaran Mesin Motor (MPU-6050 & FFT)",
    page_icon="🏍️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .status-banner-normal {
        background: linear-gradient(90deg, #0f5132 0%, #198754 100%);
        color: white;
        padding: 18px 24px;
        border-radius: 12px;
        margin-bottom: 16px;
    }
    .status-banner-anomali {
        background: linear-gradient(90deg, #842029 0%, #dc3545 100%);
        color: white;
        padding: 18px 24px;
        border-radius: 12px;
        margin-bottom: 16px;
    }
    .status-title {
        font-size: 1.55rem;
        font-weight: 700;
        margin: 0;
    }
    .status-sub {
        font-size: 0.95rem;
        opacity: 0.92;
        margin-top: 4px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"


# ==============================================================================
# AUTO-DISCOVERY MODEL & BASELINE
# ==============================================================================
def discover_local_models() -> Dict[str, Path]:
    """Mencari otomatis file .joblib dari notebook final pada folder `models/` atau root."""
    candidates = [
        ("Autoencoder (Model Utama)", "model_final_Autoencoder.joblib"),
        ("Gabungan (AE + IForest)", "model_final_Gabungan.joblib"),
        ("Isolation Forest", "model_final_IForest.joblib"),
    ]
    found: Dict[str, Path] = {}
    for label, fname in candidates:
        for folder in (MODELS_DIR, BASE_DIR):
            p = folder / fname
            if p.exists() and p.is_file():
                found[label] = p
                break
    return found


def find_local_baseline() -> Optional[Path]:
    for folder in (MODELS_DIR, BASE_DIR):
        p = folder / "normal_baseline_model.npz"
        if p.exists() and p.is_file():
            return p
    return None


@st.cache_resource(show_spinner=False)
def _cached_load_model(path_str: str) -> Dict[str, Any]:
    return load_model_bundle(path_str)


@st.cache_data(show_spinner=False)
def _build_default_demo_baseline(
    filter_family: str,
    filter_type: str,
    lowcut: float,
    highcut: float,
    iir_order: int,
    fir_numtaps: int,
    sigma_k: float,
) -> Dict[str, Any]:
    """Fallback baseline normal simulasi jika `normal_baseline_model.npz` belum ditaruh."""
    all_spectra = []
    freqs = None
    for seed in (11, 22, 33, 44, 55):
        raw_bytes = generate_demo_csv_bytes(scenario="normal", duration_s=20.0, seed=seed)
        loaded = load_raw_csv(io.BytesIO(raw_bytes))
        sig_ac, _ = remove_dc_offset(loaded["acceleration_g"])
        filt = apply_digital_filter(
            sig_ac,
            fs=loaded["fs_actual"],
            filter_family=filter_family,
            filter_type=filter_type,
            lowcut=lowcut,
            highcut=highcut,
            iir_order=iir_order,
            fir_numtaps=fir_numtaps,
        )["filtered"]
        fft_out = segment_and_fft(
            filt,
            fs=loaded["fs_actual"],
            lowcut=lowcut,
            highcut=highcut,
        )
        all_spectra.append(fft_out["spectra"])
        freqs = fft_out["frequencies"]

    return build_spectral_baseline(np.concatenate(all_spectra, axis=0), freqs, sigma_k=sigma_k)


# ==============================================================================
# GRAFIK PLOTLY INTERAKTIF
# ==============================================================================
def plot_time_domain(
    time_s: np.ndarray,
    raw_g: np.ndarray,
    dc_removed: np.ndarray,
    filtered: np.ndarray,
    max_points: int = 4000,
) -> go.Figure:
    step = max(1, len(time_s) // max_points)
    t = time_s[::step]

    fig = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.07,
        subplot_titles=("Sumbu X", "Sumbu Y", "Sumbu Z"),
    )

    for i in range(3):
        show_leg = i == 0
        fig.add_trace(
            go.Scatter(
                x=t,
                y=raw_g[::step, i],
                name="Raw (dengan gravitasi)",
                line=dict(color="rgba(148,163,184,0.55)", width=1),
                showlegend=show_leg,
            ),
            row=i + 1,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=t,
                y=dc_removed[::step, i],
                name="DC Removed",
                line=dict(color="rgba(59,130,246,0.55)", width=1),
                showlegend=show_leg,
            ),
            row=i + 1,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=t,
                y=filtered[::step, i],
                name="Filtered",
                line=dict(color="#10b981", width=1.4),
                showlegend=show_leg,
            ),
            row=i + 1,
            col=1,
        )
        fig.update_yaxes(title_text="Akselerasi (g)", row=i + 1, col=1)

    fig.update_xaxes(title_text="Waktu (detik)", row=3, col=1)
    fig.update_layout(
        height=640,
        margin=dict(l=40, r=20, t=40, b=40),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        template="plotly_white",
    )
    return fig


def plot_fft_with_baseline(
    freqs: np.ndarray,
    test_spectrum_mean: np.ndarray,
    dsp_metrics: Optional[Dict[str, Any]],
    sigma_k: float,
    lowcut: float,
    highcut: float,
) -> go.Figure:
    fig = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.07,
        subplot_titles=(
            "Spektrum FFT — Sumbu X",
            "Spektrum FFT — Sumbu Y",
            "Spektrum FFT — Sumbu Z",
        ),
    )

    for i in range(3):
        show_leg = i == 0
        if dsp_metrics is not None:
            upper = dsp_metrics["upper_interp"][:, i]
            lower = dsp_metrics["lower_interp"][:, i]
            mean_b = dsp_metrics["mean_interp"][:, i]

            fig.add_trace(
                go.Scatter(
                    x=freqs,
                    y=upper,
                    name=f"Batas Normal (+{sigma_k:g}σ)",
                    line=dict(color="rgba(100,116,139,0.55)", width=1, dash="dash"),
                    showlegend=show_leg,
                ),
                row=i + 1,
                col=1,
            )
            fig.add_trace(
                go.Scatter(
                    x=freqs,
                    y=lower,
                    name=f"Envelope Normal (±{sigma_k:g}σ)",
                    line=dict(color="rgba(100,116,139,0.2)", width=0.5),
                    fill="tonexty",
                    fillcolor="rgba(148,163,184,0.24)",
                    showlegend=show_leg,
                ),
                row=i + 1,
                col=1,
            )
            fig.add_trace(
                go.Scatter(
                    x=freqs,
                    y=mean_b,
                    name="Rata-rata Baseline Normal",
                    line=dict(color="#2563eb", width=1.4),
                    showlegend=show_leg,
                ),
                row=i + 1,
                col=1,
            )

        fig.add_trace(
            go.Scatter(
                x=freqs,
                y=test_spectrum_mean[:, i],
                name="Spektrum Sinyal Uji",
                line=dict(color="#ef4444", width=1.8),
                showlegend=show_leg,
            ),
            row=i + 1,
            col=1,
        )
        fig.update_yaxes(title_text="Amplitudo (g)", row=i + 1, col=1)

    fig.update_xaxes(title_text="Frekuensi (Hz)", range=[lowcut, highcut], row=3, col=1)
    fig.update_layout(
        height=680,
        margin=dict(l=40, r=20, t=40, b=40),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        template="plotly_white",
    )
    return fig


def plot_psd_and_filter_response(
    psd_freqs: np.ndarray,
    psd_vals: np.ndarray,
    resp_hz: np.ndarray,
    resp_db: np.ndarray,
    lowcut: float,
    highcut: float,
) -> go.Figure:
    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=("Power Spectral Density (Welch PSD)", "Respons Magnitudo Filter Digital"),
    )

    colors = ("#ef4444", "#10b981", "#2563eb")
    for i, ax in enumerate(AXIS_NAMES):
        fig.add_trace(
            go.Scatter(
                x=psd_freqs,
                y=10.0 * np.log10(np.maximum(psd_vals[:, i], 1e-12)),
                name=f"PSD Sumbu {ax}",
                line=dict(color=colors[i], width=1.5),
            ),
            row=1,
            col=1,
        )

    fig.add_trace(
        go.Scatter(
            x=resp_hz,
            y=resp_db,
            name="Respons Filter (dB)",
            line=dict(color="#7c3aed", width=2),
        ),
        row=1,
        col=2,
    )
    fig.add_hline(y=-3.0, line_dash="dot", line_color="gray", row=1, col=2)

    fig.update_xaxes(title_text="Frekuensi (Hz)", range=[lowcut, highcut], row=1, col=1)
    fig.update_yaxes(title_text="PSD (dB g²/Hz)", row=1, col=1)
    fig.update_xaxes(title_text="Frekuensi (Hz)", range=[0, min(150.0, float(resp_hz[-1]))], row=1, col=2)
    fig.update_yaxes(title_text="Magnitudo (dB)", range=[-60, 5], row=1, col=2)
    fig.update_layout(
        height=360,
        margin=dict(l=40, r=20, t=40, b=40),
        template="plotly_white",
    )
    return fig


def plot_anomaly_scores(
    starts_s: np.ndarray,
    scores: np.ndarray,
    threshold: float,
    is_anomaly: np.ndarray,
    use_log_scale: bool = False,
) -> go.Figure:
    fig = go.Figure()
    bar_colors = ["#ef4444" if flag else "#10b981" for flag in is_anomaly]
    plot_scores = np.maximum(scores, 1e-6) if use_log_scale else scores

    fig.add_trace(
        go.Bar(
            x=starts_s,
            y=plot_scores,
            marker_color=bar_colors,
            name="Skor Segmen",
            hovertemplate="Mulai: %{x:.1f} dtk<br>Skor: %{y:.4f}<extra></extra>",
        )
    )
    fig.add_hline(
        y=max(threshold, 1e-6) if use_log_scale else threshold,
        line_dash="dash",
        line_color="#b91c1c",
        line_width=2.2,
        annotation_text=f"Batas Anomali = {threshold:.4f}",
        annotation_position="top right",
    )
    fig.update_layout(
        title="Skor Anomali per Segmen Waktu (Jendela 4 Detik)",
        xaxis_title="Waktu Mulai Segmen (detik)",
        yaxis_title="Skor Anomali" + (" (Skala Log)" if use_log_scale else ""),
        yaxis_type="log" if use_log_scale else "linear",
        height=370,
        margin=dict(l=40, r=20, t=45, b=40),
        template="plotly_white",
    )
    return fig


def plot_feature_explainability(
    feat_names: List[str],
    feat_contrib: np.ndarray,
    metric_label: str,
    top_k: int = 10,
) -> go.Figure:
    order = np.argsort(feat_contrib)[::-1][:top_k]
    top_names = [feat_names[i] for i in order][::-1]
    top_vals = [float(feat_contrib[i]) for i in order][::-1]

    fig = go.Figure(
        go.Bar(
            x=top_vals,
            y=top_names,
            orientation="h",
            marker_color="#f97316",
        )
    )
    fig.update_layout(
        title=f"Top-{top_k} Fitur / Pita Frekuensi Paling Menyimpang",
        xaxis_title=metric_label,
        yaxis_title="Fitur / Pita Frekuensi",
        height=370,
        margin=dict(l=40, r=20, t=45, b=40),
        template="plotly_white",
    )
    return fig


# ==============================================================================
# PIPELINE ANALISIS UTAMA
# ==============================================================================
def run_full_analysis_and_render(
    loaded_data: Dict[str, Any],
    source_label: str,
    dsp_params: Dict[str, Any],
    baseline: Optional[Dict[str, Any]],
    active_bundle: Optional[Dict[str, Any]],
    sigma_k: float,
    threshold_mult: float,
) -> None:
    fs = loaded_data["fs_actual"]
    signal_ac, dc_offset = remove_dc_offset(loaded_data["acceleration_g"])

    filt_res = apply_digital_filter(
        signal_ac,
        fs=fs,
        filter_family=dsp_params["filter_family"],
        filter_type=dsp_params["filter_type"],
        lowcut=dsp_params["lowcut"],
        highcut=dsp_params["highcut"],
        iir_order=dsp_params["iir_order"],
        fir_numtaps=dsp_params["fir_numtaps"],
    )

    fft_res = segment_and_fft(
        filt_res["filtered"],
        fs=fs,
        lowcut=dsp_params["lowcut"],
        highcut=dsp_params["highcut"],
        segment_seconds=SEGMENT_SECONDS_DEFAULT,
        overlap=OVERLAP_DEFAULT,
        fft_size=FFT_SIZE_DEFAULT,
        edge_seconds=EDGE_SECONDS_DEFAULT,
    )

    freqs = fft_res["frequencies"]
    spectra = fft_res["spectra"]
    dom_freqs, est_rpms = compute_dominant_frequency(spectra, freqs)

    dsp_metrics = (
        compute_spectral_residual_metrics(spectra, freqs, baseline, sigma_k=sigma_k)
        if baseline is not None
        else None
    )

    if active_bundle is not None:
        pred = predict_with_model(
            active_bundle, spectra, freqs, threshold_multiplier=threshold_mult
        )
    elif baseline is not None:
        pred = predict_with_dsp_baseline(
            spectra,
            freqs,
            baseline,
            sigma_k=sigma_k,
            threshold_multiplier=threshold_mult,
            band_edges=DEFAULT_BAND_EDGES,
        )
    else:
        st.error("Tidak ada Model (.joblib) maupun Baseline (.npz) yang tersedia.")
        return

    # ------------------------------------------------------------------
    # BANNER STATUS DETEKSI
    # ------------------------------------------------------------------
    is_anom_overall = pred["overall_status"] == "ANOMALI"
    banner_cls = "status-banner-anomali" if is_anom_overall else "status-banner-normal"
    icon = "🔴 ANOMALI TERDETEKSI" if is_anom_overall else "🟢 KONDISI MESIN NORMAL"
    st.markdown(
        f"""
        <div class="{banner_cls}">
            <div class="status-title">{icon}</div>
            <div class="status-sub">
                Sumber: <b>{source_label}</b> &nbsp;|&nbsp;
                Model Aktif: <b>{pred['engine_label']}</b> &nbsp;|&nbsp;
                Filter: {filt_res['filter_desc']}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric(
        "Skor Anomali (Rata-rata)",
        f"{np.mean(pred['scores']):.4f}",
        f"Maks: {np.max(pred['scores']):.4f}",
    )
    c2.metric("Batas Threshold Aktif", f"{pred['threshold']:.4f}")
    c3.metric(
        "Segmen Terdeteksi Anomali",
        f"{int(np.sum(pred['is_anomaly']))} / {len(pred['scores'])}",
        f"{pred['anomaly_ratio'] * 100:.1f}%",
        delta_color="inverse",
    )
    c4.metric(
        "Frekuensi Dominan (Est. RPM)",
        f"{np.mean(dom_freqs):.2f} Hz",
        f"≈ {np.mean(est_rpms):.0f} RPM",
    )

    if not loaded_data["fs_match"] or loaded_data["dropped_packets"] > 0:
        st.warning(
            f"⚠️ Catatan Akuisisi: Fs aktual = **{fs:.2f} Hz** (target 500 Hz), "
            f"jitter = **{loaded_data['jitter_std_us']:.1f} µs**, "
            f"indikasi sampel loncat = **{loaded_data['dropped_packets']}**."
        )

    # ------------------------------------------------------------------
    # PANEL 1: DOMAIN WAKTU
    # ------------------------------------------------------------------
    st.subheader("1. Analisis Domain Waktu (DC Removal & Filtering Digital)")
    with st.expander("Lihat Statistik Akuisisi, DC Offset Gravitasi & RMS", expanded=False):
        col_a, col_b, col_c = st.columns(3)
        col_a.write(
            f"**Sampling Rate:** `{fs:.2f} Hz`  \n"
            f"**Jumlah Sampel:** `{loaded_data['n_samples']}` ({loaded_data['duration_s']:.1f} dtk)  \n"
            f"**Jitter / Drop:** `{loaded_data['jitter_std_us']:.1f} µs` / `{loaded_data['dropped_packets']}`"
        )
        col_b.write(
            "**DC Offset (Gravitasi terhapus):**  \n"
            f"X = `{dc_offset[0]:.4f} g`  \n"
            f"Y = `{dc_offset[1]:.4f} g`  \n"
            f"Z = `{dc_offset[2]:.4f} g`"
        )
        rms = filt_res["rms_per_axis"]
        col_c.write(
            "**RMS Setelah Filtering:**  \n"
            f"X = `{rms[0]:.5f} g`  \n"
            f"Y = `{rms[1]:.5f} g`  \n"
            f"Z = `{rms[2]:.5f} g`"
        )

    st.plotly_chart(
        plot_time_domain(
            loaded_data["time"],
            loaded_data["acceleration_g"],
            signal_ac,
            filt_res["filtered"],
        ),
        use_container_width=True,
    )

    # ------------------------------------------------------------------
    # PANEL 2: DOMAIN FREKUENSI (FFT, BASELINE ENVELOPE & PSD)
    # ------------------------------------------------------------------
    st.subheader("2. Analisis Domain Frekuensi (Spektrum FFT vs Baseline Normal & PSD)")
    st.plotly_chart(
        plot_fft_with_baseline(
            freqs,
            np.mean(spectra, axis=0),
            dsp_metrics,
            sigma_k=sigma_k,
            lowcut=dsp_params["lowcut"],
            highcut=dsp_params["highcut"],
        ),
        use_container_width=True,
    )

    with st.expander("Lihat Power Spectral Density (Welch PSD) & Respons Filter Digital", expanded=True):
        st.plotly_chart(
            plot_psd_and_filter_response(
                fft_res["psd_frequencies"],
                fft_res["psd"],
                filt_res["freq_response_hz"],
                filt_res["freq_response_db"],
                lowcut=dsp_params["lowcut"],
                highcut=dsp_params["highcut"],
            ),
            use_container_width=True,
        )

    # ------------------------------------------------------------------
    # PANEL 3: KEPUTUSAN MODEL & DIAGNOSTIK PENYEBAB
    # ------------------------------------------------------------------
    st.subheader("3. Keputusan Deteksi Anomali & Diagnostik Penyebab")

    # Auto-sarankan skala log jika skor sangat lebar (khas Autoencoder MSE saat anomali > 1000)
    auto_log = (
        pred["model_type"] == "autoencoder"
        and np.all(pred["scores"] > 0)
        and (np.max(pred["scores"]) > max(pred["threshold"] * 10.0, 100.0))
    )
    use_log = st.checkbox(
        "Gunakan Skala Logaritmik pada Grafik Skor (disarankan untuk Autoencoder MSE)",
        value=bool(auto_log),
        key=f"log_scale_{source_label}",
    )

    col_left, col_right = st.columns(2)
    with col_left:
        st.plotly_chart(
            plot_anomaly_scores(
                fft_res["segment_starts_s"],
                pred["scores"],
                pred["threshold"],
                pred["is_anomaly"],
                use_log_scale=use_log and bool(np.all(pred["scores"] > 0) and pred["threshold"] > 0),
            ),
            use_container_width=True,
        )
    with col_right:
        st.plotly_chart(
            plot_feature_explainability(
                pred["feature_names"],
                pred["feature_contrib"],
                pred["explain_metric_name"],
                top_k=10,
            ),
            use_container_width=True,
        )

    seg_df = pd.DataFrame(
        {
            "Segmen": np.arange(1, len(pred["scores"]) + 1),
            "Mulai (dtk)": np.round(fft_res["segment_starts_s"], 2),
            "Frek. Dominan (Hz)": np.round(dom_freqs, 2),
            "Est. RPM": np.round(est_rpms, 0).astype(int),
            "Skor Anomali": np.round(pred["scores"], 4),
            "Threshold": np.round(pred["threshold"], 4),
            "Status": np.where(pred["is_anomaly"], "ANOMALI", "NORMAL"),
        }
    )
    if dsp_metrics is not None:
        seg_df["Spectral MSE"] = np.round(dsp_metrics["mse_total"], 7)
        seg_df["Bin > Envelope (%)"] = np.round(dsp_metrics["exceed_ratio"] * 100.0, 2)

    with st.expander("Lihat Tabel Rincian per Segmen", expanded=False):
        st.dataframe(seg_df, use_container_width=True, hide_index=True)


# ==============================================================================
# HEADER & SIDEBAR KONTROL
# ==============================================================================
st.title("🏍️ Sistem Deteksi Anomali Getaran Mesin Motor")
st.caption(
    "ESP32 + Sensor MPU-6050 (@ 500 Hz) • Analisis Spektrum FFT & PSD • "
    "One-Class Baseline Profiling (Autoencoder • Isolation Forest • DSP Spectral MSE)"
)

local_models = discover_local_models()
local_baseline_path = find_local_baseline()

with st.sidebar:
    st.header("⚙️ Panel Kontrol Sistem")

    # --- 1. Model & Baseline ---
    st.subheader("1. Pilihan Model Deteksi")
    up_model = st.file_uploader(
        "Upload Model (.joblib) Opsional",
        type=["joblib"],
        help="Upload model_final_Autoencoder.joblib / IForest / Gabungan jika belum ada di folder models/.",
    )
    up_baseline = st.file_uploader(
        "Upload Baseline (.npz) Opsional",
        type=["npz"],
        help="Upload normal_baseline_model.npz jika belum ada di folder models/.",
    )

    model_choices: List[str] = []
    if up_model is not None:
        model_choices.append(f"Uploaded: {up_model.name}")
    model_choices.extend(list(local_models.keys()))
    model_choices.append("DSP Murni (Spectral Residual MSE)")

    selected_engine = st.selectbox(
        "Model Aktif",
        model_choices,
        index=0,
        help="Default memakai Autoencoder (Model Terbaik: F1=0.984, Recall=1.000, FAR=3.6%).",
    )

    active_bundle: Optional[Dict[str, Any]] = None
    model_status_text = "DSP Murni (Spectral Residual MSE)"
    try:
        if selected_engine.startswith("Uploaded:") and up_model is not None:
            active_bundle = load_model_bundle(up_model)
            model_status_text = f"Uploaded `{up_model.name}` ({active_bundle['model_type']})"
        elif selected_engine in local_models:
            active_bundle = _cached_load_model(str(local_models[selected_engine]))
            model_status_text = f"`{local_models[selected_engine].name}` (thr={active_bundle['threshold']:.4f})"
    except Exception as exc:
        st.error(f"Gagal memuat model: {exc}")

    # --- 2. Parameter Filter Digital DSP ---
    st.divider()
    st.subheader("2. Parameter Filter Digital (DSP)")

    filter_family = st.selectbox(
        "Jenis Filter Digital",
        ["IIR (Butterworth)", "FIR (Windowed Hann)"],
        index=0,
    )
    filter_type = st.selectbox(
        "Tipe Filter",
        ["Band-pass", "High-pass"],
        index=0,
    )
    col_f1, col_f2 = st.columns(2)
    lowcut = col_f1.number_input(
        "Lowcut (Hz)",
        min_value=0.5,
        max_value=40.0,
        value=float(LOWCUT_DEFAULT),
        step=0.5,
    )
    highcut = col_f2.number_input(
        "Highcut (Hz)",
        min_value=float(lowcut + 5.0),
        max_value=240.0,
        value=float(HIGHCUT_DEFAULT),
        step=5.0,
        disabled=(filter_type == "High-pass"),
    )

    if filter_family.startswith("IIR"):
        iir_order = st.slider("Orde Filter IIR", min_value=1, max_value=6, value=FILTER_ORDER_DEFAULT)
        fir_numtaps = FIR_NUMTAPS_DEFAULT
    else:
        fir_numtaps = st.slider(
            "Jumlah Tap Filter FIR (Orde + 1)",
            min_value=31,
            max_value=251,
            value=FIR_NUMTAPS_DEFAULT,
            step=10,
        )
        iir_order = FILTER_ORDER_DEFAULT

    # --- 3. Sensitivitas Threshold ---
    st.divider()
    st.subheader("3. Sensitivitas Threshold")

    sigma_k = st.slider(
        "Lebar Envelope Baseline (±k·σ)",
        min_value=1.5,
        max_value=5.0,
        value=3.0,
        step=0.25,
    )
    threshold_mult = st.slider(
        "Pengali Threshold Model",
        min_value=0.5,
        max_value=2.0,
        value=1.0,
        step=0.05,
        help="1.0 = threshold persentil ke-99 OOF hasil training. <1.0 lebih sensitif, >1.0 lebih longgar.",
    )

    if active_bundle is not None:
        cfg = active_bundle.get("dsp_config", {})
        if (
            not filter_family.startswith("IIR")
            or filter_type != "Band-pass"
            or not np.isclose(lowcut, cfg.get("lowcut", 2.0))
            or not np.isclose(highcut, cfg.get("highcut", 90.0))
            or iir_order != int(cfg.get("filter_order", 2))
        ):
            st.info(
                "ℹ️ Parameter filter diubah dari setting training standar "
                "(`IIR Butterworth Band-pass 2–90 Hz, orde 2`). Grafik DSP langsung menyesuaikan."
            )

# Muat Baseline Aktif
baseline_active: Optional[Dict[str, Any]] = None
baseline_status_text = "Simulasi Demo (sementara)"
try:
    if "calibrated_baseline" in st.session_state:
        baseline_active = st.session_state["calibrated_baseline"]
        baseline_status_text = st.session_state.get("calibrated_baseline_info", "Kalibrasi Sesi Ini")
    elif up_baseline is not None:
        baseline_active = load_baseline_npz(up_baseline)
        baseline_status_text = f"Uploaded: `{up_baseline.name}`"
    elif local_baseline_path is not None:
        baseline_active = load_baseline_npz(local_baseline_path)
        baseline_status_text = f"Auto-load: `{local_baseline_path.name}`"
    else:
        baseline_active = _build_default_demo_baseline(
            filter_family, filter_type, lowcut, highcut, iir_order, fir_numtaps, sigma_k
        )
except Exception as exc:
    st.sidebar.error(f"Gagal memuat baseline .npz: {exc}")

with st.sidebar:
    st.divider()
    st.caption(f"**Model:** {model_status_text}")
    st.caption(f"**Baseline:** {baseline_status_text}")

dsp_params = {
    "filter_family": filter_family,
    "filter_type": filter_type,
    "lowcut": lowcut,
    "highcut": highcut,
    "iir_order": iir_order,
    "fir_numtaps": fir_numtaps,
}


# ==============================================================================
# 4 TAB UTAMA APLIKASI
# ==============================================================================
tab_test, tab_calibrate, tab_live, tab_eval = st.tabs(
    [
        "🔍 Uji Deteksi Anomali (CSV / Demo)",
        "📐 Kalibrasi Baseline Normal",
        "🔌 Live Serial ESP32",
        "📊 Evaluasi Model & Ringkasan Sistem",
    ]
)

# ------------------------------------------------------------------------------
# TAB 1: UJI SINYAL
# ------------------------------------------------------------------------------
with tab_test:
    st.markdown(
        "Unggah file CSV rekaman sensor ESP32 (`timestamp_us, ax, ay, az` @ 500 Hz) atau pilih "
        "**Skenario Demo Simulasi** untuk menguji seluruh pipeline DSP dan deteksi anomali."
    )

    col_src1, col_src2 = st.columns([2, 1])
    with col_src1:
        test_csv = st.file_uploader(
            "Unggah CSV Sinyal Uji (Normal / Anomali)",
            type=["csv"],
            key="test_csv_uploader",
        )
    with col_src2:
        demo_choice = st.selectbox(
            "Atau Pilih Skenario Demo Cepat:",
            [
                "Normal (Mesin Idle Sehat ~26.7 Hz)",
                "Anomali: Baut Longgar (Resonansi + Harmonik)",
                "Anomali: Bearing Aus (Broadband 55-85 Hz)",
                "Anomali: Misfire (Subharmonik 0.5x & 1.5x)",
            ],
        )

    scenario_map = {
        "Normal (Mesin Idle Sehat ~26.7 Hz)": "normal",
        "Anomali: Baut Longgar (Resonansi + Harmonik)": "baut_longgar",
        "Anomali: Bearing Aus (Broadband 55-85 Hz)": "bearing_aus",
        "Anomali: Misfire (Subharmonik 0.5x & 1.5x)": "misfire",
    }

    if test_csv is not None:
        try:
            loaded_test = load_raw_csv(test_csv, sensitivity=SENSITIVITY_DEFAULT)
            run_full_analysis_and_render(
                loaded_test,
                source_label=f"CSV Upload ({test_csv.name})",
                dsp_params=dsp_params,
                baseline=baseline_active,
                active_bundle=active_bundle,
                sigma_k=sigma_k,
                threshold_mult=threshold_mult,
            )
        except Exception as exc:
            st.error(f"Gagal memproses CSV uji: {exc}")
    else:
        st.info(
            "💡 Belum ada CSV uji yang diunggah — menampilkan **Mode Demo Simulasi**. "
            "Unggah `cek1.csv`–`cek5.csv` atau rekaman anomali di atas untuk menguji data asli motormu."
        )
        demo_bytes = generate_demo_csv_bytes(
            scenario=scenario_map[demo_choice], duration_s=20.0, seed=101
        )
        loaded_demo = load_raw_csv(io.BytesIO(demo_bytes), sensitivity=SENSITIVITY_DEFAULT)
        run_full_analysis_and_render(
            loaded_demo,
            source_label=f"Demo Simulasi — {demo_choice}",
            dsp_params=dsp_params,
            baseline=baseline_active,
            active_bundle=active_bundle,
            sigma_k=sigma_k,
            threshold_mult=threshold_mult,
        )


# ------------------------------------------------------------------------------
# TAB 2: KALIBRASI BASELINE NORMAL
# ------------------------------------------------------------------------------
with tab_calibrate:
    st.subheader("Kalibrasi Profil Spektrum Normal (Baseline Profiling)")
    st.markdown(
        "Unggah file CSV rekaman **motor kondisi NORMAL** (`cek1.csv`–`cek5.csv`) untuk membentuk "
        "kurva *Spectral Baseline Envelope* baru sesuai parameter filter di sidebar."
    )

    normal_uploads = st.file_uploader(
        "Unggah Dataset Normal (.csv, boleh banyak file sekaligus)",
        type=["csv"],
        accept_multiple_files=True,
        key="normal_calib_uploader",
    )

    col_cal1, col_cal2 = st.columns([1, 1])
    run_calib = col_cal1.button("🚀 Bangun Baseline Normal", type="primary")
    if "calibrated_baseline" in st.session_state:
        if col_cal2.button("🔄 Reset ke Baseline Default"):
            del st.session_state["calibrated_baseline"]
            st.rerun()

    if run_calib:
        if not normal_uploads:
            st.warning("Silakan unggah minimal 1 file CSV data normal terlebih dahulu.")
        else:
            all_spec = []
            drift_rows = []
            ref_freqs = None
            with st.spinner("Memproses seluruh file normal..."):
                for up in normal_uploads:
                    ld = load_raw_csv(up, sensitivity=SENSITIVITY_DEFAULT)
                    sig_ac, _ = remove_dc_offset(ld["acceleration_g"])
                    filt = apply_digital_filter(
                        sig_ac,
                        fs=ld["fs_actual"],
                        filter_family=filter_family,
                        filter_type=filter_type,
                        lowcut=lowcut,
                        highcut=highcut,
                        iir_order=iir_order,
                        fir_numtaps=fir_numtaps,
                    )["filtered"]
                    fft_o = segment_and_fft(
                        filt,
                        fs=ld["fs_actual"],
                        lowcut=lowcut,
                        highcut=highcut,
                    )
                    all_spec.append(fft_o["spectra"])
                    ref_freqs = fft_o["frequencies"]
                    dom_f, _ = compute_dominant_frequency(fft_o["spectra"], ref_freqs)
                    for idx_s, (t_s, df_hz) in enumerate(zip(fft_o["segment_starts_s"], dom_f)):
                        drift_rows.append(
                            {
                                "File": up.name,
                                "Segmen": idx_s + 1,
                                "Mulai (dtk)": t_s,
                                "Frekuensi Dominan (Hz)": df_hz,
                            }
                        )

            combined_spectra = np.concatenate(all_spec, axis=0)
            new_baseline = build_spectral_baseline(combined_spectra, ref_freqs, sigma_k=sigma_k)
            st.session_state["calibrated_baseline"] = new_baseline
            st.session_state["calibrated_baseline_info"] = (
                f"Kalibrasi {len(normal_uploads)} file ({combined_spectra.shape[0]} segmen)"
            )
            st.success(
                f"✅ Baseline normal berhasil dibentuk dari **{len(normal_uploads)} file** "
                f"(**{combined_spectra.shape[0]} segmen**)!"
            )

            drift_df = pd.DataFrame(drift_rows)
            fig_drift = go.Figure()
            for fname, grp in drift_df.groupby("File"):
                fig_drift.add_trace(
                    go.Scatter(
                        x=grp["Mulai (dtk)"],
                        y=grp["Frekuensi Dominan (Hz)"],
                        mode="lines+markers",
                        name=fname,
                    )
                )
            fig_drift.update_layout(
                title="Analisis Stabilitas / Frequency Drift Antar Rekaman Normal",
                xaxis_title="Waktu Mulai Segmen (detik)",
                yaxis_title="Frekuensi Dominan (Hz)",
                height=360,
                template="plotly_white",
            )
            st.plotly_chart(fig_drift, use_container_width=True)

            st.download_button(
                label="💾 Download `normal_baseline_model.npz`",
                data=export_baseline_npz_bytes(new_baseline),
                file_name="normal_baseline_model.npz",
                mime="application/octet-stream",
            )


# ------------------------------------------------------------------------------
# TAB 3: LIVE SERIAL ESP32
# ------------------------------------------------------------------------------
with tab_live:
    st.subheader("Akuisisi Real-Time via Serial USB ESP32 + MPU-6050")
    st.markdown(
        "Hubungkan ESP32 ke laptop melalui kabel USB data. Format baris Serial yang dibaca: "
        "`timestamp_us,raw_ax,raw_ay,raw_az` @ 500 Hz."
    )

    try:
        import serial  # type: ignore
        import serial.tools.list_ports  # type: ignore

        pyserial_ok = True
    except ImportError:
        pyserial_ok = False

    if not pyserial_ok:
        st.warning("Library `pyserial` belum terpasang. Jalankan `pip install pyserial`.")
    else:
        ports = list(serial.tools.list_ports.comports())
        port_options = [f"{p.device} — {p.description}" for p in ports]

        col_s1, col_s2, col_s3 = st.columns([2, 1, 1])
        selected_port_label = col_s1.selectbox(
            "Port Serial ESP32",
            port_options if port_options else ["Tidak ada port terdeteksi"],
        )
        baudrate = col_s2.selectbox("Baudrate", [115200, 230400, 500000, 921600], index=2)
        capture_sec = col_s3.number_input(
            "Durasi Rekam (detik)", min_value=4, max_value=60, value=6, step=2
        )

        if st.button("📡 Mulai Tangkap & Analisis Live dari ESP32", type="primary"):
            if not ports:
                st.error("Tidak ada port USB Serial yang terdeteksi. Periksa kabel USB ESP32.")
            else:
                port_dev = ports[port_options.index(selected_port_label)].device
                target_samples = int(capture_sec * FS_DEFAULT)
                rows_captured: List[List[float]] = []

                progress = st.progress(0, text=f"Menghubungkan ke {port_dev} @ {baudrate} bps...")
                try:
                    with serial.Serial(port_dev, baudrate=baudrate, timeout=1.0) as ser:
                        time.sleep(0.5)
                        ser.reset_input_buffer()
                        t_start = time.time()
                        max_wait = capture_sec + 5.0

                        while len(rows_captured) < target_samples and (time.time() - t_start) < max_wait:
                            raw_line = ser.readline().decode("utf-8", errors="ignore").strip()
                            if not raw_line:
                                continue
                            parts = raw_line.split(",")
                            if len(parts) == 4:
                                try:
                                    rows_captured.append([float(p) for p in parts])
                                except ValueError:
                                    continue

                            if len(rows_captured) % 100 == 0:
                                progress.progress(
                                    min(1.0, len(rows_captured) / target_samples),
                                    text=f"Merekam {len(rows_captured)} / {target_samples} sampel...",
                                )

                    progress.empty()
                    if len(rows_captured) < 500:
                        st.error(
                            f"Hanya menerima {len(rows_captured)} sampel valid. "
                            "Pastikan baudrate sesuai dan ESP32 mengirim `timestamp_us,ax,ay,az`."
                        )
                    else:
                        live_df = pd.DataFrame(rows_captured)
                        csv_buf = io.BytesIO()
                        live_df.to_csv(csv_buf, index=False, header=False)
                        st.session_state["last_live_csv"] = csv_buf.getvalue()
                        st.success(f"✅ Berhasil merekam **{len(rows_captured)} sampel** dari {port_dev}!")
                except Exception as exc:
                    progress.empty()
                    st.error(f"Gagal membaca port serial {port_dev}: {exc}")

        if "last_live_csv" in st.session_state:
            st.download_button(
                "💾 Simpan Hasil Rekaman Live ke CSV",
                data=st.session_state["last_live_csv"],
                file_name=f"rekaman_esp32_{int(time.time())}.csv",
                mime="text/csv",
            )
            loaded_live = load_raw_csv(
                io.BytesIO(st.session_state["last_live_csv"]),
                sensitivity=SENSITIVITY_DEFAULT,
            )
            run_full_analysis_and_render(
                loaded_live,
                source_label="Live Serial ESP32",
                dsp_params=dsp_params,
                baseline=baseline_active,
                active_bundle=active_bundle,
                sigma_k=sigma_k,
                threshold_mult=threshold_mult,
            )


# ------------------------------------------------------------------------------
# TAB 4: EVALUASI MODEL (HASIL NOTEBOOK FINAL) & RINGKASAN SISTEM
# ------------------------------------------------------------------------------
with tab_eval:
    st.subheader("Hasil Evaluasi Validasi Leave-One-Recording-Out (5-Fold)")
    st.markdown(
        "Ringkasan performa dari notebook final `Project_PengolahanSinyalDigital.ipynb` "
        "pada **140 segmen normal** (`cek1–cek5`) vs **420 segmen anomali** "
        "(`baut_longgar`, `bearing_aus`, `misfire`) dengan batas Out-of-Fold persentil ke-99:"
    )

    eval_df = pd.DataFrame(
        [
            {
                "Model": "Autoencoder (Pemenang 🏆)",
                "Threshold (OOF P99)": 13.5355,
                "ROC-AUC": 1.000,
                "Precision": 0.970,
                "Recall": 1.000,
                "F1-Score": 0.984,
                "False Alarm Rate": "3.6%",
            },
            {
                "Model": "Gabungan (AE + IForest)",
                "Threshold (OOF P99)": 4.2445,
                "ROC-AUC": 1.000,
                "Precision": 0.960,
                "Recall": 1.000,
                "F1-Score": 0.978,
                "False Alarm Rate": "5.0%",
            },
            {
                "Model": "Isolation Forest",
                "Threshold (OOF P99)": 0.6518,
                "ROC-AUC": 0.997,
                "Precision": 0.877,
                "Recall": 0.748,
                "F1-Score": 0.726,
                "False Alarm Rate": "7.9%",
            },
        ]
    )
    st.dataframe(eval_df, use_container_width=True, hide_index=True)

    # Tampilkan grafik laporan jika user menaruh PNG hasil Colab di folder reports/
    report_images = [
        ("roc_loro.png", "Kurva ROC (Leave-One-Recording-Out)"),
        ("precision_recall_curve.png", "Kurva Precision-Recall"),
        ("f1_score_comparison.png", "Perbandingan F1-Score Antar Model & Threshold"),
        ("false_alarm_boxplot.png", "Distribusi False Alarm Rate"),
    ]
    existing_imgs = [(REPORTS_DIR / fn, cap) for fn, cap in report_images if (REPORTS_DIR / fn).exists()]
    if existing_imgs:
        st.markdown("#### Grafik Evaluasi dari Notebook")
        cols_img = st.columns(2)
        for idx, (img_path, caption) in enumerate(existing_imgs):
            cols_img[idx % 2].image(str(img_path), caption=caption, use_container_width=True)

    st.divider()
    c_hw, c_sw = st.columns(2)
    with c_hw:
        st.markdown(
            """
            #### Spesifikasi Hardware Terpasang
            - **Mikrokontroler:** ESP32 DevKit
            - **Sensor:** IMU MPU-6050 (3-sumbu ±2g, `16384 LSB/g`)
            - **Pinout I2C & Daya:**
              - `SDA` → `GPIO 21 (D21)`
              - `SCL` → `GPIO 22 (D22)`
              - `VCC` → `3.3V` | `GND` → `GND`
            - **Sampling Rate:** `500 Hz` (Nyquist `250 Hz`, band analisis `2–90 Hz`)
            """
        )
    with c_sw:
        st.markdown("#### Status File Model Lokal (`models/`)")
        st.write(f"- **Model terdeteksi:** `{list(local_models.keys()) if local_models else 'Belum ada file .joblib di models/'}`")
        st.write(f"- **Baseline terdeteksi:** `{local_baseline_path.name if local_baseline_path else 'Belum ada normal_baseline_model.npz di models/'}`")
        if active_bundle is not None:
            st.json(
                {
                    "model_type": active_bundle["model_type"],
                    "threshold_oof_p99": round(active_bundle["threshold"], 5),
                    "jumlah_fitur": len(active_bundle["feature_names"]),
                    "ensemble": active_bundle["n_estimators_info"],
                    "band_edges_hz": active_bundle["band_edges"],
                }
            )
