"""
model_loader.py
---------------
Adapter universal untuk memuat dan menjalankan inferensi seluruh file model
yang dihasilkan oleh notebook final `Project_PengolahanSinyalDigital.ipynb` (Cell 30):
1. `model_final_Autoencoder.joblib` -> {"model": (scaler, [5x MLPRegressor]), "threshold": float, "feature_names": list}
2. `model_final_IForest.joblib`     -> {"model": (scaler, [5x IsolationForest]), "threshold": float, "feature_names": list}
3. `model_final_Gabungan.joblib`    -> {"models": {"IForest": (sc, ifs), "Autoencoder": (sc, aes)}, "stat": {...}, "threshold": float, "feature_names": list}
4. Mode DSP Murni                   -> Spectral Residual / MSE terhadap `normal_baseline_model.npz`

Seluruh model menggunakan konvensi skor seragam:
    makin BESAR skor = makin ANOMALI (ANOMALI jika score > threshold)
"""

from __future__ import annotations

import io
from typing import Any, Dict, List, Optional, Tuple, Union

import joblib
import numpy as np

from dsp_pipeline import (
    DEFAULT_BAND_EDGES,
    compute_spectral_residual_metrics,
    extract_features,
    feature_names,
)


def _infer_single_model_type(estimators: List[Any]) -> str:
    if not estimators:
        return "unknown"
    cls_name = type(estimators[0]).__name__.lower()
    if "mlp" in cls_name or "autoencoder" in cls_name:
        return "autoencoder"
    if "isolationforest" in cls_name:
        return "iforest"
    return cls_name


def load_model_bundle(source: Union[str, io.BytesIO, Any]) -> Dict[str, Any]:
    """
    Memuat file .joblib hasil ekspor Cell 30 `Project_PengolahanSinyalDigital.ipynb`
    (Autoencoder, IForest, maupun Gabungan) dan menormalkannya ke format internal seragam.
    """
    raw = joblib.load(source)
    if not isinstance(raw, dict):
        raise ValueError("File .joblib harus berupa dictionary.")

    threshold = float(raw["threshold"])
    band_edges = list(raw.get("band_edges", DEFAULT_BAND_EDGES))
    feat_names = list(raw.get("feature_names", feature_names(band_edges=band_edges)))
    dsp_config = raw.get(
        "dsp_config",
        {
            "fs": 500.0,
            "lowcut": 2.0,
            "highcut": 90.0,
            "filter_order": 2,
            "filter_family": "IIR (Butterworth)",
            "fft_size": 2048,
            "segment_samples": 2000,
        },
    )

    # ------------------------------------------------------------------
    # KASUS 1: `model_final_Gabungan.joblib` dari Cell 30
    # {"models": {"IForest": (sc, ifs), "Autoencoder": (sc, aes)}, "stat": {...}, "threshold": ...}
    # ------------------------------------------------------------------
    if "models" in raw and isinstance(raw["models"], dict) and "stat" in raw:
        return {
            "model_type": "gabungan",
            "models_dict": raw["models"],
            "stat": raw["stat"],
            "threshold": threshold,
            "band_edges": band_edges,
            "feature_names": feat_names,
            "dsp_config": dsp_config,
            "n_estimators_info": {
                k: len(v[1]) for k, v in raw["models"].items() if isinstance(v, (tuple, list)) and len(v) == 2
            },
        }

    # ------------------------------------------------------------------
    # KASUS 2: `model_final_Autoencoder.joblib` atau `model_final_IForest.joblib` dari Cell 30
    # {"model": (scaler, [m0, m1, m2, m3, m4]), "threshold": ..., "feature_names": ...}
    # ------------------------------------------------------------------
    if "model" in raw and isinstance(raw["model"], (tuple, list)) and len(raw["model"]) == 2:
        scaler, estimators = raw["model"]
        model_type = str(raw.get("model_type", "")).lower().strip() or _infer_single_model_type(estimators)
        # Cek arah skor jika ada file legacy Cell 27 dengan threshold negatif
        score_direction = "lower_is_anomaly" if (model_type == "iforest" and threshold < 0) else "higher_is_anomaly"
        norm_thr = -threshold if score_direction == "lower_is_anomaly" else threshold
        return {
            "model_type": model_type,
            "scaler": scaler,
            "models": estimators,
            "threshold": norm_thr,
            "band_edges": band_edges,
            "feature_names": feat_names,
            "dsp_config": dsp_config,
            "n_estimators_info": len(estimators),
        }

    # ------------------------------------------------------------------
    # KASUS 3: Format eksplisit {"scaler": ..., "models": [...], "threshold": ...}
    # ------------------------------------------------------------------
    if "scaler" in raw and "models" in raw and isinstance(raw["models"], list):
        scaler = raw["scaler"]
        estimators = raw["models"]
        model_type = str(raw.get("model_type", "")).lower().strip() or _infer_single_model_type(estimators)
        score_direction = "lower_is_anomaly" if (model_type == "iforest" and threshold < 0) else "higher_is_anomaly"
        norm_thr = -threshold if score_direction == "lower_is_anomaly" else threshold
        return {
            "model_type": model_type,
            "scaler": scaler,
            "models": estimators,
            "threshold": norm_thr,
            "band_edges": band_edges,
            "feature_names": feat_names,
            "dsp_config": dsp_config,
            "n_estimators_info": len(estimators),
        }

    raise ValueError(
        f"Struktur file .joblib tidak dikenali. Key ditemukan: {list(raw.keys())}"
    )


def _score_iforest_tuple(model_tuple: Tuple[Any, List[Any]], X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    sc, estimators = model_tuple
    Xs = sc.transform(X)
    scores = -np.mean([m.score_samples(Xs) for m in estimators], axis=0)
    feat_contrib = Xs ** 2  # Z-score^2 per fitur sebagai proxy kontribusi anomali
    return scores, feat_contrib


def _score_autoencoder_tuple(model_tuple: Tuple[Any, List[Any]], X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    sc, aes = model_tuple
    Xs = sc.transform(X)
    feat_errors = np.mean([(m.predict(Xs) - Xs) ** 2 for m in aes], axis=0)  # (N, 48)
    scores = np.mean(feat_errors, axis=1)  # (N,)
    return scores, feat_errors


def predict_with_model(
    bundle: Dict[str, Any],
    spectra: np.ndarray,
    freqs: np.ndarray,
    threshold_multiplier: float = 1.0,
) -> Dict[str, Any]:
    """
    Menjalankan inferensi pada tensor spektrum (N, F, 3) menggunakan bundle model
    yang telah dimuat (Autoencoder, IForest, atau Gabungan).
    """
    band_edges = bundle["band_edges"]
    feat_names = bundle["feature_names"]
    model_type = bundle["model_type"]

    X = extract_features(spectra, freqs, band_edges=band_edges)

    if model_type == "autoencoder":
        scores, feat_errors = _score_autoencoder_tuple((bundle["scaler"], bundle["models"]), X)
        engine_label = "Autoencoder (Ensemble 5 Seed • Model Terbaik)"
        explain_metric_name = "Galat Rekonstruksi Autoencoder (MSE per Fitur)"
    elif model_type == "iforest":
        scores, feat_errors = _score_iforest_tuple((bundle["scaler"], bundle["models"]), X)
        engine_label = "Isolation Forest (Ensemble 5 Seed × 300 Trees)"
        explain_metric_name = "Deviasi Z-Score² dari Distribusi Normal"
    elif model_type == "gabungan":
        models_dict = bundle["models_dict"]
        stat = bundle["stat"]
        z_scores_list = []
        ae_feat_errors = None

        if "IForest" in models_dict:
            s_if, err_if = _score_iforest_tuple(models_dict["IForest"], X)
            mu_if, sd_if = stat["IForest"]
            z_scores_list.append((s_if - mu_if) / sd_if)
        if "Autoencoder" in models_dict:
            s_ae, ae_feat_errors = _score_autoencoder_tuple(models_dict["Autoencoder"], X)
            mu_ae, sd_ae = stat["Autoencoder"]
            z_scores_list.append((s_ae - mu_ae) / sd_ae)

        scores = np.mean(z_scores_list, axis=0)
        feat_errors = ae_feat_errors if ae_feat_errors is not None else err_if
        engine_label = "Model Gabungan (Z-Score Autoencoder + Isolation Forest)"
        explain_metric_name = "Galat Rekonstruksi Autoencoder (MSE per Fitur)"
    else:
        raise ValueError(f"Tipe model '{model_type}' belum didukung.")

    effective_threshold = float(bundle["threshold"]) * float(threshold_multiplier)
    is_anomaly = scores > effective_threshold

    focus_mask = is_anomaly if np.any(is_anomaly) else np.ones(len(scores), dtype=bool)
    mean_feat_contrib = np.mean(feat_errors[focus_mask], axis=0)

    return {
        "engine_label": engine_label,
        "model_type": model_type,
        "scores": scores,
        "threshold": effective_threshold,
        "base_threshold": float(bundle["threshold"]),
        "is_anomaly": is_anomaly,
        "anomaly_ratio": float(np.mean(is_anomaly)),
        "overall_status": "ANOMALI" if np.mean(is_anomaly) >= 0.25 else "NORMAL",
        "feature_names": feat_names,
        "feature_contrib": mean_feat_contrib,
        "explain_metric_name": explain_metric_name,
        "features_matrix": X,
    }


def predict_with_dsp_baseline(
    spectra: np.ndarray,
    freqs: np.ndarray,
    baseline: Dict[str, Any],
    sigma_k: float = 3.0,
    threshold_multiplier: float = 1.0,
    band_edges: Optional[List[float]] = None,
) -> Dict[str, Any]:
    """
    Deteksi anomali berbasis DSP murni (Spectral Residual / MSE terhadap Baseline Envelope).
    """
    dsp_metrics = compute_spectral_residual_metrics(
        spectra, freqs, baseline, sigma_k=sigma_k
    )
    scores = dsp_metrics["mse_total"]
    effective_threshold = dsp_metrics["mse_threshold"] * float(threshold_multiplier)
    is_anomaly = scores > effective_threshold

    edges = band_edges or DEFAULT_BAND_EDGES
    contrib_names: List[str] = []
    contrib_vals: List[float] = []
    mean_spec_test = np.mean(spectra, axis=0)
    mean_spec_base = dsp_metrics["mean_interp"]
    std_spec_base = dsp_metrics["std_interp"] + 1e-9

    for ax_idx, ax in enumerate(("X", "Y", "Z")):
        for lo, hi in zip(edges[:-1], edges[1:]):
            m = (freqs >= lo) & (freqs < hi)
            if np.any(m):
                z_band = np.mean(
                    np.maximum(
                        0.0,
                        (mean_spec_test[m, ax_idx] - mean_spec_base[m, ax_idx])
                        / std_spec_base[m, ax_idx],
                    )
                )
            else:
                z_band = 0.0
            contrib_names.append(f"{ax}_E_{lo:g}-{min(hi, 90):g}Hz")
            contrib_vals.append(float(z_band))

    return {
        "engine_label": "DSP Murni — Spectral Residual (MSE vs Baseline Envelope)",
        "model_type": "dsp_mse",
        "scores": scores,
        "threshold": float(effective_threshold),
        "base_threshold": float(dsp_metrics["mse_threshold"]),
        "is_anomaly": is_anomaly,
        "anomaly_ratio": float(np.mean(is_anomaly)),
        "overall_status": "ANOMALI" if np.mean(is_anomaly) >= 0.25 else "NORMAL",
        "feature_names": contrib_names,
        "feature_contrib": np.asarray(contrib_vals, dtype=np.float64),
        "explain_metric_name": "Mean Z-Score Residual Pita Frekuensi",
        "dsp_metrics": dsp_metrics,
    }
