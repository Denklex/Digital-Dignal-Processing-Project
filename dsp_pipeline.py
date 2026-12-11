"""
dsp_pipeline.py
---------------
Modul Pengolahan Sinyal Digital (DSP) terpusat untuk:
"Rancang Bangun Sistem Deteksi Anomali Getaran Mesin Sepeda Motor
Menggunakan Sensor MPU-6050 Berbasis Analisis Spektrum FFT"

Seluruh fungsi di sini diselaraskan dengan pipeline pada notebook eksperimen
(Fs = 500 Hz, sensitivitas ±2g = 16384 LSB/g, segmentasi 4 detik overlap 50%,
Hann window, zero-padded FFT 2048, serta ekstraksi 48 fitur spektral),
ditambah opsi filter FIR, perhitungan PSD (Welch), dan metrik Spectral Residual/MSE.
"""

from __future__ import annotations

import io
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, firwin, freqz, sosfiltfilt, sosfreqz, welch

# ==============================================================================
# KONSTANTA DEFAULT (SELARAS DENGAN NOTEBOOK EKSPERIMEN)
# ==============================================================================
FS_DEFAULT: float = 500.0
SENSITIVITY_DEFAULT: float = 16384.0  # MPU-6050 ±2g (LSB/g)
LOWCUT_DEFAULT: float = 2.0
HIGHCUT_DEFAULT: float = 90.0
FILTER_ORDER_DEFAULT: int = 2
FIR_NUMTAPS_DEFAULT: int = 101
SEGMENT_SECONDS_DEFAULT: float = 4.0
OVERLAP_DEFAULT: float = 0.50
FFT_SIZE_DEFAULT: int = 2048
EDGE_SECONDS_DEFAULT: float = 1.0
AXIS_NAMES: Tuple[str, str, str] = ("X", "Y", "Z")

# Batas pita frekuensi default (11 pita -> 3 sumbu x 16 fitur = 48 fitur)
DEFAULT_BAND_EDGES: List[float] = [
    2, 10, 20, 24, 28, 32, 40, 50, 60, 70, 80, 90.1
]


# ==============================================================================
# 1. PEMBACAAN DATA CSV ESP32 & VALIDASI SAMPLING
# ==============================================================================
def load_raw_csv(
    source: Union[str, io.BytesIO, io.StringIO, Any],
    sensitivity: float = SENSITIVITY_DEFAULT,
    expected_fs: float = FS_DEFAULT,
) -> Dict[str, Any]:
    """
    Membaca file CSV rekaman ESP32 + MPU-6050 berformat 4 kolom:
    [timestamp_us, raw_ax, raw_ay, raw_az] (tanpa header ataupun dengan header).

    Mengembalikan dictionary berisi timestamp, waktu relatif (detik),
    sinyal akselerasi (g), sampling rate aktual, serta diagnostik kualitas sampling.
    """
    df = pd.read_csv(source, header=None)

    # Deteksi otomatis jika baris pertama adalah header teks
    first_row_numeric = pd.to_numeric(df.iloc[0], errors="coerce")
    if first_row_numeric.isna().any():
        df = df.iloc[1:].reset_index(drop=True)

    if df.shape[1] < 4:
        raise ValueError(
            f"Format CSV harus memiliki minimal 4 kolom (timestamp_us, ax, ay, az), "
            f"ditemukan {df.shape[1]} kolom."
        )

    df = df.iloc[:, :4].apply(pd.to_numeric, errors="coerce").dropna()
    if len(df) < 16:
        raise ValueError("Jumlah sampel valid terlalu sedikit (< 16 baris).")

    timestamp = df.iloc[:, 0].to_numpy(dtype=np.int64)
    raw = df.iloc[:, 1:4].to_numpy(dtype=np.float64)

    dt = np.diff(timestamp)
    invalid_dt_count = int(np.sum(dt <= 0))
    positive_dt = dt[dt > 0]
    if len(positive_dt) == 0:
        raise ValueError("Timestamp tidak valid (seluruh selisih dt <= 0).")

    median_dt_us = float(np.median(positive_dt))
    fs_actual = 1_000_000.0 / median_dt_us
    jitter_std_us = float(np.std(positive_dt))
    dropped_packets = int(np.sum(positive_dt > 1.5 * median_dt_us))

    t = (timestamp - timestamp[0]) / 1_000_000.0

    # Deteksi apakah data sudah dalam satuan g atau masih raw ADC LSB
    # Jika nilai maksimum absolut > 20, hampir pasti raw ADC (±32768)
    is_raw_adc = bool(np.max(np.abs(raw)) > 20.0)
    acceleration = raw / sensitivity if is_raw_adc else raw.copy()

    return {
        "timestamp_us": timestamp,
        "time": t,
        "raw_adc": raw,
        "acceleration_g": acceleration,
        "is_raw_adc": is_raw_adc,
        "n_samples": len(t),
        "duration_s": float(t[-1] - t[0]) if len(t) > 1 else 0.0,
        "fs_actual": fs_actual,
        "fs_match": bool(np.isclose(fs_actual, expected_fs, atol=5.0)),
        "median_dt_us": median_dt_us,
        "jitter_std_us": jitter_std_us,
        "invalid_dt_count": invalid_dt_count,
        "dropped_packets": dropped_packets,
    }


# ==============================================================================
# 2. PREPROCESSING: DC OFFSET REMOVAL & DIGITAL FILTERING (IIR / FIR)
# ==============================================================================
def remove_dc_offset(acceleration: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Menghapus komponen DC (gravitasi statis & bias sensor) per sumbu."""
    dc_offset = np.mean(acceleration, axis=0)
    signal_ac = acceleration - dc_offset
    return signal_ac, dc_offset


def apply_digital_filter(
    signal_ac: np.ndarray,
    fs: float = FS_DEFAULT,
    filter_family: str = "IIR (Butterworth)",
    filter_type: str = "Band-pass",
    lowcut: float = LOWCUT_DEFAULT,
    highcut: float = HIGHCUT_DEFAULT,
    iir_order: int = FILTER_ORDER_DEFAULT,
    fir_numtaps: int = FIR_NUMTAPS_DEFAULT,
) -> Dict[str, Any]:
    """
    Merancang dan menerapkan filter digital zero-phase (IIR Butterworth atau FIR Hann)
    pada sinyal 3-sumbu (N, 3), sekaligus mengembalikan kurva respons frekuensi filter.
    """
    nyquist = 0.5 * fs
    low = max(0.1, min(float(lowcut), nyquist - 2.0))
    high = max(low + 1.0, min(float(highcut), nyquist - 0.5))

    is_bandpass = filter_type.lower().startswith("band")

    if filter_family.upper().startswith("IIR"):
        btype = "bandpass" if is_bandpass else "highpass"
        wn: Union[float, List[float]] = [low, high] if is_bandpass else low
        sos = butter(int(iir_order), wn, btype=btype, fs=fs, output="sos")

        filtered = np.column_stack(
            [sosfiltfilt(sos, signal_ac[:, axis]) for axis in range(signal_ac.shape[1])]
        )
        w_hz, h = sosfreqz(sos, worN=1024, fs=fs)
        effective_order = int(iir_order) * (2 if is_bandpass else 1) * 2
        filter_desc = (
            f"IIR Butterworth {filter_type}, orde={iir_order} "
            f"(zero-phase efektif={effective_order}), "
            f"cutoff={low:.1f}-{high:.1f} Hz"
            if is_bandpass
            else f"IIR Butterworth {filter_type}, orde={iir_order}, cutoff={low:.1f} Hz"
        )
    else:
        # FIR memerlukan jumlah tap ganjil untuk high-pass / band-pass simetris (Tipe I)
        numtaps = int(fir_numtaps)
        if numtaps % 2 == 0:
            numtaps += 1
        # Pastikan panjang sinyal cukup untuk filtfilt (padlen = 3 * numtaps)
        max_safe_taps = max(11, (len(signal_ac) // 4) | 1)
        if numtaps > max_safe_taps:
            numtaps = max_safe_taps if max_safe_taps % 2 == 1 else max_safe_taps - 1

        if is_bandpass:
            b = firwin(
                numtaps,
                [low, high],
                pass_zero="bandpass",
                window="hann",
                fs=fs,
            )
            filter_desc = (
                f"FIR Windowed (Hann) Band-pass, taps={numtaps}, "
                f"cutoff={low:.1f}-{high:.1f} Hz"
            )
        else:
            b = firwin(
                numtaps,
                low,
                pass_zero="highpass",
                window="hann",
                fs=fs,
            )
            filter_desc = (
                f"FIR Windowed (Hann) High-pass, taps={numtaps}, cutoff={low:.1f} Hz"
            )

        filtered = np.column_stack(
            [filtfilt(b, [1.0], signal_ac[:, axis]) for axis in range(signal_ac.shape[1])]
        )
        w_hz, h = freqz(b, [1.0], worN=1024, fs=fs)

    mag_db = 20.0 * np.log10(np.maximum(np.abs(h), 1e-8))
    rms_per_axis = np.sqrt(np.mean(filtered ** 2, axis=0))

    return {
        "filtered": filtered,
        "rms_per_axis": rms_per_axis,
        "freq_response_hz": w_hz,
        "freq_response_db": mag_db,
        "filter_desc": filter_desc,
    }


# ==============================================================================
# 3. SEGMENTASI, TRANSFORMASI FFT, DAN PSD (WELCH)
# ==============================================================================
def segment_and_fft(
    filtered: np.ndarray,
    fs: float = FS_DEFAULT,
    lowcut: float = LOWCUT_DEFAULT,
    highcut: float = HIGHCUT_DEFAULT,
    segment_seconds: float = SEGMENT_SECONDS_DEFAULT,
    overlap: float = OVERLAP_DEFAULT,
    fft_size: int = FFT_SIZE_DEFAULT,
    edge_seconds: float = EDGE_SECONDS_DEFAULT,
) -> Dict[str, Any]:
    """
    Memotong transien tepi, melakukan segmentasi overlapping, menerapkan Hann window,
    menghitung one-sided amplitude spectrum via zero-padded rFFT, serta menghitung PSD Welch.

    Output `spectra` berdimensi (N_segmen, F_bins, 3).
    """
    n_total = len(filtered)
    segment_samples = int(round(fs * segment_seconds))
    hop_size = max(1, int(round(segment_samples * (1.0 - overlap))))
    edge_samples = int(round(fs * edge_seconds))

    # Jika sinyal cukup panjang, buang tepi awal & akhir untuk hindari efek transien filter.
    # Jika sinyal pendek (misal jendela live 4 detik dari ESP32), gunakan seluruh sinyal.
    if n_total >= segment_samples + 2 * edge_samples:
        trimmed = filtered[edge_samples : n_total - edge_samples]
        effective_edge_s = edge_samples / fs
    else:
        trimmed = filtered
        effective_edge_s = 0.0
        if len(trimmed) < segment_samples:
            segment_samples = len(trimmed)
            hop_size = segment_samples

    actual_fft_size = max(int(fft_size), int(2 ** np.ceil(np.log2(max(segment_samples, 16)))))
    window = np.hanning(segment_samples)
    window_sum = float(np.sum(window))

    frequencies = np.fft.rfftfreq(actual_fft_size, d=1.0 / fs)
    freq_mask = (frequencies >= lowcut) & (frequencies <= highcut)
    selected_freqs = frequencies[freq_mask]

    segments_spectra: List[np.ndarray] = []
    segment_starts_s: List[float] = []

    for start in range(0, len(trimmed) - segment_samples + 1, hop_size):
        seg = trimmed[start : start + segment_samples]
        seg_spec = np.empty((len(selected_freqs), 3), dtype=np.float64)

        for axis in range(3):
            windowed = seg[:, axis] * window
            fft_res = np.fft.rfft(windowed, n=actual_fft_size)
            amp = np.abs(fft_res) * 2.0 / window_sum
            amp[0] /= 2.0
            if actual_fft_size % 2 == 0:
                amp[-1] /= 2.0
            seg_spec[:, axis] = amp[freq_mask]

        segments_spectra.append(seg_spec)
        segment_starts_s.append(effective_edge_s + start / fs)

    spectra_tensor = np.asarray(segments_spectra, dtype=np.float64)

    # Hitung Power Spectral Density (PSD) menggunakan metode Welch
    nperseg = min(segment_samples, len(trimmed))
    psd_list = []
    psd_freqs = np.array([])
    for axis in range(3):
        f_w, pxx = welch(
            trimmed[:, axis],
            fs=fs,
            window="hann",
            nperseg=nperseg,
            noverlap=nperseg // 2,
            nfft=actual_fft_size,
        )
        psd_mask = (f_w >= lowcut) & (f_w <= highcut)
        psd_freqs = f_w[psd_mask]
        psd_list.append(pxx[psd_mask])
    psd_matrix = np.column_stack(psd_list)  # (F_psd, 3)

    return {
        "frequencies": selected_freqs,
        "spectra": spectra_tensor,
        "segment_starts_s": np.asarray(segment_starts_s, dtype=np.float64),
        "n_segments": len(segments_spectra),
        "segment_samples": segment_samples,
        "fft_size": actual_fft_size,
        "freq_resolution_hz": fs / actual_fft_size,
        "psd_frequencies": psd_freqs,
        "psd": psd_matrix,
    }


# ==============================================================================
# 4. SPECTRAL BASELINE ENVELOPE & METRIK DSP KLASIK (SPECTRAL RESIDUAL / MSE)
# ==============================================================================
def build_spectral_baseline(
    spectra: np.ndarray,
    frequencies: np.ndarray,
    sigma_k: float = 3.0,
) -> Dict[str, Any]:
    """
    Membentuk Spectral Baseline Envelope (mean, std, upper, lower) dari spektrum
    data normal (N, F, 3) sekaligus statistik Spectral Residual (MSE) normal.
    """
    baseline: Dict[str, Any] = {
        "frequencies": np.asarray(frequencies, dtype=np.float64),
        "n_segments": int(spectra.shape[0]),
        "sigma_k": float(sigma_k),
    }

    mean_all = np.mean(spectra, axis=0)  # (F, 3)
    ddof = 1 if spectra.shape[0] > 1 else 0
    std_all = np.std(spectra, axis=0, ddof=ddof)  # (F, 3)

    for idx, ax in enumerate(AXIS_NAMES):
        m = mean_all[:, idx]
        s = std_all[:, idx]
        baseline[f"mean_{ax}"] = m
        baseline[f"std_{ax}"] = s
        baseline[f"upper_{ax}"] = m + sigma_k * s
        baseline[f"lower_{ax}"] = np.maximum(0.0, m - sigma_k * s)

    # Hitung distribusi Spectral MSE pada data normal untuk threshold DSP
    mse_normal = np.mean((spectra - mean_all[None, :, :]) ** 2, axis=(1, 2))
    baseline["normal_mse_mean"] = float(np.mean(mse_normal))
    baseline["normal_mse_std"] = float(np.std(mse_normal, ddof=ddof))
    baseline["normal_mse_p99"] = float(np.percentile(mse_normal, 99.0))
    return baseline


def load_baseline_npz(source: Union[str, io.BytesIO, Any]) -> Dict[str, Any]:
    """Memuat file `normal_baseline_model.npz` hasil ekspor Cell 3 notebook."""
    d = np.load(source, allow_pickle=False)
    baseline: Dict[str, Any] = {"frequencies": d["frequencies"].astype(np.float64)}
    for ax in AXIS_NAMES:
        baseline[f"mean_{ax}"] = d[f"mean_{ax}"].astype(np.float64)
        baseline[f"std_{ax}"] = d[f"std_{ax}"].astype(np.float64)
        baseline[f"upper_{ax}"] = (
            d[f"upper_{ax}"].astype(np.float64)
            if f"upper_{ax}" in d.files
            else baseline[f"mean_{ax}"] + 3.0 * baseline[f"std_{ax}"]
        )
        baseline[f"lower_{ax}"] = (
            d[f"lower_{ax}"].astype(np.float64)
            if f"lower_{ax}" in d.files
            else np.maximum(0.0, baseline[f"mean_{ax}"] - 3.0 * baseline[f"std_{ax}"])
        )
    if "normal_mse_p99" in d.files:
        baseline["normal_mse_p99"] = float(d["normal_mse_p99"])
    return baseline


def export_baseline_npz_bytes(baseline: Dict[str, Any]) -> bytes:
    """Menyimpan dictionary baseline ke bytes .npz agar dapat diunduh dari Streamlit."""
    buf = io.BytesIO()
    payload = {"frequencies": baseline["frequencies"]}
    for ax in AXIS_NAMES:
        payload[f"mean_{ax}"] = baseline[f"mean_{ax}"]
        payload[f"std_{ax}"] = baseline[f"std_{ax}"]
        payload[f"upper_{ax}"] = baseline[f"upper_{ax}"]
        payload[f"lower_{ax}"] = baseline[f"lower_{ax}"]
    if "normal_mse_p99" in baseline:
        payload["normal_mse_p99"] = np.array(baseline["normal_mse_p99"])
    np.savez_compressed(buf, **payload)
    buf.seek(0)
    return buf.read()


def compute_spectral_residual_metrics(
    spectra: np.ndarray,
    frequencies: np.ndarray,
    baseline: Dict[str, Any],
    sigma_k: float = 3.0,
) -> Dict[str, Any]:
    """
    Menghitung metrik jarak spektrum berbasis DSP murni terhadap Spectral Baseline:
    - Spectral MSE per segmen & per sumbu
    - Normalized Residual (Z-score rata-rata di atas baseline)
    - Envelope Exceedance Ratio (% frequency bins yang keluar dari mean + k*std)
    """
    base_freqs = baseline["frequencies"]
    mean_stack = np.column_stack([baseline[f"mean_{ax}"] for ax in AXIS_NAMES])
    std_stack = np.column_stack([baseline[f"std_{ax}"] for ax in AXIS_NAMES])

    # Interpolasi baseline ke grid frekuensi sinyal uji jika berbeda (misal cutoff diubah user)
    if len(base_freqs) != len(frequencies) or not np.allclose(base_freqs, frequencies):
        mean_interp = np.column_stack(
            [np.interp(frequencies, base_freqs, mean_stack[:, i]) for i in range(3)]
        )
        std_interp = np.column_stack(
            [np.interp(frequencies, base_freqs, std_stack[:, i]) for i in range(3)]
        )
    else:
        mean_interp = mean_stack
        std_interp = std_stack

    upper_interp = mean_interp + sigma_k * std_interp
    lower_interp = np.maximum(0.0, mean_interp - sigma_k * std_interp)

    residual = spectra - mean_interp[None, :, :]  # (N, F, 3)
    mse_per_axis = np.mean(residual ** 2, axis=1)  # (N, 3)
    mse_total = np.mean(mse_per_axis, axis=1)  # (N,)

    z_excess = np.maximum(0.0, (spectra - upper_interp[None, :, :]) / (std_interp[None, :, :] + 1e-9))
    exceed_ratio = np.mean(spectra > upper_interp[None, :, :], axis=(1, 2))  # (N,)

    # Threshold berbasis sigma_k pada skala MSE (heuristik teoretis jika p99 tidak tersedia)
    # Ekspektasi E[(S - mu)^2] = mean(std^2); batas atas = (sigma_k^2) * mean(std^2)
    base_var = float(np.mean(std_interp ** 2))
    mse_threshold = baseline.get("normal_mse_p99")
    if mse_threshold is None:
        mse_threshold = (sigma_k ** 2) * base_var
    else:
        # Skalakan terhadap perubahan sigma_k relatif ke default 3.0
        mse_threshold = float(mse_threshold) * ((sigma_k / 3.0) ** 2)

    return {
        "mse_total": mse_total,
        "mse_per_axis": mse_per_axis,
        "mse_threshold": float(mse_threshold),
        "exceed_ratio": exceed_ratio,
        "z_excess_mean": np.mean(z_excess, axis=(1, 2)),
        "mean_interp": mean_interp,
        "std_interp": std_interp,
        "upper_interp": upper_interp,
        "lower_interp": lower_interp,
    }


# ==============================================================================
# 5. EKSTRAKSI 48 FITUR SPEKTRAL (SELARAS DENGAN CELL 23 & CELL 33)
# ==============================================================================
def feature_names(
    axes: Sequence[str] = AXIS_NAMES,
    band_edges: Sequence[float] = DEFAULT_BAND_EDGES,
) -> List[str]:
    """Menghasilkan daftar nama fitur (default 48 fitur: 3 sumbu x 16)."""
    names: List[str] = []
    for ax in axes:
        for lo, hi in zip(band_edges[:-1], band_edges[1:]):
            names.append(f"{ax}_E_{lo:g}-{min(hi, 90):g}Hz")
        names += [
            f"{ax}_peak_freq",
            f"{ax}_peak_amp",
            f"{ax}_rms",
            f"{ax}_centroid",
            f"{ax}_spread",
        ]
    return names


def extract_features(
    spectra: np.ndarray,
    freqs: np.ndarray,
    band_edges: Sequence[float] = DEFAULT_BAND_EDGES,
) -> np.ndarray:
    """
    Mengekstrak matriks fitur (N, 3 * (len(band_edges)-1 + 5)) dari tensor spektrum (N, F, 3).
    Urutan dan rumus identik dengan Cell 23 & Cell 33 pada notebook eksperimen.
    """
    n, _, n_axes = spectra.shape
    feats: List[np.ndarray] = []
    for a in range(n_axes):
        S = spectra[:, :, a]
        P = S ** 2
        cols = []
        for lo, hi in zip(band_edges[:-1], band_edges[1:]):
            m = (freqs >= lo) & (freqs < hi)
            if np.any(m):
                cols.append(P[:, m].sum(axis=1))
            else:
                cols.append(np.zeros(n, dtype=np.float64))
        idx = S.argmax(axis=1)
        cols.append(freqs[idx])
        cols.append(S[np.arange(n), idx])
        cols.append(np.sqrt(P.mean(axis=1)))
        tot = P.sum(axis=1) + 1e-12
        centroid = (P * freqs[None, :]).sum(axis=1) / tot
        spread = np.sqrt((P * (freqs[None, :] - centroid[:, None]) ** 2).sum(axis=1) / tot)
        cols.append(centroid)
        cols.append(spread)
        feats.append(np.column_stack(cols))
    return np.hstack(feats)


def compute_dominant_frequency(
    spectra: np.ndarray,
    freqs: np.ndarray,
    search_range: Tuple[float, float] = (20.0, 35.0),
) -> Tuple[np.ndarray, np.ndarray]:
    """Menghitung frekuensi dominan (Hz) & estimasi RPM pada rentang idle mesin."""
    mask = (freqs >= search_range[0]) & (freqs <= search_range[1])
    if not np.any(mask):
        mask = np.ones_like(freqs, dtype=bool)
    mean_mag = spectra[:, mask, :].mean(axis=2)
    dom_freq = freqs[mask][np.argmax(mean_mag, axis=1)]
    est_rpm = dom_freq * 60.0
    return dom_freq, est_rpm


# ==============================================================================
# 6. GENERATOR SINYAL SIMULASI (UNTUK UJI DEMO & PREVIEW SEBELUM DATA/MODEL SIAP)
# ==============================================================================
def generate_demo_csv_bytes(
    scenario: str = "normal",
    duration_s: float = 20.0,
    fs: float = FS_DEFAULT,
    seed: int = 42,
) -> bytes:
    """
    Membuat data CSV simulasi realistis dalam format ESP32 (timestamp_us, raw_ax, raw_ay, raw_az)
    yang meniru karakteristik motor pada cek1-cek5 (idle ~26.7 Hz, DC offset Z≈1.02g).

    Skenario tersedia:
    - 'normal'       : getaran idle sehat stabil (~26.7 Hz + harmonik 2x kecil)
    - 'baut_longgar' : tambahan resonansi tajam ~47 Hz + harmonik 2x/3x menguat
    - 'bearing_aus'  : kenaikan noise broadband frekuensi tinggi (55-85 Hz)
    - 'misfire'      : kemunculan subharmonik 0.5x (~13.4 Hz) & 1.5x (~40.1 Hz) + sideband
    """
    rng = np.random.default_rng(seed)
    n = int(round(duration_s * fs))
    t = np.arange(n, dtype=np.float64) / fs
    timestamp_us = (t * 1_000_000).astype(np.int64)

    # Drift halus RPM normal (26.5 - 27.1 Hz)
    f0 = 26.7 + 0.25 * np.sin(2 * np.pi * 0.05 * t)
    phase = 2 * np.pi * np.cumsum(f0) / fs

    # Profil getaran normal mirip cek1-cek5 (X dominan ~0.14g RMS, Y ~0.05g, Z ~0.075g)
    dc = np.array([-0.058, 0.252, 1.017])
    amp_base = np.array([0.16, 0.055, 0.085])
    amp_2x = np.array([0.04, 0.02, 0.03])

    acc = np.zeros((n, 3), dtype=np.float64)
    for ax in range(3):
        acc[:, ax] = (
            dc[ax]
            + amp_base[ax] * np.sin(phase + rng.uniform(0, 2 * np.pi))
            + amp_2x[ax] * np.sin(2 * phase + rng.uniform(0, 2 * np.pi))
            + rng.normal(0.0, 0.015, size=n)
        )

    if scenario == "baut_longgar":
        # Resonansi komponen longgar di 47 Hz + harmonik menguat
        acc[:, 0] += 0.095 * np.sin(2 * np.pi * 47.0 * t) + 0.06 * np.sin(2 * phase)
        acc[:, 2] += 0.075 * np.sin(2 * np.pi * 47.0 * t + 0.7) + 0.05 * np.sin(3 * phase)
    elif scenario == "bearing_aus":
        # Noise broadband frekuensi tinggi 55-85 Hz
        for f_hi in np.linspace(55.0, 84.0, 14):
            ph_hi = rng.uniform(0, 2 * np.pi, size=3)
            acc += rng.uniform(0.015, 0.032, size=(1, 3)) * np.sin(
                2 * np.pi * f_hi * t[:, None] + ph_hi[None, :]
            )
    elif scenario == "misfire":
        # Subharmonik 0.5x (~13.35 Hz) & 1.5x (~40.05 Hz) + sideband modulasi
        acc[:, 0] += 0.09 * np.sin(0.5 * phase) + 0.06 * np.sin(1.5 * phase)
        acc[:, 1] += 0.05 * np.sin(0.5 * phase + 0.4) + 0.04 * np.sin(2 * np.pi * 21.5 * t)
        acc[:, 2] += 0.07 * np.sin(0.5 * phase + 1.1) + 0.05 * np.sin(1.5 * phase)

    raw_adc = np.round(acc * SENSITIVITY_DEFAULT).astype(np.int64)
    out = pd.DataFrame(
        {
            0: timestamp_us,
            1: raw_adc[:, 0],
            2: raw_adc[:, 1],
            3: raw_adc[:, 2],
        }
    )
    buf = io.BytesIO()
    out.to_csv(buf, index=False, header=False)
    buf.seek(0)
    return buf.read()
