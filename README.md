# Proyek Deteksi Anomali Getaran Mesin Sepeda Motor (MPU-6050 + FFT)

```text
proyek_getaran_motor/
├── app.py                              # Aplikasi web interaktif Streamlit (UI utama)
├── dsp_pipeline.py                     # Modul fungsi DSP (DC removal, IIR/FIR, FFT, PSD, fitur 48)
├── model_loader.py                     # Adapter pemuat model (.joblib) & detektor DSP MSE
├── JALANKAN_APP.bat                    # Pintasan klik-2x (Windows) untuk langsung buka Streamlit
├── requirements.txt                    # Daftar dependensi Python
├── README.md                           # Panduan struktur folder & cara menjalankan
├── models/                             # Taruh file hasil ekspor Google Colab di sini
│   ├── model_final_Autoencoder.joblib  # Model utama pemenang (F1=0.984, AUC=1.000, thr=13.5355) [WAJIB]
│   ├── normal_baseline_model.npz       # Kurva Spectral Baseline Envelope (±3σ) dari Cell 3     [WAJIB]
│   ├── model_final_Gabungan.joblib     # Model pembanding Gabungan AE + IForest                 [Opsional]
│   └── model_final_IForest.joblib      # Model pembanding Isolation Forest                      [Opsional]
├── data/                               # Folder dataset mentah & uji untuk demo presentasi
│   ├── anomali_sintetis_cek1-5.npz     # Arsip dataset evaluasi (hanya untuk notebook Colab)
│   ├── normal/                         # cek1.csv .. cek5.csv (rekaman motor normal)
│   └── uji/                            # File CSV uji normal / anomali fisik motor untuk demo
├── reports/                            # [Opsional] Grafik evaluasi hasil Colab (tampil otomatis di Tab 4)
│   ├── roc_loro.png
│   ├── precision_recall_curve.png
│   ├── f1_score_comparison.png
│   └── false_alarm_boxplot.png
├── notebooks/
│   └── Project_PengolahanSinyalDigital.ipynb  # Notebook final riset, training & evaluasi
└── firmware/
    └── PSD.ino                         # Kode Arduino C++ ESP32 + MPU-6050 (500 Hz, 460800 bps)
```

---

## Cara Menjalankan di Laptop (Windows / VS Code)

### 1. Siapkan File Model (Sekali Saja)
Taruh file hasil download dari Google Colab ke folder `models/`:
- **Wajib:** `model_final_Autoencoder.joblib` dan `normal_baseline_model.npz`
- **Opsional (untuk perbandingan langsung di sidebar):** `model_final_Gabungan.joblib` dan `model_final_IForest.joblib`
- **Opsional (untuk grafik laporan di Tab 4):** taruh `roc_loro.png`, `precision_recall_curve.png`, `f1_score_comparison.png`, dan `false_alarm_boxplot.png` ke folder `reports/`.

### 2. Install Library (Cukup Sekali Saja)
Buka terminal (PowerShell / VS Code) di dalam folder `proyek_getaran_motor/`, lalu jalankan:
```powershell
python -m pip install -r requirements.txt
```

### 3. Jalankan Aplikasi Web Streamlit
> ⚠️ **PENTING:** Jangan jalankan `app.py` memakai tombol **▶ Play** di VS Code!

Pilih salah satu cara berikut:
- **Cara A (Lewat Terminal / VS Code):**
  ```powershell
  python -m streamlit run app.py
  ```
- **Cara B (Paling Cepat di Windows):**
  Cukup **klik dua kali** file `JALANKAN_APP.bat` di dalam folder `proyek_getaran_motor/`.

### 4. Buka & Hentikan Aplikasi
- Browser akan otomatis terbuka di **`http://localhost:8501`** *(jika pertama kali diminta email di terminal, langsung tekan **Enter** saja)*.
- Untuk mematikan aplikasi setelah selesai demo: klik jendela terminal lalu tekan **`Ctrl + C`**.
- Sebelum memakai Tab **Live Serial ESP32**, pastikan **Serial Monitor Arduino IDE sudah ditutup** dan gunakan baudrate default **`460800`** (sesuai `firmware/PSD.ino`).
