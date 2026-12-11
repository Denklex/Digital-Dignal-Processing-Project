@echo off
cd /d "%~dp0"
echo ============================================================
echo   Menjalankan Aplikasi Deteksi Anomali Getaran Mesin Motor
echo   Buka browser di: http://localhost:8501
echo   Tekan Ctrl+C di jendela ini untuk menghentikan aplikasi
echo ============================================================
python -m streamlit run app.py
pause
