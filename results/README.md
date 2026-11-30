# Hasil

Diisi oleh `scripts/03_model_nyc.py` dan `scripts/04_export_hasil.sh`:

| File | Isi |
|---|---|
| `prediksi.csv` | Data uji (289.138 perjalanan) dengan durasi aktual, prediksi Random Forest skenario C, dan galat. Sumber data dashboard Tableau. |
| `metrik_model.csv` | RMSE, R², dan MAE tiap model (Linear Regression, Random Forest) dan skenario fitur (A, B, C). |
| `galat_jarak.csv` | MAE dan galat relatif median menurut kelompok jarak (Random Forest skenario A dan C). |
| `hasil_progress2.json` | Ringkasan semua angka di atas dalam satu file. |
