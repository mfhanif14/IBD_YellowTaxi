# Hasil

Diisi oleh `scripts/03_model_nyc.py` dan `scripts/04_export_hasil.sh`:

| File | Isi |
|---|---|
| `prediksi.csv` | Data uji (289.138 perjalanan) dengan durasi aktual, prediksi model akhir (Random Forest skenario C, target log), dan galat. Sumber data dashboard Tableau. |
| `metrik_model.csv` | RMSE, R², MAE, dan RMSLE tiap model (Linear Regression, Random Forest) dan skenario fitur (A, B, C, serta C dengan target log untuk Random Forest). |
| `galat_jarak.csv` | MAE dan galat relatif median menurut kelompok jarak (Random Forest semua skenario). Sumber data grafik perbandingan skenario di dashboard. |
| `hasil_progress2.json` | Ringkasan semua angka di atas, termasuk analisis batas bawah prediksi, dalam satu file. |
