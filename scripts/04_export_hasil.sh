#!/usr/bin/env bash
# Tahap 4 (persiapan data dashboard): menyalin hasil model dari HDFS ke folder lokal
# supaya bisa dibuka Tableau Public, lalu memberi nama file yang mudah dibaca.
#
# Jalankan dari folder utama repo, setelah 03_model_nyc.py selesai:
#   bash scripts/04_export_hasil.sh
#
# Hasil:
#   results/prediksi.csv      -> sumber data dashboard (data uji: aktual, prediksi, galat)
#   results/metrik_model.csv  -> RMSE, R2, MAE tiap model dan skenario
#   results/galat_jarak.csv   -> galat menurut kelompok jarak
#   model/rf_skenario_C_log/  -> model akhir: Random Forest skenario C, target log (format Spark MLlib)
set -euo pipefail

HDFS_BASE="/proyek_akhir/nyc_taxi"
mkdir -p results model

rm -rf results/dashboard_hdfs model/rf_skenario_C_log
hdfs dfs -get "$HDFS_BASE/dashboard" results/dashboard_hdfs
hdfs dfs -get "$HDFS_BASE/model/rf_skenario_C_log" model/rf_skenario_C_log

for nama in prediksi metrik_model galat_jarak; do
  cp results/dashboard_hdfs/"$nama"/part-*.csv results/"$nama".csv
done

ls -lh results/*.csv
echo "Model tersimpan di model/rf_skenario_C_log"
