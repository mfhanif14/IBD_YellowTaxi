#!/usr/bin/env bash
# Tahap 1 (ingest + simpan): memasukkan NYC.csv ke HDFS sebagai data mentah (batch).
#
# Jalankan dari folder utama repo:
#   bash scripts/01_ingest_hdfs.sh                 # memakai data/raw/NYC.csv
#   bash scripts/01_ingest_hdfs.sh ~/Downloads/NYC.csv
#
# Prasyarat: HDFS menyala (jps menampilkan NameNode dan DataNode).
set -euo pipefail

CSV="${1:-data/raw/NYC.csv}"
HDFS_DIR="/proyek_akhir/nyc_taxi/raw"

if [ ! -f "$CSV" ]; then
  echo "File tidak ditemukan: $CSV"
  echo "Unduh NYC.csv dari Kaggle dulu (lihat data/README.md)."
  exit 1
fi

hdfs dfs -mkdir -p "$HDFS_DIR"
# Disimpan dengan nama tetap NYC.csv karena itu yang dibaca 02_preprocess_nyc.py
hdfs dfs -put -f "$CSV" "$HDFS_DIR/NYC.csv"
hdfs dfs -ls "$HDFS_DIR"
echo "Selesai. Ukuran file di HDFS harus sama dengan file asli: $(wc -c < "$CSV") byte"
