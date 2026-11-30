# Prediksi Durasi Perjalanan Yellow Taxi NYC Berdasarkan Lokasi dan Waktu

Proyek Akhir Analisis Big Data · Muhammad Farid Hanief Hidayat (20190140109)

## Deskripsi singkat

Proyek ini memprediksi durasi perjalanan Yellow Taxi di New York City dari lokasi dan waktu penjemputan serta lokasi tujuan, memakai **Linear Regression** dan **Random Forest** (Spark MLlib) pada 1,4 juta perjalanan tahun 2016.

Fokus analisisnya ada dua:

1. **Pengaruh rekayasa fitur.** Model diuji pada tiga skenario fitur: A (koordinat mentah), B (A + jarak), dan C (B + jam, hari, akhir pekan, bulan).
2. **Pada jarak berapa prediksi paling meleset.** Galat dianalisis per kelompok jarak perjalanan.

Pipeline berjalan secara batch: **ingest → simpan di HDFS → preprocessing (PySpark) → pemodelan (Spark MLlib) → visualisasi (Tableau Public)**.

![Arsitektur pipeline](docs/arsitektur_pipeline.png)

## Struktur folder

```
ProyekAkhir_20190140109/
├── README.md
├── requirements.txt
├── scripts/                         # pipeline utama, dijalankan berurutan
│   ├── 01_ingest_hdfs.sh            # NYC.csv -> HDFS /raw
│   ├── 02_preprocess_nyc.py         # PySpark: cek kualitas, bersihkan, kolom turunan -> HDFS /clean (Parquet)
│   ├── 03_model_nyc.py              # Spark MLlib: latih & evaluasi LR dan RF -> HDFS /model, /dashboard
│   └── 04_export_hasil.sh           # salin hasil dan model dari HDFS -> results/, model/
├── notebooks/
│   └── eksplorasi_colab_sklearn.ipynb   # eksplorasi awal dan pembanding scikit-learn (Google Colab)
├── data/
│   ├── README.md                    # cara mendapatkan data penuh
│   └── sample/NYC_sample_10000.csv  # sampel 10.000 baris
├── model/                           # model Random Forest terbaik (format Spark MLlib)
├── results/                         # metrik, galat per jarak, dan prediksi untuk dashboard
└── docs/                            # diagram arsitektur dan tangkapan layar dashboard
```

Lokasi data di HDFS:

```
/proyek_akhir/nyc_taxi/
├── raw/NYC.csv                  # data mentah
├── clean/                       # hasil preprocessing (Parquet, 1.447.065 baris, 17 kolom)
├── model/rf_skenario_C/         # model Random Forest skenario C
└── dashboard/                   # prediksi, metrik_model, galat_jarak (CSV)
```

## Sumber data

| | |
|---|---|
| Dataset | NYC Taxi Trip Duration |
| Penyedia | Kaggle, diunggah oleh M Yasser H: https://www.kaggle.com/datasets/yasserh/nyc-taxi-trip-duration |
| Sumber asli | NYC Taxi and Limousine Commission (TLC), melalui kompetisi Kaggle "NYC Taxi Trip Duration": https://www.kaggle.com/c/nyc-taxi-trip-duration/data |
| Lisensi | CC0: Public Domain (sesuai halaman dataset di Kaggle) |
| Ukuran | CSV, 200,59 MB, 1.458.644 baris, 11 kolom, periode 1 Januari – 30 Juni 2016 |
| Target | `trip_duration` (detik) |

Data penuh tidak disertakan di repo karena ukurannya. Cara mengunduhnya ada di [`data/README.md`](data/README.md).

## Kebutuhan (dependensi)

Dikembangkan dan diuji di MacBook Air (Apple Silicon, RAM 16 GB):

- Apache Hadoop 3.x (HDFS mode lokal, alamat `hdfs://localhost:9000`)
- Apache Spark 3.5.9 (Scala 2.12)
- Java OpenJDK 11
- Python 3.9 dengan `numpy` (dibutuhkan Spark MLlib)
- Tableau Public (untuk dashboard)
- Google Colab (untuk notebook pembanding; pandas, scikit-learn, matplotlib)

Pasang numpy untuk Python yang dipakai Spark:

```bash
python3 -m pip install -r requirements.txt
```

Kalau alamat HDFS di komputermu bukan `hdfs://localhost:9000` (cek dengan `hdfs getconf -confKey fs.defaultFS`), ubah variabel `HDFS` di baris atas `02_preprocess_nyc.py` dan `03_model_nyc.py`.

## Langkah menjalankan

Semua perintah dijalankan dari folder utama repo.

**1. Siapkan data.** Unduh `NYC.csv` dari Kaggle dan simpan ke `data/raw/NYC.csv` (lihat `data/README.md`).

**2. Nyalakan HDFS** dan pastikan sudah keluar dari safe mode.

```bash
start-dfs.sh
jps                                # harus ada NameNode, DataNode, SecondaryNameNode
hdfs dfsadmin -safemode get        # tunggu sampai "Safe mode is OFF"
```

**3. Ingest: masukkan data ke HDFS.**

```bash
bash scripts/01_ingest_hdfs.sh
```

Hasil yang diharapkan: `/proyek_akhir/nyc_taxi/raw/NYC.csv` berukuran 200.589.097 byte.

**4. Preprocessing dengan PySpark.**

```bash
spark-submit scripts/02_preprocess_nyc.py
```

Hasil yang diharapkan: 11.579 baris dibuang, 1.447.065 baris tersisa, dan baris terakhir keluaran menampilkan `HASIL AKHIR: SEMUA COCOK`.

**5. Pemodelan dan evaluasi dengan Spark MLlib** (±2 menit di MacBook Air M5).

```bash
spark-submit --driver-memory 6g scripts/03_model_nyc.py
```

**6. Salin hasil dan model dari HDFS.**

```bash
bash scripts/04_export_hasil.sh
```

**7. Dashboard.** Buka `results/prediksi.csv` di Tableau Public (Connect → Text file).

**Notebook pembanding (opsional).** Buka `notebooks/eksplorasi_colab_sklearn.ipynb` di Google Colab, pilih Runtime → Run all, lalu unggah `NYC.csv` saat diminta.

## Hasil

Data uji: 289.138 perjalanan (pembagian acak 80:20, seed 42). Random Forest: 40 pohon, kedalaman maksimum 12, 64 bin, belum di-tuning.

| Skenario | LR RMSE | LR R² | RF RMSE | RF R² | RF MAE |
|---|---|---|---|---|---|
| A: koordinat mentah | 577,5 | 0,222 | 424,7 | 0,579 | 301,3 |
| B: + jarak | 415,5 | 0,597 | 374,4 | 0,673 | 244,9 |
| C: + waktu | 410,5 | 0,607 | **326,5** | **0,751** | 211,7 |

RMSE dan MAE dalam detik.

Temuan utama:

- Fitur jarak paling membantu Linear Regression (RMSE turun 28%). Pada Random Forest, jarak dan fitur waktu sama-sama membantu (turun 12% dan 13%).
- Random Forest skenario C adalah model terbaik: rata-rata meleset sekitar 5 menit dan menjelaskan sekitar 75% variasi durasi.
- Galat absolut membesar seiring jarak (137 detik pada 0,5–1 km, 427 detik di atas 10 km), tetapi secara proporsional perjalanan di bawah 0,5 km paling sulit diprediksi (galat relatif median 72%).

## Tautan

- Dashboard Tableau Public: https://public.tableau.com/app/profile/muhammad.farid.hanief.hidayat/viz/PrediksiDurasiTaksiNYC/Dashboard1
- Notebook Colab: https://colab.research.google.com/drive/1xXBt6nmHO7CIMRssbQQ0GFbbh8_zBedL?usp=sharing
- Video presentasi: [ISI tautan YouTube/Drive]

![Draf dashboard](docs/dashboard_draft.png)

## Catatan dan keterbatasan

- Hasil berasal dari satu pembagian acak (seed 42), dan Random Forest belum di-tuning.
- Notebook Colab memakai sampel 300.000 baris dan pengaturan pohon berbeda (60 pohon, `min_samples_leaf` 5, tanpa batas kedalaman), sehingga angkanya berbeda dari Spark. Di Colab, Random Forest tidak terbantu fitur jarak, sedangkan di Spark terbantu. Dugaan penyebabnya adalah batas kedalaman pohon Spark, tetapi belum diuji.
- Data hanya mencakup Januari–Juni 2016 dan tidak memuat informasi cuaca atau kondisi lalu lintas.
- Peringatan `NativeCodeLoader` saat menjalankan Hadoop di macOS tidak memengaruhi hasil.
