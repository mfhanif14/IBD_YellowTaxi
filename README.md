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
├── model/                           # model akhir: Random Forest skenario C, target log (format Spark MLlib)
├── results/                         # metrik, galat per jarak, dan prediksi untuk dashboard
└── docs/                            # diagram arsitektur dan tangkapan layar dashboard
```

Lokasi data di HDFS:

```
/proyek_akhir/nyc_taxi/
├── raw/NYC.csv                  # data mentah
├── clean/                       # hasil preprocessing (Parquet, 1.447.065 baris, 17 kolom)
├── model/rf_skenario_C_log/     # model akhir: Random Forest skenario C, target log
└── dashboard/                   # prediksi model akhir, metrik_model, galat_jarak (CSV)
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

**5. Pemodelan dan evaluasi dengan Spark MLlib** (±4 menit di MacBook Air M5).

```bash
spark-submit --driver-memory 6g scripts/03_model_nyc.py
```

Kalau muncul `No module named 'numpy'` atau `incompatible architecture (have 'arm64', need 'x86_64')`, Spark memakai Python yang tidak punya numpy atau berjalan dalam mode Intel. Di Mac Apple Silicon, buat pembungkus yang memaksa Python 3.9 bawaan berjalan dalam mode arm64, lalu tunjuk Spark ke sana:

```bash
mkdir -p ~/bin
printf '#!/bin/bash\nexec /usr/bin/arch -arm64 /usr/bin/python3 "$@"\n' > ~/bin/python3-arm
chmod +x ~/bin/python3-arm
PYSPARK_PYTHON=$HOME/bin/python3-arm spark-submit --driver-memory 6g scripts/03_model_nyc.py
```

**6. Salin hasil dan model dari HDFS.**

```bash
bash scripts/04_export_hasil.sh
```

**7. Dashboard.** Buka `results/prediksi.csv` di Tableau Public (Connect → Text file). Grafik perbandingan skenario memakai data `results/galat_jarak.csv` (MAE Random Forest skenario A, B, dan C menurut kelompok jarak), yang ditambahkan sebagai sumber data kedua.

**Isi dashboard.** Dashboard dibuka dengan pertanyaan "Seberapa tepat model menebak durasi Yellow Taxi NYC, dan kapan paling meleset?". Pertanyaan itu dijawab oleh empat grafik dalam satu baris, dan judul tiap grafik berisi kesimpulannya. Semua satuan dalam detik, sama dengan tabel hasil di bawah.

| Grafik | Menjawab | Temuan |
|---|---|---|
| Batang: galat rata-rata menurut jarak | Pada jarak berapa model paling meleset? | Makin jauh perjalanan, makin besar galatnya (118,3 detik pada 0,5–1 km sampai 433,8 detik pada >10 km), kecuali di bawah 0,5 km (218,7 detik). |
| Garis: perbandingan skenario A, B, C | Fitur apa yang memperbaiki prediksi? | Jarak memperbaiki perjalanan pendek (0,5–1 km: 306,9 ke 134,2 detik), waktu memperbaiki perjalanan jauh (>10 km: 599,4 ke 426,6 detik). |
| Garis: rata-rata menurut jam | Apakah pola harian tertangkap? | Pola tertangkap, tetapi prediksi lebih rendah daripada durasi asli, terutama pukul 08.00–19.00. |
| Sebar: durasi asli vs prediksi | Seberapa dekat prediksi dengan aktual? | Perjalanan yang sangat lama cenderung diprediksi terlalu cepat (prediksi hampir tidak pernah di atas 4.000 detik, durasi asli sampai 10.000 detik). |

Grafik batang, per jam, dan sebar menampilkan model akhir (Random Forest skenario C, target log). Grafik perbandingan skenario memakai Random Forest skenario A, B, dan C tanpa target log. Di bawah grafik ada kotak kesimpulan berisi empat poin.

**Notebook pembanding (opsional).** Buka `notebooks/eksplorasi_colab_sklearn.ipynb` di Google Colab, pilih Runtime → Run all, lalu unggah `NYC.csv` saat diminta.

## Hasil

Data uji: 289.138 perjalanan (pembagian acak 80:20, seed 42). Random Forest: 40 pohon, kedalaman maksimum 12, 64 bin, belum di-tuning.

| Skenario | LR RMSE | LR R² | RF RMSE | RF R² | RF MAE | RF RMSLE |
|---|---|---|---|---|---|---|
| A: koordinat mentah | 577,5 | 0,222 | 424,7 | 0,579 | 301,3 | 0,5656 |
| B: + jarak | 415,5 | 0,597 | 374,4 | 0,673 | 244,9 | 0,4218 |
| C: + waktu | 410,5 | 0,607 | **326,5** | **0,751** | 211,7 | 0,3936 |
| C: + waktu, target log | – | – | 336,1 | 0,736 | **206,9** | **0,3694** |

RMSE dan MAE dalam detik. RMSLE adalah metrik resmi kompetisi Kaggle asal dataset ini. Skenario target log hanya diuji pada Random Forest.

**Model akhir: Random Forest skenario C dengan target log.** Model ini dipilih karena unggul di MAE dan RMSLE dan paling mengurangi galat pada perjalanan pendek, yang menjadi fokus analisis proyek ini. Konsekuensinya, RMSE dan R²-nya sedikit lebih buruk daripada Random Forest skenario C biasa. Dashboard menampilkan prediksi model akhir ini.

Temuan utama:

- **Jarak memperbaiki perjalanan pendek, waktu memperbaiki perjalanan jauh.** Dari skenario A ke B, MAE Random Forest pada jarak 0,5–1 km turun dari 306,9 ke 134,2 detik, sedangkan di atas 10 km hampir tidak berubah (601,7 ke 599,4). Dari B ke C sebaliknya: MAE di atas 10 km turun dari 599,4 ke 426,6 detik, sedangkan perjalanan pendek hampir tidak berubah.
- **Random Forest skenario C terbaik menurut RMSE dan R²** (326,5 detik; 0,751): rata-rata meleset sekitar 5 menit dan menjelaskan sekitar 75% variasi durasi.
- **Model punya batas bawah prediksi.** Random Forest skenario C tidak pernah menebak di bawah 223 detik, padahal durasi asli bisa 60 detik. Akibatnya 75,6% perjalanan di bawah 0,5 km diprediksi terlalu lama (median prediksi 384 detik, median asli 213 detik), dan kelompok ini punya galat relatif terbesar (72,0%). Perjalanan dengan jarak jemput–tujuan di bawah 10 meter hanya menyumbang 18% galat kelompok ini.
- **Target log mengurangi batas bawah itu.** Dengan target log, prediksi terkecil turun ke 143 detik, perjalanan <0,5 km yang diprediksi terlalu lama turun ke 59,1%, dan galat relatifnya turun dari 72,0% ke 50,6%. MAE dan RMSLE keseluruhan membaik, tetapi RMSE sedikit memburuk (326,5 ke 336,1) dan MAE di atas 10 km naik sedikit (426,6 ke 433,8).

## Tautan

- Dashboard Tableau Public: https://public.tableau.com/app/profile/muhammad.farid.hanief.hidayat/viz/PrediksiDurasiTaksiNYC/Dashboard1
- Notebook Colab: https://colab.research.google.com/drive/1xXBt6nmHO7CIMRssbQQ0GFbbh8_zBedL?usp=sharing
- Video presentasi: [ISI tautan YouTube/Drive]

![Dashboard Tableau Public](docs/dashboard.png)

## Catatan dan keterbatasan

- Hasil berasal dari satu pembagian acak (seed 42), dan Random Forest belum di-tuning.
- Notebook Colab memakai sampel 300.000 baris dan pengaturan pohon berbeda (60 pohon, `min_samples_leaf` 5, tanpa batas kedalaman), sehingga angkanya berbeda dari Spark. Di Colab, Random Forest tidak terbantu fitur jarak, sedangkan di Spark terbantu. Dugaan penyebabnya adalah batas kedalaman pohon Spark, tetapi belum diuji.
- Data hanya mencakup Januari–Juni 2016 dan tidak memuat informasi cuaca atau kondisi lalu lintas.
- Peringatan `NativeCodeLoader` saat menjalankan Hadoop di macOS tidak memengaruhi hasil.
