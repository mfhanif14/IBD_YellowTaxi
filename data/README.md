# Data

## Data penuh (tidak ada di repo)

`NYC.csv` berukuran 200,59 MB (1.458.644 baris, 11 kolom), melebihi batas GitHub 100 MB per file, sehingga tidak disertakan.

Cara mendapatkannya:

1. Buka https://www.kaggle.com/datasets/yasserh/nyc-taxi-trip-duration (perlu akun Kaggle).
2. Klik **Download**, lalu ekstrak sampai mendapat `NYC.csv`.
3. Simpan ke `data/raw/NYC.csv` di repo ini.

Alternatif tanpa akun Kaggle: unduh dari Google Drive, https://drive.google.com/file/d/1bweZbWSW7Ph5iQ1o9P28SVq5EM_inF6o/view (isinya sama dengan file dari Kaggle). Simpan ke `data/raw/NYC.csv`.

Ukuran file yang benar: **200.589.097 byte**. Cek dengan `wc -c data/raw/NYC.csv`.

## Sampel (`sample/NYC_sample_10000.csv`)

10.000 baris acak dari `NYC.csv` (`random_state=42`), kolomnya sama persis dengan data penuh. Dipakai untuk melihat format data atau mencoba skrip dengan cepat.

Kalau sampel ini dipakai sebagai input pipeline, bagian **pencocokan dengan Colab** di akhir `02_preprocess_nyc.py` akan menampilkan `BEDA`. Itu wajar, karena angka acuannya dihitung dari data penuh.
