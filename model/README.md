# Model

Folder ini berisi **model akhir**: Random Forest skenario C (koordinat + jarak + fitur waktu) yang dilatih dengan **target log**, dalam format Spark MLlib, yaitu folder `rf_skenario_C_log/`.

Model dibuat oleh `scripts/03_model_nyc.py` dan disimpan ke HDFS (`/proyek_akhir/nyc_taxi/model/rf_skenario_C_log`), lalu disalin ke sini oleh `scripts/04_export_hasil.sh`.

Model ini dipilih karena mengurangi batas bawah prediksi pada perjalanan pendek dan unggul di MAE dan RMSLE (lihat bagian Hasil di README utama).

Cara memuat model:

```python
from pyspark.ml.regression import RandomForestRegressionModel
from pyspark.sql import functions as F

model = RandomForestRegressionModel.load("model/rf_skenario_C_log")
# model memprediksi log(1 + durasi); kembalikan ke detik dengan expm1
pred = model.transform(data_dengan_kolom_features).withColumn("prediksi_detik", F.expm1("prediction"))
```

Urutan fitur yang diharapkan model (dirangkai dengan `VectorAssembler` ke kolom `features`):
`vendor_id, passenger_count, pickup_longitude, pickup_latitude, dropoff_longitude, dropoff_latitude, flag_simpan, jarak_km, jam, hari, akhir_pekan, bulan`.
