# Model

Folder ini berisi model Random Forest terbaik (skenario C: koordinat + jarak + fitur waktu) dalam format Spark MLlib, yaitu folder `rf_skenario_C/`.

Model dibuat oleh `scripts/03_model_nyc.py` dan disimpan ke HDFS (`/proyek_akhir/nyc_taxi/model/rf_skenario_C`), lalu disalin ke sini oleh `scripts/04_export_hasil.sh`.

Cara memuat model:

```python
from pyspark.ml.regression import RandomForestRegressionModel
model = RandomForestRegressionModel.load("model/rf_skenario_C")
```

Urutan fitur yang diharapkan model (dirangkai dengan `VectorAssembler` ke kolom `features`):
`vendor_id, passenger_count, pickup_longitude, pickup_latitude, dropoff_longitude, dropoff_latitude, flag_simpan, jarak_km, jam, hari, akhir_pekan, bulan`.
