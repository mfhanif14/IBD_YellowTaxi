"""Preprocessing awal NYC Taxi Trip Duration dengan PySpark (Progress 1).

Alur: baca CSV dari HDFS -> cek kualitas data -> bersihkan -> tambah kolom turunan
      -> simpan hasil bersih ke HDFS (Parquet) -> baca ulang untuk verifikasi.

Jalankan dari folder utama repo:  spark-submit scripts/02_preprocess_nyc.py
Prasyarat: HDFS menyala (jps menampilkan NameNode dan DataNode) dan NYC.csv sudah ada di
           hdfs://localhost:9000/proyek_akhir/nyc_taxi/raw/
"""
from pyspark.sql import SparkSession, functions as F
from pyspark.sql.types import (DoubleType, IntegerType, LongType, StringType,
                               StructField, StructType)

HDFS = "hdfs://localhost:9000"
RAW = f"{HDFS}/proyek_akhir/nyc_taxi/raw/NYC.csv"
OUT = f"{HDFS}/proyek_akhir/nyc_taxi/clean"

# Angka acuan dari notebook Colab (pandas). Dipakai untuk mengecek bahwa hasil Spark sama.
ACUAN = {"awal": 1458644, "pendek": 8595, "panjang": 2112, "luar_nyc": 998,
         "penumpang_0": 60, "dibuang": 11579, "bersih": 1447065}

spark = SparkSession.builder.appName("NYCTaxiPreprocessing").getOrCreate()
spark.sparkContext.setLogLevel("WARN")

# 1. Baca data mentah dari HDFS (skema ditulis eksplisit agar tipe data pasti)
skema = StructType([
    StructField("id", StringType()),
    StructField("vendor_id", IntegerType()),
    StructField("pickup_datetime", StringType()),
    StructField("dropoff_datetime", StringType()),
    StructField("passenger_count", IntegerType()),
    StructField("pickup_longitude", DoubleType()),
    StructField("pickup_latitude", DoubleType()),
    StructField("dropoff_longitude", DoubleType()),
    StructField("dropoff_latitude", DoubleType()),
    StructField("store_and_fwd_flag", StringType()),
    StructField("trip_duration", LongType()),
])
df = spark.read.option("header", "true").schema(skema).csv(RAW)
df = (df.withColumn("pickup_datetime", F.to_timestamp("pickup_datetime", "yyyy-MM-dd HH:mm:ss"))
        .withColumn("dropoff_datetime", F.to_timestamp("dropoff_datetime", "yyyy-MM-dd HH:mm:ss")))

# 2. Cek kualitas data
n_awal = df.count()
n_kosong = df.select([F.sum(F.col(c).isNull().cast("int")).alias(c) for c in df.columns]) \
             .first().asDict()
n_id_unik = df.select("id").distinct().count()
periode = df.agg(F.min("pickup_datetime"), F.max("pickup_datetime")).first()
print("\n===== 1. KUALITAS DATA MENTAH =====")
print("Jumlah baris      :", n_awal)
print("Jumlah kolom      :", len(df.columns))
print("Nilai kosong      :", sum(v for v in n_kosong.values() if v), "(per kolom:", n_kosong, ")")
print("id duplikat       :", n_awal - n_id_unik)
print("Periode           :", periode[0], "sampai", periode[1])

# 3. Pembersihan data (aturan sama dengan notebook Colab)
t = F.col("trip_duration")
pendek = t < 60
panjang = t > 3 * 3600
dalam_nyc = (F.col("pickup_latitude").between(40.5, 41.0) &
             F.col("pickup_longitude").between(-74.3, -73.7) &
             F.col("dropoff_latitude").between(40.5, 41.0) &
             F.col("dropoff_longitude").between(-74.3, -73.7))
luar_nyc = ~dalam_nyc
penumpang_0 = F.col("passenger_count") == 0
buang = pendek | panjang | luar_nyc | penumpang_0

hit = df.select(
    F.sum(pendek.cast("int")).alias("pendek"),
    F.sum(panjang.cast("int")).alias("panjang"),
    F.sum(luar_nyc.cast("int")).alias("luar_nyc"),
    F.sum(penumpang_0.cast("int")).alias("penumpang_0"),
    F.sum(buang.cast("int")).alias("dibuang"),
).first().asDict()

df_bersih = df.filter(~buang)
n_bersih = df_bersih.count()
hit["awal"], hit["bersih"] = n_awal, n_bersih

print("\n===== 2. PEMBERSIHAN DATA =====")
print("Durasi < 1 menit      :", hit["pendek"])
print("Durasi > 3 jam        :", hit["panjang"])
print("Koordinat di luar NYC :", hit["luar_nyc"])
print("Penumpang = 0         :", hit["penumpang_0"])
print("Total dibuang (gabungan):", hit["dibuang"])
print("Baris tersisa         :", n_bersih)

# 4. Kolom turunan (transformasi awal untuk tahap pemodelan)
def haversine_km(lat1, lon1, lat2, lon2):
    p1, p2 = F.radians(lat1), F.radians(lat2)
    dphi, dlam = F.radians(lat2 - lat1), F.radians(lon2 - lon1)
    a = F.pow(F.sin(dphi / 2), 2) + F.cos(p1) * F.cos(p2) * F.pow(F.sin(dlam / 2), 2)
    return 2 * 6371.0 * F.asin(F.sqrt(a))

df_final = (df_bersih
    .withColumn("jarak_km", haversine_km(F.col("pickup_latitude"), F.col("pickup_longitude"),
                                         F.col("dropoff_latitude"), F.col("dropoff_longitude")))
    .withColumn("jam", F.hour("pickup_datetime"))
    # hari: 0 = Senin ... 6 = Minggu (sama dengan pandas di notebook)
    .withColumn("hari", (F.dayofweek("pickup_datetime") + 5) % 7)
    .withColumn("akhir_pekan", (F.col("hari") >= 5).cast("int"))
    .withColumn("bulan", F.month("pickup_datetime"))
    .withColumn("flag_simpan", (F.col("store_and_fwd_flag") == "Y").cast("int")))

# 5. Simpan hasil bersih ke HDFS (Parquet)
df_final.write.mode("overwrite").parquet(OUT)

# 6. Verifikasi: baca ulang dari HDFS
cek = spark.read.parquet(OUT)
n_cek = cek.count()
print("\n===== 3. HASIL TERSIMPAN DI HDFS =====")
print("Lokasi            :", OUT)
print("Baris terbaca ulang:", n_cek, "| kolom:", len(cek.columns))
cek.printSchema()
cek.select("id", "pickup_datetime", "trip_duration", "jarak_km", "jam", "hari", "akhir_pekan").show(5, False)

stat = cek.agg(F.mean("trip_duration"), F.max("trip_duration")).first()
median = cek.approxQuantile("trip_duration", [0.5], 0.001)[0]
print("Durasi setelah bersih -> rata-rata: %.1f detik | median (perkiraan): %.0f detik | maks: %d detik"
      % (stat[0], median, stat[1]))

# 7. Cocokkan dengan hasil notebook Colab
print("\n===== 4. PENCOCOKAN DENGAN NOTEBOOK COLAB =====")
semua_cocok = True
for kunci, harapan in ACUAN.items():
    nilai = hit[kunci]
    ok = nilai == harapan
    semua_cocok &= ok
    print("%-12s Spark=%-9s Colab=%-9s %s" % (kunci, nilai, harapan, "COCOK" if ok else "BEDA"))
print("Baris di HDFS == baris bersih:", "COCOK" if n_cek == n_bersih else "BEDA")
print("HASIL AKHIR:", "SEMUA COCOK" if semua_cocok and n_cek == n_bersih else "ADA YANG BEDA, periksa lagi")

spark.stop()
