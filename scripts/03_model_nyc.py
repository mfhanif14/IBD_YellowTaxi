"""Progress 2: model awal dengan Spark MLlib (Linear Regression dan Random Forest).

Membaca data bersih (Parquet) dari HDFS, melatih dua model pada tiga skenario fitur (A, B, C),
ditambah Random Forest skenario C dengan target log, mengevaluasi (RMSE, R2, MAE, RMSLE),
menganalisis kesalahan menurut jarak dan batas bawah prediksi, lalu menyimpan model akhir
(Random Forest skenario C dengan target log) dan data untuk dashboard ke HDFS.

Jalankan dari folder utama repo:  spark-submit --driver-memory 6g scripts/03_model_nyc.py
Prasyarat: HDFS menyala dan hasil preprocess_nyc.py ada di
           hdfs://localhost:9000/proyek_akhir/nyc_taxi/clean
Bila terlalu lambat, kecilkan FRAKSI (mis. 0.3) agar hanya sebagian data yang dipakai.
"""
import json
import os
import time

from pyspark.ml.evaluation import RegressionEvaluator
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.regression import LinearRegression, RandomForestRegressor
from pyspark.sql import SparkSession, functions as F

HDFS = "hdfs://localhost:9000"
CLEAN = f"{HDFS}/proyek_akhir/nyc_taxi/clean"
OUT_DASH = f"{HDFS}/proyek_akhir/nyc_taxi/dashboard"
OUT_MODEL = f"{HDFS}/proyek_akhir/nyc_taxi/model/rf_skenario_C_log"   # model akhir
FRAKSI = 1.0   # 1.0 = seluruh data bersih
SEED = 42
NUM_TREES, MAX_DEPTH, MAX_BINS = 40, 12, 64

spark = SparkSession.builder.appName("NYCTaxiModelling").getOrCreate()
spark.sparkContext.setLogLevel("ERROR")
t0 = time.time()

# 1. Baca data bersih dari HDFS
df = spark.read.parquet(CLEAN).withColumn("label", F.col("trip_duration").cast("double"))
if FRAKSI < 1.0:
    df = df.sample(fraction=FRAKSI, seed=SEED)
train, test = df.randomSplit([0.8, 0.2], seed=SEED)
train, test = train.cache(), test.cache()
n_train, n_test = train.count(), test.count()
print("\n===== 1. DATA UNTUK PEMODELAN =====")
print("Sumber       :", CLEAN)
print("Data latih   :", n_train)
print("Data uji     :", n_test)
print("Pembagian    : 80:20 acak (seed %d), fraksi data = %.2f" % (SEED, FRAKSI))

# 2. Skenario fitur (sama dengan eksplorasi di Colab)
A = ["vendor_id", "passenger_count", "pickup_longitude", "pickup_latitude",
     "dropoff_longitude", "dropoff_latitude", "flag_simpan"]
B = A + ["jarak_km"]
C = B + ["jam", "hari", "akhir_pekan", "bulan"]
SKENARIO = {"A": A, "B": B, "C": C}
NAMA = {"A": "A: koordinat mentah", "B": "B: + jarak", "C": "C: + waktu",
        "Clog": "C: + waktu, target log"}

ev = {m: RegressionEvaluator(labelCol="label", predictionCol="prediction", metricName=m)
      for m in ("rmse", "r2", "mae")}

def skor(pred_df):
    out = {m: float(e.evaluate(pred_df)) for m, e in ev.items()}
    # RMSLE: metrik resmi kompetisi Kaggle asal dataset; prediksi negatif dipotong ke 0
    selisih_log = F.log1p(F.greatest(F.col("prediction"), F.lit(0.0))) - F.log1p(F.col("label"))
    out["rmsle"] = float(pred_df.select(F.sqrt(F.avg(F.pow(selisih_log, 2)))).first()[0])
    return out

def cetak(nama, model, s, detik):
    print("%-24s %-17s RMSE=%7.1f  R2=%.3f  MAE=%7.1f  RMSLE=%.4f  (%.0f dtk)"
          % (nama, model, s["rmse"], s["r2"], s["mae"], s["rmsle"], detik), flush=True)

# 3. Latih dan evaluasi
hasil = []        # (skenario, model, rmse, r2, mae, rmsle)
rf_model, rf_pred = {}, {}
print("\n===== 2. PELATIHAN DAN EVALUASI (data uji) =====")
for kode, fitur in SKENARIO.items():
    asm = VectorAssembler(inputCols=fitur, outputCol="features", handleInvalid="skip")
    tr_v, te_v = asm.transform(train), asm.transform(test)

    ts = time.time()
    lr = LinearRegression(featuresCol="features", labelCol="label").fit(tr_v)
    s = skor(lr.transform(te_v))
    hasil.append((NAMA[kode], "Linear Regression", s["rmse"], s["r2"], s["mae"], s["rmsle"]))
    cetak(NAMA[kode], "Linear Regression", s, time.time() - ts)

    ts = time.time()
    rf = RandomForestRegressor(featuresCol="features", labelCol="label", numTrees=NUM_TREES,
                               maxDepth=MAX_DEPTH, maxBins=MAX_BINS, seed=SEED).fit(tr_v)
    pr = rf.transform(te_v).cache()
    s = skor(pr)
    hasil.append((NAMA[kode], "Random Forest", s["rmse"], s["r2"], s["mae"], s["rmsle"]))
    cetak(NAMA[kode], "Random Forest", s, time.time() - ts)
    rf_model[kode], rf_pred[kode] = rf, pr

# Random Forest skenario C dengan target log: dilatih pada log(1 + durasi), lalu prediksinya
# dikembalikan ke detik. Tujuannya menguji apakah batas bawah prediksi untuk perjalanan pendek turun.
asm = VectorAssembler(inputCols=C, outputCol="features", handleInvalid="skip")
tr_v, te_v = asm.transform(train), asm.transform(test)
ts = time.time()
rf_log = RandomForestRegressor(featuresCol="features", labelCol="label_log", numTrees=NUM_TREES,
                               maxDepth=MAX_DEPTH, maxBins=MAX_BINS, seed=SEED) \
    .fit(tr_v.withColumn("label_log", F.log1p(F.col("label"))))
pr = rf_log.transform(te_v).withColumn("prediction", F.expm1(F.col("prediction"))).cache()
s = skor(pr)
hasil.append((NAMA["Clog"], "Random Forest", s["rmse"], s["r2"], s["mae"], s["rmsle"]))
cetak(NAMA["Clog"], "Random Forest", s, time.time() - ts)
rf_pred["Clog"] = pr

imp = dict(zip(C, rf_model["C"].featureImportances.toArray()))
imp_log = dict(zip(C, rf_log.featureImportances.toArray()))
for judul, d in (("skenario C", imp), ("skenario C, target log (model akhir)", imp_log)):
    print("\nKepentingan fitur Random Forest %s (5 teratas):" % judul)
    for k, v in sorted(d.items(), key=lambda kv: -kv[1])[:5]:
        print("  %-18s %.1f%%" % (k, v * 100))

# 4. Analisis kesalahan menurut jarak (Random Forest, semua skenario)
LAB = ["<0,5 km", "0,5-1 km", "1-2 km", "2-5 km", "5-10 km", ">10 km"]
def kelas(col):
    return (F.when(col < 0.5, "<0,5 km").when(col < 1, "0,5-1 km").when(col < 2, "1-2 km")
             .when(col < 5, "2-5 km").when(col < 10, "5-10 km").otherwise(">10 km"))

galat_rows = []
print("\n===== 3. KESALAHAN MENURUT JARAK (Random Forest) =====")
for kode in ("A", "B", "C", "Clog"):
    e = (rf_pred[kode].withColumn("ae", F.abs(F.col("prediction") - F.col("label")))
         .withColumn("ape", F.col("ae") / F.col("label"))
         .withColumn("kelas_jarak", kelas(F.col("jarak_km"))))
    g = e.groupBy("kelas_jarak").agg(F.count("*").alias("n"), F.avg("ae").alias("mae"),
                                     F.percentile_approx("ape", 0.5).alias("ape_median")).collect()
    g = {r["kelas_jarak"]: r for r in g}
    print("Skenario", NAMA[kode])
    for lab in LAB:
        r = g[lab]
        galat_rows.append((NAMA[kode], lab, int(r["n"]), float(r["mae"]), float(r["ape_median"])))
        print("  %-9s n=%-7d MAE=%6.1f detik  galat relatif median=%.1f%%"
              % (lab, r["n"], r["mae"], r["ape_median"] * 100))

# 5. Batas bawah prediksi: apakah model pernah menebak durasi sependek aslinya?
print("\n===== 4. BATAS BAWAH PREDIKSI (Random Forest) =====")
akt = test.select(F.min("label").alias("min"), F.percentile_approx("label", 0.01).alias("p1")).first()
print("Durasi aktual data uji        : min=%.0f  p1=%.0f detik" % (akt["min"], akt["p1"]))
lantai = {}
for kode in ("C", "Clog"):
    pr = rf_pred[kode]
    q = pr.select(F.min("prediction").alias("min"),
                  F.percentile_approx("prediction", 0.01).alias("p1")).first()
    pendek = (pr.filter(F.col("jarak_km") < 0.5)
              .agg(F.percentile_approx("label", 0.5).alias("med_aktual"),
                   F.percentile_approx("prediction", 0.5).alias("med_pred"),
                   F.avg((F.col("prediction") > F.col("label")).cast("double")).alias("pct_lebih"))
              .first())
    lantai[NAMA[kode]] = {"pred_min": float(q["min"]), "pred_p1": float(q["p1"]),
                          "pendek_median_aktual": float(pendek["med_aktual"]),
                          "pendek_median_prediksi": float(pendek["med_pred"]),
                          "pendek_pct_dilebihkan": float(pendek["pct_lebih"])}
    print("%-24s prediksi min=%.0f p1=%.0f | <0,5 km: median aktual=%.0f, median prediksi=%.0f, "
          "%.1f%% diprediksi terlalu lama"
          % (NAMA[kode], q["min"], q["p1"], pendek["med_aktual"], pendek["med_pred"],
             pendek["pct_lebih"] * 100))

# 6. Simpan model akhir (Random Forest skenario C, target log) dan data untuk dashboard ke HDFS
rf_log.write().overwrite().save(OUT_MODEL)
dash = (rf_pred["Clog"].withColumn("aktual", F.col("label")).withColumn("prediksi", F.col("prediction"))
        .withColumn("galat_abs", F.abs(F.col("prediction") - F.col("label")))
        .withColumn("kelas_jarak", kelas(F.col("jarak_km")))
        .select("id", "pickup_datetime", "jam", "hari", "akhir_pekan", "jarak_km", "kelas_jarak",
                "aktual", "prediksi", "galat_abs"))
dash.coalesce(1).write.mode("overwrite").option("header", "true").csv(f"{OUT_DASH}/prediksi")
spark.createDataFrame(hasil, "skenario string, model string, rmse double, r2 double, mae double, rmsle double") \
     .coalesce(1).write.mode("overwrite").option("header", "true").csv(f"{OUT_DASH}/metrik_model")
spark.createDataFrame(galat_rows, "skenario string, kelas_jarak string, n int, mae double, ape_median double") \
     .coalesce(1).write.mode("overwrite").option("header", "true").csv(f"{OUT_DASH}/galat_jarak")

os.makedirs("results", exist_ok=True)
with open("results/hasil_progress2.json", "w") as f:
    json.dump({"n_train": n_train, "n_test": n_test, "fraksi": FRAKSI, "hasil": hasil,
               "galat_jarak": galat_rows, "batas_bawah": lantai,
               "importance_C": {k: float(v) for k, v in imp.items()},
               "importance_C_log": {k: float(v) for k, v in imp_log.items()}}, f, indent=1)

print("\n===== 5. TERSIMPAN =====")
print("Model akhir (RF C, target log) :", OUT_MODEL)
print("Data dashboard (HDFS)          :", OUT_DASH, "-> prediksi (model akhir), metrik_model, galat_jarak")
print("Ringkasan lokal                : results/hasil_progress2.json")
print("Total waktu: %.0f detik" % (time.time() - t0))
print("Catatan: angka MLlib bisa berbeda dari scikit-learn di Colab karena implementasi dan "
      "pengaturan pohon berbeda (di sini %d pohon, kedalaman %d)." % (NUM_TREES, MAX_DEPTH))
spark.stop()
