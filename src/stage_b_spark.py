"""Stage B (Spark): profile the raw trips, clean them, join NOAA weather, write small aggregates
and compact per-trip arrays for the GPU stage.

Outputs in outputs/: profile.json, cleaning_log.csv, daily.csv, hourly.csv, stations.csv,
station_am_month.csv, trips_<yyyymm>.npz
"""
import json, time
import numpy as np, pandas as pd
from pyspark import StorageLevel
from pyspark.sql import functions as F
from common import OUT, NOAA_CSV, WINDOW, MIN_DUR_S, MAX_DUR_S, FORCE, spark_session, parquet_files

if (OUT / "profile.json").exists() and not FORCE:   # final output of this stage
    raise SystemExit("stage B outputs exist; pass --force to rebuild")

spark = spark_session("hw4-p4-stage-b")
t_all = time.perf_counter()
raw = (spark.read.parquet(*parquet_files())
       .withColumn("src_month", F.regexp_extract(F.input_file_name(), r"(\d{6})\.parquet", 1))
       # timestamps are naive NYC wall time (timestamp_ntz); casting to timestamp under the
       # America/New_York session zone gives real instants, so the difference handles DST
       .withColumn("dur_s", (F.unix_micros(F.col("ended_at").cast("timestamp")) -
                             F.unix_micros(F.col("started_at").cast("timestamp"))) / 1e6))
cols = [c for c in raw.columns if c not in ("src_month", "dur_s")]
prof = {"schema": [(f.name, f.dataType.simpleString()) for f in raw.schema.fields if f.name in cols]}

# ---------- profile: one aggregate pass for counts, nulls, cuts and range ----------
c = F.col
in_window = (c("started_at") >= F.lit(WINDOW[0]).cast("timestamp_ntz")) & \
            (c("started_at") < F.lit(WINDOW[1]).cast("timestamp_ntz"))
RAW_PROFILE = OUT / "profile_raw.json"              # checkpoint: a later failure does not redo the profile
if RAW_PROFILE.exists() and not FORCE:
    prof = json.loads(RAW_PROFILE.read_text())
else:
    row = raw.agg(
        F.count("*").alias("n_raw"),
        *[F.sum(c(x).isNull().cast("int")).alias(f"null_{x}") for x in cols],
        F.min("started_at").alias("min_start"), F.max("started_at").alias("max_start"),
        F.min("ended_at").alias("min_end"), F.max("ended_at").alias("max_end"),
        F.sum((c("dur_s") <= 0).cast("int")).alias("dur_le_0s"),
        F.sum((c("dur_s") < MIN_DUR_S).cast("int")).alias("dur_lt_60s"),
        F.sum((c("dur_s") > 3 * 3600).cast("int")).alias("dur_gt_3h"),
        F.sum((c("dur_s") > MAX_DUR_S).cast("int")).alias("dur_gt_24h"),
        F.sum(((c("start_station_id") == c("end_station_id")) & (c("dur_s") < MIN_DUR_S)).cast("int")).alias("same_station_lt_60s"),
        F.sum((~in_window).cast("int")).alias("start_outside_window"),
        F.sum((~c("start_lat").between(40.4, 41.0) | ~c("start_lng").between(-74.3, -73.6)).cast("int")).alias("start_outside_nyc_box"),
        F.countDistinct("ride_id").alias("distinct_ride_id"),
    ).first().asDict()
    prof["n_raw"] = row.pop("n_raw")
    prof["n_columns"] = len(cols)
    prof["nulls"] = {k[5:]: row.pop(k) for k in list(row) if k.startswith("null_")}
    prof["time_range"] = {k: str(row.pop(k)) for k in ["min_start", "max_start", "min_end", "max_end"]}
    prof["duplicate_ride_id_rows"] = prof["n_raw"] - row.pop("distinct_ride_id")
    prof["checks"] = row
    q = [0.001, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 0.999]
    prof["duration_quantiles_s"] = dict(zip([f"p{x*100:g}" for x in q], raw.approxQuantile("dur_s", q, 0.0005)))
    prof["rows_per_file_month"] = {r[0]: r[1] for r in raw.groupBy("src_month").count().orderBy("src_month").collect()}
    prof["rideable_type_counts"] = {r[0]: r[1] for r in raw.groupBy("rideable_type").count().collect()}
    prof["member_casual_counts"] = {str(r[0]): r[1] for r in raw.groupBy("member_casual").count().collect()}
    prof["before_sample"] = [r.asDict() for r in raw.select(*cols).orderBy("ride_id").limit(3).collect()]
    prof["t_profile_s"] = time.perf_counter() - t_all
    RAW_PROFILE.write_text(json.dumps(prof, indent=1, default=str))

# ---------- clean: each rule logged with the rows it removes ----------
t1 = time.perf_counter()
rules = [("C2 keep started_at in 2025-10-01..2026-09-30", in_window),
         (f"C3 drop duration < {MIN_DUR_S} s", c("dur_s") >= MIN_DUR_S),
         (f"C4 drop duration > {MAX_DUR_S // 3600} h", c("dur_s") <= MAX_DUR_S),
         ("C5 keep member_casual in {member, casual}", c("member_casual").isin("member", "casual"))]
# C1: the wide dedup shuffle runs only when the profile found duplicate ride ids
base = raw.dropDuplicates(["ride_id"]) if prof["duplicate_ride_id_rows"] else raw
n_base = prof["n_raw"] - prof["duplicate_ride_id_rows"]
# rows surviving each rule, applied in order, from one pass with cumulative flags
keep, sums = F.lit(True), []
for i, (_, cond) in enumerate(rules):
    keep = keep & cond
    sums.append(F.sum(keep.cast("int")).alias(f"r{i}"))
survive = base.agg(*sums).first()
counts = [prof["n_raw"], n_base] + [survive[f"r{i}"] for i in range(len(rules))]
names = ["C1 drop duplicate ride_id"] + [r[0] for r in rules]
pd.DataFrame({"rule": names, "rows_before": counts[:-1], "rows_after": counts[1:],
              "removed": np.subtract(counts[:-1], counts[1:])}).to_csv(OUT / "cleaning_log.csv", index=False)
clean = (base.filter(keep)
           .withColumn("date", F.to_date("started_at"))
           .withColumn("hour", F.hour("started_at"))
           .withColumn("how", ((F.dayofweek("started_at") + 5) % 7) * 24 + F.hour("started_at"))      # Mon 0h = 0
           .withColumn("end_how", ((F.dayofweek("ended_at") + 5) % 7) * 24 + F.hour("ended_at"))
           .select("ride_id", "src_month", "date", "hour", "how", "end_how", "dur_s", "rideable_type", "member_casual",
                   "start_station_id", "start_station_name", "end_station_id", "end_station_name")
           .persist(StorageLevel.MEMORY_AND_DISK))
prof["n_clean"] = clean.count()
assert counts[-1] == prof["n_clean"]
prof["clean_missing_start_station"] = clean.filter(c("start_station_id").isNull()).count()
prof["clean_missing_end_station"] = clean.filter(c("end_station_id").isNull()).count()
# the same trip as before_sample[0], after cleaning
prof["after_sample"] = [r.asDict() for r in clean.filter(c("ride_id") == prof["before_sample"][0]["ride_id"]).collect()]
prof["t_clean_s"] = time.perf_counter() - t1

# ---------- second source: NOAA daily weather, joined on date ----------
wx = (spark.read.csv([str(NOAA_CSV)], header=True, inferSchema=True)
      .select(F.to_date("DATE").alias("date"), "PRCP", "SNOW", "SNWD", "TMAX", "TMIN", "AWND"))  # Spark names are case-insensitive
prof["noaa_rows"] = wx.count()
prof["noaa_nulls"] = wx.select([F.sum(c(x).isNull().cast("int")).alias(x) for x in wx.columns]).first().asDict()
daily = (clean.groupBy("date").agg(
            F.count("*").alias("trips"),
            F.sum((c("member_casual") == "member").cast("int")).alias("member"),
            F.sum((c("member_casual") == "casual").cast("int")).alias("casual"),
            F.sum((c("rideable_type") == "electric_bike").cast("int")).alias("electric_bike"),
            F.sum((c("rideable_type") == "classic_bike").cast("int")).alias("classic_bike"),
            F.expr("percentile_approx(dur_s, 0.5)").alias("median_dur_s"))
         .join(wx, "date", "left").orderBy("date"))
daily.toPandas().to_csv(OUT / "daily.csv", index=False)
(clean.groupBy("date", "hour", "member_casual").count().orderBy("date", "hour")
 .toPandas().to_csv(OUT / "hourly.csv", index=False))

# ---------- station index, per-month weekday AM flows (Q2 stability) ----------
st = (clean.select(c("start_station_id").alias("id"), c("start_station_name").alias("name"))
      .union(clean.select("end_station_id", "end_station_name")).filter(c("id").isNotNull())
      .groupBy("id").agg(F.first("name").alias("name"), F.count("*").alias("events")).orderBy("id").toPandas())
st["idx"] = np.arange(len(st), dtype=np.int32)
st.to_csv(OUT / "stations.csv", index=False)
idx = spark.createDataFrame(st[["id", "idx"]])
docked = clean.filter(c("start_station_id").isNotNull() & c("end_station_id").isNotNull())
weekday_am = lambda how: (how < 5 * 24) & ((how % 24) >= 7) & ((how % 24) <= 9)
(docked.filter(weekday_am(c("how"))).groupBy("src_month", c("start_station_id").alias("id")).agg(F.count("*").alias("dep"))
 .join(docked.filter(weekday_am(c("end_how"))).groupBy("src_month", c("end_station_id").alias("id")).agg(F.count("*").alias("arr")),
       ["src_month", "id"], "full").fillna(0)
 .toPandas().to_csv(OUT / "station_am_month.csv", index=False))

# ---------- compact int32 arrays for the GPU stage, one file per month ----------
compact = (docked.join(idx.withColumnRenamed("id", "start_station_id").withColumnRenamed("idx", "s"), "start_station_id")
                 .join(idx.withColumnRenamed("id", "end_station_id").withColumnRenamed("idx", "e"), "end_station_id")
                 .select("src_month", "s", "e", "how", "end_how"))
prof["n_docked_trips"] = 0
for m in prof["rows_per_file_month"]:
    pdf = compact.filter(c("src_month") == m).drop("src_month").toPandas()
    np.savez(OUT / f"trips_{m}.npz", **{k: pdf[k].to_numpy(np.int32) for k in ["s", "e", "how", "end_how"]})
    prof["n_docked_trips"] += len(pdf)
prof["n_stations"] = len(st)
prof["t_stage_b_s"] = time.perf_counter() - t_all
(OUT / "profile.json").write_text(json.dumps(prof, indent=1, default=str))
print(json.dumps({k: v for k, v in prof.items() if not k.endswith("sample") and k != "schema"}, indent=1, default=str))
spark.stop()
