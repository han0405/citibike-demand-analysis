"""Shared paths, Spark session and constants for the Part 4 pipeline.

Stages (each skips work whose output already exists; pass --force to redo):
  stage_a_ingest.py    CSV -> typed Parquet, one file per month, no rows dropped
  stage_b_spark.py     Spark: profile, clean, weather join, aggregates, compact GPU arrays
  stage_c_gpu.py       station x hour-of-week flow: Spark vs NumPy vs @cuda.jit
  stage_d_model.py     EDA figures, OLS weather model with held-out weeks, station findings
  stage_e_llm.py       LLM summary + 3 questions over the results, with a number check
"""
import os, sys, pathlib

HERE = pathlib.Path(__file__).parent
DATA = HERE.parent / "data"
CSV_DIR = DATA / "citibike_csv"
PARQUET_DIR = DATA / "citibike_parquet"
NOAA_CSV = DATA / "noaa" / "central_park_daily.csv"
OUT = HERE.parent / "outputs"
FIG = OUT / "figs"
for d in (PARQUET_DIR, OUT, FIG):
    d.mkdir(parents=True, exist_ok=True)

WINDOW = ("2025-10-01", "2026-10-01")            # [start, end) on started_at, America/New_York
MIN_DUR_S = 60                                   # Citi Bike's own published cut for false starts
MAX_DUR_S = 24 * 3600                            # longer trips = lost / unreturned bikes
FORCE = "--force" in sys.argv


def spark_session(name):
    os.environ["PYSPARK_PYTHON"] = sys.executable
    # Spark 3.5's bundled Arrow cannot allocate off-heap buffers on Java 21, which breaks
    # toPandas(); point JAVA_HOME at Java 8 or 17 before running
    from pyspark.sql import SparkSession
    spark = (SparkSession.builder.master("local[*]").appName(name)
             .config("spark.driver.memory", "8g")
             .config("spark.sql.shuffle.partitions", "64")
             .config("spark.ui.showConsoleProgress", "false")
             .config("spark.sql.execution.arrow.pyspark.enabled", "true")
             .config("spark.sql.session.timeZone", "America/New_York")
             .config("spark.local.dir", str(HERE.parent / "spark_tmp"))
             .getOrCreate())
    spark.sparkContext.setLogLevel("ERROR")
    return spark


def parquet_files():
    """Explicit file list: Spark's own glob on Windows needs winutils."""
    return sorted(str(p) for p in PARQUET_DIR.glob("*.parquet"))
