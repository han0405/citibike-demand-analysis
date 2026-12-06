"""Stage A: convert each month's CSV parts to one typed Parquet file. No rows are dropped.

Timestamps stay naive local time (the files carry no zone; Citi Bike publishes NYC local time).
Strings repeated across rows (station ids/names, types) are dictionary-encoded.
"""
import json, time
import pyarrow as pa, pyarrow.csv as pv, pyarrow.parquet as pq
from common import CSV_DIR, PARQUET_DIR, OUT, FORCE

TYPES = {"ride_id": pa.string(), "rideable_type": pa.dictionary(pa.int32(), pa.string()),
         "started_at": pa.timestamp("ms"), "ended_at": pa.timestamp("ms"),
         "start_station_name": pa.dictionary(pa.int32(), pa.string()), "start_station_id": pa.string(),
         "end_station_name": pa.dictionary(pa.int32(), pa.string()), "end_station_id": pa.string(),
         "start_lat": pa.float64(), "start_lng": pa.float64(), "end_lat": pa.float64(), "end_lng": pa.float64(),
         "member_casual": pa.dictionary(pa.int32(), pa.string())}

log = {}
for month_dir in sorted(p for p in CSV_DIR.iterdir() if p.is_dir()):
    out = PARQUET_DIR / f"{month_dir.name}.parquet"
    if out.exists() and not FORCE:
        continue
    t0 = time.perf_counter()
    parts = []
    for f in sorted(month_dir.glob("*.csv")):
        parts.append(pv.read_csv(f, convert_options=pv.ConvertOptions(
            column_types=TYPES, strings_can_be_null=True)))      # default ISO-8601 parser reads ".335" fractions
    tbl = pa.concat_tables(parts, promote_options="permissive")
    pq.write_table(tbl, out, compression="zstd")
    log[month_dir.name] = dict(csv_files=len(parts), rows=tbl.num_rows, seconds=round(time.perf_counter() - t0, 1))
    print(month_dir.name, log[month_dir.name], flush=True)

if log:
    prev = json.loads((OUT / "ingest_log.json").read_text()) if (OUT / "ingest_log.json").exists() else {}
    (OUT / "ingest_log.json").write_text(json.dumps({**prev, **log}, indent=1))
