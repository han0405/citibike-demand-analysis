# NYC Bike-Share Demand Analysis

How weather changes Citi Bike demand, and which stations run short of bikes every weekday morning. The data is one year of trips (45.4M, October 2025 to September 2026) joined with NOAA daily weather for Central Park.
Built for EECS E6893 Big Data Analytics at Columbia University, Fall 2026.

## Results

- **Cleaning.** PySpark profiled all 45,384,105 raw trips and applied 5 rules. These were duplicate ride IDs, trips that started outside the window, trips under 60 seconds, trips over 24 hours, and unknown rider types. 45,372,217 trips remained. Each rule's row count is in `outputs/cleaning_log.csv`.
- **Weather effect.** A log-trip regression by rider type shows that heavy rain (over 15 mm) cuts daily trips by 47% for members (95% CI 38% to 55%) and by 58% for casual riders (95% CI 48% to 66%).
- **Forecast.** Every fourth week was held out. On held-out May to October days, adding weather to the calendar-only model lowered member MAPE from 18.6% to 10.3% and casual MAPE from 35.4% to 15.7%. Winter error stays high (member MAPE 51.8%).
- **Morning shortages.** The ranking of stations by weekday 7:00 to 10:00 net outflow stays stable from month to month. The Spearman correlation between consecutive months is 0.90 to 0.95, and a median of 39 of the top 50 stations repeat. 200 stations lose more than 10 bikes each weekday morning.
- **GPU.** Counting departures and arrivals for 2,630 stations × 168 hours of the week over 45.2M docked trips took 587 ms with NumPy and 129 ms with a Numba CUDA kernel, data transfer included. That is 4.5× faster, and the kernel alone takes 4 ms. All four methods return identical counts.
- **LLM summary.** Gemini and a local Qwen2.5-1.5B wrote a summary from a fact sheet of these results. A script checks every number they wrote against the fact sheet.

![Rain effect by hour](outputs/figs/fig2_hourly_rain.png)
![Held-out forecast](outputs/figs/fig4_holdout.png)

## Pipeline

Each stage skips work whose output already exists. Pass `--force` to rebuild.

| Stage | File | What it does |
|---|---|---|
| A | `src/stage_a_ingest.py` | Converts each month's CSV parts into one typed Parquet file with PyArrow. No rows are dropped. |
| B | `src/stage_b_spark.py` | Spark: profiles the raw data (nulls, duplicates, duration quantiles, time range), applies the cleaning rules, joins NOAA weather by date, and writes daily, hourly and per-station tables plus compact int32 arrays for stage C |
| C | `src/stage_c_gpu.py` | Station × hour-of-week flow histogram three ways: `np.add.at`, `np.bincount` and a `@cuda.jit` grid-stride kernel with atomic adds |
| D | `src/stage_d_model.py` | Figures, the OLS weather model with held-out weeks, and the station stability analysis |
| E | `src/stage_e_llm.py` | LLM summary and answers to 3 questions, with a check of every number |

`src/common.py` holds the paths, the analysis window, the duration cut-offs and the Spark session settings.

## Methods

**Weather model.** For members and casual riders separately: `log(daily trips) ~ rain bin + TMAX + TMAX² + snowfall + snow on ground + wind + day type + month`, fit by OLS with HC3 standard errors. Rain bins are dry, 0.1 to 5 mm, 5 to 15 mm and over 15 mm, and every bin has at least 24 days. Predictions are converted back to trip counts with Duan's smearing. Every fourth ISO week (91 days) is held out. The comparison model has calendar terms only.

**Station imbalance.** For each station and month, net outflow is weekday 7:00 to 9:59 departures minus arrivals. Stability is measured by the Spearman correlation of these values between consecutive months and by the overlap of the top-50 deficit lists.

**GPU kernel.** A grid-stride loop lets any number of threads cover all trips. Atomic adds are needed because many trips fall in the same station-hour bin. The block count is 32 per streaming multiprocessor.

## How to run

Python 3.12, Spark 3.5 with Java 8 or 17, and an NVIDIA GPU for stage C (an RTX 5070 Laptop GPU was used).

```
pip install -r requirements.txt
bash download_data.sh                 # about 8 GB of Citi Bike zip files
python src/stage_a_ingest.py
python src/stage_b_spark.py           # about 12 minutes on a laptop in local mode
python src/stage_c_gpu.py
python src/stage_d_model.py
GEMINI_API_KEY=... QWEN_GGUF=/path/to/qwen2.5-1.5b-instruct-q4_k_m.gguf python src/stage_e_llm.py
```

`outputs/` already holds every result table, the profile, the timings and the figures, so stage D can be rerun without the raw trips.

## Data

- Citi Bike System Data, https://citibikenyc.com/system-data. Use is covered by the Citi Bike Data Sharing Policy. The trip files are not redistributed here.
- NOAA GHCN-Daily, station USW00094728 (Central Park), doi:10.7289/V5D21VHZ.
