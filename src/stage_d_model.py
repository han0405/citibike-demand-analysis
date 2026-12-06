"""Stage D: EDA figures, the weather model (Q1) and the station-imbalance analysis (Q2).

Q1  log(daily trips) ~ rain bin + temperature + snow + wind + day type + month, fit separately for
    members and casual riders; every 4th ISO week is held out; metric = MAPE on held-out days.
Q2  weekday 7:00-9:59 net outflow per station (departures - arrivals); stability = Spearman
    correlation between consecutive months and overlap of the top-50 deficit lists.
Writes outputs/results.json and outputs/figs/*.png
"""
import json
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import statsmodels.formula.api as smf
from scipy.stats import spearmanr
from pandas.tseries.holiday import USFederalHolidayCalendar
from common import OUT, FIG

plt.rcParams.update({"figure.dpi": 150, "font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
BLACK, GREY = "#000000", "#9a9a9a"
BLUE, ORANGE, RED = "#1f77b4", "#ff7f0e", "#d62728"
RAIN_BINS = [-0.01, 0, 5, 15, np.inf]                      # mm; >= 24 days in every bin (see counts)
RAIN_LABELS = ["dry", "0.1-5 mm", "5-15 mm", ">15 mm"]
res = {}

# ---------------- daily table + engineered features ----------------
d = pd.read_csv(OUT / "daily.csv", parse_dates=["date"])
full = pd.DataFrame({"date": pd.date_range("2025-10-01", "2026-09-30")})
d = full.merge(d, on="date", how="left")
wx = pd.read_csv(OUT.parent / "data" / "noaa" / "central_park_daily.csv", parse_dates=["DATE"])
missing = d[d.trips.isna()].date.dt.date.astype(str).tolist()
d = d.drop(columns=["PRCP", "SNOW", "SNWD", "TMAX", "TMIN", "AWND"]).merge(
    wx.rename(columns={"DATE": "date"}).drop(columns="STATION"), on="date", how="left")
for col in ["trips", "member", "casual", "electric_bike", "classic_bike"]:
    d[col] = d[col].fillna(0).astype(int)
hol = USFederalHolidayCalendar().holidays("2025-10-01", "2026-09-30")
d["holiday"] = d.date.isin(hol).astype(int)
d["daytype"] = np.where(d.holiday == 1, "holiday", np.where(d.date.dt.day_of_week >= 5, "weekend", "weekday"))
d["rain"] = pd.cut(d.PRCP, RAIN_BINS, labels=RAIN_LABELS)
d["snowfall"] = (d.SNOW > 0).astype(int)
d["snow_ground"] = (d.SNWD > 0).astype(int)
d["month"] = d.date.dt.month.astype(str)
d["test"] = (d.date.dt.isocalendar().week % 4 == 0).astype(int)        # every 4th ISO week held out
res["days"] = len(d); res["zero_trip_dates"] = missing
res["rain_bin_days"] = d.rain.value_counts().reindex(RAIN_LABELS).astype(int).to_dict()
res["wet_day_prcp_quantiles"] = d.loc[d.PRCP > 0, "PRCP"].quantile([.25, .5, .75, .9]).round(1).to_dict()
res["weather_nulls"] = d[["PRCP", "SNOW", "SNWD", "TMAX", "AWND"]].isna().sum().to_dict()
model_days = d[(d.trips > 0)].dropna(subset=["PRCP", "SNOW", "SNWD", "TMAX", "AWND"]).copy()
res["model_days"] = len(model_days); res["model_days_test"] = int(model_days.test.sum())

# ---------------- Q1 model ----------------
WEATHER = "C(rain, Treatment('dry')) + TMAX + I(TMAX**2) + snowfall + snow_ground + AWND"
CAL = "C(daytype, Treatment('weekday')) + C(month)"
q1 = {}
pred = {}
for who in ["member", "casual"]:
    tr, te = model_days[model_days.test == 0], model_days[model_days.test == 1]
    out = {}
    for name, rhs in [("calendar_only", CAL), ("calendar_weather", f"{CAL} + {WEATHER}")]:
        m = smf.ols(f"np.log({who}) ~ {rhs}", tr).fit(cov_type="HC3")
        yhat = np.exp(m.predict(te)) * np.mean(np.exp(m.resid))          # Duan smearing back to counts
        ape = np.abs(yhat - te[who]) / te[who] * 100
        warm = te.date.dt.month.isin([5, 6, 7, 8, 9, 10])
        out[name] = dict(test_mape=float(ape.mean()), test_mape_may_oct=float(ape[warm].mean()),
                         test_mape_nov_apr=float(ape[~warm].mean()), n_test_may_oct=int(warm.sum()),
                         train_r2=float(m.rsquared))
        if name == "calendar_weather":
            fit, pred[who] = m, (te.date, te[who], yhat)
    eff = {}
    for lab in RAIN_LABELS[1:]:
        k = f"C(rain, Treatment('dry'))[T.{lab}]"
        lo, hi = fit.conf_int().loc[k]
        eff[lab] = dict(pct=float((np.exp(fit.params[k]) - 1) * 100),
                        ci_low=float((np.exp(lo) - 1) * 100), ci_high=float((np.exp(hi) - 1) * 100))
    for k in ["snowfall", "snow_ground"]:
        lo, hi = fit.conf_int().loc[k]
        eff[k] = dict(pct=float((np.exp(fit.params[k]) - 1) * 100),
                      ci_low=float((np.exp(lo) - 1) * 100), ci_high=float((np.exp(hi) - 1) * 100))
    b1, b2 = fit.params["TMAX"], fit.params["I(TMAX ** 2)"]
    eff["tmax_peak_c"] = float(-b1 / (2 * b2))
    q1[who] = dict(models=out, effects=eff, n_train=len(tr), n_test=len(te))
res["q1"] = q1
print(json.dumps(q1, indent=1))

# ---------------- Fig 1: trips vs temperature by rain bin ----------------
fig, ax = plt.subplots(1, 2, figsize=(9, 3.4), sharex=True)
sty = {"dry": dict(marker="o", facecolor="none", edgecolor="#a0a0a0"), "0.1-5 mm": dict(marker="o", facecolor="#6baed6", edgecolor="none"),
       "5-15 mm": dict(marker="s", facecolor=ORANGE, edgecolor="none"), ">15 mm": dict(marker="^", facecolor=RED, edgecolor="none")}
wd = d[(d.daytype == "weekday") & (d.trips > 0)]
for a, who in zip(ax, ["member", "casual"]):
    for lab in RAIN_LABELS:
        x = wd[wd.rain == lab]
        a.scatter(x.TMAX, x[who] / 1e3, s=12, linewidths=.6, label=f"{lab} (n={len(x)})", **sty[lab])
    a.set_title(f"{who.capitalize()} trips per weekday"); a.set_xlabel("daily max temperature (°C)")
ax[0].set_ylabel("trips (thousands)"); ax[1].legend(frameon=False, fontsize=7)
fig.tight_layout(); fig.savefig(FIG / "fig1_temp_rain.png"); plt.close(fig)

# ---------------- Fig 2: hourly weekday profile, dry vs wet >=5 mm ----------------
h = pd.read_csv(OUT / "hourly.csv", parse_dates=["date"]).merge(d[["date", "daytype", "PRCP", "month"]], on="date")
h = h[(h.daytype == "weekday") & (h.month.isin(["5", "6", "7", "8", "9", "10"]))]      # warm months only
h["cond"] = np.where(h.PRCP == 0, "dry", np.where(h.PRCP >= 5, "wet", "light"))
h = h[h.cond != "light"]
ndays = h.groupby("cond").date.nunique()
prof = h.groupby(["member_casual", "cond", "hour"])["count"].sum().unstack("hour").div(ndays, axis=0, level="cond")
res["fig2_days"] = ndays.to_dict()
ratio = (prof.xs("wet", level="cond") / prof.xs("dry", level="cond"))
res["fig2_wet_dry_ratio"] = {who: {"8h": float(ratio.loc[who, 8]), "17h": float(ratio.loc[who, 17]),
                                   "13h": float(ratio.loc[who, 13])} for who in ["member", "casual"]}
fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
for a, who in zip(ax, ["member", "casual"]):
    for cond, col, ls in [("dry", ORANGE, "-"), ("wet", BLUE, "--")]:
        a.plot(prof.columns, prof.loc[(who, cond)] / 1e3, color=col, ls=ls, lw=1.8,
               label=f"{'dry' if cond == 'dry' else '≥5 mm rain'} (n={ndays[cond]} days)")
    a.set_title(f"{who.capitalize()}: trips per hour, weekdays May–Oct"); a.set_xlabel("hour started")
    a.set_xticks(range(0, 24, 3))
ax[0].set_ylabel("trips per hour (thousands)"); ax[0].legend(frameon=False, fontsize=7)
fig.tight_layout(); fig.savefig(FIG / "fig2_hourly_rain.png"); plt.close(fig)

# ---------------- Q2: weekday AM net outflow per station ----------------
am = pd.read_csv(OUT / "station_am_month.csv", dtype={"src_month": str, "id": str})
am["net_out"] = am.dep - am.arr
wide = am.pivot_table(index="id", columns="src_month", values="net_out")          # NaN = no AM trips that month
months = sorted(wide.columns)
rho, overlap, pairs, n_pair = [], [], [], []
for m0, m1 in zip(months[:-1], months[1:]):
    both = wide[[m0, m1]].dropna()                     # only stations active in both months
    rho.append(spearmanr(both[m0], both[m1]).correlation); n_pair.append(len(both))
    top0, top1 = set(both[m0].nlargest(50).index), set(both[m1].nlargest(50).index)
    overlap.append(len(top0 & top1)); pairs.append(both.values)
flow = np.load(OUT / "flow_how.npz")
st = pd.read_csv(OUT / "stations.csv", dtype={"id": str})
weekdays = d[(d.daytype == "weekday")].shape[0]
am_hours = [dday * 24 + hr for dday in range(5) for hr in (7, 8, 9)]
net_year = (flow["dep"][:, am_hours].sum(1) - flow["arr"][:, am_hours].sum(1)) / weekdays   # per weekday
st["am_net_out_per_weekday"] = net_year
top = st.nlargest(10, "am_net_out_per_weekday")[["name", "am_net_out_per_weekday"]]
res["q2"] = dict(months=months, spearman_consecutive=[float(x) for x in rho],
                 spearman_median=float(np.median(rho)), top50_overlap=overlap,
                 top50_overlap_median=float(np.median(overlap)), weekdays=weekdays,
                 stations_in_pair_min=int(min(n_pair)), stations_in_pair_max=int(max(n_pair)),
                 stations=int(len(st)),
                 top10=[(r.name, round(float(r.am_net_out_per_weekday), 1)) for r in top.itertuples()],
                 top50_share_of_deficit=float(np.sort(net_year)[::-1][:50].sum() / net_year[net_year > 0].sum()),
                 stations_with_deficit_gt_10=int((net_year > 10).sum()))
print(json.dumps(res["q2"], indent=1))

# ---------------- Fig 3: month-to-month persistence of AM net outflow ----------------
fig, ax = plt.subplots(figsize=(4.6, 3.6))
x, y = np.concatenate(pairs)[:, 0], np.concatenate(pairs)[:, 1]
ax.scatter(x, y, s=3, alpha=.25, color=BLUE, lw=0)
lim = np.percentile(np.abs(np.r_[x, y]), 99.9)
ax.plot([-lim, lim], [-lim, lim], color=GREY, ls="--", lw=.8)
ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
ax.set_xlabel("net AM outflow in month m (bikes)"); ax.set_ylabel("net AM outflow in month m+1 (bikes)")
ax.set_title(f"Weekday 7-10 am net outflow, median Spearman {np.median(rho):.2f}", fontsize=8)
fig.tight_layout(); fig.savefig(FIG / "fig3_station_persistence.png"); plt.close(fig)

# ---------------- Fig 4: held-out days, predicted vs actual ----------------
fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
for a, who in zip(ax, ["member", "casual"]):
    dt, yt, yp = pred[who]
    a.plot(dt, yt / 1e3, "o", ms=3, mfc="none", mec=BLUE, label="actual")
    a.plot(dt, yp / 1e3, "x", ms=3, color=RED, label="predicted")
    m = q1[who]["models"]
    a.set_title(f"{who.capitalize()}: held-out weeks, MAPE {m['calendar_weather']['test_mape']:.1f}% "
                f"(calendar only {m['calendar_only']['test_mape']:.1f}%)", fontsize=8)
    a.set_ylabel("trips per day (thousands)")
ax[0].legend(frameon=False, fontsize=7); fig.autofmt_xdate()
fig.tight_layout(); fig.savefig(FIG / "fig4_holdout.png"); plt.close(fig)

# ---------------- headline numbers for the write-up / LLM stage ----------------
res["totals"] = dict(trips=int(d.trips.sum()), member_share=float(d.member.sum() / d.trips.sum()),
                     ebike_share=float(d.electric_bike.sum() / d.trips.sum()),
                     busiest_day=str(d.loc[d.trips.idxmax(), "date"].date()), busiest_trips=int(d.trips.max()))
(OUT / "results.json").write_text(json.dumps(res, indent=1, default=str))
print(json.dumps({k: res[k] for k in ["rain_bin_days", "model_days", "model_days_test", "zero_trip_dates", "totals", "fig2_wet_dry_ratio"]}, indent=1, default=str))
