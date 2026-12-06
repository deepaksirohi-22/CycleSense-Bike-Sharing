from pathlib import Path
import json, warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from scipy.stats import mannwhitneyu
import joblib

ROOT = Path(__file__).resolve().parent
DATA, OUT = ROOT / "data", ROOT / "outputs"
DATA.mkdir(exist_ok=True); OUT.mkdir(exist_ok=True)

def load_hourly_data():
    source = DATA / "hour.csv"
    if source.exists():
        return pd.read_csv(source)
    print("Downloading the official UCI Bike Sharing dataset (first run only)...")
    try:
        from ucimlrepo import fetch_ucirepo
        frame = fetch_ucirepo(id=275).data.original
        frame.to_csv(source, index=False)
        return frame
    except Exception as exc:
        raise RuntimeError(
            "Could not download the UCI dataset. Check your internet connection, or "
            "download dataset ID 275 from https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset "
            "and copy hour.csv into the data folder. Details: " + str(exc)
        )

raw = load_hourly_data()
required = {"dteday","hr","cnt","casual","registered","temp","atemp","hum","windspeed"}
missing_columns = required - set(raw.columns)
if missing_columns:
    raise ValueError(f"Dataset is missing expected columns: {sorted(missing_columns)}")

# 1. Clean and engineer interpretable columns.
bikes = raw.copy()
bikes["date"] = pd.to_datetime(bikes["dteday"])
bikes["datetime"] = bikes["date"] + pd.to_timedelta(bikes["hr"], unit="h")
bikes["year"] = bikes["yr"].map({0: 2011, 1: 2012})
bikes["season_name"] = bikes["season"].map({1:"Winter",2:"Spring",3:"Summer",4:"Fall"})
bikes["weather"] = bikes["weathersit"].map({
    1:"Clear",2:"Mist / cloudy",3:"Light rain / snow",4:"Heavy rain / storm"
})
bikes["day_name"] = bikes["date"].dt.day_name()
bikes["day_type"] = np.where(bikes["workingday"] == 1, "Working day", "Weekend / holiday")
bikes["temp_c"] = bikes["temp"] * 47 - 8
bikes["feels_like_c"] = bikes["atemp"] * 66 - 16
bikes["humidity_pct"] = bikes["hum"] * 100
bikes["wind_speed"] = bikes["windspeed"] * 67
bikes.to_csv(DATA / "bikes_clean.csv", index=False)

# 2. Data-quality audit: missing cells and missing timestamps are different checks.
all_hours = pd.date_range(bikes["datetime"].min(), bikes["datetime"].max(), freq="h")
missing_hours = all_hours.difference(pd.DatetimeIndex(bikes["datetime"]))
quality = {
    "rows": int(len(raw)), "columns": int(len(raw.columns)),
    "missing_cells": int(raw.isna().sum().sum()),
    "duplicate_rows": int(raw.duplicated().sum()),
    "expected_hourly_timestamps": int(len(all_hours)),
    "observed_hourly_timestamps": int(len(bikes)),
    "missing_hourly_timestamps": int(len(missing_hours)),
    "target_identity_holds": bool((raw["cnt"] == raw["casual"] + raw["registered"]).all())
}
(OUT / "quality_checks.json").write_text(json.dumps(quality, indent=2))

# 3. Business KPIs.
daily = bikes.groupby("date").agg(
    rides=("cnt","sum"), casual=("casual","sum"), registered=("registered","sum")
)
yearly = bikes.groupby("year")["cnt"].sum()
total = int(bikes["cnt"].sum())
kpis = {
    "total_rides": total,
    "average_rides_per_day": round(float(daily["rides"].mean()), 2),
    "casual_share_pct": round(float(bikes["casual"].sum() / total * 100), 2),
    "registered_share_pct": round(float(bikes["registered"].sum() / total * 100), 2),
    "rides_2011": int(yearly.loc[2011]), "rides_2012": int(yearly.loc[2012]),
    "year_on_year_growth_pct": round(float((yearly.loc[2012] / yearly.loc[2011] - 1) * 100), 2),
    "busiest_average_hour": int(bikes.groupby("hr")["cnt"].mean().idxmax()),
    "busiest_day": str(daily["rides"].idxmax().date()),
    "busiest_day_rides": int(daily["rides"].max()),
    "quietest_day": str(daily["rides"].idxmin().date()),
    "quietest_day_rides": int(daily["rides"].min())
}
(OUT / "kpis.json").write_text(json.dumps(kpis, indent=2))

# 4. Statistical comparison at daily level.
day_totals = bikes.groupby(["date","day_type"])["cnt"].sum().reset_index()
work = day_totals.loc[day_totals["day_type"] == "Working day", "cnt"]
off = day_totals.loc[day_totals["day_type"] == "Weekend / holiday", "cnt"]
u_stat, p_value = mannwhitneyu(work, off, alternative="two-sided")
stats = {
    "working_day_median_rides": float(work.median()),
    "weekend_holiday_median_rides": float(off.median()),
    "mann_whitney_u": float(u_stat), "p_value": float(p_value)
}
(OUT / "statistical_test.json").write_text(json.dumps(stats, indent=2))

# 5. EDA charts.
sns.set_theme(style="whitegrid", context="notebook")
def save_chart(filename):
    plt.tight_layout()
    plt.savefig(OUT / filename, dpi=170, bbox_inches="tight")
    plt.close()

plt.figure(figsize=(10,4.5))
sns.lineplot(data=bikes, x="hr", y="cnt", hue="day_type", errorbar=None, marker="o")
plt.title("Hourly demand: working days vs weekends")
plt.xlabel("Hour of day"); plt.ylabel("Average rentals per hour")
save_chart("01_hourly_demand.png")

rider = bikes.groupby(["day_type","hr"])[["casual","registered"]].mean().reset_index()
rider = rider.melt(id_vars=["day_type","hr"], var_name="rider_type", value_name="average_rides")
g = sns.relplot(data=rider, x="hr", y="average_rides", hue="rider_type",
                col="day_type", kind="line", marker="o", height=4, aspect=1.2)
g.fig.suptitle("Casual and registered rider behaviour", y=1.05)
g.savefig(OUT / "02_rider_segments.png", dpi=170, bbox_inches="tight")
plt.close("all")

monthly = bikes.groupby(["year","mnth"], as_index=False)["cnt"].sum()
plt.figure(figsize=(10,4.5))
sns.barplot(data=monthly, x="mnth", y="cnt", hue="year")
plt.title("Monthly rental volume: 2011 vs 2012")
plt.xlabel("Month"); plt.ylabel("Total rentals")
save_chart("03_monthly_growth.png")

weather_summary = bikes.groupby("weather").agg(
    hours_observed=("cnt","size"), average_rides=("cnt","mean")
).reset_index()
weather_summary.to_csv(OUT / "weather_summary.csv", index=False)
plt.figure(figsize=(9,4.5))
sns.barplot(data=weather_summary, x="weather", y="average_rides")
plt.title("Average rentals by weather"); plt.xlabel("Weather"); plt.ylabel("Average rentals")
plt.xticks(rotation=12)
save_chart("04_weather_impact.png")

bikes["temperature_band"] = (bikes["temp_c"] // 2) * 2
temp_summary = bikes.groupby("temperature_band", as_index=False)["cnt"].mean()
plt.figure(figsize=(9,4.5))
sns.lineplot(data=temp_summary, x="temperature_band", y="cnt", marker="o")
plt.title("Average rentals by temperature")
plt.xlabel("Temperature (°C)"); plt.ylabel("Average rentals")
save_chart("05_temperature_impact.png")

weekday_order = ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"]
heat = bikes.pivot_table(index="day_name", columns="hr", values="cnt", aggfunc="mean").loc[weekday_order]
plt.figure(figsize=(13,4.8))
sns.heatmap(heat, cmap="YlGnBu", linewidths=.15)
plt.title("Demand heatmap: weekday × hour"); plt.xlabel("Hour"); plt.ylabel("")
save_chart("06_weekday_hour_heatmap.png")

corr_cols = ["cnt","temp_c","feels_like_c","humidity_pct","wind_speed","hr"]
plt.figure(figsize=(8,5.5))
sns.heatmap(bikes[corr_cols].corr(), annot=True, fmt=".2f", cmap="RdBu_r", center=0)
plt.title("Correlation overview (association, not causation)")
save_chart("07_correlation.png")

# 6. Time-based modelling. Do not use casual/registered/instant/dteday as inputs.
features = ["hr","workingday","holiday","weekday","mnth","season","yr","weathersit",
            "temp_c","feels_like_c","humidity_pct","wind_speed"]
target = "cnt"
cutoff = pd.Timestamp("2012-09-01")
train = bikes[bikes["date"] < cutoff].copy()
test = bikes[bikes["date"] >= cutoff].copy()
if train.empty or test.empty:
    raise ValueError("Time split produced an empty train or test set. Check dataset date coverage.")
X_train, y_train = train[features], train[target]
X_test, y_test = test[features], test[target]

# Baseline predictions via a safe merge on hour + working-day flag.
baseline_table = train.groupby(["hr","workingday"], as_index=False)["cnt"].mean()
baseline_table = baseline_table.rename(columns={"cnt":"baseline_prediction"})
test_scored = test[["datetime","date","hr","workingday","day_type","weather","cnt"]].merge(
    baseline_table, on=["hr","workingday"], how="left"
)
baseline_pred = test_scored["baseline_prediction"].fillna(float(y_train.mean())).to_numpy()

categorical = ["hr","workingday","holiday","weekday","mnth","season","yr","weathersit"]
numeric = ["temp_c","feels_like_c","humidity_pct","wind_speed"]
linear_pipeline = Pipeline([
    ("preprocess", ColumnTransformer([
        ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical),
        ("numeric", SimpleImputer(strategy="median"), numeric)
    ])),
    ("regressor", LinearRegression())
])
forest = RandomForestRegressor(
    n_estimators=180, max_depth=18, min_samples_leaf=2,
    random_state=42, n_jobs=-1
)
linear_pipeline.fit(X_train, y_train)
forest.fit(X_train, y_train)
linear_pred = np.clip(linear_pipeline.predict(X_test), 0, None)
forest_pred = np.clip(forest.predict(X_test), 0, None)
baseline_pred = np.clip(baseline_pred, 0, None)

def metric_row(name, actual, predicted):
    return {
        "Model": name,
        "MAE": mean_absolute_error(actual, predicted),
        "RMSE": mean_squared_error(actual, predicted) ** 0.5,
        "R2": r2_score(actual, predicted)
    }

comparison = pd.DataFrame([
    metric_row("Baseline (hour × day type)", y_test, baseline_pred),
    metric_row("Linear Regression", y_test, linear_pred),
    metric_row("Random Forest", y_test, forest_pred)
])
comparison.to_csv(OUT / "model_comparison.csv", index=False)
# Random Forest is saved because the dashboard predictor is built around that model.
joblib.dump(forest, ROOT / "bike_model.joblib")
joblib.dump(linear_pipeline, ROOT / "linear_model.joblib")

# 7. Prediction/error diagnostics.
diagnostics = test[["datetime","date","hr","day_type","weather","temp_c","cnt"]].copy()
diagnostics["baseline_prediction"] = baseline_pred
diagnostics["linear_prediction"] = linear_pred
diagnostics["random_forest_prediction"] = forest_pred
diagnostics["absolute_error"] = np.abs(diagnostics["cnt"] - diagnostics["random_forest_prediction"])
diagnostics.to_csv(OUT / "test_predictions.csv", index=False)
diagnostics.nlargest(20, "absolute_error").to_csv(OUT / "largest_prediction_errors.csv", index=False)

error_by_weather = diagnostics.groupby("weather")["absolute_error"].agg(
    hours="count", mean_absolute_error="mean"
).reset_index()
error_by_weather.to_csv(OUT / "error_by_weather.csv", index=False)
error_by_day = diagnostics.groupby("day_type")["absolute_error"].agg(
    hours="count", mean_absolute_error="mean"
).reset_index()
error_by_day.to_csv(OUT / "error_by_day_type.csv", index=False)

importance = pd.DataFrame({
    "feature": features, "importance": forest.feature_importances_
}).sort_values("importance", ascending=False)
importance.to_csv(OUT / "feature_importance.csv", index=False)
plt.figure(figsize=(8.5,5))
sns.barplot(data=importance, x="importance", y="feature")
plt.title("Random Forest: feature importance")
plt.xlabel("Relative importance"); plt.ylabel("Input feature")
save_chart("08_feature_importance.png")

# One-week visual comparison (first seven test days).
week_start = test["date"].min()
week_mask = diagnostics["date"] < (week_start + pd.Timedelta(days=7))
week = diagnostics.loc[week_mask].sort_values("datetime")
plt.figure(figsize=(12,4.8))
plt.plot(week["datetime"], week["cnt"], label="Actual", linewidth=2)
plt.plot(week["datetime"], week["random_forest_prediction"], label="Random Forest", linestyle="--")
plt.plot(week["datetime"], week["baseline_prediction"], label="Baseline", alpha=.75)
plt.title("Actual vs predicted demand: first test week")
plt.xlabel("Date and hour"); plt.ylabel("Rentals per hour"); plt.legend()
save_chart("09_actual_vs_predicted.png")

# 8. Report with computed metrics; no made-up performance claims.
rf_row = comparison.loc[comparison["Model"] == "Random Forest"].iloc[0]
base_row = comparison.loc[comparison["Model"] == "Baseline (hour × day type)"].iloc[0]
improvement = (1 - rf_row["MAE"] / base_row["MAE"]) * 100 if base_row["MAE"] else 0
best_model_name = comparison.sort_values("MAE").iloc[0]["Model"]
report = f"""# Bike-Sharing Demand Analysis & Forecasting

## Executive summary
This project analyses historical hourly bike rentals in Washington, D.C. and builds regression models to estimate demand. The Random Forest model recorded a test MAE of {rf_row['MAE']:.1f} rentals per hour, compared with {base_row['MAE']:.1f} for the hour/day-type baseline. The lowest-MAE model in this run was **{best_model_name}**.

## 1. Business problem
Bike-sharing operators need to anticipate demand so they can reduce empty or full docking stations, plan maintenance during quieter periods and understand casual-rider behaviour.

## 2. Data source and preparation
Source: Fanaee-T, H. (2013), *Bike Sharing* [Dataset], UCI Machine Learning Repository, dataset ID 275, DOI: https://doi.org/10.24432/C5W894. The hourly data covers 2011–2012. It contains {len(raw):,} rows and {len(raw.columns)} original columns. Missing cells: {quality['missing_cells']}; duplicate rows: {quality['duplicate_rows']}; missing hourly timestamps in the observed date range: {quality['missing_hourly_timestamps']}. Date/time, season and weather labels were added; scaled weather fields were converted to real units.

## 3. Key descriptive results
- Total recorded rentals: {kpis['total_rides']:,}
- Average rentals per observed calendar day: {kpis['average_rides_per_day']:,.0f}
- Casual rider share: {kpis['casual_share_pct']:.1f}%
- Year-on-year change from 2011 to 2012: {kpis['year_on_year_growth_pct']:+.1f}%
- Busiest average hour: {kpis['busiest_average_hour']:02d}:00
- Busiest recorded day: {kpis['busiest_day']} ({kpis['busiest_day_rides']:,} rentals)
- Quietest recorded day: {kpis['quietest_day']} ({kpis['quietest_day_rides']:,} rentals)

The charts in the dashboard and `outputs/` show hourly demand by day type, rider segments, monthly growth, weather, temperature and weekday-hour patterns. Daily median rentals were {work.median():,.0f} on working days and {off.median():,.0f} on weekends/holidays (Mann–Whitney U p-value: {p_value:.4g}). This test indicates a distributional difference; it does not establish a cause.

## 4. Modelling approach
The target is `cnt`. The input variables include hour, working-day/holiday flags, weekday, month, season, year, weather and converted weather measurements. `casual` and `registered` were excluded because their sum is the target; `instant` and raw date text were also excluded. This avoids target leakage.

The data was split chronologically: training records before 1 September 2012 and test records from 1 September 2012 onward. This reflects forecasting into a later period more realistically than a random split.

## 5. Model evaluation
MAE is the average absolute prediction error in rentals per hour. RMSE penalises larger errors more strongly. R² describes the proportion of variation explained by the model.

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
"""
for _, row in comparison.iterrows():
    report += f"| {row['Model']} | {row['MAE']:.1f} | {row['RMSE']:.1f} | {row['R2']:.3f} |\n"
report += f"""
Random Forest MAE was {abs(improvement):.1f}% {'lower' if improvement >= 0 else 'higher'} than the baseline MAE. Review `error_by_weather.csv`, `error_by_day_type.csv` and `largest_prediction_errors.csv` to see where errors concentrate. Feature importance describes model reliance, not causation.

## 6. Operational recommendations
1. **Bike rebalancing:** use the hourly demand chart to schedule repositioning ahead of recurring peak periods; validate station-level needs before acting.
2. **Maintenance:** use quieter demand periods as candidate maintenance windows, while checking operational constraints.
3. **Membership campaigns:** use the casual-versus-registered rider chart to identify periods suitable for targeted membership offers.

Each recommendation should be refined using the actual patterns in the charts and local operational context.

## 7. Limitations and next steps
The data is historical (2011–2012), from one city, and does not include station-level availability, local events or current travel patterns. Some hourly timestamps are absent. Weather relationships are observational, not causal. The dashboard's what-if tool fixes a few fields (for example, year and wind speed), so its result is an illustrative estimate rather than a guaranteed future count. A next step would be to add station-level data and validate the model on more recent periods.

## Dataset citation
Fanaee-T, H. (2013). *Bike Sharing* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5W894
"""
(OUT / "project_report.md").write_text(report, encoding="utf-8")

# PDF report is generated when reportlab is installed (included in requirements).
try:
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import mm
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak
    pdf_path = ROOT / "project_report.pdf"
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="SmallBody", parent=styles["BodyText"], fontSize=8.5, leading=12))
    story = [Paragraph("Bike-Sharing Demand Analysis &amp; Forecasting", styles["Title"]),
             Paragraph("Internship project report | UCI Bike Sharing Dataset", styles["Italic"]), Spacer(1, 8)]
    for line in report.splitlines():
        line=line.strip()
        if not line: story.append(Spacer(1,4)); continue
        if line.startswith("# "): continue
        if line.startswith("## "): story.append(Paragraph(line[3:], styles["Heading2"]))
        elif line.startswith("|") or line.startswith("---"): continue
        elif line.startswith("- "): story.append(Paragraph("• "+line[2:], styles["SmallBody"]))
        else: story.append(Paragraph(line.replace("&","&amp;"), styles["SmallBody"]))
    story += [Spacer(1,8), Paragraph("Model comparison", styles["Heading2"])]
    table_data=[["Model","MAE","RMSE","R²"]]
    for _,r in comparison.iterrows():
        table_data.append([r["Model"],f"{r['MAE']:.1f}",f"{r['RMSE']:.1f}",f"{r['R2']:.3f}"])
    table=Table(table_data, repeatRows=1, colWidths=[75*mm,25*mm,25*mm,20*mm])
    table.setStyle(TableStyle([
        ("BACKGROUND",(0,0),(-1,0),colors.HexColor("#15324B")),
        ("TEXTCOLOR",(0,0),(-1,0),colors.white),
        ("GRID",(0,0),(-1,-1),.35,colors.HexColor("#D6DEE5")),
        ("ROWBACKGROUNDS",(0,1),(-1,-1),[colors.white,colors.HexColor("#F1F5F8")]),
        ("FONTSIZE",(0,0),(-1,-1),8),("PADDING",(0,0),(-1,-1),6)
    ]))
    story.append(table)
    SimpleDocTemplate(str(pdf_path),pagesize=A4,rightMargin=17*mm,leftMargin=17*mm,
                      topMargin=15*mm,bottomMargin=15*mm).build(story)
except Exception as exc:
    print("PDF report skipped; Markdown report is available. PDF detail:", exc)

print("\nPROJECT PIPELINE COMPLETED")
print(f"Rows: {len(bikes):,} | Train: {len(train):,} | Test: {len(test):,}")
print(comparison.round(2).to_string(index=False))
print("Created cleaned data, charts, trained models, diagnostics and report.")
