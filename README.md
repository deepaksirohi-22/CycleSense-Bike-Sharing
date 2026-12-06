# CycleSense — Bike-Sharing Demand Intelligence

A complete, reproducible Data Science + Machine Learning project based on the UCI Bike Sharing Dataset (ID 275). It analyses hourly rental patterns, compares regression models, explains prediction errors and provides an interactive Streamlit dashboard.

## Quick start (Windows)
1. Extract the ZIP.
2. Install Python 3.10+ from https://www.python.org/downloads/ and enable **Add Python to PATH**.
3. Double-click `setup_and_run.bat`.
4. The first run installs packages and downloads the official UCI data. Internet is required.
5. The dashboard opens in your browser. Keep the terminal window open.

## Manual run
```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS/Linux:
# source .venv/bin/activate
pip install -r requirements.txt
python run_project.py
streamlit run app.py
```

## What's included
- `data/hour.csv`: original dataset downloaded on first run
- `data/bikes_clean.csv`: cleaned and enriched data
- `notebooks/bike_analysis.ipynb`: guided analysis notebook
- `run_project.py`: reproducible data-to-model pipeline
- `bike_model.joblib`, `linear_model.joblib`: trained estimators
- `app.py`: CycleSense Streamlit dashboard
- `outputs/`: data-quality audit, KPIs, EDA charts, model scorecard, feature importance, predictions, error analysis and report
- `project_report.pdf` and `outputs/project_report.md`: generated report

## Method
The target is `cnt`. Inputs deliberately exclude `casual` and `registered` because they sum to the target (target leakage), as well as `instant` and raw date text. Data is split chronologically: train before 1 September 2012 and test from that date onward. Baseline, Linear Regression and Random Forest are evaluated using MAE, RMSE and R².

## Important assumptions
The dashboard's what-if predictor uses historical data and fixes some fields (year=2012, wind speed=10 km/h, feels-like temperature equal to entered temperature, holiday=no). Treat it as an illustrative scenario, not a guaranteed future count. Historical data is not a substitute for current city operations data.

## Dataset citation
Fanaee-T, H. (2013). *Bike Sharing* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5W894
