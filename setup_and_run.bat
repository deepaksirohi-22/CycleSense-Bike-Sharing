@echo off
title CycleSense - Bike Sharing Demand Intelligence
cd /d "%~dp0"
echo ===============================================
echo  CYCLESENSE - BIKE DEMAND INTELLIGENCE
echo ===============================================
where py >nul 2>nul
if errorlevel 1 (
  echo Python 3.10 or newer was not found.
  echo Install Python from https://www.python.org/downloads/
  echo Tick "Add Python to PATH" during installation.
  pause
  exit /b 1
)
if not exist .venv (
  echo Creating isolated Python environment...
  py -3 -m venv .venv
)
call .venv\Scripts\activate
echo Installing project libraries...
python -m pip install --upgrade pip
pip install -r requirements.txt
if errorlevel 1 (
  echo Package installation failed. Check internet connection.
  pause
  exit /b 1
)
echo Running data cleaning, analysis and model training...
python run_project.py
if errorlevel 1 (
  echo Project pipeline failed. Read the error above.
  pause
  exit /b 1
)
echo Launching CycleSense dashboard...
streamlit run app.py
pause
