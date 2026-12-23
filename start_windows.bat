@echo off
cd /d "%~dp0"
if not exist .venv (
  echo First run: setting up. This takes a few minutes.
  py -3.13 -m venv .venv || py -3 -m venv .venv || python -m venv .venv
)
.venv\Scripts\python -m pip install -q -r requirements.txt
.venv\Scripts\python -m streamlit run app.py
pause
