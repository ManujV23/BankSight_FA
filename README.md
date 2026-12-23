# BankSight

A connected financial analytics platform for Indian banks and markets, built with Python and Streamlit.
Financial Analytics project, Group 7, Division A, SVKM's NMIMS Bengaluru. Faculty guide: Dr. Neha Chhabra Roy.

**Flow:** Markets → Banks → Forecast → Econometrics → Risk → Portfolio → Trading → ML drivers → Recommendation → Report

## Run it

- Windows: double-click `start_windows.bat`
- Mac: double-click `start_mac.command`
- Or: `pip install -r requirements.txt`, then `streamlit run app.py` (Python 3.12 or 3.13)

Full steps, including GitHub and Streamlit, are in `SETUP_GUIDE.docx`.

## Folders

| Path | What it holds |
|---|---|
| `app.py` | Starts the app: pages, sidebar, logo |
| `views/` | The pages |
| `core/` | The analysis: `data`, `forecasting`, `econ`, `risk`, `portfolio`, `strategies`, `ml`, `banks`, `credit`, `pipeline`, `report` |
| `core/config.py` | Project name, team members, colours, risk-free rate |
| `core/universe.py` | The asset lists |
| `data/` | Bank results, German Credit data and saved prices |
| `tests/` | Checks against the project's submitted results (`pip install pytest`, then `pytest`) |

## Data

Prices: Yahoo Finance. Fund NAVs: AMFI through mfapi.in. Bank results: Screener.in, standalone, taken 22-23 December 2026.
Saved prices are used when live data is not reachable, and the app says so.

Charts use TradingView Lightweight Charts (Apache 2.0). Fonts: Manrope and Marcellus (SIL Open Font License).

For study and research only. Not investment advice.
