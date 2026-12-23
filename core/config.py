"""Project details, colours and constants. Edit names or wording here only."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
ASSETS = ROOT / "assets"

APP = "BankSight"
TAGLINE = "From market data to a reasoned investment view"

PROJECT = {
    "college": "SVKM's NMIMS, Bengaluru",
    "programme": "MBA, Trimester V",
    "course": "Financial Analytics",
    "group": "Group 7",
    "division": "Division A",
    "faculty": "Dr. Neha Chhabra Roy",
    # (name, roll number). Add or change members here.
    "members": [
        ("Akansha", "B003"),
        ("Bhavya Jetli", "B008"),
        ("Janvi Ghai", "B017"),
        ("Manuj Vyas", "B027"),
        ("Shubh Aditya", "B046"),
        ("Simran Rajgaria", "B049"),
    ],
}

TRADING_DAYS = 252
RISK_FREE = 0.065          # same assumption as the Point 2 project files
PERIODS = {"6M": 0.5, "1Y": 1, "2Y": 2, "3Y": 3, "5Y": 5}
HORIZONS = {"1 week": 5, "1 month": 21, "3 months": 63, "6 months": 126, "1 year": 252}
MIN_ROWS = 120             # least history (trading days) needed before models run

# Colours. The series order was checked for colour-blind separation on each surface.
DARK = dict(bg="#0A1220", panel="#0F1A2E", raised="#16243D", line="#24344F", text="#E8ECF4",
            muted="#94A3BD", gold="#C9A24B", up="#26A69A", down="#EF5350", warn="#E0A030",
            series=["#D28E05", "#338CED", "#E76624", "#00A888", "#9887EF", "#0AAC23", "#E24D8B"],
            other="#7C8AA5", seq=["#16243D", "#1F4E86", "#338CED", "#A9CFF8"], mid="#3A465C")
LIGHT = dict(bg="#FAF7EF", panel="#FFFDF8", raised="#F1ECDF", line="#DDD5C2", text="#14213A",
             muted="#5D6A82", gold="#9A7420", up="#0E8074", down="#C93A37", warn="#9A6700",
             series=["#B98200", "#257DE0", "#F47230", "#00A383", "#6A4CE2", "#008A17", "#E0679A"],
             other="#8A93A5", seq=["#EAF2FC", "#9CC5F2", "#257DE0", "#123F78"], mid="#E4DFD3")
