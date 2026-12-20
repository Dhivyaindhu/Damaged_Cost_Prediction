"""SQLite prediction history (covers the 'Prediction History' module in your deck)."""
import sqlite3
from datetime import datetime
import pandas as pd
from .config import DB_PATH


def _conn():
    c = sqlite3.connect(DB_PATH)
    c.execute("""CREATE TABLE IF NOT EXISTS predictions(
        id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT, image TEXT, segment TEXT,
        age_years REAL, n_detections INTEGER, damage_summary TEXT, cost_inr REAL)""")
    return c


def save(image, segment, age, n_det, summary, cost):
    with _conn() as c:
        c.execute("INSERT INTO predictions(ts,image,segment,age_years,n_detections,damage_summary,cost_inr)"
                  " VALUES (?,?,?,?,?,?,?)",
                  (datetime.now().isoformat(timespec="seconds"), image, segment, age, n_det, summary, cost))


def history(limit=50) -> pd.DataFrame:
    with _conn() as c:
        return pd.read_sql_query("SELECT * FROM predictions ORDER BY id DESC LIMIT ?", c, params=(limit,))
