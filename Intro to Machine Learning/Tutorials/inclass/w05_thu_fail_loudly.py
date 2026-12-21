"""
Topic 2 - Week 5 Thursday
Fail loudly: a pipeline you can run every night

Work in pairs, 20-30 minutes. Fill in each TODO from top to bottom, save, and run again.
The file checks your work and stops at the first TODO that is not finished.

Install once:  pip install pandas numpy matplotlib scikit-learn
Run:           python w05_thu_fail_loudly.py

Saguaro Coffee is a fictional company; all data is synthetic.   Created by Isac Artzi
"""
import json
import sqlite3
from datetime import date
from pathlib import Path
import pandas as pd
# --- course data kit: uses saguaro_data.py from this folder, or downloads it once ---
try:
    import saguaro_data
except ModuleNotFoundError:
    import urllib.request
    urllib.request.urlretrieve("https://raw.githubusercontent.com/isac-artzi/Resources-for-AI-courses/main/Intro%20to%20Machine%20Learning/Tutorials/inclass/saguaro_data.py", "saguaro_data.py")
    import saguaro_data
from saguaro_data import step, messy_sales

OUT = Path("derived"); OUT.mkdir(exist_ok=True)


def extract(df):
    """E: put the raw rows in SQLite exactly as they arrived. Never edit the raw copy."""
    con = sqlite3.connect("sales_raw.sqlite")
    # TODO 1: write df to a table called raw_sales. Use if_exists="replace" and index=False,
    #         so running twice does not double the data. Then read the table back and return it.
    return None      # <- your code here


def transform(df):
    """T: the Week 4 decisions, in one place."""
    df = df.drop_duplicates().copy()
    df["city"] = df["city"].str.strip().str.title()
    df["quantity"] = pd.to_numeric(df["quantity"], errors="coerce")
    big = df["unit_price"] > 7.5
    df.loc[big, "unit_price"] = df.loc[big, "unit_price"] / 100
    df["wait_minutes"] = df["wait_minutes"].fillna(df["wait_minutes"].median())
    return df.dropna(subset=["quantity"])


def gate(df):
    """The quality gate. Bad data must STOP the pipeline, not slip through."""
    # TODO 2: raise ValueError("explain the problem") if there are fewer than 300 rows,
    #         and again if any unit_price is above 7.50 or below 1.00. Otherwise return df.
    return None      # <- your code here


def load(df, raw_rows):
    """L: save the clean table and a receipt that says where it came from."""
    path = OUT / f"cleaned_sales_{date.today():%Y%m%d}.csv"
    df.to_csv(path, index=False)
    # TODO 3: build a receipt dictionary with: source, run_date, rows_in, rows_out, file
    receipt = None      # <- your code here
    if receipt is None:
        return None
    (OUT / "receipt.json").write_text(json.dumps(receipt, indent=2))
    return receipt


def run(df):
    raw = extract(df)
    return load(gate(transform(raw)), len(raw))


raw = messy_sales()
step(1, "Extract", lambda: extract(raw), lambda d: len(d) == 418, 'to_sql("raw_sales", con, ...)')
step(2, "Quality gate lets good data through", lambda: gate(transform(raw)), lambda d: len(d) > 380, "Return df at the end.")
first = step(3, "Load with a receipt", lambda: run(raw), lambda r: r["rows_in"] == 418, "Five keys.")
print(json.dumps(first, indent=2))

second = run(raw)
print("\nRun it again. Same answer?", "YES - safe to re-run (idempotent)" if first == second else "NO - something accumulates")

print("\nNow some shops never send their file, and only 120 rows arrive:")
try:
    run(raw.head(120))
    print("  Nothing complained. That is a SILENT failure. Go back to TODO 2.")
except ValueError as e:
    print("  PIPELINE STOPPED:", e)
print("\nTODO 4 (write 2 sentences): describe the silent version of this failure. Who makes a bad decision, and when do they find out?")
