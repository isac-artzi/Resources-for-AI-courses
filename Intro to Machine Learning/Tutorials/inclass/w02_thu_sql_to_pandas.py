"""
Topic 1 - Week 2 Thursday
From SQL to pandas: load, profile, filter

Work in pairs, 20-30 minutes. Fill in each TODO from top to bottom, save, and run again.
The file checks your work and stops at the first TODO that is not finished.

Install once:  pip install pandas numpy matplotlib scikit-learn
Run:           python w02_thu_sql_to_pandas.py

Saguaro Coffee is a fictional company; all data is synthetic.   Created by Isac Artzi
"""
import pandas as pd
# --- course data kit: uses saguaro_data.py from this folder, or downloads it once ---
try:
    import saguaro_data
except ModuleNotFoundError:
    import urllib.request
    urllib.request.urlretrieve("https://raw.githubusercontent.com/isac-artzi/Resources-for-AI-courses/main/Intro%20to%20Machine%20Learning/Tutorials/inclass/saguaro_data.py", "saguaro_data.py")
    import saguaro_data
from saguaro_data import step, build_db

con = build_db()


def load_all():
    # TODO 1: read EACH of the four tables into its own DataFrame, inside one dictionary:
    #         {"shops": pd.read_sql("SELECT * FROM shops", con), "products": ..., ...}
    return None      # <- your code here


def profile(df):
    # TODO 2: return a small dictionary that describes any DataFrame:
    #         "rows" and "columns" from df.shape, and "missing" = total number of empty cells
    #         (df.isna().sum().sum() adds them up)
    return None      # <- your code here


def big_orders(orders):
    # TODO 3: keep the orders with quantity of 3 or more. This is WHERE, written in pandas:
    #         df[df["column"] >= value]
    return None      # <- your code here


def downtown_big_orders(orders):
    # TODO 4: quantity >= 3 AND shop_id == 1. In pandas AND is &, and each condition needs ( ).
    return None      # <- your code here


def orders_per_day(orders):
    # TODO 5: turn the text dates into real dates with pd.to_datetime, then return
    #         the number of orders on each weekday name:  dates.dt.day_name().value_counts()
    return None      # <- your code here


data = step(1, "Load four tables", load_all, lambda d: len(d) == 4 and len(d["orders"]) == 500, "One read_sql per table.")
step(2, "Profile a table", lambda: profile(data["orders"]), lambda r: r == {"rows": 500, "columns": 6, "missing": 0}, "df.shape is (rows, columns).")
for name, df in data.items():
    print(f"        {name:<10} {profile(df)}")
o = data["orders"]
step(3, "Filter like WHERE", lambda: big_orders(o), lambda d: d["quantity"].min() == 3 and len(d) < 500, 'orders[orders["quantity"] >= 3]')
step(4, "Two conditions", lambda: downtown_big_orders(o), lambda d: set(d["shop_id"]) == {1} and d["quantity"].min() == 3, "( ... ) & ( ... )")
days = step(5, "Orders per weekday", lambda: orders_per_day(o), lambda s: s.sum() == 500 and len(s) == 7, "Convert first, then .dt")
print("\nOrders by weekday:\n" + days.to_string())
print("\nTalk about it: which of these questions would you rather ask in SQL, and which in pandas? Why?")
