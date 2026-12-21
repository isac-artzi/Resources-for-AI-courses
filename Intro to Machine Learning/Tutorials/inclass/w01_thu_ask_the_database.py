"""
Topic 1 - Week 1 Thursday
Ask the database: six business questions

Work in pairs, 20-30 minutes. Fill in each TODO from top to bottom, save, and run again.
The file checks your work and stops at the first TODO that is not finished.

Install once:  pip install pandas numpy matplotlib scikit-learn
Run:           python w01_thu_ask_the_database.py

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

con = build_db()          # the Week 1 database, ready to query


def ask(sql):
    """Send SQL, get a table back."""
    return None if sql.strip() == "" else pd.read_sql(sql, con)


# Write one single-table SELECT for each question. Say it in English before you type it.

# TODO 1: What are our shop names and cities?               (choose columns)
q1 = ""      # <- your code here

# TODO 2: Which products cost more than $4.50?              (WHERE)
q2 = ""      # <- your code here

# TODO 3: What does the menu look like, priciest first?     (ORDER BY ... DESC)
q3 = ""      # <- your code here

# TODO 4: What are the 5 largest single orders by quantity? (ORDER BY + LIMIT)
q4 = ""      # <- your code here

# TODO 5: How many orders did each shop take?               (GROUP BY + COUNT(*) AS n_orders)
q5 = ""      # <- your code here

# TODO 6: How many orders did shop 2 take in February 2026? (WHERE with AND, then COUNT(*))
#         Dates are stored as text such as '2026-02-14', so BETWEEN works on them.
q6 = ""      # <- your code here

checks = [
    (q1, "Shops and cities", lambda d: d.shape == (4, 2), "SELECT col, col FROM table"),
    (q2, "Pricey products", lambda d: len(d) == 3, "WHERE price > 4.50"),
    (q3, "Menu by price", lambda d: d["price"].is_monotonic_decreasing and len(d) == 10, "ORDER BY price DESC"),
    (q4, "Five largest orders", lambda d: len(d) == 5 and d["quantity"].min() == 4, "ORDER BY first, LIMIT last"),
    (q5, "Orders per shop", lambda d: len(d) == 4 and d.iloc[:, -1].sum() == 500, "GROUP BY shop_id"),
    (q6, "Shop 2 in February", lambda d: d.iloc[0, 0] == len(con.execute(
        "SELECT 1 FROM orders WHERE shop_id=2 AND order_date LIKE '2026-02%'").fetchall()), "Two conditions joined by AND"),
]
for i, (sql, name, ok, hint) in enumerate(checks, 1):
    table = step(i, name, lambda: ask(sql), ok, hint)
    print(table.to_string(index=False), "\n")
