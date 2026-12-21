"""
Topic 2 - Week 4 Tuesday
Data detective: profile before you trust

Work in pairs, 20-30 minutes. Fill in each TODO from top to bottom, save, and run again.
The file checks your work and stops at the first TODO that is not finished.

Install once:  pip install pandas numpy matplotlib scikit-learn
Run:           python w04_tue_data_detective.py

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
from saguaro_data import step, messy_sales

raw = messy_sales()         # last night's export from the cash registers
print(raw.head(6).to_string(index=False))
print(f"\nThe naive answer - average unit price: ${raw['unit_price'].mean():.2f}")
print("Our most expensive item costs $7.50. Something is wrong. Find it.\n")


def missing_report():
    # TODO 1: percent of empty cells in each column:  raw.isna().mean() * 100
    return None      # <- your code here


def count_duplicates():
    # TODO 2: how many rows are exact copies of an earlier row?  raw.duplicated() marks them True.
    return None      # <- your code here


def city_spellings():
    # TODO 3: list every spelling of city with its count (value_counts). How many cities are there REALLY?
    return None      # <- your code here


def not_a_number():
    # TODO 4: quantity should be a number. pd.to_numeric(raw["quantity"], errors="coerce") turns
    #         anything unreadable into an empty cell. Return how many cells became empty.
    return None      # <- your code here


def impossible_prices():
    # TODO 5: return the rows where unit_price is above 7.50.
    return None      # <- your code here


miss = step(1, "Missing values", missing_report, lambda s: 6 < s["wait_minutes"] < 9, ".isna().mean() * 100")
print(miss.round(1).to_string(), "\n")
dup = step(2, "Duplicates", count_duplicates, lambda n: n == 18, "Sum the True values.")
print(step(3, "City spellings", city_spellings, lambda s: len(s) == 6, 'raw["city"].value_counts()').to_string(), "\n")
bad_q = step(4, "Quantities that are not numbers", not_a_number, lambda n: n >= 7, 'errors="coerce"')
bad_p = step(5, "Impossible prices", impossible_prices, lambda d: d["unit_price"].min() > 7.5 and len(d) >= 6, "A filter, like Week 2.")
print(bad_p.to_string(index=False))

print(f"""
CASE FILE
  rows received        : {len(raw)}
  exact duplicates     : {dup}
  unreadable quantities: {bad_q}
  impossible prices    : {len(bad_p)}

TODO 6 (discuss): look at one impossible price. What did it probably mean to say?
       Which of these problems would nobody notice from the average alone?""")
