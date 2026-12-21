"""
Topic 2 - Week 5 Tuesday
The data contract: rules a computer can enforce

Work in pairs, 20-30 minutes. Fill in each TODO from top to bottom, save, and run again.
The file checks your work and stops at the first TODO that is not finished.

Install once:  pip install pandas numpy matplotlib scikit-learn pandera
Run:           python w05_tue_data_contract.py

Saguaro Coffee is a fictional company; all data is synthetic.   Created by Isac Artzi
"""
import pandas as pd
import pandera.pandas as pa            # first time only:  pip install pandera
# --- course data kit: uses saguaro_data.py from this folder, or downloads it once ---
try:
    import saguaro_data
except ModuleNotFoundError:
    import urllib.request
    urllib.request.urlretrieve("https://raw.githubusercontent.com/isac-artzi/Resources-for-AI-courses/main/Intro%20to%20Machine%20Learning/Tutorials/inclass/saguaro_data.py", "saguaro_data.py")
    import saguaro_data
from saguaro_data import step, messy_sales

raw = messy_sales()
raw["quantity"] = pd.to_numeric(raw["quantity"], errors="coerce")

CITIES = ["Phoenix", "Tempe", "Mesa", "Glendale"]


def contract():
    # A contract says what GOOD data looks like. The first rule is written for you.
    rules = {"sale_id": pa.Column(int, unique=True)}

    # TODO 1: city must be one of CITIES        ->  pa.Column(str, pa.Check.isin(CITIES))
    rules["city"] = None      # <- your code here

    # TODO 2: unit_price must be a float between 1.00 and 7.50   ->  pa.Check.in_range(low, high)
    rules["unit_price"] = None      # <- your code here

    # TODO 3: quantity must be a float of at least 1             ->  pa.Check.ge(1)
    rules["quantity"] = None      # <- your code here

    # TODO 4: wait_minutes is a float that MAY be empty (nullable=True) but never negative
    rules["wait_minutes"] = None      # <- your code here
    return None if any(v is None for v in rules.values()) else pa.DataFrameSchema(rules)


def violations(df, schema):
    """Collect every broken rule instead of stopping at the first one."""
    try:
        schema.validate(df, lazy=True)
        return pd.Series(dtype=int)
    except pa.errors.SchemaErrors as e:
        return e.failure_cases.groupby(["column", "check"]).size()


def clean(df):
    # TODO 5: use last Thursday's decisions to make the data pass. In order:
    #         drop duplicates, fix city text, repair prices, drop rows with no quantity.
    return None      # <- your code here


schema = step("1-4", "Write the contract", contract, hint="All four rules must be filled in.")
before = violations(raw, schema)
print("\nBEFORE cleaning, broken rules:\n" + before.to_string(), "\n")
good = step(5, "Clean the data", lambda: clean(raw), lambda d: len(violations(d, schema)) == 0,
            "Print violations(clean(raw), schema) to see which rule still fails.")
print(f"AFTER cleaning: 0 broken rules, {len(good)} rows kept out of {len(raw)}")
print("\nTalk about it: we DROPPED rows with an unreadable quantity but KEPT rows with no wait time. Why?")
