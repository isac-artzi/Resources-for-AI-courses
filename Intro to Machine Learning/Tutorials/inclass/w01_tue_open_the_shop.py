"""
Topic 1 - Week 1 Tuesday
Open the shop: build your first database

Work in pairs, 20-30 minutes. Fill in each TODO from top to bottom, save, and run again.
The file checks your work and stops at the first TODO that is not finished.

Install once:  pip install pandas numpy matplotlib scikit-learn
Run:           python w01_tue_open_the_shop.py

Saguaro Coffee is a fictional company; all data is synthetic.   Created by Isac Artzi
"""
import sqlite3
# --- course data kit: uses saguaro_data.py from this folder, or downloads it once ---
try:
    import saguaro_data
except ModuleNotFoundError:
    import urllib.request
    urllib.request.urlretrieve("https://raw.githubusercontent.com/isac-artzi/Resources-for-AI-courses/main/Intro%20to%20Machine%20Learning/Tutorials/inclass/saguaro_data.py", "saguaro_data.py")
    import saguaro_data
from saguaro_data import step, SHOPS, PRODUCTS

con = sqlite3.connect("saguaro.sqlite")


def create_tables():
    """Start clean every time, so running this file twice gives the same result."""
    con.execute("DROP TABLE IF EXISTS shops")
    con.execute("DROP TABLE IF EXISTS products")
    con.execute("CREATE TABLE shops (shop_id INTEGER PRIMARY KEY, shop_name TEXT, city TEXT)")
    # TODO 1: create the products table with four columns:
    #         product_id (INTEGER PRIMARY KEY), product_name (TEXT), category (TEXT), price (REAL)
    return None      # <- your code here


def insert_shops():
    # TODO 2: insert all four rows of SHOPS. The ? marks are safe placeholders for values.
    #         Pattern:  con.executemany("INSERT INTO shops VALUES (?, ?, ?)", SHOPS)
    return None      # <- your code here


def insert_products():
    # TODO 3: do the same for PRODUCTS. How many ? marks do you need this time?
    #         Commit, then return the number of rows in the table.
    return None      # <- your code here


def menu():
    # TODO 4: read every product name and price back out, and return the list of rows.
    #         Pattern:  con.execute("SELECT ... FROM ...").fetchall()
    return None      # <- your code here


step(1, "Create the tables", create_tables, hint="Copy the shops line and change the names and types.")
step(2, "Insert the shops", insert_shops, lambda r: r == 4, "Return the COUNT(*) after you commit.")
step(3, "Insert the products", insert_products, lambda r: r == 10, "One ? per column.")
rows = step(4, "Read the menu", menu, lambda r: len(r) == 10 and len(r[0]) == 2, "SELECT two columns, not *.")

print("\nSAGUARO COFFEE MENU")
for name, price in rows:
    print(f"  {name:<24} ${price:.2f}")

# TODO 5 (experiment, no code to submit): insert a second shop with shop_id 1.
#        Read the error out loud to your partner. What is the primary key protecting you from?
