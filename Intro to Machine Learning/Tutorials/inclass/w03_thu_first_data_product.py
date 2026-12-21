"""
Topic 1 - Week 3 Thursday
Ship it: your first data product (Streamlit)

Work in pairs, 20-30 minutes. Fill in each TODO from top to bottom, save, and run again.
The file checks your work and stops at the first TODO that is not finished.

Install once:  pip install pandas numpy matplotlib scikit-learn streamlit
Run:           streamlit run w03_thu_first_data_product.py

Saguaro Coffee is a fictional company; all data is synthetic.   Created by Isac Artzi
"""
# RUN THIS ONE DIFFERENTLY:   streamlit run w03_thu_first_data_product.py
from datetime import date
from pathlib import Path
import pandas as pd
import streamlit as st
# --- course data kit: uses saguaro_data.py from this folder, or downloads it once ---
try:
    import saguaro_data
except ModuleNotFoundError:
    import urllib.request
    urllib.request.urlretrieve("https://raw.githubusercontent.com/isac-artzi/Resources-for-AI-courses/main/Intro%20to%20Machine%20Learning/Tutorials/inclass/saguaro_data.py", "saguaro_data.py")
    import saguaro_data
from saguaro_data import build_db

st.title("Saguaro Coffee: sales explorer")
con = build_db()

# ---- 1. READ: SQLite -> pandas -----------------------------------------------------------
orders = pd.read_sql("SELECT * FROM orders", con)
products = pd.read_sql("SELECT * FROM products", con)
shops = pd.read_sql("SELECT * FROM shops", con)
sales = orders.merge(products, on="product_id").merge(shops, on="shop_id")
sales["revenue"] = sales["quantity"] * sales["price"]

# ---- 2. CHOOSE: let the user ask the question --------------------------------------------
# TODO 1: replace "Downtown" with a drop-down of shop names:
#         st.selectbox("Choose a shop", sorted(sales["shop_name"].unique()))
shop = "Downtown"      # <- your code here

# TODO 2: keep only the rows of the chosen shop (last Thursday's filter).
one_shop = sales      # <- your code here

# ---- 3. SHOW: a number, a picture, a sentence ---------------------------------------------
st.metric("Total revenue", f"${one_shop['revenue'].sum():,.2f}")

# TODO 3: total the revenue per product_name with groupby (Tuesday's pattern).
by_product = None      # <- your code here
if by_product is None:
    st.info("TODO 3 is not finished yet: the chart will appear here.")
else:
    st.bar_chart(by_product)
    # TODO 4: finish the sentence a shop manager would want to read. Use shop and by_product.index[0].
    st.write("...")      # <- your code here

    # ---- 4. KEEP: derived data goes to a dated CSV, so anyone can check it ----------------
    # TODO 5: write by_product to the path below with .to_csv(path)
    path = Path(f"derived_{shop.replace(' ', '_')}_{date.today():%Y%m%d}.csv")
    pass      # <- your code here
    st.caption(f"Saved to {path}" if path.exists() else "TODO 5: not saved yet")
