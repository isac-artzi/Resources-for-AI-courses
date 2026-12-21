"""
Topic 1 - Week 3 Tuesday
Merge the story: joining tables in pandas

Work in pairs, 20-30 minutes. Fill in each TODO from top to bottom, save, and run again.
The file checks your work and stops at the first TODO that is not finished.

Install once:  pip install pandas numpy matplotlib scikit-learn
Run:           python w03_tue_merge_the_story.py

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
shops, products, customers, orders = (pd.read_sql(f"SELECT * FROM {t}", con)
                                      for t in ["shops", "products", "customers", "orders"])


def add_prices():
    # TODO 1: attach product details to every order. The shared key is "product_id".
    #         Pattern:  left_table.merge(right_table, on="key", how="inner")
    return None      # <- your code here


def add_revenue(sales):
    # TODO 2: add a column  revenue = quantity * price  and return the table.
    return None      # <- your code here


def revenue_by_shop(sales):
    # TODO 3: merge in the shops table, then total the revenue per shop_name, largest first.
    #         Pattern:  df.groupby("name")["number"].sum().sort_values(ascending=False)
    return None      # <- your code here


def orders_per_customer(how):
    # TODO 4: merge customers with orders on "customer_id", using the `how` that was passed in.
    #         Then count orders per customer:  .groupby("customer_id")["order_id"].count()
    return None      # <- your code here


sales = step(1, "Attach prices", add_prices, lambda d: len(d) == 500 and "price" in d, "Start from orders.")
sales = step(2, "Compute revenue", lambda: add_revenue(sales), lambda d: "revenue" in d and d["revenue"].min() >= 3, "Multiply two columns.")
print(step(3, "Revenue by shop", lambda: revenue_by_shop(sales), lambda s: s.index[0] == "Downtown" and len(s) == 4,
           "Merge shops first so you can group by a name, not a number.").round(2).to_string(), "\n")
inner = step(4, "Count orders per customer", lambda: orders_per_customer("inner"), lambda s: s.min() >= 1, "Pass how=how into merge.")
left = orders_per_customer("left")

print(f"""
Same question, two answers: "How many orders does a typical customer place?"
   inner join: {len(inner)} customers, average {inner.mean():.2f} orders
   left join : {len(left)} customers, average {left.mean():.2f} orders, {(left == 0).sum()} customers with ZERO orders

TODO 5 (write 2 sentences): which customers disappeared in the inner join?
       The owner wants to know if the welcome coupon works. Which join misleads her?""")
