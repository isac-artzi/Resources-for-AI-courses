"""
Saguaro Coffee data kit - used by every in-class activity in the course.
Saguaro Coffee is a FICTIONAL four-shop chain. All data here is synthetic and is
generated from fixed random seeds, so everyone in the room gets identical numbers.

You do not need to edit this file. Keep it in the same folder as your activity.
Created by Isac Artzi
"""
import sys
import numpy as np
import pandas as pd


# ---------------------------------------------------------------- progress checker
def step(n, name, fn, check=None, hint=""):
    """Run one TODO. Stop politely at the first one that is not finished yet."""
    try:
        result = fn()
    except Exception as err:                       # show the error, but keep it short
        print(f"[ERROR] TODO {n} - {name}\n        {type(err).__name__}: {err}")
        print(f"        Hint: {hint}" if hint else "")
        sys.exit(0)
    if result is None:
        print(f"[ TODO ] TODO {n} - {name}: not done yet. Fill it in, save, run again.")
        print(f"        Hint: {hint}" if hint else "")
        sys.exit(0)
    if check is not None and not bool(check(result)):
        print(f"[CHECK] TODO {n} - {name}: it runs, but the result is not what we expect.")
        print(f"        You got: {str(result)[:300]}")
        print(f"        Hint: {hint}" if hint else "")
        sys.exit(0)
    print(f"[ OK ] TODO {n} - {name}")
    return result


# ---------------------------------------------------------------- the business tables
SHOPS = [(1, "Downtown", "Phoenix"), (2, "Mill Avenue", "Tempe"),
         (3, "Main Street", "Mesa"), (4, "Old Towne", "Glendale")]
PRODUCTS = [(1, "Drip Coffee", "Coffee", 3.00), (2, "Latte", "Coffee", 4.75),
            (3, "Cold Brew", "Coffee", 4.50), (4, "Mocha", "Coffee", 5.25),
            (5, "Green Tea", "Tea", 3.25), (6, "Chai", "Tea", 4.50),
            (7, "Muffin", "Bakery", 3.50), (8, "Bagel", "Bakery", 3.75),
            (9, "Breakfast Burrito", "Food", 7.50), (10, "Prickly Pear Lemonade", "Cold Drinks", 4.25)]
_NAMES = ("Ana Ben Carla Diego Elena Farid Grace Hugo Iris Jamal Kira Liam Maya Noah "
          "Olga Pedro Quinn Rosa Sam Tara").split()


def shops():
    return pd.DataFrame(SHOPS, columns=["shop_id", "shop_name", "city"])


def products():
    return pd.DataFrame(PRODUCTS, columns=["product_id", "product_name", "category", "price"])


def customers(n=60):
    r = np.random.default_rng(1)
    return pd.DataFrame({"customer_id": range(1, n + 1),
                         "first_name": [_NAMES[i % 20] for i in range(n)],
                         "home_shop_id": r.integers(1, 5, n),
                         "joined_year": r.integers(2021, 2027, n)})


def orders(n=500):
    """Customers 56-60 joined but never ordered (that matters in Week 3)."""
    r = np.random.default_rng(2)
    p = np.array([.2, .17, .15, .08, .05, .08, .1, .06, .06, .05])
    days = pd.to_datetime("2026-01-05") + pd.to_timedelta(np.sort(r.integers(0, 60, n)), unit="D")
    return pd.DataFrame({"order_id": range(1, n + 1), "order_date": days.strftime("%Y-%m-%d"),
                         "customer_id": r.integers(1, 56, n), "shop_id": r.choice([1, 2, 3, 4], n, p=[.4, .3, .18, .12]),
                         "product_id": r.choice(range(1, 11), n, p=p / p.sum()),
                         "quantity": r.choice([1, 2, 3, 4], n, p=[.62, .25, .09, .04])})


def build_db(path="saguaro.sqlite"):
    """The finished Week 1 database, so nobody is blocked if they missed a class."""
    import sqlite3
    con = sqlite3.connect(path)
    for name, df in [("shops", shops()), ("products", products()),
                     ("customers", customers()), ("orders", orders())]:
        df.to_sql(name, con, if_exists="replace", index=False)
    con.commit()
    return con


# ---------------------------------------------------------------- Topic 2: the messy export
def messy_sales():
    r = np.random.default_rng(3)
    n = 400
    city = r.choice(["Phoenix", "Tempe", "Mesa", "Glendale"], n, p=[.4, .3, .18, .12]).astype(object)
    price = r.choice([3.0, 3.5, 4.5, 4.75, 5.25, 7.5], n)
    df = pd.DataFrame({"sale_id": range(1, n + 1),
                       "sale_date": (pd.to_datetime("2026-02-01") + pd.to_timedelta(r.integers(0, 28, n), unit="D")).strftime("%Y-%m-%d"),
                       "city": city, "unit_price": price, "quantity": r.choice([1, 2, 3], n, p=[.7, .22, .08]).astype(float),
                       "wait_minutes": np.round(r.gamma(4, 1.1, n), 1)})
    df.loc[r.choice(n, 24, replace=False), "city"] = "tempe "
    df.loc[r.choice(n, 14, replace=False), "city"] = "PHOENIX"
    bad = r.choice(n, 6, replace=False)
    df.loc[bad, "unit_price"] = df.loc[bad, "unit_price"] * 100        # cents typed as dollars
    df.loc[r.choice(n, 32, replace=False), "wait_minutes"] = np.nan
    df.loc[r.choice(n, 5, replace=False), "wait_minutes"] = [95, 120, 88, 140, 101]
    df["quantity"] = df["quantity"].astype(int).astype(str)
    df.loc[r.choice(n, 7, replace=False), "quantity"] = "two"
    return pd.concat([df, df.sample(18, random_state=4)], ignore_index=True)


# ---------------------------------------------------------------- Topic 3: daily sales
def daily_sales(days=730):
    r = np.random.default_rng(5)
    t = np.arange(days)
    date = pd.date_range("2025-01-01", periods=days)
    temp = 75 + 19 * np.sin(2 * np.pi * (t - 105) / 365) + r.normal(0, 4, days)
    weekend = (date.dayofweek >= 5).astype(int)
    promo = (r.random(days) < .15).astype(int)
    growth = np.where(t < 430, .35 * t, .35 * 430 + 1.15 * (t - 430))   # a new shop opens
    sales = 620 + growth + 4.2 * (temp - 75) + 135 * weekend + 110 * promo + r.normal(0, 42, days)
    return pd.DataFrame({"date": date, "temp_f": temp.round(1), "weekend": weekend, "promo": promo,
                         "staff_shirts": r.integers(1, 6, days), "sales": sales.round(2)})


# ---------------------------------------------------------------- Topic 4: customer inbox
def messages(n=900):
    r = np.random.default_rng(6)
    ham = ("order pickup latte morning meeting team catering invoice receipt store hours thanks parking question "
           "birthday refund wrong drink card schedule shift manager supplier beans delivery tomorrow friday lunch").split()
    spam = ("free winner prize claim urgent click offer cash bonus guaranteed limited money credit loan casino "
            "congratulations selected account verify password gift crypto investment").split()
    both = "you your please now today card gift free offer account time new money order prize urgent the we a for".split()
    rows = []
    for _ in range(n):
        s = r.random() < .3
        mix = r.uniform(.1, .6) if s else r.uniform(.45, .9)
        main, k = (spam if s else ham), r.integers(7, 15)
        w = [r.choice(main) if r.random() < mix else r.choice(both) for _ in range(k)]
        if s and r.random() < .13:
            w = [r.choice(ham) if r.random() < .75 else r.choice(both) for _ in range(k)]   # disguised spam
        if not s and r.random() < .05:
            w += list(r.choice(spam, 4))                                                    # real mail that looks spammy
        rows.append((" ".join(w), "spam" if s else "ham"))
    return pd.DataFrame(rows, columns=["text", "label"])


# ---------------------------------------------------------------- Topics 5, 6, 7: loyalty members
def loyalty(n=1200):
    r = np.random.default_rng(7)
    g = r.choice(3, n, p=[.4, .33, .27])     # three hidden habits - the data never tells you this
    visits = np.clip(r.normal(np.array([18, 4, 9])[g], [2.6, 1.3, 2.1][0] * np.array([1, .5, .8])[g]), 1, 30)
    spend = np.clip(r.normal(np.array([5.2, 17.5, 9.0])[g], np.array([1.1, 3.0, 1.6])[g]), 2.5, 40)
    morning = np.clip(r.normal(np.array([.85, .42, .18])[g], .09), 0, 1)
    items = np.clip(r.normal(np.array([1.2, 3.4, 1.9])[g], np.array([.2, .6, .35])[g]), 1, 8)
    months = r.integers(1, 48, n)
    income = np.exp(r.normal(np.log(56000), .45, n))
    last = np.clip(r.exponential(30 / visits * 1.6), 0, 60)
    drift = r.random(n) < .24
    last = np.where(drift, np.clip(last + r.normal(16, 6, n), 0, 75), last)
    # leaving depends on absence RELATIVE to the usual rhythm - a ratio (Topic 7 uses this)
    rel = last * visits / 30
    z = -3.3 + .62 * np.clip(rel, 0, 9) + .02 * last - .02 * months + .9 * (spend * visits < 38)
    left = (r.random(n) < 1 / (1 + np.exp(-z))).astype(int)
    return pd.DataFrame({"member_id": range(1, n + 1), "visits_per_month": visits.round(1),
                         "avg_spend": spend.round(2), "morning_share": morning.round(2),
                         "items_per_order": items.round(1), "months_member": months,
                         "days_since_visit": last.round(0).astype(int), "est_income": income.round(-2).astype(int),
                         "home_city": r.choice(["Phoenix", "Tempe", "Mesa", "Glendale"], n), "left": left})


def baskets(n=600):
    """One row per receipt, one True/False column per product."""
    r = np.random.default_rng(8)
    d = {"Drip Coffee": r.random(n) < .45, "Latte": r.random(n) < .3}
    d["Muffin"] = r.random(n) < np.where(d["Latte"], .48, .16)
    d["Bagel"] = r.random(n) < np.where(d["Drip Coffee"], .3, .14)
    d["Breakfast Burrito"] = r.random(n) < .12
    d["Cold Brew"] = r.random(n) < np.where(d["Breakfast Burrito"], .5, .17)
    d["Napkins"] = r.random(n) < .92
    return pd.DataFrame(d)
