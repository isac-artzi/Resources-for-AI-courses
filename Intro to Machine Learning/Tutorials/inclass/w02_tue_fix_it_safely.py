"""
Topic 1 - Week 2 Tuesday
Fix it safely: UPDATE and DELETE without regrets

Work in pairs, 20-30 minutes. Fill in each TODO from top to bottom, save, and run again.
The file checks your work and stops at the first TODO that is not finished.

Install once:  pip install pandas numpy matplotlib scikit-learn
Run:           python w02_tue_fix_it_safely.py

Saguaro Coffee is a fictional company; all data is synthetic.   Created by Isac Artzi
"""
# --- course data kit: uses saguaro_data.py from this folder, or downloads it once ---
try:
    import saguaro_data
except ModuleNotFoundError:
    import urllib.request
    urllib.request.urlretrieve("https://raw.githubusercontent.com/isac-artzi/Resources-for-AI-courses/main/Intro%20to%20Machine%20Learning/Tutorials/inclass/saguaro_data.py", "saguaro_data.py")
    import saguaro_data
from saguaro_data import step, build_db

con = build_db()
# Three things went wrong at the Tempe shop this morning:
con.execute("UPDATE products SET product_name = 'Mufin' WHERE product_id = 7")          # a typo
con.execute("INSERT INTO orders VALUES (9001, '2026-03-05', 1, 2, 1, 1)")               # a test order
con.execute("INSERT INTO orders VALUES (9002, '2026-03-05', 1, 2, 1, 1)")               # another test order
con.commit()

# THE SAFETY HABIT:  1) SELECT with your WHERE   2) look at the rows   3) reuse the SAME WHERE to change them


def look_first():
    # TODO 1: SELECT the misspelled product. Return the rows (there should be exactly one).
    return None      # <- your code here


def fix_typo():
    # TODO 2: UPDATE products SET product_name = 'Muffin' with the same WHERE.
    #         con.execute(...) gives back a cursor; its .rowcount says how many rows changed. Return it.
    return None      # <- your code here


def remove_test_orders():
    # TODO 3: the two test orders have order_id of 9000 or more. DELETE them and return the rowcount.
    return None      # <- your code here


def price_rise():
    # TODO 4: raise every Tea price by 25 cents (price = price + 0.25). Return the rowcount.
    return None      # <- your code here


def disaster_and_rescue():
    """What happens when somebody forgets the WHERE?"""
    con.commit()                                              # save point: everything so far is good
    n = con.execute("DELETE FROM orders").rowcount            # oops
    print(f"        ...someone just deleted {n} orders. Nothing is saved until commit().")
    # TODO 5: undo it with con.rollback(), then return the number of rows in orders.
    return None      # <- your code here


print(step(1, "Look before you change", look_first, lambda r: len(r) == 1, "Text goes in single quotes."))
step(2, "Fix the typo", fix_typo, lambda r: r == 1, "If more than 1 row changed, your WHERE is too wide.")
step(3, "Remove test orders", remove_test_orders, lambda r: r == 2, "WHERE order_id >= 9000")
step(4, "Raise tea prices", price_rise, lambda r: r == 2, "There are two teas on the menu.")
left = step(5, "Undo a disaster", disaster_and_rescue, lambda r: r == 500, "rollback() returns to the last commit().")
con.commit()
print(f"\nThe database is healthy again: {left} orders, and the teas now cost:")
for row in con.execute("SELECT product_name, price FROM products WHERE category = 'Tea'"):
    print("  ", row)
