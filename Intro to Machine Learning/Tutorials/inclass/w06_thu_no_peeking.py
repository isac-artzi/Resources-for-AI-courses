"""
Topic 3 - Week 6 Thursday
No peeking: why time data must be split in order

Work in pairs, 20-30 minutes. Fill in each TODO from top to bottom, save, and run again.
The file checks your work and stops at the first TODO that is not finished.

Install once:  pip install pandas numpy matplotlib scikit-learn
Run:           python w06_thu_no_peeking.py

Saguaro Coffee is a fictional company; all data is synthetic.   Created by Isac Artzi
"""
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error
from sklearn.model_selection import train_test_split
# --- course data kit: uses saguaro_data.py from this folder, or downloads it once ---
try:
    import saguaro_data
except ModuleNotFoundError:
    import urllib.request
    urllib.request.urlretrieve("https://raw.githubusercontent.com/isac-artzi/Resources-for-AI-courses/main/Intro%20to%20Machine%20Learning/Tutorials/inclass/saguaro_data.py", "saguaro_data.py")
    import saguaro_data
from saguaro_data import step, daily_sales

d = daily_sales().reset_index(drop=True)
d["day_number"] = d.index
FEATURES = ["day_number", "temp_f", "weekend", "promo"]


def random_split(d):
    """Shuffle all days and hide 20% of them. (Written for you.)"""
    return train_test_split(d, test_size=0.2, random_state=42)


def time_split(d):
    # TODO 1: sort by date, then return (first 80% of rows, last 20% of rows).
    #         cut = int(len(d) * 0.8)   and   d.iloc[:cut] , d.iloc[cut:]
    return None      # <- your code here


def score(train, test):
    # TODO 2: fit LinearRegression on train[FEATURES] and train["sales"], predict test[FEATURES],
    #         and return a dictionary with "r2" and "rmse".
    #         r2 = r2_score(actual, predicted)     rmse = np.sqrt(mean_squared_error(actual, predicted))
    return None      # <- your code here


def leaked_days(train, test):
    # TODO 3: how many TRAINING days come after the first TEST day? That is "seeing the future".
    #         (train["date"] > test["date"].min()).sum()
    return None      # <- your code here


tr, te = step(1, "Split by time", lambda: time_split(d), lambda r: len(r[1]) == 146 and r[0]["date"].max() < r[1]["date"].min(), "iloc slices rows by position.")
rtr, rte = random_split(d)
honest = step(2, "Score a model", lambda: score(tr, te), lambda r: r["rmse"] > 0 and r["r2"] <= 1, "fit on train, predict on test")
flattering = score(rtr, rte)
step(3, "Count the leaks", lambda: leaked_days(rtr, rte), lambda n: n > 500, "Compare dates.")

print(f"""
                      R2      typical miss     training days from the future
  random split     {flattering['r2']:6.2f}      ${flattering['rmse']:6.0f}          {leaked_days(rtr, rte)}
  split by time    {honest['r2']:6.2f}      ${honest['rmse']:6.0f}          {leaked_days(tr, te)}

Same data, same model, two very different stories. On day 430 a new shop opened and sales
started to climb faster. Only one of these splits asked the model to face that surprise.

TODO 4 (write 2-3 sentences): the owner will use this model for NEXT month.
       Which row do you show her, and what would go wrong if you showed the other one?""")
