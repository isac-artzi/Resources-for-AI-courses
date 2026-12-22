"""
Topic 1 - Week 2 Friday
Three clouds on one laptop: a rehearsal for Regress-It

Work in pairs, 25-30 minutes. Fill in each TODO from top to bottom, save, and run again.
The file checks your work and stops at the first TODO that is not finished.
Three parts, as in the assignment: a DATABASE that remembers, a SERVICE that thinks, a PAGE that asks.

Install once:  pip install pandas numpy pydantic
Run:           python w02_fri_three_clouds_on_one_laptop.py

Saguaro Coffee is a fictional company; all data is synthetic.   Created by Isac Artzi
"""
import json
import sqlite3
import numpy as np
from pydantic import BaseModel, Field, ValidationError
# --- course data kit (the same one you used in AIT-104): from this folder, or downloaded once ---
try:
    import saguaro_data
except ModuleNotFoundError:
    import urllib.request
    urllib.request.urlretrieve("https://raw.githubusercontent.com/isac-artzi/Resources-for-AI-courses/main/Intro%20to%20Machine%20Learning/Tutorials/inclass/saguaro_data.py", "saguaro_data.py")
    import saguaro_data
from saguaro_data import step, daily_sales

# ------------------------------------------------------------------ cloud 3: the database (Supabase later)
db = sqlite3.connect(":memory:")
db.execute("CREATE TABLE runs (id INTEGER PRIMARY KEY, lr REAL, epochs INTEGER, mse REAL, r2 REAL, weights_json TEXT)")


def save_run(lr, epochs, mse, r2, weights):
    # TODO 1: insert one row, with ? placeholders (AIT-104, Week 2), and return the new id: cur.lastrowid
    #         INSERT INTO runs (lr, epochs, mse, r2, weights_json) VALUES (?, ?, ?, ?, ?)
    #         weights is a dictionary, so store json.dumps(weights)
    cur = None      # <- your code here
    return None      # <- your code here


# ------------------------------------------------------------------ cloud 2: the service (FastAPI later)
class TrainRequest(BaseModel):
    lr: float = Field(gt=0, le=2)
    # TODO 2: add a line for epochs: an int, at least 1 and at most 5000.   Hint: Field(ge=..., le=...)


d = daily_sales().iloc[:400]
x = ((d["temp_f"] - d["temp_f"].mean()) / d["temp_f"].std()).to_numpy(); y = (d["sales"] / 100).to_numpy()
rng = np.random.default_rng(0); order = rng.permutation(len(x)); cut = int(.8 * len(x))
train, test = order[:cut], order[cut:]


def scores(w, b, rows):
    """MSE and R squared on the rows you give it."""
    miss = b + w * x[rows] - y[rows]
    # TODO 3: return (mse, r2), with mse = np.mean(miss ** 2) and r2 = 1 - mse / np.var(y[rows])
    return None      # <- your code here


def post_train(body):
    """POST /train: check the request, train, save the run, answer with JSON."""
    try:
        req = TrainRequest(**body)
    except ValidationError as err:
        return 422, {"detail": err.errors()[0]["msg"], "field": str(err.errors()[0]["loc"][0])}
    w = b = 0.0
    for _ in range(req.epochs):
        miss = b + w * x[train] - y[train]
        w, b = w - req.lr * np.mean(2 * miss * x[train]), b - req.lr * np.mean(2 * miss)
    # TODO 4: score on the TEST rows, save the run, and return  200, {"run_id": ..., "mse": ..., "r2": ...}
    return None      # <- your code here


# ------------------------------------------------------------------ cloud 1: the page (Streamlit later)
step(1, "Remember a run", lambda: save_run(.1, 1, 9.9, 0.0, {"w": 0, "b": 0}), lambda i: i == 1, "execute(sql, (values, in, order)), then lastrowid")
step(2, "Refuse nonsense", lambda: None if "epochs" not in TrainRequest.model_fields else [m.__class__.__name__ for m in TrainRequest.model_fields["epochs"].metadata],
     lambda m: set(m) == {"Ge", "Le"}, "epochs: int = Field(ge=1, le=5000)")
step(3, "Honest scores", lambda: scores(0.0, float(y[test].mean()), test), lambda r: abs(r[1]) < 1e-9, "Always predicting the average must give R squared 0.")
step(4, "The whole trip", lambda: post_train({"lr": .1, "epochs": 100}), lambda r: r[0] == 200 and r[1]["run_id"] == 2 and r[1]["r2"] > 0, "scores, then save_run, then return a pair.")

print("\n  The page sends requests. It never sees the model or the SQL.\n")
for body in ({"lr": .01, "epochs": 100}, {"lr": .1, "epochs": 100}, {"lr": .1, "epochs": 0}, {"lr": "fast", "epochs": 10}):
    print(f"  POST /train {json.dumps(body):<34} -> {post_train(body)}")
print("\n  Run history (the database remembers, even if the page is closed):")
for r in db.execute("SELECT id, lr, epochs, ROUND(mse, 3), ROUND(r2, 3) FROM runs ORDER BY r2 DESC"):
    print("   ", r)
print("\nTODO 5 (write 2 or 3 sentences): a bug is reported: 'the page shows a wrong R squared'. In which of the three parts do you look first, and why?")
