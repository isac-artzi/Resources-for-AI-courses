"""
Topic 7 - Week 15 Tuesday
The real DVC: reproduce anything, any time

Work in pairs, 20-30 minutes. Fill in each TODO from top to bottom, save, and run again.
The file checks your work and stops at the first TODO that is not finished.

Install once:  pip install pandas numpy matplotlib scikit-learn dvc
Run:           python w15_tue_the_real_dvc.py

Saguaro Coffee is a fictional company; all data is synthetic.   Created by Isac Artzi
"""
# This file builds a small project folder called saguaro_v2. Then YOU work in the terminal. Needs Git.
from pathlib import Path
# --- course data kit: uses saguaro_data.py from this folder, or downloads it once ---
try:
    import saguaro_data
except ModuleNotFoundError:
    import urllib.request
    urllib.request.urlretrieve("https://raw.githubusercontent.com/isac-artzi/Resources-for-AI-courses/main/Intro%20to%20Machine%20Learning/Tutorials/inclass/saguaro_data.py", "saguaro_data.py")
    import saguaro_data
from saguaro_data import loyalty

P = Path("saguaro_v2"); (P / "src").mkdir(parents=True, exist_ok=True); (P / "data").mkdir(exist_ok=True)
loyalty().to_csv(P / "data" / "raw.csv", index=False)
(P / "params.yaml").write_text("use_ratio: false\nC: 1.0\n")

(P / "src" / "prepare.py").write_text('''import pandas as pd
pd.read_csv("data/raw.csv").drop_duplicates().to_csv("data/clean.csv", index=False)
print("prepare: done")
''')
(P / "src" / "featurize.py").write_text('''import pandas as pd, yaml
p = yaml.safe_load(open("params.yaml"))
d = pd.read_csv("data/clean.csv")
if p["use_ratio"]:
    d["missed_visits"] = d["days_since_visit"] * d["visits_per_month"] / 30
d.drop(columns=["member_id", "home_city"]).to_csv("data/features.csv", index=False)
print("featurize: use_ratio =", p["use_ratio"])
''')
(P / "src" / "train.py").write_text('''import json, pickle, pandas as pd, yaml
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
p = yaml.safe_load(open("params.yaml")); d = pd.read_csv("data/features.csv")
X, y = d.drop(columns="left"), d["left"]
m = make_pipeline(StandardScaler(), LogisticRegression(C=p["C"], max_iter=1000)).fit(X[:900], y[:900])
pickle.dump(m, open("model.pkl", "wb"))
json.dump({"auc": round(roc_auc_score(y[900:], m.predict_proba(X[900:])[:, 1]), 3)}, open("metrics.json", "w"))
print("train:", open("metrics.json").read())
''')

# TODO 1: finish the pipeline description. `prepare` is written for you.
#         featurize: cmd python src/featurize.py | deps src/featurize.py, data/clean.csv | params use_ratio | outs data/features.csv
#         train:     cmd python src/train.py     | deps src/train.py, data/features.csv  | params C | outs model.pkl
#                    metrics:  - metrics.json: {cache: false}
(P / "dvc.yaml").write_text('''stages:
  prepare:
    cmd: python src/prepare.py
    deps: [src/prepare.py, data/raw.csv]
    outs: [data/clean.csv]
      # <- your code here
''')

done = "featurize:" in (P / "dvc.yaml").read_text() and "train:" in (P / "dvc.yaml").read_text()
print("[ OK ] TODO 1 - dvc.yaml describes three stages" if done else
      "[ TODO ] TODO 1 - dvc.yaml has only one stage. Add featurize and train, then run this file again.")
print("""
Now type these commands one at a time, and say what each one does before you press Enter.

TODO 2   cd saguaro_v2
         git init
         dvc init
         dvc add data/raw.csv          <- DVC keeps the data, Git keeps a tiny receipt
         dvc repro                     <- runs prepare, featurize, train
         git add .
         git commit -m "v1 baseline"

TODO 3   dvc repro                     <- run it again. What happened? Why?

TODO 4   open params.yaml, change  use_ratio: false  to  use_ratio: true  and save
         dvc repro                     <- which stage was skipped?
         dvc metrics diff              <- did the metric move?
         git commit -am "v2 ratio feature"

TODO 5   git checkout HEAD~1           <- go back in time
         dvc checkout                  <- the data and the model go back too
         type metrics.json             <- (cat metrics.json on a Mac) the old score is back
         git checkout -                <- return to v2
         dvc checkout

Deliverable: a screenshot of `dvc metrics diff`, and one sentence for each TODO.""")
