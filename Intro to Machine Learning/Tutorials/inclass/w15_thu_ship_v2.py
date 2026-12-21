"""
Topic 7 - Week 15 Thursday
Ship v2: the whole course in one app

Work in pairs, 20-30 minutes. Fill in each TODO from top to bottom, save, and run again.
The file checks your work and stops at the first TODO that is not finished.

Install once:  pip install pandas numpy matplotlib scikit-learn streamlit
Run:           streamlit run w15_thu_ship_v2.py

Saguaro Coffee is a fictional company; all data is synthetic.   Created by Isac Artzi
"""
# RUN WITH:   streamlit run w15_thu_ship_v2.py
import pickle
from pathlib import Path
import pandas as pd
import streamlit as st
from sklearn.metrics import roc_auc_score
from sklearn.tree import DecisionTreeClassifier
# --- course data kit: uses saguaro_data.py from this folder, or downloads it once ---
try:
    import saguaro_data
except ModuleNotFoundError:
    import urllib.request
    urllib.request.urlretrieve("https://raw.githubusercontent.com/isac-artzi/Resources-for-AI-courses/main/Intro%20to%20Machine%20Learning/Tutorials/inclass/saguaro_data.py", "saguaro_data.py")
    import saguaro_data
from saguaro_data import loyalty

FEATURES = ["visits_per_month", "avg_spend", "days_since_visit", "months_member", "missed_visits"]


# ---- FEATURES (one job: make columns). Used for training AND for the app, so they can never disagree. ----
def featurize(d):
    d = d.copy()
    # TODO 1: add last Tuesday's winning feature:  missed_visits = days_since_visit * visits_per_month / 30
    d["missed_visits"] = 0      # <- your code here
    return d


# ---- TRAINING (one job: make a model file) -------------------------------------------------------------
@st.cache_resource
def get_model():
    d = featurize(loyalty()); tr, te = d.iloc[:900], d.iloc[900:]
    m = DecisionTreeClassifier(max_depth=4, random_state=0, min_samples_leaf=20).fit(tr[FEATURES], tr["left"])
    # TODO 2: save the model so it can be versioned:  pickle.dump(m, open("model_v2.pkl", "wb"))
    pass      # <- your code here
    return m, roc_auc_score(te["left"], m.predict_proba(te[FEATURES])[:, 1])


model, auc = get_model()

# ---- SCREEN (one job: talk to people) ------------------------------------------------------------------
st.title("Saguaro Coffee: who needs a hello?")
st.caption(f"Model v2.0 | test AUC {auc:.2f} | saved: {Path('model_v2.pkl').exists()}")

# TODO 3: replace the fixed numbers with sliders:   st.slider("Visits per month", 1, 30, 12)
visits, spend, days, months = 12, 6.0, 20, 14      # <- your code here

person = featurize(pd.DataFrame([{"visits_per_month": visits, "avg_spend": spend, "days_since_visit": days, "months_member": months}]))
risk = model.predict_proba(person[FEATURES])[0, 1]
st.metric("Chance this member stops coming", f"{risk:.0%}")

# TODO 4: turn the number into advice a barista can use. Three cases: above 60%, above 30%, otherwise.
st.write("...")      # <- your code here

# ---- SCORING TABLE (one job: hand over a list) ---------------------------------------------------------
everyone = featurize(loyalty()); everyone["risk"] = model.predict_proba(everyone[FEATURES])[:, 1].round(3)
top = everyone.sort_values("risk", ascending=False)[["member_id", "risk", "days_since_visit", "visits_per_month"]].head(20)
# TODO 5: show the table with st.dataframe(top) and save it with top.to_csv("scores_v2.csv", index=False)
pass      # <- your code here
st.caption("Scores support a human decision. They do not replace it.")
