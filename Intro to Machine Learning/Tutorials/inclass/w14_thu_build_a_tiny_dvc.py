"""
Topic 7 - Week 14 Thursday
Build a tiny DVC: only redo what changed

Work in pairs, 20-30 minutes. Fill in each TODO from top to bottom, save, and run again.
The file checks your work and stops at the first TODO that is not finished.

Install once:  pip install pandas numpy matplotlib scikit-learn
Run:           python w14_thu_build_a_tiny_dvc.py

Saguaro Coffee is a fictional company; all data is synthetic.   Created by Isac Artzi
"""
import hashlib
import json
from pathlib import Path
import pandas as pd
from sklearn.linear_model import LogisticRegression
# --- course data kit: uses saguaro_data.py from this folder, or downloads it once ---
try:
    import saguaro_data
except ModuleNotFoundError:
    import urllib.request
    urllib.request.urlretrieve("https://raw.githubusercontent.com/isac-artzi/Resources-for-AI-courses/main/Intro%20to%20Machine%20Learning/Tutorials/inclass/saguaro_data.py", "saguaro_data.py")
    import saguaro_data
from saguaro_data import step, loyalty

W = Path("tiny_dvc"); W.mkdir(exist_ok=True); LOCK = W / "lock.json"
if LOCK.exists():
    LOCK.unlink()
loyalty().to_csv(W / "raw.csv", index=False)
(W / "params.json").write_text(json.dumps({"use_ratio": False}))
log = []


# SEPARATION OF CONCERNS: three small jobs. Each reads a file, does ONE thing, and writes a file.
def prepare():
    d = pd.read_csv(W / "raw.csv"); d[d["visits_per_month"] > 0].to_csv(W / "clean.csv", index=False)


def featurize():
    d = pd.read_csv(W / "clean.csv"); out = d[["days_since_visit", "visits_per_month", "left"]].copy()
    if json.loads((W / "params.json").read_text())["use_ratio"]:
        out["missed_visits"] = out["days_since_visit"] * out["visits_per_month"] / 30
    out.to_csv(W / "features.csv", index=False)


def train():
    d = pd.read_csv(W / "features.csv"); X, y = d.drop(columns="left"), d["left"]
    m = LogisticRegression(max_iter=1000).fit(X[:900], y[:900])
    (W / "metrics.json").write_text(json.dumps({"accuracy": round(m.score(X[900:], y[900:]), 3)}))


def fingerprint(path):
    # TODO 1: a file's fingerprint: hashlib.md5(Path(path).read_bytes()).hexdigest()
    return None      # <- your code here


STAGES = [  # name, function, files it reads, file it writes
    ("prepare", prepare, ["raw.csv"], "clean.csv"),
    # TODO 2: add the featurize stage. It reads clean.csv AND params.json, and writes features.csv
          # <- your code here
    # TODO 3: add the train stage. It reads features.csv and writes metrics.json
          # <- your code here
]


def needs_run(name, reads, writes, lock):
    """Skip a stage when its inputs have the same fingerprints as last time."""
    now = {f: fingerprint(W / f) for f in reads}
    # TODO 4: return True if the output file is missing, or if lock.get(name) is different from now. Otherwise False.
    return None      # <- your code here


def repro():
    """Our version of `dvc repro`."""
    lock = json.loads(LOCK.read_text()) if LOCK.exists() else {}
    log.clear()
    for name, job, reads, writes in STAGES:
        if needs_run(name, reads, writes, lock):
            job(); log.append(name); print(f"      ran      {name}")
        else:
            print(f"      skipped  {name}  (nothing it reads has changed)")
        lock[name] = {f: fingerprint(W / f) for f in reads}
    LOCK.write_text(json.dumps(lock, indent=2))
    return list(log)


step(1, "Fingerprint", lambda: fingerprint(W / "raw.csv"), lambda h: len(h) == 32, "Read bytes, md5, hexdigest.")
step("2-3", "Describe the stages", lambda: [s[0] for s in STAGES], lambda s: s == ["prepare", "featurize", "train"], "Copy the prepare line.")
def try_it():
    same = {"x": {"raw.csv": fingerprint(W / "raw.csv")}}
    never_ran, unchanged = needs_run("x", ["raw.csv"], "nope.csv", {}), needs_run("x", ["raw.csv"], "raw.csv", same)
    return None if never_ran is None else (never_ran, unchanged)


step(4, "Decide what to skip", try_it, lambda r: r == (True, False), "Missing output: True. Same fingerprints as last time: False.")
score = lambda: print("      ->", (W / "metrics.json").read_text())
print("\n   1) First run"); repro(); score()
print("\n   2) Run again, nothing changed"); repro()
print("\n   3) Turn on the ratio feature in params.json")
(W / "params.json").write_text(json.dumps({"use_ratio": True})); repro(); score()
print("\n   4) Someone corrects one member's id number in raw.csv")
(W / "raw.csv").write_text((W / "raw.csv").read_text().replace("\n1,", "\n1201,", 1)); repro()
print("      Why was train skipped, even though the raw data changed?")
print("\nTODO 5: open tiny_dvc/lock.json. This is what dvc.lock is for. Why is it small enough for Git when the data is not?")
