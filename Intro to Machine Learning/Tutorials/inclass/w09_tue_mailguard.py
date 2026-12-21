"""
Topic 4 - Week 9 Tuesday
Mailguard: the same filter with scikit-learn

Work in pairs, 20-30 minutes. Fill in each TODO from top to bottom, save, and run again.
The file checks your work and stops at the first TODO that is not finished.

Install once:  pip install pandas numpy matplotlib scikit-learn
Run:           python w09_tue_mailguard.py

Saguaro Coffee is a fictional company; all data is synthetic.   Created by Isac Artzi
"""
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import confusion_matrix, precision_score, recall_score, accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline
# --- course data kit: uses saguaro_data.py from this folder, or downloads it once ---
try:
    import saguaro_data
except ModuleNotFoundError:
    import urllib.request
    urllib.request.urlretrieve("https://raw.githubusercontent.com/isac-artzi/Resources-for-AI-courses/main/Intro%20to%20Machine%20Learning/Tutorials/inclass/saguaro_data.py", "saguaro_data.py")
    import saguaro_data
from saguaro_data import step, messages

inbox = messages()


def split():
    # TODO 1: split inbox["text"] and inbox["label"] into train and test (25% test).
    #         Use random_state=42 so everyone gets the same split, and stratify=inbox["label"].
    return None      # <- your code here


def build():
    # TODO 2: chain two pieces with make_pipeline( , ): TfidfVectorizer() turns text into numbers,
    #         MultinomialNB(alpha=1.0) is the model you wrote on Thursday.
    return None      # <- your code here


Xtr, Xte, ytr, yte = step(1, "Split", split, lambda r: len(r[1]) == 225, "Order: X_train, X_test, y_train, y_test")
model = step(2, "Build and train", build, hint="make_pipeline(vectorizer, classifier)").fit(Xtr, ytr)
pred = model.predict(Xte)
(tn, fp), (fn, tp) = confusion_matrix(yte, pred, labels=["ham", "spam"])
print(f"""
                      we said ham   we said spam
   really ham        {tn:>8}      {fp:>8}   <- real customers we silenced
   really spam       {fn:>8}      {tp:>8}   <- caught
""")


def precision():
    # TODO 3: of everything we BLOCKED, what share was really spam?   tp / (tp + fp)
    return None      # <- your code here


def recall():
    # TODO 4: of all REAL spam, what share did we block?   tp / (tp + fn)
    return None      # <- your code here


P = step(3, "Precision", precision, lambda v: abs(v - precision_score(yte, pred, pos_label="spam")) < 1e-9, "Look down the 'we said spam' column.")
R = step(4, "Recall", recall, lambda v: abs(v - recall_score(yte, pred, pos_label="spam")) < 1e-9, "Look along the 'really spam' row.")
print(f"\n   accuracy {accuracy_score(yte, pred):.0%}   precision {P:.0%}   recall {R:.0%}   (always saying 'ham' would score {(yte == 'ham').mean():.0%} accuracy)")

# TODO 5: find the mistakes. Print up to 2 real messages we blocked and 2 spam messages we let in.
#         blocked = Xte[(yte == "ham") & (pred == "spam")]
pass      # <- your code here
print("\nTalk about it: which mistake costs Saguaro Coffee more? A lost catering order, or one more junk mail?")
