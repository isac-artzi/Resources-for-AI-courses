"""
Topic 4 - Week 8 Thursday
Build a naive Bayes spam filter from scratch

Work in pairs, 20-30 minutes. Fill in each TODO from top to bottom, save, and run again.
The file checks your work and stops at the first TODO that is not finished.

Install once:  pip install pandas numpy matplotlib scikit-learn
Run:           python w08_thu_naive_bayes_from_scratch.py

Saguaro Coffee is a fictional company; all data is synthetic.   Created by Isac Artzi
"""
from collections import Counter
from math import log, exp
# --- course data kit: uses saguaro_data.py from this folder, or downloads it once ---
try:
    import saguaro_data
except ModuleNotFoundError:
    import urllib.request
    urllib.request.urlretrieve("https://raw.githubusercontent.com/isac-artzi/Resources-for-AI-courses/main/Intro%20to%20Machine%20Learning/Tutorials/inclass/saguaro_data.py", "saguaro_data.py")
    import saguaro_data
from saguaro_data import step

TRAIN = [("free prize claim now", "spam"), ("free money offer", "spam"), ("claim your free gift", "spam"),
         ("latte order ready", "ham"), ("meeting tomorrow morning", "ham"), ("your order is ready", "ham"),
         ("catering order for friday", "ham")]


def count_words(label):
    # TODO 1: return a Counter of every word in the messages with this label.
    #         counts = Counter();  for text, y in TRAIN: if y == label: counts.update(text.split())
    return None      # <- your code here


VOCAB = {w for text, _ in TRAIN for w in text.split()}


def p_word(word, counts, alpha):
    # TODO 2: chance of this word in this class, with Laplace smoothing:
    #         (count of word + alpha) / (total words in class + alpha * size of vocabulary)
    return None      # <- your code here


def score(text, label, counts, alpha=1):
    """Add logs instead of multiplying tiny numbers."""
    prior = sum(y == label for _, y in TRAIN) / len(TRAIN)
    # TODO 3: start from log(prior), then add log(p_word(...)) for every word that is in VOCAB. Return the total.
    return None      # <- your code here


def spam_probability(text):
    s, h = score(text, "spam", spam), score(text, "ham", ham)
    # TODO 4: turn two log scores into one probability:   1 / (1 + exp(h - s))
    return None      # <- your code here


spam = step(1, "Count the words", lambda: count_words("spam"), lambda c: c["free"] == 3 and c["order"] == 0, "update() adds a list of words.")
ham = count_words("ham")
step(2, "Word probability", lambda: p_word("free", spam, 1), lambda p: abs(p - 4 / (11 + len(VOCAB))) < 1e-9, "Smooth the top AND the bottom.")
print(f"        P('order' | spam) without smoothing = {p_word('order', spam, 0):.3f}, with smoothing = {p_word('order', spam, 1):.3f}")
print("        Without smoothing, one unseen word would multiply the whole answer by zero.")
step(3, "Score a message", lambda: score("free order", "spam", spam), lambda s: s < 0, "Logs of numbers below 1 are negative.")
step(4, "Probability", lambda: spam_probability("free prize"), lambda p: p > .8, "1 / (1 + exp(h - s))")

print("\nYour filter at work:")
for t in ["free gift now", "latte order for tomorrow", "your free order is ready", "claim your order"]:
    p = spam_probability(t)
    print(f"   {p:4.0%} spam   {'BLOCK' if p > .5 else 'deliver':<8} {t}")
print("\nTODO 5: write one message that fools your filter in each direction. Which word did the damage?")
