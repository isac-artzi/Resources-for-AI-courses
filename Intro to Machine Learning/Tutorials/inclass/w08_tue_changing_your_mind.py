"""
Topic 4 - Week 8 Tuesday
Changing your mind with evidence: Bayes by counting

Work in pairs, 20-30 minutes. Fill in each TODO from top to bottom, save, and run again.
The file checks your work and stops at the first TODO that is not finished.

Install once:  pip install pandas numpy matplotlib scikit-learn
Run:           python w08_tue_changing_your_mind.py

Saguaro Coffee is a fictional company; all data is synthetic.   Created by Isac Artzi
"""
# --- course data kit: uses saguaro_data.py from this folder, or downloads it once ---
try:
    import saguaro_data
except ModuleNotFoundError:
    import urllib.request
    urllib.request.urlretrieve("https://raw.githubusercontent.com/isac-artzi/Resources-for-AI-courses/main/Intro%20to%20Machine%20Learning/Tutorials/inclass/saguaro_data.py", "saguaro_data.py")
    import saguaro_data
from saguaro_data import step, messages

# A message contains the word "free". Is it spam? Start with imaginary counts, not formulas.


def count_people(prior, p_word_if_spam, p_word_if_ham, total=1000):
    """Out of `total` messages, how many are spam-with-the-word and ham-with-the-word?"""
    # TODO 1: spam = total * prior           ham = total - spam
    #         return (spam * p_word_if_spam , ham * p_word_if_ham)
    return None      # <- your code here


def posterior(prior, p_word_if_spam, p_word_if_ham):
    # TODO 2: of ALL messages with the word, what share is spam?   a / (a + b)
    return None      # <- your code here


def learn_from_inbox(word):
    """Now use real counts from Saguaro's inbox."""
    df = messages(); has = df["text"].str.split().apply(lambda w: word in w); spam = df["label"] == "spam"
    # TODO 3: return three numbers:
    #         prior          = share of all messages that are spam         -> spam.mean()
    #         p_word_if_spam = share of spam messages that have the word   -> has[spam].mean()
    #         p_word_if_ham  = share of ham messages that have the word    -> has[~spam].mean()
    return None      # <- your code here


a, b = step(1, "Count 1000 messages", lambda: count_people(.3, .4, .05), lambda r: round(r[0]) == 120 and round(r[1]) == 35, "Spam first, then ham.")
print(f"        Of 1000 messages: {a:.0f} spam with the word, {b:.0f} real messages with the word")
p = step(2, "Posterior", lambda: posterior(.3, .4, .05), lambda r: abs(r - 120 / 155) < 1e-9, "a / (a + b)")
print(f"        We believed 30% spam. After seeing 'free' we believe {p:.0%}\n")

print("Same evidence, different starting point:")
for prior in [.01, .1, .3, .6]:
    print(f"   {prior:4.0%} of our mail is spam -> after 'free': {posterior(prior, .4, .05):4.0%}")

nums = step(3, "Learn from the inbox", lambda: learn_from_inbox("free"), lambda r: abs(r[0] - 272 / 900) < 1e-9, "Use the masks spam and ~spam.")
print("\nWhat each word does to our belief (starts at {:.0%}):".format(nums[0]))
for w in ["prize", "free", "card", "latte", "meeting"]:
    print(f"   after '{w}': {posterior(*learn_from_inbox(w)):4.0%}")

# TODO 4: a loyalty-card fraud alarm catches 99% of fraud and has 2% false alarms. Fraud is 1 in 500.
#         Predict the answer with your partner FIRST. Then compute the chance an alarm is real fraud.
fraud = None      # <- your code here
step(4, "The alarm puzzle", lambda: fraud, lambda r: .08 < r < .1, "posterior(prior, hit rate, false alarm rate)")
print(f"        An alarm is real fraud only {fraud:.0%} of the time. Why is that so low?")
