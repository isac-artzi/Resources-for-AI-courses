"""Draw the sensor log: what did the camera measure, and when did the robot react?"""
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

rows = list(csv.DictReader(open("sensor_log.csv")))
ticks = [r for r in rows if r["event"] == "tick"]
t = [float(r["t"]) for r in ticks]
d = [min(60.0, float(r["distance_cm"])) for r in ticks]
fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(t, d, "o-", color="#c2571a", label="distance (60 means: nothing there)")
ax.axhline(15.24, color="#2e7d4f", ls="--", label="6 inches")
for r in rows:
    if r["event"].startswith("reaction"):
        ax.axvline(float(r["t"]), color="#1f4e5f")
        ax.text(float(r["t"]), 52, " " + r["event"], rotation=90, va="top", color="#1f4e5f")
ax.set(xlabel="time (s)", ylabel="cm", title="What the robot saw, and when it reacted")
ax.legend(loc="lower left")
fig.tight_layout()
fig.savefig("sensor_chart.png", dpi=120)
print("Saved sensor_chart.png from %d measurements" % len(ticks))
