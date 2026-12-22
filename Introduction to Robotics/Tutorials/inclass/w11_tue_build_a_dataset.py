"""
Topic 6 - Week 11 Tuesday
Build a dataset that you can trust

Work in pairs, 25-30 minutes. Fill in each TODO from top to bottom, save, and run again.
The file checks your work and stops at the first TODO that is not finished.

Install once:  pip install numpy pillow matplotlib
Run:           python w11_tue_build_a_dataset.py

Simulator or robot? The same file does both. On your laptop it drives a simulated robot.
Upload it to the robot together with jetank_lab.py, and it drives the real one.
                                                                     Created by Isac Artzi
"""
import csv
import os

import numpy as np
from PIL import Image
# --- the robot library of this course: from this folder, or downloaded once ---
try:
    import jetank_lab as jl
except ImportError:
    import urllib.request
    urllib.request.urlretrieve("https://raw.githubusercontent.com/isac-artzi/Resources-for-AI-courses/main/Introduction%20to%20Robotics/Tutorials/inclass/jetank_lab.py", "jetank_lab.py")
    import jetank_lab as jl
from jetank_lab import step

os.makedirs("shapes", exist_ok=True)


def file_name(label, number):
    """circle and 3 become shapes/circle_03.png"""
    # TODO 1: "%02d" % 3 gives "03"
    return None      # <- your code here


def write_labels(rows, path="shapes/labels.csv"):
    """rows is [("shapes/circle_00.png", "circle"), ...]. Write a CSV file with the header file,label. Return the path."""
    # TODO 2: with open(path, "w", newline="") as f:   w = csv.writer(f)   one w.writerow([...]) for the header, then w.writerows(rows)
    return None      # <- your code here


def problems(rows):
    """Check the list before you train. Return a list of sentences, empty when everything is fine."""
    found = []
    labels = [label for _, label in rows]
    # TODO 3: if the number of circles and squares is different: found.append("not balanced")
    #         if the same file is in the list twice:             found.append("duplicate file")
    #         if a file does not exist (os.path.exists):         found.append("missing file")
    found.append(None)      # <- your code here
    return None if None in found else found


def contact_sheet(rows, columns=5):
    """All pictures in one big picture."""
    tiles = [np.asarray(Image.open(f).convert("RGB").resize((112, 112))) for f, _ in rows]
    # TODO 4: np.hstack joins the tiles of one line, np.vstack joins the lines.
    #         one line is tiles[i:i + columns] for i in range(0, len(tiles), columns)
    return None      # <- your code here


step(1, "File name", lambda: file_name("circle", 3), lambda n: n == "shapes/circle_03.png", '"shapes/%s_%02d.png" % (label, number)')
rows = []
for label in ("circle", "square"):
    for k in range(10):
        Image.fromarray(jl.picture(label, seed=k)).save(file_name(label, k))
        rows.append((file_name(label, k), label))
step(2, "Label file", lambda: write_labels(rows), lambda p: open(p).read().split() [:2] == ["file,label", "shapes/circle_00.png,circle"], "Do not forget the header.")
step(3, "Check", lambda: [problems(rows), problems(rows + rows[:1])], lambda r: r[0] == [] and "not balanced" in r[1] and "duplicate file" in r[1], "Three separate if statements.")
sheet = step(4, "Contact sheet", lambda: contact_sheet(rows), lambda s: s.shape == (448, 560, 3), "np.vstack([np.hstack(...) for i in ...])")
Image.fromarray(sheet).save("w11_contact_sheet.png")
print("\n  %d pictures in shapes/, labels in shapes/labels.csv, problems: %s" % (len(rows), problems(rows) or "none"))
print("  Saved w11_contact_sheet.png. Look at it: would YOU give every picture the same label?")
