"""
Topic 3 - Week 5 Wednesday
The sliding window: teach nine numbers to see an edge

Work in pairs, 30 minutes. Fill in each TODO from top to bottom, save, and run again.
The file checks your work and stops at the first TODO that is not finished.

Install once:  pip install pandas numpy matplotlib pillow
Run:           python w05_wed_the_sliding_window.py                   (uses a chessboard)
               python w05_wed_the_sliding_window.py my_photo.jpg      (uses your own picture)
Created by Isac Artzi
"""
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
# --- course data kit (the same one you used in AIT-104): from this folder, or downloaded once ---
try:
    import saguaro_data
except ModuleNotFoundError:
    import urllib.request
    urllib.request.urlretrieve("https://raw.githubusercontent.com/isac-artzi/Resources-for-AI-courses/main/Intro%20to%20Machine%20Learning/Tutorials/inclass/saguaro_data.py", "saguaro_data.py")
    import saguaro_data
from saguaro_data import step

# Four famous kernels. Each one is a tiny picture of what it is looking for.
KERNELS = {"horizontal edges": np.array([[1, 1, 1], [0, 0, 0], [-1, -1, -1]]),
           "vertical edges": np.array([[1, 0, -1], [1, 0, -1], [1, 0, -1]]),
           "sudden changes": np.array([[-1, -1, -1], [-1, 8, -1], [-1, -1, -1]]),
           "blur": np.ones((3, 3)) / 9}


def chessboard(cell=20):
    """8 x 8 squares, each cell x cell pixels, black = 0 and white = 1."""
    # TODO 1: rows, cols = np.indices((8 * cell, 8 * cell)) // cell      gives the square number of every pixel.
    #         A square is white when row + col is odd:   return ((rows + cols) % 2).astype(float)
    rows, cols = None, None      # <- your code here
    return None      # <- your code here


def look_once(patch, K):
    # TODO 2: multiply the two small squares cell by cell and add everything up. One number comes out.
    return None      # <- your code here


def convolve(A, K, stride=1):
    """Slide the window over the whole picture and write down one number per stop."""
    k = K.shape[0]
    # TODO 3: how many stops fit?   n_rows = (A.shape[0] - k) // stride + 1    and the same for the columns
    n_rows = None      # <- your code here
    n_cols = None      # <- your code here
    if n_rows is None:
        return None
    B = np.zeros((n_rows, n_cols))
    for i in range(n_rows):
        for j in range(n_cols):
            # TODO 4: cut the k x k patch that starts at row i * stride, column j * stride, then look_once at it
            pass
    return B


board = step(1, "The chessboard", chessboard, lambda a: a.shape == (160, 160) and a[0, 0] == 0 and a[0, 20] == 1, "(rows + cols) % 2")
step(2, "Look once", lambda: look_once(np.arange(9).reshape(3, 3), KERNELS["horizontal edges"]), lambda v: v == -18, "np.sum(patch * K)")
A4 = np.arange(1, 17).reshape(4, 4)
step(3, "Count the stops", lambda: convolve(A4, np.ones((3, 3))), lambda b: b.shape == (2, 2), "A 3 x 3 window fits twice into 4 rows.")
step(4, "Slide", lambda: convolve(A4, np.ones((3, 3))), lambda b: b[0, 0] == 54 and b[1, 1] == 99, "A[r : r + k, c : c + k] with r = i * stride")

if len(sys.argv) > 1:
    from PIL import Image
    im = Image.open(sys.argv[1]).convert("L"); im.thumbnail((320, 320)); board = np.asarray(im) / 255
fig, axes = plt.subplots(1, 5, figsize=(13, 3)); axes[0].imshow(board, cmap="gray"); axes[0].set_title(f"input {board.shape}", fontsize=10)
print()
for ax, (name, K) in zip(axes[1:], KERNELS.items()):
    B = convolve(board, K); ax.imshow(np.abs(B), cmap="gray"); ax.set_title(f"{name}\n{B.shape}", fontsize=10)
    print(f"  {name:<17} output {B.shape}   strongest answer {np.abs(B).max():.1f}   silent on {np.mean(np.abs(B) < 1e-9):.0%} of the stops")
for ax in axes:
    ax.set(xticks=[], yticks=[])
fig.tight_layout(); fig.savefig("w05_feature_maps.png", dpi=130); print("\n  Chart saved as w05_feature_maps.png")
print("\nTODO 5 (write 2 or 3 sentences): design a 5 x 5 kernel that looks for something else. What is it looking for? Run it on your own photo and show the result.")
