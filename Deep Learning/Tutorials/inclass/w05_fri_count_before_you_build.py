"""
Topic 3 - Week 5 Friday
Count before you build: sizes, weights, and what one neuron can see

Work in pairs, 30 minutes. Fill in each TODO from top to bottom, save, and run again.
The file checks your work and stops at the first TODO that is not finished.
The job: a classifier for photos of national parks, 400 x 400 pixels, 3 colors, 10 parks.

Install once:  pip install pandas numpy torch
Run:           python w05_fri_count_before_you_build.py
Created by Isac Artzi
"""
import numpy as np
import torch
from torch import nn
# --- course data kit (the same one you used in AIT-104): from this folder, or downloaded once ---
try:
    import saguaro_data
except ModuleNotFoundError:
    import urllib.request
    urllib.request.urlretrieve("https://raw.githubusercontent.com/isac-artzi/Resources-for-AI-courses/main/Intro%20to%20Machine%20Learning/Tutorials/inclass/saguaro_data.py", "saguaro_data.py")
    import saguaro_data
from saguaro_data import step


def out_size(n, k, stride=1, pad=0):
    # TODO 1: (n + 2 * pad - k) // stride + 1        // rounds down: half a stop does not count
    return None      # <- your code here


def conv_weights(k, c_in, c_out):
    # TODO 2: one kernel is k x k x c_in, plus one bias. There are c_out kernels.
    return None      # <- your code here


def max_pool(A):
    """2 x 2 windows, stride 2: keep only the loudest answer of each window."""
    r, c = A.shape
    # TODO 3: A.reshape(r // 2, 2, c // 2, 2).max(axis=(1, 3))
    return None      # <- your code here


def sees(layers):
    """Receptive field: how many input pixels does ONE number in the last layer depend on (per side)?"""
    field, jump = 1, 1
    for k, stride in layers:
        # TODO 4: field grows by (k - 1) * jump. Then jump is multiplied by stride. In that order.
        pass
    return None if field == 1 else field


step(1, "Output size", lambda: None if out_size(9, 3) is None else (out_size(32, 5), out_size(32, 3, 1, 1), out_size(7, 3, 2)), lambda r: r == (28, 32, 3), "Check the brackets.")
step(2, "Weights", lambda: conv_weights(5, 3, 6), lambda v: v == 456, "The bias is per kernel, not per pixel.")
step(3, "Pooling", lambda: max_pool(np.array([[1, 2, 3, 4], [5, 6, 7, 8], [9, 1, 2, 3], [4, 5, 6, 7]])), lambda b: b.tolist() == [[6, 8], [9, 7]], "The biggest of each 2 x 2 window")
step(4, "What one neuron sees", lambda: sees([(3, 1), (3, 1)]), lambda v: v == 5, "Two 3 x 3 layers see 5 x 5.")

PARK = [("conv", 5, 6), ("pool", 2, None), ("conv", 5, 16), ("pool", 2, None)]     # change this list after your first run
n, c, total, path = 400, 3, 0, []
print(f"\n  {'layer':<22}{'output':<18}{'weights':>12}{'sees':>8}\n  {'photo':<22}{f'{n} x {n} x {c}':<18}{0:>12}{1:>8}")
mods = []
for kind, k, c_out in PARK:
    if kind == "conv":
        w = conv_weights(k, c, c_out); mods += [nn.Conv2d(c, c_out, k), nn.ReLU()]; n, c = out_size(n, k), c_out; path.append((k, 1))
    else:
        w = 0; mods += [nn.MaxPool2d(k)]; n = out_size(n, k, k); path.append((k, k))
    total += w; print(f"  {f'{kind} {k} x {k}':<22}{f'{n} x {n} x {c}':<18}{w:>12,}{sees(path):>8}")
flat = n * n * c; w1, w2 = (flat + 1) * 128, 129 * 10
print(f"  {'flatten':<22}{flat:<18,}{0:>12}\n  {'dense 128':<22}{128:<18}{w1:>12,}\n  {'dense 10 (parks)':<22}{10:<18}{w2:>12,}")
mods += [nn.Flatten(), nn.Linear(flat, 128), nn.ReLU(), nn.Linear(128, 10)]
torch_total = sum(p.numel() for p in nn.Sequential(*mods).parameters()); mine = total + w1 + w2
print(f"\n  your count {mine:,}     PyTorch counts {torch_total:,}     {'the same!' if mine == torch_total else 'DIFFERENT: look again'}")
print(f"  {w1 / mine:.1%} of the weights sit in ONE layer. The two conv layers, which do the seeing, have {total:,}.")
print("\nTODO 5 (change PARK, then write 2 or 3 sentences): get below 1 million weights. What did you change, and how much of the photo does one neuron see now?")
