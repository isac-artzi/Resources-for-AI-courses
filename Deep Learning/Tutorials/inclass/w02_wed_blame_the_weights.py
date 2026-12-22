"""
Topic 1 - Week 2 Wednesday
Blame the weights: backpropagation through one neuron, by hand and with PyTorch

Work in pairs, 25-30 minutes. Fill in each TODO from top to bottom, save, and run again.
The file checks your work and stops at the first TODO that is not finished.

Install once:  pip install pandas numpy torch
Run:           python w02_wed_blame_the_weights.py

Saguaro Coffee is a fictional company; all data is synthetic.   Created by Isac Artzi
"""
import math
import torch
# --- course data kit (the same one you used in AIT-104): from this folder, or downloaded once ---
try:
    import saguaro_data
except ModuleNotFoundError:
    import urllib.request
    urllib.request.urlretrieve("https://raw.githubusercontent.com/isac-artzi/Resources-for-AI-courses/main/Intro%20to%20Machine%20Learning/Tutorials/inclass/saguaro_data.py", "saguaro_data.py")
    import saguaro_data
from saguaro_data import step

# The smallest network there is: one input, one weight, one bias, one activation.
#   x -> z = w * x + b -> a = sigmoid(z) -> L = (a - y) ** 2
x, y = 1.5, 1.0            # one example: input 1.5, the right answer is 1
w, b = 0.8, -0.2           # today's weights


def forward(w, b):
    # TODO 1: compute z, then a = 1 / (1 + math.exp(-z)), then L. Return (z, a, L).
    z = None      # <- your code here
    a = None      # <- your code here
    return None      # <- your code here


def local_slopes(a):
    """How does each box react to its own input? Three small numbers."""
    dL_da = 2 * (a - y)
    # TODO 2: the sigmoid has a famous shortcut for its slope:   da/dz = a * (1 - a)
    da_dz = None      # <- your code here
    dz_dw = x
    return None if da_dz is None else (dL_da, da_dz, dz_dw)


def blame(a):
    """The chain rule: multiply the local slopes on the way back."""
    dL_da, da_dz, dz_dw = local_slopes(a)
    # TODO 3: dL/dw multiplies all three. dL/db is the same product, but dz/db = 1. Return (dL_dw, dL_db).
    return None      # <- your code here


def ask_pytorch():
    """The same two numbers, computed by the library you will use from now on."""
    W = torch.tensor(w, requires_grad=True); B = torch.tensor(b, requires_grad=True)
    L = (torch.sigmoid(W * x + B) - y) ** 2
    # TODO 4: tell PyTorch to walk backward:   L.backward()    Then return (W.grad.item(), B.grad.item())
    pass      # <- your code here
    return None      # <- your code here


z, a, L = step(1, "Forward", lambda: forward(w, b), lambda r: abs(r[0] - 1.0) < 1e-9 and abs(r[2] - .07233) < 1e-4, "z must be exactly 1.0 here.")
step(2, "Local slopes", lambda: local_slopes(a), lambda r: abs(r[1] - .19661) < 1e-4, "a * (1 - a)")
gw, gb = step(3, "Blame", lambda: blame(a), lambda r: abs(r[0] - (-.15863)) < 1e-3 and abs(r[1] * x - r[0]) < 1e-9, "Multiply. Do not add.")
tw, tb = step(4, "Ask PyTorch", ask_pytorch, lambda r: abs(r[0] - gw) < 1e-5 and abs(r[1] - gb) < 1e-5, "backward() fills in the .grad of every tensor that asked for it.")

print(f"""
  forward :  z = {z:.3f}   a = {a:.4f}   loss = {L:.5f}
  by hand :  dL/dw = {gw:+.5f}   dL/db = {gb:+.5f}
  PyTorch :  dL/dw = {tw:+.5f}   dL/db = {tb:+.5f}      the same numbers
""")
for epoch in range(1, 201):                        # now use them: gradient descent on one neuron
    _, a, L = forward(w, b); gw, gb = blame(a); w, b = w - 1.0 * gw, b - 1.0 * gb
    if epoch in (1, 10, 50, 200):
        print(f"  after step {epoch:>3}: prediction {forward(w, b)[1]:.3f} (goal 1.0)   slope of the sigmoid {a * (1 - a):.4f}")
print("\nTODO 5 (write 2 or 3 sentences): the slope of the sigmoid keeps shrinking. What happens to the blame, and to learning, when it is almost zero?")
