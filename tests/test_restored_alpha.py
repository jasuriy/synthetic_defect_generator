"""Self-check for the leak restore step. Run: python tests/test_restored_alpha.py"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from defectgen.pipeline import _restored_alpha

clean = np.full((200, 200, 3), 150, np.float32)
outline = np.zeros((200, 200), bool)
outline[40:160, 40:100] = True
box = np.zeros((200, 200), bool)
box[20:180, 20:180] = True


def alpha(*leaks):
    drawn = clean.copy()
    for y1, y2, x1, x2 in leaks:
        drawn[y1:y2, x1:x2] -= 60
    return _restored_alpha(clean, drawn, outline, box)


a = alpha((80, 120, 70, 150), (80, 120, 165, 178), (95, 105, 150, 200))
assert a[100, 130] > 0.9, "leak that starts inside the outline is kept outside it"
assert a[50, 50] == 0, "clean part of the outline is not touched"
assert a[:, 180:].max() == 0, "nothing outside the box"
assert alpha((80, 120, 120, 160)).max() == 0, "dark spot that does not touch the outline is ignored"
assert alpha().max() == 0, "no leak, nothing to restore"
print("ok")
