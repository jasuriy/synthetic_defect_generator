"""Self-check for the label edit. Run: python tests/test_relabel.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from auto_mask_pilot import relabel

# 1000 x 500 image, pipe box in pixels: x 100..300, y 100..200
PIPE = "2 0.2 0.3 0.2 0.2"
text = f"4 0.2 0.3 0.2 0.2\r\n{PIPE}\r\n2 0.400001 0.3 0.2 0.2\r\n6 0.8 0.8 0.1 0.1"
box = [100, 100, 300, 200]

new = relabel(text, "2", "9", box, 1000, 500)
assert new == text.replace(f"{PIPE}\r", "9 0.2 0.3 0.2 0.2\r"), "only the pipe box changes, CRLF and numbers are kept"
assert relabel(f"{PIPE}\r\n{PIPE}", "2", "9", box, 1000, 500).count("9 0.2") == 2, "exact duplicates change together"
try:
    relabel(text, "2", "9", [600, 300, 700, 400], 1000, 500)
except ValueError:
    print("ok")
else:
    raise AssertionError("a box that is not in the label file must stop the export")
