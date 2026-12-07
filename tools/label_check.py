"""Review sheets of every real box of one class in part_detection cv3 fold_1.

Each tile: top = whole frame, this box yellow, other boxes of the class red; bottom = zoom with all labels.
Output: synthetic_data/label_check/<code>/sheet_XX.png + index.csv (tile number -> file, box, which part box covers it).
Read-only on the dataset. Run: python tools/label_check.py --code 5812
To choose prompts or variants use --splits train: the test split must stay unseen.
"""
import argparse
import csv
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

FOLD = Path(r"D:\techsphere_bek\techsphere_main\Part_detection_project\part_detection\dataset\cv3\fold_1")
CODES = ["001", "002", "003", "004", "005", "006", "007", "4528", "4523", "5812", "5822", "0000", "4434", "4553"]
PARTS = range(7)  # class ids 0-6 are parts, 7-13 defects
COLORS = {2: "lime", 3: "cyan", 1: "magenta", 8: "magenta", 9: "red", 10: "orange"}
TW, TOP, ZOOM, COLS, ROWS = 600, 205, 380, 3, 4


def boxes_of(lbl, w, h):
    out = []
    for line in lbl.read_text().split("\n"):
        if line.strip():
            c, x, y, bw, bh = line.split()
            x, y, bw, bh = float(x) * w, float(y) * h, float(bw) * w, float(bh) * h
            out.append((int(c), x - bw / 2, y - bh / 2, x + bw / 2, y + bh / 2))
    return out


def covered(a, b):  # fraction of box a inside box b
    iw = max(0, min(a[3], b[3]) - max(a[1], b[1])); ih = max(0, min(a[4], b[4]) - max(a[2], b[2]))
    return iw * ih / max((a[3] - a[1]) * (a[4] - a[2]), 1)


def tile(img, boxes, me, font):
    w, h = img.size
    t = Image.new("RGB", (TW, TOP + ZOOM + 4), "white")
    top = img.resize((TW, TOP)); d = ImageDraw.Draw(top); s = TW / w
    for b in boxes:
        if b[0] == me[0]:
            d.rectangle([b[1] * s, b[2] * TOP / h, b[3] * s, b[4] * TOP / h], outline="yellow" if b is me else "red", width=3 if b is me else 1)
    t.paste(top, (0, 0))
    bw, bh = me[3] - me[1], me[4] - me[2]; side = max(bw, bh) * 2.2 + 200  # context around the box
    cx, cy = (me[1] + me[3]) / 2, (me[2] + me[4]) / 2
    x0, y0 = max(0, cx - side * 0.79), max(0, cy - side / 2)  # crop aspect ~ TW/ZOOM
    crop = img.crop((x0, y0, min(w, x0 + side * 1.58), min(h, y0 + side)))
    k = min(TW / crop.width, ZOOM / crop.height); crop = crop.resize((int(crop.width * k), int(crop.height * k)))
    d = ImageDraw.Draw(crop)
    for b in boxes:
        r = [(b[1] - x0) * k, (b[2] - y0) * k, (b[3] - x0) * k, (b[4] - y0) * k]
        if r[2] < 0 or r[3] < 0 or r[0] > crop.width or r[1] > crop.height:
            continue
        col = "yellow" if b is me else COLORS.get(b[0], "gray")
        d.rectangle(r, outline=col, width=3 if b is me else 2)
        d.text((max(r[0], 0) + 3, max(r[1], 0) + 2), CODES[b[0]], fill=col, font=font)
    t.paste(crop, (0, TOP + 4))
    return t


def main(code, splits):
    cls, out = CODES.index(code), Path(__file__).resolve().parents[1] / "synthetic_data" / "label_check" / code
    out.mkdir(parents=True, exist_ok=True)
    font = ImageFont.truetype("arial.ttf", 18); big = ImageFont.truetype("arial.ttf", 26)
    items = []
    for split in splits:
        for lbl in sorted((FOLD / split / "labels").glob("*.txt")):
            if f"\n{cls} " in "\n" + lbl.read_text():
                items.append((split, lbl))
    rows, tiles = [], []
    for split, lbl in items:
        img = Image.open(FOLD / split / "images" / (lbl.stem + ".jpg")).convert("RGB")
        boxes = boxes_of(lbl, *img.size)
        for me in [b for b in boxes if b[0] == cls]:
            n = len(tiles) + 1
            cov = {CODES[p[0]]: covered(me, p) for p in boxes if p[0] in PARTS}
            best = max(cov, key=cov.get) if cov and max(cov.values()) > 0 else "none"
            rows.append([n, split, lbl.stem, *[round(v) for v in me[1:]], best, round(cov.get(best, 0), 2),
                         round(max((covered(me, p) for p in boxes if p[0] == 2), default=0), 2)])
            t = tile(img, boxes, me, font)
            ImageDraw.Draw(t).text((8, 6), f"#{n} {split}", fill="yellow", font=big, stroke_width=2, stroke_fill="black")
            tiles.append(t)
    per = COLS * ROWS
    for s in range(0, len(tiles), per):
        sheet = Image.new("RGB", (COLS * (TW + 8), ROWS * (TOP + ZOOM + 12)), "white")
        for i, t in enumerate(tiles[s:s + per]):
            sheet.paste(t, ((i % COLS) * (TW + 8), (i // COLS) * (TOP + ZOOM + 12)))
        sheet.save(out / f"sheet_{s // per + 1:02d}.png")
    with open(out / "index.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["tile", "split", "image", "x1", "y1", "x2", "y2", "part_covering_most", "its_coverage", "coverage_by_003"])
        w.writerows(rows)
    print(len(tiles), "tiles,", -(-len(tiles) // per), "sheets ->", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--code", required=True, choices=CODES)
    ap.add_argument("--splits", default="train,valid,test")
    a = ap.parse_args()
    main(a.code, a.splits.split(","))
