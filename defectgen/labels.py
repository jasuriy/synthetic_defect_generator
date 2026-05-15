"""
Label readers for UVSS LabelMe / YOLO files.

Differs from synthleak/labels.py in one important way: exhaust pipes are
typically annotated as MULTIPLE bboxes per image (11-23 segments), not one.
So find_all_part_bboxes() returns every matching bbox; find_part_bbox() only
the first.
"""

from __future__ import annotations

import json
from pathlib import Path


CODE_TO_CLASS_ID = {
    "001": 0,   # 엔진과 변속기 접합부
    "002": 1,   # 변속기
    "003": 2,   # 배기관 (exhaust pipe — multiple bboxes per image)
    "004": 3,   # 소음기
    "005": 4,   # 커버
    "006": 5,   # 오일팬
    "007": 6,   # 종감속기
}


def find_label_file(image_path: Path) -> Path | None:
    json_path = image_path.with_suffix(".json")
    txt_path = image_path.with_suffix(".txt")
    if json_path.exists():
        return json_path
    if txt_path.exists():
        return txt_path
    return None


def _clamp(bbox, img_w: int, img_h: int):
    x1, y1, x2, y2 = bbox
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(img_w, x2), min(img_h, y2)
    return x1, y1, x2, y2


def _all_bboxes_labelme_json(label_path: Path, class_code: str, img_w: int, img_h: int):
    """Return ALL bbox rects in pixel coords whose label contains (class_code)."""
    data = json.loads(label_path.read_text(encoding="utf-8"))
    marker = f"({class_code})"
    out = []
    for shape in data.get("shapes", []):
        if marker in shape.get("label", ""):
            points = shape["points"]
            xs = [p[0] for p in points]
            ys = [p[1] for p in points]
            bbox = (
                int(round(min(xs))), int(round(min(ys))),
                int(round(max(xs))), int(round(max(ys))),
            )
            out.append(_clamp(bbox, img_w, img_h))
    return out


def _all_bboxes_yolo_txt(label_path: Path, class_id: int, img_w: int, img_h: int):
    """Return ALL bbox rects matching the given class_id."""
    out = []
    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if not parts:
            continue
        if int(parts[0]) == class_id:
            x_c, y_c, w, h = map(float, parts[1:5])
            cx, cy = x_c * img_w, y_c * img_h
            bw, bh = w * img_w, h * img_h
            bbox = (
                int(round(cx - bw / 2)), int(round(cy - bh / 2)),
                int(round(cx + bw / 2)), int(round(cy + bh / 2)),
            )
            out.append(_clamp(bbox, img_w, img_h))
    return out


def find_all_part_bboxes(
    image_path: Path,
    class_code: str,
    img_w: int,
    img_h: int,
) -> list[tuple[int, int, int, int]]:
    """High-level helper: return all bboxes for `class_code` in this image's label."""
    label_path = find_label_file(image_path)
    if label_path is None:
        return []
    if label_path.suffix.lower() == ".json":
        return _all_bboxes_labelme_json(label_path, class_code, img_w, img_h)
    return _all_bboxes_yolo_txt(label_path, CODE_TO_CLASS_ID[class_code], img_w, img_h)


def find_part_bbox(image_path: Path, class_code: str, img_w: int, img_h: int):
    """Return the first matching bbox, or None. Kept for parity with synthleak."""
    bboxes = find_all_part_bboxes(image_path, class_code, img_w, img_h)
    return bboxes[0] if bboxes else None
