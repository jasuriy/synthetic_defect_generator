"""Auto-mask pilot for 4553 (final-drive oil leak): can masks made without a brush
give images as good as hand-painted masks?

Two methods, same frames, same variant per frame:
  P1 "whole part" : mask = SAM 2 outline of the final drive (Gemini picks where).
  P2 "random spot": a computed leak shape (old leak generator) at a random spot,
                    cut to the SAM 2 outline.

Stages (run in order):
  python tools/auto_mask_pilot.py masks      # pick frames, SAM, masks, preview.png. No Gemini.
  python tools/auto_mask_pilot.py generate   # Gemini runs for P1 and P2 via the existing pipeline.
  python tools/auto_mask_pilot.py review     # side-by-side sheets: original | P1 | P2 per frame.
  python tools/auto_mask_pilot.py generate --model M --methods P1   # other model, own folder
  python tools/auto_mask_pilot.py compare --model M1,M2             # original | Pro P1 | M1 P1 | M2 P1

Frames come from fold_1 TRAIN only (never test): one clean part box, no leak box.
Default output: synthetic_data/generation_steps/<code>_<name>/pilot/ (see synthetic_data/README.md).
--cls 4553 (default): final drive (class 6).
--cls 4523: transmission (class 1). Pass --cls on EVERY stage.
--cls 5812: exhaust pipe (class 2). Frames have NO 5812 box; pipes have many
  003 boxes per image, so one clean 003 box per frame is picked, sized like the real 5812 boxes
  (5th pct short side .. 95th pct long side). Corrosion variants; no P2 masks (P2 was rejected on 4553).

Other input images (stage masks only; later stages read the frames.json it writes):
  python tools/auto_mask_pilot.py masks --cls 5812 --images D:/some/folder --out D:/some/out
  python tools/auto_mask_pilot.py generate --cls 5812 --out D:/some/out --model gemini-nano-banana-2.1 \\
      --methods P1 --variant heavy_scaling --pad 0.75
--images: one image or a folder (recursive). Each image needs a YOLO label .txt with the same stem,
  next to it or in a sibling labels/ folder; images without one are skipped. Up to --n (default 10) are picked.
--out: pass the same folder on every stage. masks refuses to overwrite frames from a different input.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import shutil
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

REPO = Path(__file__).resolve().parents[1]
STEPS = REPO / "synthetic_data" / "generation_steps"
sys.path.insert(0, str(REPO))
# shortcut: imports the leak shapes from the sibling repo (untracked there); copy into defectgen if the pilot passes.
LEAK_REPO = REPO.parent / "synthetic_leak_generator"
sys.path.insert(0, str(LEAK_REPO))

FOLD = Path(r"D:\techsphere_bek\techsphere_main\Part_detection_project\part_detection\dataset\cv3\fold_1\train")
# --cls picks the defect class; each class has its own output folder so results never mix.
# min_side: smallest short side (px) of a part box to use. 4523: 157 = 5th percentile of the real
# 4523 boxes in fold_1 train (10% of clean 002 boxes are thin slivers under 62 px; real leaks are not).
# 4553: 0, its pilot ran before this filter existed.
CLASSES = {  # defect code: (part class id, leak class id, PartType value, output folder, min_side)
    "4553": ("6", "13", "final_drive", STEPS / "4553_final_drive_leak" / "pilot", 0),        # final drive (007)
    "4523": ("1", "8", "transmission", STEPS / "4523_trans_oil_leak" / "pilot", 157),        # transmission (002)
    "5812": ("2", "9", "exhaust_pipe", STEPS / "5812_exhaust_corrosion" / "pilot", 0),       # exhaust pipe (003), see size_range
}
CLS = "4553"
PART_CLS, LEAK_CLS, PART_TYPE, OUT, MIN_SIDE = CLASSES[CLS]
N_FRAMES = 10
SEED = 0
VARIANTS = ["aged_stain", "wet_seepage", "heavy_leak"]  # the 3 judged plausible before; rotated per frame
# 4523: heavy_leak left out, it draws drips that real photos do not show (PROJECT_STATE 7m, 7n)
VARIANTS_4523 = ["aged_stain", "wet_seepage"]
# 5812: real boxes show rust / scale at pipe joints, not holes, so perforation / critical_failure are left out.
CORROSION_VARIANTS = ["light_surface_rust", "moderate_pitting", "heavy_scaling"]
SAM_ID = "facebook/sam2.1-hiera-large"
LEAK_EDGE = 0.05  # soft edge of leak parts, share of the crop's short side (GUI: 15%)
CROP_PAD = 0.05   # generation crop = label box + 5% per side
SAM_PAD = 0.25    # SAM sees label box + 25% context


# ---------------------------------------------------------------- helpers

def yolo_boxes(label_path: Path, w: int, h: int) -> list[tuple[str, tuple[int, int, int, int]]]:
    out = []
    for line in label_path.read_text().splitlines():
        p = line.split()
        if len(p) != 5:
            continue
        c, cx, cy, bw, bh = p[0], *map(float, p[1:])
        out.append((c, (round((cx - bw / 2) * w), round((cy - bh / 2) * h),
                        round((cx + bw / 2) * w), round((cy + bh / 2) * h))))
    return out


def relabel(text: str, part_cls: str, leak_cls: str, box, w: int, h: int) -> str:
    """YOLO label text with the class of `box` (pixels) changed from part to defect, all else kept as is.
    Replace, not add: no real defect box sits on a part box (PROJECT_STATE 7v)."""
    def iou(a, b):
        iw, ih = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
        i = max(0, iw) * max(0, ih)
        return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i)
    lines, hits = text.splitlines(keepends=True), 0
    for n, line in enumerate(lines):
        f = line.split()
        if len(f) == 5 and f[0] == part_cls:
            cx, cy, bw, bh = map(float, f[1:])
            if iou(box, ((cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h)) >= 0.9:
                lines[n], hits = line.replace(part_cls, leak_cls, 1), hits + 1
    if not hits:
        raise ValueError(f"no class {part_cls} box at {box}")
    return "".join(lines)


def pad_box(b, frac, w, h):
    x1, y1, x2, y2 = b
    px, py = (x2 - x1) * frac, (y2 - y1) * frac
    return (max(0, int(x1 - px)), max(0, int(y1 - py)), min(w, int(x2 + px)), min(h, int(y2 + py)))


def image_of(lab: Path) -> Path | None:
    return next((FOLD / "images" / (lab.stem + e) for e in (".jpg", ".png", ".jpeg")
                 if (FOLD / "images" / (lab.stem + e)).exists()), None)


def size_range() -> tuple[int, int]:
    """5th percentile short side .. 95th percentile long side of the real LEAK_CLS boxes in train."""
    short, long_ = [], []
    for lab in FOLD.glob("labels/*.txt"):
        if f"\n{LEAK_CLS} " in "\n" + lab.read_text():
            w, h = Image.open(image_of(lab)).size
            for c, b in yolo_boxes(lab, w, h):
                if c == LEAK_CLS:
                    short.append(min(b[2] - b[0], b[3] - b[1]))
                    long_.append(max(b[2] - b[0], b[3] - b[1]))
    return int(np.percentile(short, 5)), int(np.percentile(long_, 95))


def image_label_pairs(src: Path | None):
    """(image, YOLO label) pairs. Default: fold_1 train. Else src = one image or a folder (searched
    recursively); the label is the same-stem .txt next to the image or in a sibling labels/ folder."""
    if src is None:
        for lab in sorted(FOLD.glob("labels/*.txt")):
            img = image_of(lab)
            if img:
                yield img, lab
        return
    imgs = [src] if src.is_file() else sorted(p for p in src.rglob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    for img in imgs:
        lab = next((p for p in (img.with_suffix(".txt"), img.parent.parent / "labels" / f"{img.stem}.txt")
                    if p.exists()), None)
        if lab:
            yield img, lab
        else:
            print("skip, no label .txt:", img)


def pick_frames(n: int = N_FRAMES, src: Path | None = None, exclude=()) -> list[dict]:
    used = {f["image"] for p in exclude for f in json.loads(p.read_text(encoding="utf-8"))["frames"]}
    multi = CLS == "5812"  # pipes: many 003 boxes per image, pick one in the real-5812 size range
    lo, hi = size_range() if multi else (MIN_SIDE, 10 ** 9)  # size statistics always from fold_1 train
    cands = []
    for img, lab in image_label_pairs(src):
        if str(img) in used:
            continue
        cls = [l.split()[0] for l in lab.read_text().splitlines() if l.strip()]
        if LEAK_CLS in cls or (not multi and cls.count(PART_CLS) != 1):
            continue
        w, h = Image.open(img).size
        boxes = [b for c, b in yolo_boxes(lab, w, h) if c == PART_CLS
                 and min(b[2] - b[0], b[3] - b[1]) >= lo and max(b[2] - b[0], b[3] - b[1]) <= hi]
        if boxes:
            cands.append((img, lab, boxes))
    if not cands:
        raise SystemExit(f"no usable image in {src or FOLD}: needs a clean class-{PART_CLS} box, no class-{LEAK_CLS} box")
    picked = random.Random(SEED).sample(cands, min(n, len(cands)))
    variants = CORROSION_VARIANTS if multi else VARIANTS_4523 if CLS == "4523" else VARIANTS
    frames = []
    for i, (img, lab, boxes) in enumerate(picked):
        w, h = Image.open(img).size
        box = random.Random(SEED + i).choice(boxes)
        frames.append({"id": i, "image": str(img), "label": str(lab), "size": [w, h],
                       "part_box": list(box), "crop_box": list(pad_box(box, CROP_PAD, w, h)),
                       "variant": variants[i % len(variants)]})
    print(f"size range {lo}..{hi} px, candidates {len(cands)}, picked {len(frames)}")
    return frames


def sam_part_mask(model, proc, device, img: Image.Image, part_box, crop_box, best_of_3=False) -> np.ndarray:
    """SAM 2 outline of the part, returned in crop_box coordinates (H, W) bool.
    best_of_3 (5812 pipes): box + center point, SAM's 3 candidates, keep the highest predicted IoU
    (box alone was empty or off the pipe on 3/10 frames, 2026-12-02)."""
    w, h = img.size
    ctx = pad_box(part_box, SAM_PAD, w, h)
    view = img.crop(ctx)
    rel = [part_box[0] - ctx[0], part_box[1] - ctx[1], part_box[2] - ctx[0], part_box[3] - ctx[1]]
    import torch
    # pipes: also a positive point at the box center (better on 3/10 frames, worse on 1, 2026-12-02)
    pt = dict(input_points=[[[[(rel[0] + rel[2]) / 2, (rel[1] + rel[3]) / 2]]]], input_labels=[[[1]]]) if best_of_3 else {}
    inputs = proc(images=view, input_boxes=[[rel]], **pt, return_tensors="pt").to(device)
    with torch.no_grad():
        out = model(**inputs, multimask_output=best_of_3)
    m = proc.post_process_masks(out.pred_masks.cpu(), inputs["original_sizes"].cpu())[0]
    if best_of_3:                                     # m: (1, 3, H, W), iou_scores: (1, 1, 3)
        m = m[0, int(out.iou_scores[0, 0].argmax())]
    m = m.squeeze().numpy().astype(bool)              # (view_h, view_w)
    full = np.zeros((h, w), bool)
    full[ctx[1]:ctx[3], ctx[0]:ctx[2]] = m
    x1, y1, x2, y2 = crop_box
    return full[y1:y2, x1:x2]


def random_spot_mask(part: np.ndarray, seed: int, tries: int = 20) -> tuple[np.ndarray, str]:
    """P2: a leak shape at a random point inside the part, cut to the part outline.

    The pipeline's inward feather (sigma ~15% of the crop's short side) erases thin
    shapes, so: no 'drip', a larger sub-box, the shape binarised at 20% of its peak,
    and a re-roll until the mask still covers >= 5% of the crop after that feather.
    """
    from defectgen.pipeline import _feather_painted_mask_inward
    from synthleak.mask_generator import MaskParams, ShapeClass, generate_mask
    rng = random.Random(seed)
    H, W = part.shape
    ys, xs = np.nonzero(part)
    shapes = [s for s in ShapeClass if s != ShapeClass.DRIP]
    for t in range(tries):
        k = rng.randrange(len(ys))
        cx, cy = xs[k], ys[k]
        bw, bh = W * rng.uniform(0.5, 0.8), H * rng.uniform(0.5, 0.8)
        sub = (int(max(0, cx - bw / 2)), int(max(0, cy - bh / 2)), int(min(W, cx + bw / 2)), int(min(H, cy + bh / 2)))
        shape = rng.choice(shapes)
        raw = generate_mask(MaskParams(crop_size=(W, H), bbox=sub, shape=shape, seed=seed + 100 * t, coverage=0.8))
        m = ((raw > 0.2 * raw.max()) & part).astype(np.float32)
        if (_feather_painted_mask_inward(m, W, H) > 0.05).mean() >= 0.05:
            return m, shape.value
    raise RuntimeError(f"no P2 mask survived the feather after {tries} tries (seed {seed})")


def overlay(crop: Image.Image, mask: np.ndarray, color=(255, 0, 0)) -> Image.Image:
    a = np.clip(mask, 0, 1)[..., None] * 0.55
    c = np.asarray(crop, np.float32)
    return Image.fromarray((c * (1 - a) + np.array(color, np.float32) * a).astype(np.uint8))


def sheet(rows: list[list[tuple[Image.Image, str]]], path: Path, tile=240):
    font = ImageFont.truetype("arial.ttf", 15)
    cols = max(len(r) for r in rows)
    S = Image.new("RGB", (cols * (tile + 8) + 8, len(rows) * (tile + 30) + 8), "white")
    d = ImageDraw.Draw(S)
    for ri, r in enumerate(rows):
        for ci, (im, cap) in enumerate(r):
            k = tile / max(im.size)  # scale up too: 5812 crops are ~150 px
            t = im.resize((max(1, round(im.width * k)), max(1, round(im.height * k))), Image.LANCZOS)
            x, y = 8 + ci * (tile + 8), 8 + ri * (tile + 30)
            d.text((x, y), cap, fill="black", font=font)
            S.paste(t, (x, y + 20))
    S.save(path)
    print("saved", path)


# ---------------------------------------------------------------- stages

def stage_masks(src: Path | None = None, n: int = N_FRAMES, methods=("P1", "P2"), exclude=()):
    source = str(src or FOLD)
    if (OUT / "frames.json").exists():  # never overwrite another input's frames: its results point at them
        meta = json.loads((OUT / "frames.json").read_text(encoding="utf-8"))
        old = meta.get("source", str(FOLD)), meta.get("n", N_FRAMES)
        if old != (source, n):
            raise SystemExit(f"{OUT} holds {old[1]} frames from {old[0]}; pass --out <new folder> for {n} from {source}")
    import torch
    from transformers import Sam2Model, Sam2Processor
    device = "cuda" if torch.cuda.is_available() else "cpu"
    proc = Sam2Processor.from_pretrained(SAM_ID)
    model = Sam2Model.from_pretrained(SAM_ID).to(device).eval()
    (OUT / "auto_masks").mkdir(parents=True, exist_ok=True)
    pipe = CLS == "5812"
    frames, kept = pick_frames(n * 3 if pipe else n, src, exclude), []  # 5812: spares replace empty masks
    rows = []
    for f in frames:
        if len(kept) == n:
            break
        img = Image.open(f["image"]).convert("RGB")
        crop = img.crop(f["crop_box"])
        part = sam_part_mask(model, proc, device, img, f["part_box"], f["crop_box"], best_of_3=pipe)
        assert part.shape == (crop.height, crop.width), (part.shape, crop.size)
        if pipe and part.mean() < 0.10:
            print(f"skip {Path(f['image']).name[-30:]}: SAM mask covers {part.mean():.0%} of the box")
            continue
        f["id"] = len(kept)
        if pipe:
            f["variant"] = CORROSION_VARIANTS[f["id"] % len(CORROSION_VARIANTS)]
        kept.append(f)
        f["part_coverage"] = round(float(part.mean()), 3)
        masks = [("P1", part.astype(np.float32))]
        if CLS != "5812" and "P2" in methods:  # P2 was rejected and can fail on some parts
            p2, shape = random_spot_mask(part, seed=SEED + f["id"])
            f["p2_coverage"], f["p2_shape"] = round(float(p2.mean()), 3), shape
            masks.append(("P2", p2))
        for name, m in masks:
            p = OUT / "auto_masks" / f"f{f['id']:02d}_{name}.png"
            Image.fromarray((np.clip(m, 0, 1) * 255).astype(np.uint8)).save(p)
            f[f"{name}_mask"] = str(p)
        rows.append([(crop, f"f{f['id']:02d} crop"),
                     (overlay(crop, part), f"P1 whole part ({f['part_coverage']:.0%})")] +
                    ([(overlay(crop, p2), f"P2 {shape}")] if len(masks) == 2 else []))
    leak_src = LEAK_REPO / "synthleak" / "mask_generator.py"
    meta = {"cls": CLS, "min_side": MIN_SIDE, "seed": SEED, "sam": SAM_ID, "fold_train": str(FOLD), "source": source, "n": n,
            "leak_shapes_sha256": hashlib.sha256(leak_src.read_bytes()).hexdigest(), "frames": kept}
    (OUT / "frames.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    sheet(rows, OUT / "preview_masks.png")


def padded(f, mask, pad):
    """Crop = part box + pad per side; the saved mask is placed unchanged at its old position (zero
    around it), so the pipe's frozen symmetric feather fades to ~0 before the crop edge. Without
    this the alpha reached 0.5-0.9 on the crop border = a straight seam across the pipe (2026-12-02)."""
    w, h = f["size"]
    box = pad_box(f["part_box"], pad, w, h)
    big = np.zeros((box[3] - box[1], box[2] - box[0]), np.float32)
    ox, oy = f["crop_box"][0] - box[0], f["crop_box"][1] - box[1]
    assert ox >= 0 and oy >= 0 and oy + mask.shape[0] <= big.shape[0] and ox + mask.shape[1] <= big.shape[1]
    big[oy:oy + mask.shape[0], ox:ox + mask.shape[1]] = mask
    return box, big


def stage_generate(model=None, methods=("P1", "P2"), variant=None, pad=None):
    """variant: same frames and masks, every frame gets this variant.
    pad: wider crop around the same mask, see padded().
    Paste step: color match that keeps the defect; leak classes also get a thinner soft edge and keep the leak
    outside the outline (PROJECT_STATE 7h, 7t). Output folder <model>_<variant>_pad<pad>_<newpaste or restore>."""
    from defectgen.gemini_client import GeminiConfig, load_api_key
    from defectgen.pipeline import DefectJob, PipelinePaths, _adaptive_feather_sigma, run_defect_job
    from defectgen.prompts import CorrosionVariant, OilLeakVariant, PartType
    Variant = CorrosionVariant if CLS == "5812" else OilLeakVariant
    meta = json.loads((OUT / "frames.json").read_text(encoding="utf-8"))
    assert meta.get("cls", "4553") == CLS, f"{OUT} holds frames of class {meta.get('cls')}, not {CLS}"
    cfg = GeminiConfig(api_key=load_api_key(REPO / "api_info.txt"))
    out = OUT  # default model keeps the original layout; another model gets its own folder
    if model:
        cfg.model, out = model, OUT / model
    # 5812 keeps the name "newpaste": its paste did not change, and a new name would pay for its images again
    tag = "_".join(t for t in (variant, pad and f"pad{pad}", "newpaste" if CLS == "5812" else "restore") if t)
    out = out / tag if not model else OUT / f"{model}_{tag}"
    paths = PipelinePaths(out)
    # resume: an image that is already done is never paid for again. New prompt = new --out folder.
    log = out / "results.json"
    old = json.loads(log.read_text(encoding="utf-8")) if log.exists() else []
    results = [r for r in old if r["ok"] and Path(r["final"]).exists()]
    done = {(r["frame"], r["method"]) for r in results}
    for f in meta["frames"]:
        for method in methods:
            if (f["id"], method) in done:
                print(f"frame {f['id']} {method}: already done, skipped")
                continue
            mask = np.asarray(Image.open(f[f"{method}_mask"]), np.float32) / 255.0
            box, sigma = f["crop_box"], None
            if CLS != "5812":
                sigma = max(1.5, min(mask.shape) * LEAK_EDGE)
            if pad:  # wide crop, but feather sigma of the original crop so rust stays in the 003 box
                if CLS == "5812":
                    sigma = _adaptive_feather_sigma(box[2] - box[0], box[3] - box[1])
                box, mask = padded(f, mask, pad)
            job = DefectJob(image_path=f["image"], segment_bbox=tuple(box), segment_index=f["id"],
                            feather_sigma=sigma, linear_color=True,
                            restore_box=None if CLS == "5812" else tuple(f["part_box"]),
                            variant=Variant(variant or f["variant"]), part_type=PartType(PART_TYPE),
                            seed=SEED, variant_idx={"P1": 1, "P2": 2}[method], custom_mask=mask)
            print(f"[{len(results)+1}/{len(methods)*len(meta['frames'])}] frame {f['id']} {method}: waiting for Gemini "
                  f"(can take up to ~5 min)...", flush=True)
            try:
                r = run_defect_job(job, cfg, paths, REPO / "prompts.json")
                print("   ok", r.final_path, flush=True)
                results.append({"frame": f["id"], "method": method, "final": r.final_path, "ok": True})
            except Exception as e:  # noqa: BLE001  keep going; one failed call must not lose the batch
                results.append({"frame": f["id"], "method": method, "error": repr(e), "ok": False})
                print("FAILED", f["id"], method, e)
            log.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(sum(r["ok"] for r in results), "ok of", len(results))


def stage_review():
    """Owner chose to skip the hand-mask control (2026-11-26): open review, one row per
    frame = original | P1 result | P2 result (crops at the generation box)."""
    meta = json.loads((OUT / "frames.json").read_text(encoding="utf-8"))
    done = {(r["frame"], r["method"]): r["final"]
            for r in json.loads((OUT / "results.json").read_text(encoding="utf-8")) if r["ok"]}
    blank = Image.new("RGB", (10, 10), (200, 200, 200))
    rows = []
    for f in meta["frames"]:
        box, i = f["crop_box"], f["id"]
        res = {m: Image.open(done[(i, m)]).convert("RGB").crop(box) if (i, m) in done else blank
               for m in ("P1", "P2")}
        rows.append([(Image.open(f["image"]).convert("RGB").crop(box), f"f{i:02d} original ({f['variant']})"),
                     (res["P1"], "P1 whole part" + ("" if (i, "P1") in done else " FAILED")),
                     (res["P2"], f"P2 {f['p2_shape']}" + ("" if (i, "P2") in done else " FAILED"))])
    for k in range(0, len(rows), 5):   # two sheets of 5 frames so tiles stay large
        sheet(rows[k:k + 5], OUT / f"review_{k // 5 + 1}.png", tile=360)


def stage_compare(models):
    """original | default-model P1 | P1 of each model in `models` (comma list), same frames and masks."""
    models = models.split(",")
    meta = json.loads((OUT / "frames.json").read_text(encoding="utf-8"))
    load = lambda d: {r["frame"]: r["final"] for r in json.loads((d / "results.json").read_text(encoding="utf-8"))
                      if r["ok"] and r["method"] == "P1"}
    cols = ([("Pro P1", load(OUT))] if (OUT / "results.json").exists() else []) + \
        [(f"{m} AFTER" if CLS == "5812" else f"{m} P1", load(OUT / m)) for m in models]
    blank = Image.new("RGB", (10, 10), (200, 200, 200))
    rows = []
    for f in meta["frames"]:
        i, (w, h) = f["id"], f["size"]
        box = list(pad_box(f["crop_box"], 0.6, w, h)) if CLS == "5812" else f["crop_box"]
        orig = Image.open(f["image"]).convert("RGB").crop(box)
        if CLS == "5812":  # small boxes: show context, outline the 003 box on the BEFORE tile only
            pb = f["part_box"]
            ImageDraw.Draw(orig).rectangle([pb[0] - box[0], pb[1] - box[1], pb[2] - box[0], pb[3] - box[1]],
                                           outline="yellow", width=2)
        rows.append([(orig, f"f{i:02d} BEFORE 003 ({f['variant']})" if CLS == "5812"
                      else f"f{i:02d} original ({f['variant']})")] +
                    [(Image.open(d[i]).convert("RGB").crop(box) if i in d else blank, name + ("" if i in d else " FAILED"))
                     for name, d in cols])
    for k in range(0, len(rows), 5):
        sheet(rows[k:k + 5], OUT / models[-1] / f"compare_{k // 5 + 1}.png", tile=300)


def stage_labels(model, dest: Path):
    """Copy the images of one result folder that are not in rejected.json, with their YOLO labels, to dest/."""
    res = OUT / model
    rej = res / "rejected.json"
    rejected = set(json.loads(rej.read_text())) if rej.exists() else set()
    meta = json.loads((OUT / "frames.json").read_text(encoding="utf-8"))
    assert meta.get("cls", "4553") == CLS, f"{OUT} holds frames of class {meta.get('cls')}, not {CLS}"
    frames = {f["id"]: f for f in meta["frames"]}
    for d in ("images", "labels"):
        (dest / d).mkdir(parents=True, exist_ok=True)
    n = 0
    for r in json.loads((res / "results.json").read_text(encoding="utf-8")):
        if not r["ok"] or r["frame"] in rejected:
            continue
        f, img = frames[r["frame"]], Path(r["final"])
        text = Path(f["label"]).read_bytes().decode("utf-8")
        new = relabel(text, PART_CLS, LEAK_CLS, f["part_box"], *f["size"])
        (dest / "labels" / f"{img.stem}.txt").write_bytes(new.encode("utf-8"))
        shutil.copy2(img, dest / "images" / img.name)
        n += 1
    print(f"{n} labelled images, {len(rejected)} rejected -> {dest}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["masks", "generate", "review", "compare", "labels"])
    ap.add_argument("--model", help="Gemini model; non-default output goes to <out>/<model>/")
    ap.add_argument("--methods", default="P1,P2")
    ap.add_argument("--cls", default="4553", choices=sorted(CLASSES))
    ap.add_argument("--variant", help="generate: override every frame's variant (own output folder)")
    ap.add_argument("--pad", type=float, help="generate: crop = part box + PAD per side, same mask (seam fix)")
    ap.add_argument("--n", type=int, default=N_FRAMES, help="masks: how many images to pick")
    ap.add_argument("--dest", type=Path, default=REPO / "synthetic_data" / "training_set" / "new_round",
                    help="labels: where images/ and labels/ go; one folder per round")
    ap.add_argument("--exclude", type=Path, nargs="*", default=[],
                    help="masks: frames.json of earlier batches, their photos are not used again")
    ap.add_argument("--images", type=Path, help="masks: one image or a folder (YOLO .txt labels needed); "
                                                "default fold_1 train")
    ap.add_argument("--out", type=Path, help="output folder for every stage; default generation_steps/<code>_<name>/pilot")
    a = ap.parse_args()
    CLS = a.cls
    PART_CLS, LEAK_CLS, PART_TYPE, OUT, MIN_SIDE = CLASSES[CLS]
    OUT = a.out or OUT
    if a.stage == "masks":
        stage_masks(a.images, a.n, tuple(a.methods.split(",")), a.exclude)
    elif a.stage == "generate":
        stage_generate(a.model, tuple(a.methods.split(",")), a.variant, a.pad)
    elif a.stage == "labels":
        stage_labels(a.model, a.dest)
    elif a.stage == "compare":
        stage_compare(a.model)
    else:
        stage_review()
