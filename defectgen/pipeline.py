"""
Single-segment job orchestrator for UVSS defect synthesis.

v4 pipe-edit architecture (May 2026):
  1. Crop the chosen segment from the full UVSS image
  2. Generate a soft-edged mask covering the segment (or use hand-painted mask)
  3. Load any user-picked reference images (UVSS-domain defect crops)
  4. Build the defect+part-aware prompt (instructions + few-shot preamble if refs present)
  5. Call Gemini with the crop as target_image + references as style guides.
     Gemini edits the real part, adding the defect while (ideally) preserving geometry.
  6. Compositor: mask-composite Gemini's output over the original crop.
       final = gemini * mask + original * (1 - mask)
     Inside mask → Gemini's edited part. Outside mask → original pixels unchanged.
  7. Paste back into the full UVSS frame
  8. Save outputs (crop, mask, gemini_raw, prompt.txt, final, label JSON)

One DefectJob = ONE selected segment = ONE final image. If the user selects
N segments in the GUI, N separate jobs are enqueued.

v8 (May 2026) — forked from synthetic_corrosion_generator@v7 and extended to
support multiple defect families. Each job carries a `part_type`; the defect
type is auto-derived from `PART_DEFECT_TYPE` (one defect per part). The job
stamps `part_type`, `defect_type`, and `defect_class_code` (5812 / 5822 /
4553) into the output label JSON. Output stems are unchanged from v7 — they
include the part tag (exh / mfl / fd) and variant name; the defect family
is implied by the part.

Pipe-corrosion behaviour is FROZEN — for (EXHAUST_PIPE, CORROSION) jobs the
image-generation pipeline is byte-identical to v7. Only label JSON gains
two new metadata fields (`defect_type`, etc.); image bytes are untouched.
Exceptions, opt-in only, defaults keep v7 bytes: DefectJob.feather_sigma
(2026-12-02) overrides the feather sigma, see _feather_painted_mask;
DefectJob.linear_color (2026-12-03) changes the color match, see
compositor._match_linear; DefectJob.restore_box (2026-12-03) keeps the leak
outside the outline, see _restored_alpha. All say why / how / revert.
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image

from .compositor import composite, match_colors, paste_back, unedited_pixels
from .gemini_client import GeminiConfig, call_gemini
from .mask_generator import generate_corrosion_mask
from .prompts import (PART_DEFECT_CODES, PART_DEFECT_TYPE, PART_LABEL_CODES,
                       PART_STEM_TAGS, CorrosionVariant, DefectType,
                       OilLeakVariant, PartType, Variant, build_prompt,
                       load_prompts)

log = logging.getLogger(__name__)

# 99.9th percentile of darkening where Gemini drew no leak, 10 control images (PROJECT_STATE.md 7t)
LEAK_DARKER = 13


# ---------------------------------------------------------------------------
# Job description
# ---------------------------------------------------------------------------


@dataclass
class DefectJob:
    """Everything needed to generate one synthetic defect image.

    The defect family is derived from `part_type` via PART_DEFECT_TYPE (one
    defect per part), so the GUI only ever needs to set `part_type` and
    `variant` — the defect_type follows.
    """

    image_path: str                              # full UVSS image
    segment_bbox: tuple[int, int, int, int]      # user-drawn bbox (full-image coords)
    segment_index: int                           # which 0..N-1 segment of this submit
    variant: Variant                             # CorrosionVariant or OilLeakVariant
    part_type: PartType = PartType.EXHAUST_PIPE
    reference_image_paths: list[str] = field(default_factory=list)
    edge_softness: float = 8.0
    coverage: float = 0.85
    seed: int = 0
    variant_idx: int = 0   # 0..N-1 if multiple variants-per-submit
    # Optional hand-painted mask in CROP coordinates (H, W) float32 [0, 1].
    # When supplied, the pipeline uses this verbatim instead of generating a
    # procedural elliptical mask. Not serialised in to_dict (numpy array).
    custom_mask: np.ndarray | None = None
    # Optional override of the feather sigma (px). None = frozen v7 behaviour (sigma = 15% of the
    # crop's short side). Added 2026-12-02, see _feather_painted_mask; all parts since 2026-12-03.
    feather_sigma: float | None = None
    # Opt-in color match that ignores the painted defect (2026-12-03). See compositor._match_linear.
    linear_color: bool = False
    # Opt-in, oil leaks only: keep the leak Gemini drew outside the outline, inside this box
    # (full-image coords, the future label box). See _restored_alpha (2026-12-03).
    restore_box: tuple[int, int, int, int] | None = None

    @property
    def defect_type(self) -> DefectType:
        """Auto-derived from part_type — one defect per part."""
        return PART_DEFECT_TYPE[self.part_type]

    def to_dict(self) -> dict:
        # exclude custom_mask (numpy array) from the JSON sidecar; record a flag instead
        d = {k: v for k, v in asdict(self).items() if k != "custom_mask"}
        if self.feather_sigma is None:  # keep default label JSON identical to before 2026-12-02
            del d["feather_sigma"]
        if not self.linear_color:  # same, before 2026-12-03
            del d["linear_color"]
        if self.restore_box is None:
            del d["restore_box"]
        d["variant"] = self.variant.value
        d["part_type"] = self.part_type.value
        d["defect_type"] = self.defect_type.value
        d["defect_class_code"] = PART_DEFECT_CODES[self.part_type]
        d["label_class_code"] = PART_LABEL_CODES[self.part_type]
        d["used_custom_mask"] = self.custom_mask is not None
        return d


# Backwards-compatible alias for any caller that imports CorrosionJob.
# New code should use DefectJob directly.
CorrosionJob = DefectJob


@dataclass
class DefectJobResult:
    job: DefectJob
    final_path: str
    mask_path: str
    gemini_raw_path: str
    prompt_path: str
    label_path: str
    duration_s: float


CorrosionJobResult = DefectJobResult  # alias


# ---------------------------------------------------------------------------
# Batch job: multiple segments → ONE merged final image + ONE label JSON
# ---------------------------------------------------------------------------


@dataclass
class DefectBatchJob:
    """A batch that applies the SAME defect/variant to N selected segments of
    one image into ONE merged output.

    All segments share variant, references, edge_softness, and seed (the seed
    is offset internally so each segment's Gemini call is still independent).
    Per-segment crops, masks, and Gemini raws are saved for traceability.
    """

    image_path: str
    bboxes: list[tuple[int, int, int, int]]
    segment_indices: list[int]
    custom_masks: list[np.ndarray]
    variant: Variant
    part_type: PartType = PartType.EXHAUST_PIPE
    reference_image_paths: list[str] = field(default_factory=list)
    edge_softness: float = 8.0
    seed: int = 0
    variant_idx: int = 0

    @property
    def defect_type(self) -> DefectType:
        return PART_DEFECT_TYPE[self.part_type]

    def __post_init__(self) -> None:
        n = len(self.bboxes)
        if not (len(self.segment_indices) == n == len(self.custom_masks)):
            raise ValueError(
                f"bboxes ({len(self.bboxes)}), segment_indices "
                f"({len(self.segment_indices)}), and custom_masks "
                f"({len(self.custom_masks)}) must all be the same length"
            )
        if n == 0:
            raise ValueError("DefectBatchJob requires at least one segment")

    def to_dict(self) -> dict:
        return {
            "image_path": self.image_path,
            "bboxes": [list(b) for b in self.bboxes],
            "segment_indices": list(self.segment_indices),
            "variant": self.variant.value,
            "part_type": self.part_type.value,
            "defect_type": self.defect_type.value,
            "defect_class_code": PART_DEFECT_CODES[self.part_type],
            "label_class_code": PART_LABEL_CODES[self.part_type],
            "reference_image_paths": list(self.reference_image_paths),
            "edge_softness": self.edge_softness,
            "seed": self.seed,
            "variant_idx": self.variant_idx,
            "n_segments": len(self.bboxes),
        }


CorrosionBatchJob = DefectBatchJob  # alias


@dataclass
class DefectBatchJobResult:
    job: DefectBatchJob
    final_path: str
    label_path: str
    per_segment_paths: list[dict]
    duration_s: float


CorrosionBatchJobResult = DefectBatchJobResult  # alias


# ---------------------------------------------------------------------------
# Output paths
# ---------------------------------------------------------------------------


@dataclass
class PipelinePaths:
    output_root: Path
    masks: Path = field(init=False)
    crops: Path = field(init=False)
    gemini_raw: Path = field(init=False)
    final: Path = field(init=False)
    labels: Path = field(init=False)
    logs: Path = field(init=False)

    def __post_init__(self) -> None:
        self.masks = self.output_root / "masks"
        self.crops = self.output_root / "crops"
        self.gemini_raw = self.output_root / "gemini_raw"
        self.final = self.output_root / "final"
        self.labels = self.output_root / "labels"
        self.logs = self.output_root / "logs"
        for p in (self.masks, self.crops, self.gemini_raw,
                  self.final, self.labels, self.logs):
            p.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Job runner
# ---------------------------------------------------------------------------


def _stem_for_job(job: DefectJob) -> str:
    base = Path(job.image_path).stem
    tag = PART_STEM_TAGS[job.part_type]
    return (
        f"{base}_{tag}_seg{job.segment_index:02d}_"
        f"{job.variant.value}_v{job.variant_idx:03d}_s{job.seed}"
    )


def run_defect_job(
    job: DefectJob,
    gemini_cfg: GeminiConfig,
    paths: PipelinePaths,
    prompts_path: Path,
) -> DefectJobResult:
    """Run the pipeline for one DefectJob. Synchronous. Raises on failure."""
    started = datetime.now()
    stem = _stem_for_job(job)
    timestamp = started.strftime("%Y%m%d_%H%M%S")
    log.info(
        "[start] %s seg=%d variant=%s refs=%d seed=%d v=%d",
        Path(job.image_path).name, job.segment_index, job.variant.value,
        len(job.reference_image_paths), job.seed, job.variant_idx,
    )

    # 1. Crop the chosen exhaust-pipe segment
    full_img = Image.open(job.image_path).convert("RGB")
    x1, y1, x2, y2 = job.segment_bbox
    crop = full_img.crop((x1, y1, x2, y2))
    crop_w, crop_h = crop.size
    crop_path = paths.crops / f"{stem}_crop.png"
    crop.save(crop_path)
    log.info("[%s] cropped %dx%d", stem, crop_w, crop_h)

    # 2. Mask — hand-painted (if the GUI provided one) or procedural fallback.
    if job.custom_mask is not None:
        # Validate dimensions; resample if the painter's mask was at a different size.
        if job.custom_mask.shape != (crop_h, crop_w):
            log.warning(
                "[%s] custom mask shape %s != crop (%d,%d); resizing",
                stem, job.custom_mask.shape, crop_h, crop_w,
            )
            mask_img = Image.fromarray(
                (np.clip(job.custom_mask, 0, 1) * 255).astype(np.uint8)
            ).resize((crop_w, crop_h), Image.BICUBIC)
            mask = np.asarray(mask_img, dtype=np.float32) / 255.0
        else:
            mask = job.custom_mask.astype(np.float32)
        # Pipe keeps the original symmetric feather (frozen — v7 pipe outputs
        # validated against this exact behaviour). Every other part type
        # (muffler, final-drive, anything added later) uses inward-only
        # feathering to prevent Gemini-edited background from bleeding past
        # the painted boundary on large irregular crops.
        outline = mask
        if job.part_type == PartType.EXHAUST_PIPE:
            mask = _feather_painted_mask(mask, crop_w, crop_h, sigma=job.feather_sigma)
        else:
            mask = _feather_painted_mask_inward(mask, crop_w, crop_h, sigma=job.feather_sigma)
        log.info("[%s] using hand-painted mask (coverage=%.1f%%, feather=%.1fpx)",
                 stem, (mask > 0.05).mean() * 100,
                 job.feather_sigma or _adaptive_feather_sigma(crop_w, crop_h))
    else:
        mask = generate_corrosion_mask(
            crop_size=(crop_w, crop_h),
            seed=job.seed,
            edge_softness=_adaptive_feather_sigma(crop_w, crop_h),
            coverage=job.coverage,
        )
        outline = mask
    fit = unedited_pixels(outline) if job.linear_color else None  # raises before the paid Gemini call
    mask_path = paths.masks / f"{stem}_mask.png"
    Image.fromarray((mask * 255).astype(np.uint8)).save(mask_path)

    # 3. Load reference images (if any)
    ref_images: list[Image.Image] = []
    for rp in job.reference_image_paths:
        try:
            ref_images.append(Image.open(rp).convert("RGB"))
        except Exception as e:  # noqa: BLE001
            log.warning("could not load reference %s: %s", rp, e)

    # 4. Build the defect+part-aware prompt (with few-shot preamble if refs attached)
    variant_prompts = load_prompts(prompts_path, job.defect_type, job.part_type)
    variant_text = variant_prompts[job.variant]
    prompt = build_prompt(
        job.defect_type, job.part_type, variant_text,
        n_reference_images=len(ref_images),
    )
    prompt_path = paths.gemini_raw / f"{stem}_{timestamp}_prompt.txt"
    prompt_path.write_text(prompt, encoding="utf-8")

    # 5. Call Gemini — v4 pipe-edit architecture: send the pipe crop as the
    #    target image. Gemini edits the real pipe to add corrosion while
    #    preserving geometry. References provide color/texture style guidance.
    gemini_out = call_gemini(
        gemini_cfg,
        prompt,
        target_image=crop,
        reference_images=ref_images,
    )
    gemini_raw_path = paths.gemini_raw / f"{stem}_{timestamp}_gemini.png"
    gemini_out.save(gemini_raw_path)

    # 6. Mask composite — Gemini's pixels inside mask, original pixels outside.
    #    final = gemini * mask + original * (1 - mask)
    if job.restore_box is not None:
        bx1, by1, bx2, by2 = job.restore_box
        box = np.zeros((crop_h, crop_w), bool)
        box[max(0, by1 - y1):by2 - y1, max(0, bx1 - x1):bx2 - x1] = True
        matched = match_colors(crop, gemini_out, fit)
        mask = np.maximum(mask, _restored_alpha(np.asarray(crop, np.float32), matched, outline > 0.5, box))
        Image.fromarray((mask * 255).astype(np.uint8)).save(mask_path)
    composited_crop = composite(crop, gemini_out, mask, fit,
                                trimmed=job.part_type == PartType.EXHAUST_PIPE)

    # 7. Paste back into the full UVSS frame
    final_full = paste_back(full_img, composited_crop, job.segment_bbox)
    final_path = paths.final / f"{stem}_{timestamp}_synthetic.jpg"
    final_full.save(final_path, quality=95)

    # 8. Persist the label
    label_path = paths.labels / f"{stem}.json"
    label_data = job.to_dict() | {
        "stem": stem,
        "timestamp": timestamp,
        "final_path": str(final_path),
        "mask_path": str(mask_path),
        "gemini_raw_path": str(gemini_raw_path),
        "prompt_path": str(prompt_path),
    }
    label_path.write_text(json.dumps(label_data, indent=2, ensure_ascii=False), encoding="utf-8")

    duration = (datetime.now() - started).total_seconds()
    log.info("[done] %s in %.1fs -> %s", stem, duration, final_path.name)
    return DefectJobResult(
        job=job,
        final_path=str(final_path),
        mask_path=str(mask_path),
        gemini_raw_path=str(gemini_raw_path),
        prompt_path=str(prompt_path),
        label_path=str(label_path),
        duration_s=duration,
    )


# Backwards-compatible alias for the v7 function name.
run_corrosion_job = run_defect_job


# ---------------------------------------------------------------------------
# Batch runner
# ---------------------------------------------------------------------------


def _batch_stem_for_job(job: DefectBatchJob) -> str:
    base = Path(job.image_path).stem
    tag = PART_STEM_TAGS[job.part_type]
    segs = "-".join(f"{i:02d}" for i in job.segment_indices)
    return f"{base}_{tag}_segs{segs}_{job.variant.value}_v{job.variant_idx:03d}_s{job.seed}"


def _adaptive_feather_sigma(crop_w: int, crop_h: int) -> float:
    """Choose a Gaussian-blur sigma proportional to the crop's smaller side.

    The user wants painted-mask boundaries to fade as gradually as is sensible
    for the crop. A fixed sigma either over- or under-blurs depending on crop
    size. Scaling to ~15% of the shorter side gives a soft transition that
    spans a substantial fraction of the crop while still leaving a clearly
    corroded interior after the peak is renormalised to 0.95.
    """
    return max(8.0, min(crop_w, crop_h) * 0.15)


def _feather_painted_mask(
    mask: np.ndarray, crop_w: int, crop_h: int, sigma: float | None = None,
) -> np.ndarray:
    """Gaussian-blur a painted mask, then renormalise its peak to 0.95.

    Renormalisation matters because heavy blurring drops the peak alpha (alpha
    spreads outward). Without renormalisation, very soft blurs would barely
    composite Gemini's output at all.

    NOTE: This is the EXHAUST-PIPE feather. The behaviour is symmetric (alpha
    spreads both inward and outward from the painted boundary). Pipe outputs
    have been validated against this exact behaviour — do not modify. For
    muffler crops, see `_feather_painted_mask_inward` instead.

    CHANGE 2026-12-02 (owner Bek approved): optional `sigma` argument.
      WHY: for 5812 the SAM mask touched the crop border, so the alpha stayed
        0.4-0.9 there and the rust ended in a straight seam across the pipe.
        A wider crop around the same mask fixes the seam, but the default
        sigma grows with the crop and spread 43% of the alpha outside the
        003 label box (8% before). Passing the sigma of the ORIGINAL small
        crop keeps the seam fix and puts the spread back to 14% of alpha
        (5% of pixels above 0.3). Numbers: PROJECT_STATE.md section 7f.
      HOW: `sigma=None` (default) computes the same adaptive sigma as before,
        so every existing caller is byte-identical (proved with a mocked-
        Gemini run: mask, final JPG and label JSON hashes unchanged).
        Callers opt in via DefectJob.feather_sigma (only
        tools/auto_mask_pilot.py uses it).
      REVERT (search "feather_sigma" / "2026-12-02" in this file): remove the
        `sigma` parameter here and restore the plain
        `sigma = _adaptive_feather_sigma(crop_w, crop_h)` line; remove the
        DefectJob.feather_sigma field, the 2 lines in to_dict, the
        `sigma=job.feather_sigma` argument and `job.feather_sigma or` in the
        log call in run_defect_job, and the feather_sigma note in the module
        docstring. Then in tools/auto_mask_pilot.py remove `feather_sigma=`
        and the `sigma` lines in stage_generate.
    """
    if sigma is None:
        sigma = _adaptive_feather_sigma(crop_w, crop_h)
    if sigma <= 0:
        return mask
    from PIL import ImageFilter
    mp = Image.fromarray((np.clip(mask, 0, 1) * 255).astype(np.uint8))
    mp = mp.filter(ImageFilter.GaussianBlur(radius=sigma))
    blurred = np.asarray(mp, dtype=np.float32) / 255.0
    if blurred.max() > 0:
        blurred = np.clip(blurred / blurred.max() * 0.95, 0.0, 1.0)
    return blurred


def _feather_painted_mask_inward(
    mask: np.ndarray, crop_w: int, crop_h: int, sigma: float | None = None,
) -> np.ndarray:
    """Inward-only feather for muffler crops.

    Muffler crops are large; the symmetric pipe feather sigma (~15% of the
    shorter side) would spread alpha tens of pixels OUTSIDE the user's painted
    boundary, causing Gemini's edited background to bleed into surroundings
    in the final composite.

    Inward-only behaviour: alpha is 0 outside AND on the painted boundary,
    then ramps smoothly up to ~0.95 inside the painted region. The outer
    edge of Gemini's contribution is exactly the user's painted boundary —
    no bleed beyond.

    Algorithm:
      1. Binary-threshold the painted mask at 0.5.
      2. Gaussian-blur the binary -> a smooth ramp centred on the boundary
         (0.5 at the boundary, 1.0 deep inside, 0.0 deep outside).
      3. Shift the 0.5 contour to 0: clip(2*(blur - 0.5), 0, 1). Now alpha
         is exactly 0 at the boundary and ramps up inward only.
      4. Renormalise peak to 0.95.

    CHANGE 2026-12-03 (owner Bek approved): optional `sigma`, None = as before.
      WHY: leaks often start at the part's edge, and the wide default fade
        erased them. Numbers: PROJECT_STATE.md 7h. REVERT: see _match_linear.
    """
    if sigma is None:
        sigma = _adaptive_feather_sigma(crop_w, crop_h)
    if sigma <= 0:
        return mask
    from PIL import ImageFilter
    binary = (mask > 0.5).astype(np.uint8) * 255
    bp = Image.fromarray(binary).filter(ImageFilter.GaussianBlur(radius=sigma))
    blurred = np.asarray(bp, dtype=np.float32) / 255.0
    inward = np.clip(2.0 * (blurred - 0.5), 0.0, 1.0)
    if inward.max() > 0:
        inward = inward / inward.max() * 0.95
    return inward


def _restored_alpha(
    clean: np.ndarray, matched: np.ndarray, outline: np.ndarray, box: np.ndarray,
) -> np.ndarray:
    """Paste strength for the whole leak Gemini drew, also where it leaves the part outline.

    Added 2026-12-03 (owner Bek approved).
      WHY: the outline can miss a piece of the part, and the leak there was cut off. On
        4553 f08 only 25% of the leak's darkness was left. Numbers: PROJECT_STATE.md 7q, 7t.
      HOW: leak = darker than the clean crop by more than LEAK_DARKER, inside `box`, and
        connected to leak inside the outline. Grow it a little, then soft edge.
      REVERT: delete this function, LEAK_DARKER, DefectJob.restore_box and its lines in to_dict and
        run_defect_job, and `restore_box=` in tools/auto_mask_pilot.py.
    """
    from scipy import ndimage as ndi  # not needed by the GUI
    h, w = outline.shape
    darker = ndi.gaussian_filter((clean - matched).mean(2), 2) > LEAK_DARKER
    leak = ndi.binary_opening(darker, iterations=2) & box
    blobs, _ = ndi.label(leak)
    touching = np.unique(blobs[outline & leak])
    # shortcut: 2% soft edge and 1.5x growth are choices, not measured; revisit if edges look wrong.
    sigma = max(2.0, min(h, w) * 0.02)
    grown = ndi.binary_dilation(np.isin(blobs, touching), iterations=round(1.5 * sigma)) & box
    return _feather_painted_mask_inward(grown.astype(np.float32), w, h, sigma=sigma)


def _prepare_mask(
    raw_mask: np.ndarray,
    crop_w: int,
    crop_h: int,
    edge_softness: float = 0.0,
    part_type: PartType | None = None,
) -> np.ndarray:
    """Resize a painted mask to crop size if needed, then feather adaptively.

    edge_softness is accepted for backwards compatibility but ignored — feather
    sigma is computed adaptively from crop dimensions.

    Exhaust pipe uses the original symmetric feather (frozen — v7 outputs
    validated against this exact behaviour). Every other part (muffler,
    final-drive, future additions) uses the inward-only feather to avoid
    background bleed on large irregular crops. None/unknown defaults to the
    pipe path so any legacy caller behaves as before.
    """
    if raw_mask.shape != (crop_h, crop_w):
        mask_pil = Image.fromarray(
            (np.clip(raw_mask, 0, 1) * 255).astype(np.uint8)
        ).resize((crop_w, crop_h), Image.BICUBIC)
        mask = np.asarray(mask_pil, dtype=np.float32) / 255.0
    else:
        mask = raw_mask.astype(np.float32)
    if part_type is None or part_type == PartType.EXHAUST_PIPE:
        return _feather_painted_mask(mask, crop_w, crop_h)
    return _feather_painted_mask_inward(mask, crop_w, crop_h)


def run_defect_batch_job(
    job: DefectBatchJob,
    gemini_cfg: GeminiConfig,
    paths: PipelinePaths,
    prompts_path: Path,
) -> DefectBatchJobResult:
    """Process all segments of a batch and produce ONE merged synthetic image.

    Each segment goes through crop → Gemini → composite individually. The
    composited per-segment crops are pasted into a single running copy of the
    full image so the final output has all selected segments edited.

    Per-segment artifacts (crop, mask, gemini_raw, prompt) are saved for
    traceability. Only ONE final image and ONE label JSON are produced.
    """
    started = datetime.now()
    timestamp = started.strftime("%Y%m%d_%H%M%S")
    batch_stem = _batch_stem_for_job(job)

    log.info(
        "[batch start] %s n_segments=%d variant=%s seed=%d",
        Path(job.image_path).name, len(job.bboxes), job.variant.value, job.seed,
    )

    full_img = Image.open(job.image_path).convert("RGB")
    running_full = full_img.copy()

    # Load references once — shared by every segment in the batch.
    ref_images: list[Image.Image] = []
    for rp in job.reference_image_paths:
        try:
            ref_images.append(Image.open(rp).convert("RGB"))
        except Exception as e:  # noqa: BLE001
            log.warning("could not load reference %s: %s", rp, e)

    variant_prompts = load_prompts(prompts_path, job.defect_type, job.part_type)
    variant_text = variant_prompts[job.variant]
    prompt = build_prompt(
        job.defect_type, job.part_type, variant_text,
        n_reference_images=len(ref_images),
    )

    per_segment_paths: list[dict] = []

    for si, (seg_idx, bbox, raw_mask) in enumerate(
        zip(job.segment_indices, job.bboxes, job.custom_masks)
    ):
        seg_stem = f"{batch_stem}_seg{seg_idx:02d}"
        x1, y1, x2, y2 = bbox
        # Crop from the ORIGINAL clean frame — Gemini and the per-segment
        # compositor must not see partially-corroded state from earlier
        # iterations. The running frame is only used as the paste-back canvas.
        crop = full_img.crop((x1, y1, x2, y2))
        crop_w, crop_h = crop.size

        crop_path = paths.crops / f"{seg_stem}_crop.png"
        crop.save(crop_path)

        mask = _prepare_mask(
            raw_mask, crop_w, crop_h, job.edge_softness, part_type=job.part_type,
        )
        mask_path = paths.masks / f"{seg_stem}_mask.png"
        Image.fromarray((mask * 255).astype(np.uint8)).save(mask_path)

        prompt_path = paths.gemini_raw / f"{seg_stem}_{timestamp}_prompt.txt"
        prompt_path.write_text(prompt, encoding="utf-8")

        log.info(
            "[batch %s] seg %d/%d (idx=%d) -> calling Gemini",
            batch_stem, si + 1, len(job.bboxes), seg_idx,
        )
        gemini_out = call_gemini(
            gemini_cfg,
            prompt,
            target_image=crop,
            reference_images=ref_images,
        )
        gemini_raw_path = paths.gemini_raw / f"{seg_stem}_{timestamp}_gemini.png"
        gemini_out.save(gemini_raw_path)

        composited_crop = composite(crop, gemini_out, mask)
        running_full = paste_back(running_full, composited_crop, bbox)

        per_segment_paths.append({
            "segment_index": seg_idx,
            "bbox": list(bbox),
            "crop_path": str(crop_path),
            "mask_path": str(mask_path),
            "gemini_raw_path": str(gemini_raw_path),
            "prompt_path": str(prompt_path),
        })

    final_path = paths.final / f"{batch_stem}_{timestamp}_synthetic.jpg"
    running_full.save(final_path, quality=95)

    label_path = paths.labels / f"{batch_stem}.json"
    label_data = job.to_dict() | {
        "batch_stem": batch_stem,
        "timestamp": timestamp,
        "final_path": str(final_path),
        "segments": per_segment_paths,
    }
    label_path.write_text(
        json.dumps(label_data, indent=2, ensure_ascii=False), encoding="utf-8",
    )

    duration = (datetime.now() - started).total_seconds()
    log.info(
        "[batch done] %s n_segments=%d in %.1fs -> %s",
        batch_stem, len(job.bboxes), duration, final_path.name,
    )
    return DefectBatchJobResult(
        job=job,
        final_path=str(final_path),
        label_path=str(label_path),
        per_segment_paths=per_segment_paths,
        duration_s=duration,
    )


# Backwards-compatible alias for the v7 function name.
run_corrosion_batch_job = run_defect_batch_job
