"""
Mask-guided compositor for exhaust-pipe corrosion.

v4 pipe-edit + histogram matching (May 2026)
--------------------------------------------
Gemini receives the real UVSS pipe crop and edits it to add corrosion.
The compositor does three things in order:

  1. Resize Gemini's output to match the crop dimensions.
  2. Histogram-match Gemini's output to the original UVSS crop — this maps
     Gemini's natural-photo pixel distribution (warm, bright, daylight) into
     the UVSS scanner color domain (cold, dark, near-black) while preserving
     the spatial texture pattern (the corrosion variation Gemini generated).
  3. Alpha-blend the domain-corrected output with the original:
       final = matched_gemini * mask + original * (1 - mask)

Why histogram matching is necessary:
  Gemini is a natural-image model. Regardless of prompt instructions, it outputs
  in natural-photo color space. The original UVSS crop has a completely different
  pixel distribution — narrow-band scanner illuminant, near-black background,
  very low overall brightness. Direct blending without domain alignment produces
  the "wallpaper" effect: the masked region looks like a warm-toned photograph
  pasted onto a dark scanner image because it literally is.

  Histogram matching is a monotone per-channel transform. It forces Gemini's
  absolute pixel values into the UVSS domain while keeping the RANK ORDER of
  pixels unchanged. Rank order preservation is critical: if pixel A was darker
  than pixel B in Gemini's output (A is less corroded than B), A will still be
  darker after matching. The corrosion texture pattern is fully preserved — only
  the overall color and brightness range changes.
"""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageFilter


def _to_array(img: Image.Image) -> np.ndarray:
    return np.asarray(img.convert("RGB"), dtype=np.float32)


def _to_image(arr: np.ndarray) -> Image.Image:
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB")


def _match_histograms(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Map source's per-channel pixel distribution to match target's.

    Both arrays: (H, W, 3) float32 in [0, 255].

    Algorithm per channel:
      - Rank all source pixels by value → empirical source CDF.
      - Rank all target pixels by value → empirical target CDF.
      - For each source pixel, find the target value at the same normalised
        CDF position (rank / total). This is a monotone rank-based mapping.
      - Scatter the mapped values back to original spatial positions.

    The transform is monotone: pixel rank order is preserved, so Gemini's
    spatial corrosion texture pattern survives intact.
    """
    matched = np.empty_like(source)
    for c in range(3):
        src_flat = source[..., c].ravel().astype(np.float64)
        tgt_flat = target[..., c].ravel().astype(np.float64)

        n_src = len(src_flat)
        n_tgt = len(tgt_flat)

        # Sort source; remember which spatial index each sorted position came from.
        src_sort_idx = np.argsort(src_flat, kind="stable")

        # Normalised CDF positions for source (0 .. 1) and sorted target.
        src_cdf = np.linspace(0.0, 1.0, n_src)
        tgt_cdf = np.linspace(0.0, 1.0, n_tgt)
        tgt_sorted = np.sort(tgt_flat)

        # For each source pixel's CDF position, interpolate the target value.
        matched_sorted = np.interp(src_cdf, tgt_cdf, tgt_sorted)

        # Scatter back: position src_sort_idx[i] gets value matched_sorted[i].
        matched_flat = np.empty(n_src, dtype=np.float64)
        matched_flat[src_sort_idx] = matched_sorted
        matched[..., c] = matched_flat.reshape(source[..., c].shape)

    return np.clip(matched, 0.0, 255.0).astype(np.float32)


def unedited_pixels(outline: np.ndarray) -> np.ndarray:
    """Pixels clearly outside the part outline (4 px margin), as (H, W) bool. Input for _match_linear."""
    binary = Image.fromarray(((outline > 0.5) * 255).astype(np.uint8))
    outside = np.asarray(binary.filter(ImageFilter.MaxFilter(9))) <= 127
    # shortcut: 5% is a guess, the 30 test crops had 17% or more; revisit if this ever fires.
    if outside.mean() < 0.05:
        raise ValueError("linear_color needs at least 5% of the crop outside the mask; use a wider crop")
    return outside


def _match_linear(source: np.ndarray, target: np.ndarray, fit: np.ndarray) -> np.ndarray:
    """Opt-in color match: per-channel gain + offset, fitted on the unedited pixels only.

    Added 2026-12-03 (owner Bek approved).
      WHY: _match_histograms also looks at the painted defect. A new dark oil
        stain makes the crop darker than the clean one, so the matching
        brightens it back and the stain fades. Numbers: PROJECT_STATE.md 7h.
      HOW: fit target = gain * source + offset where `fit` is True, drop the
        worst 20% of pixels once (Gemini sometimes edits there too), refit,
        then apply to the whole crop. Off unless DefectJob.linear_color=True.
      REVERT (search "linear_color" / "2026-12-03"): delete this function,
        unedited_pixels, the ImageFilter import and the `fit` argument of
        composite(); in pipeline.py delete the DefectJob.linear_color field,
        its lines in to_dict, the `fit` and `outline` lines in run_defect_job,
        `unedited_pixels` in the import, and the
        `sigma` argument of _feather_painted_mask_inward; in
        tools/auto_mask_pilot.py delete what uses them.
    """
    out = np.empty_like(source)
    for c in range(3):
        x, y = source[..., c][fit], target[..., c][fit]
        gain, offset = np.polyfit(x, y, 1)
        residual = np.abs(y - (gain * x + offset))
        keep = residual <= np.percentile(residual, 80)
        gain, offset = np.polyfit(x[keep], y[keep], 1)
        out[..., c] = gain * source[..., c] + offset
    return np.clip(out, 0.0, 255.0)


def _match_linear_trimmed(source: np.ndarray, target: np.ndarray, fit: np.ndarray) -> np.ndarray:
    """_match_linear for the exhaust pipe (2026-12-03, owner Bek approved).

    WHY: Gemini rusts the whole pipe, also outside the outline, so up to 21% of
      the `fit` pixels are not clean and _match_linear turned some pipes grey.
      Numbers: PROJECT_STATE.md 7i and 7l. HOW: start from a plain brightness
      shift, keep the best half of the pixels, refit gain + offset, 5 times.
    REVERT: delete this function and the `trimmed` argument of composite().
    """
    x, y = source[fit], target[fit]
    gain, offset = np.ones(3), np.median(y - x, axis=0)
    for _ in range(5):
        residual = np.abs(y - (gain * x + offset)).max(axis=1)
        keep = residual <= np.median(residual)
        for c in range(3):
            gain[c], offset[c] = np.polyfit(x[keep, c], y[keep, c], 1)
    return np.clip(gain * source + offset, 0.0, 255.0)


def match_colors(
    clean_crop: Image.Image,
    gemini_output: Image.Image,
    fit: np.ndarray | None = None,
    trimmed: bool = False,
) -> np.ndarray:
    """Gemini's image at crop size, in the UVSS color domain. See composite() for `fit` and `trimmed`."""
    clean_arr = _to_array(clean_crop)
    gemini_arr = _to_array(gemini_output.resize(clean_crop.size, Image.LANCZOS))
    if fit is None:
        return _match_histograms(gemini_arr, clean_arr)
    match = _match_linear_trimmed if trimmed else _match_linear
    return match(gemini_arr, clean_arr, fit)


def composite(
    clean_crop: Image.Image,
    gemini_output: Image.Image,
    mask: np.ndarray,
    fit: np.ndarray | None = None,
    trimmed: bool = False,
) -> Image.Image:
    """Blend Gemini's edited pipe with the original using the mask.

    Steps:
      1. Resize Gemini's output to crop dimensions (LANCZOS).
      2. Histogram-match Gemini's output to the clean crop's color distribution
         so both are in the same UVSS scanner color domain.
         If `fit` (unedited pixels) is given: _match_linear instead, or
         _match_linear_trimmed with trimmed=True.
      3. final = matched_gemini * mask + clean * (1 - mask)

    Outside the mask: original pixels, byte-for-byte unchanged.
    Inside the mask: Gemini's corroded pipe, domain-corrected to UVSS.
    At the boundary: feathered alpha blend from the soft mask edges.
    """
    crop_w, crop_h = clean_crop.size

    mh, mw = mask.shape
    if (mw, mh) != (crop_w, crop_h):
        mask_img = Image.fromarray((np.clip(mask, 0, 1) * 255).astype(np.uint8))
        mask_img = mask_img.resize((crop_w, crop_h), Image.BICUBIC)
        mask = np.asarray(mask_img, dtype=np.float32) / 255.0

    clean_arr = _to_array(clean_crop)
    gemini_matched = match_colors(clean_crop, gemini_output, fit, trimmed)

    alpha = np.clip(mask, 0.0, 1.0)[..., None]
    blended = gemini_matched * alpha + clean_arr * (1.0 - alpha)
    return _to_image(blended)


def paste_back(
    full_image: Image.Image,
    final_crop: Image.Image,
    bbox: tuple[int, int, int, int],
) -> Image.Image:
    """Paste the composited crop back into a copy of the full UVSS image."""
    x1, y1, x2, y2 = bbox
    bw, bh = x2 - x1, y2 - y1
    if final_crop.size != (bw, bh):
        final_crop = final_crop.resize((bw, bh), Image.LANCZOS)
    out = full_image.copy()
    out.paste(final_crop, (x1, y1))
    return out
