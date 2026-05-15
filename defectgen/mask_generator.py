"""
Procedural mask for full-segment corrosion (Option A).

Rationale
---------
For exhaust-pipe corrosion the user selects a whole bbox segment. We don't
need shape variation (drip/fan/sheet) like the leak generator — corrosion is
roughly a "patch covering the visible pipe segment." The mask's job is just
to give the alpha compositor a soft-edged silhouette that blends Gemini's
output into the surrounding clean pipe without a hard rectangular seam.

The mask is:
  1. An ellipse filling the inner ~85% of the segment, peaked at ~0.95
  2. Multiplied by a Perlin-noise field so the boundary is irregular, not
     a clean ellipse
  3. Gaussian-blurred so the edges feather smoothly to 0 at the bbox edge

Public API:
  generate_corrosion_mask(crop_size, seed, edge_softness=8.0, coverage=0.85)
    -> np.ndarray float32 (H, W) in [0, 1]
"""

from __future__ import annotations

import random

import numpy as np
from PIL import Image, ImageFilter

try:
    from noise import pnoise2
except ImportError as e:
    raise ImportError("`noise` package required. Install: pip install noise") from e


def _perlin_field(width: int, height: int, scale: float, seed: int) -> np.ndarray:
    """Return a (H, W) float32 Perlin noise array, approximately in [-1, 1]."""
    rng = random.Random(seed)
    ox, oy = rng.uniform(0, 1000), rng.uniform(0, 1000)
    field = np.empty((height, width), dtype=np.float32)
    for j in range(height):
        for i in range(width):
            field[j, i] = pnoise2(
                (i + ox) / scale, (j + oy) / scale,
                octaves=4, persistence=0.5, lacunarity=2.0,
                repeatx=1024, repeaty=1024,
            )
    return field


def _gaussian_blur(arr: np.ndarray, sigma: float) -> np.ndarray:
    if sigma <= 0:
        return arr
    img = Image.fromarray((np.clip(arr, 0, 1) * 255).astype(np.uint8))
    blurred = img.filter(ImageFilter.GaussianBlur(radius=sigma))
    return np.asarray(blurred, dtype=np.float32) / 255.0


def generate_corrosion_mask(
    crop_size: tuple[int, int],
    seed: int = 0,
    edge_softness: float = 8.0,
    coverage: float = 0.85,
) -> np.ndarray:
    """Soft-edged elliptical mask covering most of the segment, irregular boundary.

    crop_size      : (W, H) of the segment crop
    seed           : seeds the Perlin field so re-rolls produce different boundaries
    edge_softness  : Gaussian blur sigma in pixels; higher = softer transition
    coverage       : 0..1, what fraction of the segment area the mask fills before blur
    """
    W, H = crop_size
    yy, xx = np.mgrid[0:H, 0:W]
    cx, cy = W / 2.0, H / 2.0
    # ellipse semi-axes scaled by coverage
    rx = (W / 2.0) * (0.6 + 0.4 * coverage)
    ry = (H / 2.0) * (0.6 + 0.4 * coverage)
    ell = ((xx - cx) / max(1, rx)) ** 2 + ((yy - cy) / max(1, ry)) ** 2
    raw = np.clip(1.2 - ell, 0.0, 1.0).astype(np.float32)

    # Roughen boundary with Perlin noise — only modulate the fringe zone so the
    # interior stays solid.
    noise = _perlin_field(W, H, scale=max(20.0, min(W, H) / 6.0), seed=seed + 1)
    noise_mod = 0.7 + 0.3 * noise  # ~[0.4, 1.0]
    fringe = (raw > 0.05) & (raw < 0.9)
    raw_mod = raw.copy()
    raw_mod[fringe] = raw[fringe] * noise_mod[fringe]

    # Soft falloff
    blurred = _gaussian_blur(raw_mod, sigma=edge_softness)
    peak = 0.95
    if blurred.max() > 0:
        blurred = np.clip(blurred / blurred.max() * peak, 0.0, 1.0)
    return blurred.astype(np.float32)
