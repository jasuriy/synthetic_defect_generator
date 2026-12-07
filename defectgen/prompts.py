"""
Prompt loader for synthetic UVSS defect generation.

This module owns the (part_type, defect_type) taxonomy plus the variant
enums per defect family. Prompts live in prompts.json so they can be
edited without touching code; the JSON is organised as

    defect_type -> part_type -> variant -> text

Each part has exactly ONE defect type associated with it (PART_DEFECT_TYPE).
Picking a part determines the defect family and therefore the available
variants — this is what drives the GUI's dynamic variant ladder.

Inherited architecture (forked from synthetic_corrosion_generator@v7):

  - Gemini receives the real UVSS crop and edits it (v4 pipe-edit arch).
  - Client-side mask compositing keeps Gemini's pixels INSIDE the painted
    mask and the original pixels outside. Outside-mask pixels are
    byte-for-byte the original.
  - The few-shot preamble (when reference images are supplied) is now
    DEFECT-aware: corrosion runs get rust-distribution language; oil-leak
    runs get leak-origin language (gravity, gasket flange, drive-shaft
    seal, drain plug).

Pipe corrosion behaviour is FROZEN — pipe outputs after this refactor
must be byte-identical to v7. All shared code paths preserve the pipe
defaults.
"""

from __future__ import annotations

import json
from enum import Enum
from pathlib import Path
from typing import Union


# ---------------------------------------------------------------------------
# Defect type — the top-level taxonomy
# ---------------------------------------------------------------------------


class DefectType(str, Enum):
    """Top-level family of defect being synthesised."""
    CORROSION = "corrosion"   # rust / scaling / perforation family (5812, 5822)
    OIL_LEAK = "oil_leak"     # gravity-driven stains / drips / seeps (4553, ...)


DEFECT_LABELS = {
    DefectType.CORROSION: "Corrosion (부식)",
    DefectType.OIL_LEAK:  "Oil leak (기름누출)",
}

# Short tag used in output file stems to keep multiple defect types on the
# same image from colliding.
DEFECT_STEM_TAGS = {
    DefectType.CORROSION: "corr",
    DefectType.OIL_LEAK:  "leak",
}


# ---------------------------------------------------------------------------
# Part type
# ---------------------------------------------------------------------------


class PartType(str, Enum):
    """Which under-vehicle part is being synthesised."""
    EXHAUST_PIPE = "exhaust_pipe"   # 배기관, class 5812, label code "003"
    MUFFLER = "muffler"             # 소음기, class 5822, label code "004"
    FINAL_DRIVE = "final_drive"     # 종감속기, class 4553, label code "007"
    TRANSMISSION = "transmission"   # 변속기, class 4523, label code "002"


PART_LABELS = {
    PartType.EXHAUST_PIPE: "Exhaust pipe (배기관)",
    PartType.MUFFLER:      "Muffler (소음기)",
    PartType.FINAL_DRIVE:  "Final drive (종감속기)",
    PartType.TRANSMISSION: "Transmission (변속기)",
}

# Defect-class code stamped into the output label JSON. Downstream training
# uses this to distinguish output images by defect class.
PART_DEFECT_CODES = {
    PartType.EXHAUST_PIPE: 5812,
    PartType.MUFFLER:      5822,
    PartType.FINAL_DRIVE:  4553,
    PartType.TRANSMISSION: 4523,
}

# Label-file (LabelMe / YOLO) class code for the part type itself.
PART_LABEL_CODES = {
    PartType.EXHAUST_PIPE: "003",
    PartType.MUFFLER:      "004",
    PartType.FINAL_DRIVE:  "007",
    PartType.TRANSMISSION: "002",
}

# Short tag used in output file stems.
PART_STEM_TAGS = {
    PartType.EXHAUST_PIPE: "exh",
    PartType.MUFFLER:      "mfl",
    PartType.FINAL_DRIVE:  "fd",
    PartType.TRANSMISSION: "tm",
}

# Singular noun used in the few-shot preamble and prompts.
PART_NOUN = {
    PartType.EXHAUST_PIPE: "exhaust pipe",
    PartType.MUFFLER:      "exhaust muffler (silencer can)",
    PartType.FINAL_DRIVE:  "final-drive housing (differential / final-reduction gear case)",
    PartType.TRANSMISSION: "automatic transmission (oil pan and case, seen from below)",
}

PART_NOUN_PLURAL = {
    PartType.EXHAUST_PIPE: "exhaust pipes",
    PartType.MUFFLER:      "exhaust mufflers (silencer cans)",
    PartType.FINAL_DRIVE:  "final-drive housings (differentials / final-reduction gear cases)",
    PartType.TRANSMISSION: "automatic transmissions (oil pans and cases, seen from below)",
}


# ---------------------------------------------------------------------------
# Part -> Defect mapping (one defect per part)
# ---------------------------------------------------------------------------


PART_DEFECT_TYPE: dict[PartType, DefectType] = {
    PartType.EXHAUST_PIPE: DefectType.CORROSION,
    PartType.MUFFLER:      DefectType.CORROSION,
    PartType.FINAL_DRIVE:  DefectType.OIL_LEAK,
    PartType.TRANSMISSION: DefectType.OIL_LEAK,
}


# ---------------------------------------------------------------------------
# Variant enums — one per defect family
# ---------------------------------------------------------------------------


class CorrosionVariant(str, Enum):
    """5 severity levels of corrosion."""
    LIGHT_SURFACE_RUST = "light_surface_rust"
    MODERATE_PITTING = "moderate_pitting"
    HEAVY_SCALING = "heavy_scaling"
    SEVERE_PERFORATION = "severe_perforation"
    CRITICAL_FAILURE = "critical_failure"


class OilLeakVariant(str, Enum):
    """5 severity levels of oil leak — leak ORIGIN matters more than coverage."""
    DRY_SEEPAGE = "dry_seepage"            # faint absorbed weep near a seal/flange
    AGED_STAIN = "aged_stain"              # clear matte dark stain, long-term
    WET_SEEPAGE = "wet_seepage"            # active small wet leak, slightly glossy
    HEAVY_LEAK = "heavy_leak"              # combined wet+dry, multiple drips
    DRIPPING_POOLING = "dripping_pooling"  # severe active leak, sheen, drips onto adjacent parts


# Variant type union — for typing and helper functions.
Variant = Union[CorrosionVariant, OilLeakVariant]


VARIANT_LABELS: dict[Variant, str] = {
    # Corrosion
    CorrosionVariant.LIGHT_SURFACE_RUST: "Light surface rust",
    CorrosionVariant.MODERATE_PITTING:   "Moderate pitting",
    CorrosionVariant.HEAVY_SCALING:      "Heavy scaling",
    CorrosionVariant.SEVERE_PERFORATION: "Severe perforation",
    CorrosionVariant.CRITICAL_FAILURE:   "Critical failure",
    # Oil leak
    OilLeakVariant.DRY_SEEPAGE:      "Dry seepage",
    OilLeakVariant.AGED_STAIN:       "Aged stain",
    OilLeakVariant.WET_SEEPAGE:      "Wet seepage",
    OilLeakVariant.HEAVY_LEAK:       "Heavy leak",
    OilLeakVariant.DRIPPING_POOLING: "Dripping / pooling",
}

# Variants available for each defect family, in display order.
VARIANTS_BY_DEFECT: dict[DefectType, list[Variant]] = {
    DefectType.CORROSION: list(CorrosionVariant),
    DefectType.OIL_LEAK:  list(OilLeakVariant),
}


def variant_from_value(defect: DefectType, value: str) -> Variant:
    """Decode a variant string back into the right enum member for a defect."""
    enum_cls = {
        DefectType.CORROSION: CorrosionVariant,
        DefectType.OIL_LEAK:  OilLeakVariant,
    }[defect]
    return enum_cls(value)


# ---------------------------------------------------------------------------
# Few-shot preamble — defect-aware AND part-aware
# ---------------------------------------------------------------------------


# Per-(defect, part): short distribution / origin hint appended to the
# preamble. For corrosion this describes where rust concentrates; for oil
# leaks this describes where the leak originates and how it flows.
_PREAMBLE_HINTS: dict[DefectType, dict[PartType, str]] = {
    DefectType.CORROSION: {
        PartType.EXHAUST_PIPE: (
            "  3) DISTRIBUTION — exhaust-pipe corrosion is typically a continuous "
            "crust along the pipe surface, heaviest near clamps, joints, and bends."
        ),
        PartType.MUFFLER: (
            "  3) DISTRIBUTION — muffler corrosion concentrates along edges, seams, "
            "and the junction with the pipe; rust streaks run down between the "
            "stamped heat-shield ridges; ridge tops often stay cleaner than the "
            "valleys between them."
        ),
    },
    DefectType.OIL_LEAK: {
        PartType.FINAL_DRIVE: (
            "  3) ORIGIN — final-drive oil leaks ALWAYS originate at one of three "
            "kinds of features visible on the housing: (a) the gasket flange seam "
            "line between the two halves of the case, (b) a drive-shaft seal where "
            "a shaft enters/exits the housing, or (c) a drain or fill plug. The "
            "stain spreads downward from that origin under gravity, fading as it "
            "descends. A leak that floats on a smooth surface with no visible "
            "source feature above it looks artificial and must be avoided."
        ),
    },
}


def _preamble_for(defect: DefectType, part: PartType, n_refs: int) -> str:
    """Compose the part- and defect-aware few-shot preamble.

    For oil leaks we use leak-specific colour and texture language (gravity-
    driven, matte/dusty for old leaks, glossy for fresh leaks, NOT orange
    like rust). For corrosion we keep the v7 wording verbatim.
    """
    plural = PART_NOUN_PLURAL[part]
    singular = PART_NOUN[part]
    hint = _PREAMBLE_HINTS.get(defect, {}).get(part, "")

    if defect == DefectType.CORROSION:
        return (
            f"You will be shown {n_refs} reference photo(s) of real corroded {plural} "
            f"from under-vehicle scanner (UVSS) images.\n\n"
            f"Study the references to understand how corrosion looks in UVSS scanner imagery:\n"
            f"  1) COLOR — muted brown, reddish-brown, dark umber. UVSS scanner light "
            f"is absorbed by rough corroded surfaces, so corrosion appears darker and "
            f"more desaturated than clean metal — NOT vivid orange or neon red.\n"
            f"  2) TEXTURE — irregular mottled patches, rough and uneven surface, "
            f"visible pitting or scaling depending on severity.\n"
            f"{hint}\n\n"
            f"Use these references ONLY to guide the appearance (color, texture, and "
            f"spatial distribution) of the corrosion you add to the TARGET {singular} "
            f"image below. Do NOT copy any geometry, dimensions, angles, hardware, or "
            f"backgrounds from the references. The target {singular} must keep its own "
            f"shape exactly.\n\n"
            f"Now edit the target image as instructed:\n\n"
        )
    elif defect == DefectType.OIL_LEAK:
        return (
            f"You will be shown {n_refs} reference photo(s) of real oil-leak-stained "
            f"{plural} from under-vehicle scanner (UVSS) images.\n\n"
            f"Study the references to understand how oil leaks look in UVSS scanner imagery:\n"
            f"  1) COLOR — old absorbed leaks appear as matte dark brown to charcoal "
            f"stains mixed with road dust; fresh active leaks appear near-black with a "
            f"subtle glossy sheen in the wettest core. NEVER vivid orange (that is rust, "
            f"not oil). NEVER cartoon-black.\n"
            f"  2) TEXTURE — the underlying metal grain remains visible through the "
            f"stain in lighter regions. Edges are soft, asymmetric, and broken — never "
            f"sharp boundaries. Old leaks look dusty and absorbed; fresh leaks look wet.\n"
            f"{hint}\n\n"
            f"Use these references ONLY to guide the appearance (color, texture, and "
            f"flow direction) of the leak you add to the TARGET {singular} image below. "
            f"Do NOT copy any geometry, dimensions, angles, hardware, or backgrounds "
            f"from the references. The target {singular} must keep its own shape exactly.\n\n"
            f"Now edit the target image as instructed:\n\n"
        )
    else:
        raise ValueError(f"Unknown defect type: {defect!r}")


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def load_prompts(
    prompts_path: Path,
    defect: DefectType,
    part: PartType,
) -> dict[Variant, str]:
    """Load the variant -> prompt text mapping for one (defect, part) cell.

    prompts.json is organised as defect_type -> part_type -> variant -> text.
    Returns the variant sub-tree for the given (defect, part) pair, ensuring
    every variant for that defect family has a prompt.
    """
    data = json.loads(prompts_path.read_text(encoding="utf-8"))
    if defect.value not in data:
        raise KeyError(
            f"Missing defect section {defect.value!r} in {prompts_path}. "
            f"Available: {sorted(k for k in data if not k.startswith('_'))}"
        )
    defect_section = data[defect.value]
    if part.value not in defect_section:
        raise KeyError(
            f"Missing part section {part.value!r} under defect {defect.value!r} "
            f"in {prompts_path}. Available: "
            f"{sorted(k for k in defect_section if not k.startswith('_'))}"
        )
    part_section = defect_section[part.value]
    out: dict[Variant, str] = {}
    for v in VARIANTS_BY_DEFECT[defect]:
        if v.value not in part_section:
            raise KeyError(
                f"Missing variant {v.value!r} in {defect.value}/{part.value} "
                f"of {prompts_path}"
            )
        out[v] = part_section[v.value]
    return out


def build_prompt(
    defect: DefectType,
    part: PartType,
    variant_text: str,
    n_reference_images: int,
) -> str:
    """Compose the final prompt sent to Gemini.

    If reference images are attached, a defect-and-part-aware few-shot
    preamble is prepended that frames how Gemini should read the references
    (corrosion: rust-distribution; oil_leak: gravity + origin features).
    """
    if n_reference_images <= 0:
        return variant_text
    return _preamble_for(defect, part, n_reference_images) + variant_text
