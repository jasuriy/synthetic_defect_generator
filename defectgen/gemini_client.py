"""
Thin wrapper around Gemini's generateContent endpoint.
Copied verbatim from synthleak/gemini_client.py to keep this package independent.
"""

from __future__ import annotations

import base64
import json
import logging
import threading
import time
from collections import deque
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

import requests
from PIL import Image

log = logging.getLogger(__name__)


GEMINI_MODEL = "gemini-3-pro-image-preview"
GEMINI_URL = (
    f"https://generativelanguage.googleapis.com/v1beta/models/"
    f"{GEMINI_MODEL}:generateContent"
)


class GeminiError(RuntimeError):
    """Raised when Gemini returns a non-recoverable error or no image."""


class GeminiCancelled(GeminiError):
    """Raised when cancellation was requested mid-call (e.g. Ctrl-C)."""


# Module-level cancellation flag. Tripped by worker_pool.shutdown() to make
# in-flight workers bail out cleanly instead of finishing their retry loops.
# Implemented as a threading.Event so all blocking sleeps can wait on it.
_CANCEL = threading.Event()


def request_cancel() -> None:
    """Signal all in-flight Gemini calls to abort at the next safe point."""
    _CANCEL.set()


def is_cancelled() -> bool:
    return _CANCEL.is_set()


def reset_cancel() -> None:
    """Clear the cancellation flag (call at session start)."""
    _CANCEL.clear()


def _interruptible_sleep(seconds: float) -> bool:
    """Sleep for `seconds` but wake immediately if cancellation is requested.

    Returns True if cancelled during the sleep.
    """
    return _CANCEL.wait(seconds)


@dataclass
class GeminiConfig:
    api_key: str
    model: str = GEMINI_MODEL
    # Generous timeout to cover slow legitimate responses (we've observed
    # successful calls up to ~80s under load). 240s leaves real margin while
    # still bounding worst-case wait (240s * 2 attempts = ~8 min per job).
    timeout_s: int = 240
    # max_retries is the number of ADDITIONAL attempts after the first failure.
    # max_retries=1 => up to 2 total attempts (initial + 1 retry).
    max_retries: int = 1
    initial_backoff_s: float = 4.0
    rpm_limit: int = 10


def load_api_key(path: Path) -> str:
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("GEMINI_API_KEY="):
            return line.split("=", 1)[1].strip()
    raise ValueError(f"GEMINI_API_KEY= not found in {path}")


class _RateLimiter:
    def __init__(self, rpm: int) -> None:
        self.rpm = max(1, int(rpm))
        self._calls: deque[float] = deque()
        self._lock = threading.Lock()

    def acquire(self) -> None:
        while True:
            if _CANCEL.is_set():
                raise GeminiCancelled("cancelled while waiting on rate limiter")
            with self._lock:
                now = time.monotonic()
                while self._calls and (now - self._calls[0]) > 60.0:
                    self._calls.popleft()
                if len(self._calls) < self.rpm:
                    self._calls.append(now)
                    return
                wait_s = 60.0 - (now - self._calls[0]) + 0.05
            log.info("rate-limit: %d/%d calls in window, waiting %.1fs", len(self._calls), self.rpm, wait_s)
            if _interruptible_sleep(max(0.1, wait_s)):
                raise GeminiCancelled("cancelled while waiting on rate limiter")


_LIMITER: _RateLimiter | None = None
_LIMITER_LOCK = threading.Lock()


def _get_limiter(rpm: int) -> _RateLimiter:
    global _LIMITER
    with _LIMITER_LOCK:
        if _LIMITER is None or _LIMITER.rpm != rpm:
            _LIMITER = _RateLimiter(rpm)
        return _LIMITER


REFERENCE_LONG_EDGE = 512  # references are downscaled to this long-edge before send


def _img_to_b64(img: Image.Image) -> str:
    buf = BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def _downscale_for_reference(img: Image.Image, long_edge: int = REFERENCE_LONG_EDGE) -> Image.Image:
    """Downscale a reference image so it consumes fewer image tokens.

    The point of a reference is to convey color/texture, not fine geometric
    detail. Downscaling to ~512 long-edge cuts image tokens ~16x vs a 2048
    image while preserving enough visual information for style guidance.

    No-op if the image is already smaller than long_edge.
    """
    w, h = img.size
    cur = max(w, h)
    if cur <= long_edge:
        return img
    scale = long_edge / cur
    new_size = (max(1, int(w * scale)), max(1, int(h * scale)))
    return img.resize(new_size, Image.LANCZOS)


def _image_part(img: Image.Image) -> dict:
    return {
        "inline_data": {
            "mime_type": "image/png",
            "data": _img_to_b64(img),
        }
    }


def _build_payload(
    prompt: str,
    target_image: Image.Image | None = None,
    reference_images: list[Image.Image] | None = None,
) -> dict:
    """Build the Gemini request payload.

    v3 texture mode (target_image=None):
      [text: full texture-generation prompt]
      [text: "Reference example N:"][ref N, downscaled] ...
      (no target image — Gemini generates a texture tile from text + style refs)

    Legacy pipe-edit mode (target_image provided):
      [text: full instructions with N-reference preamble]
      [text: "Reference example N:"][ref N, downscaled] ...
      [text: "TARGET — edit this image:"][target, full resolution]
    """
    parts: list[dict] = [{"text": prompt}]
    if reference_images:
        for i, ref in enumerate(reference_images, start=1):
            parts.append({"text": f"\nReference example {i} (use only for color and texture guidance, do not copy any geometry or objects from it):"})
            parts.append(_image_part(_downscale_for_reference(ref)))
    if target_image is not None:
        parts.append({"text": "\nTARGET — edit this image now:"})
        parts.append(_image_part(target_image))
    return {"contents": [{"parts": parts}]}


def _extract_image(response_json: dict) -> Image.Image:
    candidates = response_json.get("candidates") or []
    if not candidates:
        raise GeminiError(f"No candidates in response: {json.dumps(response_json)[:600]}")
    parts = candidates[0].get("content", {}).get("parts", [])
    for part in parts:
        blob = part.get("inline_data") or part.get("inlineData")
        if blob and blob.get("data"):
            img_bytes = base64.b64decode(blob["data"])
            return Image.open(BytesIO(img_bytes)).convert("RGB")
    raise GeminiError(f"No image in response: {json.dumps(response_json)[:600]}")


def _retry_after_seconds(resp: requests.Response, default: float) -> float:
    ra = resp.headers.get("Retry-After")
    if ra is None:
        return default
    try:
        return float(ra)
    except (TypeError, ValueError):
        return default


def call_gemini(
    cfg: GeminiConfig,
    prompt: str,
    images: list[Image.Image] | None = None,
    *,
    target_image: Image.Image | None = None,
    reference_images: list[Image.Image] | None = None,
) -> Image.Image:
    """Call Gemini with a prompt and optional images.

    Three calling conventions:

    1) v3 texture mode — text + references only (no target):
         call_gemini(cfg, prompt, images=[ref1, ref2])
         call_gemini(cfg, prompt)  # text-only, no images at all
       Gemini generates a rust texture tile from scratch.

    2) Explicit target + references (legacy pipe-edit mode):
         call_gemini(cfg, prompt, target_image=crop, reference_images=[ref1, ref2])

    3) Legacy list form (first image = target):
         call_gemini(cfg, prompt, [crop, ref1, ref2])
    """
    # Normalise inputs
    if target_image is None and images:
        # Legacy list form: treat first image as target for backward compat
        # UNLESS we're in texture mode (caller passes images=[refs...] with no target).
        # Distinguish by checking if the caller also passed reference_images.
        if reference_images is None:
            # Pure legacy call: first image is target, rest are refs.
            target_image = images[0]
            reference_images = list(images[1:])
        else:
            # Texture mode: all images are references, no target.
            reference_images = list(images) + list(reference_images)
    reference_images = list(reference_images or [])

    url = GEMINI_URL.replace(GEMINI_MODEL, cfg.model)
    headers = {
        "Content-Type": "application/json",
        "X-goog-api-key": cfg.api_key,
    }
    payload = _build_payload(prompt, target_image=target_image, reference_images=reference_images)
    limiter = _get_limiter(cfg.rpm_limit)

    backoff = cfg.initial_backoff_s
    last_err: str = ""
    for attempt in range(1, cfg.max_retries + 2):
        if _CANCEL.is_set():
            raise GeminiCancelled("cancelled before attempt")
        limiter.acquire()  # raises GeminiCancelled if tripped during wait
        log.info(
            "Gemini call attempt %d/%d (%s, target=%s, refs=%d)",
            attempt, cfg.max_retries + 1, cfg.model,
            "yes" if target_image is not None else "no (texture mode)",
            len(reference_images),
        )
        t0 = time.monotonic()
        try:
            resp = requests.post(url, headers=headers, json=payload, timeout=cfg.timeout_s)
        except requests.RequestException as e:
            last_err = f"network error: {e}"
            log.warning("network error on attempt %d: %s", attempt, e)
            if attempt > cfg.max_retries or _CANCEL.is_set():
                break
            if _interruptible_sleep(backoff):
                raise GeminiCancelled("cancelled during backoff after network error")
            backoff = min(backoff * 2, 60.0); continue

        elapsed = time.monotonic() - t0
        if resp.status_code == 200:
            log.info("Gemini OK in %.1fs", elapsed)
            return _extract_image(resp.json())

        if resp.status_code in (408, 429, 500, 502, 503, 504):
            last_err = f"HTTP {resp.status_code}: {resp.text[:300]}"
            sleep_s = _retry_after_seconds(resp, backoff)
            log.warning("HTTP %d after %.1fs (attempt %d/%d) — sleeping %.1fs before retry",
                        resp.status_code, elapsed, attempt, cfg.max_retries + 1, sleep_s)
            if attempt > cfg.max_retries or _CANCEL.is_set():
                break
            if _interruptible_sleep(sleep_s):
                raise GeminiCancelled("cancelled during backoff after HTTP error")
            backoff = min(backoff * 2, 60.0)
            continue

        log.error("HTTP %d (unrecoverable): %s", resp.status_code, resp.text[:300])
        raise GeminiError(f"HTTP {resp.status_code}: {resp.text[:600]}")

    if _CANCEL.is_set():
        raise GeminiCancelled(f"cancelled after attempt {attempt}; last error: {last_err}")
    log.error("Exhausted retries (%d). Last error: %s", cfg.max_retries, last_err)
    raise GeminiError(f"Exhausted retries ({cfg.max_retries}). Last error: {last_err}")
