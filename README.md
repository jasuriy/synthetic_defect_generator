# Synthetic UVSS Defect Generator

Generates synthetic training data for an under-vehicle scanner (UVSS) defect
detector. Takes clean UVSS frames, lets you paint a defect region on a chosen
part, then uses Gemini image-edit to render a realistic defect — paired with
label JSON for training defect-detection models.

Forked from [`synthetic_corrosion_generator`](https://github.com/jasuriy/synthetic_corrosion_generator) `v7` and extended to support multiple defect families.

**Making synthetic images automatically (no hand painting)? Follow [docs/SYNTHETIC_DATA_GUIDE.md](docs/SYNTHETIC_DATA_GUIDE.md).**

## Supported parts and defect classes

| Part | Korean | Defect family | Defect class | Variants |
|---|---|---|---|---|
| Exhaust pipe | 배기관 | Corrosion | 5812 | light_surface_rust / moderate_pitting / heavy_scaling / severe_perforation / critical_failure |
| Muffler | 소음기 | Corrosion | 5822 | (same as exhaust pipe) |
| Final drive | 종감속기 | Oil leak | 4553 | dry_seepage / aged_stain / wet_seepage / heavy_leak / dripping_pooling |

Each part has exactly **one** defect family — selecting a part in the GUI
automatically populates the variant ladder for that defect.

## How it works (v4 pipe-edit architecture, inherited from v7)

```
clean UVSS frame
      │
      ├─► GUI: pick Part (E/M/F)  ──►  draw bbox  ──►  crop
      │
      ├─► hand-paint a mask on the crop
      │
      ├─► Gemini receives the crop + part-aware prompt and edits the part
      │     to add the chosen defect (corrosion crust / oil-leak stain)
      │
      ├─► compositor:
      │     1. resize Gemini's output to crop dimensions
      │     2. histogram-match Gemini → UVSS color domain (kills "wallpaper" effect)
      │     3. final = matched_gemini * mask + crop * (1 - mask)
      │
      └─► paste composited crop back into full UVSS frame ──► final image + label JSON
```

### Mask feathering — per part

- **Exhaust pipe**: symmetric Gaussian feather (alpha spreads both inward
  and outward from the painted boundary). This matches the v7 corrosion
  generator behaviour exactly — pipe outputs are frozen.
- **Muffler / final-drive**: inward-only feather. Alpha is 0 outside *and*
  on the painted boundary, ramping smoothly upward inside. Prevents
  Gemini-edited background pixels from bleeding into surroundings on large
  irregular crops.

### Why histogram matching?

Gemini is a natural-image model — it outputs in natural-photo color space
(warm, bright, daylight) regardless of prompt instructions. UVSS images are
scanner color space (cold, dark, near-black background). Direct blending
produces a "wallpaper" effect. Histogram matching is a monotone per-channel
transform that forces Gemini's pixel distribution into the UVSS domain
while preserving rank order, so the defect texture pattern survives intact.

### Why mask compositing?

Gemini does not guarantee pixel preservation of unedited regions (its
`generateContent` endpoint has no mask parameter — confirmed in Google's
official docs). The mask is applied client-side: original pixels outside
the mask, Gemini's edited pixels inside. **Pixels outside the painted
mask are byte-for-byte identical to the clean input.**

## Setup

```bash
pip install -r requirements.txt
```

Create `api_info.txt` (gitignored) with your Gemini API key:

```
GEMINI_API_KEY=your_key_here
```

See `api_info.txt.example`.

## Run

```bash
python defect_labeler_gui.py --input_dir input --workers 2 --rpm 10 \
    --model gemini-3-pro-image-preview
```

In the GUI:

1. The first UVSS frame loads with an empty canvas.
2. Pick a **Part** (`E` = 배기관, `M` = 소음기, `F` = 종감속기). The
   variant ladder repopulates for that part's defect family.
3. Pick a **Variant** (1–5).
4. **Left-drag** on the canvas to draw a bbox around the part. Right-click
   deletes; left-click toggles selection.
5. Optionally pick 1–3 reference images.
6. Press **Submit**. Mask painter opens — paint where the defect should appear.
7. Background workers call Gemini; results land in `output/`.

### Keyboard shortcuts

| Key | Action |
|---|---|
| `1`–`5` | Pick variant by index in the currently-shown ladder |
| `E` / `M` / `F` | Pick part (exhaust pipe / muffler / final drive) |
| `Space` | Submit current selection |
| `N` / `→` | Next image |
| `←` | Previous image |
| `P` | Show prompt that will be sent to Gemini |
| `A` | Select all bboxes |
| `Delete` / `Backspace` | Remove selected bboxes |
| `C` | Clear all bboxes |
| `Ctrl+Q` | Finish session |

## Project structure

```
synthetic_defect_generator/
├── defect_labeler_gui.py       # PySide6 GUI entry point
├── prompts.json                # defect_type → part_type → variant → text
├── api_info.txt                # GEMINI_API_KEY — gitignored
├── requirements.txt
│
├── defectgen/                  # pipeline package
│   ├── pipeline.py             # per-job orchestrator (DefectJob / DefectBatchJob)
│   ├── compositor.py           # histogram matching + mask compositing
│   ├── gemini_client.py        # Gemini API wrapper with rate limiting + retries
│   ├── mask_generator.py       # procedural soft-edged elliptical mask (fallback)
│   ├── mask_painter.py         # hand-paint mask dialog
│   ├── prompts.py              # PartType / DefectType taxonomy + prompt loader
│   ├── labels.py               # parse YOLO / LabelMe sibling label files
│   ├── worker_pool.py          # background thread pool for Gemini calls
│   └── log_setup.py            # JSONL logger
│
├── input/                      # clean UVSS frames
└── output/
    ├── crops/                  # cropped segments
    ├── masks/                  # final blended masks (painted + feathered)
    ├── gemini_raw/             # raw Gemini outputs + the exact prompt sent
    ├── final/                  # final composited synthetic frames
    ├── labels/                 # label JSON per job
    └── logs/                   # JSONL run logs
```

## Output naming

Each job produces files with a shared `stem`:

```
{image_stem}_{part_tag}_seg{NN}_{variant}_v{NNN}_s{seed}
```

Part tags: `exh` (exhaust pipe), `mfl` (muffler), `fd` (final drive).

Label JSON includes `part_type`, `defect_type`, `defect_class_code` (5812 /
5822 / 4553), `variant`, seed, bbox, and paths to the crop / mask / raw
Gemini output / final image.

## Tuning knobs

| Knob | Where | Effect |
|---|---|---|
| `--workers` | CLI | Parallel Gemini calls. Keep ≤ `--rpm/2` for safety. |
| `--rpm` | CLI | Calls-per-minute rate limit. Default 10. |
| Part | GUI | Which part is being synthesised — drives prompts, colours, brush. |
| Variant | GUI | Severity / character within the part's defect family. |
| Seed | GUI | Reproducibility of variant ordering and procedural-mask randomness. |
| References | GUI | UVSS-domain style examples sent to Gemini. |

## Architecture notes

- **Gemini does not support masked inpainting.** `gemini-3-pro-image-preview`
  has no mask parameter; "conversational masking" is text-based only. We use
  Gemini for the edit and enforce mask preservation client-side.
- **Hand-painted masks beat procedural masks** when the defect should respect
  the part's actual outline (most muffler / final-drive cases).
- **The painted mask is feathered in the pipeline** — the painter itself
  produces hard-edged regions, but [pipeline.py](defectgen/pipeline.py)
  applies the per-part feathering described above.
- **Anti-mislocation for oil leaks**: every oil-leak prompt enforces that
  the leak must originate at a believable source visible in the input
  image — a gasket flange seam, a drive-shaft seal, or a drain/fill plug.
  Leaks floating on smooth surfaces with no source feature are rejected by
  the prompt.

## License

Internal project. Not for redistribution without permission.
