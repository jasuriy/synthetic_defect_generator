# How to make synthetic defect images, from scratch

For an engineer who has never seen this project. Follow the steps in order.
Decisions, measurements and their evidence are in `../PROJECT_STATE.md`. This file is only the recipe.

**Goal:** the detector has too few real photos of some defects. We take photos of clean parts, let
Gemini draw a defect on them, and use the result as extra training images.

| Defect | Meaning | Drawn on this clean part | Real train images (fold_1) |
|---|---|---|---|
| 5812 | exhaust pipe rust | 003 exhaust pipe | 35 |
| 4553 | final drive oil leak | 007 final drive | 79 |
| 4523 | transmission oil leak | 002 transmission | 128 |

**Status, 2026-12-04:** steps 1-7 work. Step 8 is half done (one seed per side, no clear effect, PROJECT_STATE 7x). Do not generate in bulk before
reading "Known problems" at the end.

## Step 1. Set up once

1. Python 3.11 and an NVIDIA GPU (used: RTX 4070 SUPER).
2. Install the packages. Versions used: torch 2.12.0+cu126, transformers 4.57.1, numpy 2.4.3,
   pillow 12.2.0, requests 2.33.1, scipy 1.17.1. `requirements.txt` covers the GUI only, not torch or transformers.
3. Put the Gemini key in `api_info.txt` (copy `api_info.txt.example`). Git ignores this file. Never
   share it. The Google project needs paid credit: the free tier returned error 429, empty credit 402.
4. Put the sibling folder `synthetic_leak_generator` next to this repo. The `masks` step reads a file from it.
5. Check the dataset path: `FOLD` at the top of `tools/auto_mask_pilot.py` and `tools/label_check.py`.
   It holds `train/valid/test`, each with `images/` and YOLO `labels/`. Photos are 6000x2048.
6. The first `masks` run downloads the SAM 2 model `facebook/sam2.1-hiera-large`.

On Windows set `PYTHONIOENCODING=utf-8` first, because some file names are Korean.

## Step 2. Look at the real defects first (free)

```
python tools/label_check.py --code 4523 --splits train
```

Writes `synthetic_data/label_check/4523/sheet_XX.png` and `index.csv`. Look at every sheet and write down what real
defects look like and which labels look wrong.

- Use `--splits train`. If you design prompts from test images, the final score is no longer fair.
- Mix in some clean parts and guess which is which without knowing the answer. If you cannot tell
  them apart, the synthetic images cannot teach the detector either.

## Step 3. Write the prompts (free)

All prompts are in `prompts.json`: defect type -> part -> variant. Each image uses one variant.

- Do not describe what the part looks like. Gemini then draws that part instead of yours.
- Say what must stay unchanged, and ban adding new bolts, ribs and so on.

| Defect | Variants used |
|---|---|
| 5812 | `heavy_scaling` only. `light_surface_rust` was invisible on 4 of 4 images |
| 4553 | `aged_stain`, `wet_seepage`, `heavy_leak`, taken in turn |
| 4523 | `aged_stain` and `wet_seepage`, taken in turn. `heavy_leak` is left out: it draws drips that real photos do not show |

## Step 4. Choose photos and outline the part (free)

```
python tools/auto_mask_pilot.py masks --cls 5812 --n 50 --methods P1 --out D:/some/out
```

Put `--out` in `synthetic_data/generation_steps/<code>_<name>/<batch name>`, for example
`synthetic_data/generation_steps/5812_exhaust_corrosion/batch200`.
Add `--images D:/some/folder` to use your own photos. Each needs a YOLO `.txt` label next to it or in
a sibling `labels/` folder. The default is fold_1 train.

For a second batch add `--exclude D:/first/out/frames.json`, so that its photos are not used again.

It picks up to `--n` photos (default 10) with a clean part and no such defect (fixed seed, so the same photos every
time), then SAM 2 outlines the part. **Open `preview_masks.png`:** the red area must cover the part.

| File in the output folder | What it is |
|---|---|
| `frames.json` | which photos, which box, which variant |
| `auto_masks/` | the outlines |

## Step 5. Generate (costs money)

Use the same `--out` as step 4.

```
python tools/auto_mask_pilot.py generate --cls 5812 --out D:/some/out --model gemini-nano-banana-2.1 --methods P1 --variant heavy_scaling --pad 0.75
python tools/auto_mask_pilot.py generate --cls 4553 --out D:/some/out --model gemini-nano-banana-2.1 --methods P1
```

- Always pass `--model`. The default is a model about 2.6 times more expensive.
- `--methods P1` means the whole part outline. P2 (random spot) was tried and rejected.
- `--pad 0.75` is for 5812 only. Without it the rust ends in a straight cut line.
- The paste needs at least 5% of the cut-out outside the outline; if there is less, that image stops with an error
  before Gemini is paid.
- If a run stops, run the same command again: finished images are skipped and not paid for twice. After
  changing a prompt use a new `--out` folder, or the old images are kept.
- About 15 seconds and 58 KRW per image. Budget 80 KRW: the bills did not fully add up.

For each photo the code does this:

1. Cuts out the part.
2. Sends the cut-out and the prompt to Gemini, which redraws the whole cut-out.
3. Matches Gemini's colors to the original cut-out. It learns the match only from the area outside the outline,
   where there is no defect.
4. Keeps Gemini's pixels inside the outline, with soft edges. 5812 rust can fade slightly past it.
   The soft edge of 4553 and 4523 is thin: 5% of the cut-out's short side.
5. 4553 and 4523 only: also keeps the part of the leak that runs outside the outline, if it touches leak inside the
   outline and stays in the label box. Self-check: `python tests/test_restored_alpha.py`.
6. Pastes the cut-out back into the full photo.

| Folder in the result | What it is |
|---|---|
| `crops/` | BEFORE: the clean part |
| `gemini_raw/` | what Gemini drew, and the exact prompt sent |
| `final/` | AFTER: the full photo. Only this is training data |

## Step 6. Look at the results and reject the bad ones (free)

The sheets below are optional.

```
python tools/auto_mask_pilot.py compare --cls 5812 --out D:/some/out --model gemini-nano-banana-2.1_heavy_scaling_pad0.75_newpaste
```

`--model` here is the result folder name. Writes `compare_1.png`, `compare_2.png`, ... into it, 5 photos per sheet.
Also compare `gemini_raw/` with `crops/`: a part that Gemini redrew is not hidden by the paste.
Reject an image if the part changed shape, the outline covers only half of the part, the defect is off the part, it does not look real, or no
defect is visible. If the defect is in `gemini_raw/` but not in `final/`, see Known problems 2 and 6.

Write the numbers of rejected photos (8 for f08) in `rejected.json` in the result folder, for example `[8, 18]`. Do not delete
the images: `generate` would pay for them again.

## Step 7. Write the YOLO labels (free)

```
python tools/auto_mask_pilot.py labels --cls 4553 --out D:/some/out --model gemini-nano-banana-2.1_restore
```

`--model` is the result folder name. Run it once per result folder. It copies every image that is not in `rejected.json`,
with its label, to `<dest>/images` and `<dest>/labels`. Pass `--dest synthetic_data/training_set/roundN_<count>`. The label is the original
one; only the class of the edited box changes: 5812 = 9, 4523 = 8, 4553 = 13. The clean part box is replaced, not kept.
If you reject an image later, delete its two files there by hand. Self-check: `python tests/test_relabel.py`.

Leave out a 5812 image if another pipe box covers more than 3% of the new box. Real labels never do (PROJECT_STATE 7v).

## Step 8. Half done (see status above)

| Step | What is needed |
|---|---|
| 8. Retrain | fold_1 train only, real validation and test images, at least 2 seeds, compare with the real-only score |

Second round (2026-12-04): 281 more labelled images; dataset `fold_1_synth2` in part_detection
(TRAINING_COMMANDS.md section 7). Keep each round in its own `--dest` folder, so earlier results stay reproducible.
Where every image is (training rounds, generation steps): `synthetic_data/README.md`.

Synthetic images made from fold_1 train may be used in fold_1 only. Those photos are test photos in
other folds.

## Known problems

1. **4523 drawings do not look much like the real labels.** Real ones are mostly one large dark area, ours are
   brown stains. A film prompt and a grey prompt were tried; the owner chose the old brown text (PROJECT_STATE 7g,
   7k, 7n). Only training can show whether these images help.
2. **The GUI still uses the old paste, which weakens the defect** (PROJECT_STATE 7h). Only
   `tools/auto_mask_pilot.py` uses the new one. For 5812 the edges of the rust stay faint.
3. **Some real 4523 labels look wrong.** See PROJECT_STATE 7g for the tile numbers.
4. `final/` is saved as JPG, so even pixels outside the outline change slightly.
5. SAM can miss thin pipes. 5812 skips outlines under 10% of the cut-out, so check the preview.
6. **4553 on rear axles:** SAM's outline often leaves out the axle beam or cover. Step 5 of the paste now keeps the leak
   there, but not if it does not touch the outline (4553 f24). It can also keep a stain on a neighbouring part.

7. Gemini's safety filter can refuse a photo (PROHIBITED_CONTENT, 1 of 450). Leave that photo out.

## Rules

- Keep one-off scripts outside the repo and delete them after use. Results folders are git-ignored.
- After each step, update this guide (the recipe) and PROJECT_STATE.md (the evidence).
