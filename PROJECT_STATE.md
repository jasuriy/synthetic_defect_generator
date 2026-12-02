# PROJECT_STATE: synthetic_defect_generator

Written 2026-11-17 after a 6-month pause. Rebuilt from git, files on disk and
outputs; nothing here comes from a previous session's memory.

Evidence tags: [V] verified (path or command), [D] derived from verified claims,
[A] assumed, [U] unknown (cheapest check given).

Purpose [V README.md:3-6]: generate synthetic UVSS defect images (corrosion on
exhaust pipe / muffler, oil leak on final drive) plus label JSON, for training a
defect detector. Pipeline: user bbox + hand-painted mask -> Gemini edit ->
histogram match -> mask composite -> paste back.

## 1. Facts on disk (as of 2026-11-17)

| Item | State | Evidence |
|---|---|---|
| Git | 1 commit (ad8422f, 2026-05-15), clean tree, branch master | `git log`, `git status` |
| Code | defect_labeler_gui.py + defectgen/*.py (~3000 lines), all compile | `py_compile` -> COMPILE_OK |
| Prompts | 15 prompts: 3 parts x 5 variants, matches README | prompts.json key listing |
| Tests | none | no tests/ dir |
| Env | default `python` lacks PySide6, BUT the GUI is running on the owner's machine (screenshot 2026-11-17, window "[1/12] ... draw bboxes by drag"), so a working Python exists somewhere | ModuleNotFoundError (default python); screenshot |
| Last activity | 2026-05-18 (muffler output) | output/logs |
| Reference pool | GUI points to ../reference_pool/ (defect_labeler_gui.py:65-69); never used in any run | all labels: reference_image_paths = [] |

## 2. Generation done so far

All 5 outputs: input 36302025061201571_0_uvss.jpg, seed 42, no references. [V labels]

| Part | Variant | Status |
|---|---|---|
| final_drive | aged_stain, wet_seepage, heavy_leak, dripping_pooling | done (4) |
| final_drive | dry_seepage | not run |
| muffler | heavy_scaling | done (1) |
| muffler | light_surface_rust, moderate_pitting, severe_perforation, critical_failure | not run |
| exhaust_pipe | all 5 | not run in this repo (inherited from v7 only) |

Run log: 1 failure (Gemini HTTP 503 at 2026-05-15 19:47), 5 ok; durations 26 s to
321 s. [V output/logs]

## 3. Visual impressions (single observer, not measured) [D]

- final_drive aged_stain / wet_seepage / heavy_leak: plausible, geometry looks intact.
- final_drive dripping_pooling: housing boss/flange appears reshaped; possible
  violation of the prompt's preserve-geometry rule.
- muffler heavy_scaling: black perforation-like holes, blue/green tint absent in
  the original, white patch at left pipe joint replaced.

## 4. Open problems (numbered)

1. [A] README claim "pixels outside the mask are byte-identical to the input" is
   untested. If false, all labels are suspect. Check: script comparing
   output vs input outside the mask.
2. No quantitative evaluation: no baseline, no per-variant quality criterion,
   no detector trained on this data.
3. [U] Meaning of `label_class_code` ("007" final_drive, "004" muffler) and how it
   maps to the input label scheme. Check: read labels.py and prompts.py class table.
4. [U] Detector-ready label format: output label JSON holds segment_bbox only; no
   YOLO/LabelMe export seen. Check: read pipeline.py label writing.
5. [U] Model `gemini-3-pro-image-preview` may be retired or changed (last run 6
   months ago; one 503 already seen). Check: one small API call.
6. Input folder: 12 jpg vs 13 label files; 36302025061300291.json has no jpg; the
   Korean-named image has YOLO .txt labels while the rest use LabelMe .json. [V ls]
7. (Downgraded 2026-11-17) PySide6 is missing from the default python, but the GUI
   runs for the owner, so this is only a documentation gap: which Python/venv
   launches it is unrecorded.
8. dripping_pooling and muffler heavy_scaling outputs need a written
   accept/reject rule before more generation (rule must be set before looking at
   new failing values).

## 5. Not in this repo, but nearby (file counts from `find`, 2026-11-17; quality unchecked)

Parent folder `synth defect generators/` holds earlier work. Synthetic images there:

| Folder | Images | Dates |
|---|---|---|
| synthetic_corrosion_generator/output/final | 65 (26 label JSONs) | 2026-05-11 to 05-15 |
| synthetic_leak_generator/output/final | 61 (8 label JSONs) | 2026-04-21 to 05-11 |
| synth_leak_generator_gemini_v1/output/final | 12 | 2026-04-27 to 04-28 |
| synth_leak_generator_sdxl_lora/output (final, final_composite) | 12 + 11 | 2026-05-06 to 05-07 |

Many images lack labels (65 finals vs 26 labels; 61 vs 8). Cause unchecked; label
overwrite on reused stems is one candidate. synth_leak_generator_controlnet and the
`data/real_*` folders of the sdxl_lora project hold REAL training crops, not
synthetic output. `reference_pool/` holds reference images (about 90).
synthetic_leak_generator and synthetic_corrosion_generator have uncommitted changes.
Not part of this repo's state.

## 5b. Detector context (added 2026-11-17)

The synthetic images exist to fill gaps in the detector dataset. That project lives
in `D:\techsphere_bek\techsphere_main\part_detection\` (own `PROJECT_STATE.md`
there, with the full class table and a map of all dataset and training files).

Dataset `train_db_v1`: 5042 real images, 14 classes. Generator classes map to
detector ids: 5812 -> 9 (59 images), 5822 -> 10 (711), 4553 -> 13 (133). The two
weakest classes in the whole dataset, 5812 and 4553, are exactly the ones this
generator can produce; 4523 transmission oil leak (213 images, third weakest) is
NOT supported by this generator. [V count_classes.py output]

Consequence for this repo: output must become YOLO labels in the 14-class scheme
(new defect box plus the part boxes already on the frame). Today the label JSON
holds one `segment_bbox` and `label_class_code` ("007" final drive, "004" muffler),
which is not that. This is problem 4 and is now the main engineering task.
PROPOSED, not approved: synthetic images go to train only, never val.

## 6. Unknown, needs the owner

Reason for the pause, target dataset size per class, which classes are priority.

## 7. Task list (one at a time; order proposed, not yet approved)

- [ ] T1 Fix environment, smoke run one job (also tests API key + model) -> problems 5, 7
- [ ] T2 Read labels.py / pipeline.py: label codes and export format -> problems 3, 4
- [ ] T3 Mask-preservation test -> problem 1
- [ ] T4 Define accept/reject rule, review existing 5 outputs -> problems 2, 8
- [ ] T5 Decide dataset targets, then scale generation

## 7b. Auto-mask pilot (started 2026-11-25)

Goal: replace hand mask painting. Script `tools/auto_mask_pilot.py` (stages masks /
generate / review), output `output_pilot/` (not committed). 4553 only, 10 clean
final-drive frames from part_detection fold_1 TRAIN (seed 0, 592 candidates).
- P1 = SAM 2 (facebook/sam2.1-hiera-large) outline of the part from the label box.
- P2 = old leak-generator shape (sibling repo `synthleak/mask_generator.py`) at a
  random spot, cut to the SAM outline.
- Stage masks: DONE. Preview `output_pilot/preview_masks.png`. First P2 version
  vanished entirely under the pipeline's inward feather (0.0% on 10/10); fixed in the
  pilot (bigger shapes, no drip, re-roll), now 5-17% after feather. Hand masks: 45-51%.
- Stage generate: BLOCKED 2026-11-25, Gemini HTTP 402 "prepayment credits are
  depleted". Needs owner to top up billing in AI Studio. No image generated.
- 2026-11-26: owner skipped the hand-mask control; review is open, side by side
  (original | P1 | P2), no pass/fail threshold. New key first returned 429 free tier
  limit 0; billing enabled 2026-11-30.
- Stage generate: DONE 2026-11-30, 20/20 ok (results.json). 26 Gemini images billed that
  day (6 from an interrupted run) plus 1 test call; owner reports about 5000 KRW total,
  i.e. ~190 KRW per image; input is the part crop (~470 px), output ~1 MP.
- First look (single observer, Claude, not the owner): P1 plausible on about 7/10, P2 on
  about 1-2/10; most P2 leaks too faint to see (mask 5-17% after feather), f02 P2 drew a
  crack. Owner judgement pending.
- 2026-11-30: same 10 frames, P1 only, gemini-3.1-flash-image (`generate --model ...
  --methods P1`, output `output_pilot/gemini-3.1-flash-image/`, sheets compare_1/2.png).
  10/10 ok, ~10 s per call. First look (Claude only): about 6/10 plausible vs Pro about
  7/10; n=10 cannot separate them. Price per third-party tracker ~half of Pro (unverified).
- 2026-11-30: same test with gemini-nano-banana-2.1 (output `output_pilot/gemini-nano-banana-2.1/`,
  3-model sheets compare_1/2.png there). 10/10 ok, ~15 s per call. First look (Claude only):
  about 8/10 plausible, no artifact rejects; f01 and f08 weak for all three models.
  Price claimed lower than 3.1 Flash (unverified).
- DECISION 2026-11-30 (owner): use gemini-nano-banana-2.1 with P1 masks for 4553.
  Generation NOT started; owner asked to wait. Pipeline default model is still Pro
  (pass `--model gemini-nano-banana-2.1`).
- Still manual / missing before full automation: YOLO label export (D3); batch script for
  N frames per CV fold (synthetic must follow its source frame's fold); a quality gate
  (today a human looks at sheets); target count; 5812 (D15) not started.
- Review rule (set before results): reject if part shape changed, damage off the
  metal, or not like a real leak; an auto method passes if its accept rate is at most
  2/10 below the hand-mask control (5 frames painted by the owner in the GUI).

## 7c. 4523 transmission oil leak (started 2026-12-01)

Chosen as the next class by the owner (5812 blocked by its label question D15; 4523 has the
same "leak vs clean part" confusion as 4553, part D14 in part_detection).
- Code: `PartType.TRANSMISSION` (code 4523, label "002", stem tag `tm`) in defectgen/prompts.py;
  GUI maps extended (shortcut T; reference folder `reference_pool/변속기 기름누출(4523)` does not
  exist yet). prompts.json `oil_leak/transmission`: 5 variants made from the final_drive ones
  (part description, leak origins = pan gasket flange / drain plug / case fittings and seals,
  preservation list rewritten; APPEARANCE text kept). Script: one-off add_tm_prompts.py (deleted 2026-12-02).
- Pilot: `--cls 4523` on every stage, output ONLY in `output_pilot_4523/` (4553 stays in
  `output_pilot/`). Frames: clean single 002 box, no 4523, short side >= 157 px (= 5th percentile
  of real 4523 boxes; 10% of clean 002 boxes are slivers < 62 px). 619 candidates, 10 picked.
- Stage masks DONE: preview `output_pilot_4523/preview_masks.png`, SAM outline good on 10/10
  (Claude's eye). f01: exhaust pipe crosses the pan inside the mask.
- Dry run with a fake model name: request built and sent, HTTP 404 as expected; folder deleted.
- Gemini test DONE 2026-12-01 (owner asked Claude to run it): 10 frames x P1 x 3 models,
  30/30 ok. Pro 13:38-13:41, Flash 13:41-13:43, Nano Banana 2.1 13:43-13:46. Sheets:
  `output_pilot_4523/gemini-nano-banana-2.1/compare_{1,2}.png`.
- First look (Claude only, n=10): plausible Pro ~6, Flash ~5, Nano Banana 2.1 ~7. All weaker
  than on 4553: stains often brown/rust-like or in mid-pan instead of the dark wet film at
  the gasket edge / plug seen in real 4523; Pro drew crack-like lines twice (f00, f02);
  f01 (over-exposed pan, pipe in front) bad for all; no model painted the crossing pipe.
  Owner judgement pending.
- Folder map: `output_pilot_4523/` root = Pro (default model), subfolders = the named model.
  `gemini_raw/*_gemini.png` is Gemini's whole re-drawn crop; only `final/*_synthetic.jpg` is training data.
- Scene re-draw found (image matched to the owner's slide, 2026-12-01): f05 (11402024071103831) NB2.1
  raw replaced the smooth pan with a generic stamped pan + bolted flange (mean abs diff vs input 30.1;
  Pro 23.8, Flash 8.1). Its final carries the foreign pan surface inside the mask (lighter, white
  smears) -> f05 NB = REJECT, NB tally ~6 not ~7. Suspected cause [A]: the 4523 prompt INTRO describes
  "a stamped steel pan ... bolted ... gasket flange"; the model drew the text, not the input. Also
  frame 26502025020702201: Pro raw re-drew the pan (23.7 vs Flash 9.2, NB 7.1); its final looked intact.
  Needed: an automatic re-draw check (raw-vs-input difference) in the future quality gate.

## 7d. Gemini cost per model (owner's AI Studio billing screens, 2026-12-01)

Project TSUV-DamageGen, prepaid credit. Per-model "Total cost" (billing graph, model filter, this
month): Pro 5,660 / 3.1 Flash 1,840 / NB2.1 1,160 KRW = 8,660. Images billed (gemini_raw count + probe):
Pro 37, Flash 20, NB 20 -> per image Pro ~153, Flash ~92, NB2.1 ~58 KRW (NB = 0.38x Pro).
NOT reconciled: credit balance dropped 11,605 (50,000 -> 38,395), graph shows 8,660 (earlier same day
7,160, so the graph was still filling). If the 2,945 gap is spread proportionally: Pro ~205,
Flash ~123, NB ~78 KRW (use as budget upper bound). Re-check the graph after 24 h and the
downloadable November statement. Earlier Claude estimate (220/110/50) was wrong in Pro by ~44%.

## 7e. 5812 label check (D15), 2026-12-02

Script `tools/label_check_5812.py` (read-only on part_detection cv3 fold_1) -> `label_check_5812/`
sheet_01..07.png + index.csv. 82 boxes / 59 images (train 47, valid 5, test 30) [V assert].
- Overlap: 63/82 boxes have 0 coverage by any 003 box, none > 0.5 [V index.csv].
- Claude's eye (not the owner's): 5812 boxes sit on the rusty pipe JOINTS / flanges / short pipe
  sections BETWEEN the 003 boxes. So labelers split the pipe: 003 on clean pieces, 5812 on the corroded
  piece. 5812 is a REPLACE convention (like 4553/4523), not "added on top". This explains D15's 0 overlap.
- Suspect boxes (Claude's eye): #36 train and #56 test sit on a ribbed cover / pan, not an exhaust pipe
  (likely label errors). No rust visible at sheet resolution: #17, #20, #50, #66, #73. Owner to judge.

## 7f. 5812 generation test, 2026-12-02 (owner: one model, Nano Banana 2.1)

`--cls 5812` in tools/auto_mask_pilot.py: frames from fold_1 train with NO 5812 box; one clean 003 box per
frame, sized like real 5812 boxes (79..443 px = 5th pct short .. 95th pct long side), 2942 candidates.
Masks: SAM box + center point, best of 3 (box alone failed on f02/f04/f07); frames < 10% coverage replaced.
Variants rotated: light_surface_rust / moderate_pitting / heavy_scaling. 10/10 ok, ~15 s per call.
Folders `output_pilot_5812/gemini-nano-banana-2.1/`: crops/ (clean 003, ~160 px), gemini_raw/, final/
(whole 6000x2048 frame). Sheets compare_1/2.png (BEFORE with 003 box | AFTER).
First look (Claude only): visible plausible rust on f02, f05, f08 (all heavy_scaling) and f07; no visible
change on all 4 light_surface_rust frames (f00, f03, f06, f09) and on f01, f04 -> about 4/10.
Several "clean" 003 pipes already look rusty (f04, f06). f01 box is a converter can, not a joint.
Labels for the synthetic 5812 box (replace the 003 box) are NOT written yet.

Size check (train, 2026-12-02): real 5812 boxes median 112 x 167 px (short x long), 95th pct long 443;
clean 003 boxes median 122 x 206. Real 5812 boxes are smaller than a typical 003 box, so merging 2-3
003 boxes into one crop was NOT done (owner chose option A: same boxes, heavy only).
Run 2, `generate --variant heavy_scaling`: same 10 frames and masks, every frame heavy_scaling, NB2.1,
10/10 ok, folder `output_pilot_5812/gemini-nano-banana-2.1_heavy_scaling/`, compare_1/2.png =
BEFORE | run 1 | run 2. First look (Claude only): clearly visible f02 f05 f06 f07 f08 f09 (6), weak
f01 f03 f04, none f00 -> about 6/10. New defect: rust ends at a straight line at the crop box edge
(f08 top, f09 both ends, f06) = visible rectangle seam across the pipe. f06 rust is sharper than its
blurry frame.
Seam root cause [V one-off pad_check.py, deleted 2026-12-02]: mask touches the crop border, feathered alpha there 0.38-0.91.
Run 3 `--pad 0.75` (crop = part box + 75%, same mask zero around it): border alpha <= 0.04, seam gone, but
the frozen pipe feather sigma = 15% of the CROP short side, so the wider crop spreads alpha: 43% of alpha
(median) outside the 003 box vs 8% in run 2 -> rust visibly outside the label box. Ruled out: inward
feather (zero interior at pad >= 0.25), taper at the box ends (border still >= 0.08 after renorm).
Offline re-composite of run 3 (same Gemini output, sigma of the ORIGINAL crop, one-off recomp.py,
self-check reproduces run 3 masks): border 0.00, alpha share outside box 0.14, pixels alpha>0.3
outside/inside box 0.05 (run 2: 0.08). Folder `..._heavy_scaling_pad0.75_recomp/`, compare_1/2.png =
BEFORE | run 2 | run 3 | run 3 recomp.
DONE (owner approved 2026-12-02): DefectJob.feather_sigma (opt-in, default None) in defectgen/pipeline.py;
why/how/revert written in the _feather_painted_mask docstring. auto_mask_pilot --pad passes the original
crop's sigma. Proof [V]: mocked-Gemini run of 3 default jobs (pipe custom mask, pipe procedural, final
drive) -> mask PNG, final JPG, label JSON hashes identical to the pre-change baseline; opt-in path on 10
frames reproduces the recomp alpha within 1/255. Scripts regress_pipeline.py, optin_check.py were one-off
and deleted 2026-12-02 at owner request (clean tree).

## 8. Deferred (noticed, out of scope)

- All leak prompts say drips run "downward under gravity". In a bottom-up UVSS view gravity
  points at the camera, so image-down is not physically down. Worked for 4553; revisit only if
  4523 results look wrong.

- Sibling repos' uncommitted changes.
- Input folder cleanup (problem 6) until label format is understood (T2).
