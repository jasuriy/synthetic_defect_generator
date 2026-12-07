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
- Prompt v2 (2026-12-02, prompts.json oil_leak/transmission, all 5 variants): part description
  ("stamped steel pan ... bolted ... flange") replaced by "the input is the only truth, do not redraw";
  COLOR RULE added (ATF dark charcoal / near-black, never rust-brown); preservation list no longer names
  hardware the input may not have. Test: same 10 frames + masks, NB2.1, 10/10 ok, folder
  `output_pilot_4523_prompt_v2/gemini-nano-banana-2.1/` (compare = original | v1 | v2).
  Raw-vs-input mean abs diff [V, same method both]: v1 6.2-35.2 (mean 17.3), v2 5.3-22.4 (mean 12.3);
  lower on 8/10, higher on f01 and f09. Includes the leak itself, so it is a mixed signal.
  Claude's eye: no pan re-draw (f05 now keeps its pan), darker stains on f00 f03 f06 f09; still bad:
  f01 crack-like line, f04 no visible leak, f05 brown speckle + black scribble lines. Not clearly better
  than v1 overall at n=10, one sample per frame.

## 7d. Gemini cost per model (owner's AI Studio billing screens, 2026-12-01)

Project TSUV-DamageGen, prepaid credit. Per-model "Total cost" (billing graph, model filter, this
month): Pro 5,660 / 3.1 Flash 1,840 / NB2.1 1,160 KRW = 8,660. Images billed (gemini_raw count + probe):
Pro 37, Flash 20, NB 20 -> per image Pro ~153, Flash ~92, NB2.1 ~58 KRW (NB = 0.38x Pro).
NOT reconciled: credit balance dropped 11,605 (50,000 -> 38,395), graph shows 8,660 (earlier same day
7,160, so the graph was still filling). If the 2,945 gap is spread proportionally: Pro ~205,
Flash ~123, NB ~78 KRW (use as budget upper bound). Re-check the graph after 24 h and the
downloadable November statement. Earlier Claude estimate (220/110/50) was wrong in Pro by ~44%.

## 7e. 5812 label check (D15), 2026-12-02

Script `tools/label_check.py --code 5812` (read-only on part_detection cv3 fold_1) -> `label_check_5812/`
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

## 7g. Real 4523 review and paste-step loss, 2026-12-03

Sheets: `python tools/label_check.py --code 4523 --splits train` (129 boxes, 128 images). The tool is the
old label_check_5812.py with --code / --splits; its 5812 output stayed byte-identical [V sha1].

Blind check (one-off script, deleted): all 129 real 4523 crops + 40 clean 002 crops (train, no 4523 in the
image, short side >= 157, sample seed 1), box + 10%, shuffled seed 2. Claude labelled before opening the
key. Single observer; NOT fully blind: Claude had seen the 4523 sheets just before. Categories replaced the
planned dry/wet/heavy ones because the real look did not fit them.

| Look | real 4523 (129) | clean 002 (40) |
|---|---|---|
| one large dark area next to a dusty area | 65 | 3 |
| almost the whole pan wet and glossy | 14 | 2 |
| small spot or stain | 2 | 0 |
| no leak visible | 43 | 30 |
| not a visible transmission pan | 5 | 5 |

Leak-like without the last row: 81/124 = 65% (95% CI 57-73%) vs 5/35 = 14% (6-29%).
Meaning [D]: the labels carry a real signal, but it is a broad dark film, not spots or drips; the prompts
describe local stains. A third of the 4523 boxes show no leak at this scale. Color rule (dark, never
rust): not scored separately; dark areas were grey to black, rust also occurs on some pans.
Suspect labels (Claude's eye, tile numbers in label_check_4523): #17, #59, #85 on an exhaust pipe, #13 on a
differential housing, #88 behind a grille. Owner to judge.

Paste-step loss (4523 prompt v2, same 10 frames, offline): share of Gemini's darkening inside the SAM
outline that survives. Median: soft edge alone 65%, color match alone 51%, both (today) 34%; range 11-47%.
f04 looked empty in final/ although Gemini drew a clear dark leak at the pan edge (15% survives).
Caveat: "darkening" includes any overall tint Gemini added, which color matching should remove, so the
color-match loss is an upper bound. Mechanisms [D from code]: `_feather_painted_mask_inward` sets alpha 0
at the outline, exactly where the prompt asks for the leak (gasket edge); `_match_histograms` forces the
edited crop to the CLEAN crop's brightness distribution, so added dark pixels are pulled back.
4553 and 5812 were measured next, see 7h.

## 7h. Paste-step test, 2026-12-03 (offline, no API, no repo code changed)

Existing NB2.1 raw images re-pasted: 4523 prompt v2, 4553, 5812 pad 0.75 (10 frames each). Sheets:
`output_pilot_paste_test/paste_<class>_{1,2}.png`. Self-check: "hist 15%" equals today's composite() exactly.
Rule set before running: keep the most darkening, color error on unedited pixels not worse than today.
- Color: hist = today; linear = per-channel gain + offset fitted on pixels outside the SAM outline only
  (half fits, other half scores; worst 20% dropped once). raw = none; offset = median shift.
- Edge: inward soft edge, sigma as a share of the crop's short side (today 15%). 5812 edge not changed.

| | color error today | color error linear | kept today | kept linear + 5% | kept linear + 2% |
|---|---|---|---|---|---|
| 4523 | 6.58 | 4.65 | 43% | 92% | 97% |
| 4553 | 8.48 | 3.31 | 53% | 93% | 98% |
| 5812 | 16.59 | 10.37 | 64% | edge unchanged: 79% | - |

Error: mean absolute, 0-255. Linear <= hist on 30/30 frames. "Kept" is the median against the linear-corrected
Gemini image, so the linear rows are favoured by construction; the color error is the independent check.
(7g's 34% used raw Gemini as the reference, hence the different number.)
Claude's eye: linear + 2% brings back f04 and most 4523 / 4553 leaks; 5812 loses the neon orange (f06 f07 f09).
Costs seen: a thin edge cuts the leak along the outline where SAM covered half the part (4553 f01, f08);
Gemini's own pan re-draw (4523 f05) is no longer hidden by the color match.
Recommendation: linear + 5%. The written rule alone picks 2%, but the "kept" metric is biased and 2% showed
the cut lines, so this departs from the rule on purpose. Script deleted (one-off).

Owner approved 2026-12-03: linear + 5% for 4553 / 4523, linear color only for 5812. In the code as opt-in
(not committed): `DefectJob.linear_color`, `feather_sigma` now also for non-pipe parts, pilot flag `--new_paste`.
Checked with saved Gemini images, no API:
- default path before vs after the change: final JPG, mask and label hashes equal in 52 of 52 cases (3 classes,
  single job, batch job, procedural mask).
- `stage_generate --new_paste`, 30 frames: equal to the paste-test formula (max difference 0). Against the
  sheets max difference 1 of 255, because the test fitted on half of the outside pixels and the code uses all.
- a mask that fills the crop stops before the Gemini call. The 5% limit is a guess; smallest measured 17%.
Behaviour change: feather_sigma was ignored for non-pipe parts. Only the pilot sets it; its old paths are unchanged.
Not covered: DefectBatchJob and the GUI have no linear_color switch.

## 7i. Code inspection, 2026-12-03 (read-only, nothing fixed; owner decides)

Measured on the 30 saved NB2.1 images, or run with a fake Gemini. [D] = from reading only.
1. linear_color on 5812: Gemini rusts the WHOLE pipe, also outside the outline, so the "unedited" fit pixels
   are not clean. Over 30 levels of change outside: f06 19%, f07 20%, f09 21% (the fit drops only 20%).
   Wrong gains: f09 0.79/0.59/0.42, f06 0.89/0.70/0.69 (other 28 frames: 0.92-1.13). f09 turns grey.
   Corrects 7h: the f09 orange was lost partly by this error; f06 / f07 were real fixes (hist had added it).
   4553 gains 0.99-1.04, 4523 0.92-1.13: fine.
2. Re-running generate in the same folder pays again for every image, and the label JSON is overwritten while
   the old final stays (2 finals, 1 label). results.json keeps the last run only. Matters for 50 per class.
3. No YOLO label is written; the JSON label is not what the detector reads (step 8).
4. No automatic test in the repo; the checks of 7f / 7h were one-off scripts.
5. A timeout after Google already made the image is retried, so it may be billed twice [D]. Not seen in logs.
   A 200 reply without an image is not retried [D].
6. `seed` is never sent to Gemini (payload has only `contents`): the README "reproducibility" is not true.
7. masks for 5812 also needs the sibling synthetic_leak_generator folder, though it uses no leak shape [D].
8. README says pixels outside the mask are byte-identical: the final JPG changed 15% of pixels outside the
   crop (mean 0.23, max 14, one frame). README also lacks transmission.
9. Unused code: labels.py (99 lines), 4 Corrosion aliases, DEFECT_LABELS, DEFECT_STEM_TAGS, is_cancelled,
   7 unused imports. Not deleted.
10. GUI: no new paste, default model is the expensive one, no `T` in its help text.
Checked and fine: Gemini aspect ratio and position (30/30, no shift), API key not in URL or logs, sample(10) is
the start of sample(50), default path unchanged (52/52).

## 7j. 4523 prompts v3, 2026-12-03 (written, not run on Gemini)

Basis: 7g counts plus 16 real train crops seen at full size (e.g. #11 #12 #38 #41 #44 #45): a thin, even, darker
film; clear wavy border against dry dusty metal; ribs and bolts visible through it; no drips. Single observer.
- `aged_stain` = one large film, 1/3 to 1/2 of the pan. `heavy_leak` = film on 80-90% of the pan. Keys reused so
  no enum change. The other 3 transmission prompts stay v2 and are not used.
- Removed: leak-origin rule, gravity, drips, matte halo. Kept: color rule, no redraw, no added hardware.
- Pilot: VARIANTS_4523 gives 8 to 2; 4553 frames and variants unchanged (checked). Old v2 texts: the
  `*_prompt.txt` files in output_pilot_4523_prompt_v2.
- output_pilot_4523_prompt_v3: same 10 photos, boxes and P1 masks as v2 (checked), so v2 is the baseline.
Paid test, if approved: count per image, before choosing anything: one large film / drips or spots / part redrawn /
no leak visible. Compare with the same counts on v2 re-pasted with --new_paste, so only the prompt differs.

## 7k. 4523 prompt v3 paid test, 2026-12-03 (10 of 10 images, NB2.1, --new_paste)

Baseline: v2 saved images, same photos and outlines, re-pasted the same way. Sheets:
output_pilot_4523_prompt_v3/compare_prompt_{1,2}.png. Counts by Claude's eye, not blind, n=10.

| | v2 | v3 |
|---|---|---|
| one large film, or whole pan wet | 0 | 10 |
| drips, streaks, spots or blotch | 10 | 0 |
| dry part lightened or surface redrawn | 1 (f05) | 4 (f04 f05 f06 f09) |
| no leak visible | 0 | 0 |

v3 f05: the area inside the outline is 8% brighter on average than clean (measured).
Problems: all 8 aged_stain films sit at the bottom of the part, so the detector
may learn one shape. heavy_leak (f04 f09) looks crinkled. f01 looks like grey paint. The "clean" f07 photo
already shows a dark film, so it may hold an unlabelled real leak.

Correction, same day: the owner judged v2 much better than v3. The table above only counts whether Gemini drew what
v3 asked for, so it favours v3 and says nothing about realism; "v3 better" is withdrawn. Second look by Claude with
20 random real train crops (real_20.png, seed 7, 5 suspect labels left out) next to old_vs_new.png: v3 edges look cut
out; v2 f00 f03 f04 f07 look more natural. But none of the 20 real crops shows v2-like drips or brown splashes.
Neither prompt is proven for training; only a detector test can decide. Owner choice pending.

## 7l. 5812 color fix (option B) offline test, 2026-12-03 (no repo code changed)

trim: start from a brightness shift, keep the best half of the outside pixels, refit gain + offset, 5 times.
Rule set before: (1) 5812 mean error below hist and linear, (2) lower on each of f06 f07 f09, (3) 4523 / 4553 not
worse. Error scored on held-out pixels; for 5812 also outside every 003 / 004 / 5812 / 5822 label box.

| mean error | hist | linear | trim |
|---|---|---|---|
| 5812 | 12.78 | 4.25 | 3.22 |
| 4523 v2 | 6.58 | 4.65 | 4.72 |
| 4523 v3 | 9.33 | 4.82 | 4.86 |
| 4553 | 8.48 | 3.31 | 3.32 |

f06 5.46 -> 2.33, f07 8.55 -> 8.20, f09 11.03 -> 4.91. Gains 0.93-1.05 on all ten (linear down to 0.42).
Rules 1 and 2 PASS, rule 3 FAILS by 0.01 to 0.07 of 255. So: trim for 5812 only, linear stays for the leaks.
Owner decision pending. Sheets: output_pilot_paste_test/fix_5812_{1,2}.png. f09 stays orange: Gemini drew it so.
Scripts deleted.

## 7m. 4523 v2 brown vs grey, 2026-12-03 (free color simulation, prompts.json not touched)

Sheets: output_pilot_4523_prompt_v2/brown_vs_grey_SIMULATION_{1,2}.png. "KEYIN" is v2's own stain with the brightness
kept and the color replaced by the clean metal's color. It is NOT what Gemini would draw with a changed prompt.
Red minus blue (share of brightness) on pixels the stain darkened by more than 15: clean -0.05..+0.02, v2 +0.03..+0.15,
higher than clean on 10 of 10. v2 text: "brown" in all three variants, drip streaks only in heavy_leak (f02 f05 f08).
Corrects the chat: the brown is on all ten, not only f06 and f09. Real crop #79 has an overall brown pan.

## 7n. 4523 grey wording, paid test, 2026-12-03 (7 of 7 images; prompts.json not touched)

v2 text with only the brown words changed to grey (aged_stain 3 words, wet_seepage 2), heavy_leak left out. Same
photos, outlines and paste as v2. Sheets: output_pilot_4523_grey/brown_vs_grey_REAL_{1,2}.png. One random draw each.
Area darkened by more than 15 levels, brown -> grey: f00 8->15%, f01 5->12, f03 9->1, f04 3->2, f06 23->7, f07 9->4,
f09 12->9. Weaker on 5 of 7. f01 is still reddish (+0.08), f09 has a light halo. Claude's eye: f00 better in grey,
f04 similar, f03 f06 f07 f09 better in brown. Owner preferred brown in the 7m simulation. Suggestion: restore v2 text.

## 7o. 5812: why Gemini's own image looks best, 2026-12-03 (free, no repo code changed)

Owner: the Gemini image looks the most realistic. The gap is the mask and the fade, not the color. C = trim color,
SAM on every 003 box in the crop (whole pipe), fade only near the crop border. Sheets:
output_pilot_paste_test/whole_pipe_5812_{1,2}.png. Rust strength inside the outline: B 0.66-0.79, C 0.83-0.92.
C clean on f00 f01 f04 f08; a gap between two SAM outlines on f02 f07, smaller on f05 f06 f09. f03: one box, no gap.
Cost: 0 to 62% of C's rust lies outside the one 003 box, so every rusted 003 box would have to be labelled 5812.
Checked later the same day on real train labels: 28 of 35 images have exactly one 5812 box; on tiles #1-#24 (24 of 47)
the rust is usually local, often at a joint, and the pipe in the next 003 boxes is mostly clean. So B (one box) fits the
real data better than C; C is no longer recommended. Owner decision pending.

## 7p. Ready for 50 per class, 2026-12-03 (nothing generated, not committed)

Owner chose: 4553 old prompt; 4523 old v2 text (restored, equal to the texts sent on 2026-12-02 for aged_stain,
wet_seepage, heavy_leak), variants aged_stain / wet_seepage; 5812 heavy_scaling + option B. All with --new_paste.
- B in the code: `_match_linear_trimmed`, used for the exhaust pipe when linear_color is on. Equal to the tested formula
  (max difference 0.0). 64 output hashes before / after: only the ten 5812 newpaste cases changed.
- `--n` for masks; generate skips finished images. Fake-Gemini test: 10 calls with one failure, then 1 call, then 0.
- masks makes P2 only if P2 is in --methods: P2 stopped the 4553 run at 50 frames.
- Frames ready: output_pilot50_{4553,4523,5812}, 50 different photos each, sheet outlines.png. No frame would stop for
  too little outside area. The 10 tested photos are inside each 50. Claude's eye on outlines: 4553 f24 wrong, f48
  doubtful; 4523 f36 f46 f49 behind a grille; 5812 f07 f41 f44 f48 partly off the part.
Do not forget --variant heavy_scaling for 5812: frames.json holds the rotating variants.

## 7q. 4553: 50 images made, 2026-12-03 (paid, owner said yes; not committed)

**Owner's decision: reject the 8 with no visible leak, keep the other 42** (also the weak and redrawn ones). The list is
in rejected.json in the result folder. The files stay on disk: generate would pay again for a missing one.

Folder output_pilot50_4553/gemini-nano-banana-2.1_newpaste. 50 ok of 50, first image 14:56:31, last 15:11:22. Bill not
checked. First paid run of --new_paste on 4553. Sheets: before_gemini_after_1..5.png (before | Gemini | pasted).
Claude's eye only, no measurement:
- Leak gone or almost invisible after the paste (8): f08 f18 f19 f22 f24 f28 f37 f43. f24 has a wrong outline. On the
  other seven the outline leaves out the axle beam or cover, and Gemini drew the leak there.
- Part of the leak cut off or weak (6): f01 f29 f32 f40 f48 f49.
- Drain plug redrawn differently (3): f12 f30 f34. f41: the part came out sharper than its surroundings.
- f44 (outline takes in another part): the result looked fine.

Why the leak is lost, measured on the saved images (stain = more than 25 levels darker than the clean crop after the
color step; f49 was raised by the owner): the color step keeps 92-97% of the darkness, the outline does the damage.
Share of stain pixels outside the outline / inside but at paste strength under 0.5 / darkness left after the paste:
f49 29/26/45%, f01 52/15/31, f08 60/17/25, f18 72/17/9, f19 67/14/14, f22 50/25/22, f28 63/37/5, f37 23/42/34,
f43 67/16/16. Good ones: f00 0/0/95, f02 2/0/94, f05 1/7/88. Idea, NOT done, owner decides: paste where Gemini drew the
leak, also outside the outline (free on the saved images).

**2026-12-03: the 7 old pilot folders moved out of the repo** (owner's choice) to ../_archive_pilots: output_pilot,
output_pilot_4523, _4523_grey, _4523_prompt_v2, _4523_prompt_v3, _5812, output_pilot_paste_test. 955 files before and
after. Paths to them above are the old ones; absolute paths inside their json files were not changed.

## 7r. 4523: 50 images made, 2026-12-03 (paid, owner said yes; not committed, owner has not judged them yet)

Folder output_pilot50_4523/gemini-nano-banana-2.1_newpaste. 50 ok of 50. Bill not checked. Sheets:
before_gemini_after_1..5.png. Measured as in 7q: less than half of the darkness is left on 7 images: f29 5%, f27 22,
f32 30, f33 37, f02 41, f26 41, f09 44. The other 43 keep 65-96%.
Claude's eye only: no leak f29; new metal piece drawn f45; hard to see f02 f32 f36 f48; partly cut f09 f26 f27 f33;
part or its light changed f14 f28; looks like a hole or crack f01 f35.

## 7s. 5812: 50 images made, 2026-12-03 (paid, owner said yes; not committed, owner has not judged them yet)

Folder output_pilot50_5812/gemini-nano-banana-2.1_heavy_scaling_pad0.75_newpaste. 50 ok of 50, all heavy_scaling. Bill
not checked. First paid run of --new_paste on 5812. Sheets: before_gemini_after_1..5.png (yellow = 003 box).
Claude's eye only: almost no rust f41; rust weak or on part of the box f30 f44 f48; pale or violet patches next to the
rust f09 f11 f34; part redrawn f14 f23 f35.

## 7t. Getting the cut-off leak back ("B"), free test, 2026-12-03 (owner accepted B, now in the code: 7u)

Question: can the paste also keep the leak Gemini drew outside the outline, without taking its other changes?
B: smoothed darkening (Gaussian, 2 px) over 13, opening (2 iterations), inside part_box, only blobs that touch darkening
inside the outline; grown by 1.5 x s, _feather_painted_mask_inward with sigma s = max(2, 2% of the short side); the
paste strength is the larger of today's and this one. 13 = about the 99.9th percentile outside the outline on 10
control images (13.3 for 4553, 12.3 for 4523). The 2% and 1.5 are choices, not measured.
- Today's paste rebuilt from the saved files equals final/ on all 100 images (mean difference at most 1.24, JPG).
- Share of the crop B adds outside the outline: controls 0.0-0.9%, the 21 cut images 0.0-18.0%.
- "Darkness kept" cannot judge B: B adds exactly what that measure counts.
Claude's eye: leak clearly back on 7 of the 8 rejected 4553 images, not on f24 (wrong outline). Stain on a neighbouring
part with B: 4553 f49, 4523 f27 f33. 4553 f37 f43: some background marks next to the leak. 4523 f02 is still weak.
Test sheets deleted, 7u has the full result. 5812 left out: its crop is wide, B would rust the whole pipe, which the owner dropped (7o).
Pending with the owner: 4523 f45, 5812 f41 f09 f11 f34.

## 7u. B in the code, 2026-12-03 (not committed)

Owner: use B for 4553 and 4523, remove the old way. Done in tools/auto_mask_pilot.py: --new_paste is gone, every run uses
the new paste. B is DefectJob.restore_box, pipeline._restored_alpha and compositor.match_colors.
NOT removed: the old paste (histogram match, 15% soft edge) in defectgen. The GUI and muffler 5822 use it, owner to decide.
- 18 cases that must not change (GUI 4553 / 5812 / muffler, batch, 5812 tool; Gemini faked with saved images): final JPG,
  label and mask hashes equal before and after.
- All 100 images rebuilt from the paid Gemini images, no API: output_pilot50_{4553,4523}/gemini-nano-banana-2.1_restore.
  50 + 50 ok, Gemini pixels equal to the paid ones, added area equal to 7t on the 31 images printed there.
- tests/test_restored_alpha.py: passes, and fails when the touch rule or the box rule is removed.
- The 5812 folder keeps the name newpaste, so a rerun does not pay again.
The old 4553 / 4523 results (folders *_newpaste) are still on disk. rejected.json is there, not in the new folders:
7 of its 8 images have their leak back, so the owner must choose again.

**Owner, 2026-12-03, after looking at the images: "they all look good". No more before / after sheets; only make training
images.** All before_gemini_after sheets deleted. Still open with the owner: 4553 f24 has no leak (0.0% of its label box
changed by more than 25 levels), keep or drop.

## 7v. 300 more images, selection and labels, 2026-12-03 (not committed)

Owner: 100 more per class, drop 4553 f24, delete the old *_newpaste result folders of 4553 and 4523 (done; the paid Gemini
images were first checked to be in *_restore, pixel for pixel), Claude rejects by eye, then labels.
- output_batch100_{4553,4523,5812}: 100 / 100 / 99 images. 5812 f94 refused by Gemini (PROHIBITED_CONTENT), not retried.
  Photos: fold_1 train, none of the first 50 (`--exclude`). Bill not checked.
- Rejected (Claude's eye, rejected.json): new 4553 f09 f12 f23 f33 f46 f75; new 4523 f14 f15 f45 f88 f92; new 5812 f64 f87 f90;
  first 50: 4553 f24, 4523 f36 f48, 5812 f41. f46 looks like a hole, 4523 f92 and 5812 f90 have the defect mostly off the part.
- Rejected by the label check: new 5812 f41 (26% of its new box covered by another pipe box) and first 5812 f23 (7%).
- output_training/images + labels: 429 images = 4553 143, 4523 143, 5812 143. All checked: same number of lines as the
  original label, only the class of the edited box differs, image size equal, no rejected image, no clean part box left
  for 4553 / 4523. A 5812 box is covered by another pipe box by at most 3%.
- Label rule REPLACE for all three, from fold_1 train: 0 of 80 (4553) and 0 of 129 (4523) real boxes touch a part box;
  5812: 19 of 47 touch one, largest covered share 0.03. This contradicts D3 / section 2b of the part_detection
  PROJECT_STATE ("5812 ADDED on top of 003"): that counted part boxes anywhere on the image. Owner to correct it there.
- `labels` stage, relabel(), tests/test_relabel.py (written first, failed first).

## 7w. Training prepared, 2026-12-03 (not started)

part_detection repo, nothing committed there: tools/add_synthetic.py builds dataset/cv3/fold_1_synth (3452 train images, valid and
test real only), train_rfdetr.py has --dataset, the four commands and the rule are in TRAINING_COMMANDS.md section 6.
One-epoch smoke test passed (0.234 h, peak GPU 5.84 GB). Correction to 7v: item D15 there already says the "5812 is added on
top of 003" rule does not hold; D3 and section 2b still say the opposite.

## 7x. First training comparison, seed 0 only, 2026-12-04 (preliminary)

Owner stopped runs 3 and 4 on 2026-12-04 (to be done later). real_e40_s1 stopped at about 3 epochs, synth_e40_s1 never started.
The agreed rule needs two seeds per side, so it cannot be applied yet. Test: 1679 real images, last_ema.pth, AP50-95.
CI = 95% paired bootstrap over test images (1000 draws); it does not include seed-to-seed noise.

| class | test boxes | real only | real + synth | diff | 95% CI |
|---|---|---|---|---|---|
| 4553 | 44 | 0.356 | 0.297 | -0.059 | -0.145 to +0.022 |
| 4523 | 73 | 0.428 | 0.436 | +0.008 | -0.067 to +0.081 |
| 5812 | 30 | 0.058 | 0.100 | +0.042 | -0.026 to +0.105 |
| M1 (14 classes) | - | 0.5681 | 0.5699 | +0.0018 | not computed |

All three intervals contain 0: no effect shown, in either direction. Validation (10/14/5 boxes) gave the opposite signs
for all three classes, so validation must not be used to judge them.
The launcher could not write synth_test_status.log after the first line (my leftover tail -f held it open; stopping that freed the file); the runs themselves were fine.

Full tables, scoring method and how to add later runs: docs/SYNTHETIC_TRAINING_RESULTS.md. Slides: part_detection
reports/synth_results_deck/Synthetic_Data_Results.pptx.

## 7y. 100 more per class, 2026-12-04 (made, labelled, training prepared, not started)

Two batches of 50 per class: output_batch50b_* and output_batch50c_*. Photos: fold_1 train only, none used before
(50c excludes pilot50, batch100 and 50b; checked: 0 reused, 0 in valid/test). 50b stopped once at 5812 on HTTP 402
(Gemini credit); the owner added credit and the same command finished the rest. All 300 are 6000x2048.
Rejected (rejected.json; "faint" = Claude's eye, overlap = measured, limit 3%):
- 4553: 50b f18 (leak on another part); 50c f36 (faint).
- 4523: 50b f00 f07 f08 f33 (faint), f39 (redrawn metal); 50c f33 f38 (faint).
- 5812: 50b f14 (overlap 10.7%), f33 f41 (faint); 50c f20 f22 f25 f26 (overlap 5.6, 4.4, 3.3, 13.8%), f15 f38 f47 (faint).
Borderline but kept: 4553 50b f12, 50c f00 f06; 4523 50b f03 f43; 5812 50b f12 f35.
Labelled: output_training_round2 = 281 images (4553 98, 4523 93, 5812 90), each label exactly one defect box.
output_training (the old 429) is unchanged, so Result 1 stays reproducible.
part_detection: dataset/cv3/fold_1_synth2 = fold 1 + 429 + 281 in train (3733). Owner chose 3 runs (real_e40_s1,
synth2_e40_s0, synth2_e40_s1; about 23 h) and starts them himself: TRAINING_COMMANDS.md section 7, runs/run_synth2.ps1.

2026-12-07 folder cleanup (owner's request): every generated folder moved into `synthetic_data/` (map in
`synthetic_data/README.md`). output_training -> training_set/round1_429, output_training_round2 ->
training_set/round2_281, output_<batch>_<code> -> generation_steps/<code>_<name>/<batch>, label_check_<code> ->
label_check/<code>. Older entries above use the old names. The 710 `final/` images that are in training were
replaced by hard links to the training_set files (same md5 checked first), and 30 review sheets plus 12 empty logs/
folders were deleted: D: free space 397031 -> 398407 MB [V df]. fold_1_synth2 train still has 3733 images, and its
files are the same files (3 links each) [V]. Measured: round1 = pilot50 + batch100, round2 = batch50b + batch50c.
Defaults of auto_mask_pilot.py (--out, --dest) and label_check.py now point into synthetic_data/.

## 8. Deferred (noticed, out of scope)

- All leak prompts say drips run "downward under gravity". In a bottom-up UVSS view gravity
  points at the camera, so image-down is not physically down. Worked for 4553; revisit only if
  4523 results look wrong.

- Sibling repos' uncommitted changes.
- Input folder cleanup (problem 6) until label format is understood (T2).
