# Synthetic training results (log for later comparisons)

Newest result last. Full tables come from `reports/synth_results_deck/facts.md` in the part_detection repo
(written by `build_assets.py` there, nothing typed by hand).

## How every run is scored, so later runs compare fairly

- Test: the same 1679 real images (fold 1). Never any synthetic image in valid or test.
- Model: RF-DETR Large, 1024 px, 40 epochs, learning rate drop after 30, batch 2 x 8. Weights: last epoch, `last_ema.pth`.
- Main score: AP50-95 per class, and M1 = its mean over the 14 classes.
- Precision and recall at confidence 0.4, box overlap (IoU) 0.5. The same code gives the old YOLO deck's 0.686 / 0.687.
- Range: 95% paired bootstrap over test images (1000 draws). It does not include run-to-run noise.
- Do not judge by validation: it has only 10 / 14 / 5 boxes of 4553 / 4523 / 5812, and its signs were opposite to test.
- Rule (written before any result): for each of 4553, 4523, 5812 the synthetic images helped if BOTH synthetic runs beat
  BOTH real runs on test AP50-95, and M1 is not below the lower real run.

## How to add a new run

1. Train it. Same settings, new `--out` name. More images: rebuild the dataset under a new name, keep the old one.
2. Run `tools/predict_oof.py`, then `tools/evaluate_oof.py` (part_detection `TRAINING_COMMANDS.md` section 6).
3. In part_detection `reports/synth_results_deck/build_assets.py`, add the run to `RUNS` (real, synthetic, real, synthetic).
   Run it, then copy the new `facts.md` tables here. `build_pptx.py` shows the first pair only.

A real-only run stays a valid partner for any new synthetic set, because its data does not change.

## Result 1, 2026-12-04: 429 synthetic images, seed 0, one run per side (preliminary)

| Defect | Made | Removed | Used in training | Used in valid or test |
|---|---|---|---|---|
| 4553 | 150 | 7 | 143 | 0 |
| 4523 | 150 | 7 | 143 | 0 |
| 5812 | 149 | 6 | 143 | 0 |

Training images: 3023 real against 3023 real + 429 synthetic. `real_e40_s0` = real only, `synth_e40_s0` = with synthetic.

| Score (test) | real_e40_s0 | synth_e40_s0 |
|---|---|---|
| mAP50-95 (M1) | 0.5681 | 0.5699 |
| mAP50 | 0.7374 | 0.7358 |
| Precision at 0.4 | 0.7046 | 0.7042 |
| Recall at 0.4 | 0.7078 | 0.7225 |
| Parts mAP50-95 | 0.6888 | 0.6904 |
| Defects mAP50-95 | 0.4474 | 0.4494 |
| Training hours | 6.6460 | 7.6120 |

| Class, AP50-95 | Test boxes | real_e40_s0 | synth_e40_s0 |
|---|---|---|---|
| Eng-trans joint (001) | 596 | 0.6719 | 0.6787 |
| Transmission (002) | 502 | 0.7023 | 0.6962 |
| Exhaust pipe (003) | 21754 | 0.5343 | 0.5366 |
| Muffler (004) | 3293 | 0.9105 | 0.9116 |
| Cover (005) | 6149 | 0.7485 | 0.7528 |
| Oil pan (006) | 344 | 0.5682 | 0.5717 |
| Final drive (007) | 329 | 0.6862 | 0.6853 |
| Eng-trans leak (4528) | 314 | 0.6315 | 0.6257 |
| Trans oil leak (4523) | 73 | 0.4280 | 0.4362 |
| Exhaust corrosion (5812) | 30 | 0.0584 | 0.1001 |
| Muffler corrosion (5822) | 268 | 0.8595 | 0.8572 |
| Cover leak (0000) | 262 | 0.1367 | 0.1541 |
| Oil-pan leak (4434) | 497 | 0.6612 | 0.6757 |
| Final-drive leak (4553) | 44 | 0.3561 | 0.2972 |

| Defect | Run | AP50 | AP50-95 | Precision | Recall | Boxes drawn | Found / total |
|---|---|---|---|---|---|---|---|
| 4553 | real_e40_s0 | 0.495 | 0.356 | 0.514 | 0.432 | 37 | 19 / 44 |
| 4553 | synth_e40_s0 | 0.411 | 0.297 | 0.400 | 0.364 | 40 | 16 / 44 |
| 4523 | real_e40_s0 | 0.540 | 0.428 | 0.452 | 0.575 | 93 | 42 / 73 |
| 4523 | synth_e40_s0 | 0.524 | 0.436 | 0.469 | 0.616 | 96 | 45 / 73 |
| 5812 | real_e40_s0 | 0.106 | 0.058 | 0.250 | 0.033 | 4 | 1 / 30 |
| 5812 | synth_e40_s0 | 0.159 | 0.100 | 0.333 | 0.233 | 21 | 7 / 30 |

| Synthetic run / defect | 95% CI of the AP50-95 difference to its real run |
|---|---|
| synth_e40_s0/4553 | -0.145 to +0.022 |
| synth_e40_s0/4523 | -0.067 to +0.081 |
| synth_e40_s0/5812 | -0.026 to +0.105 |

Reading: M1 is the same. 5812 looks better (1 of 30 found, then 7), 4553 looks worse (19 of 44, then 16), 4523 is flat.
All three ranges contain 0, so nothing is proven in either direction.

Open: the second run of each side (`real_e40_s1`, `synth_e40_s1`) was cancelled by the owner on 2026-12-04, to be run later.

Deck: part_detection `reports/synth_results_deck/Synthetic_Data_Results.pptx` (+ .pdf, PNG 1-5).
