# synthetic_data: every generated image lives here

Only this file is in git. The images stay on this disk (git-ignored).

| Folder | What it is |
|---|---|
| `training_set/` | Finished images + YOLO labels that go into training. One folder per round. |
| `generation_steps/` | How each image was made, step by step. Not needed for training. |
| `label_check/` | Index of real-label review sheets (`tools/label_check.py`). Run the tool again to redraw the sheets. |

## training_set

| Folder | Images | Made from (generation_steps) | Used in |
|---|---|---|---|
| `round1_429` | 429 | `pilot50` + `batch100` of each class | part_detection `fold_1_synth`, `fold_1_synth2` |
| `round2_281` | 281 | `batch50b` + `batch50c` of each class | part_detection `fold_1_synth2` |

These images are made from fold_1 train photos: use them in fold_1 only.
New rounds: `tools/auto_mask_pilot.py labels --dest synthetic_data/training_set/roundN_<count>`.

## generation_steps

One folder per class, one subfolder per batch: `4553_final_drive_leak`, `4523_trans_oil_leak`,
`5812_exhaust_corrosion`, each with `pilot50`, `batch50b`, `batch50c`, `batch100`.

| Inside a batch | What it is |
|---|---|
| `frames.json` | which real photos were picked |
| `auto_masks/` | SAM outline of the part |
| `<model>/crops/` | the clean part cut from the photo |
| `<model>/masks/` | where the defect may be drawn |
| `<model>/gemini_raw/` | what Gemini returned, and the prompt sent (paid: do not delete) |
| `<model>/final/` | finished full photos, including the rejected ones |
| `<model>/labels/` | label metadata per image |
| `<model>/rejected.json` | numbers of the rejected photos |

Images in `final/` that went into training are hard links to the same file in `training_set/`, so they take no extra
disk space. Deleting one name does not delete the other.

Images made / rejected (2026-12-07):

| Class | Made | Rejected | In training |
|---|---|---|---|
| 4553 | 250 | 9 | 241 |
| 4523 | 250 | 14 | 236 |
| 5812 | 249 | 16 | 233 |

Paths written inside old `frames.json` and `labels/*.json` still use the old folder names
(`output_pilot50_<code>`, `output_batch50b_<code>`, `output_batch50c_<code>`, `output_batch100_<code>`,
`output_training`, `output_training_round2`, `label_check_<code>`). Old name = new place in the tables above.
