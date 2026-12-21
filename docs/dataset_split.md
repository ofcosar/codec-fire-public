# Labelled windows and a leakage-free split (codecfire/dataset.py, codecfire/baseline.py)

Notebook 05, parts B to D. The aim: no picture, scene or recording that is in a test fold may influence training.

## 1. Targets

There are two binary tasks: **fire** (visible flame) and **smoke**. A clip gets 1, 0 or *unknown* for each task, using only what its dataset's labels
actually say. When a label says nothing about a task, the clip is left out of that task. Nothing is guessed.

| dataset | fire | smoke |
|---|---|---|
| FIRESENSE | flame/positive → 1, flame/negative → 0 | smoke/positive → 1, smoke/negative → 0 |
| KMU | `flame` → 1, `fire_like` → 0 | `smoke`, `wildfire_smoke` → 1, `fire_like` → 0 |
| MIVIA Fire | positive → 1, negative → 0 | unknown (some negatives contain smoke) |
| MIVIA Smoke | unknown | positive → 1, negative → 0 |
| FLAME 2 clips | first letter of `YY`/`YN`/`NN` | second letter |

A window inherits its clip's targets, since all labels are per clip (FLAME 2 clips are runs of frames with the same label).

## 2. Groups

* **One group per recorded video.** All encoders and levels of a source share its group, because the group belongs to the source and not
  to the bitstream.
* **FLAME 2:** all clips cut from one drone video are one group (`flame2/video<k>`). The two pre-burn videos are their own groups.
* **Near-duplicates are merged.** Every clip gets 16 grey 32×18 thumbnails spread over its length. Two clips whose most similar thumbnails
  correlate at ≥ 0.95 (after removing brightness and contrast) are put in one group. This covers both datasets
  (MIVIA Fire includes web videos that may also appear in other sets) and static cameras that filmed the same place more than once.
  The pairs are saved to `splits/<profile>/near_duplicates.csv` so you can look at them.

Limitation: all of FLAME 2 comes from one prescribed burn, so its videos share place, day and camera. Grouping by video is the best this dataset allows.
Leave-one-dataset-out (cross-dataset) is the stronger test for that.

## 3. Folds

* `StratifiedGroupKFold` on the clip table of each task (k = 5 by default, lowered when a class has fewer groups), with seed 0. A group is in exactly
  one fold. The folds are saved once to `splits/<profile>/folds.json` together with the clip set they were made for, and are reused for
  **every encoder, level and classifier**, so all results are paired.
* If the clip set changes (more data encoded), the notebook stops until the folds are rebuilt on purpose (`REBUILD_FOLDS = True`).
  Make the final folds before looking at test results and keep them.
* **Nested cross-validation:** for each outer fold, hyperparameters are chosen by a grouped, stratified inner cross-validation on the training
  groups only. Feature scaling is part of the model pipeline, so it is also fitted on training data only. The test fold is used once, for the
  prediction.

## 4. Leakage checks (`check_folds`)

The notebook stops if any of these fail:

1. a group of the task has no fold;
2. a source clip has windows in more than one fold (over all encoders and levels);
3. a window has different folds for different encoders;
4. a group has windows in more than one fold;
5. a fold's test part lacks one of the classes;
6. two near-duplicate clips are in different folds.

## 5. Baseline

RBF SVM (`class_weight='balanced'`), C ∈ {0.1, 1, 10, 100}, γ ∈ {scale, 0.01, 0.001}, inner score balanced accuracy.
Reported per encoder, level and task: window-level and clip-level balanced accuracy, F1 and AUC. The clip score is the mean SVM score over the
clip's windows. Per-window predictions go to `results/<profile>/baseline_svm_predictions.csv.gz` for McNemar tests.
