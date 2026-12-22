# Classifiers and experiments (codecfire/experiments.py, notebook 06)

Notebook 06 reads notebook 05's window tables, clip table and saved folds. It never re-splits: every classifier, encoder and level uses the
same folds, so all predictions are paired by `window_id`. The notebook runs the leakage checks of [dataset_split.md](dataset_split.md) again and stops if one fails.

## Classifiers

All four are tuned by a grouped, stratified inner cross-validation on the training groups of each outer fold, inside a pipeline that also
fits the feature scaling (nested CV). The test fold is used only for the prediction.

| name | model | grid |
|---|---|---|
| `gauss_bayes` | Gaussian naive Bayes | `var_smoothing` 1e-9, 1e-6, 1e-3 |
| `svm_linear` | linear SVM, balanced class weights | C 0.01–10 |
| `svm_rbf` | RBF SVM, balanced class weights | C 0.1–100, γ scale/0.01/0.001 |
| `mlp` | MLP 64-32, early stopping | α 1e-4, 1e-2, 1 |

SVM posteriors come from Platt scaling (`PlattSVM`): a sigmoid fitted on out-of-fold margins from **grouped** splits of the training part, with both classes
weighted equally. It never sees the test fold. The first real run (2026-12-22) used splits that ignored the groups. For the linear SVM on fire that gave posteriors
of almost exactly 0.5 for every window of some folds and near-random decisions (x265: clip balanced accuracy 0.52, against 0.65 with grouped calibration), so the
calibration was changed and notebook 06 run again. The error was found from the posteriors and per-fold AUC, not by trying variants until the score rose; the RBF SVM
changed by about 0.02 on fire and smoke, and by up to 0.14 on `densesmoke`, which has only 29 clips (checked on x265 and VP9).

The posteriors of the other models are converted to **equal class priors** before the 0.5 threshold (`equal_prior`), so all models use the same threshold rule.

**Fusion** over the four classifiers of one encoder: `fusion_vote` (majority vote, a tie counts as positive) and `fusion_mean` (mean posterior ≥ 0.5).

The Markov model, the temporal CNN and the pixel CNN are in notebook 07 ([sequence_models.md](sequence_models.md)), on the same windows and folds.

## Experiments

* **Same pictures for every encoder:** windows that some encoder of a level lacks are left out for all of them (`common_windows`; the notebook prints how many).
* **Per dataset, and the dataset-only score:** the datasets differ in class mix, resolution and frame rate, so a classifier can score above 0.5 by recognising the
  dataset. `dataset_only.csv` gives the balanced accuracy of a rule that knows only the dataset; `within_by_dataset.csv` splits the clip-level results by dataset.

* **Within-encoder:** train and test on the same encoder and level.
* **Cross-encoder:** train on encoder A, test on encoder B at the same level. The test fold is the same held-out fold, so the test pictures
  are the same pictures, only coded by a different encoder. It is run twice:
  * on the raw features, where the scales differ between codecs (bits per cell, block sizes);
  * with **per-encoder normalisation** (`+encnorm`): each encoder's features are z-scored with the mean and standard deviation of that encoder's own
    training-fold windows (no labels). This needs some unlabelled footage from the target encoder, which a deployed camera would have.
    On the synthetic test data, raw cross-encoder accuracy was at chance (0.5), and with the normalisation it was 1.0.
* **McNemar:** exact (binomial) McNemar tests between encoders (same classifier) and between classifiers (same encoder). The default is clip level,
  with a clip's decision = its mean posterior, because the windows of one clip are not independent. Holm correction within each family.
  Window-level tests are available (`unit='window'`), but their p-values are optimistic.
* **Group-level test:** clips of one scene are not independent either (FLAME 2: 29 clips from 9 videos). `p_group` is an exact sign-flip permutation test with the group as
  the unit, and conclusions should rest on `p_group_holm`. If the two sides differ in only m groups, p cannot go below 2/2^m: at least 6 differing groups are needed for p < 0.05, more after Holm.
* **Separability:** per feature, the Fisher ratio (m₁ − m₀)² / (v₁ + v₀) and the 1-D Gaussian Bhattacharyya distance. For the whole standardised vector,
  the multivariate Gaussian Bhattacharyya distance (covariance ridge 0.1), the Bhattacharyya bound on the Bayes error, and the Fisher criterion of the LDA
  direction. These are descriptive, computed on all windows of a table.
* **Parse cost:** CPU ms per picture per encoder from `cpu_s` in notebook 05's `feature_log.csv` (dump tool + grid + statistics). Wall time (`parse_s`) also counts waiting for a shared core and for Drive. With `HOP_S` > `WINDOW_S`, only
  windowed pictures are put on the grid, so report the `hop_s` with the numbers.
  The dump tools also reconstruct every picture, so this time includes full decoding: it is an upper bound on the cost of parsing, not evidence of a saving over decoding to pixels.

## Outputs (`results/<profile>/`)

`within_predictions.csv.gz`, `within_metrics.csv`, `within_by_dataset.csv`, `dataset_only.csv`, `cross_predictions.csv.gz`, `cross_metrics.csv`, `mcnemar_encoders.csv`, `mcnemar_models.csv`,
`separability.csv`, `separability_top_features.csv`, `parse_cost.csv`, `cross_<task>_<level>_<model>.pdf`.

## Tests

`tests/test_experiments.py` (synthetic dataset of `test_dataset_features.py`) checks:
- the exact McNemar p-value on a known case;
- that every model and encoder pair predicts every test window exactly once, in the fold it was held out of;
- fusion, the metrics, the Holm correction and separability.
