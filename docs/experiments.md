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

SVM posteriors come from Platt scaling (`CalibratedClassifierCV`, sigmoid, 3-fold) fitted on the training part only. That inner split is not
grouped, so its probabilities can be a little overconfident. It never sees the test fold.

**Fusion** over the four classifiers of one encoder: `fusion_vote` (majority vote, a tie counts as positive) and `fusion_mean` (mean posterior ≥ 0.5).

**Not here yet:** the Markov model over block-partition symbols and the temporal CNN. Both need per-picture grids, which notebook 05 does not keep.

## Experiments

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
* **Separability:** per feature, the Fisher ratio (m₁ − m₀)² / (v₁ + v₀) and the 1-D Gaussian Bhattacharyya distance. For the whole standardised vector,
  the multivariate Gaussian Bhattacharyya distance (covariance ridge 0.1), the Bhattacharyya bound on the Bayes error, and the Fisher criterion of the LDA
  direction. These are descriptive, computed on all windows of a table.
* **Parse cost:** ms per picture per encoder from notebook 05's `feature_log.csv` (dump tool + grid + statistics). With `HOP_S` > `WINDOW_S`, only
  windowed pictures are put on the grid, so report the `hop_s` with the numbers.

## Outputs (`results/<profile>/`)

`within_predictions.csv.gz`, `within_metrics.csv`, `cross_predictions.csv.gz`, `cross_metrics.csv`, `mcnemar_encoders.csv`, `mcnemar_models.csv`,
`separability.csv`, `separability_top_features.csv`, `parse_cost.csv`, `cross_<task>_<level>_<model>.pdf`.

## Tests

`tests/test_experiments.py` (synthetic dataset of `test_dataset_features.py`) checks:
- the exact McNemar p-value on a known case;
- that every model and encoder pair predicts every test window exactly once, in the fold it was held out of;
- fusion, the metrics, the Holm correction and separability.
