# Leave-one-dataset-out test (codecfire/crossdata.py, notebook 09)

The grouped folds of notebook 05 keep every scene on one side of the split. Clips of one dataset can still share a camera, a resolution, a frame rate or a source codec between training and test. This test is stricter: one whole dataset is held out, the models are trained on the others and tested on it.

* **Runs after notebooks 05 and 06.** It reads their files and writes only its own, so notebooks 06 to 08 are not affected and it can be left out.
* **Same as notebook 06:** windows, features, four classifiers and fusion, hyper-parameter grids, grouped inner cross-validation, equal priors, threshold 0.5. Nothing is tuned for this test.
* **Tasks:** fire (FIRESENSE, MIVIA Fire, KMU, FLAME 2) and smoke (FIRESENSE, MIVIA Smoke, KMU, FLAME 2). Dense smoke is labelled by FLAME 2 only, so it cannot be tested this way.
* **Near-duplicates:** training clips that share a group with a clip of the held-out dataset are left out.
* **Reading it:** every dataset has its own score and 0.5 is chance. The mean gives each dataset the same weight, whatever its size. Some classes are very small (FLAME 2 has four clips without fire), so single cells are rough.
* **MIVIA Smoke** is one group and is already tested by models that never saw it in the grouped folds; the difference here is only that its training set holds all the other clips.
* The report table shows the RBF SVM, the classifier also used for the cross-encoder test. All classifiers are in the CSV.

Outputs in `results/<profile>/`: `lodo_predictions.csv.gz`, `lodo_by_dataset.csv` (`bal_acc` = held out, `grouped_bal_acc` = the same clips in notebook 06), `tex/lodo_<task>_<level>.tex`.

## Checks so far

A test on made-up tables (no group of the held-out dataset is trained on), and a full dry run of the notebook outside Colab on the real x265 and VP9 windows. No setting was changed after seeing those scores.
