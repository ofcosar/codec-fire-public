# Pretrained pixel reference (codecfire/pretrained.py, notebook 08)

Optional. The pixel CNN of notebook 07 is small and trained from scratch on few scenes, so matching or beating it says little. Notebook 08 adds a stronger
reference on the same windows, folds and tests. It only reads the results of notebooks 05 to 07 and writes its own files, so it can be left out without touching anything else.

* **Input.** The same three pictures per window as the pixel CNN, decoded from the x265 bitstream, but at 224×224 (aspect ratio not kept).
* **Network.** ResNet-50 with torchvision's ImageNet weights (`IMAGENET1K_V1`), frozen. Its 2048 features are averaged over the three pictures.
* **Classifier.** Logistic regression with balanced classes on the standardised features. C (1e-4 to 1) is chosen by grouped inner cross-validation on the training folds, like the SVMs. Only this part is trained.
* **Settings** were fixed before any result was seen. Do not change them after looking at the results.
* **Limits.** The pretrained network has seen 1.28 million labelled photos, so this is not a comparison at equal training data. It is not fine-tuned, and it sees single pictures, not motion. Its cost is far above that of the
  small CNN.

## Outputs (`results/<profile>/`)

`pretrained_predictions.csv.gz`, `pretrained_metrics.csv`, `versus_pretrained.csv` (every model and encoder against it: exact McNemar and the scene-level test, Holm-corrected within each encoder, task and level; the
small pixel CNN is one of the rows), `tex/pretrained_<task>_<level>.tex`. The features are cached in `features/<profile>/resnet50_<encoder>_<level>.npz`.

The notebook stops if notebook 06 was run again after 07, because 07's table would then hold older results.

## Checks so far

Run outside Colab with the real weights on the 38 KMU clips (x265): clip-level balanced accuracy 0.79 for fire (16 scenes) and 0.65 for smoke (14 scenes). This only shows that the code works; no setting was changed after it.
