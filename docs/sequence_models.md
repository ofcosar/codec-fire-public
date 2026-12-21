# Markov model, temporal CNN and pixel CNN (codecfire/seqmodels.py, notebook 07)

Same windows, targets, groups, saved folds, metrics and paired tests as notebooks 05 and 06. Everything fitted (transition tables, calibration,
scaling, number of epochs) uses the training folds only, and inner splits are grouped. Posteriors are for equal class priors. The inputs of the first two models come from the
per-picture summary of notebook 05 ([features.md](features.md)); no bitstream is parsed again.

## Markov model (`markov`)

In the spirit of Savcı et al. (H.264 macroblock types with Markov models), but on the block partitioning of the newer codecs.

* **Symbols.** Each 32×32 region of each picture gets one of 9 symbols: its mean block side (about 8 or less, 16, 32, 64 or more) × mostly skipped or mostly coded, plus one symbol for mostly
  intra coded. The definition is the same for all codecs, so a model can be tested on another encoder.
* **Model.** One first-order Markov chain per class (start probabilities and transition matrix, pseudo-count 0.01). Every region of a window is one realisation. Every training window has weight 1,
  whatever its resolution and frame rate. Intra pictures are left out and end a run.
* **Decision.** Per region: the log-likelihood ratio fire/no fire, averaged over time. Per window: its mean over all regions and over the 10 % highest regions, because fire and smoke are local.
  A logistic regression turns the two numbers into a posterior. It is fitted on out-of-fold scores of the training groups. The plain product over regions is not used: neighbouring regions are not
  independent, so it would give posteriors of almost exactly 0 or 1.

## Temporal CNN (`tcnn`)

* **Input.** The 50 per-picture numbers over the inter pictures of a window, interpolated to 24 time steps (so any frame rate fits), heavy-tailed ones as log(1 + x), z-scored with the training windows.
* **Network.** Two 1-D convolutions (32 channels, width 3), mean and max over time, dropout 0.5, one output: about 8,000 weights. Small on purpose, since there are few independent scenes.
* **Training.** Class-balanced loss, AdamW, weight decay 0.01. The number of epochs (at most 40) is where the mean validation loss of the 3 inner grouped splits is lowest. Then three networks are trained on all
  training windows and their posteriors averaged.

## Pixel CNN (`cnn_pixel`), the reference

* **Input.** Three pictures per window decoded from the x265 bitstream (`PIXEL_ENCODER`), 128×128 RGB (aspect ratio not kept).
* **Network.** Four 2-D convolution blocks (16, 32, 64, 64), mean and max pooling, dropout 0.5, about 61,000 weights, from scratch. The window's logit is the mean over its three pictures. Random flips, shifts,
  contrast and brightness in training. AdamW, class-balanced loss, batch 32, always 24 epochs, one network.
* **Why a fixed number of epochs.** The first version chose it on one inner split and stopped after 1 to 18 epochs on the KMU clips, where its clip-level balanced accuracy for fire was 0.56. With 24 epochs it was 0.77.
  So this setting was chosen after seeing KMU test results, which the report should say. It makes the reference stronger, not the compressed-domain models. No other setting in this file was changed after seeing results.
* **Limit.** It is a *small* CNN trained from scratch on few scenes, as in the proposal. If a compressed-domain model matches it, that does not show that it would match a large or pretrained network.
  At 128×128, small distant flames are also lost.

## Comparison

* `fusion_all_vote` and `fusion_all_mean` combine the six compressed-domain classifiers (four of notebook 06, `markov`, `tcnn`). The pixel CNN is never fused.
* `versus_pixel.csv`: every model and encoder against the pixel CNN on the same clips: exact McNemar and the scene-level sign-flip test, Holm-corrected within each encoder, task and level.
* `pixel_cost.csv`: CPU time of full decoding plus scaling per picture, and of one CNN pass per window on one thread.

## Outputs (`results/<profile>/`)

`seq_cross_predictions.csv.gz`, `seq_cross_metrics.csv`, `seq_mcnemar_encoders.csv`, `pixel_predictions.csv.gz`, `pixel_cost.csv`, `all_predictions.csv.gz`, `all_metrics.csv`,
`all_by_dataset.csv`, `all_mcnemar_models.csv`, `versus_pixel.csv`, and the tables in `tex/` with every model.

## Checks so far

`tests/test_seqmodels.py`: symbols, transitions that stop at intra pictures, a Markov test where the two classes differ only in the order of the symbols, every window predicted once in its held-out fold,
no influence of the held-out inputs and labels on the fitted model, and that the decoded pictures are the right ones.

Notebooks 06 and 07 also ran end to end outside Colab on the 38 real KMU clips (x265, VP9, SVT-AV1; one quality level, not bitrate-matched; pixel CNN shortened in that run). With 16 scenes for fire and 14 for smoke, no difference
from the pixel CNN was significant at scene level, so those numbers say little about which model is better. Not tried: VVC, libaom, a GPU, Colab.
