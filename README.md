# codec-fire
Compressed-domain fire/smoke detection across HEVC, VP9, AV1 and VVC (BLG 601E)

## Getting the data

[Open in Colab](https://colab.research.google.com/github/ofcosar/codec-fire/blob/main/notebooks/01_get_datasets.ipynb) (the repo is private, so allow Colab access to private repos when it asks for GitHub sign-in). It mounts Google Drive, downloads FIRESENSE into
`MyDrive/codec-fire-data/raw/firesense/`, checks MD5s and writes a manifest CSV per dataset. FLAME 2 is uploaded by hand.
See [docs/data.md](docs/data.md).

FLAME 2 labels are per frame; [`notebooks/04_flame2_clips.ipynb`](notebooks/04_flame2_clips.ipynb) turns them into labelled clips
(one per run of same-label frames, split at missing frames), which notebook 03 cuts frame-exactly from the videos.
See [docs/flame2_clips.md](docs/flame2_clips.md).

## Encoding

[`notebooks/03_encode.ipynb`](notebooks/03_encode.ipynb) normalises the clips and encodes them with libx265, libvpx-vp9, libaom-av1, SVT-AV1 and libvvenc
(low delay, same GOP) into `MyDrive/codec-fire-data/encoded/`. Code in [`codecfire/encode.py`](codecfire/encode.py), settings and reasons in
[docs/encoding.md](docs/encoding.md). Tests (synthetic clips, need an FFmpeg with all five encoders): `python -m pytest tests`.

## Compressed-domain features

`codec_features/` reads the encoded bitstreams with patched reference decoders (HEVC: libde265, VP9: libvpx, AV1: libaom, VVC: VVdeC) and puts block sizes, prediction modes, motion vectors, quantiser and residual information on a shared 8x8 grid.
Build with `bash tools/<codec>/build.sh` (hevc, vp9, av1, vvc), test with `python -m pytest tests -q`.
See [docs/hevc_parser.md](docs/hevc_parser.md) and [docs/codec_parsers.md](docs/codec_parsers.md).

## Window features, leakage-free folds, baseline

[`notebooks/05_features_split_baseline.ipynb`](notebooks/05_features_split_baseline.ipynb) parses the encoded bitstreams into 1 s window features
(`codecfire/features.py`), builds the clip table with fire/smoke targets and groups (one per recorded video, near-duplicates merged),
saves grouped folds that every encoder and classifier reuses, runs the leakage checks, and trains a nested-CV RBF SVM baseline
(`codecfire/dataset.py`, `codecfire/baseline.py`). See [docs/features.md](docs/features.md) and [docs/dataset_split.md](docs/dataset_split.md).

## Classifiers and experiments

[`notebooks/06_classifiers_experiments.ipynb`](notebooks/06_classifiers_experiments.ipynb) runs Gaussian Bayes, linear and RBF SVMs, an MLP and their fusion
on notebook 05's saved folds. It also runs the within- and cross-encoder experiments (with optional per-encoder normalisation), clip-level McNemar tests,
separability (Fisher, Bhattacharyya) and the parse-cost table (`codecfire/experiments.py`). See [docs/experiments.md](docs/experiments.md).

## Markov model, temporal CNN, pixel CNN

[`notebooks/07_sequence_models.ipynb`](notebooks/07_sequence_models.ipynb) adds a Markov model over block-partition symbols and a small temporal CNN (both on notebook 05's per-picture
summaries), a small pixel CNN on decoded pictures as the reference, their fusion with notebook 06's classifiers, and the paired tests between them (`codecfire/seqmodels.py`).
Needs a GPU runtime for the pixel CNN. See [docs/sequence_models.md](docs/sequence_models.md).

Optional: [`notebooks/08_pretrained_reference.ipynb`](notebooks/08_pretrained_reference.ipynb) adds a frozen ImageNet ResNet-50 as a stronger pixel reference, separate from 07's results
([docs/pretrained_reference.md](docs/pretrained_reference.md)).
