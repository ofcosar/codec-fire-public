# codec-fire
Compressed-domain fire/smoke detection across HEVC, VP9, AV1 and VVC (BLG 601E)

## Getting the data

[Open in Colab](https://colab.research.google.com/github/ofcosar/codec-fire/blob/main/notebooks/01_get_datasets.ipynb) (the repo is private, so allow Colab access to private repos when it asks for GitHub sign-in). It mounts Google Drive, downloads FIRESENSE into
`MyDrive/codec-fire-data/raw/firesense/`, checks MD5s and writes a manifest CSV per dataset. FLAME 2 is uploaded by hand.
See [docs/data.md](docs/data.md).

## HEVC features

`codec_features/` reads HEVC bitstreams with a patched libde265 and puts CU sizes, prediction modes, motion vectors, QP and residual information on a shared 8x8 grid. Build with `bash tools/hevc/build.sh`, test with `python -m pytest tests -q`. See [docs/hevc_parser.md](docs/hevc_parser.md).
