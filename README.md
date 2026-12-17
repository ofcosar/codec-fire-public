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

## HEVC features

`codec_features/` reads HEVC bitstreams with a patched libde265 and puts CU sizes, prediction modes, motion vectors, QP and residual information on a shared 8x8 grid. Build with `bash tools/hevc/build.sh`, test with `python -m pytest tests -q`. See [docs/hevc_parser.md](docs/hevc_parser.md).
