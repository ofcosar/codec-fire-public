# codec-fire
Compressed-domain fire/smoke detection across HEVC, VP9, AV1 and VVC (BLG 601E)

## Getting the data

Open `notebooks/01_get_datasets.ipynb` in Google Colab. It mounts Google Drive, downloads FIRESENSE into
`MyDrive/codec-fire-data/raw/firesense/`, checks MD5s and writes a manifest CSV per dataset. FLAME 2 is uploaded by hand.
See [docs/data.md](docs/data.md).
