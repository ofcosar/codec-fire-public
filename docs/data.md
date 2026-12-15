# Data

Raw videos, encoded streams and features live in Google Drive, never in git.

```
MyDrive/codec-fire-data/
  raw/firesense/    FIRESENSE (Zenodo 836749), downloaded by notebooks/01_get_datasets.ipynb
  raw/flame2/       FLAME 2 (IEEE DataPort), uploaded by hand, see below
  encoded/          output of the encoder runs (later)
  features/         compressed-domain features (later)
  manifests/        one CSV per dataset, written by the notebook
```

## Datasets

| Dataset | Source | License | Size | How it gets to Drive |
|---|---|---|---|---|
| FIRESENSE | [Zenodo 836749](https://zenodo.org/records/836749) | CC BY 4.0 | 820 MB (2 zips) | notebook downloads it, checks MD5 |
| FLAME 2 | [IEEE DataPort](https://ieee-dataport.org/open-access/flame-2-fire-detection-and-modeling-aerial-multi-spectral-image-dataset) | CC BY 4.0 | 13.6 GB (7 video-pair zips) | manual upload (needs free IEEE login) |
| MIVIA, KMU, VisiFire | later | to check | | |

FIRESENSE MD5s (from the Zenodo record, 2026-12-14):

* `fire_videos.1406.zip` 7cfe8286cc4b45193149186bf67ea00d (622.7 MB): 11 positive, 16 negative
* `smoke_videos.1407.zip` 5ee6bc867c4a9332b4e75f308c26fc23 (197.6 MB): 13 positive, 9 negative

## FLAME 2 upload steps

1. Log in (free IEEE account) at the IEEE DataPort page above.
2. Download the video pair zips `#1` to `#7` (or `#1-7 All Video Pairs.zip`, 13.61 GB). Start with `#6` (1 GB) to test the pipeline.
   Skip `#8 Original Resolution Frame Pairs.zip` (126 GB); it is extracted JPEG frames, not video.
3. Also download `#10 Frame Pair Labels.txt` and `#11 README.txt` (small).
4. Upload the zips and the two text files to `MyDrive/codec-fire-data/raw/flame2/` (a `zips/` subfolder also works).
   The pre-burn videos (#17, #18) are optional; the manifest labels them `negative` (filmed before ignition).
   On a slow link, the Google Drive desktop app is more reliable than the browser for multi-GB files.
5. Run the FLAME 2 section of `notebooks/01_get_datasets.ipynb`.

The raw FLAME 2 videos are unlabeled; labels are per extracted frame. The link between the two is not documented by the dataset;
what is known and what is still assumed is in [`flame2_labels.md`](flame2_labels.md), checked with `notebooks/02_flame2_label_check.ipynb`.

## Manifest columns

`dataset, clip_id, rel_path, label, subset, container, codec, profile, pix_fmt, width, height, fps, frames, duration_s, bitrate_kbps, size_bytes, md5, error`

`rel_path` is relative to `raw/<dataset>/`. For FIRESENSE `subset` is flame/smoke; for FLAME 2 it is rgb/ir.
