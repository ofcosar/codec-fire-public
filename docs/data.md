# Data

Raw videos, encoded streams and features live in Google Drive, never in git.

```
MyDrive/codec-fire-data/
  raw/firesense/    FIRESENSE (Zenodo 836749), downloaded by notebooks/01_get_datasets.ipynb
  raw/flame2/       FLAME 2 (IEEE DataPort), uploaded by hand, see below
  raw/kmu/          KMU Fire & Smoke, downloaded by the notebook
  raw/mivia_fire/   MIVIA Fire, downloaded by the notebook (Google Drive link)
  raw/mivia_smoke/  MIVIA Smoke, downloaded by the notebook (Google Drive link)
  encoded/          output of notebooks/03_encode.ipynb, see encoding.md
  tools/            FFmpeg build used for encoding (downloaded once by notebook 03)
  features/         compressed-domain features (later)
  manifests/        one CSV per dataset, written by the notebook
```

## Datasets

| Dataset | Source | License | Size | How it gets to Drive |
|---|---|---|---|---|
| FIRESENSE | [Zenodo 836749](https://zenodo.org/records/836749) | CC BY 4.0 | 820 MB (2 zips) | notebook downloads it, checks MD5 |
| FLAME 2 | [IEEE DataPort](https://ieee-dataport.org/open-access/flame-2-fire-detection-and-modeling-aerial-multi-spectral-image-dataset) | CC BY 4.0 | 13.6 GB (7 video-pair zips) | manual upload (needs free IEEE login) |
| KMU Fire & Smoke | [KMU CVPR Lab](https://cvpr.kmu.ac.kr/Dataset/Dataset.htm) | academic research only (copyright KMU CVPR Lab) | 323 MB (4 zips), 38 clips | notebook downloads it, checks SHA-256 |
| MIVIA Fire | [MIVIA datasets](https://mivia.unisa.it/datasets) | "Creative Commons" (version not stated) | 984 MB, 31 videos | notebook downloads it (requests); manual fallback |
| MIVIA Smoke | [MIVIA datasets](https://mivia.unisa.it/datasets) | "Creative Commons" (version not stated) | 919 MB, 149 videos, about 35 h | notebook downloads it (requests); manual fallback |
| VisiFire | public page has only demo samples | to check | | ask Prof. Töreyin (ITÜ) |

None of these files may be re-shared publicly. Keep `codec-fire-data` private and never commit data. The features and results (numbers only, no frames) are shared at https://drive.google.com/drive/folders/19WuJb7L8gzoFzBLQc-oPx8CtC1NEDdbv.

### KMU Fire & Smoke

Checked 2026-12-15. Page and all four zip links work. All clips are 320×240, 24 fps, MPEG-4 Part 2 AVI, static cameras, about 74 min in total.

| Zip | SHA-256 (download of 2026-12-15) | Clips | Manifest label |
|---|---|---|---|
| `Indoor_outdoor(short_distance)flame.zip` | `e20caeb21b8e5a194313e0957c677083a8fc8ebe6066d84213a5c188499625c0` | 22 | positive, `flame` |
| `Indoor_outdoor(short_distance)smoke.zip` | `f8c4c57629514306275ecef335ef72e79804989c9bd194ba935ea86bd595ddda` | 2 | positive, `smoke` |
| `Wildfire_smoke.zip` | `e4b7e54d187b5eb7835ceb6ab0877a0e82ffe1b441eb414199aa235f56036c91` | 4 | positive, `wildfire_smoke` |
| `Smoke_flame_like_moving_object.zip` | `c9c7b951faa2c40a7a7b1edb171df6d58721250191ed948f56bcbd9e52ccac18` | 10 | negative, `fire_like` |

Terms (from the page): "The video sequences are copyright of KMU CVPR Lab. and permission is hereby granted for free download for the purposes of only academic research."
Cite one of the lab's papers, for example: B. C. Ko, S. J. Ham, J. Y. Nam, "Modeling and Formalization of Fuzzy Finite Automata for Detection of Irregular Fire Flames," IEEE TCSVT, 21(12), 2011.

### MIVIA Fire and MIVIA Smoke

Checked 2026-12-15. The lab moved to a new site; the old `/datasets/video-analysis-datasets/...` URLs now open the homepage.
The datasets page lists:

* **MIVIA Fire**: 31 videos, 14 with fire or smoke and 17 fire-free but hard (moving red objects, clouds, steam); real recordings and web videos. 984 MB.
* **MIVIA Smoke**: 149 videos of about 15 min each, over 35 h, recorded at the University of Salerno in July 2012. 919 MB.

Both downloads are Google Drive links with a resource key (in the notebook), fetched with `requests`. First download, 2026-12-15:

| File | Size | MD5 | Archive |
|---|---|---|---|
| `mivia_fire.zip` | 1,032 MB | `f1b3ee8dd3db898bf15babe0c585b83b` | zip |
| `mivia_smoke.zip` | 963 MB | `0d8c5ef6ae64de77f66fc4a934a7f38a` | zip |

The zips also contain `__MACOSX/` metadata folders; the notebook deletes them and never indexes them.

Labels (per clip):

* **MIVIA Fire**: `fire1`–`fire14` positive, `fire15`–`fire31` negative. The split is from Table 1 of K. Muhammad et al., Neurocomputing 288 (2018) 30–42;
  the MIVIA page only gives the counts (14 + 17). Some negatives contain smoke or red objects.
* **MIVIA Smoke**: by folder. `SmokeAVI` (59) and `Smoke + Red reflection` (15) positive; `Clouds` (19), `Mountains` (51), `Red reflections` (1), `Sun` (4) negative.
  74 positive, 75 negative. A 2024 Sensors paper ([PMC11280520](https://pmc.ncbi.nlm.nih.gov/articles/PMC11280520/)) reports 59 smoke and 70 no-smoke videos, probably a subset.

Cite: P. Foggia, A. Saggese, M. Vento, "Real-time fire detection for video-surveillance applications using a combination of experts based on color, shape, and motion," IEEE TCSVT, 25(9), 2015;
and R. Di Lascio, A. Greco, A. Saggese, M. Vento, "Improving fire detection reliability by a combination of videoanalytics," ICIAR 2014.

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

`rel_path` is relative to `raw/<dataset>/`. For FIRESENSE `subset` is flame/smoke; for FLAME 2 it is rgb/ir;
for KMU it is flame/smoke/wildfire_smoke/fire_like; for MIVIA Smoke it is the scene folder (SmokeAVI, Clouds, ...).
