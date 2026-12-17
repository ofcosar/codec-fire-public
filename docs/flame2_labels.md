# FLAME 2: from frame-pair labels to video segments

FLAME 2 labels are given per *extracted frame pair* (`#10) Frame Pair Labels.txt`, 19 ranges over frames 1 to 53,451),
but the codec experiments need *video* segments. This note records what is known about the link between the two,
and keeps verified facts apart from assumptions. Nothing below the "Assumptions" heading may be used to cut
labelled clips until it has been checked.

Sources (all read 2026-12-15):

* [S1] IEEE DataPort page, FLAME 2: <https://ieee-dataport.org/open-access/flame-2-fire-detection-and-modeling-aerial-multi-spectral-image-dataset>
* [S2] X. Chen et al., "Wildland Fire Detection and Monitoring Using a Drone-Collected RGB/IR Image Dataset", IEEE AIPR 2022 (author copy <https://par.nsf.gov/servlets/purl/10428807>); the dataset page asks users to cite the IEEE Access version (vol. 10, pp. 121301-121317, 2022), whose full text was not reachable from here.
* [S3] `#10) Frame Pair Labels.txt` and `#11) README.txt` in `raw/flame2/` on Drive.
* [S4] `manifests/flame2_manifest.csv` (ffprobe on the extracted videos, written by `notebooks/01_get_datasets.ipynb`).

## Verified facts

| # | Fact | Source |
|---|---|---|
| V1 | Labels: Fire = fire visible in the RGB **and/or** IR frame; Smoke = smoke fills at least 50% of the (254p) RGB frame, visual estimate by two experts. | S1, S2, S3 |
| V2 | Label totals: NN 13,700, YN (fire, no smoke) 14,317, YY 25,434, NY 0, total 53,451. | S2 Table I |
| V3 | Summing the ranges in the labels file gives YY 25,435 and a total of 53,452, one more than V2, because frame **41,642** is listed twice (end of `38154 41642 YN` and start of `41642 45279 YY`). One of the two boundaries is a typo; which one is unknown. | S3 vs S2 |
| V4 | Item #8 (original resolution frames) holds **13,700** RGB frames at 3840x2160, **39,751** RGB frames at 1920x1080 and 53,451 IR frames at 640x512. 13,700 + 39,751 = 53,451. | S1 |
| V5 | Only videos #1 and #2 are 3840x2160; #3 to #7 are 1920x1080. | S1, S4 |
| V6 | The frame pairs were "extracted from the raw video pairs in items #1 - #7". The page gives no per-video frame counts, no file naming, and says nothing about frames being dropped. It also says "53,541 pairs" in one place, against 53,451 everywhere else (probably a digit swap, not checked). | S1 |
| V7 | Frame counts of the videos (ffprobe, 29.97 fps): RGB 8,731 / 5,497 / 12,095 / 9,024 / 8,031 / 5,559 / 7,192 = **56,129**; IR 8,740 / 5,509 / 12,113 / 9,034 / 8,043 / 5,568 / 7,204 = **56,211**. Every IR video is 9 to 18 frames longer than its RGB video. | S4 |
| V8 | So 2,678 RGB frames of the videos are not in the frame-pair set: 14,228 - 13,700 = **528** from videos #1-#2 and 41,901 - 39,751 = **2,150** from videos #3-#7. | V4, V7 (arithmetic) |
| V9 | The labels file's first range is `1 13700 NN`: exactly as many frames as there are 4K frames (V4). | S3, V4 |

## Evidence from the #9 zip file list (read 2026-12-15)

The file list of `#9) 254p Frame Pairs.zip` (8.92 GB, Deflate) was read with HTTP range requests (about 10 MB) and 54
single frames were fetched. Listing: `/mnt/project-files/flame2/zip9_254p_listing.csv` (project files, not in git).

| # | Fact | How checked |
|---|---|---|
| Z1 | 53,451 RGB + 53,451 thermal JPEGs, 254x254, named `254p RGB Images/254p RGB Frame (n).jpg` and `254p Thermal Images/254p Thermal Frame (n).jpg`, n = 1 to 53,451 with none missing. Names carry **no video number**. | file list |
| Z2 | The zip's file times jump (in both folders) between frames 8600/8601, 13700/13701, 25695/25696, 33929/33930, 41100/41101 and 46259/46260. | file list |
| Z3 | At each of these six points the picture changes completely (different scene) in RGB and thermal; neighbouring frames elsewhere look the same. | frames viewed (sheets in `/mnt/project-files/flame2/`) |
| Z4 | So frames 1-53,451 form 7 continuous blocks: 1-8600 (8,600), 8601-13700 (5,100), 13701-25695 (11,995), 25696-33929 (8,234), 33930-41100 (7,171), 41101-46259 (5,159), 46260-53451 (7,192). | Z2 + Z3 |

**Hypothesis H1: block k comes from video #k.** It fits everything seen so far: blocks 1+2 = 13,700 = the 4K count (V4),
and every block is shorter than its video, by 131 / 397 / 100 / 790 / 860 / 400 / 0 frames (block 7 has exactly video #7's
7,192 frames). It is still a hypothesis until the frames are matched to the videos (Part 3 of the notebook).

## What is *not* known

* Which label frame number belongs to which video, and to which frame inside it.
* Why 2,678 RGB frames are missing, and where they were removed (start/end trimming, scattered drops, or both).
* How RGB and IR frames were synchronised (the IR videos are longer, V7).

No source found so far answers these. The DataPort comment pages contain no question or answer about it.

## Assumptions (unverified, do not use yet)

* **A1. Frame numbers follow the video order #1, #2, #3, ... #7.** V9 fits this well (the 13,700 4K frames would then be exactly
  the `NN` block), but a coincidence is possible and the numbering could also follow resolution groups without keeping the video order.
* **A2. If A1 holds, videos #1 and #2 contain no fire.** Then all their extracted frames are labelled NN, and the two videos
  could be used whole as negatives. The 528 frames missing from them are still unlabelled.
* **A3. The frame offset inside videos #3 to #7 is unknown.** Mapping label frames to video frames with "no drops" would put
  boundaries up to 2,150 frames (about 72 s) off. This must not be done.

## How to check (no 126 GB download)

`notebooks/02_flame2_label_check.ipynb` has two parts, both run in Colab:

1. **Look at the videos.** Thumbnails of RGB and IR at fixed times in all 7 pairs. Under A1, videos #1 and #2 show no fire
   in either RGB or IR; the first frames of video #3 show fire with heavy smoke (`13701 14699 YY`); the last ~39 s of video #7
   show fire with little smoke (`52287 53451 YN`). If any of these fails, A1 is wrong.
2. **List the frame zips without downloading them.** A zip keeps its file list at the end, so the notebook reads only that part
   (a few MB) with HTTP range requests, using the download link you copy from IEEE DataPort after logging in. The file names and
   folders inside `#9) 254p Frame Pairs.zip` (8.3 GB) and `#8) Original Resolution Frame Pairs.zip` (126 GB) may show which video each
   frame came from. The listing is saved to `manifests/` on Drive.

3. **Match frames to videos (Part 3).** Tests H1 and gives, for every 254p frame, the video frame it came from: it finds the
   crop that became the 254x254 frame, aligns runs of 30 frames at the start, every 1,000 frames and the end of each block,
   and places any missing frames between runs. It writes `manifests/flame2_frame_map_rgb.csv`, `flame2_alignment_rgb.json`
   and, from the labels file, `flame2_video_segments_rgb.csv` (label ranges as video frame ranges). Tested on synthetic
   videos only (exact result there, including dropped frames); the real-data output must be checked with the side-by-side
   pictures the notebook shows before any clip is cut.

First run on the real data (2026-12-15): blocks 4-7 matched; blocks 1-3 stopped because some probes fell in stretches
where the drone hovers (neighbouring frames look the same), so their offsets were arbitrary. The crop found for blocks
1, 3-7 was the centred, full-height 5:4 part of the frame (1350x1080 at x=285 for 1080p, 2700x2160 at x=570 for 4K),
the IR camera's aspect ratio; block 2's first estimate was slightly off. Changes made after that run:

* a probe is used only when its match is clearly better (under half the error) than any match more than 5 frames away;
  unreliable probes are listed, not used;
* the crop is refined at full resolution before matching (a crop a few pixels off looks like a time shift while the
  drone moves; in a synthetic test a 4-pixel error moved 460 of 560 frames by one), and for each block the best crop
  of another block with the same video size is tried as well;
* every map row says how it was found: `probe` (between two reliable probes with the same offset; nothing can be missing
  there if frames are never repeated), `per-frame`, or `uncertain` (single-frame match not clear).

Accuracy claim: on synthetic videos with hovering stretches and dropped frames the map is exact. On the real videos the
claim is limited to what the notebook shows (reliable probes, row methods, side-by-side pictures); `uncertain` rows can
be off by a few frames.

Second real run (2026-12-15, RGB), from `manifests/flame2_alignment_rgb.json`. Offsets of reliable probes = video frame
minus position in the block; a step up means frames are missing there:

| Block (video) | Video frames used | Missing inside | Reliable probes | Offsets of reliable probes |
|---|---|---|---|---|
| 1 (#1, 8,731) | 100-8,699 | 0 | 13 / 19 | 100 throughout |
| 2 (#2, 5,497) | 0-5,099 | 0 | 6 / 12 | 0 throughout |
| 3 (#3, 12,095) | 0-12,094 | 100 | 25 / 25 | 0, then 100 |
| 4 (#4, 9,024) | 0-8,818 | 585 | 18 / 18 | 0, 285, 585 |
| 5 (#5, 8,031) | 139-8,030 | 721 | 14 / 16 | 139, 240, 740, 860 (probe at 38,430 giving 739 set aside) |
| 6 (#6, 5,559) | 0-5,558 | 400 | 12 / 12 | 0, 400 |
| 7 (#7, 7,192) | 0-7,191 | 0 | 16 / 16 | 0 throughout |

Block 5 stopped because one probe (254p frame 38,430, ratio 0.471, close to the 0.5 limit) gave 739 between two clear
probes giving 740. The notebook now sets aside the weaker probe of such a pair when the conflict is at most 2 frames, and
logs it; a larger conflict still stops the block. All blocks fit H1 (block k = video k). Unreliable probes cluster where
the drone hovers (start of block 1, parts of block 2); those rows are `uncertain`, and blocks 1-2 are all `NN` anyway.
The missing stretches come in round sizes (100, 285, 300, 400, 500 ...), which looks like whole segments removed by
the dataset authors, not random drops; the reason is not documented.

Side-by-side check of run 2 (start, middle and end of blocks 1-4, 6, 7) and of the block-5 re-run (`ONLY = [5]`, 2026-12-17,
including both sides of its three gaps: 101 frames after 254p 35,589, 500 after 37,188, 120 after 40,108): every pair
shows the same picture. All 53,451 labelled frames now have a video frame (`manifests/flame2_frame_map_rgb.csv`).
From `flame2_video_segments_rgb.csv`, the missing stretches in blocks 3 and 4 fall exactly on label-range boundaries
(after `19803-19899 YN`: 100 frames; after `27184-27514 YN`: 285; after `31295-31509 YN`: 300), so the authors seem to have
cut frames at some label changes. Block 6's 400 missing frames lie inside `41642-45279 YY`. When cutting clips, use the
frame map row by row (or split at the gaps), not only a segment's start and end, because those spans include the gaps.

Note: the labels describe the 254p crop, not the full video frame. Fire outside the crop is not covered by the labels;
the crop found in Part 3 says which part of the video the labels describe.

Next step: the labelled clips are built from this map as described in [`flame2_clips.md`](flame2_clips.md).
