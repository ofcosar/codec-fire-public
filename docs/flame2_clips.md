# FLAME 2: labelled clips

How the FLAME 2 frame labels become video clips with one label each. Code: [`codecfire/flame2_clips.py`](../codecfire/flame2_clips.py);
Colab: [`notebooks/04_flame2_clips.ipynb`](../notebooks/04_flame2_clips.ipynb); tests: [`tests/test_flame2_clips.py`](../tests/test_flame2_clips.py).
Background on the frame map: [`flame2_labels.md`](flame2_labels.md).

Status (2026-12-17): written and tested on synthetic data and on a frame map rebuilt from the facts in `flame2_labels.md`.
**Not yet run on the real data.**

## Rules

A clip is a run of 254p frames (rows of `manifests/flame2_frame_map_rgb.csv`) that

1. come from the same video,
2. have the same label in `#10) Frame Pair Labels.txt`,
3. map to **consecutive** video frames. Where the dataset authors removed video frames (a gap), the clip ends, so a clip never
   contains video frames that have no label,
4. do not include a frame with two labels. Frame 41,642 is in `38154 41642 YN` and in `41642 45279 YY`, so it is left out.
   (The counts in the paper's Table I, YN 14,317 and YY 25,434, fit 41,642 being `YN`, but leaving one frame out costs nothing.)

Clip names are `v<video>_<first>-<last>_<label>` with 0-based video frame numbers, e.g. `v3_06102-06198_YN`.
Frame numbers are counted in display order from the first decoded frame, exactly as `select=eq(n,...)` counted them in notebook 02.

## Expected result

From the block offsets and gaps in `flame2_labels.md`, the rules give **27 labelled clips** with 53,450 of the 53,451 labelled frames:
2 `NN` (13,700 frames, videos #1-#2), 13 `YN` (14,316) and 12 `YY` (25,434). Clips are 97 frames (3.2 s) to 8,600 frames (287 s) long.
Compared with one clip per label range there are 6 more, because 3 gaps lie inside a label range (block 5: 101 frames inside
`33930-36550`, 500 inside `36551-38030`, 120 inside `38154-41642`; block 6: 400 inside `41642-45279`). The other gaps (blocks 3 and 4)
fall on label boundaries. Notebook 04 prints the real list; the exact position of block 6's gap is taken from the real frame map there.

Optionally (`INCLUDE_PREBURN`, on by default) the two pre-burn videos #17 and #18 are listed as `NN` clips (11,437 and 6,687 frames),
with the same crop as the 1080p clips. They are not in the labels file; "no fire" comes from them being filmed before ignition
(`label_source` column says so).

## Crop

The labels describe the 254p frames, and those show only the centred 5:4 part of each video (found in notebook 02:
1350x1080 at x=285 for the 1080p videos, 2700x2160 at x=570 for the 4K ones). Fire outside that part is not covered by the labels,
so by default (`USE_CROP = True`) every clip is cut to that part. After normalisation (`native1080`: 4K halved, size cropped to a
multiple of 8) every FLAME 2 clip is 1344x1080, for both the 4K and the 1080p videos.

## How the clips are cut

Nothing is copied to Drive. `manifests/flame2_clips_manifest.csv` lists, for each clip, the source video (`src_dataset`, `src_rel_path`),
`start_frame`, `end_frame` and the crop. Notebook 03 treats it like any other manifest (dataset `flame2_clips`): when a clip is normalised,
`codecfire.encode.normalise(frames=(a, b), crop=...)` decodes the source and keeps frames a..b with FFmpeg's `trim=start_frame:end_frame`
filter, then forces exact constant-rate timestamps, crops and normalises. The result is checked: the FFV1 clip must have exactly
`b - a + 1` frames, otherwise the job fails.

The source is decoded from its first frame every time (no seeking), so the cut cannot be shifted by key-frame positions or B-frame
reordering. This costs some decoding time (at most one pass over a video per clip), which is small next to encoding.

Tested on synthetic H.264 videos with B-frames, where every frame carries its own number as its grey level: cuts starting and ending on
and next to key frames, one-frame clips, crop + downscale, and `max_seconds` all give exactly the expected frames. Notebook 04 then checks
the same code on the real videos: for one clip per video it compares the first and last frame of the cut with the 254p frames.

## Choices left open

* **Clip length.** Default: one clip per run (3 s to 287 s). `PIECE_SECONDS` splits runs into fixed pieces instead. Pieces of one run
  are not independent samples (same flight, seconds apart), so train/test splits should be **by video**.
* **Confound in fire / no-fire.** In the labelled set, `NN` comes only from videos #1-#2 (4K source, a different flight); every frame of
  videos #3-#7 has fire. A fire/no-fire classifier trained on these could learn the source instead of the fire. The pre-burn videos
  (1080p like videos #3-#7, no fire) may reduce this. Picture size is no cue: after cropping and normalising, every FLAME 2 clip is
  1344x1080 (`native1080`) or 896x720 (`max720`), 4K or not (tested). What can remain is that the 4K clips are downscaled by 2
  and so look sharper and less noisy than native 1080p; `max720` downscales all of them (by 3 and by 1.5), which narrows but does
  not remove that difference; the smoke task (`YY` vs `YN`) is not affected, since both labels occur in videos #3-#7.
* **`uncertain` rows.** The clip manifest counts the frame-map rows marked `uncertain` in each clip (772 in video #1, all `NN`, and 329 in two
  label ranges of video #5). They can be a few frames off, which matters only at a clip's ends.
* **IR.** Only RGB is cut. The IR videos would need their own frame map (notebook 02 with `KIND = 'Thermal'`).
