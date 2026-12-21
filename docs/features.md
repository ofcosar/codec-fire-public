# Window features (codecfire/features.py)

Notebook 05, part A. Each bitstream from notebook 03 is parsed with its codec's patched decoder (`codec_features`).
Every displayed picture goes onto the shared 8×8 grid ([codec_parsers.md](codec_parsers.md)), and the pictures are grouped into **windows**.
One window becomes one feature row.

## Windows

* Length `WINDOW_S` = 1 s (default), back to back (`HOP_S` = `WINDOW_S`). A longer hop leaves gaps between windows. The gap pictures are
  still decoded (they have to be) but not put on the grid, so extraction gets faster. Overlapping windows are not supported, because they would put
  near-identical rows into one fold.
* Windows are cut on **display frame numbers of the normalised clip**: window *k* covers frames `[k·hop, k·hop + win)`. These numbers are the
  same for every encoder and level, so `window_id` (`dataset/rel_path#k`) names the same pictures everywhere. That makes predictions
  paired across encoders, which McNemar's test needs.
* Only complete windows are kept. The tail of a clip that is shorter than one window is dropped.
* **Intra pictures are left out** of the statistics. With a 1 s intra period every window has exactly one. In it every cell is intra and
  there is no motion, so it would only dilute the inter-picture statistics. `n_inter` gives the number of pictures used.

## Columns

Grid channels used (all four codecs provide them, so every encoder has the same columns):
`blk_log2, frac_intra, frac_inter, frac_skip, mv_frac, mv_mag, coded_frac, cu_bits, res_bits, n_coeff, sum_abs`
(`mv_mag` = |motion vector| per cell, empty where a cell has no vector).

For each channel, six statistics (`<channel>__<stat>`):

| stat | meaning |
|---|---|
| `mean`, `p95` | per-cell mean over the window's pictures, then its mean / 95th percentile over the cells |
| `tstd_mean`, `tstd_p95` | the same for the per-cell standard deviation over time (how much a cell changes) |
| `tdiff_mean`, `tdiff_p95` | the same for the per-cell mean absolute change between consecutive pictures (flicker) |

The 95th percentile is there because fire and smoke usually cover only part of the picture. A frame-wide mean would wash them out.

Window-wide statistics: `mv_vy_mean` (mean vertical motion of the content, negative = upwards), `mv_coherence` (|mean vector| / mean |vector|),
`mv_moving_frac` (cells moving more than 0.5 px/frame), `mv_up_frac` (cells moving up more than 0.25 px/frame),
`bpp_mean` and `bpp_cv` (coded bits per luma sample of the inter pictures, and their coefficient of variation).
The parsers' vectors point from a block back to its match in an earlier picture, so they are the opposite of the motion of the content; `window_features` flips the sign.

72 features in total. `qp` is **not** used by default. In fixed-QP mode it is almost constant within a bitstream, and between codecs it is on
different scales (QP vs qindex), so it mainly tells the classifier which encoder or level it is looking at. `OPTIONAL_CHANNELS` lets you add it back.

## Output

* `features/<profile>/windows__<encoder>__<level>.csv`: one row per window, with the ids of the encode log
  (`dataset, clip_id, rel_path, encoder, codec, level, out_rel_path, win, frame_start, frame_end, n_frames, n_inter`) and the 72 features.
* `features/<profile>/feature_log.csv`: one row per bitstream (windows, `parse_s` = wall time and `cpu_s` = CPU time of parse + grid + statistics, error).
  Bitstreams listed there without an error are skipped on the next run, unless they were encoded again or `WINDOW_S`/`HOP_S` changed.
  A bitstream whose parsed picture count differs from the encode log counts as failed.
* Read the windows with `features.load_windows`, not directly: the files are only appended to, and it keeps only the rows of each bitstream's last successful extraction (`run_id`).

## Per-picture summary (codecfire/sequences.py)

The window table has lost the order of the pictures, which the Markov model and the temporal CNN need. The same parse therefore also writes
`features/<profile>/sequences/<out_rel_path>.npz`, one file per bitstream, with every picture that lies in a window (**intra pictures included**, marked in `intra`):

* `stats` (pictures × 50): for each of the 11 channels the mean, standard deviation and 95th percentile over the 8×8 cells; the share of the picture covered by coding
  blocks of each area (`area_4` = 4×4 … `area_14` = 128×128); mean motion, coherence, moving and upward fractions; bits per luma sample.
* `maps` (pictures × 8 × rows × cols): the channels `blk_log2, frac_intra, frac_skip, mv_frac, mv_x, mv_y, coded_frac, cu_bits` averaged (`cu_bits`: summed) over
  **32×32-pixel regions**, stored in 8 bits. `sequences.decode_maps` turns them back into units. A 720p picture has 23×40 regions.
* Motion is the motion of the content (minus the parsers' vectors), as in the window table.
* `run_id` links the file to the window rows. `sequences.load` refuses a file from another extraction.

A bitstream that has windows but no summary is parsed again. The window features do not change. The CPU time of the summary is logged as `summary_s` and is **not** part of `cpu_s`,
so the parse-cost experiment does not count it.

Measured on 10 s clips: about 0.4 MB and 1 s of CPU time per 720p bitstream (a mosaic of 12 KMU clips), 0.07 MB per 320×240 KMU clip.

## Speed

Measured in a cloud session (one core per bitstream) on a synthetic 1344×1080, 30 fps clip with heavy temporal noise (worst case: many small blocks):
about 200 ms per picture for HEVC, 140 ms for SVT-AV1 and 60 ms for VP9, all included. Most of it is the dump tool itself (the HEVC tool printed
200 MB of records for 90 pictures). Real footage should be cheaper, but this is not measured yet. The parse time per bitstream is in `feature_log.csv`.
If it is too slow, use `WORKERS = 2`, a larger `HOP_S`, or the `max720` profile.

## Tests

`tests/test_dataset_features.py`: synthetic positives (a flickering patch moving upwards on a panning background) and negatives (pan only),
encoded with the study's settings by every encoder available. The tests check that the windows cover each clip and leave out the intra
pictures, that a re-run skips finished bitstreams, and that window ids are the same for every encoder. They also run the near-duplicate check and
the leakage checks (including a planted leak), and the SVM baseline.
