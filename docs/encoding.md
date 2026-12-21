# Encoding

Code: [`codecfire/encode.py`](../codecfire/encode.py). Colab notebook: [`notebooks/03_encode.ipynb`](../notebooks/03_encode.ipynb).
Tests on synthetic clips: [`tests/test_encode.py`](../tests/test_encode.py).

Status (2026-12-15): written and tested on synthetic clips only. **Not yet run on the real datasets.**

## Output layout

```
MyDrive/codec-fire-data/
  tools/ffmpeg-n9.1-dlYYYYMMDD-linux64-gpl-9.1.tar.xz    the FFmpeg build used for the whole study
  encoded/<profile>/
    environment.jsonl     FFmpeg build, SHA-256 and encoder versions, one line per notebook run
    qp_table.json         calibrated quantiser per encoder and level (qp mode)
    normalise_log.csv     one row per normalised clip (source format -> normalised format, filter used)
    encode_log.csv        one row per bitstream (settings, size, kbps, bpp, PSNR, checks, full command)
    <dataset>/<encoder>/<level>/<clip>.<ext>     .265 (HEVC), .ivf (VP9, AV1), .266 (VVC)
```

`<clip>` is the manifest's `rel_path` with `/` replaced by `__`. Bitstreams are elementary streams (Annex B for HEVC/VVC, IVF for VP9/AV1)
because the feature parsers read these (patched libde265, libvpx, libaom and VVdeC; see [codec_parsers.md](codec_parsers.md)).
Raw `.265`/`.266` files do not reliably carry the frame rate, so take it from `encode_log.csv`.

## FFmpeg build

Colab's FFmpeg is too old for `libvvenc` (FFmpeg 7.1 or later). The notebook downloads the static GPL Linux build
`ffmpeg-n9.1-latest-linux64-gpl-9.1.tar.xz` from [BtbN/FFmpeg-Builds](https://github.com/BtbN/FFmpeg-Builds) once, stores it in `tools/`,
and reuses it, so every run uses the same binary. (The "latest" release moves daily, and dated builds are deleted after 14 days unless they are the last of a month.)

What I checked about that build (from the build scripts at its `latest` tag, commit `0b392d4`, 2026-12-15): it builds release branches 8.1 and 9.1 and master, and enables
`libx265`, `libvpx`, `libaom`, `libsvtav1` and `libvvenc` (the last two only for FFmpeg > 7.0). Pinned library commits at that tag:
vvenc `7804c92`, SVT-AV1 `5fdf6b2` (v4.3.0), x265 `217c4f9`, libvpx `7e000a4`, libaom `aac27b8`.
I could not download the release from the cloud session, so the asset name `...n9.1-latest...` is inferred from the naming of the
8.1/9.0 assets; the notebook falls back to the 8.1 and master builds if it is wrong, and prints what it used.

## Normalisation (profile `native1080`)

| Step | Setting | Why |
|---|---|---|
| Frame rate | the source rate, forced constant (`fps=` filter) | resampling 4.7 fps FIRESENSE clips to 25 fps would add duplicated frames, i.e. fake zero-motion blocks |
| Size | unchanged, except anything larger than 1920×1080 is downscaled (Lanczos, aspect kept): FLAME 2 4K → 1920×1080 | CPU budget; keeps the other sets at native size |
| Crop | centre crop to a multiple of 8 (at most 7 pixels per side) | features go onto a common 8×8 grid; e.g. 300×236 → 296×232 |
| Pixel format | 8-bit `yuv420p`, SAR 1:1 | common input for all encoders |
| Storage | FFV1 (lossless) in MKV on Colab's local disk, deleted after the clip is encoded | the same lossless input goes to every encoder; not kept on Drive to save space |

`max720` (the notebook default) is the same but with a 1280×720 limit. Sizes therefore still differ between datasets (320×240 for KMU, up to 1920×1080 for FLAME 2);
every encoder sees the same normalised clip, so comparisons between encoders are on identical input.

## Encoder settings

Common to all: **low delay** (no picture reordering, no hidden alt-ref frames), an intra picture every `GOP_SECONDS` = 1 s
(`round(fps)` frames; e.g. 24 for KMU, 5 for a 4.7 fps clip), no scene-cut intra pictures, one-pass, adaptive quantisation off in qp mode.

| Encoder | Speed | Low-delay / GOP options | qp mode | bitrate mode |
|---|---|---|---|---|
| libx265 | `-preset medium` | `keyint=G:min-keyint=G:scenecut=0:bframes=0:open-gop=0` | `-qp Q`, `aq-mode=0` | `-b:v`, VBV max = target, buffer 1 s |
| libvpx-vp9 | `-deadline good -cpu-used 2 -row-mt 1` | `-g G -keyint_min G -lag-in-frames 0 -auto-alt-ref 0` | `-crf Q -qmin Q -qmax Q -b:v 0 -aq-mode 0` | CBR (`-minrate = -maxrate = -b:v`) |
| libaom-av1 | `-usage good -cpu-used 6 -row-mt 1` | `-g G -keyint_min G -lag-in-frames 0 -auto-alt-ref 0` | `-crf Q -qmin Q -qmax Q -b:v 0 -aq-mode 0`, `deltaq-mode=0` | CBR |
| libsvtav1 | `-preset 8` | `-g G`, `pred-struct=1` (low delay), `scd=0` | `-qp Q`, `rc=0:aq-mode=0` | `rc=2` (CBR; SVT-AV1 rejects VBR in low delay) |
| libvvenc | `-preset faster` | `GOPSize=8:PicReordering=0:DecodingRefreshType=none:IntraPeriod=G` | `-qp Q -qpa 0` | `-b:v` |

Notes:

* "No B-frames" here means **no reordering**: decode order = display order. HEVC (x265 with `bframes=0`) codes P slices; VVC low delay codes B slices
  that only reference past pictures (generalised P/B), as in the VTM low-delay configuration. So "B" in a frame-type dump of a `.266` file does not mean reordering.
* vvenc's low-delay setup only works with `GOPSize=8` and `PicReordering=0`, and only accepts `DecodingRefreshType=none` there (it refuses `idr`/`cra`);
  `IntraPeriod=G` still gives an intra random-access picture every G frames (checked: packet key flags at 0, G, 2G, ...).
* vvenc codes in 10 bit internally (its default, `main_10`) even from 8-bit input. The other encoders code 8 bit. PSNR is computed after converting the decoded picture to 8 bit.
* Speed presets change the encoders' decisions and therefore the features. They were chosen for a CPU-limited Colab and should stay fixed for the whole study once chosen.
* Encoders may still use their own frame-level QP offsets (e.g. for intra pictures) in qp mode; "fixed QP" means the base quantiser and no adaptive quantisation.

### Checks done on every bitstream

* HEVC/VVC: largest `sps_max_num_reorder_pics` / `dpb_max_num_reorder_pics` must be 0.
* VP9/AV1: no frame headers with `show_frame = 0` (hidden frames) or `show_existing_frame = 1`.
* Intra/key packets exactly at 0, G, 2G, ...; packet count = normalised frame count.

These use FFmpeg's `trace_headers` filter and packet flags (no decoding). Results go to `encode_log.csv` (`reorder_max`, `hidden_frames`, `low_delay_ok`, `frames_ok`).

## Rate levels

The proposal says encoders should be compared at matched bitrate, because quantiser and CRF values do not mean the same thing across encoders.
Two modes are implemented:

* **`qp` (default)**: every bitstream uses a fixed quantiser. Levels L1-L4 are libx265 at QP 22, 27, 32, 37 (the HEVC common-test-condition QPs).
  For each other encoder, `calibrate_qp` searches the quantiser that gives the same **total** bitrate on a small calibration set
  (default: 2 s from the middle of 2 clips per dataset; short, so the match is approximate). It predicts the next quantiser from the measured ones, accepts one within 3%, and saves every pass to `calibration_cache.json`, so an interrupted run continues. So levels are bitrate-matched on average over the calibration set, not clip by clip; per-clip bitrates and PSNR are logged.
  Without calibration, placeholder values (the same four numbers for every encoder) are used and the notebook warns that they are not matched.
* **`bitrate`**: one-pass rate control at `bpp × width × height × fps` (bpp levels 0.2, 0.1, 0.05, 0.025). Bitrates then match per clip, but the rate controller moves QP over time, which also changes the features.

Why `qp` is the default: in my tests vvenc's one-pass rate control in low-delay mode overshot the target by about 3× (192 kbit/s target → 592 kbit/s on a 20 s synthetic clip;
96/384/768 → 352/1342/2484), while it hit the target in its default random-access mode (211 kbit/s). The other four encoders were at most 12% above the target.
These are results on synthetic test patterns only; they should be re-checked on real clips. The choice between the two modes is yours.

## What was tested, and how

All on synthetic clips (FFmpeg `testsrc2`/`mandelbrot` patterns encoded as MPEG-4, raw BGR24 and MJPEG AVIs at 24, 4.7 and 29.97 fps, 300×236 to 1600×1200), in the cloud session, with
FFmpeg `release/9.1` built from source with vvenc `7804c92` and SVT-AV1 `5fdf6b2` (the same commits as the BtbN build), but **x265 3.5, libvpx 1.14.0 and libaom 3.8.2 from Ubuntu 24.04**,
which are older than the BtbN build. `tests/test_encode.py` (22 tests) checks sizes, frame rates, the low-delay checks for all five encoders in both rate modes, PSNR, resuming, and calibration.
The notebook's cells were also run against a fake Drive folder with synthetic clips (Colab-only cells skipped). Nothing was run in Colab or on real data.

## Open choices (yours)

* `qp` or `bitrate` mode; QP anchor values.
* Speed presets (table above).
* Whether to cut long clips (MIVIA Smoke: 149 × ~15 min) and how: the notebook has a placeholder 60 s cut. FLAME 2 is now encoded as labelled
  clips (`flame2_clips`, see [`flame2_clips.md`](flame2_clips.md)), cut frame-exactly from the videos via the `start_frame`/`end_frame`/`crop_*` columns of its manifest.
* Profile `native1080` vs `max720`, and whether FLAME 2 IR (640×512) is encoded at all.

## Run time and re-runs

The first calibration in Colab (2026-12-21: 1080p, 10 s clips) had measured 7 of about 80 passes 47 minutes after the notebook was started, so the defaults are now
profile `max720`, level L2, 10 s of every clip, and 2 s calibration clips. Other levels can be added later.
`run_jobs` skips a finished bitstream only if its rate mode, quantiser, preset, intra period, start and length limit match the current settings.
Otherwise it encodes it again and appends a new row to `encode_log.csv`; **the last row of an `out_rel_path` is the valid one**.

**Which 10 s.** FIRESENSE, KMU and MIVIA have one label per clip, and about ten of the 22 KMU flame clips begin before the fire is lit (seen on the real clips on 2026-12-21; MIVIA and FIRESENSE were not checked).
So `START = 'middle'` takes the cut from the middle of the clip. This makes a wrong label less likely but does not rule it out. FLAME 2 clips are labelled frame by frame and start at their first frame. The start is logged per clip (`start_s`).

**Impossible frame rates.** MIVIA `fire14.avi` declares 1000 fps (369,243 "frames" in 369 s). A rate above 120 fps is ignored; FFmpeg's second estimate (`r_frame_rate`) is used, and if that is unusable too, the rate is measured from the pictures stored in the first 20 s. Tested on a synthetic file of the same kind, not on `fire14.avi` itself.

## Following a run from another device

`codecfire/runlog.py` (used by notebooks 03, 05 and 06) writes `codec-fire-data/runs/<notebook>_status.json` and a log file at every cell and every 5 minutes:
state (`running`, `between_cells`, `failed`, `stopped`, `finished`), current cell, error, FAILED/CHECK lines and the last output. A `running` status that has not been updated for more than about 15 minutes means that Colab disconnected.
Errors before the code is loaded (Drive mount, settings, GitHub token) are not recorded, and neither is anything after a disconnect. Running all cells again continues the work.

**Crashing encoder.** On 2026-12-21 `libvvenc` died without a message in its third calibration pass in Colab (not reproduced with the same vvenc commit on 32 KMU clips; cause unknown).
`encode` now retries a crash once, then once more with one thread, and reports the return codes. If the calibration still cannot measure a level, its quantiser is estimated from the measured ones, printed as a `WARNING` and listed under `estimated` in `qp_table.json`: such a level is not bitrate-matched by measurement, so say so when reporting it.
