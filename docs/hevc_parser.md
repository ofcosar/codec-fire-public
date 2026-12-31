# HEVC compressed-domain parser

`codec_features` reads an HEVC bitstream (from libx265 or any other HEVC encoder) and writes, for every frame, the block syntax on a fixed grid that the VP9, AV1 and VVC parsers share (see [codec_parsers.md](codec_parsers.md)).

```
bash tools/hevc/build.sh                      # about 15 s; needs git, cmake, g++
python -m pytest tests -q                     # synthetic x265 clips only
python -m codec_features.extract --codec hevc clip.hevc clip.npz --cell 8
```

The input must be an Annex-B elementary stream (`-f hevc` in FFmpeg). For MP4/MKV, run `ffmpeg -i in.mp4 -c:v copy -bsf:v hevc_mp4toannexb -f hevc out.hevc` first.

In Colab:

```
!git clone https://github.com/ofcosar/codec-fire-public.git && cd codec-fire-public && bash tools/hevc/build.sh
```

## Why libde265 (and not FFmpeg or HM)

| Option | What I found | Decision |
|---|---|---|
| FFmpeg `-flags2 +export_mvs` | In FFmpeg master (commit 9a7b36b, 15 Dec 2026) only `mpegutils.c` (MPEG-1/2/4, H.263), `h264dec.c` and `snowdec.c` create `AV_FRAME_DATA_MOTION_VECTORS`. `AV_FRAME_DATA_VIDEO_ENC_PARAMS` (QP) is created only by the H.264, MPEG video and VP9 decoders. The HEVC decoder exports neither, and no FFmpeg decoder exports CU sizes or split decisions. | Not usable for HEVC. |
| HM reference decoder (TAppDecoder) | The reference, so the most authoritative. Its per-block output is the `ENC_DEC_TRACE` syntax trace, a text log of every syntax element, which would still need a parser to rebuild CUs, PUs and final motion vectors (merge candidates are not in the trace). HM's server (`vcgit.hhi.fraunhofer.de`) is blocked from the cloud session I built this in, so I could not build or test it here. | Kept as a possible cross-check from Colab, not the main tool. |
| libde265 v1.1.3 (strukturag, library under LGPL-3.0, GitHub) | A complete HEVC decoder that already stores CB size, PartMode, prediction mode, QP, intra modes and final motion (`PBMotion`) per block for its own use (its `visualize.cc` and the `sherlock265` viewer draw them). It builds in about 15 s with CMake on Ubuntu/Colab. Its reconstruction is bit-exact with FFmpeg on all test clips (below). | **Used.** A patch of about 160 added lines records the parsed syntax per picture. |

## What the patch adds

`tools/hevc/libde265-v1.1.3-codecfire.patch` is applied to libde265 tag v1.1.3 (commit `ba62bf4c`, checked by `build.sh`). It does not change decoding; it only copies values out:

* `read_coding_unit` is wrapped: after each CU is parsed, one **CU record** is written (position, size, coding-tree depth, prediction mode, PartMode, PCM, transquant bypass, final QpY, luma/chroma intra modes, and the CABAC bits read for the CU).
* After each PU's motion is derived (`decode_prediction_unit`, including merge/skip), one **PU record** is written with the final motion vectors, reference indices and the POC of each reference picture.
* `residual_coding` is wrapped: one **TB record** per coded transform block (only blocks with `cbf = 1` call it), with the number of non-zero levels, the sum of their absolute values, and the CABAC bits read.
* Per picture: decoding order, slice types, slice NAL bytes (NAL header and emulation-prevention bytes included, start codes excluded) and slice header bytes.
* The result of the SEI picture-hash check is stored per picture (`hash_status`: 0 = no hash in the stream, 1 = match, 2 = mismatch). Unpatched libde265 can lose a mismatch: when a picture is finished while the next slice NAL is read, `read_slice_NAL()` in `decctx.cc` calls `decode_some()` and then returns `DE265_OK`, so the hash error is dropped. I found this when a test stream with a corrupted hash decoded without error. With the patch, `hevc_dump` exits with code 4 and the Python reader raises an error on any mismatch.

"CABAC bits" are the difference in the arithmetic decoder's read position before and after the CU or TB. This is the number of bits the decoder consumed, which is the usual way to measure bits per block; for a single block it can be off by a few bits because CABAC carries state across block boundaries, but the sums are exact up to the slice header and termination bits.

Decoding runs in one thread (records are appended without locking).

## Output

`hevc_dump in.hevc` writes text records in display order (format in `tools/hevc/hevc_dump.cc`). `codec_features.hevc.HEVCParser` reads them into `Frame` objects with three tables (`cu`, `pu`, `tu`). Coordinates are shifted to the displayed picture (conformance window removed).

Motion vectors: `mv_l0_x` etc. are raw quarter-sample values. `mv_x`, `mv_y` are in luma pixels **per frame of POC distance**: `mv / 4 / (POC_cur − POC_ref)`, averaged over L0 and L1 when a block is bi-predicted. Each list is divided by its signed distance, so for steady motion the two lists agree. The vector points from the current block to its match in the reference, so for a past reference it is minus the object's velocity. With the proposal's low-delay P setting and one reference frame, this equals the raw vector in pixels.

## The shared grid

`codec_features.grid.rasterize(frame, cell=8)` returns one `(rows, cols)` array per channel, with `rows = ceil(H/8)` and `cols = ceil(W/8)` of the displayed picture. Blocks are painted on a 4×4-sample raster (the smallest block in HEVC, VP9, AV1 and VVC) and summed into 8×8 cells, so every value is an area-weighted aggregate. An HEVC CU is at least 8×8, so a cell always lies inside one CU; smaller PUs and TBs are averaged. Edge cells are normalised by the part inside the picture. `cell` can be 4, 8, 16, …

Channels every codec parser must provide (`COMMON_CHANNELS`):

| Channel | Meaning |
|---|---|
| `blk_log2` | log2 of the coding-block side (mean of log2 √(w·h) for non-square blocks) |
| `frac_intra`, `frac_inter`, `frac_skip` | area fractions by prediction type (sum to 1) |
| `mv_frac` | area fraction with a motion vector |
| `mv_x`, `mv_y` | mean vector of that area, px per frame (NaN where `mv_frac` = 0) |
| `qp` | mean luma QP |
| `coded_frac` | area fraction of luma TBs with non-zero coefficients |

HEVC-only channels: `ct_depth`, `merge_frac`, `nonsquare_frac`, `cu_bits`, `res_bits`, `n_coeff`, `sum_abs` (the three bit/coefficient channels are counts inside the cell, spread over each block by area).

`python -m codec_features.extract` saves these as `(T, rows, cols)` float32 arrays in an `.npz`, with `frame_poc`, `frame_type`, `frame_decode_index`, `frame_coded_bytes`, `cell` and a `provenance` JSON string.

## How it was checked

`tests/make_synthetic.py` makes four small clips with libx265 (FFmpeg 6.1.1, x265 picture-hash SEI on, CSV log on): a seeded random texture that shifts by a known whole number of pixels per frame. 320×240 low-delay P at QP 27; the same with B-frames and b-pyramid; 330×186 (needs a conformance window); CRF 28 with AQ. `tests/test_hevc_parser.py` checks:

1. The pictures hevc_dump reconstructs are identical (MD5) to FFmpeg's decode, frame count included. Every picture also passes x265's MD5 picture-hash SEI, and a stream with one corrupted hash byte is rejected.
2. Frame types, decoding order and QP match x265's CSV log. With constant QP every CU has the logged QP. With AQ the area-weighted mean is within 0.05 of x265's logged average (largest gap seen: 0.03; x265 averages a little differently, which I did not track down).
3. Slice NAL bytes × 8 equal x265's logged frame bits exactly, for every frame (plus the VPS/SPS/PPS bytes, which x265 adds to the first frame).
4. CUs tile the picture exactly once, and PUs tile exactly the inter/skip CUs.
5. At least 85% of the inter area carries exactly the known motion (observed 98–100%), for P and B frames and for the cropped clip.
6. Integer L0 vectors point to the block the decoder used: the decoded block differs from the displaced reference block by a median of under 2 grey levels, and from the co-located block by much more.
7. Grid channels have the right shape for cell sizes 4–32, the prediction fractions sum to 1, and the cell totals of bits and coefficients equal the block totals.

Not yet checked: real camera footage, 10-bit input, multiple slices or tiles, and other HEVC encoders (hardware). Speed: a 60-frame 1080p clip takes 1.2 s to decode and dump, and about 5 s in total including the Python grid step.
