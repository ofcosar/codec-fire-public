# VP9, AV1 and VVC compressed-domain parsers

These parsers work like the HEVC one ([hevc_parser.md](hevc_parser.md)): a reference-quality decoder with a small patch copies the parsed block syntax out while it decodes, a small C/C++ tool writes it as text, and `codec_features` turns it into `Frame` objects with `cu`, `pu` and `tu` tables that `codec_features.grid` puts on the shared 8×8 grid.

```
bash tools/vp9/build.sh       # libvpx v1.17.0, about 10 s
bash tools/av1/build.sh       # libaom v3.15.3, about 20 s
bash tools/vvc/build.sh       # VVdeC v3.3.0, about 40 s on 4 cores
python -m pytest tests/test_codec_parsers.py -q      # synthetic clips only
python -m codec_features.extract --codec vp9 clip.ivf clip.npz
python -m codec_features.extract --codec av1 clip.ivf clip.npz      # libaom and SVT-AV1 streams
python -m codec_features.extract --codec vvc clip.266 clip.npz
```

The inputs are the files `codecfire.encode` writes: IVF for VP9 and AV1, Annex-B `.266` for VVC. `--codec` also takes the encoder names (`libvpx-vp9`, `libaom-av1`, `libsvtav1`, `libvvenc`). In Colab:

```
!cd codec-fire && bash tools/vp9/build.sh && bash tools/av1/build.sh && bash tools/vvc/build.sh
```

Status (2026-12-17): built and tested on synthetic clips only, in a cloud session. **Not yet run on real data or in Colab.**

## Tools chosen

| Codec | Decoder | Why | Patch |
|---|---|---|---|
| VP9 | libvpx v1.17.0 (commit `6df3ec3`, GitHub mirror) | The reference VP9 decoder. FFmpeg's VP9 decoder exports only the QP (`AV_FRAME_DATA_VIDEO_ENC_PARAMS`), not block sizes or motion. | `tools/vp9/libvpx-v1.17.0-codecfire.patch`, 60 added lines in 4 files |
| AV1 | libaom v3.15.3 (release tarball from `storage.googleapis.com/aom-releases`, SHA-256 checked) | The reference AV1 decoder. Its `examples/inspect` tool gives mode info per 4×4 unit but no per-transform-block coefficients or bits, so I hook the decoder directly instead (the inspection build option is not needed). | `tools/av1/libaom-v3.15.3-codecfire.patch`, 47 added lines in 4 files |
| VVC | VVdeC v3.3.0 (commit `fa9cc9d`, GitHub) | Fraunhofer's fast VVC decoder, conformant with the VVC standard; it builds with CMake in under a minute. VTM (the reference software) is on `vcgit.hhi.fraunhofer.de`, which is blocked from the cloud session I built this in. | `tools/vvc/vvdec-v3.3.0-codecfire.patch`, 69 added lines in 9 files; adds `source/App/vvc_dump` |

`aomedia.googlesource.com` and `chromium.googlesource.com` (the official libaom and libvpx git hosts) are also blocked from the cloud session, so libaom comes from its official release tarball and libvpx from its official GitHub mirror (`webmproject/libvpx`).

None of the patches change decoding. They add hooks (plain function pointers, `NULL` by default) that are called after a block's mode info and coefficients have been parsed and after a frame or picture is complete, and they count the non-zero coefficient levels while they are read. The dump tools (`tools/*/…_dump.c(pp)`) set the hooks, decode in one thread (the hooks append to arrays without locking) and print the records.

## What is recorded

All positions are luma samples of the displayed picture (VVC: after the conformance window is removed). The dump tools write self-describing text: `S` lines name the columns of every record type, and `codec_features/records.py` reads any of the three formats.

**VP9** (`vp9_dump`): one `B` record per coding block (prediction mode, references, parsed skip flag, segment, effective `qindex`, interpolation filter, transform size, bits); one `P` record per inter prediction block (a block of 8×8 or more, or each 4×4/4×8/8×4 sub-block of a sub-8×8 block, with its own vectors); one `T` record per transform block whose coefficients were read (end of block, number of non-zero levels, sum of their absolute values, bits). Sub-8×8 partitions share one 8×8 mode-info unit, which is the coding block in the `cu` table.

**AV1** (`av1_dump`): one `B` record per coding block (mode, references, both vectors, `skip_txfm`, `skip_mode`, segment, effective `qindex`, motion mode (simple/OBMC/warped), compound type, inter-intra, filter, palette, bits) and one `T` record per transform block whose coefficients were read. One prediction block per inter coding block.

**VVC** (`vvc_dump`): one `C` record per luma coding unit (prediction mode, skip, merge, merge type, affine, geometric partition, CIIP, MMVD, inter direction, QP, quad-tree and total depth, intra mode, MIP, ISP, SBT, LFNST, root CBF, tree type, CABAC bits); one `P` record per prediction block: the CU itself, or each 4×4 sub-block for affine, subblock-TMVP and geometric-partition CUs, with the motion the decoder stored for that position; one `T` record per transform block with cbf = 1 (non-zero levels and their sum; −1 for transform-skip blocks, whose levels are not counted; CABAC bits). In intra pictures VVC codes luma and chroma in separate trees; the `cu` table keeps the luma CUs, and chroma transform blocks are still in the `tu` table. A picture's `coded_bytes` is the size of its slice NAL units (NAL header included, start codes excluded), as for HEVC.

### How the common columns are defined

| Column | VP9 | AV1 | VVC |
|---|---|---|---|
| `pred` intra | intra block | intra block (also intra block copy) | intra or IBC CU |
| `pred` skip | inter block with skip = 1 (no residual) | inter block with `skip_txfm` = 1 (no residual) | `cu_skip_flag` = 1 (merge without residual, as HEVC skip) |
| `qp` | `qindex` 0–255 after segmentation | `qindex` 0–255 after segmentation and delta-q | luma QP 0–63 |
| `mv_x`, `mv_y` | 1/8-pel vectors ÷ 8 ÷ frame distance | 1/8-pel vectors ÷ 8 ÷ frame distance | 1/16-pel vectors ÷ 16 ÷ POC distance |

`qp` is the codec's own quantiser index, so its scale differs between codecs (HEVC/VVC QP, VP9/AV1 qindex). Compare codecs through the rate levels of [encoding.md](encoding.md), not through `qp` values.

Motion vectors keep the HEVC parser's convention: luma pixels per frame of temporal distance, pointing from the current block to its match in the reference (for a past reference, minus the object's velocity), averaged over both references for compound/bi-prediction. VP9 and AV1 have no POC; the dump tools remember which shown frame each frame buffer holds, so the distance is the difference in display index. This matters in practice: SVT-AV1's low-delay structure predicts some frames from a reference two frames back (vectors 6 px for a 3 px/frame pan), which the normalisation brings back to 3. For AV1 blocks with OBMC or warped motion, and VVC affine CUs, the effective motion is not one translation; VVC sub-blocks carry the stored per-4×4 motion, while AV1 warped blocks carry the block's signalled vector. AV1 global motion is not modelled.

Hidden frames (VP9/AV1 alt-ref frames with `show_frame = 0`, and `show_existing_frame`) are refused with an error: their display position is only known later. The study's low-delay settings (`-lag-in-frames 0 -auto-alt-ref 0`) produce none, and `codecfire.encode` already checks this for every bitstream.

## Grid channels

Every parser provides the `COMMON_CHANNELS` (block size, prediction fractions, motion, `qp`, coded fraction). Extra channels per codec (`codec_features.grid.CODEC_CHANNELS`):

| Channel | HEVC | VP9 | AV1 | VVC |
|---|---|---|---|---|
| `cu_bits`, `res_bits`, `n_coeff`, `sum_abs` | ✓ | ✓ | ✓ | ✓ |
| `rect_frac` (non-square coding blocks) | (`nonsquare_frac`: PartMode ≠ 2N×2N) | ✓ | ✓ | ✓ |
| `merge_frac` | ✓ | | | ✓ |
| `compound_frac` (two references) | | ✓ | ✓ | |
| `affine_frac` | | | | ✓ |
| `ct_depth` | ✓ | | | |

Bits are read-position differences of each codec's entropy decoder (VP9 bool decoder, AV1 multi-symbol coder in 1/8 bit, VVC CABAC), so for one block they can be off by a few bits, but they add up. Coefficient levels are the quantised levels before dequantisation (VVC with dependent quantisation: the level after the parity step).

## How it was checked

`tests/make_synthetic_codecs.py` encodes the same synthetic pictures as the HEVC tests (a seeded random texture moving by a known whole number of pixels per frame) with **the study's own options** from `codecfire.encode.encoder_args` (low delay, GOP 10), as three clips: 320×240 at fixed QP; 330×186 at fixed QP (not a multiple of 8, so VVC needs a conformance window and VP9/AV1 have partial blocks); 320×240 with one-pass rate control (300 kbit/s). vvenc also writes MD5 picture-hash SEIs. `tests/test_codec_parsers.py` checks, for libvpx-vp9, libaom-av1, SVT-AV1 and vvenc:

1. The pictures the dump tool decodes are identical (MD5) to FFmpeg's decode of the same stream; vvenc's MD5 SEIs all match.
2. Frame count, display order = decoding order (low delay), sizes, and intra frames exactly every GOP.
3. VP9/AV1: the coded bytes per frame equal the IVF frame sizes; VVC: the slice NAL bytes add up to the file's VCL NAL units.
4. Block bits never exceed the frame's bytes × 8, residual bits never exceed block bits, and for frames over 400 bytes the block bits cover at least half of the frame (observed: 85–100%; the rest is frame headers, and for VP9 the compressed header).
5. Quantiser: with libvpx/libaom at fixed quantiser q every block has `qindex` = 4q; SVT-AV1 uses one `qindex` per frame. vvenc in qp mode (`-qp q -qpa 0`) still sends CU QP deltas: CU QPs stayed within 4 of the slice QP, varied inside intra pictures and the first picture of each 8-picture low-delay GOP, and were constant inside the other pictures.
6. Coding blocks tile the picture exactly once; prediction blocks tile exactly the inter blocks; coded transform blocks of one plane never overlap.
7. At least 85% of the inter area carries exactly the known motion, in every inter frame of every clip and encoder.
8. Integer-pel single-reference vectors point to the block the decoder predicted from: the decoded block differs from the displaced reference block by a median of under 2 grey levels, and from the co-located block by much more.
9. Grid channels have the right shape for cell sizes 4–16, the prediction fractions sum to 1, and cell totals of bits and coefficients equal the block totals.
10. A libaom stream with hidden alt-ref frames is refused. (One-pass libvpx made no alt-ref frames on this clip, so the same check in the VP9 reader is not exercised.)

Encoders used for the tests: Ubuntu 24.04's FFmpeg 6.1 with libvpx 1.14.0, libaom 3.8.2 and SVT-AV1 1.7.0 (older than the BtbN build of the study); vvenc `7804c92` (the BtbN-pinned commit) in FFmpeg `release/8.0` built from source, whose native VVC decoder was the reference for the MD5 check. All 78 VP9/AV1 tests and 27 VVC tests pass; the HEVC tests still pass with the generalised grid code.

Speed (cloud session, one thread, synthetic 1920×1080, 30 frames): decoding and dumping took 0.2 s (VP9), 0.3–0.4 s (AV1) and 0.9 s (VVC); the Python grid step about 0.9 s for any codec. Real footage has many more small blocks, so expect it to be slower.

Not yet checked: real camera footage, 10-bit input to VP9/AV1, several tiles or slices, AV1 superres or film grain, and the newer libvpx/libaom/SVT-AV1 versions of the BtbN build.
