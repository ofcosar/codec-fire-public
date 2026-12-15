/*
 * hevc_dump: decode an HEVC Annex-B bitstream with a patched libde265 and
 * write the parsed per-block syntax (CU / PU / TU records) of every picture,
 * in output (display) order, as plain text.
 *
 * Built against libde265 v1.1.3 + tools/hevc/libde265-v1.1.3-codecfire.patch
 * (see tools/hevc/build.sh). Decoding is single-threaded on purpose: the
 * records are appended to per-picture vectors without locking.
 *
 * Output format (one record per line, space separated, version 1):
 *   H <format-version> <libde265-version>
 *   F out_idx dec_idx poc slice_type_mask n_slices slice_nal_bytes slice_header_bytes
 *     coded_width coded_height crop_left crop_right crop_top crop_bottom bit_depth_luma chroma_format_idc
 *     log2_ctb log2_min_cb integrity hash_status n_cu n_pu n_tu
 *   C x y log2_cb ct_depth pred_mode part_mode pcm tq_bypass qp_y
 *     intra0 intra1 intra2 intra3 intra_chroma bits
 *   P x y w h merge pred_l0 pred_l1 ref_idx_l0 ref_idx_l1 mv_l0_x mv_l0_y
 *     mv_l1_x mv_l1_y ref_poc_l0 ref_poc_l1 lt_l0 lt_l1
 *   T x y log2_size c_idx transform_skip n_coeff sum_abs_level bits
 * The C/P/T lines that follow an F line belong to that picture, in decoding
 * order of the syntax. Field meanings are documented in docs/hevc_parser.md.
 *
 * Usage: hevc_dump input.hevc [-o records.txt] [-y decoded.yuv] [--no-hash]
 */

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

#include "libde265/de265.h"
#include "libde265/image.h"
#include "libde265/sps.h"

static const int kFormatVersion = 1;

static void write_yuv(FILE* fh, const de265_image* img)
{
  for (int c = 0; c < 3; c++) {
    int stride;
    const uint8_t* p = de265_get_image_plane(img, c, &stride);
    if (!p) continue;
    int w = de265_get_image_width(img, c);
    int h = de265_get_image_height(img, c);
    int bpp = (de265_get_bits_per_pixel(img, c) + 7) / 8;
    for (int y = 0; y < h; y++) fwrite(p + y * stride, bpp, w, fh);
  }
}

static int g_hash_mismatch = 0;

static void write_picture(FILE* out, const de265_image* img, int out_idx)
{
  if (img->dbg_hash_status == 2) {
    fprintf(stderr, "ERROR: SEI picture hash mismatch (POC %d)\n", img->PicOrderCntVal);
    g_hash_mismatch++;
  }
  const seq_parameter_set& sps = img->get_sps();
  int cl = 0, cr = 0, ct = 0, cb = 0;  // conformance window in luma samples
  if (sps.conformance_window_flag) {
    cl = sps.conf_win_left_offset * sps.SubWidthC;
    cr = sps.conf_win_right_offset * sps.SubWidthC;
    ct = sps.conf_win_top_offset * sps.SubHeightC;
    cb = sps.conf_win_bottom_offset * sps.SubHeightC;
  }
  fprintf(out, "F %d %d %d %u %u %u %u %d %d %d %d %d %d %d %d %d %d %d %d %zu %zu %zu\n",
          out_idx, img->dbg_decode_order, img->PicOrderCntVal,
          (unsigned)img->dbg_slice_type_mask, img->dbg_num_slices,
          img->dbg_slice_nal_bytes, img->dbg_slice_header_bytes,
          sps.pic_width_in_luma_samples, sps.pic_height_in_luma_samples,
          cl, cr, ct, cb, sps.BitDepth_Y, sps.chroma_format_idc,
          sps.Log2CtbSizeY, sps.Log2MinCbSizeY, (int)img->integrity.load(), (int)img->dbg_hash_status,
          img->dbg_cus.size(), img->dbg_pus.size(), img->dbg_tus.size());

  for (const de265_dbg_cu& c : img->dbg_cus) {
    fprintf(out, "C %u %u %u %u %u %u %u %u %d %u %u %u %u %u %u\n",
            c.x, c.y, c.log2CbSize, c.ctDepth, c.predMode, c.partMode,
            c.pcm, c.transquant_bypass, c.qpY,
            c.intraLuma[0], c.intraLuma[1], c.intraLuma[2], c.intraLuma[3],
            c.intraChroma, c.bits);
  }
  for (const de265_dbg_pu& p : img->dbg_pus) {
    fprintf(out, "P %u %u %u %u %u %u %u %d %d %d %d %d %d %d %d %u %u\n",
            p.x, p.y, p.w, p.h, p.merge_flag, p.predFlag[0], p.predFlag[1],
            p.refIdx[0], p.refIdx[1], p.mv[0][0], p.mv[0][1], p.mv[1][0], p.mv[1][1],
            p.refPOC[0], p.refPOC[1], p.refIsLongTerm[0], p.refIsLongTerm[1]);
  }
  for (const de265_dbg_tu& t : img->dbg_tus) {
    fprintf(out, "T %u %u %u %u %u %u %u %u\n",
            t.x, t.y, t.log2TrafoSize, t.cIdx, t.transform_skip,
            t.nCoeff, t.sumAbsLevel, t.bits);
  }
}

int main(int argc, char** argv)
{
  const char* in_path = nullptr;
  const char* out_path = nullptr;
  const char* yuv_path = nullptr;
  bool check_hash = true;

  for (int i = 1; i < argc; i++) {
    if (!strcmp(argv[i], "-o") && i + 1 < argc) out_path = argv[++i];
    else if (!strcmp(argv[i], "-y") && i + 1 < argc) yuv_path = argv[++i];
    else if (!strcmp(argv[i], "--no-hash")) check_hash = false;
    else if (argv[i][0] != '-' && !in_path) in_path = argv[i];
    else {
      fprintf(stderr, "usage: %s input.hevc [-o records.txt] [-y decoded.yuv] [--no-hash]\n", argv[0]);
      return 2;
    }
  }
  if (!in_path) {
    fprintf(stderr, "usage: %s input.hevc [-o records.txt] [-y decoded.yuv] [--no-hash]\n", argv[0]);
    return 2;
  }

  FILE* fh = fopen(in_path, "rb");
  if (!fh) { perror(in_path); return 1; }
  FILE* out = out_path ? fopen(out_path, "w") : stdout;
  if (!out) { perror(out_path); return 1; }
  FILE* yuv = yuv_path ? fopen(yuv_path, "wb") : nullptr;
  if (yuv_path && !yuv) { perror(yuv_path); return 1; }

  de265_decoder_context* ctx = de265_new_decoder();
  // no de265_start_worker_threads(): decode in this thread only
  de265_set_parameter_bool(ctx, DE265_DECODER_PARAM_BOOL_SEI_CHECK_HASH, check_hash);
  de265_set_parameter_bool(ctx, DE265_DECODER_PARAM_SUPPRESS_FAULTY_PICTURES, false);

  fprintf(out, "H %d %s\n", kFormatVersion, de265_get_version());

  // Note: de265_get_next_picture() already pops the picture from the output
  // queue; calling de265_release_next_picture() as well would drop a frame.
  int out_idx = 0;
  int n_warnings = 0;
  int rc = 0;
  bool eof = false;
  static uint8_t buf[1 << 16];

  while (!eof) {
    size_t n = fread(buf, 1, sizeof(buf), fh);
    if (n > 0) {
      de265_error err = de265_push_data(ctx, buf, (int)n, 0, nullptr);
      if (err != DE265_OK) {
        fprintf(stderr, "ERROR: %s\n", de265_get_error_text(err));
        rc = 1;
        break;
      }
    }
    if (feof(fh)) {
      de265_flush_data(ctx);
      eof = true;
    }

    int more = 1;
    while (more) {
      more = 0;
      de265_error err = de265_decode(ctx, &more);
      if (err != DE265_OK) {
        if (err == DE265_ERROR_WAITING_FOR_INPUT_DATA) break;
        fprintf(stderr, "ERROR: %s\n", de265_get_error_text(err));
        rc = 1;
        more = 0;
        eof = true;
        break;
      }
      const de265_image* img;
      while ((img = de265_get_next_picture(ctx)) != nullptr) {
        write_picture(out, img, out_idx++);
        if (yuv) write_yuv(yuv, img);
      }
      for (;;) {
        de265_error w = de265_get_warning(ctx);
        if (w == DE265_OK) break;
        fprintf(stderr, "WARNING: %s\n", de265_get_error_text(w));
        n_warnings++;
      }
    }
  }

  // drain: keep calling de265_decode() until it has nothing more to output
  if (rc == 0) {
    for (int guard = 0; guard < 1000000; guard++) {
      int more = 0;
      de265_error err = de265_decode(ctx, &more);
      const de265_image* img;
      bool got = false;
      while ((img = de265_get_next_picture(ctx)) != nullptr) {
        write_picture(out, img, out_idx++);
        if (yuv) write_yuv(yuv, img);
        got = true;
      }
      if (err != DE265_OK && err != DE265_ERROR_WAITING_FOR_INPUT_DATA) {
        fprintf(stderr, "ERROR: %s\n", de265_get_error_text(err));
        rc = 1;
        break;
      }
      if (!more && !got) break;
    }
  }

  de265_free_decoder(ctx);
  fclose(fh);
  if (out != stdout) fclose(out);
  if (yuv) fclose(yuv);

  fprintf(stderr, "hevc_dump: %d pictures, %d warnings\n", out_idx, n_warnings);
  if (n_warnings > 0 && rc == 0) rc = 3;
  if (g_hash_mismatch > 0) rc = 4;
  return rc;
}
