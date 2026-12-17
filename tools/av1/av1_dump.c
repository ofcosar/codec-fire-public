/*
 * av1_dump: decode an AV1 IVF file with a patched libaom and write the parsed
 * per-block syntax of every frame as plain text.
 *
 * Built against libaom v3.15.3 + tools/av1/libaom-v3.15.3-codecfire.patch
 * (see tools/av1/build.sh). Decoding runs in one thread with row-mt off: the
 * patch's hooks append to plain arrays without locking.
 *
 * Output (one record per line, space separated). The first lines name the
 * columns of each record type, so the reader does not depend on positions:
 *   H <format-version> <tool> <decoder-version>
 *   S <tag> <column names...>          schema of records with that tag
 *   F ...   one per decoded frame, followed by its B and T records
 *   B ...   one per coding block, in decoding order
 *   T ...   one per transform block whose coefficients were read
 *   E ...   a frame shown again with show_existing_frame
 * Column meanings are documented in docs/codec_parsers.md.
 *
 * Usage: av1_dump input.ivf [-o records.txt] [-y decoded.yuv]
 */

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "aom/aom_decoder.h"
#include "aom/aomdx.h"
#include "av1/common/av1_common_int.h"
#include "av1/common/blockd.h"
#include "av1/common/common_data.h"
#include "av1/common/quant_common.h"
#include "av1/decoder/decoder.h"

static const int kFormatVersion = 1;

/* ------------------------------------------------------------------ records */

typedef struct {
  int x, y, w, h, bsize, is_inter, intrabc, mode, uv_mode, ref0, ref1;
  int mv0_row, mv0_col, mv1_row, mv1_col, skip_txfm, skip_mode, segment_id;
  int qindex_cur, motion_mode, compound_type, interintra, interp_filter;
  int tx_size, palette_y, palette_uv;
  uint32_t bits_q3;
} BlockRec;

typedef struct {
  int plane, x, y, w, h, tx_size, eob, nnz, sum_abs;
  uint32_t bits_q3;
} TxbRec;

typedef struct {
  void *data;
  size_t n, cap, elem;
} Vec;

static void *vec_push(Vec *v) {
  if (v->n == v->cap) {
    v->cap = v->cap ? 2 * v->cap : 4096;
    v->data = realloc(v->data, v->cap * v->elem);
    if (!v->data) { fprintf(stderr, "out of memory\n"); exit(1); }
  }
  return (char *)v->data + (v->n++) * v->elem;
}

static Vec g_blocks = { NULL, 0, 0, sizeof(BlockRec) };
static Vec g_txbs = { NULL, 0, 0, sizeof(TxbRec) };
static FILE *g_out;
static int g_dec_idx = 0;     /* frames decoded (shown or not) */
static int g_out_idx = 0;     /* frames shown */
static int g_hidden = 0;

/* display index of the frame held by each frame buffer (by pointer) */
#define MAX_BUFS 64
static const RefCntBuffer *g_buf_ptr[MAX_BUFS];
static int g_buf_out[MAX_BUFS];
static int g_buf_dec[MAX_BUFS];

static int buf_slot(const RefCntBuffer *b, int create) {
  for (int i = 0; i < MAX_BUFS; i++)
    if (g_buf_ptr[i] == b) return i;
  if (!create) return -1;
  for (int i = 0; i < MAX_BUFS; i++)
    if (!g_buf_ptr[i]) { g_buf_ptr[i] = b; return i; }
  fprintf(stderr, "too many frame buffers\n");
  exit(1);
}

/* --------------------------------------------------------------------- hooks */

static void on_txb(void *ctx, const MACROBLOCKD *xd, int plane, int blk_row,
                   int blk_col, int tx_size, int eob, int nnz, int sum_abs,
                   uint32_t bits_q3) {
  (void)ctx;
  const int ssx = plane ? xd->plane[plane].subsampling_x : 0;
  const int ssy = plane ? xd->plane[plane].subsampling_y : 0;
  TxbRec *t = (TxbRec *)vec_push(&g_txbs);
  t->plane = plane;
  /* luma-sample position and size of the area the transform block covers;
     a chroma block of a sub-8x8 luma block starts at the even mi position */
  t->x = ((xd->mi_col & ~ssx) * MI_SIZE) + ((blk_col * MI_SIZE) << ssx);
  t->y = ((xd->mi_row & ~ssy) * MI_SIZE) + ((blk_row * MI_SIZE) << ssy);
  t->w = tx_size_wide[tx_size] << ssx;
  t->h = tx_size_high[tx_size] << ssy;
  t->tx_size = tx_size;
  t->eob = eob;
  t->nnz = nnz;
  t->sum_abs = sum_abs;
  t->bits_q3 = bits_q3;
}

static void on_block(void *ctx, const MACROBLOCKD *xd, int mi_row, int mi_col,
                     int bsize, uint32_t bits_q3) {
  (void)ctx;
  const MB_MODE_INFO *m = xd->mi[0];
  BlockRec *b = (BlockRec *)vec_push(&g_blocks);
  b->x = mi_col * MI_SIZE;
  b->y = mi_row * MI_SIZE;
  b->w = block_size_wide[bsize];
  b->h = block_size_high[bsize];
  b->bsize = bsize;
  b->intrabc = m->use_intrabc;
  b->is_inter = is_inter_block(m) && !m->use_intrabc;
  b->mode = m->mode;
  b->uv_mode = b->is_inter ? -1 : m->uv_mode;
  b->ref0 = m->ref_frame[0];
  b->ref1 = m->ref_frame[1];
  b->mv0_row = m->mv[0].as_mv.row;
  b->mv0_col = m->mv[0].as_mv.col;
  b->mv1_row = m->mv[1].as_mv.row;
  b->mv1_col = m->mv[1].as_mv.col;
  b->skip_txfm = m->skip_txfm;
  b->skip_mode = m->skip_mode;
  b->segment_id = m->segment_id;
  b->qindex_cur = m->current_qindex;
  b->motion_mode = m->motion_mode;
  b->compound_type = m->interinter_comp.type;
  b->interintra = b->is_inter && m->ref_frame[1] == INTRA_FRAME;
  b->interp_filter = av1_extract_interp_filter(m->interp_filters, 0) * 3 +
                     av1_extract_interp_filter(m->interp_filters, 1);
  b->tx_size = m->tx_size;
  b->palette_y = m->palette_mode_info.palette_size[0];
  b->palette_uv = m->palette_mode_info.palette_size[1];
  b->bits_q3 = bits_q3;
}

static void on_frame(void *ctx, AV1Decoder *pbi, int frame_decoded,
                     size_t bytes) {
  (void)ctx;
  AV1_COMMON *const cm = &pbi->common;
  if (!frame_decoded) {
    /* OBUs that completed no frame (e.g. a temporal unit's tail): no records */
    if (g_blocks.n || g_txbs.n) {
      fprintf(stderr, "ERROR: block records without a decoded frame\n");
      exit(5);
    }
    return;
  }
  if (cm->show_existing_frame) {
    int s = buf_slot(cm->cur_frame, 0);
    fprintf(g_out, "E %d %d %zu\n", g_out_idx, s >= 0 ? g_buf_dec[s] : -1, bytes);
    g_out_idx++;
    return;
  }
  const int dec_idx = g_dec_idx++;
  int out_idx = -1;
  if (cm->show_frame) out_idx = g_out_idx++;
  else g_hidden++;

  const int intra = frame_is_intra_only(cm);
  int ref_out[INTER_REFS_PER_FRAME], ref_dec[INTER_REFS_PER_FRAME];
  int ref_hint[INTER_REFS_PER_FRAME];
  for (int r = 0; r < INTER_REFS_PER_FRAME; r++) {
    ref_out[r] = ref_dec[r] = ref_hint[r] = -1;
    if (intra) continue;
    const RefCntBuffer *rb = get_ref_frame_buf(cm, LAST_FRAME + r);
    if (!rb) continue;
    int s = buf_slot(rb, 0);
    if (s >= 0) { ref_out[r] = g_buf_out[s]; ref_dec[r] = g_buf_dec[s]; }
    ref_hint[r] = (int)rb->order_hint;
  }

  const SequenceHeader *seq = cm->seq_params;
  fprintf(g_out,
          "F %d %d %d %d %d %d %d %d %d %d %d %d %d %d %d %d %d %d %zu %zu %zu",
          dec_idx, out_idx, cm->current_frame.frame_type, cm->show_frame,
          cm->showable_frame, (int)cm->current_frame.order_hint,
          cm->superres_upscaled_width, cm->superres_upscaled_height,
          cm->width, cm->height, cm->render_width, cm->render_height,
          seq->bit_depth, seq->subsampling_x, seq->subsampling_y,
          cm->quant_params.base_qindex, cm->delta_q_info.delta_q_present_flag,
          cm->seg.enabled, bytes, g_blocks.n, g_txbs.n);
  for (int r = 0; r < INTER_REFS_PER_FRAME; r++) fprintf(g_out, " %d", ref_out[r]);
  for (int r = 0; r < INTER_REFS_PER_FRAME; r++) fprintf(g_out, " %d", ref_dec[r]);
  for (int r = 0; r < INTER_REFS_PER_FRAME; r++) fprintf(g_out, " %d", ref_hint[r]);
  fputc('\n', g_out);

  const BlockRec *bl = (const BlockRec *)g_blocks.data;
  for (size_t i = 0; i < g_blocks.n; i++) {
    const BlockRec *b = &bl[i];
    const int base = cm->delta_q_info.delta_q_present_flag
                         ? b->qindex_cur : cm->quant_params.base_qindex;
    const int qindex = av1_get_qindex(&cm->seg, b->segment_id, base);
    fprintf(g_out,
            "B %d %d %d %d %d %d %d %d %d %d %d %d %d %d %d %d %d %d %d %d %d "
            "%d %d %d %d %d %u\n",
            b->x, b->y, b->w, b->h, b->bsize, b->is_inter, b->intrabc,
            b->mode, b->uv_mode, b->ref0, b->ref1, b->mv0_row, b->mv0_col,
            b->mv1_row, b->mv1_col, b->skip_txfm, b->skip_mode, b->segment_id,
            qindex, b->motion_mode, b->compound_type, b->interintra,
            b->interp_filter, b->tx_size, b->palette_y, b->palette_uv,
            b->bits_q3);
  }
  const TxbRec *tl = (const TxbRec *)g_txbs.data;
  for (size_t i = 0; i < g_txbs.n; i++) {
    const TxbRec *t = &tl[i];
    fprintf(g_out, "T %d %d %d %d %d %d %d %d %d %u\n", t->plane, t->x, t->y,
            t->w, t->h, t->tx_size, t->eob, t->nnz, t->sum_abs, t->bits_q3);
  }
  g_blocks.n = 0;
  g_txbs.n = 0;

  int s = buf_slot(cm->cur_frame, 1);
  g_buf_out[s] = out_idx;
  g_buf_dec[s] = dec_idx;
}

/* ----------------------------------------------------------------------- IVF */

static uint32_t rd32(const uint8_t *p) {
  return p[0] | (p[1] << 8) | (p[2] << 16) | ((uint32_t)p[3] << 24);
}

static void write_image(FILE *fh, const aom_image_t *img) {
  const int hbd = (img->fmt & AOM_IMG_FMT_HIGHBITDEPTH) != 0;
  const int planes = img->monochrome ? 1 : 3;
  for (int p = 0; p < planes; p++) {
    const int w = p ? (int)((img->d_w + img->x_chroma_shift) >> img->x_chroma_shift) : (int)img->d_w;
    const int h = p ? (int)((img->d_h + img->y_chroma_shift) >> img->y_chroma_shift) : (int)img->d_h;
    for (int y = 0; y < h; y++)
      fwrite(img->planes[p] + (size_t)y * img->stride[p], hbd ? 2 : 1, w, fh);
  }
}

int main(int argc, char **argv) {
  const char *in_path = NULL, *out_path = NULL, *yuv_path = NULL;
  for (int i = 1; i < argc; i++) {
    if (!strcmp(argv[i], "-o") && i + 1 < argc) out_path = argv[++i];
    else if (!strcmp(argv[i], "-y") && i + 1 < argc) yuv_path = argv[++i];
    else if (argv[i][0] != '-' && !in_path) in_path = argv[i];
    else in_path = NULL, i = argc;
  }
  if (!in_path) {
    fprintf(stderr, "usage: %s input.ivf [-o records.txt] [-y decoded.yuv]\n", argv[0]);
    return 2;
  }
  FILE *fh = fopen(in_path, "rb");
  if (!fh) { perror(in_path); return 1; }
  g_out = out_path ? fopen(out_path, "w") : stdout;
  if (!g_out) { perror(out_path); return 1; }
  FILE *yuv = yuv_path ? fopen(yuv_path, "wb") : NULL;
  if (yuv_path && !yuv) { perror(yuv_path); return 1; }

  uint8_t hdr[32];
  if (fread(hdr, 1, 32, fh) != 32 || memcmp(hdr, "DKIF", 4)) {
    fprintf(stderr, "ERROR: %s is not an IVF file\n", in_path);
    return 1;
  }
  if (memcmp(hdr + 8, "AV01", 4)) {
    fprintf(stderr, "ERROR: IVF fourcc is %.4s, expected AV01\n", (char *)hdr + 8);
    return 1;
  }

  aom_codec_ctx_t codec;
  aom_codec_dec_cfg_t cfg = { 1, 0, 0, 1 };  /* threads = 1, allow_lowbitdepth */
  if (aom_codec_dec_init(&codec, aom_codec_av1_dx(), &cfg, 0)) {
    fprintf(stderr, "ERROR: decoder init failed\n");
    return 1;
  }
  aom_codec_control(&codec, AV1D_SET_ROW_MT, 0);
  aom_codec_control(&codec, AV1D_SET_OUTPUT_ALL_LAYERS, 0);

  codecfire_txb_hook = on_txb;
  codecfire_block_hook = on_block;
  codecfire_frame_hook = on_frame;

  fprintf(g_out, "H %d av1_dump %s\n", kFormatVersion, aom_codec_version_str());
  fprintf(g_out, "S F dec_idx out_idx frame_type show_frame showable_frame order_hint "
                 "width height coded_width coded_height render_width render_height "
                 "bit_depth ss_x ss_y base_qindex delta_q_present seg_enabled "
                 "coded_bytes n_blk n_txb");
  for (int r = 0; r < INTER_REFS_PER_FRAME; r++) fprintf(g_out, " ref_out%d", r + 1);
  for (int r = 0; r < INTER_REFS_PER_FRAME; r++) fprintf(g_out, " ref_dec%d", r + 1);
  for (int r = 0; r < INTER_REFS_PER_FRAME; r++) fprintf(g_out, " ref_hint%d", r + 1);
  fputc('\n', g_out);
  fprintf(g_out, "S B x y w h bsize is_inter intrabc mode uv_mode ref0 ref1 "
                 "mv0_row mv0_col mv1_row mv1_col skip_txfm skip_mode segment_id "
                 "qindex motion_mode compound_type interintra interp_filter "
                 "tx_size palette_y palette_uv bits_q3\n");
  fprintf(g_out, "S T plane x y w h tx_size eob nnz sum_abs bits_q3\n");
  fprintf(g_out, "S E out_idx dec_idx coded_bytes\n");

  int rc = 0, n_out = 0;
  uint8_t fh12[12];
  uint8_t *buf = NULL;
  size_t cap = 0;
  while (fread(fh12, 1, 12, fh) == 12) {
    size_t sz = rd32(fh12);
    if (sz > cap) { cap = sz; buf = (uint8_t *)realloc(buf, cap); }
    if (fread(buf, 1, sz, fh) != sz) {
      fprintf(stderr, "ERROR: truncated IVF frame\n");
      rc = 1;
      break;
    }
    if (aom_codec_decode(&codec, buf, sz, NULL)) {
      fprintf(stderr, "ERROR: %s (%s)\n", aom_codec_error(&codec),
              aom_codec_error_detail(&codec) ? aom_codec_error_detail(&codec) : "");
      rc = 1;
      break;
    }
    aom_codec_iter_t it = NULL;
    aom_image_t *img;
    while ((img = aom_codec_get_frame(&codec, &it)) != NULL) {
      if (yuv) write_image(yuv, img);
      n_out++;
    }
  }
  aom_codec_destroy(&codec);
  fclose(fh);
  if (g_out != stdout) fclose(g_out);
  if (yuv) fclose(yuv);
  free(buf);
  fprintf(stderr, "av1_dump: %d frames decoded, %d shown, %d output pictures, %d hidden\n",
          g_dec_idx, g_out_idx, n_out, g_hidden);
  if (rc == 0 && n_out != g_out_idx) {
    fprintf(stderr, "ERROR: %d output pictures but %d shown frames\n", n_out, g_out_idx);
    rc = 6;
  }
  return rc;
}
