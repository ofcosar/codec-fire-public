/*
 * vp9_dump: decode a VP9 IVF file with a patched libvpx and write the parsed
 * per-block syntax of every frame as plain text.
 *
 * Built against libvpx v1.17.0 + tools/vp9/libvpx-v1.17.0-codecfire.patch
 * (see tools/vp9/build.sh). Decoding runs in one thread with row-mt off: the
 * patch's hooks append to plain arrays without locking.
 *
 * Output (one record per line, space separated). The first lines name the
 * columns of each record type (S lines), so the reader does not depend on
 * positions:
 *   H <format-version> vp9_dump <decoder-version>
 *   F ...   one per decoded frame, followed by its B, P and T records
 *   B ...   one per coding block (mode info unit, at least 8x8), decoding order
 *   P ...   one per inter prediction block (sub-8x8 blocks give 2 or 4)
 *   T ...   one per transform block whose coefficients were read
 *   E ...   a frame shown again with show_existing_frame
 * Column meanings are documented in docs/codec_parsers.md.
 *
 * Usage: vp9_dump input.ivf [-o records.txt] [-y decoded.yuv]
 */

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "vpx/vp8dx.h"
#include "vpx/vpx_decoder.h"
#include "vp9/common/vp9_blockd.h"
#include "vp9/common/vp9_common_data.h"
#include "vp9/common/vp9_onyxc_int.h"
#include "vp9/common/vp9_quant_common.h"
#include "vp9/decoder/vp9_decoder.h"

static const int kFormatVersion = 1;

typedef struct {
  int x, y, w, h, bsize, is_inter, mode, uv_mode, ref0, ref1, skip, segment_id;
  int qindex, interp_filter, tx_size, bits;
} BlockRec;

typedef struct {
  int x, y, w, h, ref0, ref1, mv0_row, mv0_col, mv1_row, mv1_col, mode;
} PredRec;

typedef struct {
  int plane, x, y, w, h, tx_size, eob, nnz, sum_abs, bits;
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
static Vec g_preds = { NULL, 0, 0, sizeof(PredRec) };
static Vec g_txbs = { NULL, 0, 0, sizeof(TxbRec) };
static FILE *g_out;
static int g_dec_idx = 0, g_out_idx = 0, g_hidden = 0;

/* display / decode index of the frame held by each frame buffer index */
static int g_buf_out[FRAME_BUFFERS];
static int g_buf_dec[FRAME_BUFFERS];

static void on_token(void *ctx, const MACROBLOCKD *xd, int plane, int row,
                     int col, int tx_size, int eob, int nnz, int sum_abs,
                     int bits) {
  (void)ctx;
  const int ssx = xd->plane[plane].subsampling_x;
  const int ssy = xd->plane[plane].subsampling_y;
  const int mi_col = -xd->mb_to_left_edge >> (3 + MI_SIZE_LOG2);
  const int mi_row = -xd->mb_to_top_edge >> (3 + MI_SIZE_LOG2);
  TxbRec *t = (TxbRec *)vec_push(&g_txbs);
  t->plane = plane;
  /* luma-sample position and size of the area the transform block covers */
  t->x = mi_col * MI_SIZE + ((col * 4) << ssx);
  t->y = mi_row * MI_SIZE + ((row * 4) << ssy);
  t->w = (4 << tx_size) << ssx;
  t->h = (4 << tx_size) << ssy;
  t->tx_size = tx_size;
  t->eob = eob;
  t->nnz = nnz;
  t->sum_abs = sum_abs;
  t->bits = bits;
}

static void push_pred(int x, int y, int w, int h, const MODE_INFO *mi,
                      const int_mv *mv, int mode) {
  PredRec *p = (PredRec *)vec_push(&g_preds);
  p->x = x; p->y = y; p->w = w; p->h = h;
  p->ref0 = mi->ref_frame[0];
  p->ref1 = mi->ref_frame[1];
  p->mv0_row = mv[0].as_mv.row;
  p->mv0_col = mv[0].as_mv.col;
  p->mv1_row = mi->ref_frame[1] > INTRA_FRAME ? mv[1].as_mv.row : 0;
  p->mv1_col = mi->ref_frame[1] > INTRA_FRAME ? mv[1].as_mv.col : 0;
  p->mode = mode;
}

static void on_block(void *ctx, const VP9Decoder *pbi, const MODE_INFO *mi,
                     int mi_row, int mi_col, int bsize, int skip, int bits) {
  (void)ctx;
  const VP9_COMMON *cm = &pbi->common;
  BlockRec *b = (BlockRec *)vec_push(&g_blocks);
  const int bw = 4 << b_width_log2_lookup[bsize];
  const int bh = 4 << b_height_log2_lookup[bsize];
  b->x = mi_col * MI_SIZE;
  b->y = mi_row * MI_SIZE;
  b->w = bw < 8 ? 8 : bw;    /* sub-8x8 partitions share one 8x8 mode info */
  b->h = bh < 8 ? 8 : bh;
  b->bsize = bsize;
  b->is_inter = is_inter_block(mi);
  b->mode = mi->mode;
  b->uv_mode = b->is_inter ? -1 : mi->uv_mode;
  b->ref0 = mi->ref_frame[0];
  b->ref1 = mi->ref_frame[1];
  b->skip = skip;
  b->segment_id = mi->segment_id;
  b->qindex = vp9_get_qindex(&cm->seg, mi->segment_id, cm->base_qindex);
  b->interp_filter = b->is_inter ? mi->interp_filter : -1;
  b->tx_size = mi->tx_size;
  b->bits = bits;
  if (!b->is_inter) return;
  if (bsize >= BLOCK_8X8) {
    push_pred(b->x, b->y, bw, bh, mi, mi->mv, mi->mode);
  } else {
    /* bmi[] is indexed in 4x4 units: 0 1 / 2 3 */
    for (int i = 0; i < 4; i++) {
      const int cx = i & 1, cy = i >> 1;
      if ((bw == 8 && cx) || (bh == 8 && cy)) continue;
      push_pred(b->x + 4 * cx, b->y + 4 * cy, bw, bh, mi, mi->bmi[i].as_mv,
                mi->bmi[i].as_mode);
    }
  }
}

static void on_frame(void *ctx, const VP9Decoder *pbi, size_t bytes) {
  (void)ctx;
  const VP9_COMMON *cm = &pbi->common;
  if (cm->show_existing_frame) {
    fprintf(g_out, "E %d -1 %zu\n", g_out_idx, bytes);
    g_out_idx++;
    g_blocks.n = g_preds.n = g_txbs.n = 0;
    return;
  }
  const int dec_idx = g_dec_idx++;
  int out_idx = -1;
  if (cm->show_frame) out_idx = g_out_idx++;
  else g_hidden++;
  const int intra = cm->frame_type == KEY_FRAME || cm->intra_only;
  int ref_out[REFS_PER_FRAME], ref_dec[REFS_PER_FRAME];
  for (int r = 0; r < REFS_PER_FRAME; r++) {
    ref_out[r] = ref_dec[r] = -1;
    const int idx = cm->frame_refs[r].idx;
    if (!intra && idx >= 0 && idx < FRAME_BUFFERS) {
      ref_out[r] = g_buf_out[idx];
      ref_dec[r] = g_buf_dec[idx];
    }
  }
  fprintf(g_out, "F %d %d %d %d %d %d %d %d %d %d %d %d %d %d %d %zu %zu %zu %zu",
          dec_idx, out_idx, cm->frame_type, cm->intra_only, cm->show_frame,
          cm->width, cm->height, cm->render_width, cm->render_height,
          (int)cm->bit_depth, cm->subsampling_x, cm->subsampling_y,
          cm->base_qindex, cm->seg.enabled, cm->lf.filter_level, bytes,
          g_blocks.n, g_preds.n, g_txbs.n);
  for (int r = 0; r < REFS_PER_FRAME; r++) fprintf(g_out, " %d", ref_out[r]);
  for (int r = 0; r < REFS_PER_FRAME; r++) fprintf(g_out, " %d", ref_dec[r]);
  fputc('\n', g_out);

  const BlockRec *bl = (const BlockRec *)g_blocks.data;
  for (size_t i = 0; i < g_blocks.n; i++) {
    const BlockRec *b = &bl[i];
    fprintf(g_out, "B %d %d %d %d %d %d %d %d %d %d %d %d %d %d %d %d\n", b->x,
            b->y, b->w, b->h, b->bsize, b->is_inter, b->mode, b->uv_mode,
            b->ref0, b->ref1, b->skip, b->segment_id, b->qindex,
            b->interp_filter, b->tx_size, b->bits);
  }
  const PredRec *pl = (const PredRec *)g_preds.data;
  for (size_t i = 0; i < g_preds.n; i++) {
    const PredRec *p = &pl[i];
    fprintf(g_out, "P %d %d %d %d %d %d %d %d %d %d %d\n", p->x, p->y, p->w,
            p->h, p->ref0, p->ref1, p->mv0_row, p->mv0_col, p->mv1_row,
            p->mv1_col, p->mode);
  }
  const TxbRec *tl = (const TxbRec *)g_txbs.data;
  for (size_t i = 0; i < g_txbs.n; i++) {
    const TxbRec *t = &tl[i];
    fprintf(g_out, "T %d %d %d %d %d %d %d %d %d %d\n", t->plane, t->x, t->y,
            t->w, t->h, t->tx_size, t->eob, t->nnz, t->sum_abs, t->bits);
  }
  g_blocks.n = g_preds.n = g_txbs.n = 0;
  g_buf_out[cm->new_fb_idx] = out_idx;
  g_buf_dec[cm->new_fb_idx] = dec_idx;
}

static uint32_t rd32(const uint8_t *p) {
  return p[0] | (p[1] << 8) | (p[2] << 16) | ((uint32_t)p[3] << 24);
}

static void write_image(FILE *fh, const vpx_image_t *img) {
  const int hbd = (img->fmt & VPX_IMG_FMT_HIGHBITDEPTH) != 0;
  for (int p = 0; p < 3; p++) {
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
  if (memcmp(hdr + 8, "VP90", 4)) {
    fprintf(stderr, "ERROR: IVF fourcc is %.4s, expected VP90\n", (char *)hdr + 8);
    return 1;
  }
  for (int i = 0; i < FRAME_BUFFERS; i++) g_buf_out[i] = g_buf_dec[i] = -1;

  vpx_codec_ctx_t codec;
  vpx_codec_dec_cfg_t cfg = { 1, 0, 0 };  /* threads = 1 */
  if (vpx_codec_dec_init(&codec, vpx_codec_vp9_dx(), &cfg, 0)) {
    fprintf(stderr, "ERROR: decoder init failed\n");
    return 1;
  }
  vpx_codec_control(&codec, VP9D_SET_ROW_MT, 0);
  vpx_codec_control(&codec, VP9D_SET_LOOP_FILTER_OPT, 0);

  codecfire_token_hook = on_token;
  codecfire_block_hook = on_block;
  codecfire_frame_hook = on_frame;

  fprintf(g_out, "H %d vp9_dump %s\n", kFormatVersion, vpx_codec_version_str());
  fprintf(g_out, "S F dec_idx out_idx frame_type intra_only show_frame width height "
                 "render_width render_height bit_depth ss_x ss_y base_qindex "
                 "seg_enabled filter_level coded_bytes n_blk n_pred n_txb "
                 "ref_out1 ref_out2 ref_out3 ref_dec1 ref_dec2 ref_dec3\n");
  fprintf(g_out, "S B x y w h bsize is_inter mode uv_mode ref0 ref1 skip segment_id "
                 "qindex interp_filter tx_size bits\n");
  fprintf(g_out, "S P x y w h ref0 ref1 mv0_row mv0_col mv1_row mv1_col mode\n");
  fprintf(g_out, "S T plane x y w h tx_size eob nnz sum_abs bits\n");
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
    if (vpx_codec_decode(&codec, buf, (unsigned int)sz, NULL, 0)) {
      fprintf(stderr, "ERROR: %s (%s)\n", vpx_codec_error(&codec),
              vpx_codec_error_detail(&codec) ? vpx_codec_error_detail(&codec) : "");
      rc = 1;
      break;
    }
    vpx_codec_iter_t it = NULL;
    vpx_image_t *img;
    while ((img = vpx_codec_get_frame(&codec, &it)) != NULL) {
      if (yuv) write_image(yuv, img);
      n_out++;
    }
  }
  vpx_codec_destroy(&codec);
  fclose(fh);
  if (g_out != stdout) fclose(g_out);
  if (yuv) fclose(yuv);
  free(buf);
  fprintf(stderr, "vp9_dump: %d frames decoded, %d shown, %d output pictures, %d hidden\n",
          g_dec_idx, g_out_idx, n_out, g_hidden);
  if (rc == 0 && n_out != g_out_idx) {
    fprintf(stderr, "ERROR: %d output pictures but %d shown frames\n", n_out, g_out_idx);
    rc = 6;
  }
  return rc;
}
