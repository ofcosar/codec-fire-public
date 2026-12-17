/*
 * vvc_dump: decode a VVC Annex-B bitstream with a patched VVdeC and write the
 * parsed per-block syntax of every picture, in output (display) order, as
 * plain text.
 *
 * Built inside the VVdeC v3.3.0 source tree (as source/App/vvc_dump) with
 * tools/vvc/vvdec-v3.3.0-codecfire.patch, see tools/vvc/build.sh. Decoding
 * runs with threads = 0 and parse delay 0 (one thread), because the patch's
 * hooks append to plain containers without locking.
 *
 * Output (one record per line, space separated). The first lines name the
 * columns of each record type (S lines):
 *   H <format-version> vvc_dump <decoder-version>
 *   F ...   one per output picture, followed by its C, P and T records
 *   C ...   one per luma coding unit (chroma-only CUs of a dual tree are left out)
 *   P ...   one per prediction block with motion: one per inter CU, or one per
 *           4x4 sub-block for affine, SbTMVP and geometric-partition CUs
 *   T ...   one per transform block with coded coefficients (cbf = 1)
 * Positions are luma samples in the coded picture (before conformance
 * cropping). Column meanings are documented in docs/codec_parsers.md.
 *
 * Usage: vvc_dump input.266 [-o records.txt] [-y decoded.yuv] [--no-hash]
 */

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <map>
#include <unordered_map>
#include <string>
#include <vector>

#include "vvdec/vvdec.h"
#include "vvdec/version.h"

#include "CommonLib/CodingStructure.h"
#include "CommonLib/Picture.h"
#include "CommonLib/Slice.h"
#include "CommonLib/Unit.h"
#include "DecoderLib/CodecFireHooks.h"

using namespace vvdec;

static const int kFormatVersion = 1;

struct TuRec
{
  int c_idx, x, y, w, h, nnz, sum_abs, ts;
  unsigned bits;
};

struct PicRecords
{
  int         dec_idx = 0;
  std::string f_tail;   // F fields after out_idx
  std::vector<std::string> lines;
};

static std::unordered_map<const CodingUnit*, unsigned>   g_cu_bits;
static std::unordered_map<const Picture*, std::vector<TuRec>> g_tus;
static std::map<int, PicRecords>                         g_done;   // by POC, waiting for output
static int g_dec_idx = 0;
static std::deque<size_t> g_vcl_bytes;   // sizes of the VCL NAL units fed so far, not yet assigned

static void on_cu( void*, const CodingUnit& cu, unsigned bits )
{
  g_cu_bits[&cu] = bits;
}

static void on_residual( void*, const TransformUnit& tu, int compID, int nnz, int sum_abs, int ts, unsigned bits )
{
  const CompArea& a = tu.blocks[compID];
  const ChromaFormat cf = tu.cu->cs->area.chromaFormat;
  const int sx = getComponentScaleX( ComponentID( compID ), cf );
  const int sy = getComponentScaleY( ComponentID( compID ), cf );
  TuRec r;
  r.c_idx   = compID;
  r.x       = a.x << sx;
  r.y       = a.y << sy;
  r.w       = a.width << sx;
  r.h       = a.height << sy;
  r.nnz     = nnz;
  r.sum_abs = sum_abs;
  r.ts      = ts;
  r.bits    = bits;
  g_tus[tu.cu->cs->picture].push_back( r );
}

static int ref_poc( const CodingUnit& cu, int list, int idx )
{
  if( idx < 0 ) return 0;
  return cu.slice->getRefPOC( RefPicList( list ), idx );
}

static void on_picture( void*, Picture& pic )
{
  CodingStructure& cs  = *pic.cs;
  const SPS&       sps = *cs.sps;
  const PPS&       pps = *cs.pps;
  PicRecords rec;
  rec.dec_idx = g_dec_idx++;

  // slice NAL units arrive in decoding order, and a picture is reconstructed only
  // after all its slices were parsed: the next n_slices VCL NAL units are its own
  size_t slice_bytes = 0;
  for( size_t i = 0; i < pic.slices.size(); i++ )
  {
    if( g_vcl_bytes.empty() )
    {
      fprintf( stderr, "ERROR: picture POC %d has more slices than VCL NAL units were read\n", pic.poc );
      exit( 5 );
    }
    slice_bytes += g_vcl_bytes.front();
    g_vcl_bytes.pop_front();
  }

  unsigned type_mask = 0;
  int      slice_qp  = pic.slices.empty() ? 0 : pic.slices[0]->getSliceQp();
  for( const Slice* s: pic.slices ) type_mask |= 1u << int( s->getSliceType() );

  char buf[512];
  int  n_cu = 0, n_pu = 0, n_tu = 0;
  std::vector<std::string>& L = rec.lines;

  const int nCtus = cs.pcv->sizeInCtus;
  for( int ctu = 0; ctu < nCtus; ctu++ )
  {
    for( auto& cu: cs.traverseCUs( ctu ) )
    {
      if( !cu.Y().valid() ) continue;   // chroma CU of a dual tree
      auto it = g_cu_bits.find( &cu );
      const unsigned bits = it == g_cu_bits.end() ? 0u : it->second;
      if( it != g_cu_bits.end() ) g_cu_bits.erase( it );
      const bool inter = cu.predMode() == MODE_INTER;
      snprintf( buf, sizeof( buf ),
                "C %d %d %d %d %d %d %d %d %d %d %d %d %d %d %d %d %d %d %d %d %d %d %d %d %u",
                cu.lx(), cu.ly(), cu.lwidth(), cu.lheight(), int( cu.predMode() ), int( cu.skip() ),
                int( inter && cu.mergeFlag() ), int( cu.mergeType() ), int( inter && cu.affineFlag() ),
                int( inter && cu.geoFlag() ), int( inter && cu.ciipFlag() ), int( inter && cu.mmvdFlag() ),
                inter ? int( cu.interDir() ) : 0, int( cu.qp ), int( cu.qtDepth ), int( cu.depth ),
                inter ? -1 : int( cu.intraDir[0] ), int( !inter && cu.mipFlag() ), int( cu.ispMode() ),
                int( cu.sbtInfo() ), int( cu.lfnstIdx() ), int( cu.rootCbf() ), int( cu.treeType() ),
                int( cu.chType() ), bits );
      L.emplace_back( buf );
      n_cu++;
      if( !inter ) continue;

      const bool subblock = cu.affineFlag() || cu.geoFlag() || cu.mergeType() == MRG_TYPE_SUBPU_ATMVP;
      const int  step     = subblock ? 4 : 0;
      const int  x0 = cu.lx(), y0 = cu.ly();
      const int  w = cu.lwidth(), h = cu.lheight();
      for( int y = y0; y < y0 + h; y += ( step ? step : h ) )
      {
        for( int x = x0; x < x0 + w; x += ( step ? step : w ) )
        {
          const MotionInfo& mi = cs.getMotionInfo( Position( x, y ) );
          const int r0 = mi.miRefIdx[0], r1 = mi.miRefIdx[1];
          snprintf( buf, sizeof( buf ), "P %d %d %d %d %d %d %d %d %d %d %d %d %d %d %d", x, y,
                    step ? step : w, step ? step : h, r0, r1, ref_poc( cu, 0, r0 ), ref_poc( cu, 1, r1 ),
                    r0 >= 0 ? mi.mv[0].hor : 0, r0 >= 0 ? mi.mv[0].ver : 0,
                    r1 >= 0 ? mi.mv[1].hor : 0, r1 >= 0 ? mi.mv[1].ver : 0,
                    int( cu.mergeFlag() ), int( cu.affineFlag() ), int( subblock ) );
          L.emplace_back( buf );
          n_pu++;
        }
      }
    }
  }
  // any CU bits left for this picture belong to chroma-only CUs: drop them
  for( auto it = g_cu_bits.begin(); it != g_cu_bits.end(); )
  {
    if( it->first->cs == &cs ) it = g_cu_bits.erase( it );
    else ++it;
  }
  auto tit = g_tus.find( &pic );
  if( tit != g_tus.end() )
  {
    for( const TuRec& t: tit->second )
    {
      snprintf( buf, sizeof( buf ), "T %d %d %d %d %d %d %d %d %u", t.c_idx, t.x, t.y, t.w, t.h, t.nnz, t.sum_abs,
                t.ts, t.bits );
      L.emplace_back( buf );
      n_tu++;
    }
    g_tus.erase( tit );
  }

  const Window& conf = pps.getConformanceWindow();
  const int     ux   = SPS::getWinUnitX( sps.getChromaFormatIdc() );
  const int     uy   = SPS::getWinUnitY( sps.getChromaFormatIdc() );
  snprintf( buf, sizeof( buf ), "%d %d %u %u %zu %u %u %u %d %d %d %d %d %d %d %d %d %d %d",
            rec.dec_idx, pic.poc, type_mask, unsigned( pic.slices.size() ), slice_bytes, pic.getNaluBits(),
            pps.getPicWidthInLumaSamples(), pps.getPicHeightInLumaSamples(),
            conf.getWindowLeftOffset() * ux, conf.getWindowRightOffset() * ux,
            conf.getWindowTopOffset() * uy, conf.getWindowBottomOffset() * uy,
            sps.getBitDepth(), int( sps.getChromaFormatIdc() ), int( sps.getMaxCUWidth() ), slice_qp,
            n_cu, n_pu, n_tu );
  rec.f_tail = buf;
  if( g_done.count( pic.poc ) )
  {
    fprintf( stderr, "ERROR: two pictures with POC %d waiting for output\n", pic.poc );
    exit( 5 );
  }
  g_done[pic.poc] = std::move( rec );
}

static FILE* g_out = nullptr;
static FILE* g_yuv = nullptr;
static int   g_out_idx = 0;
static int   g_hash_mismatch = 0;
static bool  g_check_hash = true;

static void write_frame( const vvdecFrame* f )
{
  const vvdecPicAttributes* pa = f->picAttributes;
  if( !pa )
  {
    fprintf( stderr, "ERROR: output frame without picture attributes\n" );
    exit( 5 );
  }
  auto it = g_done.find( int( pa->poc ) );
  if( it == g_done.end() )
  {
    fprintf( stderr, "ERROR: no records for output picture POC %ld\n", (long) pa->poc );
    exit( 5 );
  }
  int hash = pa->picHashError == VVDEC_DPH_OK ? 1 : pa->picHashError == VVDEC_DPH_MISMATCH ? 2 : 0;
  if( hash == 2 )
  {
    fprintf( stderr, "ERROR: SEI picture hash mismatch (POC %ld)\n", (long) pa->poc );
    g_hash_mismatch++;
  }
  fprintf( g_out, "F %d %s %d %u %u\n", g_out_idx++, it->second.f_tail.c_str(), hash, f->width, f->height );
  for( const std::string& l: it->second.lines )
  {
    fputs( l.c_str(), g_out );
    fputc( '\n', g_out );
  }
  g_done.erase( it );
  if( g_yuv )
  {
    for( uint32_t c = 0; c < f->numPlanes; c++ )
    {
      const vvdecPlane& p = f->planes[c];
      for( uint32_t y = 0; y < p.height; y++ )
        fwrite( p.ptr + size_t( y ) * p.stride, p.bytesPerSample, p.width, g_yuv );
    }
  }
}

int main( int argc, char** argv )
{
  const char* in_path = nullptr;
  const char* out_path = nullptr;
  const char* yuv_path = nullptr;
  for( int i = 1; i < argc; i++ )
  {
    if( !strcmp( argv[i], "-o" ) && i + 1 < argc ) out_path = argv[++i];
    else if( !strcmp( argv[i], "-y" ) && i + 1 < argc ) yuv_path = argv[++i];
    else if( !strcmp( argv[i], "--no-hash" ) ) g_check_hash = false;
    else if( argv[i][0] != '-' && !in_path ) in_path = argv[i];
    else { in_path = nullptr; break; }
  }
  if( !in_path )
  {
    fprintf( stderr, "usage: %s input.266 [-o records.txt] [-y decoded.yuv] [--no-hash]\n", argv[0] );
    return 2;
  }
  FILE* fh = fopen( in_path, "rb" );
  if( !fh ) { perror( in_path ); return 1; }
  std::vector<unsigned char> data;
  {
    unsigned char tmp[1 << 16];
    size_t n;
    while( ( n = fread( tmp, 1, sizeof( tmp ), fh ) ) > 0 ) data.insert( data.end(), tmp, tmp + n );
    fclose( fh );
  }
  g_out = out_path ? fopen( out_path, "w" ) : stdout;
  if( !g_out ) { perror( out_path ); return 1; }
  g_yuv = yuv_path ? fopen( yuv_path, "wb" ) : nullptr;
  if( yuv_path && !g_yuv ) { perror( yuv_path ); return 1; }

  vvdecParams params;
  vvdec_params_default( &params );
  params.threads           = 0;   // decode in the calling thread only
  params.parseDelay        = 0;
  params.logLevel          = VVDEC_ERROR;
  params.verifyPictureHash = g_check_hash;
  vvdecDecoder* dec = vvdec_decoder_open( &params );
  if( !dec ) { fprintf( stderr, "ERROR: cannot open decoder\n" ); return 1; }

  codecfire_cu_hook       = on_cu;
  codecfire_residual_hook = on_residual;
  codecfire_picture_hook  = on_picture;

  fprintf( g_out, "H %d vvc_dump %s\n", kFormatVersion, vvdec_get_version() );
  fprintf( g_out, "S F out_idx dec_idx poc slice_type_mask n_slices slice_nal_bytes nalu_bits coded_width coded_height "
                  "crop_left crop_right crop_top crop_bottom bit_depth chroma_format ctu_size slice_qp "
                  "n_cu n_pu n_tu hash_status out_width out_height\n" );
  fprintf( g_out, "S C x y w h pred_mode skip merge merge_type affine geo ciip mmvd inter_dir qp qt_depth "
                  "depth intra_dir mip isp sbt lfnst root_cbf tree_type ch_type bits\n" );
  fprintf( g_out, "S P x y w h ref_idx0 ref_idx1 ref_poc0 ref_poc1 mv0_x mv0_y mv1_x mv1_y merge affine subblock\n" );
  fprintf( g_out, "S T c_idx x y w h n_coeff sum_abs_level transform_skip bits\n" );

  vvdecAccessUnit* au = vvdec_accessUnit_alloc();
  vvdec_accessUnit_alloc_payload( au, int( data.size() ) + 16 );

  // split the Annex-B stream into NAL units (each passed with its start code)
  std::vector<size_t> starts;
  for( size_t i = 0; i + 3 <= data.size(); i++ )
  {
    if( data[i] == 0 && data[i + 1] == 0 && data[i + 2] == 1 )
    {
      starts.push_back( i >= 1 && data[i - 1] == 0 ? i - 1 : i );
      i += 2;
    }
  }
  int rc = 0;
  vvdecFrame* frame = nullptr;
  for( size_t k = 0; k < starts.size() && rc == 0; k++ )
  {
    const size_t s = starts[k];
    const size_t e = k + 1 < starts.size() ? starts[k + 1] : data.size();
    memcpy( au->payload, data.data() + s, e - s );
    {
      // NAL unit size without start code and trailing zero bytes; VCL types are 0..11
      size_t b = s;
      while( data[b] == 0 ) b++;
      b++;   // the 0x01 of the start code
      size_t t = e;
      while( k + 1 < starts.size() && t > b && data[t - 1] == 0 ) t--;
      if( t > b + 1 && ( ( data[b + 1] >> 3 ) & 0x1f ) <= 11 ) g_vcl_bytes.push_back( t - b );
    }
    au->payloadUsedSize = int( e - s );
    au->ctsValid = false;
    au->dtsValid = false;
    int ret = vvdec_decode( dec, au, &frame );
    if( ret != VVDEC_OK && ret != VVDEC_TRY_AGAIN )
    {
      fprintf( stderr, "ERROR: %s (%s)\n", vvdec_get_error_msg( ret ), vvdec_get_last_error( dec ) );
      rc = 1;
      break;
    }
    if( frame )
    {
      write_frame( frame );
      vvdec_frame_unref( dec, frame );
      frame = nullptr;
    }
  }
  while( rc == 0 )
  {
    int ret = vvdec_flush( dec, &frame );
    if( frame )
    {
      write_frame( frame );
      vvdec_frame_unref( dec, frame );
      frame = nullptr;
    }
    if( ret == VVDEC_EOF ) break;
    if( ret != VVDEC_OK && ret != VVDEC_TRY_AGAIN )
    {
      fprintf( stderr, "ERROR: %s (%s)\n", vvdec_get_error_msg( ret ), vvdec_get_last_error( dec ) );
      rc = 1;
    }
  }
  vvdec_accessUnit_free( au );
  vvdec_decoder_close( dec );
  if( g_out != stdout ) fclose( g_out );
  if( g_yuv ) fclose( g_yuv );
  fprintf( stderr, "vvc_dump: %d pictures decoded, %d output\n", g_dec_idx, g_out_idx );
  if( rc == 0 && !g_done.empty() )
  {
    fprintf( stderr, "ERROR: %zu decoded pictures were never output\n", g_done.size() );
    rc = 6;
  }
  if( g_hash_mismatch ) rc = 4;
  return rc;
}
