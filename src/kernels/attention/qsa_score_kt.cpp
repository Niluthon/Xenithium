// Xenithium · the QSA indexer score of a prompt batch, keys as the B operand (qsa_score_kt.hpp).
//
// score / score_quad (qsa.cpp) put 8 blocks' keys in the A operand (moved into DPAS rows per k step) and the queries in
// B (from SLM per 4-row group). Here an item takes 8 rows: their 32 query vectors (row x 4 heads) as four A tiles of 8,
// loaded once by 2D block loads and kept in registers (128 GRF: the 256-GRF library), and walks 16-block pages: a page's
// keys [16 blocks][128] are 4 KB in one piece, and a transposed dword 2D load of [16 blocks][8 dwords] is exactly one B
// operand per k step. The sums over the four heads run 16 blocks wide, one 64-byte store per row and page. A work-group
// = 16 such items on the same pages (their key loads meet in L1). Every product, its order and the head sum are
// score's: the same bits (0 of 153M scores differ). On a B65 a launch takes 1 / 4.8 of score_quad's time at 65K tokens, 1 / 2.6 at 147K.
#include "attention/qsa_score_kt.hpp"

#include <stdexcept>

#include <sycl/ext/intel/esimd.hpp>

#include "xenithium/kernels/rows.hpp"

namespace xenithium::kernels {
namespace {

namespace esimd = sycl::ext::intel::esimd;
namespace xmx = esimd::xmx;
using bf16 = qsa_bf16;

constexpr int kID = kQsaIdxDim, kH = kQsaIdxHeads, kPB = kQsaPageBlocks;
constexpr int kRows = 8;   // rows per item: 32 query vectors = 4 A tiles of 8
constexpr int kTpi = 8;    // pages per item
constexpr int kWgr = 16;   // items per work-group (along the rows, on the same pages)
static_assert(kID == 128 && kH == 4 && kPB == 16, "a page of 16 blocks' 128-dim keys; four 8-vector A tiles of 2 rows");

class QsaScoreKtK;

}  // namespace

sycl::event qsa_score_kt(sycl::queue &q, int rows, const QsaCache &c, const int32_t *rec, int rstride, const qsa_bf16 *iq, uint32_t *score,
                         int stride, int blk_bound, uint32_t *pmax) {
  if (rows < 1 || blk_bound < 1 || stride < (blk_bound + kPB - 1) / kPB * kPB || !c.kc || !c.pages || !rec || !iq || !score)
    throw std::invalid_argument("qsa_score_kt: rows, bound, the stride (whole pages) and the buffers");
  const bf16 *kc = c.kc;
  const int32_t *pages0 = c.pages;
  const int slot_pages = c.slot_pages;
  const int groups = (rows + kRows - 1) / kRows, tiles = (blk_bound + kPB - 1) / kPB, items = (tiles + kTpi - 1) / kTpi;
  const size_t g0 = static_cast<size_t>((groups + kWgr - 1) / kWgr) * kWgr;
  const int pst = qsa_score_kt_pstride(stride);
  return q.parallel_for<QsaScoreKtK>(sycl::nd_range<2>({g0, static_cast<size_t>(items)}, {kWgr, 1}), [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
    const int gi = static_cast<int>(it.get_global_id(0)), ii = static_cast<int>(it.get_global_id(1));
    const int r0 = gi * kRows;
    if (r0 >= rows) return;
    const int nr = rows - r0 < kRows ? rows - r0 : kRows;
    const SegRow srw = seg_row(rec, rstride, 0, r0);
    int nmax = (srw.pos + nr) / kQsaCompress;  // == score's per 4-row group, for the item's last group
    nmax = nmax < blk_bound ? nmax : blk_bound;
    const int t0 = ii * kTpi;
    if (t0 * kPB >= nmax) return;
    const int32_t *pages = pages0 + static_cast<size_t>(srw.slot) * slot_pages;
    // A tiles: vectors 8 t .. 8 t + 7 (rows 2 t, 2 t + 1 x 4 heads), k step j: [8][16] bf16 (vectors past the rows read 0)
    esimd::simd<bf16, 4 * 8 * 128> A;
    const bf16 *qb = iq + static_cast<size_t>(r0) * kH * kID;
    const unsigned last_vec = static_cast<unsigned>(nr * kH - 1);
#pragma unroll
    for (int t = 0; t < 4; ++t)
#pragma unroll
      for (int j = 0; j < 8; ++j)
        A.template select<128, 1>((t * 8 + j) * 128) = esimd::load_2d<bf16, 16, 8>(qb, kID * 2 - 1, last_vec, kID * 2 - 1, j * 16, t * 8);
    const float inv = 1.f / sycl::sqrt(static_cast<float>(kID));
    esimd::simd<uint32_t, kRows * kTpi> pm(0u);  // [row][page] the item's page maxima
    for (int tt = 0; tt < kTpi; ++tt) {
      const int bg = (t0 + tt) * kPB;
      if (bg >= nmax) break;
      const uint32_t *kp = reinterpret_cast<const uint32_t *>(kc + static_cast<size_t>(pages[bg / kPB]) * kPB * kID);
      esimd::simd<float, 128> acc[4];
#pragma unroll
      for (int t = 0; t < 4; ++t) acc[t] = 0.f;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        esimd::simd<uint32_t, 128> bd = esimd::load_2d<uint32_t, 8, 16, 1, true>(kp, kID * 2 - 1, kPB - 1, kID * 2 - 1, j * 8, 0);
        const esimd::simd<bf16, 256> b = bd.template bit_cast_view<bf16>();
#pragma unroll
        for (int t = 0; t < 4; ++t)
          acc[t] = xmx::dpas<8, 8, float, float, bf16, bf16>(acc[t], b, esimd::simd<bf16, 128>(A.template select<128, 1>((t * 8 + j) * 128)));
      }
      // row x's keys of the page (the head sum in score's order), stored when the row is the call's
      auto keys_of = [&](int x) SYCL_ESIMD_FUNCTION {
        esimd::simd<float, 16> sv(0.f);
#pragma unroll
        for (int hh = 0; hh < kH; ++hh) {
          esimd::simd<float, 16> v = acc[x / 2].template select<16, 1>(((x % 2) * kH + hh) * 16);
          v.merge(esimd::simd<float, 16>(0.f), v < 0.f);
          sv += v;
        }
        sv *= inv;
        esimd::simd<uint32_t, 16> key = sv.template bit_cast_view<uint32_t>();
        return key & 0x7FFFFFFFu;
      };
      if (nr == kRows) {  // (every item but a call's last: no per-row test in the unrolled stores)
#pragma unroll
        for (int x = 0; x < kRows; ++x) {
          const esimd::simd<uint32_t, 16> key = keys_of(x);
          esimd::block_store<uint32_t, 16>(score + static_cast<size_t>(r0 + x) * stride + bg, key);
          pm[x * kTpi + tt] = esimd::hmax<uint32_t>(key);  // (always: no branch in the unrolled stores)
        }
      } else {
#pragma unroll
        for (int x = 0; x < kRows; ++x) {
          const esimd::simd<uint32_t, 16> key = keys_of(x);
          if (x < nr) esimd::block_store<uint32_t, 16>(score + static_cast<size_t>(r0 + x) * stride + bg, key);
          pm[x * kTpi + tt] = esimd::hmax<uint32_t>(key);  // (always: no branch in the unrolled stores)
        }
      }
    }
    if (pmax) {
#pragma unroll
      for (int x = 0; x < kRows; ++x)
        if (x < nr) esimd::block_store<uint32_t, kTpi>(pmax + static_cast<size_t>(r0 + x) * pst + t0, pm.template select<kTpi, 1>(x * kTpi));
    }
  });
}

}  // namespace xenithium::kernels
