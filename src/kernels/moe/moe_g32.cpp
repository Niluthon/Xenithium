// See xenithium/kernels/moe/moe_g32.hpp.
#include "xenithium/kernels/moe/moe_g32.hpp"

#include <limits>
#include <stdexcept>

#include <sycl/ext/intel/esimd.hpp>

#include "xenithium/kernels/tile/w4_tile.hpp"

namespace xenithium::kernels {
namespace {

namespace esimd = sycl::ext::intel::esimd;
namespace xmx = esimd::xmx;
using bf16 = mg_bf16;
constexpr int kExperts = kMoeG32Experts, kTopk = kMoeG32Topk, kSegRows = kMoeG32SegRows;

class MoeG32RouteK;
class MoeG32GatherK;
template <int M, int NB>
class MoeG32GateUpK;
template <int M, int NB>
class MoeG32DownK;

}  // namespace

sycl::event moe_g32_route(sycl::queue &q, int rows, const float *logits, const bf16 *expert_scale, int32_t *ids, float *weights) {
  if (rows < 1) throw std::invalid_argument("moe_g32_route: rows");
  return q.parallel_for<MoeG32RouteK>(sycl::nd_range<1>(static_cast<size_t>(rows), 1), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
    const size_t r = it.get_global_id(0);
    esimd::simd<float, kExperts> l;
#pragma unroll
    for (int p = 0; p < 2; ++p) l.template select<64, 1>(p * 64) = esimd::block_load<float, 64>(logits + r * kExperts + p * 64);
    const esimd::simd<float, kExperts> scale = esimd::simd<float, kExperts>(esimd::block_load<bf16, kExperts>(expert_scale));
    const float top = esimd::hmax<float>(l);
    const esimd::simd<float, kExperts> e = esimd::exp(esimd::simd<float, kExperts>(l - top));
    // the best left, the lowest id of equals, eight times
    esimd::simd<float, kTopk> p, w;
    esimd::simd<int32_t, kTopk> best;
    float sum = 0.f;
    for (int j = 0; j < kTopk; ++j) {
      const float m = esimd::hmax<float>(l);
      int id = kExperts;
#pragma unroll
      for (int b = 3; b >= 0; --b) {
        const uint32_t hit = esimd::pack_mask(esimd::simd_mask<32>(l.template select<32, 1>(b * 32) == m));
        if (hit) id = b * 32 + static_cast<int>(esimd::fbl(hit));
      }
      if (id >= kExperts) id = j;  // no value equals the maximum: NaN logits
      l.template select<1, 1>(id) = -std::numeric_limits<float>::infinity();
      best.template select<1, 1>(j) = id;
      const float x = e[id];
      p.template select<1, 1>(j) = x;
      w.template select<1, 1>(j) = static_cast<float>(scale[id]);
      sum += x;
    }
    esimd::block_store<int32_t, kTopk>(ids + r * kTopk, best);
    esimd::block_store<float, kTopk>(weights + r * kTopk, p / sum * w);
  });
}

namespace {

// acc [NB][M][16] += a . w of one 16-column tile over k = 32 groups' columns: the codes at w (blocks [k / 128][tiles]), the
// scales at sc [groups][n]. a [block][k / 16][M][16], block stride a_block.
template <int M, int NB>
inline void tile_dot(esimd::simd<float, NB * M * 16> &acc, const uint8_t *w, const sycl::half *sc, int n, int tile, int groups, const bf16 *a, size_t a_block,
                     int blocks) SYCL_ESIMD_FUNCTION {
  const int tiles = n / 16;
  for (int g = 0; g < groups; g += 4) {
    const esimd::simd<uint8_t, kW4BlockBytes> raw = w4::load_block(w + (static_cast<size_t>(g / 4) * tiles + tile) * kW4BlockBytes);
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      if (g + s >= groups) break;
      const esimd::simd<float, 16> scale = esimd::block_load<sycl::half, 16>(sc + static_cast<size_t>(g + s) * n + tile * 16);
      esimd::simd<float, NB * M * 16> sum(0.f);
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const esimd::simd<bf16, 2 * w4::kCallBytes> b = w4::call_codes(raw, 2 * s + j);
        const size_t at = static_cast<size_t>((g + s) * 2 + j) * M * 16;
#pragma unroll
        for (int bl = 0; bl < NB; ++bl) {
          if (bl >= blocks) break;
          const esimd::simd<bf16, M * 16> x = esimd::block_load<bf16, M * 16>(a + static_cast<size_t>(bl) * a_block + at);
          esimd::simd<float, M * 16> o = sum.template select<M * 16, 1>(bl * M * 16);
          o = xmx::dpas<8, M, float, float, bf16, bf16>(o, b, x);
          sum.template select<M * 16, 1>(bl * M * 16) = o;
        }
      }
#pragma unroll
      for (int r = 0; r < NB * M; ++r) acc.template select<16, 1>(r * 16) += sum.template select<16, 1>(r * 16) * scale;
    }
  }
}

// segs segments of NB blocks of M rows. expert [segs]; item null: segment s is (row, k) = s, one row (M = NB = 1).
// x [segs][NB][hidden / 16][M][16], h the same over inter.
template <int M, int NB>
sycl::event experts_t(sycl::queue &q, const MoeG32Shape &shape, int segs, const uint8_t *blobs, const int32_t *expert, const int32_t *item, const float *weights,
                      const bf16 *x, const float *tab, bf16 *h, bf16 *y) {
  const MoeG32Shape S = shape;
  const int I = S.inter, H = S.hidden, htiles = I / 16, otiles = H / 16;
  const size_t segn = static_cast<size_t>(segs);
  q.parallel_for<MoeG32GateUpK<M, NB>>(sycl::nd_range<1>(segn * htiles, 1), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
    const int id = static_cast<int>(it.get_global_id(0)), seg = id / htiles, t = id % htiles;
    int blocks = 1;
    if constexpr (NB > 1) {
      for (int b = 1; b < NB; ++b)
        if (item[static_cast<size_t>(seg) * NB * M + b * M] >= 0) blocks = b + 1;
    }
    const uint8_t *e = blobs + static_cast<size_t>(expert[seg]) * S.bytes;
    const auto *sc = reinterpret_cast<const sycl::half *>(e + S.gu_s);
    // one row a segment: x is the step's rows, eight segments (k) to each
    const bf16 *a = item ? x + static_cast<size_t>(seg) * NB * M * H : x + static_cast<size_t>(seg / kTopk) * H;
    const size_t ab = static_cast<size_t>(M) * H;
    esimd::simd<float, NB * M * 16> acc(0.f);
    tile_dot<M, NB>(acc, e, sc, 2 * I, t, H / 32, a, ab, blocks);
    const esimd::simd<bf16, NB * M * 16> gate = acc;
    acc = 0.f;
    tile_dot<M, NB>(acc, e, sc, 2 * I, htiles + t, H / 32, a, ab, blocks);
    const esimd::simd<bf16, NB * M * 16> up = acc;
    for (int b = 0; b < blocks; ++b) {
      esimd::simd<bf16, NB * M * 16> gc = gate, uc = up;
      esimd::simd<bf16, M * 16> g = gc.template select<M * 16, 1>(b * M * 16), o;
      const esimd::simd<bf16, M * 16> ub = uc.template select<M * 16, 1>(b * M * 16);
      esimd::simd<float, M * 16> u = ub;
      esimd::simd<uint16_t, M * 16> bits = g.template bit_cast_view<uint16_t>().read();
#pragma unroll
      for (int r = 0; r < M; ++r) {
        const esimd::simd<uint32_t, 16> off = esimd::simd<uint32_t, 16>(bits.template select<16, 1>(r * 16)) * 4u;
        const esimd::simd<float, 16> f = esimd::gather<float, 16>(tab, off);
        o.template select<16, 1>(r * 16) = f * u.template select<16, 1>(r * 16);
      }
      esimd::block_store<bf16, M * 16>(h + (static_cast<size_t>(seg) * NB + b) * M * I + static_cast<size_t>(t) * M * 16, o);
    }
  });
  return q.parallel_for<MoeG32DownK<M, NB>>(sycl::nd_range<1>(segn * otiles, 1), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
    const int id = static_cast<int>(it.get_global_id(0)), seg = id / otiles, t = id % otiles;
    int blocks = 1;
    if constexpr (NB > 1) {
      for (int b = 1; b < NB; ++b)
        if (item[static_cast<size_t>(seg) * NB * M + b * M] >= 0) blocks = b + 1;
    }
    const uint8_t *e = blobs + static_cast<size_t>(expert[seg]) * S.bytes;
    esimd::simd<float, NB * M * 16> acc(0.f);
    tile_dot<M, NB>(acc, e + S.dn_w, reinterpret_cast<const sycl::half *>(e + S.dn_s), H, t, I / 32, h + static_cast<size_t>(seg) * NB * M * I,
                    static_cast<size_t>(M) * I, blocks);
    for (int r = 0; r < blocks * M; ++r) {
      const int at = item ? item[static_cast<size_t>(seg) * NB * M + r] : seg;
      if (at < 0) break;
      const esimd::simd<bf16, 16> o = acc.template select<16, 1>(r * 16) * weights[at];
      esimd::block_store<bf16, 16>(y + static_cast<size_t>(at) * H + t * 16, o);
    }
  });
}

}  // namespace

sycl::event moe_g32_experts(sycl::queue &q, const MoeG32Shape &s, int rows, const uint8_t *blobs, const int32_t *ids, const float *weights, const bf16 *x,
                    const float *tab, bf16 *h, bf16 *y) {
  if (rows < 1) throw std::invalid_argument("moe_g32_experts: rows");
  return experts_t<1, 1>(q, s, rows * kTopk, blobs, ids, nullptr, weights, x, tab, h, y);
}

sycl::event moe_g32_segments(sycl::queue &q, const MoeG32Shape &s, int n, const int32_t *expert, const int32_t *item, const uint8_t *blobs, const float *weights,
                            const bf16 *x, const float *tab, bf16 *xs, bf16 *h, bf16 *y) {
  if (n < 1) throw std::invalid_argument("moe_g32_segments: segments");
  constexpr int M = 8, NB = kSegRows / M;
  const int H = s.hidden;
  // x's rows into the segments' DPAS blocks
  q.parallel_for<MoeG32GatherK>(sycl::nd_range<1>(static_cast<size_t>(n) * kSegRows, 1), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
    const size_t i = it.get_global_id(0);
    const int at = item[i];
    if (at < 0) return;
    const bf16 *src = x + static_cast<size_t>(at / kTopk) * H;
    bf16 *dst = xs + (i / M) * M * H + (i % M) * 16;
    for (int c = 0; c < H; c += 128) {
      esimd::simd<bf16, 128> v = esimd::block_load<bf16, 128>(src + c);
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const esimd::simd<bf16, 16> p = v.template select<16, 1>(j * 16);
        esimd::block_store<bf16, 16>(dst + static_cast<size_t>(c + j * 16) * M, p);
      }
    }
  });
  return experts_t<M, NB>(q, s, n, blobs, expert, item, weights, xs, tab, h, y);
}

}  // namespace xenithium::kernels
