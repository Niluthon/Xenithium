// Xenithium · the prompt's up GEMM + gate mix with one thread per (32 rows, 16 hidden columns), all four streams' tiles
// (internal; 256 GRF). hc_fused.cpp's up_mix_rows gives each stream's tile its own thread: every thread reads the silu A
// rows again for 16 columns of output, and the gates meet in shared local memory behind a barrier. Here A is read once for
// the four streams' 64 columns, and the mix runs on the registers. The GEMM's operations and their order are up_mix_rows's
// (the same bits); the sigmoid is a shorter form (below).
#pragma once

#include <sycl/ext/intel/esimd.hpp>

#include "xenithium/kernels/residual/hc.hpp"

namespace xenithium::kernels::hc_wide {

namespace esimd = sycl::ext::intel::esimd;
namespace xesimd = sycl::ext::intel::experimental::esimd;
namespace xmx = esimd::xmx;
using bf16 = hc_bf16;

// 1 / (1 + exp(-x)). hc_fused.cpp's sigmoid_sycl_bits reproduces sycl::exp's bits and was a third of this kernel's time;
// this form differs from it in about 1 of 100,000 of the mix's bf16 outputs, by the last bit.
template <int N>
inline esimd::simd<float, N> sigmoid_short(esimd::simd<float, N> x) SYCL_ESIMD_FUNCTION {
  return esimd::inv(esimd::simd<float, N>(esimd::exp(esimd::simd<float, N>(-x)) + 1.f));
}

template <int ROWS>
class HcUpWide;

// int8 up weights, lowrank a multiple of the 128-k group (no tail calls)
template <int ROWS>
sycl::event up_mix_wide(sycl::queue &q, const HcShape &s, int m, const DenseWeights &up, const bf16 *sv, const bf16 *xn, bf16 *out) {
  constexpr int kW = 16, kK = 16, kCalls = 8, kCall = 256, kSt = 4, kAcc = ROWS * kW;
  const int H = s.hidden, R = s.lowrank, ctiles = H / kW, tiles = up.n / kW, groups = R / (kK * kCalls);
  const int8_t *wp = static_cast<const int8_t *>(up.w);
  const float *scale = up.scale;
  return q.parallel_for<HcUpWide<ROWS>>(
      sycl::range<2>(static_cast<size_t>((m + ROWS - 1) / ROWS), static_cast<size_t>(ctiles)), [=](sycl::id<2> id) SYCL_ESIMD_KERNEL {
        const int m0 = static_cast<int>(id[0]) * ROWS, ct = static_cast<int>(id[1]);
        const unsigned sw = static_cast<unsigned>(R * 2 - 1), sh = static_cast<unsigned>(m - 1);
        const uint16_t *a16 = reinterpret_cast<const uint16_t *>(sv);
        esimd::simd<float, kAcc> acc[kSt];
#pragma unroll
        for (int ss = 0; ss < kSt; ++ss) acc[ss] = 0.f;
        for (int c = 0; c < groups * kCalls; ++c) {
          const int g = c / kCalls, j = c % kCalls;
          esimd::simd<uint16_t, ROWS * kK> au;
#pragma unroll
          for (int r = 0; r < ROWS; r += 32) au.template select<32 * kK, 1>(r * kK) = esimd::load_2d<uint16_t, kK, 32>(a16, sw, sh, sw, c * kK, m0 + r);
          esimd::simd<int8_t, kCall> b8[kSt];
#pragma unroll
          for (int ss = 0; ss < kSt; ++ss)
            b8[ss] = esimd::block_load<int8_t, kCall>(wp + ((static_cast<size_t>(g) * tiles + ss * ctiles + ct) * kCalls + j) * kCall);
#pragma unroll
          for (int ss = 0; ss < kSt; ++ss) {
            esimd::simd<float, kCall> f = b8[ss];
            esimd::simd<uint16_t, kCall> hi = f.template bit_cast_view<uint16_t>().template select<kCall, 2>(1);
#pragma unroll
            for (int r = 0; r < ROWS / 8; ++r) {
              auto cv = acc[ss].template select<128, 1>(r * 8 * kW);
              const esimd::simd<float, 128> cc = cv;
              cv = xmx::dpas<8, 8, float, float, bf16, bf16>(cc, hi.template bit_cast_view<bf16>().read(),
                                                             au.template select<128, 1>(r * 128).template bit_cast_view<bf16>().read());
            }
          }
        }
        const uint16_t *x16 = reinterpret_cast<const uint16_t *>(xn);
        const unsigned xw = static_cast<unsigned>(H * kSt * 2 - 1);
        esimd::simd<float, kAcc> mix(0.f);
#pragma unroll
        for (int ss = 0; ss < kSt; ++ss) {
          esimd::simd<uint16_t, kAcc> xu;
#pragma unroll
          for (int r = 0; r < ROWS; r += 32) xu.template select<32 * kW, 1>(r * kW) = esimd::load_2d<uint16_t, kW, 32>(x16, xw, sh, xw, ss * H + ct * kW, m0 + r);
          const esimd::simd<float, kW> sc = esimd::block_load<float, kW>(scale + (ss * ctiles + ct) * kW);
#pragma unroll
          for (int r = 0; r < ROWS; ++r) {
            const esimd::simd<float, kW> v = acc[ss].template select<kW, 1>(r * kW) * sc;
            const esimd::simd<float, kW> sg = sigmoid_short<kW>(esimd::simd<float, kW>(esimd::simd<bf16, kW>(v)));
            const esimd::simd<bf16, kW> xb = xu.template select<kW, 1>(r * kW).template bit_cast_view<bf16>();
            mix.template select<kW, 1>(r * kW) = xesimd::fma(sg, esimd::simd<float, kW>(xb), esimd::simd<float, kW>(mix.template select<kW, 1>(r * kW)));
          }
        }
        esimd::simd<bf16, kAcc> ob = mix / static_cast<float>(kSt);
#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
          if (m0 + r >= m) break;
          esimd::block_store<bf16, kW>(out + static_cast<size_t>(m0 + r) * H + ct * kW, esimd::simd<bf16, kW>(ob.template select<kW, 1>(r * kW)));
        }
      });
}

}  // namespace xenithium::kernels::hc_wide
