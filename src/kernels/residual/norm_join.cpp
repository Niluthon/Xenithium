// See xenithium/kernels/residual/norm_join.hpp.
#include "xenithium/kernels/residual/norm_join.hpp"

#include <cmath>
#include <functional>
#include <stdexcept>

#include <sycl/ext/intel/esimd.hpp>

namespace xenithium::kernels {
namespace {

namespace esimd = sycl::ext::intel::esimd;
using bf16 = nj_bf16;
constexpr int kV = 64;  // values per step of the norm loops

class NormGainK;
template <class T>
class NormJoinAttnK;
template <bool MOE, class T>
class NormJoinFfnK;
class TopkSumK;

inline esimd::simd<float, kV> load_b(const bf16 *p) SYCL_ESIMD_FUNCTION { return esimd::block_load<bf16, kV>(p); }
inline void store_b(bf16 *p, esimd::simd<float, kV> v) SYCL_ESIMD_FUNCTION { esimd::block_store<bf16, kV>(p, esimd::simd<bf16, kV>(v)); }
inline esimd::simd<float, kV> round_b(esimd::simd<float, kV> v) SYCL_ESIMD_FUNCTION { return esimd::simd<bf16, kV>(v); }
// a block's output behind the GEMM (fp32, rounded here) or behind the two cards' sum (bf16 already)
inline esimd::simd<float, kV> load_in(const float *p) SYCL_ESIMD_FUNCTION { return round_b(esimd::block_load<float, kV>(p)); }
inline esimd::simd<float, kV> load_in(const bf16 *p) SYCL_ESIMD_FUNCTION { return load_b(p); }

// A row is one work-group: an item holds kSpan of its columns in registers through every norm of the launch, and the items
// add their sums of squares through SLM (in item order: a row's bits do not depend on the call).
constexpr int kSpan = 256, kParts = kSpan / kV, kItemsMax = 32;
sycl::nd_range<1> row_range(int rows, int cols) {
  if (rows < 1 || cols < kSpan || cols % kV || (cols + kSpan - 1) / kSpan > kItemsMax) throw std::invalid_argument("norm_join: rows >= 1, columns a multiple of 64 from 256 to 8192");
  const size_t n = static_cast<size_t>((cols + kSpan - 1) / kSpan);
  return {static_cast<size_t>(rows) * n, n};
}
// 1 / sqrt(mean of the row's squares + eps) from each item's 64 partial sums; at most two sums of one item per call.
template <int N>
inline esimd::simd<float, N> inv_rms(esimd::simd<float, N * kV> ss, int item, int items, int cols, float eps) SYCL_ESIMD_FUNCTION {
  esimd::simd<float, N> mine, all(0.f);
#pragma unroll
  for (int n = 0; n < N; ++n) mine.template select<1, 1>(n) = esimd::reduce<float>(esimd::simd<float, kV>(ss.template select<kV, 1>(n * kV)), std::plus<>());
  esimd::slm_block_store<float, N>(static_cast<uint32_t>(item * N * 4), mine);
  esimd::barrier();
  for (int i = 0; i < items; ++i) all += esimd::slm_block_load<float, N>(static_cast<uint32_t>(i * N * 4));
  esimd::barrier();  // the next sum reuses the slots
  // IEEE division and square root: the plain operators may be approximate on the card
  const esimd::simd<float, N> mean = esimd::div_ieee<float, N>(all, esimd::simd<float, N>(static_cast<float>(cols)));
  return esimd::div_ieee<float, N>(esimd::simd<float, N>(1.f), esimd::sqrt_ieee<float, N>(esimd::simd<float, N>(mean + eps)));
}

}  // namespace

sycl::event norm_gain(sycl::queue &q, int rows, int cols, float eps, const bf16 *x, const bf16 *w, bf16 *out) {
  return q.parallel_for<NormGainK>(row_range(rows, cols), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
    esimd::slm_init<kItemsMax * 8>();
    const int item = static_cast<int>(it.get_local_id(0)), items = static_cast<int>(it.get_local_range(0)), c0 = item * kSpan;
    const int parts = (cols - c0 < kSpan ? cols - c0 : kSpan) / kV;
    const size_t at = it.get_group(0) * static_cast<size_t>(cols) + static_cast<size_t>(c0);
    esimd::simd<float, kV> ss(0.f);
    esimd::simd<float, kSpan> v;
#pragma unroll
    for (int p = 0; p < kParts; ++p) {
      if (p >= parts) break;
      const esimd::simd<float, kV> a = load_b(x + at + p * kV);
      v.template select<kV, 1>(p * kV) = a;
      ss += a * a;
    }
    const float rs = inv_rms<1>(ss, item, items, cols, eps)[0];
#pragma unroll
    for (int p = 0; p < kParts; ++p) {
      if (p >= parts) break;
      esimd::simd<float, kV> a = v.template select<kV, 1>(p * kV) * rs;
      if (w) a *= load_b(w + c0 + p * kV);
      store_b(out + at + p * kV, a);
    }
  });
}

namespace {
template <class T>
sycl::event norm_join_attn_t(sycl::queue &q, int rows, int cols, float eps, const T *o, const NormJoinAttn &w, bf16 *r, bf16 *x_mlp, bf16 *x_moe, bf16 *x_router) {
  const NormJoinAttn W = w;
  const float root = 1.f / std::sqrt(static_cast<float>(cols));
  return q.parallel_for<NormJoinAttnK<T>>(row_range(rows, cols), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
    esimd::slm_init<kItemsMax * 8>();
    const int item = static_cast<int>(it.get_local_id(0)), items = static_cast<int>(it.get_local_range(0)), c0 = item * kSpan;
    const int parts = (cols - c0 < kSpan ? cols - c0 : kSpan) / kV;
    const size_t at = it.get_group(0) * static_cast<size_t>(cols) + static_cast<size_t>(c0);
    esimd::simd<float, kV> ss(0.f);
    esimd::simd<float, kSpan> v;
#pragma unroll
    for (int p = 0; p < kParts; ++p) {
      if (p >= parts) break;
      const esimd::simd<float, kV> a = load_in(o + at + p * kV);
      v.template select<kV, 1>(p * kV) = a;
      ss += a * a;
    }
    const float ro = inv_rms<1>(ss, item, items, cols, eps)[0];
    ss = 0.f;
#pragma unroll
    for (int p = 0; p < kParts; ++p) {
      if (p >= parts) break;
      const esimd::simd<float, kV> a = round_b(v.template select<kV, 1>(p * kV) * ro * load_b(W.post_attn + c0 + p * kV));
      const esimd::simd<float, kV> n = round_b(load_b(r + at + p * kV) + a);
      store_b(r + at + p * kV, n);
      v.template select<kV, 1>(p * kV) = n;
      ss += n * n;
    }
    const float rs = inv_rms<1>(ss, item, items, cols, eps)[0];
#pragma unroll
    for (int p = 0; p < kParts; ++p) {
      if (p >= parts) break;
      const int i = p * kV;
      const esimd::simd<float, kV> n = v.template select<kV, 1>(i) * rs;
      store_b(x_mlp + at + i, n * load_b(W.pre_mlp + c0 + i));
      if (W.pre_moe) {
        store_b(x_moe + at + i, n * load_b(W.pre_moe + c0 + i));
        store_b(x_router + at + i, n * load_b(W.router + c0 + i) * root);
      }
    }
  });
}
}  // namespace

sycl::event norm_join_attn(sycl::queue &q, int rows, int cols, float eps, const float *o, const NormJoinAttn &w, bf16 *r, bf16 *x_mlp, bf16 *x_moe, bf16 *x_router) {
  return norm_join_attn_t(q, rows, cols, eps, o, w, r, x_mlp, x_moe, x_router);
}
sycl::event norm_join_attn(sycl::queue &q, int rows, int cols, float eps, const bf16 *o, const NormJoinAttn &w, bf16 *r, bf16 *x_mlp, bf16 *x_moe, bf16 *x_router) {
  return norm_join_attn_t(q, rows, cols, eps, o, w, r, x_mlp, x_moe, x_router);
}

namespace {
template <bool MOE, class T>
sycl::event norm_join_ffn_t(sycl::queue &q, int rows, int cols, float eps, const T *mlp, const bf16 *moe, int topk, const NormJoinFfn &w, bf16 *r, bf16 *x_next) {
  const NormJoinFfn W = w;
  return q.parallel_for<NormJoinFfnK<MOE, T>>(row_range(rows, cols), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
    esimd::slm_init<kItemsMax * 8>();
    const int item = static_cast<int>(it.get_local_id(0)), items = static_cast<int>(it.get_local_range(0)), c0 = item * kSpan;
    const int parts = (cols - c0 < kSpan ? cols - c0 : kSpan) / kV;
    const size_t row = it.get_group(0) * static_cast<size_t>(cols), at = row + static_cast<size_t>(c0);
    esimd::simd<float, kSpan> h;
    esimd::simd<float, kV> sh(0.f);
#pragma unroll
    for (int p = 0; p < kParts; ++p) {
      if (p >= parts) break;
      const esimd::simd<float, kV> a = load_in(mlp + at + p * kV);
      h.template select<kV, 1>(p * kV) = a;
      sh += a * a;
    }
    if constexpr (MOE) {
      // the routed outputs' sum in slot order, then its rounding; both norms; their sum
      const bf16 *e = moe + row * static_cast<size_t>(topk) + c0;
      esimd::simd<float, kSpan> t;
      esimd::simd<float, 2 * kV> s(0.f);
      s.template select<kV, 1>(0) = sh;
#pragma unroll
      for (int p = 0; p < kParts; ++p) {
        if (p >= parts) break;
        esimd::simd<float, kV> a(0.f);
        for (int j = 0; j < topk; ++j) a += load_b(e + static_cast<size_t>(j) * cols + p * kV);
        a = round_b(a);
        t.template select<kV, 1>(p * kV) = a;
        s.template select<kV, 1>(kV) += a * a;
      }
      const esimd::simd<float, 2> rn = inv_rms<2>(s, item, items, cols, eps);
      const float r1 = rn[0], r2 = rn[1];
      sh = 0.f;
#pragma unroll
      for (int p = 0; p < kParts; ++p) {
        if (p >= parts) break;
        const esimd::simd<float, kV> a = round_b(h.template select<kV, 1>(p * kV) * r1 * load_b(W.post_1 + c0 + p * kV));
        const esimd::simd<float, kV> b = round_b(t.template select<kV, 1>(p * kV) * r2 * load_b(W.post_2 + c0 + p * kV));
        const esimd::simd<float, kV> n = round_b(a + b);
        h.template select<kV, 1>(p * kV) = n;
        sh += n * n;
      }
    }
    const float rh = inv_rms<1>(sh, item, items, cols, eps)[0];
    const esimd::simd<float, 1> scf = esimd::block_load<bf16, 1>(W.scalar);
    const float sc = scf[0];
    sh = 0.f;
#pragma unroll
    for (int p = 0; p < kParts; ++p) {
      if (p >= parts) break;
      const esimd::simd<float, kV> a = round_b(h.template select<kV, 1>(p * kV) * rh * load_b(W.post_ffn + c0 + p * kV));
      const esimd::simd<float, kV> n = round_b(round_b(load_b(r + at + p * kV) + a) * sc);
      store_b(r + at + p * kV, n);
      h.template select<kV, 1>(p * kV) = n;
      sh += n * n;
    }
    const float rs = inv_rms<1>(sh, item, items, cols, eps)[0];
#pragma unroll
    for (int p = 0; p < kParts; ++p) {
      if (p >= parts) break;
      store_b(x_next + at + p * kV, h.template select<kV, 1>(p * kV) * rs * load_b(W.next + c0 + p * kV));
    }
  });
}
}  // namespace

sycl::event norm_join_ffn(sycl::queue &q, int rows, int cols, float eps, const float *mlp, const bf16 *moe, int topk, const NormJoinFfn &w, bf16 *r, bf16 *x_next) {
  if ((moe != nullptr) != (w.post_1 != nullptr && w.post_2 != nullptr)) throw std::invalid_argument("norm_join_ffn: routed outputs and their norms go together");
  return moe ? norm_join_ffn_t<true>(q, rows, cols, eps, mlp, moe, topk, w, r, x_next) : norm_join_ffn_t<false>(q, rows, cols, eps, mlp, moe, topk, w, r, x_next);
}

sycl::event norm_join_ffn(sycl::queue &q, int rows, int cols, float eps, const bf16 *mlp, const bf16 *moe, const NormJoinFfn &w, bf16 *r, bf16 *x_next) {
  if ((moe != nullptr) != (w.post_1 != nullptr && w.post_2 != nullptr)) throw std::invalid_argument("norm_join_ffn: routed outputs and their norms go together");
  return moe ? norm_join_ffn_t<true>(q, rows, cols, eps, mlp, moe, 1, w, r, x_next) : norm_join_ffn_t<false>(q, rows, cols, eps, mlp, moe, 0, w, r, x_next);
}

sycl::event topk_sum(sycl::queue &q, int rows, int cols, const bf16 *moe, int topk, float *out) {
  if (rows < 1 || cols < kV || cols % kV || topk < 1) throw std::invalid_argument("topk_sum: shape");
  const size_t vecs = static_cast<size_t>(cols / kV);
  return q.parallel_for<TopkSumK>(sycl::nd_range<1>(static_cast<size_t>(rows) * vecs, 1), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
    const size_t i = it.get_global_id(0), r = i / vecs, c = i % vecs * kV;
    esimd::simd<float, kV> a(0.f);
    for (int j = 0; j < topk; ++j) a += load_b(moe + (r * topk + j) * cols + c);
    esimd::block_store<float, kV>(out + r * cols + c, a);
  });
}

}  // namespace xenithium::kernels
