// Xenithium · RMS norms with a plain gain and the joins of a layer that norms a block's output before the residual add
// (a post-norm sandwich: arch gemma4).
//
//   norm(x, w)  = bf16(x rs w), rs = 1 / sqrt(mean(x^2) + eps); w null: no gain (bf16(x rs))
//   behind the attention:  r = bf16(r + norm(bf16(o), post_attn)), then the next blocks' inputs from the new r:
//                          x_mlp = norm(r, pre_mlp), x_moe = norm(r, pre_moe), x_router = bf16(r rs router cols^-0.5)
//   behind the FFN:        h = bf16(mlp); with routed outputs t = bf16(sum_k moe[k]) (slot order):
//                          h = bf16(norm(h, post_1) + norm(t, post_2));
//                          r = bf16(bf16(r + norm(h, post_ffn)) x scalar), x_next = norm(r, next)
//
// Arithmetic (norm_join_ref.hpp computes the same on the host, bit for bit): fp32 throughout, products left to right
// ((x rs) w), one rounding to bf16 where the lines above say bf16. A row's sum of squares: 64 lanes add the squares of
// the columns 256 i + 64 p + lane in order of p, a 256-column item adds its lanes pairwise (lane j + lane j + n / 2, n =
// 64 .. 2), the row adds its items in order; rs = 1 / sqrt(sum / cols + eps), the two divisions and the square root
// correctly rounded (the file is compiled without fast math). One work-group a row: a row's bits do not depend on the
// other rows of its call. cols a multiple of 64, 256 .. 8192.
#pragma once

#include <sycl/sycl.hpp>

namespace xenithium::kernels {

using nj_bf16 = sycl::ext::oneapi::bfloat16;

sycl::event norm_gain(sycl::queue &q, int rows, int cols, float eps, const nj_bf16 *x, const nj_bf16 *w, nj_bf16 *out);

// Behind the attention: r += norm(o) and the next blocks' inputs from the new r.
struct NormJoinAttn {
  const nj_bf16 *post_attn = nullptr;  // the gain of norm(o)
  const nj_bf16 *pre_mlp = nullptr;
  const nj_bf16 *pre_moe = nullptr;    // null: no routed block (x_moe, x_router unused)
  const nj_bf16 *router = nullptr;     // the router's input gain; its input is norm(r) x gain x cols^-0.5
};
// o fp32 [rows][cols]: one card's GEMM (rounded to bf16 here); bf16: the two cards' sum.
sycl::event norm_join_attn(sycl::queue &q, int rows, int cols, float eps, const float *o, const NormJoinAttn &w, nj_bf16 *r, nj_bf16 *x_mlp, nj_bf16 *x_moe,
                           nj_bf16 *x_router);
sycl::event norm_join_attn(sycl::queue &q, int rows, int cols, float eps, const nj_bf16 *o, const NormJoinAttn &w, nj_bf16 *r, nj_bf16 *x_mlp, nj_bf16 *x_moe,
                           nj_bf16 *x_router);

// Behind the FFN.
struct NormJoinFfn {
  const nj_bf16 *post_1 = nullptr, *post_2 = nullptr;  // null: no routed block (h = mlp)
  const nj_bf16 *post_ffn = nullptr;
  const nj_bf16 *scalar = nullptr;  // [1]
  const nj_bf16 *next = nullptr;    // the next layer's input norm (behind the last layer: the final norm)
};
// mlp fp32 [rows][cols]; moe bf16 [rows][topk][cols], summed in slot order; moe null with post_1 / post_2 null.
sycl::event norm_join_ffn(sycl::queue &q, int rows, int cols, float eps, const float *mlp, const nj_bf16 *moe, int topk, const NormJoinFfn &w, nj_bf16 *r,
                          nj_bf16 *x_next);
// Both terms as the two cards' sums: mlp and moe bf16 [rows][cols].
sycl::event norm_join_ffn(sycl::queue &q, int rows, int cols, float eps, const nj_bf16 *mlp, const nj_bf16 *moe, const NormJoinFfn &w, nj_bf16 *r, nj_bf16 *x_next);
// One card's part of the routed sum for the exchange: out fp32 [rows][cols] = moe [rows][topk][cols] summed in slot order.
sycl::event topk_sum(sycl::queue &q, int rows, int cols, const nj_bf16 *moe, int topk, float *out);

}  // namespace xenithium::kernels
