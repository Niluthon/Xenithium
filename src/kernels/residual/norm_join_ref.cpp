// See xenithium/kernels/residual/norm_join_ref.hpp.
#include "xenithium/kernels/residual/norm_join_ref.hpp"

#include <cmath>
#include <cstddef>
#include <vector>

#include "xenithium/kernels/pack.hpp"

namespace xenithium::kernels {
namespace {

constexpr int kLanes = 64, kItemCols = 256;

// 1 / sqrt(mean(v^2) + eps) in the kernels' order: lanes over an item's columns, the lanes pairwise, the items in order.
float inv_rms(const float *v, int cols, float eps) {
  float all = 0.f;
  for (int c0 = 0; c0 < cols; c0 += kItemCols) {
    float lane[kLanes] = {};
    for (int c = c0; c < cols && c < c0 + kItemCols; ++c) lane[c % kLanes] += v[c] * v[c];
    for (int n = kLanes / 2; n >= 1; n /= 2)
      for (int j = 0; j < n; ++j) lane[j] += lane[j + n];
    all += lane[0];
  }
  return 1.f / std::sqrt(all / static_cast<float>(cols) + eps);
}
float rb(float v) { return bf16_value(bf16_bits(v)); }

}  // namespace

void norm_gain_ref(int rows, int cols, float eps, const uint16_t *x, const uint16_t *w, uint16_t *out) {
  std::vector<float> v(static_cast<size_t>(cols));
  for (int r = 0; r < rows; ++r) {
    const size_t at = static_cast<size_t>(r) * cols;
    for (int c = 0; c < cols; ++c) v[static_cast<size_t>(c)] = bf16_value(x[at + c]);
    const float rs = inv_rms(v.data(), cols, eps);
    for (int c = 0; c < cols; ++c) {
      float a = v[static_cast<size_t>(c)] * rs;
      if (w) a *= bf16_value(w[c]);
      out[at + c] = bf16_bits(a);
    }
  }
}

void norm_join_attn_ref(int rows, int cols, float eps, const float *o_f32, const uint16_t *o_bf16, const NormJoinAttnRef &w, uint16_t *r, uint16_t *x_mlp,
                        uint16_t *x_moe, uint16_t *x_router) {
  const float root = 1.f / std::sqrt(static_cast<float>(cols));
  std::vector<float> v(static_cast<size_t>(cols));
  for (int i = 0; i < rows; ++i) {
    const size_t at = static_cast<size_t>(i) * cols;
    for (int c = 0; c < cols; ++c) v[static_cast<size_t>(c)] = o_f32 ? rb(o_f32[at + c]) : bf16_value(o_bf16[at + c]);
    const float ro = inv_rms(v.data(), cols, eps);
    for (int c = 0; c < cols; ++c) {
      const float a = rb(v[static_cast<size_t>(c)] * ro * bf16_value(w.post_attn[c]));
      r[at + c] = bf16_bits(bf16_value(r[at + c]) + a);
      v[static_cast<size_t>(c)] = bf16_value(r[at + c]);
    }
    const float rs = inv_rms(v.data(), cols, eps);
    for (int c = 0; c < cols; ++c) {
      const float n = v[static_cast<size_t>(c)] * rs;
      x_mlp[at + c] = bf16_bits(n * bf16_value(w.pre_mlp[c]));
      if (w.pre_moe) {
        x_moe[at + c] = bf16_bits(n * bf16_value(w.pre_moe[c]));
        x_router[at + c] = bf16_bits(n * bf16_value(w.router[c]) * root);
      }
    }
  }
}

void norm_join_ffn_ref(int rows, int cols, float eps, const float *mlp_f32, const uint16_t *mlp_bf16, const uint16_t *moe, int topk, const NormJoinFfnRef &w,
                       uint16_t *r, uint16_t *x_next) {
  std::vector<float> h(static_cast<size_t>(cols)), t(static_cast<size_t>(cols));
  const float sc = bf16_value(w.scalar[0]);
  for (int i = 0; i < rows; ++i) {
    const size_t at = static_cast<size_t>(i) * cols;
    for (int c = 0; c < cols; ++c) h[static_cast<size_t>(c)] = mlp_f32 ? rb(mlp_f32[at + c]) : bf16_value(mlp_bf16[at + c]);
    if (moe) {
      for (int c = 0; c < cols; ++c) {
        float a = 0.f;
        for (int j = 0; j < topk; ++j) a += bf16_value(moe[(static_cast<size_t>(i) * topk + j) * cols + c]);
        t[static_cast<size_t>(c)] = rb(a);
      }
      const float r1 = inv_rms(h.data(), cols, eps), r2 = inv_rms(t.data(), cols, eps);
      for (int c = 0; c < cols; ++c) {
        const float a = rb(h[static_cast<size_t>(c)] * r1 * bf16_value(w.post_1[c])), b = rb(t[static_cast<size_t>(c)] * r2 * bf16_value(w.post_2[c]));
        h[static_cast<size_t>(c)] = rb(a + b);
      }
    }
    const float rh = inv_rms(h.data(), cols, eps);
    for (int c = 0; c < cols; ++c) {
      const float a = rb(h[static_cast<size_t>(c)] * rh * bf16_value(w.post_ffn[c]));
      r[at + c] = bf16_bits(rb(bf16_value(r[at + c]) + a) * sc);
      h[static_cast<size_t>(c)] = bf16_value(r[at + c]);
    }
    const float rs = inv_rms(h.data(), cols, eps);
    for (int c = 0; c < cols; ++c) x_next[at + c] = bf16_bits(h[static_cast<size_t>(c)] * rs * bf16_value(w.next[c]));
  }
}

void topk_sum_ref(int rows, int cols, const uint16_t *moe, int topk, float *out) {
  for (int i = 0; i < rows; ++i)
    for (int c = 0; c < cols; ++c) {
      float a = 0.f;
      for (int j = 0; j < topk; ++j) a += bf16_value(moe[(static_cast<size_t>(i) * topk + j) * cols + c]);
      out[static_cast<size_t>(i) * cols + c] = a;
    }
}

}  // namespace xenithium::kernels
