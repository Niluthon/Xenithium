// Xenithium · SYCL kernels for Mistral 5 NemoChonk-Nano-95B-A7B-Preview.
#include "xenithium/arch/nemochonk/kernels.hpp"

#include <bit>
#include <cmath>
#include <limits>

namespace xenithium::arch::nemochonk {
namespace {

inline float e8m0_to_f32(uint8_t e) {
  const uint32_t bits = static_cast<uint32_t>(e) << 23;
  return sycl::bit_cast<float>(bits);
}

inline float e2m1_to_f32(uint8_t nib) {
  static constexpr float kLut[16] = {
      0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
      -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};
  return kLut[nib & 0xFu];
}

inline float clamped_relu2_val(float x, float clamp_scale) {
  const float c = clamp_scale * sycl::tanh(x / clamp_scale);
  const float r = static_cast<float>(static_cast<bf16>(c));
  const float pos = r > 0.0f ? r : 0.0f;
  return pos * pos;
}

inline float silu_f32(float x) {
  return x / (1.0f + sycl::exp(-x));
}

inline float softplus_f32(float x) {
  return x > 20.0f ? x : sycl::log1p(sycl::exp(x));
}

}  // namespace

sycl::event wide_read_rmsnorm(sycl::queue &q, int rows, int hidden, int streams,
                              const bf16 *R, const float *read_logit, const bf16 *weight, float eps,
                              bf16 *out) {
  constexpr int kWg = 256;
  return q.submit([&](sycl::handler &h) {
    sycl::local_accessor<float, 1> x_slm(static_cast<size_t>(hidden), h);
    h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(rows) * kWg, kWg), [=](sycl::nd_item<1> it) {
      const int r = static_cast<int>(it.get_group(0));
      const int lid = static_cast<int>(it.get_local_id(0));
      auto g = it.get_group();
      float factors[4];
      for (int s = 0; s < streams; ++s) {
        const float sig = 1.0f / (1.0f + sycl::exp(-read_logit[s]));
        factors[s] = static_cast<float>(static_cast<bf16>(sig));
      }
      const bf16 *row_r = R + static_cast<size_t>(r) * streams * hidden;
      float sum_sq = 0.0f;
      for (int d = lid; d < hidden; d += kWg) {
        float mix = 0.0f;
        for (int s = 0; s < streams; ++s) {
          mix += factors[s] * static_cast<float>(row_r[static_cast<size_t>(s) * hidden + d]);
        }
        const float xb = static_cast<float>(static_cast<bf16>(mix));
        x_slm[d] = xb;
        sum_sq += xb * xb;
      }
      sum_sq = sycl::reduce_over_group(g, sum_sq, sycl::plus<float>());
      const float inv_rms = sycl::rsqrt(sum_sq / static_cast<float>(hidden) + eps);
      bf16 *dst = out + static_cast<size_t>(r) * hidden;
      for (int d = lid; d < hidden; d += kWg) {
        dst[d] = static_cast<bf16>(x_slm[d] * inv_rms * static_cast<float>(weight[d]));
      }
    });
  });
}

sycl::event wide_write(sycl::queue &q, int rows, int hidden, int streams,
                       bf16 *R, const bf16 *update, const bf16 *extra,
                       const float *write_logit, const float *retention_logit, float max_forget) {
  const size_t total = static_cast<size_t>(rows) * hidden;
  return q.parallel_for(sycl::range<1>(total), [=](sycl::id<1> idx) {
    const size_t i = idx[0];
    const int r = static_cast<int>(i / static_cast<size_t>(hidden));
    const int d = static_cast<int>(i % static_cast<size_t>(hidden));
    float upd = static_cast<float>(update[i]);
    if (extra) upd += static_cast<float>(extra[i]);
    bf16 *row_r = R + static_cast<size_t>(r) * streams * hidden + d;
    for (int s = 0; s < streams; ++s) {
      const float w_s = 2.0f / (1.0f + sycl::exp(-write_logit[s]));
      const float ret_s = 1.0f - max_forget / (1.0f + sycl::exp(retention_logit[s]));
      const size_t off = static_cast<size_t>(s) * hidden;
      row_r[off] = static_cast<bf16>(static_cast<float>(row_r[off]) * ret_s + upd * w_s);
    }
  });
}

sycl::event clamped_relu2_f32_to_bf16(sycl::queue &q, size_t n, const float *in, bf16 *out, float clamp_scale) {
  return q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> idx) {
    const size_t i = idx[0];
    out[i] = static_cast<bf16>(clamped_relu2_val(in[i], clamp_scale));
  });
}

sycl::event rmsnorm_bf16(sycl::queue &q, int rows, int dim, const bf16 *x, const bf16 *w, float eps, bf16 *out) {
  constexpr int kWg = 256;
  return q.submit([&](sycl::handler &h) {
    h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(rows) * kWg, kWg), [=](sycl::nd_item<1> it) {
      const int r = static_cast<int>(it.get_group(0));
      const int lid = static_cast<int>(it.get_local_id(0));
      auto g = it.get_group();
      const bf16 *src = x + static_cast<size_t>(r) * dim;
      bf16 *dst = out + static_cast<size_t>(r) * dim;
      float sum_sq = 0.0f;
      for (int d = lid; d < dim; d += kWg) {
        const float v = static_cast<float>(src[d]);
        sum_sq += v * v;
      }
      sum_sq = sycl::reduce_over_group(g, sum_sq, sycl::plus<float>());
      const float inv = sycl::rsqrt(sum_sq / static_cast<float>(dim) + eps);
      for (int d = lid; d < dim; d += kWg) {
        dst[d] = static_cast<bf16>(static_cast<float>(src[d]) * inv * static_cast<float>(w[d]));
      }
    });
  });
}

sycl::event layernorm_bf16(sycl::queue &q, int rows, int dim, const bf16 *x, const bf16 *w, const bf16 *b, float eps, bf16 *out) {
  constexpr int kWg = 256;
  return q.submit([&](sycl::handler &h) {
    h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(rows) * kWg, kWg), [=](sycl::nd_item<1> it) {
      const int r = static_cast<int>(it.get_group(0));
      const int lid = static_cast<int>(it.get_local_id(0));
      auto g = it.get_group();
      const bf16 *src = x + static_cast<size_t>(r) * dim;
      bf16 *dst = out + static_cast<size_t>(r) * dim;
      float sum = 0.0f;
      for (int d = lid; d < dim; d += kWg) sum += static_cast<float>(src[d]);
      const float mean = sycl::reduce_over_group(g, sum, sycl::plus<float>()) / static_cast<float>(dim);
      float var_sum = 0.0f;
      for (int d = lid; d < dim; d += kWg) {
        const float diff = static_cast<float>(src[d]) - mean;
        var_sum += diff * diff;
      }
      const float inv = sycl::rsqrt(sycl::reduce_over_group(g, var_sum, sycl::plus<float>()) / static_cast<float>(dim) + eps);
      for (int d = lid; d < dim; d += kWg) {
        const float norm = (static_cast<float>(src[d]) - mean) * inv;
        dst[d] = static_cast<bf16>(norm * static_cast<float>(w[d]) + static_cast<float>(b[d]));
      }
    });
  });
}

sycl::event layernorm_f32_to_bf16(sycl::queue &q, int rows, int dim, const float *x, const bf16 *w, const bf16 *b, float eps, bf16 *out) {
  constexpr int kWg = 128;
  return q.submit([&](sycl::handler &h) {
    h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(rows) * kWg, kWg), [=](sycl::nd_item<1> it) {
      const int r = static_cast<int>(it.get_group(0));
      const int lid = static_cast<int>(it.get_local_id(0));
      auto g = it.get_group();
      const float *src = x + static_cast<size_t>(r) * dim;
      bf16 *dst = out + static_cast<size_t>(r) * dim;
      float sum = 0.0f;
      for (int d = lid; d < dim; d += kWg) sum += static_cast<float>(static_cast<bf16>(src[d]));
      const float mean = sycl::reduce_over_group(g, sum, sycl::plus<float>()) / static_cast<float>(dim);
      float var_sum = 0.0f;
      for (int d = lid; d < dim; d += kWg) {
        const float diff = static_cast<float>(static_cast<bf16>(src[d])) - mean;
        var_sum += diff * diff;
      }
      const float inv = sycl::rsqrt(sycl::reduce_over_group(g, var_sum, sycl::plus<float>()) / static_cast<float>(dim) + eps);
      for (int d = lid; d < dim; d += kWg) {
        const float norm = (static_cast<float>(static_cast<bf16>(src[d])) - mean) * inv;
        dst[d] = static_cast<bf16>(norm * static_cast<float>(w[d]) + static_cast<float>(b[d]));
      }
    });
  });
}

sycl::event f32_to_bf16(sycl::queue &q, size_t n, const float *in, bf16 *out) {
  return q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> idx) {
    out[idx[0]] = static_cast<bf16>(in[idx[0]]);
  });
}

// ---- GDP Conv1D + SiLU -----------------------------------------------------------------------------

sycl::event gdp_conv1d_silu_prefill(sycl::queue &q, int rows, int total_ch, int,
                                    const float *qkv_in, const bf16 *conv_w,
                                    bf16 *conv_state_slot, bf16 *qkv_out) {
  return q.parallel_for(sycl::range<1>(static_cast<size_t>(total_ch)), [=](sycl::id<1> idx) {
    const int ch = static_cast<int>(idx[0]);
    const bf16 *wt = conv_w + static_cast<size_t>(ch) * 4;
    const float w0 = static_cast<float>(wt[0]);
    const float w1 = static_cast<float>(wt[1]);
    const float w2 = static_cast<float>(wt[2]);
    const float w3 = static_cast<float>(wt[3]);
    float s0 = static_cast<float>(conv_state_slot[ch]);
    float s1 = static_cast<float>(conv_state_slot[static_cast<size_t>(total_ch) + ch]);
    float s2 = static_cast<float>(conv_state_slot[static_cast<size_t>(2) * total_ch + ch]);
    for (int t = 0; t < rows; ++t) {
      const float xt = static_cast<float>(static_cast<bf16>(qkv_in[static_cast<size_t>(t) * total_ch + ch]));
      const float acc = w0 * s0 + w1 * s1 + w2 * s2 + w3 * xt;
      qkv_out[static_cast<size_t>(t) * total_ch + ch] = static_cast<bf16>(silu_f32(acc));
      s0 = s1;
      s1 = s2;
      s2 = xt;
    }
    conv_state_slot[ch] = static_cast<bf16>(s0);
    conv_state_slot[static_cast<size_t>(total_ch) + ch] = static_cast<bf16>(s1);
    conv_state_slot[static_cast<size_t>(2) * total_ch + ch] = static_cast<bf16>(s2);
  });
}

sycl::event gdp_conv1d_silu_decode(sycl::queue &q, int batch, int total_ch, const int32_t *slot_ids,
                                   const float *qkv_in, const bf16 *conv_w,
                                   bf16 *conv_state_all, bf16 *qkv_out) {
  return q.parallel_for(sycl::range<2>(static_cast<size_t>(batch), static_cast<size_t>(total_ch)), [=](sycl::id<2> idx) {
    const int b = static_cast<int>(idx[0]);
    const int ch = static_cast<int>(idx[1]);
    const int slot = slot_ids[b];
    bf16 *st = conv_state_all + static_cast<size_t>(slot) * 3 * total_ch;
    const bf16 *wt = conv_w + static_cast<size_t>(ch) * 4;
    const float s0 = static_cast<float>(st[ch]);
    const float s1 = static_cast<float>(st[static_cast<size_t>(total_ch) + ch]);
    const float s2 = static_cast<float>(st[static_cast<size_t>(2) * total_ch + ch]);
    const float xt = static_cast<float>(static_cast<bf16>(qkv_in[static_cast<size_t>(b) * total_ch + ch]));
    const float acc = static_cast<float>(wt[0]) * s0 + static_cast<float>(wt[1]) * s1 +
                      static_cast<float>(wt[2]) * s2 + static_cast<float>(wt[3]) * xt;
    qkv_out[static_cast<size_t>(b) * total_ch + ch] = static_cast<bf16>(silu_f32(acc));
    st[ch] = static_cast<bf16>(s1);
    st[static_cast<size_t>(total_ch) + ch] = static_cast<bf16>(s2);
    st[static_cast<size_t>(2) * total_ch + ch] = static_cast<bf16>(xt);
  });
}

// ---- GDP Householder-3 Recurrence ------------------------------------------------------------------

sycl::event gdp_recurrence_prefill(sycl::queue &q, int rows, int local_heads, int k_dim, int v_dim, int n_hh,
                                   const bf16 *qkv_silu, const float *decay_beta,
                                   const float *a_log, const float *dt_bias,
                                   float *ssm_state_slot, bf16 *out) {
  // 1 work-group of v_dim (64) items per head. SLM holds S[64][128] (32 KiB) + kq_buf[128] (512 B).
  const int q_ch = local_heads * k_dim;
  const int k_ch = local_heads * n_hh * k_dim;
  const int v_ch = local_heads * n_hh * v_dim;
  const int total_ch = q_ch + k_ch + v_ch;
  const int db_stride = local_heads * (1 + n_hh);
  const float q_scale = 1.0f / std::sqrt(static_cast<float>(k_dim));

  return q.submit([&](sycl::handler &h) {
    sycl::local_accessor<float, 1> s_slm(static_cast<size_t>(v_dim) * k_dim, h);
    sycl::local_accessor<float, 1> kq_slm(static_cast<size_t>(k_dim), h);
    h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(local_heads) * v_dim, static_cast<size_t>(v_dim)),
                   [=](sycl::nd_item<1> it) {
                     const int hd = static_cast<int>(it.get_group(0));
                     const int vi = static_cast<int>(it.get_local_id(0));
                     auto g = it.get_group();
                     float *s_glob = ssm_state_slot + static_cast<size_t>(hd) * v_dim * k_dim;
                     float *s_row = &s_slm[static_cast<size_t>(vi) * k_dim];
                     for (int ki = 0; ki < k_dim; ++ki) s_row[ki] = s_glob[static_cast<size_t>(vi) * k_dim + ki];
                     sycl::group_barrier(g);

                     const float neg_exp_a = -sycl::exp(a_log[hd]);
                     const float dtb = dt_bias[hd];

                     for (int t = 0; t < rows; ++t) {
                       const bf16 *tok = qkv_silu + static_cast<size_t>(t) * total_ch;
                       const float *db = decay_beta + static_cast<size_t>(t) * db_stride;
                       const float dec_in = static_cast<float>(static_cast<bf16>(db[hd]));
                       const float log_dec = neg_exp_a * softplus_f32(dec_in + dtb);
                       const float decay = sycl::exp(log_dec);
                       for (int ki = 0; ki < k_dim; ++ki) s_row[ki] *= decay;

                       for (int p = 0; p < n_hh; ++p) {
                         const bf16 *kp = tok + q_ch + (static_cast<size_t>(hd) * n_hh + p) * k_dim;
                         float k2 = 0.0f;
                         for (int ki = vi; ki < k_dim; ki += v_dim) {
                           const float kv = static_cast<float>(kp[ki]);
                           kq_slm[ki] = kv;
                           k2 += kv * kv;
                         }
                         k2 = sycl::reduce_over_group(g, k2, sycl::plus<float>());
                         const float inv_k = sycl::rsqrt(k2 + 1e-6f);
                         for (int ki = vi; ki < k_dim; ki += v_dim) kq_slm[ki] *= inv_k;
                         sycl::group_barrier(g);

                         float v_pred = 0.0f;
                         for (int ki = 0; ki < k_dim; ++ki) v_pred += s_row[ki] * kq_slm[ki];
                         const bf16 *vp = tok + q_ch + k_ch + (static_cast<size_t>(hd) * n_hh + p) * v_dim;
                         const float beta_logit = static_cast<float>(static_cast<bf16>(db[local_heads + hd * n_hh + p]));
                         const float beta = 1.0f / (1.0f + sycl::exp(-beta_logit));
                         const float delta = beta * (static_cast<float>(vp[vi]) - v_pred);
                         for (int ki = 0; ki < k_dim; ++ki) s_row[ki] += delta * kq_slm[ki];
                         sycl::group_barrier(g);
                       }

                       const bf16 *qp = tok + static_cast<size_t>(hd) * k_dim;
                       float q2 = 0.0f;
                       for (int ki = vi; ki < k_dim; ki += v_dim) {
                         const float qv = static_cast<float>(qp[ki]);
                         kq_slm[ki] = qv;
                         q2 += qv * qv;
                       }
                       q2 = sycl::reduce_over_group(g, q2, sycl::plus<float>());
                       const float inv_q = sycl::rsqrt(q2 + 1e-6f) * q_scale;
                       for (int ki = vi; ki < k_dim; ki += v_dim) kq_slm[ki] *= inv_q;
                       sycl::group_barrier(g);

                       float o_val = 0.0f;
                       for (int ki = 0; ki < k_dim; ++ki) o_val += s_row[ki] * kq_slm[ki];
                       out[(static_cast<size_t>(t) * local_heads + hd) * v_dim + vi] = static_cast<bf16>(o_val);
                       sycl::group_barrier(g);
                     }

                     for (int ki = 0; ki < k_dim; ++ki) s_glob[static_cast<size_t>(vi) * k_dim + ki] = s_row[ki];
                   });
  });
}

sycl::event gdp_recurrence_decode(sycl::queue &q, int batch, int local_heads, int k_dim, int v_dim, int n_hh,
                                  const int32_t *slot_ids, const bf16 *qkv_silu, const float *decay_beta,
                                  const float *a_log, const float *dt_bias,
                                  float *ssm_state_all, bf16 *out) {
  const int q_ch = local_heads * k_dim;
  const int k_ch = local_heads * n_hh * k_dim;
  const int v_ch = local_heads * n_hh * v_dim;
  const int total_ch = q_ch + k_ch + v_ch;
  const int db_stride = local_heads * (1 + n_hh);
  const float q_scale = 1.0f / std::sqrt(static_cast<float>(k_dim));
  const size_t slot_state_elems = static_cast<size_t>(local_heads) * v_dim * k_dim;

  return q.submit([&](sycl::handler &h) {
    sycl::local_accessor<float, 1> s_slm(static_cast<size_t>(v_dim) * k_dim, h);
    sycl::local_accessor<float, 1> kq_slm(static_cast<size_t>(k_dim), h);
    h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(batch) * local_heads * v_dim, static_cast<size_t>(v_dim)),
                   [=](sycl::nd_item<1> it) {
                     const int wg = static_cast<int>(it.get_group(0));
                     const int b = wg / local_heads;
                     const int hd = wg % local_heads;
                     const int vi = static_cast<int>(it.get_local_id(0));
                     auto g = it.get_group();
                     const int slot = slot_ids[b];
                     float *s_glob = ssm_state_all + static_cast<size_t>(slot) * slot_state_elems +
                                     static_cast<size_t>(hd) * v_dim * k_dim;
                     float *s_row = &s_slm[static_cast<size_t>(vi) * k_dim];
                     for (int ki = 0; ki < k_dim; ++ki) s_row[ki] = s_glob[static_cast<size_t>(vi) * k_dim + ki];
                     sycl::group_barrier(g);

                     const bf16 *tok = qkv_silu + static_cast<size_t>(b) * total_ch;
                     const float *db = decay_beta + static_cast<size_t>(b) * db_stride;
                     const float dec_in = static_cast<float>(static_cast<bf16>(db[hd]));
                     const float decay = sycl::exp(-sycl::exp(a_log[hd]) * softplus_f32(dec_in + dt_bias[hd]));
                     for (int ki = 0; ki < k_dim; ++ki) s_row[ki] *= decay;

                     for (int p = 0; p < n_hh; ++p) {
                       const bf16 *kp = tok + q_ch + (static_cast<size_t>(hd) * n_hh + p) * k_dim;
                       float k2 = 0.0f;
                       for (int ki = vi; ki < k_dim; ki += v_dim) {
                         const float kv = static_cast<float>(kp[ki]);
                         kq_slm[ki] = kv;
                         k2 += kv * kv;
                       }
                       k2 = sycl::reduce_over_group(g, k2, sycl::plus<float>());
                       const float inv_k = sycl::rsqrt(k2 + 1e-6f);
                       for (int ki = vi; ki < k_dim; ki += v_dim) kq_slm[ki] *= inv_k;
                       sycl::group_barrier(g);

                       float v_pred = 0.0f;
                       for (int ki = 0; ki < k_dim; ++ki) v_pred += s_row[ki] * kq_slm[ki];
                       const bf16 *vp = tok + q_ch + k_ch + (static_cast<size_t>(hd) * n_hh + p) * v_dim;
                       const float beta_logit = static_cast<float>(static_cast<bf16>(db[local_heads + hd * n_hh + p]));
                       const float beta = 1.0f / (1.0f + sycl::exp(-beta_logit));
                       const float delta = beta * (static_cast<float>(vp[vi]) - v_pred);
                       for (int ki = 0; ki < k_dim; ++ki) s_row[ki] += delta * kq_slm[ki];
                       sycl::group_barrier(g);
                     }

                     const bf16 *qp = tok + static_cast<size_t>(hd) * k_dim;
                     float q2 = 0.0f;
                     for (int ki = vi; ki < k_dim; ki += v_dim) {
                       const float qv = static_cast<float>(qp[ki]);
                       kq_slm[ki] = qv;
                       q2 += qv * qv;
                     }
                     q2 = sycl::reduce_over_group(g, q2, sycl::plus<float>());
                     const float inv_q = sycl::rsqrt(q2 + 1e-6f) * q_scale;
                     for (int ki = vi; ki < k_dim; ki += v_dim) kq_slm[ki] *= inv_q;
                     sycl::group_barrier(g);

                     float o_val = 0.0f;
                     for (int ki = 0; ki < k_dim; ++ki) o_val += s_row[ki] * kq_slm[ki];
                     out[(static_cast<size_t>(b) * local_heads + hd) * v_dim + vi] = static_cast<bf16>(o_val);

                     for (int ki = 0; ki < k_dim; ++ki) s_glob[static_cast<size_t>(vi) * k_dim + ki] = s_row[ki];
                   });
  });
}

sycl::event gdp_rms_norm_gated(sycl::queue &q, int rows, int local_heads, int v_dim,
                               const bf16 *o, const float *gate_f32, const bf16 *weight, float eps,
                               bf16 *out) {
  return q.submit([&](sycl::handler &h) {
    h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(rows) * local_heads * v_dim, static_cast<size_t>(v_dim)),
                   [=](sycl::nd_item<1> it) {
                     const int wg = static_cast<int>(it.get_group(0));
                     const int r = wg / local_heads;
                     const int hd = wg % local_heads;
                     const int vi = static_cast<int>(it.get_local_id(0));
                     auto g = it.get_group();
                     const size_t idx = (static_cast<size_t>(r) * local_heads + hd) * v_dim + vi;
                     const float gv = static_cast<float>(static_cast<bf16>(gate_f32[idx]));
                     const float z = static_cast<float>(o[idx]) * silu_f32(gv);
                     const float ss = sycl::reduce_over_group(g, z * z, sycl::plus<float>());
                     const float inv = sycl::rsqrt(ss / static_cast<float>(v_dim) + eps);
                     out[idx] = static_cast<bf16>(z * inv * static_cast<float>(weight[static_cast<size_t>(hd) * v_dim + vi]));
                   });
  });
}

// ---- DSA Sparse MQA Attention ----------------------------------------------------------------------

sycl::event dsa_kv_write_prefill(sycl::queue &q, int rows, int head_dim, int64_t pos0,
                                 const float *k_f32, const float *v_f32,
                                 bf16 *k_cache_slot, bf16 *v_cache_slot) {
  return q.parallel_for(sycl::range<2>(static_cast<size_t>(rows), static_cast<size_t>(head_dim)), [=](sycl::id<2> idx) {
    const int r = static_cast<int>(idx[0]);
    const int d = static_cast<int>(idx[1]);
    const size_t src = static_cast<size_t>(r) * head_dim + d;
    const size_t dst = static_cast<size_t>(pos0 + r) * head_dim + d;
    k_cache_slot[dst] = static_cast<bf16>(k_f32[src]);
    v_cache_slot[dst] = static_cast<bf16>(v_f32[src]);
  });
}

sycl::event dsa_kv_write_decode(sycl::queue &q, int batch, int head_dim, int64_t cap,
                                const int32_t *slot_ids, const int64_t *positions,
                                const float *k_f32, const float *v_f32,
                                bf16 *k_cache_all, bf16 *v_cache_all) {
  return q.parallel_for(sycl::range<2>(static_cast<size_t>(batch), static_cast<size_t>(head_dim)), [=](sycl::id<2> idx) {
    const int b = static_cast<int>(idx[0]);
    const int d = static_cast<int>(idx[1]);
    const int slot = slot_ids[b];
    const int64_t pos = positions[b];
    const size_t src = static_cast<size_t>(b) * head_dim + d;
    const size_t dst = (static_cast<size_t>(slot) * static_cast<size_t>(cap) + static_cast<size_t>(pos)) * head_dim + d;
    k_cache_all[dst] = static_cast<bf16>(k_f32[src]);
    v_cache_all[dst] = static_cast<bf16>(v_f32[src]);
  });
}

sycl::event dsa_idx_k_write_prefill(sycl::queue &q, int rows, int idx_dim, int64_t pos0,
                                    const bf16 *k_idx, bf16 *idx_k_cache_slot) {
  return q.parallel_for(sycl::range<2>(static_cast<size_t>(rows), static_cast<size_t>(idx_dim)), [=](sycl::id<2> idx) {
    const int r = static_cast<int>(idx[0]);
    const int d = static_cast<int>(idx[1]);
    idx_k_cache_slot[static_cast<size_t>(pos0 + r) * idx_dim + d] = k_idx[static_cast<size_t>(r) * idx_dim + d];
  });
}

sycl::event dsa_idx_k_write_decode(sycl::queue &q, int batch, int idx_dim, int64_t cap,
                                   const int32_t *slot_ids, const int64_t *positions,
                                   const bf16 *k_idx, bf16 *idx_k_cache_all) {
  return q.parallel_for(sycl::range<2>(static_cast<size_t>(batch), static_cast<size_t>(idx_dim)), [=](sycl::id<2> idx) {
    const int b = static_cast<int>(idx[0]);
    const int d = static_cast<int>(idx[1]);
    const int slot = slot_ids[b];
    const int64_t pos = positions[b];
    const size_t dst = (static_cast<size_t>(slot) * static_cast<size_t>(cap) + static_cast<size_t>(pos)) * idx_dim + d;
    idx_k_cache_all[dst] = k_idx[static_cast<size_t>(b) * idx_dim + d];
  });
}

sycl::event dsa_indexer_topk(sycl::queue &q, int rows, int idx_heads, int idx_dim, int topk,
                             int64_t pos0, const float *q_idx, const float *w_idx, int w_stride,
                             const bf16 *idx_k_cache_slot, float *scores_scratch, int32_t *topk_pos) {
  // Stage 1: score every causal position j <= pos0 + r for each row r.
  const int64_t max_len = pos0 + rows;
  const float w_scale = 1.0f / std::sqrt(static_cast<float>(idx_dim * idx_heads));
  q.submit([&](sycl::handler &h) {
    constexpr int kWg = 128;
    h.parallel_for(sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(rows), static_cast<size_t>(max_len) * kWg),
                                     sycl::range<2>(1, kWg)),
                   [=](sycl::nd_item<2> it) {
                     const int r = static_cast<int>(it.get_group(0));
                     const int j = static_cast<int>(it.get_group(1));
                     const int d = static_cast<int>(it.get_local_id(1));
                     auto sg = it.get_group();
                     const int64_t limit = pos0 + r;
                     if (j > limit) {
                       if (d == 0) scores_scratch[static_cast<size_t>(r) * static_cast<size_t>(max_len) + j] = -1e30f;
                       return;
                     }
                     const float kj = static_cast<float>(idx_k_cache_slot[static_cast<size_t>(j) * idx_dim + d]);
                     float total = 0.0f;
                     for (int hd = 0; hd < idx_heads; ++hd) {
                       const float qv = static_cast<float>(static_cast<bf16>(
                           q_idx[(static_cast<size_t>(r) * idx_heads + hd) * idx_dim + d]));
                       const float dot = sycl::reduce_over_group(sg, qv * kj, sycl::plus<float>());
                       const float rel = dot > 0.0f ? dot : 0.0f;
                       const float wh = static_cast<float>(static_cast<bf16>(w_idx[static_cast<size_t>(r) * w_stride + hd])) * w_scale;
                       total += wh * rel;
                     }
                     if (d == 0) scores_scratch[static_cast<size_t>(r) * static_cast<size_t>(max_len) + j] = total;
                   });
  });

  // Stage 2: binary-search threshold per row to select top-k positions cleanly on GPU.
  return q.submit([&](sycl::handler &h) {
    constexpr int kWg = 256;
    h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(rows) * kWg, kWg), [=](sycl::nd_item<1> it) {
      const int r = static_cast<int>(it.get_group(0));
      const int lid = static_cast<int>(it.get_local_id(0));
      auto g = it.get_group();
      const int len = static_cast<int>(pos0 + r + 1);
      const float *sc = scores_scratch + static_cast<size_t>(r) * static_cast<size_t>(max_len);
      int32_t *out = topk_pos + static_cast<size_t>(r) * topk;
      if (len <= topk) {
        for (int i = lid; i < topk; i += kWg) out[i] = (i < len) ? i : -1;
        return;
      }
      float lo = 1e30f, hi = -1e30f;
      for (int j = lid; j < len; j += kWg) {
        const float v = sc[j];
        lo = sycl::fmin(lo, v);
        hi = sycl::fmax(hi, v);
      }
      lo = sycl::reduce_over_group(g, lo, sycl::minimum<float>());
      hi = sycl::reduce_over_group(g, hi, sycl::maximum<float>());
      // 28 iterations of binary search narrow the threshold to FP32 precision.
      for (int iter = 0; iter < 28; ++iter) {
        const float mid = 0.5f * (lo + hi);
        int cnt = 0;
        for (int j = lid; j < len; j += kWg) {
          if (sc[j] > mid) ++cnt;
        }
        cnt = sycl::reduce_over_group(g, cnt, sycl::plus<int>());
        if (cnt >= topk) lo = mid;
        else hi = mid;
      }
      const float thresh = hi;
      // Gather elements strictly above thresh first, then equal to thresh up to topk.
      if (lid == 0) {
        int written = 0;
        for (int j = 0; j < len && written < topk; ++j) {
          if (sc[j] > thresh) out[written++] = j;
        }
        for (int j = 0; j < len && written < topk; ++j) {
          if (sc[j] <= thresh && sc[j] >= lo) out[written++] = j;
        }
        while (written < topk) out[written++] = -1;
      }
    });
  });
}

sycl::event dsa_mqa_prefill(sycl::queue &q, int rows, int local_q_heads, int head_dim, int64_t pos0,
                            const float *q_f32, const bf16 *k_cache_slot, const bf16 *v_cache_slot,
                            const int32_t *topk_pos, int topk, bf16 *out) {
  const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
  return q.submit([&](sycl::handler &h) {
    h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(rows) * local_q_heads * head_dim, static_cast<size_t>(head_dim)),
                   [=](sycl::nd_item<1> it) {
                     const int wg = static_cast<int>(it.get_group(0));
                     const int r = wg / local_q_heads;
                     const int hd = wg % local_q_heads;
                     const int d = static_cast<int>(it.get_local_id(0));
                     auto g = it.get_group();
                     const size_t q_off = (static_cast<size_t>(r) * local_q_heads + hd) * head_dim + d;
                     const float qd = static_cast<float>(static_cast<bf16>(q_f32[q_off])) * scale;
                     const int64_t seq_len = pos0 + r + 1;
                     const int n_kv = topk_pos ? topk : static_cast<int>(seq_len);
                     float m_val = -1e30f;
                     float l_val = 0.0f;
                     float acc = 0.0f;
                     for (int i = 0; i < n_kv; ++i) {
                       const int j = topk_pos ? topk_pos[static_cast<size_t>(r) * topk + i] : i;
                       if (j < 0 || j >= seq_len) continue;
                       const size_t kv_off = static_cast<size_t>(j) * head_dim + d;
                       const float kd = static_cast<float>(k_cache_slot[kv_off]);
                       const float score = sycl::reduce_over_group(g, qd * kd, sycl::plus<float>());
                       const float m_new = sycl::fmax(m_val, score);
                       const float alpha = sycl::exp(m_val - m_new);
                       const float p = sycl::exp(score - m_new);
                       l_val = l_val * alpha + p;
                       acc = acc * alpha + p * static_cast<float>(v_cache_slot[kv_off]);
                       m_val = m_new;
                     }
                     out[q_off] = static_cast<bf16>(l_val > 0.0f ? acc / l_val : 0.0f);
                   });
  });
}

sycl::event dsa_mqa_decode(sycl::queue &q, int batch, int local_q_heads, int head_dim, int64_t cap,
                           const int32_t *slot_ids, const int64_t *positions,
                           const float *q_f32, const bf16 *k_cache_all, const bf16 *v_cache_all,
                           const int32_t *topk_pos, int topk, bf16 *out) {
  const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
  return q.submit([&](sycl::handler &h) {
    h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(batch) * local_q_heads * head_dim, static_cast<size_t>(head_dim)),
                   [=](sycl::nd_item<1> it) {
                     const int wg = static_cast<int>(it.get_group(0));
                     const int b = wg / local_q_heads;
                     const int hd = wg % local_q_heads;
                     const int d = static_cast<int>(it.get_local_id(0));
                     auto g = it.get_group();
                     const int slot = slot_ids[b];
                     const int64_t seq_len = positions[b] + 1;
                     const bf16 *kc = k_cache_all + static_cast<size_t>(slot) * static_cast<size_t>(cap) * head_dim;
                     const bf16 *vc = v_cache_all + static_cast<size_t>(slot) * static_cast<size_t>(cap) * head_dim;
                     const size_t q_off = (static_cast<size_t>(b) * local_q_heads + hd) * head_dim + d;
                     const float qd = static_cast<float>(static_cast<bf16>(q_f32[q_off])) * scale;
                     const bool use_topk = topk_pos != nullptr && seq_len > topk;
                     const int n_kv = use_topk ? topk : static_cast<int>(seq_len);
                     float m_val = -1e30f;
                     float l_val = 0.0f;
                     float acc = 0.0f;
                     for (int i = 0; i < n_kv; ++i) {
                       const int j = use_topk ? topk_pos[static_cast<size_t>(b) * topk + i] : i;
                       if (j < 0 || j >= seq_len) continue;
                       const size_t kv_off = static_cast<size_t>(j) * head_dim + d;
                       const float kd = static_cast<float>(kc[kv_off]);
                       const float score = sycl::reduce_over_group(g, qd * kd, sycl::plus<float>());
                       const float m_new = sycl::fmax(m_val, score);
                       const float alpha = sycl::exp(m_val - m_new);
                       const float p = sycl::exp(score - m_new);
                       l_val = l_val * alpha + p;
                       acc = acc * alpha + p * static_cast<float>(vc[kv_off]);
                       m_val = m_new;
                     }
                     out[q_off] = static_cast<bf16>(l_val > 0.0f ? acc / l_val : 0.0f);
                   });
  });
}

// ---- Latent Shortcut MoE (Sigmoid Routing + MXFP4 W1/W2) -------------------------------------------

sycl::event moe_route_sigmoid(sycl::queue &q, int rows, int num_experts, int topk, float routed_scale,
                              const float *logits, const float *bias,
                              int32_t *topk_ids, float *topk_weights) {
  constexpr int kWg = 256;
  return q.submit([&](sycl::handler &h) {
    sycl::local_accessor<float, 1> scores_slm(static_cast<size_t>(num_experts), h);
    sycl::local_accessor<float, 1> keys_slm(static_cast<size_t>(num_experts), h);
    h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(rows) * kWg, kWg), [=](sycl::nd_item<1> it) {
      const int r = static_cast<int>(it.get_group(0));
      const int lid = static_cast<int>(it.get_local_id(0));
      auto g = it.get_group();
      const float *row_l = logits + static_cast<size_t>(r) * num_experts;
      for (int e = lid; e < num_experts; e += kWg) {
        const float sc = 1.0f / (1.0f + sycl::exp(-row_l[e]));
        scores_slm[e] = sc;
        keys_slm[e] = sc + bias[e];
      }
      sycl::group_barrier(g);
      if (lid == 0) {
        int32_t *ids = topk_ids + static_cast<size_t>(r) * topk;
        float *wts = topk_weights + static_cast<size_t>(r) * topk;
        float sum_w = 0.0f;
        for (int k = 0; k < topk; ++k) {
          float best_key = -1e30f;
          int best_e = 0;
          for (int e = 0; e < num_experts; ++e) {
            if (keys_slm[e] > best_key) {
              best_key = keys_slm[e];
              best_e = e;
            }
          }
          keys_slm[best_e] = -1e30f;
          ids[k] = best_e;
          const float w = scores_slm[best_e];
          wts[k] = w;
          sum_w += w;
        }
        const float inv = sum_w > 0.0f ? (routed_scale / sum_w) : 0.0f;
        for (int k = 0; k < topk; ++k) wts[k] *= inv;
      }
    });
  });
}

sycl::event moe_mxfp4_w1_act(sycl::queue &q, int rows, int topk, int inter_local, int latent, float clamp_scale,
                             const bf16 *z_in, const int32_t *topk_ids,
                             const uint8_t *w1_data, const uint8_t *w1_scale,
                             bf16 *h_out) {
  // 16-lane sub-group per output row (r, k, n). Each MXFP4 block of 32 elements = 16 bytes -> 1 byte per lane!
  constexpr int kSg = 16;
  constexpr int kWg = 256;
  const int n_blocks = latent / 32;
  const int row_bytes = latent / 2;
  const size_t total_out = static_cast<size_t>(rows) * topk * inter_local;
  const size_t total_items = ((total_out * kSg + kWg - 1) / kWg) * kWg;

  return q.submit([&](sycl::handler &h) {
    h.parallel_for(sycl::nd_range<1>(total_items, kWg),
                   [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kSg)]] {
                     const size_t sg_global = it.get_global_linear_id() / kSg;
                     if (sg_global >= total_out) return;
                     auto sg = it.get_sub_group();
                     const int lane = static_cast<int>(sg.get_local_linear_id());
                     const int n = static_cast<int>(sg_global % static_cast<size_t>(inter_local));
                     const size_t rk = sg_global / static_cast<size_t>(inter_local);
                     const int r = static_cast<int>(rk / static_cast<size_t>(topk));
                     const int e = topk_ids[rk];

                     const uint8_t *w_row = w1_data + (static_cast<size_t>(e) * inter_local + n) * row_bytes;
                     const uint8_t *s_row = w1_scale + (static_cast<size_t>(e) * inter_local + n) * n_blocks;
                     const bf16 *x_row = z_in + static_cast<size_t>(r) * latent;

                     float acc = 0.0f;
                     for (int blk = 0; blk < n_blocks; ++blk) {
                       const uint8_t packed = w_row[blk * 16 + lane];
                       const float sc = e8m0_to_f32(s_row[blk]);
                       const float x0 = static_cast<float>(x_row[blk * 32 + 2 * lane]);
                       const float x1 = static_cast<float>(x_row[blk * 32 + 2 * lane + 1]);
                       acc += sc * (e2m1_to_f32(packed & 0xFu) * x0 + e2m1_to_f32(packed >> 4) * x1);
                     }
                     const float sum = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
                     if (lane == 0) {
                       h_out[sg_global] = static_cast<bf16>(clamped_relu2_val(sum, clamp_scale));
                     }
                   });
  });
}

sycl::event moe_mxfp4_w2_accum(sycl::queue &q, int rows, int topk, int inter_local, int latent,
                               const bf16 *h_in, const int32_t *topk_ids, const float *topk_weights,
                               const uint8_t *w2_data, const uint8_t *w2_scale,
                               float *z_part) {
  // 16-lane sub-group per (r, d), summing over k = 0..topk-1.
  constexpr int kSg = 16;
  constexpr int kWg = 256;
  const int n_blocks = inter_local / 32;
  const int row_bytes = inter_local / 2;
  const size_t total_out = static_cast<size_t>(rows) * latent;
  const size_t total_items = ((total_out * kSg + kWg - 1) / kWg) * kWg;

  return q.submit([&](sycl::handler &h) {
    h.parallel_for(sycl::nd_range<1>(total_items, kWg),
                   [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kSg)]] {
                     const size_t sg_global = it.get_global_linear_id() / kSg;
                     if (sg_global >= total_out) return;
                     auto sg = it.get_sub_group();
                     const int lane = static_cast<int>(sg.get_local_linear_id());
                     const int d = static_cast<int>(sg_global % static_cast<size_t>(latent));
                     const int r = static_cast<int>(sg_global / static_cast<size_t>(latent));

                     float total = 0.0f;
                     for (int k = 0; k < topk; ++k) {
                       const size_t rk = static_cast<size_t>(r) * topk + k;
                       const int e = topk_ids[rk];
                       const float wt = topk_weights[rk];
                       const uint8_t *w_row = w2_data + (static_cast<size_t>(e) * latent + d) * row_bytes;
                       const uint8_t *s_row = w2_scale + (static_cast<size_t>(e) * latent + d) * n_blocks;
                       const bf16 *h_row = h_in + rk * inter_local;

                       float acc = 0.0f;
                       for (int blk = 0; blk < n_blocks; ++blk) {
                         const uint8_t packed = w_row[blk * 16 + lane];
                         const float sc = e8m0_to_f32(s_row[blk]);
                         const float h0 = static_cast<float>(h_row[blk * 32 + 2 * lane]);
                         const float h1 = static_cast<float>(h_row[blk * 32 + 2 * lane + 1]);
                         acc += sc * (e2m1_to_f32(packed & 0xFu) * h0 + e2m1_to_f32(packed >> 4) * h1);
                       }
                       total += wt * acc;
                     }
                     const float out_val = sycl::reduce_over_group(sg, total, sycl::plus<float>());
                     if (lane == 0) {
                       z_part[sg_global] = out_val;
                     }
                   });
  });
}

}  // namespace xenithium::arch::nemochonk
