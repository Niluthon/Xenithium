// Xenithium · SYCL kernels for Mistral 5 NemoChonk-Nano-95B-A7B-Preview.
#include "xenithium/arch/nemochonk/kernels.hpp"

#include <bit>
#include <cmath>
#include <limits>
#include <sycl/ext/intel/esimd.hpp>

namespace xenithium::arch::nemochonk {
namespace {

namespace esimd = sycl::ext::intel::esimd;
namespace xmx = esimd::xmx;

constexpr auto kPastL2 = esimd::properties{
    esimd::cache_hint_L1<esimd::cache_hint::cached>,
    esimd::cache_hint_L2<esimd::cache_hint::uncached>,
    esimd::alignment<16>,
};

// Exact bit-level E2M1 nibble -> BF16 SIMD decode (zero LUT, pure 16-bit integer bit ops).
template <int N>
inline esimd::simd<bf16, N> e2m1_nibbles_to_bf16(esimd::simd<uint8_t, N> nib) SYCL_ESIMD_FUNCTION {
  esimd::simd<uint16_t, N> n16 = nib;
  esimd::simd<uint16_t, N> sign = (n16 & static_cast<uint16_t>(8)) << 12;
  esimd::simd<uint16_t, N> mag = n16 & static_cast<uint16_t>(7);
  esimd::simd<uint16_t, N> bits = (mag << 6) + static_cast<uint16_t>(0x3F00u);
  bits.merge(static_cast<uint16_t>(0x3F00u), mag == static_cast<uint16_t>(1));
  bits.merge(static_cast<uint16_t>(0x0000u), mag == static_cast<uint16_t>(0));
  bits |= sign;
  return bits.template bit_cast_view<bf16>().read();
}

// Unpack one 128-byte VNNI slice ([k_pair=8][lane=16]) -> 256 bf16 XMX DPAS B-operand.
inline esimd::simd<bf16, 256> mxfp4_vnni_call(esimd::simd<uint8_t, 128> bytes) SYCL_ESIMD_FUNCTION {
  esimd::simd<bf16, 256> b;
  b.select<128, 2>(0) = e2m1_nibbles_to_bf16<128>(bytes & static_cast<uint8_t>(0x0Fu));
  b.select<128, 2>(1) = e2m1_nibbles_to_bf16<128>(bytes >> static_cast<uint8_t>(4));
  return b;
}

inline esimd::simd<float, 16> e8m0_scales16(const uint8_t *s_ptr) SYCL_ESIMD_FUNCTION {
  const esimd::simd<uint8_t, 16> raw = esimd::block_load<uint8_t, 16>(s_ptr, kPastL2);
  esimd::simd<uint32_t, 16> bits = esimd::simd<uint32_t, 16>(raw) << 23;
  return bits.template bit_cast_view<float>().read();
}

inline esimd::simd<bf16, 16> esimd_clamped_relu2_v16(esimd::simd<float, 16> x, float clamp_scale) SYCL_ESIMD_FUNCTION {
  esimd::simd<float, 16> z = esimd::max<float>(x, 0.0f) / clamp_scale;
  esimd::simd<float, 16> e = esimd::exp(-2.0f * z);
  esimd::simd<float, 16> c = clamp_scale * ((1.0f - e) / (1.0f + e));
  esimd::simd<float, 16> r = esimd::simd<bf16, 16>(c);
  r.merge(0.0f, x <= 0.0f);
  return esimd::simd<bf16, 16>(r * r);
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

sycl::event wide_read_rmsnorm_pair(sycl::queue &q, int rows, int hidden, int streams,
                                   const bf16 *R,
                                   const float *read_logit_a, const bf16 *weight_a, bf16 *out_a,
                                   const float *read_logit_b, const bf16 *weight_b, bf16 *out_b,
                                   float eps) {
  constexpr int kWg = 256;
  return q.submit([&](sycl::handler &h) {
    sycl::local_accessor<float, 1> xa_slm(static_cast<size_t>(hidden), h);
    sycl::local_accessor<float, 1> xb_slm(static_cast<size_t>(hidden), h);
    h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(rows) * kWg, kWg), [=](sycl::nd_item<1> it) {
      const int r = static_cast<int>(it.get_group(0));
      const int lid = static_cast<int>(it.get_local_id(0));
      auto g = it.get_group();
      float fa[4], fb[4];
      for (int s = 0; s < streams; ++s) {
        fa[s] = static_cast<float>(static_cast<bf16>(1.0f / (1.0f + sycl::exp(-read_logit_a[s]))));
        fb[s] = static_cast<float>(static_cast<bf16>(1.0f / (1.0f + sycl::exp(-read_logit_b[s]))));
      }
      const bf16 *row_r = R + static_cast<size_t>(r) * streams * hidden;
      float ssq_a = 0.0f, ssq_b = 0.0f;
      for (int d = lid; d < hidden; d += kWg) {
        float ma = 0.0f, mb = 0.0f;
        for (int s = 0; s < streams; ++s) {
          const float rv = static_cast<float>(row_r[static_cast<size_t>(s) * hidden + d]);
          ma += fa[s] * rv;
          mb += fb[s] * rv;
        }
        const float xa = static_cast<float>(static_cast<bf16>(ma));
        const float xb = static_cast<float>(static_cast<bf16>(mb));
        xa_slm[d] = xa;
        xb_slm[d] = xb;
        ssq_a += xa * xa;
        ssq_b += xb * xb;
      }
      const float inv_a = sycl::rsqrt(sycl::reduce_over_group(g, ssq_a, sycl::plus<float>()) / static_cast<float>(hidden) + eps);
      const float inv_b = sycl::rsqrt(sycl::reduce_over_group(g, ssq_b, sycl::plus<float>()) / static_cast<float>(hidden) + eps);
      bf16 *da = out_a + static_cast<size_t>(r) * hidden;
      bf16 *db = out_b + static_cast<size_t>(r) * hidden;
      for (int d = lid; d < hidden; d += kWg) {
        da[d] = static_cast<bf16>(xa_slm[d] * inv_a * static_cast<float>(weight_a[d]));
        db[d] = static_cast<bf16>(xb_slm[d] * inv_b * static_cast<float>(weight_b[d]));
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
  const int q_ch = local_heads * k_dim;
  const int k_ch = local_heads * n_hh * k_dim;
  const int v_ch = local_heads * n_hh * v_dim;
  const int total_ch = q_ch + k_ch + v_ch;
  const int db_stride = local_heads * (1 + n_hh);
  const float q_scale = 1.0f / std::sqrt(static_cast<float>(k_dim));

  // Register-resident fast path (k_dim == 128, v_dim % 8 == 0):
  // 8 sub-groups of 16 lanes per work-group -> 8 v-rows per WG -> 12 * 8 = 96 WGs across 32 Xe-cores.
  // Each lane holds 8 floats of S[vi, lane*8 .. lane*8+7] purely in registers (zero SLM, zero WG barriers!).
  if (k_dim == 128 && (v_dim % 8) == 0) {
    constexpr int kSg = 16;
    constexpr int kVBlock = 8;
    constexpr int kWg = kSg * kVBlock;  // 128
    const int v_blocks = v_dim / kVBlock;
    const size_t n_wgs = static_cast<size_t>(local_heads) * v_blocks;
    return q.submit([&](sycl::handler &h) {
      h.parallel_for(sycl::nd_range<1>(n_wgs * kWg, kWg),
                     [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kSg)]] {
                       const int wg = static_cast<int>(it.get_group(0));
                       const int hd = wg / v_blocks;
                       const int vb = wg % v_blocks;
                       auto sg = it.get_sub_group();
                       const int sg_id = static_cast<int>(sg.get_group_linear_id());
                       const int lane = static_cast<int>(sg.get_local_linear_id());
                       const int vi = vb * kVBlock + sg_id;
                       const int k_off = lane * 8;

                       float *s_ptr = ssm_state_slot + (static_cast<size_t>(hd) * v_dim + vi) * 128 + k_off;
                       const auto *s_v4 = reinterpret_cast<const sycl::float4 *>(s_ptr);
                       sycl::float4 s0 = s_v4[0];
                       sycl::float4 s1 = s_v4[1];

                       const float neg_exp_a = -sycl::exp(a_log[hd]);
                       const float dtb = dt_bias[hd];

                       for (int t = 0; t < rows; ++t) {
                         const bf16 *tok = qkv_silu + static_cast<size_t>(t) * total_ch;
                         const float *db = decay_beta + static_cast<size_t>(t) * db_stride;
                         const float dec_in = static_cast<float>(static_cast<bf16>(db[hd]));
                         const float decay = sycl::exp(neg_exp_a * softplus_f32(dec_in + dtb));
                         s0 *= decay;
                         s1 *= decay;

                         for (int p = 0; p < n_hh; ++p) {
                           const bf16 *kp = tok + q_ch + (static_cast<size_t>(hd) * n_hh + p) * 128 + k_off;
                           sycl::float4 k0(static_cast<float>(kp[0]), static_cast<float>(kp[1]),
                                           static_cast<float>(kp[2]), static_cast<float>(kp[3]));
                           sycl::float4 k1(static_cast<float>(kp[4]), static_cast<float>(kp[5]),
                                           static_cast<float>(kp[6]), static_cast<float>(kp[7]));
                           const float k2_loc = sycl::dot(k0, k0) + sycl::dot(k1, k1);
                           const float k2 = sycl::reduce_over_group(sg, k2_loc, sycl::plus<float>());
                           const float inv_k = sycl::rsqrt(k2 + 1e-6f);
                           k0 *= inv_k;
                           k1 *= inv_k;

                           const float vp_loc = sycl::dot(s0, k0) + sycl::dot(s1, k1);
                           const float v_pred = sycl::reduce_over_group(sg, vp_loc, sycl::plus<float>());
                           const bf16 *vp = tok + q_ch + k_ch + (static_cast<size_t>(hd) * n_hh + p) * v_dim;
                           const float beta_logit = static_cast<float>(static_cast<bf16>(db[local_heads + hd * n_hh + p]));
                           const float beta = 1.0f / (1.0f + sycl::exp(-beta_logit));
                           const float delta = beta * (static_cast<float>(vp[vi]) - v_pred);
                           s0 += delta * k0;
                           s1 += delta * k1;
                         }

                         const bf16 *qp = tok + static_cast<size_t>(hd) * 128 + k_off;
                         sycl::float4 q0(static_cast<float>(qp[0]), static_cast<float>(qp[1]),
                                         static_cast<float>(qp[2]), static_cast<float>(qp[3]));
                         sycl::float4 q1(static_cast<float>(qp[4]), static_cast<float>(qp[5]),
                                         static_cast<float>(qp[6]), static_cast<float>(qp[7]));
                         const float q2_loc = sycl::dot(q0, q0) + sycl::dot(q1, q1);
                         const float q2 = sycl::reduce_over_group(sg, q2_loc, sycl::plus<float>());
                         const float inv_q = sycl::rsqrt(q2 + 1e-6f) * q_scale;
                         const float o_loc = (sycl::dot(s0, q0) + sycl::dot(s1, q1)) * inv_q;
                         const float o_val = sycl::reduce_over_group(sg, o_loc, sycl::plus<float>());
                         if (lane == 0) {
                           out[(static_cast<size_t>(t) * local_heads + hd) * v_dim + vi] = static_cast<bf16>(o_val);
                         }
                       }

                       auto *s_out = reinterpret_cast<sycl::float4 *>(s_ptr);
                       s_out[0] = s0;
                       s_out[1] = s1;
                     });
    });
  }

  // Generic fallback for non-128 k_dim.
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

  // Register-resident fast path (k_dim == 128, v_dim % 8 == 0):
  // 96 work-groups (batch=1) or 384 (batch=4), zero SLM, zero WG barriers, coalesced float4 R/W.
  if (k_dim == 128 && (v_dim % 8) == 0) {
    constexpr int kSg = 16;
    constexpr int kVBlock = 8;
    constexpr int kWg = kSg * kVBlock;  // 128
    const int v_blocks = v_dim / kVBlock;
    const size_t n_wgs = static_cast<size_t>(batch) * local_heads * v_blocks;
    return q.submit([&](sycl::handler &h) {
      h.parallel_for(sycl::nd_range<1>(n_wgs * kWg, kWg),
                     [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kSg)]] {
                       const int wg = static_cast<int>(it.get_group(0));
                       const int vb = wg % v_blocks;
                       const int bhd = wg / v_blocks;
                       const int b = bhd / local_heads;
                       const int hd = bhd % local_heads;
                       auto sg = it.get_sub_group();
                       const int sg_id = static_cast<int>(sg.get_group_linear_id());
                       const int lane = static_cast<int>(sg.get_local_linear_id());
                       const int vi = vb * kVBlock + sg_id;
                       const int k_off = lane * 8;

                       const int slot = slot_ids[b];
                       float *s_ptr = ssm_state_all + static_cast<size_t>(slot) * slot_state_elems +
                                      (static_cast<size_t>(hd) * v_dim + vi) * 128 + k_off;
                       const auto *s_v4 = reinterpret_cast<const sycl::float4 *>(s_ptr);
                       sycl::float4 s0 = s_v4[0];
                       sycl::float4 s1 = s_v4[1];

                       const bf16 *tok = qkv_silu + static_cast<size_t>(b) * total_ch;
                       const float *db = decay_beta + static_cast<size_t>(b) * db_stride;
                       const float dec_in = static_cast<float>(static_cast<bf16>(db[hd]));
                       const float decay = sycl::exp(-sycl::exp(a_log[hd]) * softplus_f32(dec_in + dt_bias[hd]));
                       s0 *= decay;
                       s1 *= decay;

                       for (int p = 0; p < n_hh; ++p) {
                         const bf16 *kp = tok + q_ch + (static_cast<size_t>(hd) * n_hh + p) * 128 + k_off;
                         sycl::float4 k0(static_cast<float>(kp[0]), static_cast<float>(kp[1]),
                                         static_cast<float>(kp[2]), static_cast<float>(kp[3]));
                         sycl::float4 k1(static_cast<float>(kp[4]), static_cast<float>(kp[5]),
                                         static_cast<float>(kp[6]), static_cast<float>(kp[7]));
                         const float k2_loc = sycl::dot(k0, k0) + sycl::dot(k1, k1);
                         const float k2 = sycl::reduce_over_group(sg, k2_loc, sycl::plus<float>());
                         const float inv_k = sycl::rsqrt(k2 + 1e-6f);
                         k0 *= inv_k;
                         k1 *= inv_k;

                         const float vp_loc = sycl::dot(s0, k0) + sycl::dot(s1, k1);
                         const float v_pred = sycl::reduce_over_group(sg, vp_loc, sycl::plus<float>());
                         const bf16 *vp = tok + q_ch + k_ch + (static_cast<size_t>(hd) * n_hh + p) * v_dim;
                         const float beta_logit = static_cast<float>(static_cast<bf16>(db[local_heads + hd * n_hh + p]));
                         const float beta = 1.0f / (1.0f + sycl::exp(-beta_logit));
                         const float delta = beta * (static_cast<float>(vp[vi]) - v_pred);
                         s0 += delta * k0;
                         s1 += delta * k1;
                       }

                       const bf16 *qp = tok + static_cast<size_t>(hd) * 128 + k_off;
                       sycl::float4 q0(static_cast<float>(qp[0]), static_cast<float>(qp[1]),
                                       static_cast<float>(qp[2]), static_cast<float>(qp[3]));
                       sycl::float4 q1(static_cast<float>(qp[4]), static_cast<float>(qp[5]),
                                       static_cast<float>(qp[6]), static_cast<float>(qp[7]));
                       const float q2_loc = sycl::dot(q0, q0) + sycl::dot(q1, q1);
                       const float q2 = sycl::reduce_over_group(sg, q2_loc, sycl::plus<float>());
                       const float inv_q = sycl::rsqrt(q2 + 1e-6f) * q_scale;
                       const float o_loc = (sycl::dot(s0, q0) + sycl::dot(s1, q1)) * inv_q;
                       const float o_val = sycl::reduce_over_group(sg, o_loc, sycl::plus<float>());
                       if (lane == 0) {
                         out[(static_cast<size_t>(b) * local_heads + hd) * v_dim + vi] = static_cast<bf16>(o_val);
                       }

                       auto *s_out = reinterpret_cast<sycl::float4 *>(s_ptr);
                       s_out[0] = s0;
                       s_out[1] = s1;
                     });
    });
  }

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

// ---- Latent Shortcut MoE (Sigmoid Routing + ESIMD MXFP4 W1/W2) -------------------------------------

sycl::event moe_route_sigmoid(sycl::queue &q, int rows, int num_experts, int topk, float routed_scale,
                              const float *logits, const float *bias,
                              int32_t *topk_ids, float *topk_weights) {
  // Parallel 256-thread (16 sub-groups of 16) top-k selection per row.
  // Eliminates the serial lid==0 10*512 loop (~250 us/layer -> ~3 us/layer).
  constexpr int kSg = 16;
  constexpr int kWg = 256;
  constexpr int kNumSg = kWg / kSg;  // 16
  return q.submit([&](sycl::handler &h) {
    sycl::local_accessor<float, 1> sg_val(kNumSg, h);
    sycl::local_accessor<int32_t, 1> sg_idx(kNumSg, h);
    sycl::local_accessor<float, 1> sg_sc(kNumSg, h);
    sycl::local_accessor<int32_t, 1> win_e(1, h);
    sycl::local_accessor<float, 1> out_w(32, h);
    h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(rows) * kWg, kWg),
                   [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kSg)]] {
                     const int r = static_cast<int>(it.get_group(0));
                     const int lid = static_cast<int>(it.get_local_id(0));
                     auto g = it.get_group();
                     auto sg = it.get_sub_group();
                     const int sg_id = static_cast<int>(sg.get_group_linear_id());
                     const int lane = static_cast<int>(sg.get_local_linear_id());
                     const float *row_l = logits + static_cast<size_t>(r) * num_experts;

                     // Each of 256 threads holds up to 4 experts in registers (covers num_experts <= 1024; NemoChonk = 512).
                     constexpr int kMaxPerThr = 4;
                     float sc_reg[kMaxPerThr];
                     float key_reg[kMaxPerThr];
                     int32_t id_reg[kMaxPerThr];
                     int n_mine = 0;
                     for (int e = lid; e < num_experts && n_mine < kMaxPerThr; e += kWg) {
                       const float sc = 1.0f / (1.0f + sycl::exp(-row_l[e]));
                       sc_reg[n_mine] = sc;
                       key_reg[n_mine] = sc + bias[e];
                       id_reg[n_mine] = e;
                       ++n_mine;
                     }

                     int32_t *ids = topk_ids + static_cast<size_t>(r) * topk;
                     float *wts = topk_weights + static_cast<size_t>(r) * topk;
                     float sum_w = 0.0f;

                     for (int k = 0; k < topk; ++k) {
                       float best_k = -1e30f;
                       int32_t best_e = num_experts;
                       float best_sc = 0.0f;
                       for (int j = 0; j < n_mine; ++j) {
                         if (key_reg[j] > best_k) {
                           best_k = key_reg[j];
                           best_e = id_reg[j];
                           best_sc = sc_reg[j];
                         }
                       }
                       const float smax = sycl::reduce_over_group(sg, best_k, sycl::maximum<float>());
                       const int32_t sidx = sycl::reduce_over_group(
                           sg, (best_k == smax) ? best_e : num_experts, sycl::minimum<int32_t>());
                       const float ssc = sycl::reduce_over_group(
                           sg, (best_e == sidx) ? best_sc : 0.0f, sycl::plus<float>());
                       if (lane == 0) {
                         sg_val[sg_id] = smax;
                         sg_idx[sg_id] = sidx;
                         sg_sc[sg_id] = ssc;
                       }
                       sycl::group_barrier(g);

                       if (sg_id == 0) {
                         const float v = sg_val[lane];
                         const int32_t ix = sg_idx[lane];
                         const float scv = sg_sc[lane];
                         const float gmax = sycl::reduce_over_group(sg, v, sycl::maximum<float>());
                         const int32_t gidx = sycl::reduce_over_group(
                             sg, (v == gmax) ? ix : num_experts, sycl::minimum<int32_t>());
                         const float gsc = sycl::reduce_over_group(
                             sg, (ix == gidx) ? scv : 0.0f, sycl::plus<float>());
                         if (lane == 0) {
                           win_e[0] = gidx;
                           ids[k] = gidx;
                           out_w[k] = gsc;
                           sum_w += gsc;
                         }
                       }
                       sycl::group_barrier(g);
                       const int32_t chosen = win_e[0];
                       for (int j = 0; j < n_mine; ++j) {
                         if (id_reg[j] == chosen) key_reg[j] = -1e30f;
                       }
                     }
                     if (lid == 0) {
                       const float inv = sum_w > 0.0f ? (routed_scale / sum_w) : 0.0f;
                       for (int k = 0; k < topk; ++k) wts[k] = out_w[k] * inv;
                     }
                   });
  });
}

sycl::event moe_build_tiles(sycl::queue &q, int rows, int topk, int num_experts,
                            const int32_t *topk_ids, const MoeTileScratch &ts) {
  constexpr int kWg = 256;
  const int total_pairs = rows * topk;
  int32_t *num_tiles_out = ts.num_tiles;
  int32_t *tile_exp = ts.tile_exp;
  int32_t *tile_cnt = ts.tile_cnt;
  int32_t *tile_r = ts.tile_r;
  int32_t *tile_k = ts.tile_k;

  return q.submit([&](sycl::handler &h) {
    sycl::local_accessor<int32_t, 1> counts(static_cast<size_t>(num_experts), h);
    sycl::local_accessor<int32_t, 1> tile_base(static_cast<size_t>(num_experts), h);
    sycl::local_accessor<int32_t, 1> write_pos(static_cast<size_t>(num_experts), h);
    h.parallel_for(sycl::nd_range<1>(kWg, kWg), [=](sycl::nd_item<1> it) {
      const int lid = static_cast<int>(it.get_local_id(0));
      auto g = it.get_group();

      for (int e = lid; e < num_experts; e += kWg) {
        counts[e] = 0;
        write_pos[e] = 0;
      }
      sycl::group_barrier(g);

      for (int i = lid; i < total_pairs; i += kWg) {
        const int e = topk_ids[i];
        sycl::atomic_ref<int32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                         sycl::access::address_space::local_space>
            aref(counts[e]);
        aref.fetch_add(1);
      }
      sycl::group_barrier(g);

      if (lid == 0) {
        int32_t tcur = 0;
        for (int e = 0; e < num_experts; ++e) {
          tile_base[e] = tcur;
          const int32_t c = counts[e];
          if (c > 0) {
            const int32_t nt = (c + 7) >> 3;
            for (int lt = 0; lt < nt; ++lt) {
              const int32_t tid = tcur + lt;
              tile_exp[tid] = e;
              const int32_t rem = c - (lt << 3);
              tile_cnt[tid] = rem < 8 ? rem : 8;
            }
            tcur += nt;
          }
        }
        *num_tiles_out = tcur;
      }
      sycl::group_barrier(g);

      for (int i = lid; i < total_pairs; i += kWg) {
        const int e = topk_ids[i];
        sycl::atomic_ref<int32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                         sycl::access::address_space::local_space>
            aref(write_pos[e]);
        const int32_t pos = aref.fetch_add(1);
        const int32_t tid = tile_base[e] + (pos >> 3);
        const int32_t slot = pos & 7;
        tile_r[tid * 8 + slot] = i / topk;
        tile_k[tid * 8 + slot] = i % topk;
      }
    });
  });
}

namespace {

template <int KS>
sycl::event launch_w2_decode_dpas(sycl::queue &q, int rows, int topk, int inter_local, int latent,
                                  const bf16 *h_in, const int32_t *topk_ids, const float *topk_weights,
                                  const uint8_t *w2_data, const uint8_t *w2_scale, float *z_part) {
  const int n_tiles = latent / 16;     // 48
  const int k_blks = inter_local / 32;  // 64
  const size_t exp_d_bytes = static_cast<size_t>(n_tiles) * k_blks * 256;
  const size_t exp_s_bytes = static_cast<size_t>(n_tiles) * k_blks * 16;
  const size_t n_wgs = static_cast<size_t>(rows) * n_tiles;
  const int wg_sz = topk * KS;  // 40 (BS=1), 20 (BS=2), 10 (BS=4)

  return q.submit([&](sycl::handler &h) {
    h.parallel_for(sycl::nd_range<1>(n_wgs * static_cast<size_t>(wg_sz), static_cast<size_t>(wg_sz)),
                   [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                     esimd::slm_init<64 * 16 * sizeof(float)>();
                     const size_t wg = it.get_group(0);
                     const int lid = static_cast<int>(it.get_local_id(0));
                     const int k = lid / KS;
                     const int part = lid % KS;
                     const int t = static_cast<int>(wg % static_cast<size_t>(n_tiles));
                     const int r = static_cast<int>(wg / static_cast<size_t>(n_tiles));

                     const size_t rk = static_cast<size_t>(r) * topk + k;
                     const int e = topk_ids[rk];
                     const float wt = topk_weights[rk];

                     const uint8_t *wd = w2_data + static_cast<size_t>(e) * exp_d_bytes +
                                         static_cast<size_t>(t) * k_blks * 256;
                     const uint8_t *ws = w2_scale + static_cast<size_t>(e) * exp_s_bytes +
                                         static_cast<size_t>(t) * k_blks * 16;
                     const bf16 *h_row = h_in + rk * inter_local;

                     const int b0 = part * k_blks / KS;
                     const int b1 = (part + 1) * k_blks / KS;

                     esimd::simd<float, 16> acc(0.0f);
                     for (int blk = b0; blk < b1; ++blk) {
                       if (blk + 1 < b1) {
                         esimd::prefetch<uint32_t, 64>(
                             reinterpret_cast<const uint32_t *>(wd + static_cast<size_t>(blk + 1) * 256), kPastL2);
                       }
                       const esimd::simd<uint8_t, 128> raw0 =
                           esimd::block_load<uint8_t, 128>(wd + static_cast<size_t>(blk) * 256, kPastL2);
                       const esimd::simd<uint8_t, 128> raw1 =
                           esimd::block_load<uint8_t, 128>(wd + static_cast<size_t>(blk) * 256 + 128, kPastL2);
                       esimd::simd<bf16, 32> a32 = esimd::block_load<bf16, 32>(h_row + blk * 32);

                       esimd::simd<float, 16> blk_acc(0.0f);
                       blk_acc = xmx::dpas<8, 1, float, float, bf16, bf16>(
                           blk_acc, mxfp4_vnni_call(raw0), a32.select<16, 1>(0).read());
                       blk_acc = xmx::dpas<8, 1, float, float, bf16, bf16>(
                           blk_acc, mxfp4_vnni_call(raw1), a32.select<16, 1>(16).read());
                       acc += blk_acc * e8m0_scales16(ws + static_cast<size_t>(blk) * 16);
                     }

                     esimd::slm_block_store<float, 16>(static_cast<uint32_t>(lid * 16 * sizeof(float)), acc * wt);
                     esimd::barrier();
                     if (lid == 0) {
                       esimd::simd<float, 16> sum(0.0f);
                       for (int j = 0; j < wg_sz; ++j) {
                         sum += esimd::slm_block_load<float, 16>(static_cast<uint32_t>(j * 16 * sizeof(float)));
                       }
                       sum.copy_to(z_part + static_cast<size_t>(r) * latent + t * 16);
                     }
                   });
  });
}

}  // namespace

sycl::event moe_mxfp4_w1_act(sycl::queue &q, int rows, int topk, int inter_local, int latent, float clamp_scale,
                             const bf16 *z_in, const int32_t *topk_ids,
                             const uint8_t *w1_data, const uint8_t *w1_scale,
                             bf16 *h_out, const MoeTileScratch *ts, int num_experts) {
  const int n_tiles = inter_local / 16;  // 128
  const int k_blks = latent / 32;        // 24
  const size_t exp_d_bytes = static_cast<size_t>(n_tiles) * k_blks * 256;
  const size_t exp_s_bytes = static_cast<size_t>(n_tiles) * k_blks * 16;

  // Grouped-expert M=8 XMX DPAS prefill path: reads each active expert tile ONCE per <= 8 tokens.
  if (ts != nullptr && rows > 8) {
    const int max_tiles = std::min(num_experts, rows * topk) + (rows * topk) / 8;
    constexpr int kWg = 16;
    const int32_t *num_tiles = ts->num_tiles;
    const int32_t *tile_exp = ts->tile_exp;
    const int32_t *tile_cnt = ts->tile_cnt;
    const int32_t *tile_r = ts->tile_r;
    const int32_t *tile_k = ts->tile_k;

    return q.submit([&](sycl::handler &h) {
      h.parallel_for(
          sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(max_tiles), static_cast<size_t>(n_tiles)),
                            sycl::range<2>(1, kWg)),
          [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
            const int tid = static_cast<int>(it.get_group(0));
            if (tid >= *num_tiles) return;
            const int t = static_cast<int>(it.get_global_id(1));
            const int e = tile_exp[tid];
            const int cnt = tile_cnt[tid];

            int r_idx[8];
            int k_idx[8];
#pragma unroll
            for (int m = 0; m < 8; ++m) {
              const int mm = m < cnt ? m : (cnt - 1);
              r_idx[m] = tile_r[tid * 8 + mm];
              k_idx[m] = tile_k[tid * 8 + mm];
            }

            const uint8_t *wd = w1_data + static_cast<size_t>(e) * exp_d_bytes + static_cast<size_t>(t) * k_blks * 256;
            const uint8_t *ws = w1_scale + static_cast<size_t>(e) * exp_s_bytes + static_cast<size_t>(t) * k_blks * 16;

            esimd::simd<float, 8 * 16> acc(0.0f);
            for (int blk = 0; blk < k_blks; ++blk) {
              if (blk + 1 < k_blks) {
                esimd::prefetch<uint32_t, 64>(
                    reinterpret_cast<const uint32_t *>(wd + static_cast<size_t>(blk + 1) * 256), kPastL2);
              }
              const esimd::simd<uint8_t, 128> raw0 =
                  esimd::block_load<uint8_t, 128>(wd + static_cast<size_t>(blk) * 256, kPastL2);
              const esimd::simd<uint8_t, 128> raw1 =
                  esimd::block_load<uint8_t, 128>(wd + static_cast<size_t>(blk) * 256 + 128, kPastL2);

              esimd::simd<bf16, 8 * 16> a0, a1;
#pragma unroll
              for (int m = 0; m < 8; ++m) {
                esimd::simd<bf16, 32> x32 =
                    esimd::block_load<bf16, 32>(z_in + static_cast<size_t>(r_idx[m]) * latent + blk * 32);
                a0.select<16, 1>(m * 16) = x32.select<16, 1>(0);
                a1.select<16, 1>(m * 16) = x32.select<16, 1>(16);
              }

              esimd::simd<float, 8 * 16> blk_acc(0.0f);
              blk_acc = xmx::dpas<8, 8, float, float, bf16, bf16>(blk_acc, mxfp4_vnni_call(raw0), a0);
              blk_acc = xmx::dpas<8, 8, float, float, bf16, bf16>(blk_acc, mxfp4_vnni_call(raw1), a1);
              const esimd::simd<float, 16> sv = e8m0_scales16(ws + static_cast<size_t>(blk) * 16);
#pragma unroll
              for (int m = 0; m < 8; ++m) {
                acc.select<16, 1>(m * 16) += blk_acc.select<16, 1>(m * 16) * sv;
              }
            }

            for (int m = 0; m < cnt; ++m) {
              const esimd::simd<bf16, 16> out16 =
                  esimd_clamped_relu2_v16(acc.select<16, 1>(m * 16).read(), clamp_scale);
              const size_t out_off = (static_cast<size_t>(r_idx[m]) * topk + k_idx[m]) * inter_local + t * 16;
              out16.copy_to(h_out + out_off);
            }
          });
    });
  }

  // Decode M=1 XMX DPAS path: 1 ESIMD thread per (r, k, 16-col tile) -> 1,280 threads at BS=1 (1 wave on B70!).
  constexpr int kWg = 16;
  const size_t total_tiles = static_cast<size_t>(rows) * topk * n_tiles;
  return q.submit([&](sycl::handler &h) {
    h.parallel_for(sycl::nd_range<1>(total_tiles, kWg), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
      const size_t gid = it.get_global_linear_id();
      const int t = static_cast<int>(gid % static_cast<size_t>(n_tiles));
      const size_t rk = gid / static_cast<size_t>(n_tiles);
      const int r = static_cast<int>(rk / static_cast<size_t>(topk));
      const int e = topk_ids[rk];

      const uint8_t *wd = w1_data + static_cast<size_t>(e) * exp_d_bytes + static_cast<size_t>(t) * k_blks * 256;
      const uint8_t *ws = w1_scale + static_cast<size_t>(e) * exp_s_bytes + static_cast<size_t>(t) * k_blks * 16;
      const bf16 *x_row = z_in + static_cast<size_t>(r) * latent;

      esimd::simd<float, 16> acc(0.0f);
      for (int blk = 0; blk < k_blks; ++blk) {
        if (blk + 1 < k_blks) {
          esimd::prefetch<uint32_t, 64>(
              reinterpret_cast<const uint32_t *>(wd + static_cast<size_t>(blk + 1) * 256), kPastL2);
        }
        const esimd::simd<uint8_t, 128> raw0 =
            esimd::block_load<uint8_t, 128>(wd + static_cast<size_t>(blk) * 256, kPastL2);
        const esimd::simd<uint8_t, 128> raw1 =
            esimd::block_load<uint8_t, 128>(wd + static_cast<size_t>(blk) * 256 + 128, kPastL2);
        esimd::simd<bf16, 32> a32 = esimd::block_load<bf16, 32>(x_row + blk * 32);

        esimd::simd<float, 16> blk_acc(0.0f);
        blk_acc = xmx::dpas<8, 1, float, float, bf16, bf16>(
            blk_acc, mxfp4_vnni_call(raw0), a32.select<16, 1>(0).read());
        blk_acc = xmx::dpas<8, 1, float, float, bf16, bf16>(
            blk_acc, mxfp4_vnni_call(raw1), a32.select<16, 1>(16).read());
        acc += blk_acc * e8m0_scales16(ws + static_cast<size_t>(blk) * 16);
      }

      const esimd::simd<bf16, 16> out16 = esimd_clamped_relu2_v16(acc, clamp_scale);
      out16.copy_to(h_out + rk * inter_local + t * 16);
    });
  });
}

sycl::event moe_mxfp4_w2_accum(sycl::queue &q, int rows, int topk, int inter_local, int latent,
                               const bf16 *h_in, const int32_t *topk_ids, const float *topk_weights,
                               const uint8_t *w2_data, const uint8_t *w2_scale,
                               float *z_part, const MoeTileScratch *ts, int num_experts) {
  const int n_tiles = latent / 16;      // 48
  const int k_blks = inter_local / 32;  // 64
  const size_t exp_d_bytes = static_cast<size_t>(n_tiles) * k_blks * 256;
  const size_t exp_s_bytes = static_cast<size_t>(n_tiles) * k_blks * 16;

  // Grouped-expert M=8 XMX DPAS prefill path + deterministic k-order reduction.
  if (ts != nullptr && rows > 8) {
    const int max_tiles = std::min(num_experts, rows * topk) + (rows * topk) / 8;
    constexpr int kWg = 16;
    const int32_t *num_tiles = ts->num_tiles;
    const int32_t *tile_exp = ts->tile_exp;
    const int32_t *tile_cnt = ts->tile_cnt;
    const int32_t *tile_r = ts->tile_r;
    const int32_t *tile_k = ts->tile_k;
    float *z_exp = ts->z_exp;

    q.submit([&](sycl::handler &h) {
      h.parallel_for(
          sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(max_tiles), static_cast<size_t>(n_tiles)),
                            sycl::range<2>(1, kWg)),
          [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
            const int tid = static_cast<int>(it.get_group(0));
            if (tid >= *num_tiles) return;
            const int t = static_cast<int>(it.get_global_id(1));
            const int e = tile_exp[tid];
            const int cnt = tile_cnt[tid];

            size_t rk_idx[8];
            float wt_arr[8];
#pragma unroll
            for (int m = 0; m < 8; ++m) {
              const int mm = m < cnt ? m : (cnt - 1);
              const size_t rk = static_cast<size_t>(tile_r[tid * 8 + mm]) * topk + tile_k[tid * 8 + mm];
              rk_idx[m] = rk;
              wt_arr[m] = topk_weights[rk];
            }

            const uint8_t *wd = w2_data + static_cast<size_t>(e) * exp_d_bytes + static_cast<size_t>(t) * k_blks * 256;
            const uint8_t *ws = w2_scale + static_cast<size_t>(e) * exp_s_bytes + static_cast<size_t>(t) * k_blks * 16;

            esimd::simd<float, 8 * 16> acc(0.0f);
            for (int blk = 0; blk < k_blks; ++blk) {
              if (blk + 1 < k_blks) {
                esimd::prefetch<uint32_t, 64>(
                    reinterpret_cast<const uint32_t *>(wd + static_cast<size_t>(blk + 1) * 256), kPastL2);
              }
              const esimd::simd<uint8_t, 128> raw0 =
                  esimd::block_load<uint8_t, 128>(wd + static_cast<size_t>(blk) * 256, kPastL2);
              const esimd::simd<uint8_t, 128> raw1 =
                  esimd::block_load<uint8_t, 128>(wd + static_cast<size_t>(blk) * 256 + 128, kPastL2);

              esimd::simd<bf16, 8 * 16> a0, a1;
#pragma unroll
              for (int m = 0; m < 8; ++m) {
                esimd::simd<bf16, 32> h32 =
                    esimd::block_load<bf16, 32>(h_in + rk_idx[m] * inter_local + blk * 32);
                a0.select<16, 1>(m * 16) = h32.select<16, 1>(0);
                a1.select<16, 1>(m * 16) = h32.select<16, 1>(16);
              }

              esimd::simd<float, 8 * 16> blk_acc(0.0f);
              blk_acc = xmx::dpas<8, 8, float, float, bf16, bf16>(blk_acc, mxfp4_vnni_call(raw0), a0);
              blk_acc = xmx::dpas<8, 8, float, float, bf16, bf16>(blk_acc, mxfp4_vnni_call(raw1), a1);
              const esimd::simd<float, 16> sv = e8m0_scales16(ws + static_cast<size_t>(blk) * 16);
#pragma unroll
              for (int m = 0; m < 8; ++m) {
                acc.select<16, 1>(m * 16) += blk_acc.select<16, 1>(m * 16) * sv;
              }
            }

            for (int m = 0; m < cnt; ++m) {
              const esimd::simd<float, 16> out16 = acc.select<16, 1>(m * 16).read() * wt_arr[m];
              out16.copy_to(z_exp + rk_idx[m] * latent + t * 16);
            }
          });
    });

    return q.parallel_for(sycl::range<2>(static_cast<size_t>(rows), static_cast<size_t>(latent)),
                          [=](sycl::id<2> idx) {
                            const int r = static_cast<int>(idx[0]);
                            const int d = static_cast<int>(idx[1]);
                            float sum = 0.0f;
                            const size_t base = static_cast<size_t>(r) * topk;
                            for (int k = 0; k < topk; ++k) {
                              sum += z_exp[(base + k) * latent + d];
                            }
                            z_part[static_cast<size_t>(r) * latent + d] = sum;
                          });
  }

  // Decode M=1 XMX DPAS with adaptive kSplit (1,920 hardware threads for BS=1, BS=2, BS=4!).
  if (rows == 1 && topk * 4 <= 64) {
    return launch_w2_decode_dpas<4>(q, rows, topk, inter_local, latent, h_in, topk_ids, topk_weights,
                                    w2_data, w2_scale, z_part);
  }
  if (rows <= 2 && topk * 2 <= 64) {
    return launch_w2_decode_dpas<2>(q, rows, topk, inter_local, latent, h_in, topk_ids, topk_weights,
                                    w2_data, w2_scale, z_part);
  }
  return launch_w2_decode_dpas<1>(q, rows, topk, inter_local, latent, h_in, topk_ids, topk_weights,
                                  w2_data, w2_scale, z_part);
}

}  // namespace xenithium::arch::nemochonk
