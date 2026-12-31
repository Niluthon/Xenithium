// Xenithium · the span attention's shape, rotary tables and host references (gqa_span.hpp), without a device: double sums,
// bf16 at the kernels' rounding points.
#pragma once

#include <cstddef>
#include <cstdint>

namespace xenithium::kernels {

inline constexpr int kRopeFine = 512;   // the rotary tables: angle(p) = coarse[p / 512] + fine[p % 512]
inline constexpr int64_t kSpanMaxPos = static_cast<int64_t>(kRopeFine) * kRopeFine;

struct SpanShape {
  int q_heads = 0, kv_heads = 0, head_dim = 0;
  int rope_dims = 0;
  float eps = 0;
  int group() const { return q_heads / kv_heads; }
  int q_dim() const { return q_heads * head_dim; }
  int kv_dim() const { return kv_heads * head_dim; }
  // head_dim 256 with q heads per kv head a multiple of 2, or 512 with a multiple of 4
  bool valid() const {
    return kv_heads > 0 && q_heads % kv_heads == 0 && rope_dims >= 1 && rope_dims <= head_dim / 2 &&
           ((head_dim == 256 && group() % 2 == 0) || (head_dim == 512 && group() % 4 == 0));
  }
};

// The rotary's angles as (cos, sin) pairs, fp32 [kRopeFine][rope_dims][2] each, from double precision on the host.
inline constexpr size_t span_rope_floats(int rope_dims) { return static_cast<size_t>(kRopeFine) * static_cast<size_t>(rope_dims) * 2; }
void span_rope_tables(double theta, int head_dim, int rope_dims, float *coarse, float *fine);

// The KV as plain arrays [kv_heads][positions][head_dim] of bf16 values.
void span_qkv_ref(const SpanShape &s, int pos, const float *qkv, bool v_from_k, const float *q_norm, const float *k_norm, double theta, float *q_out,
                  float *k_out, float *v_out);
void span_attend_ref(const SpanShape &s, int lo, int hi, const float *q_row, const float *k, const float *v, int64_t positions, double *out);

}  // namespace xenithium::kernels
