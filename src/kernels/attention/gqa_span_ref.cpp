// See gqa_span_ref.hpp.
#include <cmath>
#include <vector>

#include "xenithium/kernels/attention/gqa_span_ref.hpp"
#include "xenithium/kernels/pack.hpp"

namespace xenithium::kernels {

namespace {
float round_bf16(double v) { return bf16_value(bf16_bits(static_cast<float>(v))); }

// One head: bf16(gain x bf16(x) / rms), then the rotary at `pos` (rope_dims 0: none).
void norm_head(const float *x, int hd, double eps, const float *gain, int rope_dims, double theta, int pos, float *out) {
  std::vector<double> y(static_cast<size_t>(hd));
  double ss = 0;
  for (int i = 0; i < hd; ++i) y[static_cast<size_t>(i)] = round_bf16(x[i]), ss += y[static_cast<size_t>(i)] * y[static_cast<size_t>(i)];
  const double rs = 1.0 / std::sqrt(ss / hd + eps);
  for (int i = 0; i < hd; ++i) y[static_cast<size_t>(i)] = round_bf16(y[static_cast<size_t>(i)] * rs * (gain ? gain[i] : 1.f));
  const int h = hd / 2;
  for (int i = 0; i < h; ++i) {
    const double a = y[static_cast<size_t>(i)], b = y[static_cast<size_t>(i + h)];
    if (i >= rope_dims) {
      out[i] = static_cast<float>(a), out[i + h] = static_cast<float>(b);
      continue;
    }
    const double th = pos * std::pow(theta, -2.0 * i / hd);
    out[i] = round_bf16(a * std::cos(th) - b * std::sin(th));
    out[i + h] = round_bf16(b * std::cos(th) + a * std::sin(th));
  }
}
}  // namespace

void span_rope_tables(double theta, int head_dim, int rope_dims, float *coarse, float *fine) {
  for (int p = 0; p < kRopeFine; ++p)
    for (int i = 0; i < rope_dims; ++i) {
      const double f = std::pow(theta, -2.0 * i / head_dim);
      float *c = coarse + (static_cast<size_t>(p) * rope_dims + i) * 2, *n = fine + (static_cast<size_t>(p) * rope_dims + i) * 2;
      c[0] = static_cast<float>(std::cos(f * p * kRopeFine)), c[1] = static_cast<float>(std::sin(f * p * kRopeFine));
      n[0] = static_cast<float>(std::cos(f * p)), n[1] = static_cast<float>(std::sin(f * p));
    }
}

void span_qkv_ref(const SpanShape &s, int pos, const float *qkv, bool v_from_k, const float *q_norm, const float *k_norm, double theta, float *q_out,
                  float *k_out, float *v_out) {
  const int hd = s.head_dim;
  for (int h = 0; h < s.q_heads; ++h) norm_head(qkv + h * hd, hd, s.eps, q_norm, s.rope_dims, theta, pos, q_out + h * hd);
  const float *k = qkv + s.q_dim(), *v = v_from_k ? k : k + s.kv_dim();
  for (int h = 0; h < s.kv_heads && k_out; ++h) {
    norm_head(k + h * hd, hd, s.eps, k_norm, s.rope_dims, theta, pos, k_out + h * hd);
    norm_head(v + h * hd, hd, s.eps, nullptr, 0, theta, pos, v_out + h * hd);
  }
}

void span_attend_ref(const SpanShape &s, int lo, int hi, const float *q_row, const float *k, const float *v, int64_t positions, double *out) {
  const int hd = s.head_dim;
  std::vector<double> sc(static_cast<size_t>(hi > lo ? hi - lo : 0));
  for (int h = 0; h < s.q_heads; ++h) {
    double *o = out + h * hd;
    for (int i = 0; i < hd; ++i) o[i] = 0;
    if (hi <= lo) continue;
    const float *kh = k + static_cast<int64_t>(h / s.group()) * positions * hd, *vh = v + static_cast<int64_t>(h / s.group()) * positions * hd;
    double m = -1e300, z = 0;
    for (int t = lo; t < hi; ++t) {
      double d = 0;
      for (int i = 0; i < hd; ++i) d += static_cast<double>(q_row[h * hd + i]) * kh[static_cast<int64_t>(t) * hd + i];
      sc[static_cast<size_t>(t - lo)] = d;
      m = d > m ? d : m;
    }
    for (double &d : sc) d = std::exp(d - m), z += d;
    for (int t = lo; t < hi; ++t) {
      const double w = round_bf16(sc[static_cast<size_t>(t - lo)]);
      for (int i = 0; i < hd; ++i) o[i] += w * vh[static_cast<int64_t>(t) * hd + i];
    }
    for (int i = 0; i < hd; ++i) o[i] /= z;
  }
}

}  // namespace xenithium::kernels
