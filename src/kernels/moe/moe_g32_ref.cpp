// See xenithium/kernels/moe/moe_g32_ref.hpp.
#include "xenithium/kernels/moe/moe_g32_ref.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

#include "xenithium/kernels/pack.hpp"

namespace xenithium::kernels {

MoeG32Shape moe_g32_shape(int hidden, int inter) {
  if (hidden % 128 || inter % 32 || inter % 16) throw std::invalid_argument("moe_g32_shape: hidden a multiple of 128, inter of 32");
  MoeG32Shape s;
  s.hidden = hidden, s.inter = inter, s.down_k = (inter + 127) / 128 * 128;
  const size_t H = static_cast<size_t>(hidden), I = static_cast<size_t>(inter), K = static_cast<size_t>(s.down_k);
  s.gu_s = 2 * I * H / 2;
  s.dn_w = s.gu_s + 2 * I * (H / 32) * 2;
  s.dn_w = (s.dn_w + 1023) / 1024 * 1024;  // code blocks sit on 1 KiB
  s.dn_s = s.dn_w + H * K / 2;
  s.bytes = (s.dn_s + H * (K / 32) * 2 + 1023) / 1024 * 1024;
  return s;
}

void moe_g32_pack(const MoeG32Shape &s, const MoeG32Src &src, uint8_t *blob) {
  const int H = s.hidden, I = s.inter, K = s.down_k, all = src.inter, at = src.first;
  if (at < 0 || at % 32 || at + I > all) throw std::invalid_argument("moe_g32_pack: the part");
  std::vector<uint32_t> w(static_cast<size_t>(2 * I) * (H / 8));
  const ptrdiff_t row0 = static_cast<ptrdiff_t>(at) * (H / 8);
  std::copy_n(src.gate + row0, w.size() / 2, w.begin());
  std::copy_n(src.up + row0, w.size() / 2, w.begin() + static_cast<ptrdiff_t>(w.size() / 2));
  pack_w4_ct_rows(w.data(), 2 * I, H, 0, 2 * I, blob);
  auto *gs = reinterpret_cast<uint16_t *>(blob + s.gu_s);
  for (int g = 0; g < H / 32; ++g)
    for (int c = 0; c < 2 * I; ++c)
      gs[static_cast<size_t>(g) * (2 * I) + c] = c < I ? src.gate_s[(at + c) * (H / 32) + g] : src.up_s[(at + c - I) * (H / 32) + g];
  // down: k padded with code 8 (weight 0) and scale 0
  std::vector<uint32_t> d(static_cast<size_t>(H) * (K / 8), 0x88888888u);
  for (int c = 0; c < H; ++c) std::copy_n(src.down + static_cast<size_t>(c) * (all / 8) + at / 8, I / 8, d.begin() + static_cast<ptrdiff_t>(c) * (K / 8));
  pack_w4_ct_rows(d.data(), H, K, 0, H, blob + s.dn_w);
  auto *ds = reinterpret_cast<uint16_t *>(blob + s.dn_s);
  for (int g = 0; g < K / 32; ++g)
    for (int c = 0; c < H; ++c) ds[static_cast<size_t>(g) * H + c] = g < I / 32 ? src.down_s[c * (all / 32) + at / 32 + g] : 0;
}

void MoeG32Segments::build(int rows, const int32_t *ids) {
  std::vector<int32_t> count(kMoeG32Experts + 1, 0);
  const size_t all = static_cast<size_t>(rows) * kMoeG32Topk;
  for (size_t i = 0; i < all; ++i) {
    if (ids[i] < 0 || ids[i] >= kMoeG32Experts) throw std::runtime_error("moe_g32 segments: a routed id out of range");
    ++count[static_cast<size_t>(ids[i])];
  }
  expert.clear();
  std::vector<int32_t> next(kMoeG32Experts, 0);
  for (int e = 0; e < kMoeG32Experts; ++e) {
    next[static_cast<size_t>(e)] = n() * kMoeG32SegRows;
    for (int left = count[static_cast<size_t>(e)]; left > 0; left -= kMoeG32SegRows) expert.push_back(e);
  }
  item.assign(static_cast<size_t>(n()) * kMoeG32SegRows, -1);
  for (size_t i = 0; i < all; ++i) item[static_cast<size_t>(next[static_cast<size_t>(ids[i])]++)] = static_cast<int32_t>(i);
}

namespace {

float half_value(uint16_t h) {
  const int e = (h >> 10) & 31, m = h & 1023;
  const float v = e == 0 ? std::ldexp(static_cast<float>(m), -24) : e == 31 ? (m ? std::numeric_limits<float>::quiet_NaN() : std::numeric_limits<float>::infinity())
                                                                             : std::ldexp(static_cast<float>(m + 1024), e - 25);
  return h & 0x8000 ? -v : v;
}
float rb(float v) { return bf16_value(bf16_bits(v)); }

// out [n] = a [k] . w^T for the tensor's rows [n0, n0 + n) and its k columns [k0, k0 + k) of k_all: per 32-k group in
// order fp32(the exact sum of a (q - 8)) x scale, added in fp32.
void gemm(const float *a, const uint32_t *codes, const uint16_t *scales, int n0, int n, int k_all, int k0, int k, float *out) {
  for (int c = 0; c < n; ++c) {
    float acc = 0.f;
    for (int g = 0; g < k / 32; ++g) {
      double sum = 0;
      for (int i = 0; i < 32; ++i) sum += static_cast<double>(a[g * 32 + i]) * (ct_code(codes, k_all, n0 + c, k0 + g * 32 + i) - 8);
      acc += static_cast<float>(sum) * half_value(scales[static_cast<size_t>(n0 + c) * (k_all / 32) + k0 / 32 + g]);
    }
    out[c] = acc;
  }
}

}  // namespace

void moe_g32_route_ref(int rows, const float *logits, const uint16_t *expert_scale, int32_t *ids, float *weights) {
  constexpr int E = kMoeG32Experts, K = kMoeG32Topk;
  for (int r = 0; r < rows; ++r) {
    float l[E], e[E], p[K];
    std::copy_n(logits + static_cast<size_t>(r) * E, E, l);
    const float top = *std::max_element(l, l + E);
    for (int i = 0; i < E; ++i) e[i] = std::exp(l[i] - top);
    float sum = 0.f;
    int32_t *id = ids + static_cast<size_t>(r) * K;
    for (int j = 0; j < K; ++j) {
      const float m = *std::max_element(l, l + E);
      const float *at = std::find(l, l + E, m);
      id[j] = at == l + E ? j : static_cast<int32_t>(at - l);  // no value equals the maximum: NaN logits
      l[id[j]] = -std::numeric_limits<float>::infinity();
      p[j] = e[id[j]];
      sum += p[j];
    }
    for (int j = 0; j < K; ++j) weights[static_cast<size_t>(r) * K + j] = p[j] / sum * bf16_value(expert_scale[id[j]]);
  }
}

void moe_g32_expert_ref(int hidden, int inter, const MoeG32Src &src, const uint16_t *x, float weight, const float *tab, uint16_t *y) {
  std::vector<float> a(static_cast<size_t>(hidden)), g(static_cast<size_t>(inter)), u(static_cast<size_t>(inter)), h(static_cast<size_t>(inter)), o(static_cast<size_t>(hidden));
  for (int c = 0; c < hidden; ++c) a[static_cast<size_t>(c)] = bf16_value(x[c]);
  gemm(a.data(), src.gate, src.gate_s, src.first, inter, hidden, 0, hidden, g.data());
  gemm(a.data(), src.up, src.up_s, src.first, inter, hidden, 0, hidden, u.data());
  for (int c = 0; c < inter; ++c) h[static_cast<size_t>(c)] = rb(tab[bf16_bits(g[static_cast<size_t>(c)])] * rb(u[static_cast<size_t>(c)]));
  gemm(h.data(), src.down, src.down_s, 0, hidden, src.inter, src.first, inter, o.data());
  for (int c = 0; c < hidden; ++c) y[c] = bf16_bits(o[static_cast<size_t>(c)] * weight);
}

}  // namespace xenithium::kernels
