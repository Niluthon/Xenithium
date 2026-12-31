// Gate for the gain norms and the post-norm joins (kernels/residual/norm_join.hpp) against their host references
// (norm_join_ref.hpp), bit for bit:
//   widths 256 (one item), 1024, 2816, 5376 and 8192 (the most items); 1, 5 and 33 rows, one of them all zero
//   norm_gain with and without a gain; the joins with and without the routed block, from fp32 outputs and from the two
//   cards' bf16 sums; topk_sum
//   outputs past the rows stay poisoned; the reference's norm against the definition in double (<= 1 bf16 ulp)
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

#include "xenithium/kernels/pack.hpp"
#include "xenithium/kernels/residual/norm_join.hpp"
#include "xenithium/kernels/residual/norm_join_ref.hpp"
#include "xenithium/rt/device.hpp"

namespace {
namespace k = xenithium::kernels;
using bf16 = k::nj_bf16;
using MK = xenithium::l0::MemKind;
using Bits = std::vector<uint16_t>;

int g_failures = 0;
void expect(bool ok, const std::string &what) {
  std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
  if (!ok) ++g_failures;
}
constexpr uint16_t kPoison = 0x7f55;
constexpr float kEps = 1e-6f;

struct Mem {
  xenithium::Device &dev;
  sycl::queue &q;
  std::vector<void *> all;
  template <class T>
  T *get(size_t n) {
    T *p = dev.alloc<T>(std::max<size_t>(n, 4096 / sizeof(T)), MK::Device);
    all.push_back(p);
    return p;
  }
  template <class T, class U>
  T *put(const std::vector<U> &v) {
    static_assert(sizeof(T) == sizeof(U));
    T *p = get<T>(v.size());
    q.memcpy(p, v.data(), v.size() * sizeof(T)).wait();
    return p;
  }
  // a device copy of `v` with `tail` poisoned values behind it
  bf16 *padded(const Bits &v, size_t tail) {
    bf16 *p = get<bf16>(v.size() + tail);
    q.fill(reinterpret_cast<uint16_t *>(p), kPoison, v.size() + tail).wait();
    if (!v.empty()) q.memcpy(p, v.data(), v.size() * 2).wait();
    return p;
  }
  bf16 *poisoned(size_t n) { return padded({}, n); }
  Bits bits(const bf16 *p, size_t n) {
    Bits v(n);
    q.memcpy(v.data(), p, n * 2).wait();
    return v;
  }
  void free_all() {
    q.wait();
    for (void *p : all) dev.release(p);
    all.clear();
  }
  ~Mem() { free_all(); }
};
struct Rand {
  std::mt19937 rng{11};
  std::normal_distribution<float> nd;
  Bits b(size_t n, float scale, float mean = 0) {
    Bits v(n);
    for (auto &x : v) x = k::bf16_bits(mean + scale * nd(rng));
    return v;
  }
  std::vector<float> f(size_t n, float scale) {
    std::vector<float> v(n);
    for (auto &x : v) x = scale * nd(rng);
    return v;
  }
};
// the device's rows equal the reference's, and nothing behind them was written
bool same(const Bits &got, const Bits &ref) {
  return std::equal(ref.begin(), ref.end(), got.begin()) && std::all_of(got.begin() + static_cast<ptrdiff_t>(ref.size()), got.end(), [](uint16_t x) { return x == kPoison; });
}
size_t differing(const Bits &got, const Bits &ref) {
  size_t n = 0;
  for (size_t i = 0; i < ref.size(); ++i) n += got[i] != ref[i];
  return n;
}

void joins(Mem &m, int H, int rows, bool moe) {
  Rand rnd;
  rnd.rng.seed(static_cast<unsigned>(H * 131 + rows * 7 + moe));
  const size_t h = static_cast<size_t>(H), n = static_cast<size_t>(rows) * h;
  const int zero = rows / 2;  // an all-zero row
  const std::string tag = std::to_string(H) + " x " + std::to_string(rows) + (moe ? " (routed): " : " (dense): ");
  Bits r = rnd.b(n, 8.f);
  std::vector<float> o = rnd.f(n, 0.4f), mlp = rnd.f(n, 0.7f);
  Bits moe_y = rnd.b(n * 8, 0.1f);
  std::fill_n(r.begin() + zero * H, H, uint16_t{0});
  std::fill_n(o.begin() + zero * H, H, 0.f);
  std::fill_n(mlp.begin() + zero * H, H, 0.f);
  std::fill_n(moe_y.begin() + static_cast<ptrdiff_t>(zero) * 8 * H, 8 * H, uint16_t{0});
  std::vector<Bits> w;
  std::vector<const bf16 *> wd;
  for (int i = 0; i < 8; ++i) w.push_back(rnd.b(h, 0.2f, 1.f)), wd.push_back(m.put<bf16>(w.back()));
  const Bits sc = {k::bf16_bits(0.71f)};
  const bf16 *scd = m.put<bf16>(sc);
  const auto rounded = [](const std::vector<float> &v) {
    Bits b(v.size());
    for (size_t i = 0; i < v.size(); ++i) b[i] = k::bf16_bits(v[i]);
    return b;
  };

  // the norm alone, with and without a gain
  for (const bool gain : {true, false}) {
    bf16 *out = m.poisoned(n + h);
    k::norm_gain(m.q, rows, H, kEps, m.put<bf16>(r), gain ? wd[0] : nullptr, out).wait();
    Bits ref(n);
    k::norm_gain_ref(rows, H, kEps, r.data(), gain ? w[0].data() : nullptr, ref.data());
    const Bits got = m.bits(out, n + h);
    expect(same(got, ref), tag + "norm_gain" + (gain ? "" : " without a gain") + " == the reference (" + std::to_string(differing(got, ref)) + " values off)");
  }

  // behind the attention, from the fp32 output and from its bf16 sum
  const k::NormJoinAttn aj = {wd[1], wd[2], moe ? wd[3] : nullptr, moe ? wd[4] : nullptr};
  const k::NormJoinAttnRef ajr = {w[1].data(), w[2].data(), moe ? w[3].data() : nullptr, moe ? w[4].data() : nullptr};
  Bits r1 = r, xm(n), xe(n), xr(n);
  k::norm_join_attn_ref(rows, H, kEps, o.data(), nullptr, ajr, r1.data(), xm.data(), xe.data(), xr.data());
  for (const bool sum : {false, true}) {
    bf16 *rd = m.padded(r, h), *dm = m.poisoned(n + h), *de = m.poisoned(n + h), *dr = m.poisoned(n + h);
    if (sum) k::norm_join_attn(m.q, rows, H, kEps, m.put<bf16>(rounded(o)), aj, rd, dm, de, dr).wait();
    else k::norm_join_attn(m.q, rows, H, kEps, m.put<float>(o), aj, rd, dm, de, dr).wait();
    const Bits gr = m.bits(rd, n + h), gm = m.bits(dm, n + h), ge = m.bits(de, n + h), gx = m.bits(dr, n + h);
    const bool ok = same(gr, r1) && same(gm, xm) && (moe ? same(ge, xe) && same(gx, xr) : same(ge, {}) && same(gx, {}));
    expect(ok, tag + "behind the attention" + (sum ? ", a bf16 sum" : "") + " == the reference (residual " + std::to_string(differing(gr, r1)) + ", MLP input " +
                   std::to_string(differing(gm, xm)) + (moe ? ", experts' " + std::to_string(differing(ge, xe)) + ", router's " + std::to_string(differing(gx, xr)) : "") + " values off)");
  }

  // behind the FFN, from the fp32 output and the eight routed outputs, and from the two bf16 sums
  const k::NormJoinFfn fj = {moe ? wd[5] : nullptr, moe ? wd[6] : nullptr, wd[7], scd, wd[0]};
  const k::NormJoinFfnRef fjr = {moe ? w[5].data() : nullptr, moe ? w[6].data() : nullptr, w[7].data(), sc.data(), w[0].data()};
  std::vector<float> part(n, 0.f);
  if (moe) {
    float *pd = m.get<float>(n + h);
    m.q.fill(pd, -7.f, n + h).wait();
    k::topk_sum(m.q, rows, H, m.put<bf16>(moe_y), 8, pd).wait();
    std::vector<float> gp(n + h);
    m.q.memcpy(gp.data(), pd, gp.size() * 4).wait();
    k::topk_sum_ref(rows, H, moe_y.data(), 8, part.data());
    expect(std::equal(part.begin(), part.end(), gp.begin()) && std::all_of(gp.begin() + static_cast<ptrdiff_t>(n), gp.end(), [](float v) { return v == -7.f; }),
           tag + "topk_sum == the reference");
  }
  for (const bool sum : {false, true}) {
    Bits r2 = r1, xn(n);
    const Bits mb = rounded(mlp), pb = rounded(part);
    if (sum) k::norm_join_ffn_ref(rows, H, kEps, nullptr, mb.data(), moe ? pb.data() : nullptr, 1, fjr, r2.data(), xn.data());
    else k::norm_join_ffn_ref(rows, H, kEps, mlp.data(), nullptr, moe ? moe_y.data() : nullptr, 8, fjr, r2.data(), xn.data());
    bf16 *rd = m.padded(r1, h), *dn = m.poisoned(n + h);
    if (sum) k::norm_join_ffn(m.q, rows, H, kEps, m.put<bf16>(mb), moe ? m.put<bf16>(pb) : nullptr, fj, rd, dn).wait();
    else k::norm_join_ffn(m.q, rows, H, kEps, m.put<float>(mlp), moe ? m.put<bf16>(moe_y) : nullptr, 8, fj, rd, dn).wait();
    const Bits gr = m.bits(rd, n + h), gn = m.bits(dn, n + h);
    expect(same(gr, r2) && same(gn, xn), tag + "behind the FFN" + (sum ? ", bf16 sums" : "") + " == the reference (residual " + std::to_string(differing(gr, r2)) +
                                             ", the next input " + std::to_string(differing(gn, xn)) + " values off)");
  }
  m.free_all();
}

// The reference itself against bf16(x w / sqrt(mean(x^2) + eps)) in double: its fp32 order costs at most one ulp.
void definition() {
  Rand rnd;
  const int H = 2816, rows = 4;
  const Bits x = rnd.b(static_cast<size_t>(rows) * H, 8.f), w = rnd.b(static_cast<size_t>(H), 0.2f, 1.f);
  Bits out(x.size());
  k::norm_gain_ref(rows, H, kEps, x.data(), w.data(), out.data());
  double worst = 0;
  for (int r = 0; r < rows; ++r) {
    double ss = 0;
    for (int c = 0; c < H; ++c) ss += std::pow(k::bf16_value(x[static_cast<size_t>(r) * H + c]), 2);
    const double rs = 1 / std::sqrt(ss / H + kEps), rms = std::sqrt(ss / H);
    for (int c = 0; c < H; ++c) {
      const size_t i = static_cast<size_t>(r) * H + c;
      const double ref = k::bf16_value(x[i]) * rs * k::bf16_value(w[static_cast<size_t>(c)]);
      const double ulp = std::ldexp(1.0, std::ilogb(std::max(std::fabs(ref), rms * 1e-6)) - 7);
      worst = std::max(worst, std::fabs(k::bf16_value(out[i]) - ref) / ulp);
    }
  }
  char b[32];
  std::snprintf(b, sizeof b, "%.3f", worst);
  expect(worst <= 1, std::string("the reference's norm vs the definition in double: worst ") + b + " bf16 ulp (<= 1)");
}

}  // namespace

int main() {
  try {
    definition();
    const auto loader = xenithium::l0::Loader::open();
    xenithium::Device dev = xenithium::Device::open(loader, 0);
    Mem m{dev, dev.compute(), {}};
    for (const int rows : {1, 5, 33}) {
      joins(m, 2816, rows, true);
      joins(m, 5376, rows, false);
    }
    joins(m, 256, 5, true), joins(m, 1024, 5, false), joins(m, 8192, 5, true), joins(m, 320, 3, false);
  } catch (const std::exception &e) {
    std::fprintf(stderr, "norm-join: %s\n", e.what());
    return 1;
  }
  std::printf(g_failures ? "FAIL: %d failure(s)\n" : "PASS\n", g_failures);
  return g_failures ? 1 : 0;
}
