// Gate for the routed block with int4 group-32 experts (kernels/moe/moe_g32.hpp) against its host references
// (moe_g32_ref.hpp).
//   route     the ids == the reference's on every row (ties to the lower id, a row of equal logits); the weights bit for
//             bit where the eight exponentials are exact (equal logits), within 16 fp32 ulp elsewhere (the card's exp),
//             the same bits on a second run
//   experts   exact inputs (integer rows with one nonzero value per 64 columns, power-of-two scales and weights, a table
//             of integers: every group sum exact in fp32): == the reference bit for bit, a decode step and a prompt
//             call's segments, whole experts and one card's half of the inner columns
//             real data: <= 1 bf16 ulp of the reference (the DPAS chain's own order inside a group); a decode step ==
//             a prompt call's segments bit for bit, == each row alone, == a second run
//   segments  every (row, k) once, also with all rows on one expert; outputs past the rows stay poisoned
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "xenithium/kernels/gemm/geglu_ref.hpp"
#include "xenithium/kernels/moe/moe_g32.hpp"
#include "xenithium/kernels/pack.hpp"
#include "xenithium/rt/device.hpp"

namespace {
namespace k = xenithium::kernels;
using bf16 = k::mg_bf16;
using MK = xenithium::l0::MemKind;
using Bits = std::vector<uint16_t>;

int g_failures = 0;
void expect(bool ok, const std::string &what) {
  std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
  if (!ok) ++g_failures;
}
constexpr uint16_t kPoison = 0x7f55;
constexpr int E = k::kMoeG32Experts, K = k::kMoeG32Topk;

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
  bf16 *poisoned(size_t n) {
    bf16 *p = get<bf16>(n);
    q.fill(reinterpret_cast<uint16_t *>(p), kPoison, n).wait();
    return p;
  }
  Bits bits(const bf16 *p, size_t n) {
    Bits v(n);
    q.memcpy(v.data(), p, n * 2).wait();
    return v;
  }
  ~Mem() {
    q.wait();
    for (void *p : all) dev.release(p);
  }
};
bool untouched(const Bits &v, size_t from) {
  return std::all_of(v.begin() + static_cast<ptrdiff_t>(from), v.end(), [](uint16_t x) { return x == kPoison; });
}
std::string num(double v) {
  char b[32];
  std::snprintf(b, sizeof b, "%.3f", v);
  return b;
}
uint16_t half_bits(float v) { return sycl::bit_cast<uint16_t>(sycl::half(v)); }

void routing(Mem &m) {
  std::mt19937 rng(11);
  std::normal_distribution<float> nd;
  const int rows = 40;
  std::vector<float> l(static_cast<size_t>(rows) * E);
  for (auto &v : l) v = 3.f * nd(rng);
  for (int e = 0; e < E; ++e) l[static_cast<size_t>(E) + e] = 1.f;                            // row 1: every logit equal
  for (int e = 0; e < E; ++e) l[static_cast<size_t>(2 * E) + e] = static_cast<float>(e % 5);  // row 2: many ties, its top eight equal
  Bits sc(static_cast<size_t>(E));
  for (auto &v : sc) v = k::bf16_bits(1.f + 0.1f * nd(rng));
  int32_t *ids = m.get<int32_t>(static_cast<size_t>(rows + 1) * K);
  float *w = m.get<float>(static_cast<size_t>(rows + 1) * K);
  const float *dl = m.put<float>(l);
  const bf16 *ds = m.put<bf16>(sc);
  std::vector<int32_t> gi(static_cast<size_t>(rows + 1) * K), ri(static_cast<size_t>(rows) * K);
  std::vector<float> gw(static_cast<size_t>(rows + 1) * K), again(gw.size()), rw(static_cast<size_t>(rows) * K);
  for (std::vector<float> *out : {&gw, &again}) {
    m.q.fill(ids, -7, gi.size()).wait(), m.q.fill(w, -7.f, gw.size()).wait();
    k::moe_g32_route(m.q, rows, dl, ds, ids, w).wait();
    m.q.memcpy(gi.data(), ids, gi.size() * 4).wait(), m.q.memcpy(out->data(), w, out->size() * 4).wait();
  }
  k::moe_g32_route_ref(rows, l.data(), sc.data(), ri.data(), rw.data());
  expect(std::equal(ri.begin(), ri.end(), gi.begin()) && gi[static_cast<size_t>(rows) * K] == -7 && gw[static_cast<size_t>(rows) * K] == -7.f,
         "route: the top 8 of " + std::to_string(rows) + " rows == the reference's, ties to the lower id; nothing past the rows");
  bool exact = true;
  for (int r : {1, 2})
    for (int j = 0; j < K; ++j) {
      const size_t i = static_cast<size_t>(r) * K + j;
      exact &= gw[i] == rw[i] && rw[i] == 0.125f * k::bf16_value(sc[static_cast<size_t>(ri[i])]);
    }
  expect(exact, "route: eight equal logits weigh scale / 8 each, bit for bit the reference's");
  double worst = 0;
  size_t off = 0;
  for (size_t i = 0; i < rw.size(); ++i) {
    off += gw[i] != rw[i];
    worst = std::max(worst, std::fabs(static_cast<double>(gw[i]) - rw[i]) / std::ldexp(1.0, std::ilogb(rw[i]) - 23));
  }
  expect(worst <= 16, "route: weights vs the reference: worst " + num(worst) + " fp32 ulp (<= 16; " + std::to_string(off) + " of " + std::to_string(rw.size()) + " not the same bits)");
  expect(gw == again, "route: a second run gives the same bits");
}

struct Src {
  std::vector<uint32_t> g, u, d;
  Bits gs, us, ds;
  k::MoeG32Src at(int inter, int first) const { return {g.data(), u.data(), d.data(), gs.data(), us.data(), ds.data(), inter, first}; }
};

// exact: integer rows, power-of-two scales and weights, a table of integers (the header's exact-input contract).
void routed(Mem &m, bool exact) {
  std::mt19937 rng(exact ? 3 : 11);
  std::normal_distribution<float> nd;
  const int H = 2816, I = 704, used = 6, rows = 21;  // six distinct experts at scattered ids
  const int id_of[used] = {0, 3, 17, 64, 90, 127};
  const k::MoeG32Shape s = k::moe_g32_shape(H, I);
  const std::string tag = exact ? "experts, exact inputs: " : "experts: ";
  std::vector<Src> src(used);
  std::vector<uint8_t> blobs(s.bytes * E, 0xEE);
  for (int e = 0; e < used; ++e) {
    Src &x = src[static_cast<size_t>(e)];
    const auto fill = [&](std::vector<uint32_t> &w, Bits &sc, int n, int kk, bool down) {
      w.resize(static_cast<size_t>(n) * (kk / 8)), sc.resize(static_cast<size_t>(n) * (kk / 32));
      for (auto &v : w) v = static_cast<uint32_t>(rng());
      for (auto &v : sc) v = exact ? half_bits(down ? (rng() & 1 ? 1.f : 0.5f) : std::ldexp(1.f, -static_cast<int>(rng() % 3))) : half_bits(0.004f + 0.002f * std::fabs(nd(rng)));
    };
    fill(x.g, x.gs, I, H, false), fill(x.u, x.us, I, H, false), fill(x.d, x.ds, H, I, true);
    k::moe_g32_pack(s, x.at(I, 0), blobs.data() + s.bytes * static_cast<size_t>(id_of[e]));
  }
  // the table: gelu_tanh, or for exact inputs the gate rounded to an integer of -1 .. 1
  std::vector<float> tab = k::gelu_tanh_table();
  if (exact)
    for (int i = 0; i < k::kGeluTableSize; ++i) {
      const float g = k::bf16_value(static_cast<uint16_t>(i));
      tab[static_cast<size_t>(i)] = (i & 0x7f80) == 0x7f80 ? 0.f : std::clamp(std::nearbyint(g), -1.f, 1.f);  // infinities and NaNs by their bits
    }
  const float *dtab = m.put<float>(tab);
  const uint8_t *bd = m.put<uint8_t>(blobs);
  Bits x(static_cast<size_t>(rows) * H);
  if (exact) {
    std::fill(x.begin(), x.end(), uint16_t{0});
    for (size_t i = 0; i < x.size(); i += 64) x[i + rng() % 64] = k::bf16_bits(rng() & 1 ? 1.f : -1.f);
  } else {
    for (auto &v : x) v = k::bf16_bits(nd(rng));
  }
  std::fill_n(x.begin() + 4 * H, H, uint16_t{0});  // row 4: all zero
  std::vector<int32_t> ids(static_cast<size_t>(rows) * K);
  std::vector<float> w(ids.size());
  for (size_t i = 0; i < ids.size(); ++i)
    ids[i] = i % 8 < 6 ? id_of[(i / 8 + i) % 6] : 17, w[i] = exact ? std::ldexp(1.f, -static_cast<int>(i % 4)) : 0.05f + 0.1f * static_cast<float>(i % 7);
  const bf16 *xd = m.put<bf16>(x);
  const int32_t *idd = m.put<int32_t>(ids);
  const float *wd = m.put<float>(w);
  const size_t yn = ids.size() * H;
  bf16 *h = m.get<bf16>(ids.size() * I), *y = m.poisoned(yn + H);
  k::moe_g32_experts(m.q, s, rows, bd, idd, wd, xd, dtab, h, y).wait();
  const Bits one = m.bits(y, yn + H);

  // (row, k) i of the inner columns [first, first + n) by the reference
  const auto expert_ref = [&](int i, int first, int n) {
    const Src &t = src[static_cast<size_t>(std::find(id_of, id_of + used, ids[static_cast<size_t>(i)]) - id_of)];
    Bits yy(static_cast<size_t>(H));
    k::moe_g32_expert_ref(H, n, t.at(I, first), x.data() + static_cast<size_t>(i / K) * H, w[static_cast<size_t>(i)], tab.data(), yy.data());
    return yy;
  };
  // worst error in bf16 ulp of max(|ref|, the output's rms), and the values that are not the reference's bits
  struct Diff {
    double ulp = 0;
    size_t off = 0, zero = 0;
  };
  const auto compare = [&](const Bits &got, const std::vector<int> &items, int first, int n) {
    Diff d;
    for (int i : items) {
      const Bits ref = expert_ref(i, first, n);
      double ss = 0;
      for (uint16_t b : ref) ss += std::pow(k::bf16_value(b), 2);
      const double rms = std::sqrt(ss / H);
      for (int c = 0; c < H; ++c) {
        const double a = k::bf16_value(got[static_cast<size_t>(i) * H + c]), b = k::bf16_value(ref[static_cast<size_t>(c)]);
        d.off += got[static_cast<size_t>(i) * H + c] != ref[static_cast<size_t>(c)] && a != b;  // -0 == 0
        d.zero += b == 0;
        const double e = std::fabs(a - b) / std::ldexp(1.0, std::ilogb(std::max({std::fabs(b), rms, 1e-30})) - 7);
        d.ulp = std::max(d.ulp, std::isnan(e) ? 1e9 : e);
      }
    }
    return d;
  };
  std::vector<int> items;
  if (exact)
    for (int i = 0; i < rows * K; ++i) items.push_back(i);
  else items = {0, 1, 7, 8, 35, 39, 100, rows * K - 1};
  const auto verdict = [&](const Diff &d, const Bits &got, const std::string &what) {
    if (exact)
      expect(d.off == 0 && d.zero < items.size() * static_cast<size_t>(H) / 2 && untouched(got, yn),
             tag + what + " == the reference bit for bit (" + std::to_string(d.off) + " of " + std::to_string(items.size() * static_cast<size_t>(H)) + " values off)");
    else
      expect(d.ulp <= 1 && untouched(got, yn), tag + what + " vs the reference: worst " + num(d.ulp) + " bf16 ulp (<= 1; " + std::to_string(d.off) + " of " +
                                                   std::to_string(items.size() * static_cast<size_t>(H)) + " values not the same bits)");
  };
  verdict(compare(one, items, 0, I), one, "a decode step of " + std::to_string(rows) + " rows");

  // the inner columns in two halves, one per card
  const k::MoeG32Shape s2 = k::moe_g32_shape(H, I / 2);
  for (int c = 0; c < 2; ++c) {
    std::vector<uint8_t> half_blobs(s2.bytes * E, 0xEE);
    for (int u = 0; u < used; ++u) k::moe_g32_pack(s2, src[static_cast<size_t>(u)].at(I, c * I / 2), half_blobs.data() + s2.bytes * static_cast<size_t>(id_of[u]));
    bf16 *yh = m.poisoned(yn + H);
    k::moe_g32_experts(m.q, s2, rows, m.put<uint8_t>(half_blobs), idd, wd, xd, dtab, h, yh).wait();
    const Bits got = m.bits(yh, yn + H);
    verdict(compare(got, items, c * I / 2, I / 2), got, "card " + std::to_string(c) + "'s half of the inner columns");
  }

  k::MoeG32Segments sg;
  const auto segments = [&](const std::vector<int32_t> &by, const char *what, const Bits &ref) {
    sg.build(rows, by.data());
    std::vector<int> seen(by.size(), 0);
    bool ok = sg.n() <= k::moe_g32_max_segments(rows);
    for (int i = 0; i < sg.n() * k::kMoeG32SegRows; ++i)
      if (const int at = sg.item[static_cast<size_t>(i)]; at >= 0)
        ++seen[static_cast<size_t>(at)], ok &= by[static_cast<size_t>(at)] == sg.expert[static_cast<size_t>(i / k::kMoeG32SegRows)];
    ok &= std::all_of(seen.begin(), seen.end(), [](int v) { return v == 1; });
    const size_t c = static_cast<size_t>(sg.n()) * k::kMoeG32SegRows;
    bf16 *y2 = m.poisoned(yn + H);
    k::moe_g32_segments(m.q, s, sg.n(), m.put<int32_t>(sg.expert), m.put<int32_t>(sg.item), bd, wd, xd, dtab, m.poisoned(c * H), m.poisoned(c * I), y2).wait();
    expect(ok && m.bits(y2, yn + H) == ref, tag + what + " in " + std::to_string(sg.n()) + " segments == the decode step, bit for bit");
  };
  segments(ids, "a prompt call", one);
  const std::vector<int32_t> same(ids.size(), 90);
  k::moe_g32_experts(m.q, s, rows, bd, m.put<int32_t>(same), wd, xd, dtab, h, y).wait();
  segments(same, "every row on one expert", m.bits(y, yn + H));
  if (exact) return;
  bool alone = true;
  for (int r : {0, 4, rows - 1}) {
    bf16 *y1 = m.poisoned(static_cast<size_t>(K + 1) * H);
    k::moe_g32_experts(m.q, s, 1, bd, idd + r * K, wd + r * K, xd + static_cast<size_t>(r) * H, dtab, h, y1).wait();
    const Bits b = m.bits(y1, static_cast<size_t>(K + 1) * H);
    alone &= untouched(b, static_cast<size_t>(K) * H) && std::equal(b.begin(), b.begin() + static_cast<ptrdiff_t>(K) * H, one.begin() + static_cast<ptrdiff_t>(r) * K * H);
  }
  expect(alone, tag + "a row alone == the row in a step, bit for bit");
  bf16 *y3 = m.poisoned(yn + H);
  k::moe_g32_experts(m.q, s, rows, bd, idd, wd, xd, dtab, h, y3).wait();
  expect(m.bits(y3, yn + H) == one, tag + "a second run gives the same bits");
}

void host() {
  const k::MoeG32Shape s = k::moe_g32_shape(2816, 704), half = k::moe_g32_shape(2816, 352);
  expect(s.down_k == 704 + 64 && half.down_k == 384 && s.bytes % 1024 == 0 && s.dn_w % 1024 == 0 && half.bytes * 2 >= s.bytes && half.bytes * 2 < s.bytes + s.bytes / 20,
         "shape: down's k padded to 128, code blocks on 1 KiB, a half-column part about half an expert (" + std::to_string(half.bytes) + " of " + std::to_string(s.bytes) + " B)");
  bool threw = false;
  try {
    (void)k::moe_g32_shape(2816, 720);
  } catch (const std::invalid_argument &) {
    threw = true;
  }
  const std::vector<int32_t> bad(static_cast<size_t>(K), E);
  k::MoeG32Segments sg;
  try {
    sg.build(1, bad.data());
    threw = false;
  } catch (const std::runtime_error &) {
  }
  expect(threw, "an inner width that is not a multiple of 32 and a routed id past the experts are refused");
}

}  // namespace

int main() {
  try {
    host();
    const auto loader = xenithium::l0::Loader::open();
    xenithium::Device dev = xenithium::Device::open(loader, 0);
    Mem m{dev, dev.compute(), {}};
    routing(m);
    routed(m, true);
    routed(m, false);
  } catch (const std::exception &e) {
    std::fprintf(stderr, "moe-g32: %s\n", e.what());
    return 1;
  }
  std::printf(g_failures ? "FAIL: %d failure(s)\n" : "PASS\n", g_failures);
  return g_failures ? 1 : 0;
}
