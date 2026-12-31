// Gate for the span attention (kernels/attention/gqa_span.hpp): head_dim 256 in a window's ring, 512 over the whole
// prefix, at the q / kv heads of both checkpoints of arch gemma4 and a drafter's reach (its own position excluded).
//   q / K / V    vs the double reference of the same projections, in their KV slots: <= 1 bf16 ulp of max(|ref|, rms), but
//                for one value in 1e6 (a rounding tie of the norm, turned by the rotary), <= 2
//   attention    vs the reference over the KV as stored: <= 2 bf16 ulps of max(|ref|, row rms), decode and run bodies
//   identities   R rows == R one-row calls; rows of several slots == alone; a prompt in one run == in unequal runs (K, V and
//                outputs); a ring == a KV that holds every position; run to run
//   edges        an all-zero projection, a row that reads nothing; outputs and the rows past the call stay poisoned
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "xenithium/kernels/attention/gqa_span.hpp"
#include "xenithium/kernels/pack.hpp"
#include "xenithium/rt/device.hpp"

namespace {
namespace k = xenithium::kernels;
using bf16 = k::span_bf16;
using MK = xenithium::l0::MemKind;

int g_failures = 0;
void expect(bool ok, const std::string &what) {
  std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
  if (!ok) ++g_failures;
}
double ulp_at(double v) { return std::ldexp(1.0, std::ilogb(std::max(std::fabs(v), 1e-30)) - 7); }
constexpr uint16_t kPoison = 0x7f55;  // a NaN no kernel writes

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
  ~Mem() {
    q.wait();
    for (void *p : all) dev.release(p);
  }
};

struct Case {
  const char *name;
  k::SpanShape s;
  int window;
  bool v_from_k;
  double theta;
};

template <class T>
std::vector<T> read(sycl::queue &q, const T *p, size_t n) {
  std::vector<T> v(n);
  q.memcpy(v.data(), p, n * sizeof(T)).wait();
  return v;
}

// K or V of one slot -> [kv][positions of interest][hd]
float kv_at(const std::vector<uint16_t> &a, const k::SpanShape &s, int64_t cap, bool is_k, int head, int pos, int i) {
  const int at = static_cast<int>(pos % cap), tile = at / 16, lane = at % 16, hd = s.head_dim;
  const size_t base = (static_cast<size_t>(head) * (cap / 16) + tile) * hd * 16;
  return k::bf16_value(a[base + (is_k ? static_cast<size_t>(i / 2) * 32 + lane * 2 + (i & 1) : static_cast<size_t>(i / 16) * 256 + (lane / 2) * 32 + (i % 16) * 2 + (lane & 1))]);
}

void run_case(xenithium::Device &dev, sycl::queue &q, const Case &c, int total, int64_t ring) {
  Mem mem{dev, q, {}};
  const k::SpanShape &s = c.s;
  const int hd = s.head_dim, ld = s.q_dim() + (c.v_from_k ? 1 : 2) * s.kv_dim(), qd = s.q_dim();
  const std::string tag = std::string(c.name) + ": ";
  const int64_t full = (total + 31) / 32 * 32;
  constexpr int kSlots = 3;
  std::mt19937 rng(7);
  std::normal_distribution<float> nd;
  std::vector<float> h(static_cast<size_t>(total) * ld);
  for (float &x : h) x = nd(rng) * 3;
  std::fill_n(h.begin() + 5ll * ld, ld, 0.f);  // position 5: every projection zero
  std::vector<float> gq(hd), gk(hd);
  std::vector<uint16_t> bq(hd), bk(hd);
  for (int i = 0; i < hd; ++i) {
    bq[i] = k::bf16_bits(0.8f + 0.4f * std::fabs(nd(rng))), bk[i] = k::bf16_bits(0.1f + 0.05f * std::fabs(nd(rng)));
    gq[i] = k::bf16_value(bq[i]), gk[i] = k::bf16_value(bk[i]);
  }
  float *x = mem.get<float>(h.size());
  q.memcpy(x, h.data(), h.size() * 4);
  auto *nq = mem.get<bf16>(hd), *nk = mem.get<bf16>(hd);
  q.memcpy(nq, bq.data(), hd * 2), q.memcpy(nk, bk.data(), hd * 2);
  const size_t rf = k::span_rope_floats(s.rope_dims);
  std::vector<float> tc(rf), tf(rf);
  k::span_rope_tables(c.theta, hd, s.rope_dims, tc.data(), tf.data());
  float *dc = mem.get<float>(rf), *df = mem.get<float>(rf);
  q.memcpy(dc, tc.data(), rf * 4), q.memcpy(df, tf.data(), rf * 4);
  q.wait();
  const k::SpanRope rope{dc, df};
  const auto make_kv = [&](int64_t cap) {
    k::SpanKv kv;
    kv.cap = cap, kv.stride = k::span_kv_elems(s.kv_dim(), cap);
    kv.k = mem.get<bf16>(kv.stride * kSlots), kv.v = mem.get<bf16>(kv.stride * kSlots);
    q.memset(kv.k, 0, kv.stride * kSlots * 2), q.memset(kv.v, 0, kv.stride * kSlots * 2);
    return kv;
  };
  const k::SpanReach reach{c.window, false}, past{c.window, true};
  auto *qo = mem.get<bf16>(static_cast<size_t>(total + 8) * qd), *out = mem.get<bf16>(static_cast<size_t>(total + 8) * qd);
  float *scratch = mem.get<float>(k::span_scratch_floats(s, k::kSpanRows));
  const auto poison = [&] { q.fill(reinterpret_cast<uint16_t *>(out), kPoison, static_cast<size_t>(total + 8) * qd); };
  // a prompt in runs of the given lengths on `slot`; every row's output
  const auto prompt = [&](const k::SpanKv &kv, int slot, const std::vector<int> &calls, std::vector<uint16_t> *qs) {
    std::vector<uint16_t> all;
    int p = 0;
    for (int n : calls) {
      k::SpanRows r;
      r.rows = n, r.run = true, r.slot[0] = slot, r.pos[0] = p;
      poison();
      k::span_qkv(q, s, r, x + static_cast<size_t>(p) * ld, ld, c.v_from_k, nq, nk, rope, &kv, qo);
      k::span_attend_run(q, s, r, reach, qo, kv, out);
      const auto o = read(q, reinterpret_cast<uint16_t *>(out), static_cast<size_t>(n + 1) * qd);
      all.insert(all.end(), o.begin(), o.end() - qd);
      if (!std::all_of(o.end() - qd, o.end(), [](uint16_t v) { return v == kPoison; })) expect(false, tag + "a run writes past its rows");
      if (qs) {
        const auto qv = read(q, reinterpret_cast<uint16_t *>(qo), static_cast<size_t>(n) * qd);
        qs->insert(qs->end(), qv.begin(), qv.end());
      }
      p += n;
    }
    return all;
  };

  // ---- the KV that holds every position: q, K, V and the run body against the reference ----
  const k::SpanKv lin = make_kv(full);
  std::vector<uint16_t> qs;
  const auto one = prompt(lin, 1, {total}, &qs);
  const auto K = read(q, reinterpret_cast<uint16_t *>(lin.k + lin.stride), lin.stride), V = read(q, reinterpret_cast<uint16_t *>(lin.v + lin.stride), lin.stride);
  {
    // The norm is rounded to bf16 before the rotary: a value on a rounding tie may fall the other way than in the
    // reference, and the rotary carries that step on. Rare (a few in 1e7), and never past 2 ulp.
    double worst = 0;
    size_t past1 = 0, all = 0;
    std::vector<float> rq(qd), rk(s.kv_dim()), rv(s.kv_dim());
    const auto rms = [](const std::vector<float> &v) {
      double t = 0;
      for (float f : v) t += static_cast<double>(f) * f;
      return std::sqrt(t / static_cast<double>(v.size()));
    };
    const auto check = [&](float got, float ref, double m) {
      const double e = std::fabs(got - ref) / ulp_at(std::max<double>(std::fabs(ref), m));
      worst = std::max(worst, std::isnan(e) ? 1e9 : e);
      past1 += !(e <= 1.0), ++all;
    };
    for (int p = 0; p < total; ++p) {
      k::span_qkv_ref(s, p, h.data() + static_cast<size_t>(p) * ld, c.v_from_k, gq.data(), gk.data(), c.theta, rq.data(), rk.data(), rv.data());
      const double mq = rms(rq), mk = rms(rk), mv = rms(rv);
      for (int i = 0; i < qd; ++i) check(k::bf16_value(qs[static_cast<size_t>(p) * qd + i]), rq[i], mq);
      for (int b = 0; b < s.kv_heads; ++b)
        for (int i = 0; i < hd; ++i) check(kv_at(K, s, full, true, b, p, i), rk[b * hd + i], mk), check(kv_at(V, s, full, false, b, p, i), rv[b * hd + i], mv);
    }
    expect(worst <= 2.0 && past1 * 1000000 <= all, tag + "q, K and V of " + std::to_string(total) + " positions vs the reference: past 1 bf16 ulp " +
                                                       std::to_string(past1) + " of " + std::to_string(all) + " (<= 1e-6), worst " + std::to_string(worst) + " (<= 2)");
  }
  std::vector<float> Kf(static_cast<size_t>(s.kv_heads) * total * hd), Vf(Kf.size());
  for (int b = 0; b < s.kv_heads; ++b)
    for (int p = 0; p < total; ++p)
      for (int i = 0; i < hd; ++i) {
        const size_t at = (static_cast<size_t>(b) * total + p) * hd + i;
        Kf[at] = kv_at(K, s, full, true, b, p, i), Vf[at] = kv_at(V, s, full, false, b, p, i);
      }
  const auto worst_of = [&](const uint16_t *o, int p, const k::SpanReach &w) {
    std::vector<float> qr(qd);
    for (int i = 0; i < qd; ++i) qr[i] = k::bf16_value(qs[static_cast<size_t>(p) * qd + i]);
    std::vector<double> ref(qd);
    k::span_attend_ref(s, w.lo(p), w.hi(p), qr.data(), Kf.data(), Vf.data(), total, ref.data());
    double t = 0, worst = 0;
    for (double v : ref) t += v * v;
    const double rms = std::sqrt(t / qd);
    for (int i = 0; i < qd; ++i) worst = std::max(worst, std::fabs(k::bf16_value(o[i]) - ref[i]) / ulp_at(std::max(std::fabs(ref[i]), rms)));
    return std::isnan(worst) ? 1e9 : worst;
  };
  std::vector<int> probe = {0, 1, 5, 15, 16, 31, 32, 33, c.window - 1, c.window, c.window + 1, total / 2, total - 2, total - 1};
  for (int &p : probe) p = std::clamp(p, 0, total - 1);
  std::sort(probe.begin(), probe.end());
  probe.erase(std::unique(probe.begin(), probe.end()), probe.end());
  {
    double w = 0;
    for (int p : probe) w = std::max(w, worst_of(one.data() + static_cast<size_t>(p) * qd, p, reach));
    expect(w <= 2.0, tag + "the run body vs the reference: worst " + std::to_string(w) + " bf16 ulp (<= 2)");
  }
  // ---- the same prompt in unequal runs, in the ring and beside other slots ----
  {
    std::vector<int> calls;
    for (int left = total, i = 0; left > 0; ++i) {
      const int n = std::min(left, std::vector<int>{37, 1, 64, 3, 90, 8}[static_cast<size_t>(i % 6)]);
      calls.push_back(n), left -= n;
    }
    const auto split = prompt(lin, 0, calls, nullptr);
    expect(split == one, tag + "one run of the prompt == " + std::to_string(calls.size()) + " unequal runs, every row bit for bit");
    if (ring) {
      const k::SpanKv rg = make_kv(ring);
      expect(prompt(rg, 2, calls, nullptr) == one, tag + "a ring of " + std::to_string(ring) + " positions == the whole KV, every row bit for bit");
    }
    expect(prompt(lin, 1, {total}, nullptr) == one, tag + "run to run");
  }
  // ---- the decode body (the KV holds the prompt: a row's span ends at its own position) ----
  const auto decode = [&](const std::vector<int> &ps, const k::SpanReach &w, int slot_of) {
    k::SpanRows r;
    r.rows = static_cast<int>(ps.size());
    for (int i = 0; i < r.rows; ++i) {
      r.pos[i] = ps[static_cast<size_t>(i)], r.slot[i] = slot_of < 0 ? i % 2 : slot_of;
      q.memcpy(qo + static_cast<size_t>(i) * qd, qs.data() + static_cast<size_t>(ps[static_cast<size_t>(i)]) * qd, static_cast<size_t>(qd) * 2);
    }
    q.wait();
    poison();
    k::span_attend(q, s, r, w, qo, lin, scratch, out);
    auto o = read(q, reinterpret_cast<uint16_t *>(out), static_cast<size_t>(r.rows + 1) * qd);
    if (!std::all_of(o.end() - qd, o.end(), [](uint16_t v) { return v == kPoison; })) expect(false, tag + "decode writes past its rows");
    o.resize(static_cast<size_t>(r.rows) * qd);
    return o;
  };
  double w = 0, wp = 0;
  bool same = true;
  std::vector<uint16_t> alone;
  for (int p : probe) {
    const auto o = decode({p}, reach, 1);
    w = std::max(w, worst_of(o.data(), p, reach));
    alone.insert(alone.end(), o.begin(), o.end());
    const auto d = decode({p}, past, 1);
    if (p == 0) expect(std::all_of(d.begin(), d.end(), [](uint16_t v) { return (v & 0x7fff) == 0; }), tag + "a row that reads nothing is zero");
    else wp = std::max(wp, worst_of(d.data(), p, past));
  }
  expect(w <= 2.0 && wp <= 2.0, tag + "decode vs the reference: worst " + std::to_string(w) + ", without its own position " + std::to_string(wp) + " bf16 ulp (<= 2)");
  for (int n : {2, 3, 7, static_cast<int>(probe.size())}) {
    const auto o = decode(std::vector<int>(probe.begin(), probe.begin() + n), reach, -1);
    same &= std::equal(o.begin(), o.end(), alone.begin());
  }
  std::vector<int> many;
  for (int i = 0; i < k::kSpanRows; ++i) many.push_back(probe[static_cast<size_t>(i) % probe.size()]);
  const auto o = decode(many, reach, -1);
  for (int i = 0; i < k::kSpanRows; ++i) same &= std::equal(o.begin() + static_cast<ptrdiff_t>(i) * qd, o.begin() + static_cast<ptrdiff_t>(i + 1) * qd, alone.begin() + static_cast<ptrdiff_t>(static_cast<size_t>(i) % probe.size()) * qd);
  expect(same, tag + "2, 3, 7, " + std::to_string(probe.size()) + " and 32 rows over two slots == each row alone, bit for bit");
}

}  // namespace

int main() {
  try {
    const auto loader = xenithium::l0::Loader::open();
    xenithium::Device dev = xenithium::Device::open(loader, 0);
    sycl::queue &q = dev.compute();
    std::printf("device: %s\n", q.get_device().get_info<sycl::info::device::name>().c_str());
    run_case(dev, q, {"16 q / 8 kv x 256, window 100", {16, 8, 256, 128, 1e-6f}, 100, false, 1e4}, 700, 224);
    run_case(dev, q, {"32 q / 16 kv x 256, window 64", {32, 16, 256, 128, 1e-6f}, 64, false, 1e4}, 300, 160);
    run_case(dev, q, {"16 q / 2 kv x 512, full", {16, 2, 512, 64, 1e-6f}, 0, true, 1e6}, 1500, 0);
    run_case(dev, q, {"32 q / 4 kv x 512, full", {32, 4, 512, 64, 1e-6f}, 0, true, 1e6}, 300, 0);
  } catch (const std::exception &e) {
    std::fprintf(stderr, "gqa-span: %s\n", e.what());
    return 1;
  }
  std::printf(g_failures ? "FAIL: %d failure(s)\n" : "PASS\n", g_failures);
  return g_failures ? 1 : 0;
}
