// See gqa_span.hpp. Built at 256 GRF: a row block's q (64 GRF) and running sums (128 GRF) stay in registers.
#include "xenithium/kernels/attention/gqa_span.hpp"

#include <algorithm>
#include <functional>
#include <stdexcept>

#include <sycl/ext/intel/esimd.hpp>

#include "common/exp_cw.hpp"

namespace xenithium::kernels {
namespace {

namespace esimd = sycl::ext::intel::esimd;
namespace xmx = esimd::xmx;
using bf16 = span_bf16;
using expdev::exp_cw;

constexpr float kNone = -1e30f;  // the running maximum before any position, and a masked score
constexpr int kOperand = 256;    // bf16 elements of one DPAS B operand

template <int HD>
class SpanQkvK;
template <int HD, int MR>
class SpanPartK;
template <int HD, int MR>
class SpanMergeK;
template <int HD, int MR>
class SpanRunK;

template <int N>
inline esimd::simd<float, N> load_bf16(const bf16 *p) SYCL_ESIMD_FUNCTION {
  const esimd::simd<uint32_t, N> u = esimd::block_load<uint16_t, N>(reinterpret_cast<const uint16_t *>(p));
  esimd::simd<uint32_t, N> w = u << 16;
  return w.template bit_cast_view<float>().read();
}

// MR rows' running softmax: mx the largest score so far, sum and acc the weights' sum and p . v relative to it.
// acc [head_dim / 16][MR][16], as the DPAS writes it.
template <int HD, int MR>
struct Fold {
  esimd::simd<float, MR * HD> acc;
  esimd::simd<float, MR> mx, sum;

  inline void start() SYCL_ESIMD_FUNCTION {
    acc = 0.f;
    mx = kNone;
    sum = 0.f;
  }
  // The maximum rises to m where it is larger: what is summed so far is scaled down to it.
  inline void raise(esimd::simd<float, MR> m) SYCL_ESIMD_FUNCTION {
    const esimd::simd<float, MR> top = esimd::max<float>(mx, m);
    if ((top > mx).any()) {
      esimd::simd<float, MR> f = exp_cw<MR>(mx - top);
      f.merge(esimd::simd<float, MR>(1.f), top == mx);
      sum *= f;
      esimd::simd<float, MR * 16> fr;
#pragma unroll
      for (int r = 0; r < MR; ++r) fr.template select<16, 1>(r * 16) = static_cast<float>(f[r]);
#pragma unroll
      for (int d = 0; d < HD / 16; ++d) acc.template select<MR * 16, 1>(d * MR * 16) *= fr;
    }
    mx = top;
  }
  // The kSpanSeg positions from `at` (a multiple of it). q [head_dim / 16][MR][16]; k, v: this kv head's tiles.
  inline void take(const esimd::simd<bf16, MR * HD> &q_in, const bf16 *k, const bf16 *v, int at, int cap_tiles, esimd::simd<int, MR> lo,
                   esimd::simd<int, MR> hi) SYCL_ESIMD_FUNCTION {
    constexpr int kTiles = kSpanSeg / kSpanTile;
    constexpr size_t kTileElems = static_cast<size_t>(HD) * kSpanTile;
    esimd::simd<bf16, MR * HD> q = q_in;
    esimd::simd<float, kTiles * MR * 16> sc;  // [tile][row][16 positions]
#pragma unroll
    for (int t = 0; t < kTiles; ++t) {
      const bf16 *kt = k + static_cast<size_t>((at / kSpanTile + t) % cap_tiles) * kTileElems;
      esimd::simd<float, MR * 16> s(0.f);
#pragma unroll
      for (int d = 0; d < HD / 16; ++d) {
        const esimd::simd<bf16, kOperand> b = esimd::block_load<bf16, kOperand>(kt + d * kOperand);
        const esimd::simd<bf16, MR * 16> a = q.template select<MR * 16, 1>(d * MR * 16);
        s = xmx::dpas<8, MR, float, float, bf16, bf16>(s, b, a);
      }
      const esimd::simd<int, 16> p(at + t * kSpanTile, 1);
#pragma unroll
      for (int r = 0; r < MR; ++r) {
        esimd::simd<float, 16> row = s.template select<16, 1>(r * 16);
        row.merge(esimd::simd<float, 16>(kNone), (p < static_cast<int>(lo[r])) | (p >= static_cast<int>(hi[r])));
        s.template select<16, 1>(r * 16) = row;
      }
      sc.template select<MR * 16, 1>(t * MR * 16) = s;
    }
    esimd::simd<float, MR> m;
#pragma unroll
    for (int r = 0; r < MR; ++r) {
      esimd::simd<float, 16> best = sc.template select<16, 1>(r * 16);
#pragma unroll
      for (int t = 1; t < kTiles; ++t) best = esimd::max<float>(best, esimd::simd<float, 16>(sc.template select<16, 1>((t * MR + r) * 16)));
      m[r] = esimd::hmax<float>(best);
    }
    raise(m);
    esimd::simd<bf16, kTiles * MR * 16> w;
#pragma unroll
    for (int t = 0; t < kTiles; ++t) {
#pragma unroll
      for (int r = 0; r < MR; ++r) {
        const esimd::simd<float, 16> s = sc.template select<16, 1>((t * MR + r) * 16);
        esimd::simd<float, 16> e = exp_cw<16>(s - static_cast<float>(mx[r]));
        e.merge(esimd::simd<float, 16>(0.f), s <= 0.5f * kNone);
        sum[r] += esimd::reduce<float>(e, std::plus<>());
        w.template select<16, 1>((t * MR + r) * 16) = e;
      }
    }
#pragma unroll
    for (int t = 0; t < kTiles; ++t) {
      const bf16 *vt = v + static_cast<size_t>((at / kSpanTile + t) % cap_tiles) * kTileElems;
      const esimd::simd<bf16, MR * 16> a = w.template select<MR * 16, 1>(t * MR * 16);
#pragma unroll
      for (int d = 0; d < HD / 16; ++d) {
        const esimd::simd<bf16, kOperand> b = esimd::block_load<bf16, kOperand>(vt + d * kOperand);
        esimd::simd<float, MR * 16> o = acc.template select<MR * 16, 1>(d * MR * 16);
        o = xmx::dpas<8, MR, float, float, bf16, bf16>(o, b, a);
        acc.template select<MR * 16, 1>(d * MR * 16) = o;
      }
    }
  }
};

// Row r's head_dim values at src + r x stride -> [head_dim / 16][MR][16].
template <int HD, int MR>
inline void load_q(esimd::simd<bf16, MR * HD> &q, const bf16 *src, size_t stride, int live) SYCL_ESIMD_FUNCTION {
  q = esimd::simd<bf16, MR * HD>(bf16(0.f));
  for (int r = 0; r < MR; ++r) {
    if (r >= live) break;
#pragma unroll
    for (int d = 0; d < HD / 128; ++d) {
      const esimd::simd<bf16, 128> x = esimd::block_load<bf16, 128>(src + static_cast<size_t>(r) * stride + d * 128);
      esimd::simd<bf16, 128> y = x;
#pragma unroll
      for (int j = 0; j < 8; ++j) q.template select<16, 1>(((d * 8 + j) * MR + r) * 16) = y.template select<16, 1>(j * 16);
    }
  }
}

// acc / sum as bf16, row r at dst + r x stride (r < live).
template <int HD, int MR>
inline void store_out(Fold<HD, MR> &f, bf16 *dst, size_t stride, int live) SYCL_ESIMD_FUNCTION {
  for (int r = 0; r < MR; ++r) {
    if (r >= live) break;
    const float z = f.sum[r];
    const float inv = z > 0.f ? 1.f / z : 0.f;
#pragma unroll
    for (int d = 0; d < HD / 128; ++d) {
      esimd::simd<bf16, 128> o;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const esimd::simd<float, 16> v = f.acc.template select<16, 1>(((d * 8 + j) * MR + r) * 16);
        o.template select<16, 1>(j * 16) = v * inv;
      }
      esimd::block_store<bf16, 128>(dst + static_cast<size_t>(r) * stride + d * 128, o);
    }
  }
}

// A decode row's span [lo, hi) as parts of whole kSpanSeg runs: runs per part, and the parts.
struct Parts {
  int first = 0, per = 1, n = 0;
};
inline Parts parts_of(int lo, int hi) {
  if (hi <= lo) return {};
  const int s0 = lo / kSpanSeg, s1 = (hi - 1) / kSpanSeg + 1, runs = s1 - s0, per = (runs + kSpanParts - 1) / kSpanParts;
  return {s0, per, (runs + per - 1) / per};
}

template <int HD, int MR>
constexpr size_t part_floats() {
  return static_cast<size_t>(MR) * HD + 2 * MR + (64 - 2 * MR);  // acc, then mx and sum in one 64-float tail
}

template <int HD, int MR>
sycl::event attend(sycl::queue &q, const SpanShape &s, const SpanRows &rows, const SpanReach &reach, const bf16 *q_in, const SpanKv &kv, float *scratch,
                   bf16 *out) {
  const SpanRows R = rows;
  const SpanKv K = kv;
  const int sub = s.q_heads / MR, group = s.group(), qd = s.q_dim(), cap_tiles = static_cast<int>(kv.cap / kSpanTile);
  int lo[kSpanRows] = {}, hi[kSpanRows] = {}, most = 1;
  for (int r = 0; r < rows.rows; ++r) {
    lo[r] = reach.lo(rows.pos[r]), hi[r] = reach.hi(rows.pos[r]);
    most = std::max(most, parts_of(lo[r], hi[r]).n);
  }
  struct Span {
    int lo[kSpanRows], hi[kSpanRows];
  } S;
  std::copy_n(lo, kSpanRows, S.lo);
  std::copy_n(hi, kSpanRows, S.hi);
  constexpr size_t kPart = part_floats<HD, MR>();
  const size_t blocks = static_cast<size_t>(rows.rows) * sub, head_elems = static_cast<size_t>(HD) * kv.cap;
  q.parallel_for<SpanPartK<HD, MR>>(sycl::nd_range<1>(blocks * most, 1), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
    const int id = static_cast<int>(it.get_global_id(0)), part = id / static_cast<int>(blocks), b = id % static_cast<int>(blocks);
    const int r = b / sub, h = b % sub * MR;
    const Parts P = parts_of(S.lo[r], S.hi[r]);
    if (part >= P.n) return;
    esimd::simd<bf16, MR * HD> qr;
    load_q<HD, MR>(qr, q_in + static_cast<size_t>(r) * qd + static_cast<size_t>(h) * HD, HD, MR);
    Fold<HD, MR> f;
    f.start();
    const size_t base = static_cast<size_t>(R.slot[r]) * K.stride + static_cast<size_t>(h / group) * head_elems;
    const int end = (S.hi[r] - 1) / kSpanSeg + 1, g1 = P.first + (part + 1) * P.per < end ? P.first + (part + 1) * P.per : end;
    for (int g = P.first + part * P.per; g < g1; ++g)
      f.take(qr, K.k + base, K.v + base, g * kSpanSeg, cap_tiles, esimd::simd<int, MR>(S.lo[r]), esimd::simd<int, MR>(S.hi[r]));
    float *o = scratch + (static_cast<size_t>(b) * kSpanParts + part) * kPart;
#pragma unroll
    for (int d = 0; d < MR * HD / 64; ++d) esimd::block_store<float, 64>(o + d * 64, f.acc.template select<64, 1>(d * 64));
    esimd::simd<float, 64> tail(0.f);
    tail.template select<MR, 1>(0) = f.mx;
    tail.template select<MR, 1>(MR) = f.sum;
    esimd::block_store<float, 64>(o + MR * HD, tail);
  });
  return q.parallel_for<SpanMergeK<HD, MR>>(sycl::nd_range<1>(blocks, 1), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
    const int b = static_cast<int>(it.get_global_id(0)), r = b / sub, h = b % sub * MR;
    const Parts P = parts_of(S.lo[r], S.hi[r]);
    Fold<HD, MR> f;
    f.start();
    for (int part = 0; part < P.n; ++part) {
      const float *o = scratch + (static_cast<size_t>(b) * kSpanParts + part) * kPart;
      esimd::simd<float, 64> tail = esimd::block_load<float, 64>(o + MR * HD);
      const esimd::simd<float, MR> pm = tail.template select<MR, 1>(0), ps = tail.template select<MR, 1>(MR);
      f.raise(pm);
      esimd::simd<float, MR> w = exp_cw<MR>(pm - f.mx);
      w.merge(esimd::simd<float, MR>(1.f), pm == f.mx);
      f.sum += ps * w;
      esimd::simd<float, MR * 16> wr;
#pragma unroll
      for (int i = 0; i < MR; ++i) wr.template select<16, 1>(i * 16) = static_cast<float>(w[i]);
#pragma unroll
      for (int d = 0; d < HD / 16; ++d) f.acc.template select<MR * 16, 1>(d * MR * 16) += esimd::block_load<float, MR * 16>(o + d * MR * 16) * wr;
    }
    store_out<HD, MR>(f, out + static_cast<size_t>(r) * qd + static_cast<size_t>(h) * HD, HD, MR);
  });
}

template <int HD, int MR>
sycl::event attend_run(sycl::queue &q, const SpanShape &s, const SpanRows &rows, const SpanReach &reach, const bf16 *q_in, const SpanKv &kv, bf16 *out) {
  const int n = rows.rows, p0 = rows.pos[0], qh = s.q_heads, group = s.group(), qd = s.q_dim(), cap_tiles = static_cast<int>(kv.cap / kSpanTile);
  const int blocks = (n + MR - 1) / MR;
  const size_t head_elems = static_cast<size_t>(HD) * kv.cap, slot_off = static_cast<size_t>(rows.slot[0]) * kv.stride;
  const SpanKv K = kv;
  const SpanReach W = reach;
  return q.parallel_for<SpanRunK<HD, MR>>(sycl::nd_range<1>(static_cast<size_t>(blocks) * qh, 1), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
    const int id = static_cast<int>(it.get_global_id(0)), b = id / qh, h = id % qh, r0 = b * MR, live = n - r0 < MR ? n - r0 : MR;
    esimd::simd<bf16, MR * HD> qr;
    const bf16 *src = q_in + static_cast<size_t>(r0) * qd + static_cast<size_t>(h) * HD;
    load_q<HD, MR>(qr, src, static_cast<size_t>(qd), live);
    esimd::simd<int, MR> lo(0), hi(0);
    for (int r = 0; r < live; ++r) lo[r] = W.lo(p0 + r0 + r), hi[r] = W.hi(p0 + r0 + r);
    Fold<HD, MR> f;
    f.start();
    const size_t base = slot_off + static_cast<size_t>(h / group) * head_elems;
    const int g0 = W.lo(p0 + r0) / kSpanSeg, last = W.hi(p0 + r0 + live - 1);
    for (int g = g0; g * kSpanSeg < last; ++g) f.take(qr, K.k + base, K.v + base, g * kSpanSeg, cap_tiles, lo, hi);
    store_out<HD, MR>(f, out + static_cast<size_t>(r0) * qd + static_cast<size_t>(h) * HD, static_cast<size_t>(qd), live);
  });
}

void check(const SpanShape &s, const SpanRows &rows, const SpanReach &reach, const SpanKv &kv, int max_rows) {
  if (!s.valid()) throw std::invalid_argument("gqa_span: heads x dim not built (head_dim 256 / 512)");
  if (rows.rows < 1 || rows.rows > max_rows) throw std::invalid_argument("gqa_span: rows");
  if (kv.cap < kSpanSeg || kv.cap % kSpanSeg) throw std::invalid_argument("gqa_span: the KV holds a multiple of 32 positions");
  const int n = rows.run ? 1 : rows.rows;
  for (int r = 0; r < n; ++r) {
    const int64_t last = rows.run ? rows.pos[0] + rows.rows - 1ll : rows.pos[r];
    if (rows.pos[r] < 0 || last >= kSpanMaxPos) throw std::invalid_argument("gqa_span: position");
    if (last >= kv.cap && (reach.window <= 0 || reach.window - 1 + (rows.run ? rows.rows : 1) > kv.cap))
      throw std::invalid_argument("gqa_span: the ring does not hold the rows' reach");
  }
}

}  // namespace

sycl::event span_qkv(sycl::queue &q, const SpanShape &s, const SpanRows &rows, const float *qkv, int ld, bool v_from_k, const bf16 *q_norm,
                     const bf16 *k_norm, const SpanRope &rope, const SpanKv *kv, bf16 *q_out) {
  if (!s.valid() || rows.rows < 1 || (!rows.run && rows.rows > kSpanRows)) throw std::invalid_argument("span_qkv: shape or rows");
  const int hd = s.head_dim, qh = s.q_heads, kh = kv ? s.kv_heads : 0, heads = qh + 2 * kh, rd = s.rope_dims;
  const SpanRows R = rows;
  const SpanKv K = kv ? *kv : SpanKv{};
  const float eps = s.eps;
  const int cap_tiles = kv ? static_cast<int>(kv->cap / kSpanTile) : 1;
  const int qd = s.q_dim(), kd = s.kv_dim();
  if (rd % 16) throw std::invalid_argument("span_qkv: rope_dims in runs of 16");
  const sycl::nd_range<1> nd(static_cast<size_t>(rows.rows) * heads, 1);
  // One work-item per (row, head): its head_dim values in registers. The kernel lambda captures the row arrays itself: held
  // in a second closure that the kernel captures by copy, they are read back wrong (IGC 2.43.10: wrong rows, lost device).
  const auto go = [&](auto dim) {
    constexpr int HD = decltype(dim)::value;
    return q.parallel_for<SpanQkvK<HD>>(nd, [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
      constexpr int H = HD / 2;
      const int id = static_cast<int>(it.get_global_id(0)), r = id / heads, h = id % heads;
      const int kind = h < qh ? 0 : h < qh + kh ? 1 : 2, head = kind == 0 ? h : kind == 1 ? h - qh : h - qh - kh;
      const int pos = R.run ? R.pos[0] + r : R.pos[r], slot = R.run ? R.slot[0] : R.slot[r];
      const int col = kind == 0 ? head * HD : qd + (kind == 2 && !v_from_k ? kd : 0) + head * HD;
      esimd::simd<float, HD> x;
#pragma unroll
      for (int d = 0; d < HD / 64; ++d) x.template select<64, 1>(d * 64) = esimd::block_load<float, 64>(qkv + static_cast<size_t>(r) * ld + col + d * 64);
      const esimd::simd<bf16, HD> xb = x;
      x = xb;
      float ss = 0.f;
#pragma unroll
      for (int d = 0; d < HD / 64; ++d) {
        const esimd::simd<float, 64> y = x.template select<64, 1>(d * 64);
        ss += esimd::reduce<float>(esimd::simd<float, 64>(y * y), std::plus<>());
      }
      const float rs = 1.f / sycl::ext::intel::esimd::sqrt(ss / HD + eps);
      x *= rs;
      if (kind != 2) {
        const bf16 *g = kind == 0 ? q_norm : k_norm;
#pragma unroll
        for (int d = 0; d < HD / 64; ++d) x.template select<64, 1>(d * 64) *= load_bf16<64>(g + d * 64);
      }
      const esimd::simd<bf16, HD> nb = x;
      x = nb;
      if (kind != 2) {
        const float *c = rope.coarse + static_cast<size_t>(pos / kRopeFine) * rd * 2, *f = rope.fine + static_cast<size_t>(pos % kRopeFine) * rd * 2;
        for (int i = 0; i < rd; i += 16) {  // rope_dims in runs of 16 pairs
          esimd::simd<float, 32> cv = esimd::block_load<float, 32>(c + i * 2), fv = esimd::block_load<float, 32>(f + i * 2);
          const esimd::simd<float, 16> cc = cv.template select<16, 2>(0), cs = cv.template select<16, 2>(1), fc = fv.template select<16, 2>(0),
                                       fs = fv.template select<16, 2>(1);
          const esimd::simd<float, 16> co = cc * fc - cs * fs, si = cs * fc + cc * fs;
          const esimd::simd<float, 16> a = x.template select<16, 1>(i), b = x.template select<16, 1>(H + i);
          x.template select<16, 1>(i) = a * co - b * si;
          x.template select<16, 1>(H + i) = b * co + a * si;
        }
      }
      esimd::simd<bf16, HD> o = x;
      if (kind == 0) {
#pragma unroll
        for (int d = 0; d < HD / 128; ++d)
          esimd::block_store<bf16, 128>(q_out + static_cast<size_t>(r) * qd + static_cast<size_t>(head) * HD + d * 128, o.template select<128, 1>(d * 128));
        return;
      }
      const int at = pos % (cap_tiles * kSpanTile), lane = at % kSpanTile;
      bf16 *base = (kind == 1 ? K.k : K.v) + static_cast<size_t>(slot) * K.stride + (static_cast<size_t>(head) * cap_tiles + at / kSpanTile) * (static_cast<size_t>(HD) * kSpanTile);
      if (kind == 1) {  // [HD / 2][16][2]: a position's pairs, 16 pairs apart
        esimd::simd<uint32_t, H> v = o.template bit_cast_view<uint32_t>().read();
#pragma unroll
        for (int d = 0; d < H / 16; ++d) {
          const esimd::simd<uint32_t, 16> off(static_cast<uint32_t>((d * 16 * 32 + lane * 2) * 2), 64u);
          esimd::scatter<uint32_t, 16>(reinterpret_cast<uint32_t *>(base), off, v.template select<16, 1>(d * 16));
        }
      } else {  // [HD / 16][8][16][2]: 16 dims, 2 apart
        esimd::simd<uint16_t, HD> v = o.template bit_cast_view<uint16_t>().read();
#pragma unroll
        for (int d = 0; d < HD / 16; ++d) {
          const esimd::simd<uint32_t, 16> off(static_cast<uint32_t>((d * 256 + (lane / 2) * 32 + (lane & 1)) * 2), 4u);
          esimd::scatter<uint16_t, 16>(reinterpret_cast<uint16_t *>(base), off, v.template select<16, 1>(d * 16));
        }
      }
    });
  };
  if (hd == 256) return go(std::integral_constant<int, 256>{});
  return go(std::integral_constant<int, 512>{});
}

size_t span_scratch_floats(const SpanShape &s, int rows) {
  const int mr = s.head_dim == 256 ? 2 : 4;
  return static_cast<size_t>(rows) * (s.q_heads / mr) * kSpanParts * (static_cast<size_t>(mr) * s.head_dim + 64);
}

sycl::event span_attend(sycl::queue &q, const SpanShape &s, const SpanRows &rows, const SpanReach &reach, const bf16 *q_in, const SpanKv &kv, float *scratch,
                        bf16 *out) {
  check(s, rows, reach, kv, kSpanRows);
  if (rows.run) throw std::invalid_argument("span_attend: a run of rows takes span_attend_run");
  if (s.head_dim == 256) return attend<256, 2>(q, s, rows, reach, q_in, kv, scratch, out);
  return attend<512, 4>(q, s, rows, reach, q_in, kv, scratch, out);
}

sycl::event span_attend_run(sycl::queue &q, const SpanShape &s, const SpanRows &rows, const SpanReach &reach, const bf16 *q_in, const SpanKv &kv, bf16 *out) {
  check(s, rows, reach, kv, 1 << 20);
  if (!rows.run) throw std::invalid_argument("span_attend_run: a run of consecutive rows");
  if (s.head_dim == 256) return attend_run<256, 8>(q, s, rows, reach, q_in, kv, out);
  return attend_run<512, 4>(q, s, rows, reach, q_in, kv, out);
}

}  // namespace xenithium::kernels
