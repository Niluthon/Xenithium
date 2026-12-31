// Xenithium · grouped-query attention over a span of positions, bf16 KV, head_dim 256 / 512 (arch gemma4).
//
// q and k are RMS-normed per head with a gain, v without one; the rotary turns the first `rope_dims` of the head_dim / 2
// pairs (x[i], x[i + head_dim / 2]); scores are plain q . k (no 1 / sqrt(d)). A row at position p reads the KV positions
// [lo, hi) it is given: a window, the whole prefix, or (a drafter that reads its target's KV) the prefix without p.
//
// KV of one (layer, slot): `cap` positions (a multiple of 16), position p in slot p % cap, so a layer whose window is
// shorter than the context keeps a ring. Per kv head, tiles of 16 positions:
//   K  [tile][head_dim / 2][16 positions][2]           the DPAS operand of q . k (the pair = two dims)
//   V  [tile][head_dim / 16][8][16 dims][2]            the DPAS operand of p . v (the pair = two positions)
// A ring must hold what every row of a call reads and all the call writes: cap >= window - 1 + rows.
//
// Rounding points: the projections, normed q / k / v and rotated q / k are bf16; scores, the softmax and the sums fp32;
// the weights bf16 before the V product, relative to the running maximum. A row's softmax folds its positions in
// aligned runs of kSpanSeg in ascending order, so its bits depend on (position, lo, hi) alone: not on the rows beside it,
// where it sits in a call, or cap. The decode body cuts a row's span into parts by (lo, hi) alone and folds them in order.
#pragma once

#include <cstddef>
#include <cstdint>

#include <sycl/sycl.hpp>

#include "xenithium/kernels/attention/gqa_span_ref.hpp"

namespace xenithium::kernels {

using span_bf16 = sycl::ext::oneapi::bfloat16;

inline constexpr int kSpanTile = 16;    // positions per KV tile
inline constexpr int kSpanSeg = 32;     // positions per softmax fold
inline constexpr int kSpanRows = 32;    // most rows of a decode call
inline constexpr int kSpanParts = 32;   // most parts of a decode row's span

// bf16 elements of one slot's K (or V) at `cap` positions.
inline constexpr size_t span_kv_elems(int kv_dim, int64_t cap) { return static_cast<size_t>(kv_dim) * static_cast<size_t>(cap); }

// One layer's KV: slot s at k + s x stride (stride = span_kv_elems).
struct SpanKv {
  span_bf16 *k = nullptr, *v = nullptr;
  size_t stride = 0;
  int64_t cap = 0;
};

// The rotary tables on the device (span_rope_tables).
struct SpanRope {
  const float *coarse = nullptr, *fine = nullptr;
};

// The rows of a call. Decode: row r is position pos[r] of slot[r]. Prefill (run): row r is position pos[0] + r of slot[0].
struct SpanRows {
  int rows = 0;
  bool run = false;
  int32_t slot[kSpanRows] = {};
  int32_t pos[kSpanRows] = {};
};

// The projections -> q (and K / V in the KV). qkv fp32 [rows][ld]: the q heads, the kv heads' k, then their v; v_from_k:
// no v columns, V is made of the k columns. kv null: q alone (a drafter). q_out bf16 [rows][q_heads][head_dim].
sycl::event span_qkv(sycl::queue &q, const SpanShape &s, const SpanRows &rows, const float *qkv, int ld, bool v_from_k, const span_bf16 *q_norm,
                     const span_bf16 *k_norm, const SpanRope &rope, const SpanKv *kv, span_bf16 *q_out);

// What a row at position p reads: [max(0, p + 1 - window), p + 1), or without p itself (past): [max(0, p + 1 - window), p).
struct SpanReach {
  int64_t window = 0;  // 0 = every position
  bool past = false;
  int lo(int p) const { return window > 0 && p + 1 > window ? static_cast<int>(p + 1 - window) : 0; }
  int hi(int p) const { return past ? p : p + 1; }
};

// out bf16 [rows][q_dim] of a decode call (rows <= kSpanRows). scratch: span_scratch_floats(s, rows) fp32.
size_t span_scratch_floats(const SpanShape &s, int rows);
sycl::event span_attend(sycl::queue &q, const SpanShape &s, const SpanRows &rows, const SpanReach &reach, const span_bf16 *q_in, const SpanKv &kv,
                        float *scratch, span_bf16 *out);
// The same for a prompt call's run of rows: one launch, blocks of rows each folding its whole span.
sycl::event span_attend_run(sycl::queue &q, const SpanShape &s, const SpanRows &rows, const SpanReach &reach, const span_bf16 *q_in, const SpanKv &kv,
                            span_bf16 *out);

}  // namespace xenithium::kernels
