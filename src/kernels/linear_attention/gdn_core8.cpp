// Xenithium · the GDN decode core's 8-row instances (an 8-row verify of one sequence for the DFlash 2
// drafter, its draft trees, and every step after an accept of more than 4 rows), and the 8-row tree instance run as
// calls over a 9-16-row segment (CHUNK). Compiled at 128 GRF with the other static kernels: the staged rows live in
// shared local memory and nothing spills. A 256-GRF instance would sit between the GDN projections' 128-GRF launches in
// every GDN layer and pay a register-file switch on both sides, and from three segments its grid (32 items per segment
// and value head) outgrows the threads a 256-GRF card holds at once.
#include "linear_attention/gdn_core.hpp"

#include <map>
#include <mutex>

namespace xenithium::kernels::gdn_detail {

template <bool SWISH>
sycl::event core_launch8(sycl::queue &q, const GdnShape &s, int rows, const bf16 *x, const GdnWeights &w, const GdnState &st, int parity, const float *ystep,
                         bf16 *core_out) {
  return core_launch_km<SWISH, kGdnMaxRows>(q, s, rows, x, w, st, parity, ystep, core_out);
}

template <bool SWISH>
sycl::event core_launch8_tree(sycl::queue &q, const GdnShape &s, int rows, const bf16 *x, const GdnWeights &w, const GdnState &st, int parity,
                              const float *ystep, bf16 *core_out) {
  return core_abi<SWISH, kGdnMaxRows, kGdnMaxRows, kGdnMaxRows, true>(q, s, rows, x, w, st, parity, ystep, core_out);
}

template <bool SWISH>
sycl::event core_launch_chunk16(sycl::queue &q, const GdnShape &s, int rows, const bf16 *x, const GdnWeights &w, const GdnState &st, int parity,
                                const float *ystep, bf16 *core_out) {
  constexpr int kPerIter = (kD / kVR) * 16, M = kGdnMaxRows;
  const int calls = st.accept_max > M ? 3 : 2;
  // the mid-replay window of a replay past 8 rows (call 0 -> call 1), per card queue: written before it is read. Only
  // that case needs it (nullptr otherwise: no segment with a replay of at most 8 rows touches it)
  bf16 *wmid = nullptr;
  if (calls == 3) {
    static std::mutex mu;
    static std::map<const void *, std::pair<bf16 *, size_t>> wm;
    std::lock_guard<std::mutex> lk(mu);
    auto &e = wm[static_cast<const void *>(&q)];
    const size_t need = static_cast<size_t>(kMaxSegs) * (st.slot_win ? st.slot_win : gdn_win_elems(s));
    if (e.second < need) e.first = sycl::malloc_device<bf16>(need, q), e.second = need;
    wmid = e.first;
  }
  sycl::event ev;
  for (int c = 0; c < calls; ++c) {
    if (s.hidden == 10 * kPerIter) ev = core<kVR, SWISH, M, M, 10, M, true, true>(q, s, rows, x, w, st, parity, ystep, core_out, c, wmid);
    else if (s.hidden == 8 * kPerIter) ev = core<kVR, SWISH, M, M, 8, M, true, true>(q, s, rows, x, w, st, parity, ystep, core_out, c, wmid);
    else ev = core<kVR, SWISH, M, M, 0, M, true, true>(q, s, rows, x, w, st, parity, ystep, core_out, c, wmid);
  }
  return ev;
}

template sycl::event core_launch8_tree<true>(sycl::queue &, const GdnShape &, int, const bf16 *, const GdnWeights &, const GdnState &, int, const float *, bf16 *);
template sycl::event core_launch8_tree<false>(sycl::queue &, const GdnShape &, int, const bf16 *, const GdnWeights &, const GdnState &, int, const float *, bf16 *);
template sycl::event core_launch8<true>(sycl::queue &, const GdnShape &, int, const bf16 *, const GdnWeights &, const GdnState &, int, const float *, bf16 *);
template sycl::event core_launch8<false>(sycl::queue &, const GdnShape &, int, const bf16 *, const GdnWeights &, const GdnState &, int, const float *, bf16 *);
template sycl::event core_launch_chunk16<true>(sycl::queue &, const GdnShape &, int, const bf16 *, const GdnWeights &, const GdnState &, int, const float *,
                                               bf16 *);
template sycl::event core_launch_chunk16<false>(sycl::queue &, const GdnShape &, int, const bf16 *, const GdnWeights &, const GdnState &, int, const float *,
                                                bf16 *);

}  // namespace xenithium:kernels:gdn_detail
