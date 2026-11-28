// Xenithium · GDN decode core, 8-row shapes at 4 value rows per item in the 128-GRF library (two work-groups per Xe core, the default; XEN_GDN_CORE128=0 off).

#include "linear_attention/gdn_core.hpp"

#include <map>
#include <mutex>

namespace xenithium::kernels::gdn_detail {

template <bool SWISH>
sycl::event core_launch8_v2(sycl::queue &q, const GdnShape &s, int rows, const bf16 *x, const GdnWeights &w, const GdnState &st, int parity,
                            const float *ystep, bf16 *core_out) {
  return core_launch_km<SWISH, kGdnMaxRows, kVR, 1>(q, s, rows, x, w, st, parity, ystep, core_out);
}
template <bool SWISH>
sycl::event core_launch8_tree_v2(sycl::queue &q, const GdnShape &s, int rows, const bf16 *x, const GdnWeights &w, const GdnState &st, int parity,
                                 const float *ystep, bf16 *core_out) {
  return core_abi<SWISH, kGdnMaxRows, kGdnMaxRows, kGdnMaxRows, true, kVR, 1>(q, s, rows, x, w, st, parity, ystep, core_out);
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
    if (s.hidden == 10 * kPerIter) ev = core<kVR, SWISH, M, M, 10, M, true, 1, true>(q, s, rows, x, w, st, parity, ystep, core_out, c, wmid);
    else if (s.hidden == 8 * kPerIter) ev = core<kVR, SWISH, M, M, 8, M, true, 1, true>(q, s, rows, x, w, st, parity, ystep, core_out, c, wmid);
    else ev = core<kVR, SWISH, M, M, 0, M, true, 1, true>(q, s, rows, x, w, st, parity, ystep, core_out, c, wmid);
  }
  return ev;
}
#define XEN_GDN_V2_INST(name, sw) \
  template sycl::event name<sw>(sycl::queue &, const GdnShape &, int, const bf16 *, const GdnWeights &, const GdnState &, int, const float *, bf16 *);
XEN_GDN_V2_INST(core_launch8_v2, true)
XEN_GDN_V2_INST(core_launch8_v2, false)
XEN_GDN_V2_INST(core_launch8_tree_v2, true)
XEN_GDN_V2_INST(core_launch8_tree_v2, false)
XEN_GDN_V2_INST(core_launch_chunk16, true)
XEN_GDN_V2_INST(core_launch_chunk16, false)

}  // namespace xenithium::kernels::gdn_detail
