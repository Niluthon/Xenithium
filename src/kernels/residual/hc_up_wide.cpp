// Xenithium · the prompt's HC up GEMM + gate mix on 256-GRF threads (hc_up_wide.hpp).
#include "hc_up_wide.hpp"

#include <stdexcept>

#include "xenithium/util/env.hpp"

namespace xenithium::kernels {

bool hc_up_mix_wide_takes(const HcShape &s, const DenseWeights &up) {
  static const bool on = util::env_unless_zero("XEN_HC_PF_WIDE");
  return on && s.streams == 4 && s.hidden % 16 == 0 && s.lowrank % 128 == 0 && up.kind == DenseKind::i8 && up.scale && up.n == s.width() && up.k == s.lowrank;
}

sycl::event hc_up_mix_wide(sycl::queue &q, const HcShape &s, int m, const DenseWeights &up, const hc_bf16 *sv, const hc_bf16 *xn, hc_bf16 *out) {
  if (m < 1 || !hc_up_mix_wide_takes(s, up)) throw std::invalid_argument("hc_up_mix_wide: unsupported shape");
  return hc_wide::up_mix_wide<32>(q, s, m, up, sv, xn, out);
}

}  // namespace xenithium::kernels
