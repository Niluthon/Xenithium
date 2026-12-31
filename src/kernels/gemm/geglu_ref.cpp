// See xenithium/kernels/gemm/geglu_ref.hpp.
#include "xenithium/kernels/gemm/geglu_ref.hpp"

#include <cmath>
#include <cstddef>
#include <limits>

#include "xenithium/kernels/pack.hpp"

namespace xenithium::kernels {

std::vector<float> gelu_tanh_table() {
  std::vector<float> t(kGeluTableSize);
  for (int i = 0; i < kGeluTableSize; ++i) {
    const double g = bf16_value(static_cast<uint16_t>(i));
    if (std::isnan(g) || g > 1e6) t[static_cast<size_t>(i)] = static_cast<float>(g);
    else if (g < -1e6) t[static_cast<size_t>(i)] = -0.f;
    else t[static_cast<size_t>(i)] = static_cast<float>(0.5 * g * (1 + std::tanh(std::sqrt(2 / M_PI) * (g + 0.044715 * g * g * g))));
    // no subnormal entries: the card's product would not be the host's
    if (std::fabs(t[static_cast<size_t>(i)]) < std::numeric_limits<float>::min()) t[static_cast<size_t>(i)] = std::copysign(0.f, t[static_cast<size_t>(i)]);
  }
  return t;
}

void geglu_ref(int rows, int n, const float *gu, const float *tab, uint16_t *h) {
  for (int r = 0; r < rows; ++r)
    for (int c = 0; c < n; ++c) {
      const float *g = gu + static_cast<size_t>(r) * 2 * n + c;
      h[static_cast<size_t>(r) * n + c] = bf16_bits(tab[bf16_bits(g[0])] * bf16_value(bf16_bits(g[n])));
    }
}

}  // namespace xenithium::kernels
