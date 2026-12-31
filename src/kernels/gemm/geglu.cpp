// See xenithium/kernels/gemm/geglu.hpp.
#include "xenithium/kernels/gemm/geglu.hpp"

#include <stdexcept>

namespace xenithium::kernels {
namespace {
using bf16 = sycl::ext::oneapi::bfloat16;
class GegluK;
}  // namespace

sycl::event geglu(sycl::queue &q, int rows, int n, const float *gu, const float *tab, bf16 *h) {
  if (rows < 1 || n < 1) throw std::invalid_argument("geglu: shape");
  return q.parallel_for<GegluK>(sycl::range<1>(static_cast<size_t>(rows) * n), [=](sycl::id<1> id) {
    const size_t i = id[0], r = i / static_cast<size_t>(n), c = i % static_cast<size_t>(n);
    const float *g = gu + r * 2 * static_cast<size_t>(n) + c;
    h[i] = bf16(tab[sycl::bit_cast<uint16_t>(bf16(g[0]))] * static_cast<float>(bf16(g[n])));
  });
}

}  // namespace xenithium::kernels
