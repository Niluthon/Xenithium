// Gate for the GeGLU (kernels/gemm/geglu.hpp) against its host reference, bit for bit: both models' and the drafter's
// widths, 1, 3 and 33 rows, gates of every size (zero, tiny, past the table's linear range, infinite); nothing behind the
// rows is written. The table against gelu_tanh in double: rounded to fp32 from a double that another form of the function confirms.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <vector>

#include "xenithium/kernels/gemm/geglu.hpp"
#include "xenithium/kernels/pack.hpp"
#include "xenithium/rt/device.hpp"

namespace {
namespace k = xenithium::kernels;
using bf16 = sycl::ext::oneapi::bfloat16;
using MK = xenithium::l0::MemKind;

int g_failures = 0;
void expect(bool ok, const std::string &what) {
  std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
  if (!ok) ++g_failures;
}
constexpr uint16_t kPoison = 0x7f55;
}  // namespace

int main() {
  try {
    const std::vector<float> tab = k::gelu_tanh_table();
    double worst = 0;
    bool zeroed = true;
    const auto bits_of = [&](uint16_t g) {
      uint32_t b;
      std::memcpy(&b, &tab[g], 4);
      return b;
    };
    for (int i = 0; i < k::kGeluTableSize; ++i) {
      if ((i & 0x7f80) == 0x7f80) continue;  // infinities and NaNs, by their bits: this file is compiled with fast math
      const double g = k::bf16_value(static_cast<uint16_t>(i));
      if (std::fabs(g) > 1e6) continue;
      // 0.5 g (1 + tanh(x)) as g / (1 + exp(-2 x)): another form than the table's own, with no cancellation
      const double ref = g / (1 + std::exp(-2 * std::sqrt(2 / M_PI) * (g + 0.044715 * g * g * g)));
      if (std::fabs(ref) < 2 * static_cast<double>(std::numeric_limits<float>::min())) {  // where the table gives 0, not a subnormal
        const double t = tab[static_cast<size_t>(i)];
        zeroed &= t == 0 || (std::fabs(t) >= static_cast<double>(std::numeric_limits<float>::min()) && std::fabs(t - ref) <= 0x1p-149);
        continue;
      }
      const double ulp = std::ldexp(1.0, std::ilogb(ref) - 23);
      // the table's own form loses 1 + tanh(x) below a double's ulp of 1: |g| 2^-52 of slack beside the rounding
      worst = std::max(worst, (std::fabs(static_cast<double>(tab[static_cast<size_t>(i)]) - ref) - std::fabs(g) * 0x1p-52) / ulp);
    }
    char b[32];
    std::snprintf(b, sizeof b, "%.3f", worst);
    expect(static_cast<int>(tab.size()) == k::kGeluTableSize && worst <= 0.51 && zeroed && (bits_of(0x7fc0) & 0x7fffffffu) > 0x7f800000u && bits_of(1) == 0 && bits_of(0) == 0 &&
               bits_of(0x7f80) == 0x7f800000u && (bits_of(0xff80) << 1) == 0 && (bits_of(k::bf16_bits(-1e30f)) << 1) == 0,
           std::string("the table vs gelu_tanh in double: worst ") + b + " fp32 ulp (<= 0.51); NaN, 0, a subnormal and the far ends as defined");

    const auto loader = xenithium::l0::Loader::open();
    xenithium::Device dev = xenithium::Device::open(loader, 0);
    sycl::queue &q = dev.compute();
    float *dtab = dev.alloc<float>(tab.size(), MK::Device);
    q.memcpy(dtab, tab.data(), tab.size() * 4).wait();
    std::mt19937 rng(5);
    std::normal_distribution<float> nd;
    for (const int n : {8192, 2112, 1056, 21504, 10752, 1})
      for (const int rows : {1, 3, 33}) {
        const size_t all = static_cast<size_t>(rows) * n;
        std::vector<float> gu(all * 2);
        for (auto &v : gu) v = 2.5f * nd(rng);
        // special gates and ups in the first row's first columns
        const float special[] = {0.f, -0.f, 1e-30f, -1e-30f, 40.f, -40.f, 3e38f, -3e38f, std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity()};
        for (int i = 0; i < std::min<int>(n, std::size(special)); ++i) gu[static_cast<size_t>(i)] = special[i];
        if (n > 16) gu[static_cast<size_t>(n) + 12] = 0.f, gu[static_cast<size_t>(n) + 13] = -2e38f;
        float *dgu = dev.alloc<float>(std::max<size_t>(gu.size(), 1024), MK::Device);
        bf16 *dh = dev.alloc<bf16>(std::max<size_t>(all + n, 2048), MK::Device);
        q.memcpy(dgu, gu.data(), gu.size() * 4).wait();
        q.fill(reinterpret_cast<uint16_t *>(dh), kPoison, all + static_cast<size_t>(n)).wait();
        k::geglu(q, rows, n, dgu, dtab, dh).wait();
        std::vector<uint16_t> got(all + static_cast<size_t>(n)), ref(all);
        q.memcpy(got.data(), dh, got.size() * 2).wait();
        k::geglu_ref(rows, n, gu.data(), tab.data(), ref.data());
        size_t off = 0;
        for (size_t i = 0; i < all; ++i) off += got[i] != ref[i] && !(std::isnan(k::bf16_value(got[i])) && std::isnan(k::bf16_value(ref[i])));
        expect(off == 0 && std::all_of(got.begin() + static_cast<ptrdiff_t>(all), got.end(), [](uint16_t x) { return x == kPoison; }),
               "geglu " + std::to_string(rows) + " x " + std::to_string(n) + " == the reference (" + std::to_string(off) + " values off), nothing past the rows");
        dev.release(dgu), dev.release(dh);
      }
    dev.release(dtab);
  } catch (const std::exception &e) {
    std::fprintf(stderr, "geglu: %s\n", e.what());
    return 1;
  }
  std::printf(g_failures ? "FAIL: %d failure(s)\n" : "PASS\n", g_failures);
  return g_failures ? 1 : 0;
}
