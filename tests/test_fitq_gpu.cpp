// FITQ device unpack + int8 GEMM gate on the B70.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include <sycl/sycl.hpp>

#include "xenithium/fitq/container.hpp"
#include "xenithium/fitq/decode.hpp"
#include "xenithium/fitq/unpack.hpp"
#include "xenithium/kernels/gemm/int8_gemm.hpp"
#include "xenithium/kernels/pack.hpp"

namespace fs = std::filesystem;
using namespace xenithium::fitq;

namespace {

int fails = 0;
void check(bool ok, const std::string &what) {
  std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
  if (!ok) ++fails;
}

std::vector<uint8_t> read_file(const fs::path &p) {
  std::ifstream f(p, std::ios::binary | std::ios::ate);
  if (!f) return {};
  std::vector<uint8_t> b(static_cast<size_t>(f.tellg()));
  f.seekg(0);
  f.read(reinterpret_cast<char *>(b.data()), static_cast<std::streamsize>(b.size()));
  return b;
}

float f16(uint16_t h) {
  const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
  const uint32_t exp = (h >> 10) & 0x1fu, mant = h & 0x3ffu;
  uint32_t u;
  if (exp == 0) {
    const float v = static_cast<float>(mant) * 5.9604645e-8f;
    std::memcpy(&u, &v, 4);
    u |= sign;
  } else if (exp == 31) {
    u = sign | 0x7f800000u | (mant << 13);
  } else {
    u = sign | ((exp - 15 + 127) << 23) | (mant << 13);
  }
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}

}  // namespace

int main(int argc, char **argv) {
  const char *env_vec = std::getenv("XEN_FITQ_VECTORS");
  const char *env_case = std::getenv("XEN_FITQ_CASE");
#ifdef XENITHIUM_FITQ_VECTORS
  const char *def_vec = XENITHIUM_FITQ_VECTORS;
#else
  const char *def_vec = "../fitq-official/vectors";
#endif
#ifdef XENITHIUM_FITQ_CASE
  const char *def_case = XENITHIUM_FITQ_CASE;
#else
  const char *def_case = "../fitq-sycl/case";
#endif
  const fs::path vec = argc > 1 ? argv[1] : (env_vec ? env_vec : def_vec);
  const fs::path case_dir = argc > 2 ? argv[2] : (env_case ? env_case : def_case);
  if (!fs::exists(vec / "ends.fitq")) {
    std::printf("SKIP: FITQ vectors not found at %s\n", vec.c_str());
    return 0;
  }

  try {
    sycl::queue q{sycl::gpu_selector_v};
    std::printf("device: %s\n", q.get_device().get_info<sycl::info::device::name>().c_str());

    const Index ends((vec / "ends.fitq").string());
    const auto &lm = ends.at("lm_head.weight");
    const int N = static_cast<int>(lm.N), K = static_cast<int>(lm.K);
    const Code code = code_from_name(lm.code.c_str());
    const auto raw_words = ends.read_part(lm, "streams");
    std::vector<uint32_t> words(raw_words.size() / 4);
    std::memcpy(words.data(), raw_words.data(), raw_words.size());

    uint32_t *d_words = sycl::malloc_device<uint32_t>(words.size(), q);
    int8_t *d_w = sycl::malloc_device<int8_t>(static_cast<size_t>(N) * K, q);
    q.memcpy(d_words, words.data(), words.size() * sizeof(uint32_t)).wait();
    unpack_packed_to_vnni(q, d_words, N, K, code, true, d_w).wait();

    const auto ref_signed = unpack_matrix_signed(ends, lm);
    std::vector<int8_t> ref_vnni(ref_signed.size());
    xenithium::kernels::pack_weights_vnni(ref_signed.data(), N, K, ref_vnni.data());
    std::vector<int8_t> got_vnni(ref_vnni.size());
    q.memcpy(got_vnni.data(), d_w, got_vnni.size()).wait();
    check(got_vnni == ref_vnni, "device packed unpack == host VNNI reference");

    // plain8 unpack on the drafter vector.
    const Index drafter((vec / "drafter.fitq").string());
    const auto &p8 = drafter.at("mtp_drafter.fc.weight");
    const int PN = static_cast<int>(p8.N), PK = static_cast<int>(p8.K);
    const auto u8 = drafter.read_part(p8, "u8");
    uint8_t *d_u8 = sycl::malloc_device<uint8_t>(u8.size(), q);
    int8_t *d_pw = sycl::malloc_device<int8_t>(static_cast<size_t>(PN) * PK, q);
    q.memcpy(d_u8, u8.data(), u8.size()).wait();
    unpack_plain8_to_vnni(q, d_u8, PN, PK, d_pw).wait();
    const auto p8_signed = unpack_matrix_signed(drafter, p8);
    std::vector<int8_t> p8_ref(static_cast<size_t>(PN) * PK);
    xenithium::kernels::pack_weights_vnni(p8_signed.data(), PN, PK, p8_ref.data());
    std::vector<int8_t> p8_got(p8_ref.size());
    q.memcpy(p8_got.data(), d_pw, p8_got.size()).wait();
    check(p8_got == p8_ref, "device plain8 unpack == host VNNI reference");

    // lm_head t2 GEMM + §9.3 epilogue against the case fixture.
    std::vector<float> x(static_cast<size_t>(K));
    const auto xb = read_file(case_dir / "x.bin");
    if (xb.size() == x.size() * sizeof(float)) {
      std::memcpy(x.data(), xb.data(), xb.size());
    } else {
      for (int i = 0; i < K; ++i) x[static_cast<size_t>(i)] = std::sin(static_cast<float>(i) * 0.13f);
    }
    const auto sign_in = decode_signs(ends, ends.at(lm.sign_in));
    const auto a8 = quantize_a8(x, lm.rot_in, &sign_in);
    std::vector<int8_t> a_host(static_cast<size_t>(4) * K);
    for (int r = 0; r < 4; ++r)
      for (int k = 0; k < K; ++k) a_host[static_cast<size_t>(r * K + k)] = a8.a[static_cast<size_t>(k)];

    int8_t *d_a = sycl::malloc_device<int8_t>(a_host.size(), q);
    int32_t *d_c = sycl::malloc_device<int32_t>(static_cast<size_t>(4) * N, q);
    q.memcpy(d_a, a_host.data(), a_host.size()).wait();
    xenithium::kernels::gemm_int8_m4(q, d_a, d_w, d_c, N, K, 0).wait();
    std::vector<int32_t> c_dev(static_cast<size_t>(4) * N);
    q.memcpy(c_dev.data(), d_c, c_dev.size() * sizeof(int32_t)).wait();

    std::vector<int32_t> c_ref(static_cast<size_t>(N));
    xenithium::kernels::gemm_int8_ref(a8.a.data(), ref_signed.data(), 1, N, K, c_ref.data());
    bool acc_ok = true;
    for (int n = 0; n < N; ++n) acc_ok = acc_ok && c_dev[static_cast<size_t>(n)] == c_ref[static_cast<size_t>(n)];
    check(acc_ok, "device GEMM int32 accumulator == host reference");

    const auto sraw = ends.read_part(lm, "s_row");
    std::vector<float> s_row(static_cast<size_t>(N));
    for (int n = 0; n < N; ++n) {
      uint16_t h;
      std::memcpy(&h, sraw.data() + 2 * n, 2);
      s_row[static_cast<size_t>(n)] = f16(h);
    }
    std::vector<int32_t> acc_row(c_dev.begin(), c_dev.begin() + N);
    const int64_t c256 = 32347 - 32768;  // signed XOR form for t2/t2p5/t3
    const auto y = epilogue_row(acc_row, s_row, false, c256, a8.sum_a, a8.amax, lm.unit, lm.rot_out, nullptr);
    const auto yb = read_file(case_dir / "y_ref.bin");
    if (yb.size() == y.size() * sizeof(float)) {
      std::vector<float> y_ref(y.size());
      std::memcpy(y_ref.data(), yb.data(), yb.size());
      float max_diff = 0;
      for (size_t i = 0; i < y.size(); ++i) max_diff = std::max(max_diff, std::fabs(y[i] - y_ref[i]));
      check(max_diff < 2e-5f, "device GEMM + epilogue matches y_ref (max_diff=" + std::to_string(max_diff) + ")");
    } else {
      check(true, "y_ref.bin absent; skipped epilogue golden");
    }

    sycl::free(d_words, q);
    sycl::free(d_w, q);
    sycl::free(d_u8, q);
    sycl::free(d_pw, q);
    sycl::free(d_a, q);
    sycl::free(d_c, q);
  } catch (const std::exception &e) {
    std::printf("FAIL exception: %s\n", e.what());
    ++fails;
  }

  std::printf("%s: FITQ GPU gate, %d failures\n", fails ? "FAILED" : "PASSED", fails);
  return fails ? 1 : 0;
}
