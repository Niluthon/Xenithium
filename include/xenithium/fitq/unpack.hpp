// Xenithium · device unpack of FITQ packed matrices into the VNNI layout consumed by
// kernels::gemm_int8_m4. The decoder primitives are shared with the host reference.
#pragma once

#include <sycl/sycl.hpp>

#include <cstdint>
#include <stdexcept>

#include "xenithium/fitq/decoder.hpp"

namespace xenithium::fitq {

inline int words_per_tile(Code code) {
  const CodeInfo &c = info(code);
  constexpr int kSteps = 64;
  if (c.f_bits == 0) return kSteps * c.kS / 32;
  const int wc = kSteps * c.kS_c / 32;
  const int wf = c.f_bits == 2 ? kSteps / 4 : (c.f_bits == 3 ? 3 * kSteps / 8 : kSteps / 2);
  return wc + wf;
}

// words: device pointer to the packed `streams` part, n_tiles * words_per_tile(code) u32.
// out_vnni: device pointer to N*K signed int8 in kernels::pack_weights_vnni order.
// N and K must be positive multiples of 16.
inline sycl::event unpack_packed_to_vnni(sycl::queue &q, const uint32_t *words, int N, int K, Code code,
                                         bool xor_bias, int8_t *out_vnni, int n_blocks_total = -1,
                                         int row_offset = 0) {
  if (N <= 0 || K <= 0 || N % 16 || K % 16 || row_offset % 16)
    throw std::invalid_argument("fitq_sycl: N/K must be positive multiples of 16 and row_offset a multiple of 16");
  const int wpt = words_per_tile(code);
  const int tiles_n = N / 16, tiles_k = K / 16;
  const int n_tiles = tiles_n * tiles_k;
  const int n_tiles_col = tiles_k;
  const int n_blocks = n_blocks_total > 0 ? n_blocks_total : N / 16;
  q.submit([&](sycl::handler &h) {
    h.parallel_for(sycl::range<2>(static_cast<size_t>(n_tiles), 64), [=](sycl::item<2> it) {
      const int tile = static_cast<int>(it.get_id(0));
      const int step = static_cast<int>(it.get_id(1));
      const int tr = tile / n_tiles_col;
      const int tc = tile % n_tiles_col;
      const uint32_t r = decode_step_word_offset(code, words, tile * wpt, 256, step);
      for (int v = 0; v < 4; ++v) {
        const int idx4 = 4 * step + v;
        const int row = row_offset + tr * 16 + idx4 / 16;
        const int col = tc * 16 + idx4 % 16;
        const int8_t s = to_signed(static_cast<uint8_t>(r >> (8 * v)), xor_bias);
        const size_t block = static_cast<size_t>(col / 32) * static_cast<size_t>(n_blocks) +
                             static_cast<size_t>(row / 16);
        const size_t dword = static_cast<size_t>((col % 32) / 4) * 16 + static_cast<size_t>(row % 16);
        out_vnni[block * 512 + dword * 4 + static_cast<size_t>(col % 4)] = s;
      }
    });
  });
  return q.ext_oneapi_submit_barrier();
}

// plain8 `u8` part -> VNNI signed int8 (u - 128).
inline sycl::event unpack_plain8_to_vnni(sycl::queue &q, const uint8_t *u8, int N, int K, int8_t *out_vnni) {
  if (N <= 0 || K <= 0 || N % 16 || K % 16)
    throw std::invalid_argument("fitq_sycl: N/K must be positive multiples of 16");
  const int n_blocks = N / 16;
  q.submit([&](sycl::handler &h) {
    h.parallel_for(sycl::range<1>(static_cast<size_t>(N) * static_cast<size_t>(K)), [=](sycl::item<1> it) {
      const size_t i = it.get_id(0);
      const int row = static_cast<int>(i / static_cast<size_t>(K));
      const int col = static_cast<int>(i % static_cast<size_t>(K));
      const int8_t s = to_signed(u8[i], true);
      const size_t block = static_cast<size_t>(col / 32) * static_cast<size_t>(n_blocks) +
                           static_cast<size_t>(row / 16);
      const size_t dword = static_cast<size_t>((col % 32) / 4) * 16 + static_cast<size_t>(row % 16);
      out_vnni[block * 512 + dword * 4 + static_cast<size_t>(col % 4)] = s;
    });
  });
  return q.ext_oneapi_submit_barrier();
}

}  // namespace xenithium::fitq
