// SPDX-License-Identifier: Apache-2.0
// FITQ §6 trellis decoder primitives (host and device). Adapted from
// fitq-sycl/include/fitq_unpack_sycl.hpp, itself derived from the normative C99
// decoder in Morrowmake/fitq FORMAT.md §6.6.
#pragma once

#include <cstdint>

namespace xenithium::fitq {

enum class Code : int { T2 = 0, T2P5, T3, T3P5, T4, T5, T6 };

struct CodeInfo {
  int L;
  int kS;
  int kS_c;
  int f_bits;
  int sc, delta;
  int is_q2;
  int c256;
};

static constexpr CodeInfo kCodes[7] = {
    {32, 8, 0, 0, 0, 0, 0, 32347},
    {32, 10, 0, 0, 0, 0, 0, 32347},
    {32, 12, 0, 0, 0, 0, 0, 32347},
    {24, 0, 6, 2, 1, 4, 1, 5376},
    {32, 0, 8, 2, 1, 4, 0, 7296},
    {32, 0, 8, 3, 4, 7, 0, 29312},
    {32, 0, 8, 4, 4, 3, 0, 28800},
};

static inline Code code_from_name(const char *name) {
  if (name[0] == 't' && name[1] == '2') {
    if (name[2] == 'p') return Code::T2P5;
    return Code::T2;
  }
  if (name[1] == '3') {
    if (name[2] == 'p') return Code::T3P5;
    return Code::T3;
  }
  if (name[1] == '4') return Code::T4;
  if (name[1] == '5') return Code::T5;
  return Code::T6;
}

static inline constexpr const CodeInfo &info(Code c) { return kCodes[static_cast<int>(c)]; }

template <typename Acc>
static inline uint32_t stream_bit(Acc w, long B, long x) {
  x %= B;
  if (x < 0) x += B;
  return (w[x >> 5] >> (31 - (x & 31))) & 1u;
}

template <typename Acc>
static inline uint32_t window(Acc w, long B, long e, int L) {
  uint32_t s = 0;
  for (int i = 0; i < L; i++) s = (s << 1) | stream_bit(w, B, e - L + i);
  return s;
}

template <typename Acc>
static inline uint32_t window_offset(Acc w, int base, long B, long e, int L) {
  uint32_t s = 0;
  for (int i = 0; i < L; i++) {
    long x = (e - L + i) % B;
    if (x < 0) x += B;
    s = (s << 1) | ((w[base + (x >> 5)] >> (31 - (x & 31))) & 1u);
  }
  return s;
}

static inline uint32_t word_syav(uint32_t x, int t) {
  static constexpr uint32_t K[4] = {0x229C08B7u, 0x1721C301u, 0x1CBE79B1u, 0xEF93FDEDu};
  uint32_t r1 = x * K[t & 3];
  return (r1 & 0x87878787u) * 0x11u + r1;
}

static inline uint32_t coarse_q2(uint32_t x, int phase) {
  static constexpr uint32_t K0[4] = {0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u};
  uint32_t A = x * K0[phase & 3];
  return (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu);
}

static inline uint32_t coarse_q3(uint32_t x, int phase) {
  static constexpr uint32_t K0[4] = {0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u};
  static constexpr uint32_t K1[4] = {0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u};
  uint32_t A = x * K0[phase & 3], B = x * K1[phase & 3];
  return (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu) + (B & 0x0F0F0F0Fu);
}

template <typename Acc>
static inline uint32_t fine_word(Acc w, int base, int t, int f_bits) {
  if (f_bits == 2) return (w[base + (t >> 2)] >> (2 * (t & 3))) & 0x03030303u;
  if (f_bits == 3) {
    int g = t >> 3, s = t & 7;
    switch (s) {
      case 0: return w[base + 3 * g + 0] & 0x07070707u;
      case 1: return (w[base + 3 * g + 0] >> 3) & 0x07070707u;
      case 2: return w[base + 3 * g + 1] & 0x07070707u;
      case 3: return (w[base + 3 * g + 1] >> 3) & 0x07070707u;
      case 4: return w[base + 3 * g + 2] & 0x07070707u;
      case 5: return (w[base + 3 * g + 2] >> 3) & 0x07070707u;
      case 6: return ((w[base + 3 * g + 0] >> 6) & 0x03030303u) |
                     ((w[base + 3 * g + 1] >> 4) & 0x04040404u);
      default: return ((w[base + 3 * g + 1] >> 7) & 0x01010101u) |
                      ((w[base + 3 * g + 2] >> 5) & 0x06060606u);
    }
  }
  if (f_bits == 4) {
    uint32_t u = w[base + (t >> 1)];
    return (t & 1) ? ((u >> 4) & 0x0F0F0F0Fu) : (u & 0x0F0F0F0Fu);
  }
  return 0u;
}

template <typename AccW>
static inline uint32_t decode_step_word(Code code, AccW w, int nvals, int t) {
  const CodeInfo &c = info(code);
  if (c.f_bits == 0) {
    long B = static_cast<long>(nvals / 4) * c.kS;
    return word_syav(window(w, B, static_cast<long>(t + 1) * c.kS, c.L), t);
  }
  int n_steps = nvals / 4;
  long B_c = static_cast<long>(n_steps) * c.kS_c;
  int W_c = static_cast<int>((B_c + 31L) / 32L);
  uint32_t x = window(w, B_c, static_cast<long>(t + 1) * c.kS_c, c.L);
  uint32_t cv = c.is_q2 ? coarse_q2(x, t) : coarse_q3(x, t);
  uint32_t fv = fine_word(w, W_c, t, c.f_bits);
  return static_cast<uint32_t>(c.sc) * cv + static_cast<uint32_t>(c.delta) * fv;
}

template <typename AccW, typename AccQ>
static inline void decode_step(Code code, AccW w, int nvals, int t, AccQ q) {
  uint32_t r = decode_step_word(code, w, nvals, t);
  for (int v = 0; v < 4; v++) q[4 * t + v] = static_cast<uint8_t>(r >> (8 * v));
}

static inline int8_t to_signed(uint8_t q, bool xor_bias) {
  uint8_t s = xor_bias ? static_cast<uint8_t>(q ^ 0x80u) : q;
  return static_cast<int8_t>(s);
}

template <typename AccW>
static inline uint32_t decode_step_word_offset(Code code, AccW w, int word_base, int nvals, int t) {
  const CodeInfo &c = info(code);
  if (c.f_bits == 0) {
    long B = static_cast<long>(nvals / 4) * c.kS;
    return word_syav(window_offset(w, word_base, B, static_cast<long>(t + 1) * c.kS, c.L), t);
  }
  int n_steps = nvals / 4;
  long B_c = static_cast<long>(n_steps) * c.kS_c;
  int W_c = static_cast<int>((B_c + 31L) / 32L);
  uint32_t x = window_offset(w, word_base, B_c, static_cast<long>(t + 1) * c.kS_c, c.L);
  uint32_t cv = c.is_q2 ? coarse_q2(x, t) : coarse_q3(x, t);
  uint32_t fv = fine_word(w, word_base + W_c, t, c.f_bits);
  return static_cast<uint32_t>(c.sc) * cv + static_cast<uint32_t>(c.delta) * fv;
}

template <typename AccW, typename AccQ>
static inline void decode_step_signed_offset(Code code, AccW w, int word_base, int q_base, int nvals,
                                             int t, AccQ q, bool xor_bias) {
  uint32_t r = decode_step_word_offset(code, w, word_base, nvals, t);
  for (int v = 0; v < 4; v++) {
    uint8_t raw = static_cast<uint8_t>(r >> (8 * v));
    q[q_base + 4 * t + v] = to_signed(raw, xor_bias);
  }
}

template <typename AccW, typename AccQ>
static inline void decode_step_signed(Code code, AccW w, int nvals, int t, AccQ q, bool xor_bias) {
  uint32_t r = decode_step_word(code, w, nvals, t);
  for (int v = 0; v < 4; v++) {
    uint8_t raw = static_cast<uint8_t>(r >> (8 * v));
    q[4 * t + v] = to_signed(raw, xor_bias);
  }
}

}  // namespace xenithium::fitq
