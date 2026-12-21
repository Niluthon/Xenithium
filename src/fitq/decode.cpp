#include "xenithium/fitq/decode.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>

#include "xenithium/fitq/decoder.hpp"

namespace xenithium::fitq {

namespace {

[[noreturn]] void bad(const std::string &what) { throw std::runtime_error("fitq decode: " + what); }

float f16_value(uint16_t h) {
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

std::vector<float> read_f16(const Index &idx, const Tensor &t, const char *part, size_t count) {
  const auto raw = idx.read_part(t, part);
  if (raw.size() != count * 2) bad(t.name + "." + part + " size " + std::to_string(raw.size()) + " != " + std::to_string(count * 2));
  std::vector<float> out(count);
  for (size_t i = 0; i < count; ++i) {
    uint16_t h;
    std::memcpy(&h, raw.data() + 2 * i, 2);
    out[i] = f16_value(h);
  }
  return out;
}

int words_for_nvals(Code code, int nvals) {
  if (nvals <= 0 || nvals % 4) bad("ring nvals " + std::to_string(nvals));
  const CodeInfo &c = info(code);
  const int n_steps = nvals / 4;
  if (c.f_bits == 0) return (n_steps * c.kS + 31) / 32;
  const int wc = (n_steps * c.kS_c + 31) / 32;
  int wf = 0;
  if (c.f_bits == 2) wf = n_steps / 4;
  else if (c.f_bits == 3) wf = (3 * n_steps + 7) / 8;
  else if (c.f_bits == 4) wf = n_steps / 2;
  else bad("unknown f_bits");
  return wc + wf;
}

Code code_of(const Tensor &t) {
  if (t.code.size() < 2) bad(t.name + ": missing code");
  return code_from_name(t.code.c_str());
}

void read_words(const Index &idx, const Tensor &t, const char *part, std::vector<uint32_t> &words) {
  const auto &p = t.parts.at(part);
  if (p.bytes % 4) bad(t.name + "." + part + " is not a whole number of u32 words");
  words.resize(static_cast<size_t>(p.bytes / 4));
  if (p.bytes) idx.read_part_into(t, part, words.data(), p.bytes);
}

void fwht_blocks(std::vector<float> &x, int block) {
  if (block <= 1) return;
  if ((block & (block - 1)) || x.size() % static_cast<size_t>(block))
    bad("Hadamard block " + std::to_string(block) + " does not divide size " + std::to_string(x.size()));
  const float inv = 1.0f / std::sqrt(static_cast<float>(block));
  for (size_t base = 0; base < x.size(); base += static_cast<size_t>(block)) {
    for (int len = 1; len < block; len <<= 1) {
      for (int i = 0; i < block; i += 2 * len) {
        for (int j = 0; j < len; ++j) {
          const float a = x[base + static_cast<size_t>(i + j)];
          const float b = x[base + static_cast<size_t>(i + j + len)];
          x[base + static_cast<size_t>(i + j)] = a + b;
          x[base + static_cast<size_t>(i + j + len)] = a - b;
        }
      }
    }
    for (int i = 0; i < block; ++i) x[base + static_cast<size_t>(i)] *= inv;
  }
}

}  // namespace

std::vector<int8_t> decode_signs(const Index &idx, const Tensor &t) {
  const int64_t n = t.n > 0 ? t.n : (t.shape.empty() ? 0 : t.shape[0]);
  if (n < 0) bad(t.name + ": negative sign count");
  const auto raw = idx.read_part(t, "bits");
  if (raw.size() < static_cast<size_t>((n + 31) / 32 * 4)) bad(t.name + ".bits too short");
  std::vector<int8_t> out(static_cast<size_t>(n));
  for (int64_t i = 0; i < n; ++i) {
    const uint32_t w = static_cast<uint32_t>(raw[static_cast<size_t>((i / 32) * 4)]) |
                       (static_cast<uint32_t>(raw[static_cast<size_t>((i / 32) * 4 + 1)]) << 8) |
                       (static_cast<uint32_t>(raw[static_cast<size_t>((i / 32) * 4 + 2)]) << 16) |
                       (static_cast<uint32_t>(raw[static_cast<size_t>((i / 32) * 4 + 3)]) << 24);
    out[static_cast<size_t>(i)] = ((w >> (i & 31)) & 1u) ? -1 : 1;
  }
  return out;
}

std::vector<uint8_t> unpack_matrix_q(const Index &idx, const Tensor &t) {
  if (t.kind == "plain8") {
    const auto raw = idx.read_part(t, "u8");
    if (t.N <= 0 || t.K <= 0 || raw.size() != static_cast<size_t>(t.N * t.K))
      bad(t.name + ": plain8 size mismatch");
    return raw;
  }
  if (t.kind != "packed") bad(t.name + ": not packed/plain8 (" + t.kind + ")");
  if (t.N <= 0 || t.K <= 0 || t.N % 16 || t.K % 16)
    bad(t.name + ": packed shape must be positive 16-multiples");
  const Code code = code_of(t);
  const int wpt = words_for_nvals(code, 256);
  const int tiles_n = static_cast<int>(t.N / 16), tiles_k = static_cast<int>(t.K / 16);
  std::vector<uint32_t> words;
  read_words(idx, t, "streams", words);
  const size_t want = static_cast<size_t>(tiles_n) * tiles_k * wpt;
  if (words.size() != want) bad(t.name + ".streams has " + std::to_string(words.size()) + " words, expected " + std::to_string(want));

  std::vector<uint8_t> q(static_cast<size_t>(t.N * t.K));
  const int tiles_per_row = tiles_k;
  for (int tr = 0; tr < tiles_n; ++tr) {
    for (int tc = 0; tc < tiles_k; ++tc) {
      const int tile = tr * tiles_per_row + tc;
      const int base = tile * wpt;
      for (int step = 0; step < 64; ++step) {
        const uint32_t r = decode_step_word_offset(code, words.data(), base, 256, step);
        for (int v = 0; v < 4; ++v) {
          const int idx4 = 4 * step + v;
          const int row = tr * 16 + idx4 / 16;
          const int col = tc * 16 + idx4 % 16;
          q[static_cast<size_t>(row) * static_cast<size_t>(t.K) + static_cast<size_t>(col)] =
              static_cast<uint8_t>(r >> (8 * v));
        }
      }
    }
  }
  return q;
}

bool uses_zero_op(const Tensor &t) {
  return t.kind == "packed" && (t.code == "t3p5" || t.code == "t4");
}

std::vector<int8_t> unpack_matrix_signed(const Index &idx, const Tensor &t) {
  const auto q = unpack_matrix_q(idx, t);
  std::vector<int8_t> out(q.size());
  if (t.kind == "plain8") {
    for (size_t i = 0; i < q.size(); ++i) out[i] = to_signed(q[i], true);
    return out;
  }
  if (t.kind != "packed") bad(t.name + ": not packed/plain8 (" + t.kind + ")");
  const bool xor_bias = !uses_zero_op(t);
  for (size_t i = 0; i < q.size(); ++i) out[i] = to_signed(q[i], xor_bias);
  return out;
}

std::vector<float> decode_matrix(const Index &idx, const Tensor &t) {
  if (t.N <= 0 || t.K <= 0) bad(t.name + ": matrix shape is not 2-D");
  const size_t n = static_cast<size_t>(t.N * t.K);
  if (t.kind == "plain8") {
    const auto q = unpack_matrix_q(idx, t);
    const auto s = read_f16(idx, t, "s_row", static_cast<size_t>(t.N));
    std::vector<float> out(n);
    for (int64_t r = 0; r < t.N; ++r)
      for (int64_t c = 0; c < t.K; ++c)
        out[static_cast<size_t>(r * t.K + c)] = (static_cast<float>(q[static_cast<size_t>(r * t.K + c)]) - 128.0f) * s[static_cast<size_t>(r)];
    return out;
  }
  if (t.kind == "packed") {
    const auto q = unpack_matrix_q(idx, t);
    const auto s = read_f16(idx, t, "s_row", static_cast<size_t>(t.N));
    std::vector<float> out(n);
    for (int64_t r = 0; r < t.N; ++r)
      for (int64_t c = 0; c < t.K; ++c) {
        const float v = (static_cast<float>(q[static_cast<size_t>(r * t.K + c)]) - static_cast<float>(t.centre)) *
                        static_cast<float>(t.unit) * s[static_cast<size_t>(r)];
        out[static_cast<size_t>(r * t.K + c)] = v;
      }
    return out;
  }
  bad(t.name + ": decode_matrix does not handle kind " + t.kind);
}

std::vector<float> decode_rows(const Index &idx, const Tensor &t) {
  if (t.shape.size() != 2 || t.N <= 0 || t.K <= 0) bad(t.name + ": table shape is not 2-D");
  const int64_t R = t.N, D = t.K;
  if (t.kind == "int8row") {
    const auto scale = read_f16(idx, t, "scale", static_cast<size_t>(R));
    const auto u = idx.read_part(t, "u8");
    if (u.size() != static_cast<size_t>(R * D)) bad(t.name + ".u8 size mismatch");
    std::vector<float> out(static_cast<size_t>(R * D));
    for (int64_t r = 0; r < R; ++r)
      for (int64_t c = 0; c < D; ++c)
        out[static_cast<size_t>(r * D + c)] = (static_cast<float>(u[static_cast<size_t>(r * D + c)]) - 128.0f) * scale[static_cast<size_t>(r)];
    return out;
  }
  if (t.kind != "packedrow") bad(t.name + ": decode_rows does not handle kind " + t.kind);
  if (D % 32) bad(t.name + ": packedrow row width must be a multiple of 32");
  const Code code = code_of(t);
  const int full = static_cast<int>(D / 256);
  const int tail = static_cast<int>(D % 256);
  const int w_full = words_for_nvals(code, 256);
  const int w_tail = tail ? words_for_nvals(code, tail) : 0;
  const int row_words = full * w_full + w_tail;

  const auto scale = read_f16(idx, t, "scale", static_cast<size_t>(R));
  std::vector<uint32_t> words;
  read_words(idx, t, "streams", words);
  if (words.size() != static_cast<size_t>(R) * static_cast<size_t>(row_words))
    bad(t.name + ".streams size mismatch");

  std::vector<float> out(static_cast<size_t>(R * D));
  for (int64_t r = 0; r < R; ++r) {
    const uint32_t *row = words.data() + static_cast<size_t>(r * row_words);
    int col = 0;
    for (int piece = 0; piece < full + (tail ? 1 : 0); ++piece) {
      const int nvals = piece < full ? 256 : tail;
      const int n_steps = nvals / 4;
      const int base = piece < full ? piece * w_full : full * w_full;
      for (int step = 0; step < n_steps; ++step) {
        const uint32_t qword = decode_step_word_offset(code, row, base, nvals, step);
        for (int v = 0; v < 4; ++v) {
          const float q = static_cast<float>((qword >> (8 * v)) & 0xffu);
          out[static_cast<size_t>(r * D + col++)] =
              (q - static_cast<float>(t.centre)) * static_cast<float>(t.unit) * scale[static_cast<size_t>(r)];
        }
      }
    }
    if (col != D) bad(t.name + ": packedrow decode produced wrong width");
  }
  return out;
}

namespace {

int64_t numel_of(const Tensor &t) {
  int64_t n = 1;
  for (int64_t d : t.shape) n *= d;
  return n;
}

float bf16_value(uint16_t b) {
  const uint32_t u = static_cast<uint32_t>(b) << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}

int packedrow_row_words(const Tensor &t) {
  const Code code = code_of(t);
  const int full = static_cast<int>(t.K / 256);
  const int tail = static_cast<int>(t.K % 256);
  return full * words_for_nvals(code, 256) + (tail ? words_for_nvals(code, tail) : 0);
}

std::vector<float> decode_packedrow_one(const Tensor &t, const uint32_t *row_words, float scale) {
  const Code code = code_of(t);
  const int D = static_cast<int>(t.K);
  const int full = D / 256, tail = D % 256;
  const int w_full = words_for_nvals(code, 256);
  std::vector<float> out(static_cast<size_t>(D));
  int col = 0;
  for (int piece = 0; piece < full + (tail ? 1 : 0); ++piece) {
    const int nvals = piece < full ? 256 : tail;
    const int base = piece < full ? piece * w_full : full * w_full;
    for (int step = 0; step < nvals / 4; ++step) {
      const uint32_t qword = decode_step_word_offset(code, row_words, base, nvals, step);
      for (int v = 0; v < 4; ++v) {
        const float q = static_cast<float>((qword >> (8 * v)) & 0xffu);
        out[static_cast<size_t>(col++)] =
            (q - static_cast<float>(t.centre)) * static_cast<float>(t.unit) * scale;
      }
    }
  }
  return out;
}

}  // namespace

std::vector<float> decode_rows_at(const Index &idx, const Tensor &t, const std::vector<int64_t> &rows) {
  if (t.shape.size() != 2 || t.N <= 0 || t.K <= 0) bad(t.name + ": table shape is not 2-D");
  const int64_t D = t.K;
  std::vector<float> out;
  out.reserve(rows.size() * static_cast<size_t>(D));
  if (t.kind == "int8row") {
    for (int64_t r : rows) {
      if (r < 0 || r >= t.N) bad(t.name + ": row " + std::to_string(r) + " out of range");
      const auto sraw = idx.read_part(t, "scale", static_cast<uint64_t>(r) * 2, 2);
      uint16_t h;
      std::memcpy(&h, sraw.data(), 2);
      const float s = f16_value(h);
      const auto u = idx.read_part(t, "u8", static_cast<uint64_t>(r) * static_cast<uint64_t>(D), static_cast<uint64_t>(D));
      for (int64_t c = 0; c < D; ++c) out.push_back((static_cast<float>(u[static_cast<size_t>(c)]) - 128.0f) * s);
    }
    return out;
  }
  if (t.kind != "packedrow") bad(t.name + ": decode_rows_at does not handle kind " + t.kind);
  const int row_words = packedrow_row_words(t);
  for (int64_t r : rows) {
    if (r < 0 || r >= t.N) bad(t.name + ": row " + std::to_string(r) + " out of range");
    const auto sraw = idx.read_part(t, "scale", static_cast<uint64_t>(r) * 2, 2);
    uint16_t h;
    std::memcpy(&h, sraw.data(), 2);
    const float s = f16_value(h);
    const auto raw = idx.read_part(t, "streams", static_cast<uint64_t>(r) * static_cast<uint64_t>(row_words) * 4,
                                   static_cast<uint64_t>(row_words) * 4);
    std::vector<uint32_t> words(static_cast<size_t>(row_words));
    std::memcpy(words.data(), raw.data(), raw.size());
    const auto row = decode_packedrow_one(t, words.data(), s);
    out.insert(out.end(), row.begin(), row.end());
  }
  return out;
}

std::vector<float> decode_exact_f32(const Index &idx, const Tensor &t) {
  const auto raw = idx.read_part(t, "data");
  const int64_t n = numel_of(t);
  if (t.dtype == "F32") {
    if (raw.size() != static_cast<size_t>(n) * 4) bad(t.name + ".data size mismatch");
    std::vector<float> out(static_cast<size_t>(n));
    std::memcpy(out.data(), raw.data(), raw.size());
    return out;
  }
  if (t.dtype == "F16" || t.dtype == "BF16") {
    if (raw.size() != static_cast<size_t>(n) * 2) bad(t.name + ".data size mismatch");
    std::vector<float> out(static_cast<size_t>(n));
    for (int64_t i = 0; i < n; ++i) {
      uint16_t h;
      std::memcpy(&h, raw.data() + 2 * static_cast<size_t>(i), 2);
      out[static_cast<size_t>(i)] = t.dtype == "BF16" ? bf16_value(h) : f16_value(h);
    }
    return out;
  }
  bad(t.name + ": exact dtype " + t.dtype + " is not float");
}

std::vector<int64_t> decode_exact_i64(const Index &idx, const Tensor &t) {
  const auto raw = idx.read_part(t, "data");
  const int64_t n = numel_of(t);
  std::vector<int64_t> out(static_cast<size_t>(n));
  if (t.dtype == "I64" || t.dtype == "U64") {
    if (raw.size() != static_cast<size_t>(n) * 8) bad(t.name + ".data size mismatch");
    std::memcpy(out.data(), raw.data(), raw.size());
    return out;
  }
  if (t.dtype == "I32" || t.dtype == "U32") {
    if (raw.size() != static_cast<size_t>(n) * 4) bad(t.name + ".data size mismatch");
    for (int64_t i = 0; i < n; ++i) {
      int32_t v;
      std::memcpy(&v, raw.data() + 4 * static_cast<size_t>(i), 4);
      out[static_cast<size_t>(i)] = t.dtype == "U32" ? static_cast<int64_t>(static_cast<uint32_t>(v)) : static_cast<int64_t>(v);
    }
    return out;
  }
  if (t.dtype == "I16" || t.dtype == "U16") {
    if (raw.size() != static_cast<size_t>(n) * 2) bad(t.name + ".data size mismatch");
    for (int64_t i = 0; i < n; ++i) {
      int16_t v;
      std::memcpy(&v, raw.data() + 2 * static_cast<size_t>(i), 2);
      out[static_cast<size_t>(i)] = t.dtype == "U16" ? static_cast<int64_t>(static_cast<uint16_t>(v)) : static_cast<int64_t>(v);
    }
    return out;
  }
  if (t.dtype == "I8" || t.dtype == "U8") {
    if (raw.size() != static_cast<size_t>(n)) bad(t.name + ".data size mismatch");
    for (int64_t i = 0; i < n; ++i) out[static_cast<size_t>(i)] = t.dtype == "U8" ? static_cast<int64_t>(raw[static_cast<size_t>(i)]) : static_cast<int64_t>(static_cast<int8_t>(raw[static_cast<size_t>(i)]));
    return out;
  }
  bad(t.name + ": exact dtype " + t.dtype + " is not integer");
}

void rht_forward(std::vector<float> &x, int block, const std::vector<int8_t> *signs) {
  if (signs) {
    if (signs->size() != x.size()) bad("sign_in length mismatch");
    for (size_t i = 0; i < x.size(); ++i) x[i] *= static_cast<float>((*signs)[i]);
  }
  fwht_blocks(x, block);
}

void rht_inverse(std::vector<float> &x, int block, const std::vector<int8_t> *signs) {
  fwht_blocks(x, block);
  if (signs) {
    if (signs->size() != x.size()) bad("out_signs length mismatch");
    for (size_t i = 0; i < x.size(); ++i) x[i] *= static_cast<float>((*signs)[i]);
  }
}

A8 quantize_a8(const std::vector<float> &x, int rot_in, const std::vector<int8_t> *sign_in) {
  std::vector<float> xr = x;
  rht_forward(xr, rot_in, sign_in);
  float amax = 0.0f;
  for (float v : xr) amax = std::max(amax, std::fabs(v));
  amax = std::max(amax, 1e-8f);
  const float scale = 127.0f / amax;
  A8 out;
  out.a.resize(xr.size());
  out.amax = amax;
  out.scale = scale;
  out.sum_a = 0;
  for (size_t i = 0; i < xr.size(); ++i) {
    const long q = std::lrint(static_cast<double>(xr[i]) * static_cast<double>(scale));
    const long clamped = std::clamp<long>(q, -127, 127);
    out.a[i] = static_cast<int8_t>(clamped);
    out.sum_a += clamped;
  }
  return out;
}

std::vector<float> epilogue_row(const std::vector<int32_t> &acc, const std::vector<float> &s_row,
                                bool plain8, int64_t c256, int64_t sum_a, float amax, double unit,
                                int rot_out, const std::vector<int8_t> *out_signs) {
  if (acc.size() != s_row.size()) bad("epilogue acc/s_row length mismatch");
  std::vector<float> y(acc.size());
  if (plain8) {
    for (size_t i = 0; i < acc.size(); ++i) {
      const int64_t v = static_cast<int64_t>(acc[i]) - 128 * sum_a;
      y[i] = static_cast<float>(v) * (amax / 127.0f) * s_row[i];
    }
  } else {
    for (size_t i = 0; i < acc.size(); ++i) {
      const int64_t v = 256 * static_cast<int64_t>(acc[i]) - c256 * sum_a;
      y[i] = static_cast<float>(v) * (amax / 127.0f) * static_cast<float>(unit) * s_row[i] / 256.0f;
    }
  }
  rht_inverse(y, rot_out, out_signs);
  return y;
}

}  // namespace xenithium::fitq
