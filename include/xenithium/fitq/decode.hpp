// Xenithium · host reference decode and §7/§9.2/§9.3 arithmetic for FITQ records.
#pragma once

#include <cstdint>
#include <vector>

#include "xenithium/fitq/container.hpp"

namespace xenithium::fitq {

// §5.5 sign bits -> ±1 (1 = -1, 0 = +1).
std::vector<int8_t> decode_signs(const Index &idx, const Tensor &t);

// Raw unsigned code values q (row-major [N,K]) for packed and plain8 records.
std::vector<uint8_t> unpack_matrix_q(const Index &idx, const Tensor &t);
// Signed-int8 form for kernels::gemm_int8_m4. packed uses the universal XOR form
// (c256' = c256 - 32768) except t3p5/t4, where the zero-op form is kept; plain8 uses u - 128.
std::vector<int8_t> unpack_matrix_signed(const Index &idx, const Tensor &t);
bool uses_zero_op(const Tensor &t);

// Original-basis float32 weights for packed/plain8 [N,K], int8row [R,D], packedrow [R,D].
// No rotation is applied here; the stored values are in the rotated basis.
std::vector<float> decode_matrix(const Index &idx, const Tensor &t);
std::vector<float> decode_rows(const Index &idx, const Tensor &t);
// Decode only the named rows of an int8row/packedrow table (no whole-table load).
std::vector<float> decode_rows_at(const Index &idx, const Tensor &t, const std::vector<int64_t> &rows);
// Exact tensors: F32/F16/BF16 to float; integer dtypes to int64.
std::vector<float> decode_exact_f32(const Index &idx, const Tensor &t);
std::vector<int64_t> decode_exact_i64(const Index &idx, const Tensor &t);

// §7.1: R(x) = had_b(signs * x), R^-1(y) = signs * had_b(y).
void rht_forward(std::vector<float> &x, int block, const std::vector<int8_t> *signs);
void rht_inverse(std::vector<float> &x, int block, const std::vector<int8_t> *signs);

// §9.2 activation rotation + A8 quantization.
struct A8 {
  std::vector<int8_t> a;
  float amax = 0.0f;
  float scale = 0.0f;
  int64_t sum_a = 0;
};
A8 quantize_a8(const std::vector<float> &x, int rot_in, const std::vector<int8_t> *sign_in);

// §9.3 epilogue for one row of packed or plain8 GEMM output, then optional output rotation.
// `acc` is int32 [N], `s_row` is fp16-derived float [N].
std::vector<float> epilogue_row(const std::vector<int32_t> &acc, const std::vector<float> &s_row,
                                bool plain8, int64_t c256, int64_t sum_a, float amax, double unit,
                                int rot_out, const std::vector<int8_t> *out_signs);

}  // namespace xenithium::fitq
