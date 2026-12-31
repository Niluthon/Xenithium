// Xenithium · the GeGLU behind a [gate | up] GEMM (arch gemma4's dense MLP and its drafter's):
//   h = bf16(gelu_tanh(bf16(gate)) x bf16(up))
// gelu_tanh comes from the host's table by the gate's bf16 bits (geglu_ref.hpp: gelu_tanh_table), so the card computes
// one fp32 product and its rounding: bit for bit geglu_ref's. A row's bits do not depend on the other rows.
#pragma once

#include <sycl/sycl.hpp>

#include "xenithium/kernels/gemm/geglu_ref.hpp"

namespace xenithium::kernels {

// gu fp32 [rows][2 n]: gate | up; tab fp32 [kGeluTableSize] on the card; h bf16 [rows][n].
sycl::event geglu(sycl::queue &q, int rows, int n, const float *gu, const float *tab, sycl::ext::oneapi::bfloat16 *h);

}  // namespace xenithium::kernels
