// Xenithium · host side of the GeGLU (xenithium/kernels/gemm/geglu.hpp): the tanh-GELU table the kernel reads and the
// reference; bf16 as raw bits. Host-only (xenithium_pack, -fp-model=precise).
#pragma once

#include <cstdint>
#include <vector>

namespace xenithium::kernels {

inline constexpr int kGeluTableSize = 65536;
// gelu_tanh(g) = 0.5 g (1 + tanh(sqrt(2 / pi) (g + 0.044715 g^3))) for every bf16 g by its bits: in double, rounded to
// fp32 once. NaN stays NaN, |g| > 1e6 is g or -0, a value below the smallest normal fp32 is 0.
std::vector<float> gelu_tanh_table();

// gu fp32 [rows][2 n] (gate | up) -> h bf16 [rows][n] = bf16(tab[bits(bf16(gate))] x bf16(up)): the kernel's one product.
void geglu_ref(int rows, int n, const float *gu, const float *tab, uint16_t *h);

}  // namespace xenithium::kernels
