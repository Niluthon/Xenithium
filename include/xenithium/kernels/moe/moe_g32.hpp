// Xenithium · a routed block with int4 symmetric group-32 experts and a GeGLU, every expert resident (arch gemma4).
//
//   route:    the row's top 8 of 128 router logits and their weights softmax-over-the-eight x per-expert scale
//   experts:  y[row][k] = bf16(w_k x down_e(h)), h = bf16(gelu_tanh(bf16(gate_e(x))) x bf16(up_e(x))), e = ids[row][k]
// The caller sums the eight outputs (residual/norm_join.hpp). gate | up and down are int4 GEMMs over 16-column tiles: per
// 32-k group a bf16 DPAS sum of x (q - 8), times the group's fp16 scale, added in group order in fp32; gelu_tanh comes
// from the host's table (gemm/geglu_ref.hpp). A decode step runs every (row, k) on its own; a prompt call runs the rows by
// expert in segments (moe_g32_ref.hpp: MoeG32Segments) and gives the same bits. A row's bits do not depend on the other
// rows. References and the exact-input contract: moe_g32_ref.hpp.
#pragma once

#include <sycl/sycl.hpp>

#include "xenithium/kernels/moe/moe_g32_ref.hpp"

namespace xenithium::kernels {

using mg_bf16 = sycl::ext::oneapi::bfloat16;

// logits fp32 [rows][128] -> ids [rows][8] (largest first; ties: the lower id), weights [rows][8] = p_k / sum p x scale[id].
sycl::event moe_g32_route(sycl::queue &q, int rows, const float *logits, const mg_bf16 *expert_scale, int32_t *ids, float *weights);

// A decode step. blobs: the 128 experts' blobs (moe_g32_pack), s.bytes apart; x bf16 [rows][hidden]; tab the GELU table;
// h scratch bf16 [rows x 8][inter]; y bf16 [rows][8][hidden].
sycl::event moe_g32_experts(sycl::queue &q, const MoeG32Shape &s, int rows, const uint8_t *blobs, const int32_t *ids, const float *weights, const mg_bf16 *x,
                            const float *tab, mg_bf16 *h, mg_bf16 *y);

// A prompt call: n segments (device copies of MoeG32Segments' lists); xs scratch bf16 [n][kMoeG32SegRows][hidden], h
// [n][kMoeG32SegRows][inter]. y as moe_g32_experts: the same bits.
sycl::event moe_g32_segments(sycl::queue &q, const MoeG32Shape &s, int n, const int32_t *expert, const int32_t *item, const uint8_t *blobs,
                             const float *weights, const mg_bf16 *x, const float *tab, mg_bf16 *xs, mg_bf16 *h, mg_bf16 *y);

}  // namespace xenithium::kernels
