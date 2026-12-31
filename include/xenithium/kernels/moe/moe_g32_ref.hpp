// Xenithium · host side of the routed block with int4 symmetric group-32 experts (xenithium/kernels/moe/moe_g32.hpp):
// an expert's blob layout and packer, a prompt call's segment lists, and the references; bf16 as raw bits. Host-only
// (xenithium_pack, -fp-model=precise).
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace xenithium::kernels {

inline constexpr int kMoeG32Experts = 128, kMoeG32Topk = 8;  // what the router kernel is built for
inline constexpr int kMoeG32SegRows = 16;                    // rows of one expert's segment in a prompt call

// One routed expert (or a card's part of its inner columns) as the card stores it: the load, the kernels and the budget
// read this one layout.
struct MoeG32Shape {
  int hidden = 0, inter = 0;
  int down_k = 0;  // inter padded to 128
  // byte offsets in one expert's blob: gate | up codes and scales, then down's (pack_w4_ct_rows blocks, fp16 [k / 32][n])
  size_t gu_s = 0, dn_w = 0, dn_s = 0, bytes = 0;
};
MoeG32Shape moe_g32_shape(int hidden, int inter);  // hidden a multiple of 128, inter of 32

// One expert's checkpoint tensors: compressed-tensors codes uint32 [n][k / 8] (q 0..15, weight (q - 8) x scale) and fp16
// scales [n][k / 32]; gate, up [inter][hidden], down [hidden][inter].
struct MoeG32Src {
  const uint32_t *gate = nullptr, *up = nullptr, *down = nullptr;
  const uint16_t *gate_s = nullptr, *up_s = nullptr, *down_s = nullptr;
  int inter = 0;  // the tensors' inner columns; a card packs s.inter of them from `first` on
  int first = 0;  // a multiple of 32
};
// Into the blob: the output columns' tiles of gate | up, then down (its k padded with weight 0), so experts pack on threads.
void moe_g32_pack(const MoeG32Shape &s, const MoeG32Src &src, uint8_t *blob);

// A prompt call's rows by expert, in segments of up to kMoeG32SegRows (row, k) items, from the routed ids.
struct MoeG32Segments {
  std::vector<int32_t> expert;  // [n]
  std::vector<int32_t> item;    // [n][kMoeG32SegRows]: row x 8 + k, -1 = none
  int n() const { return static_cast<int>(expert.size()); }
  void build(int rows, const int32_t *ids);  // throws on an id outside the experts
};
inline constexpr int moe_g32_max_segments(int rows) { return rows * kMoeG32Topk / kMoeG32SegRows + kMoeG32Experts; }

// ---- references ----
// The router: logits fp32 [rows][128] -> the top 8 (largest first; ties: the lower id) and their weights
// e_k / (sum of the eight e in slot order) x scale[id], e = exp(logit - the row's largest), fp32. The ids are the card's
// on every input; the weights bit for bit where the eight e are exact (equal logits), else within the card's exp
// (a few fp32 ulp).
void moe_g32_route_ref(int rows, const float *logits, const uint16_t *expert_scale, int32_t *ids, float *weights);

// One (row, slot): y bf16 [hidden] = bf16(weight x down(h)), h = bf16(tab[bits(bf16(gate))] x bf16(up)) over the inner
// columns [src.first, src.first + inter). A GEMM output is the sum over the 32-k groups in order of
// fp32(the group's exact sum of x (q - 8)) x scale, fp32. The card's DPAS chain rounds inside a group in its own order:
// equal bit for bit when every group sum is exact in fp32 (integer inputs, power-of-two scales and weights, a table of
// integers), within a bound on real data.
void moe_g32_expert_ref(int hidden, int inter, const MoeG32Src &src, const uint16_t *x, float weight, const float *tab, uint16_t *y);

}  // namespace xenithium::kernels
