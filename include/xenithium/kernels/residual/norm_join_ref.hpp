// Xenithium · host references of the gain norms and the post-norm joins (semantics and arithmetic in
// xenithium/kernels/residual/norm_join.hpp); bf16 as raw bits. Host-only (xenithium_pack, -fp-model=precise).
#pragma once

#include <cstdint>

namespace xenithium::kernels {

void norm_gain_ref(int rows, int cols, float eps, const uint16_t *x, const uint16_t *w, uint16_t *out);

struct NormJoinAttnRef {
  const uint16_t *post_attn = nullptr, *pre_mlp = nullptr, *pre_moe = nullptr, *router = nullptr;
};
// o_f32 or o_bf16 (one of them): the block's output before or after the two cards' sum.
void norm_join_attn_ref(int rows, int cols, float eps, const float *o_f32, const uint16_t *o_bf16, const NormJoinAttnRef &w, uint16_t *r, uint16_t *x_mlp,
                        uint16_t *x_moe, uint16_t *x_router);

struct NormJoinFfnRef {
  const uint16_t *post_1 = nullptr, *post_2 = nullptr, *post_ffn = nullptr, *scalar = nullptr, *next = nullptr;
};
// mlp_f32 or mlp_bf16 (one of them); moe [rows][topk][cols] (topk 1: the two cards' sum), null: no routed block.
void norm_join_ffn_ref(int rows, int cols, float eps, const float *mlp_f32, const uint16_t *mlp_bf16, const uint16_t *moe, int topk, const NormJoinFfnRef &w,
                       uint16_t *r, uint16_t *x_next);
void topk_sum_ref(int rows, int cols, const uint16_t *moe, int topk, float *out);

}  // namespace xenithium::kernels
