// Xenithium · arch module "gemma4": Gemma 4 text (26B-A4B: MoE beside a dense MLP; 31B: dense).
//
// The decoder layer (the model's own definition), r the residual:
//   r += norm_post_attn(attn(norm_in(r)))
//   h  = mlp(norm_pre_ffn(r));                                                    dense layers
//   h  = norm_post_ffn_1(h) + norm_post_ffn_2(experts(norm_pre_ffn_2(r), router(r)))   MoE layers
//   r  = (r + norm_post_ffn(h)) x layer_scalar
// Attention has no 1 / sqrt(d): q and k are RMS-normed per head with a gain, v without one. Sliding layers (a window of
// `window` tokens) and full layers differ in head_dim, kv heads and rotary; a full layer has no v_proj, its values are the
// k projection's rows under the v norm. The logits are cap x tanh(x / cap) of the tied head.
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "xenithium/model/arch.hpp"

namespace xenithium::arch::gemma4 {

inline constexpr const char *kPrefix = "model.language_model.";

// The attention geometry of one layer kind.
struct AttnShape {
  int q_heads = 0, kv_heads = 0, head_dim = 0;
  double rope_theta = 0;
  int rope_dims = 0;  // rotated pairs of head_dim / 2 (the others keep their value); the exponents run over head_dim
  int group() const { return q_heads / kv_heads; }
  int q_dim() const { return q_heads * head_dim; }
  int kv_dim() const { return kv_heads * head_dim; }
  // What one of `cards` cards holds: its kv heads with their q heads.
  AttnShape part(int cards) const { return {q_heads / cards, kv_heads / cards, head_dim, rope_theta, rope_dims}; }
};

struct Config {
  int hidden = 0, layers = 0, inter = 0;
  int64_t vocab = 0, max_positions = 0;
  double rms_eps = 0;
  AttnShape slide{}, full{};
  int window = 0;              // a sliding layer's row p reads positions (p - window, p]
  std::vector<bool> sliding;   // per layer
  bool moe = false;            // every layer: experts beside the dense MLP
  int experts = 0, topk = 0, moe_inter = 0;
  double logit_cap = 0;        // 0 = none
  int w_group = 0;             // int4 symmetric group size

  const AttnShape &attn(int layer) const { return sliding[static_cast<size_t>(layer)] ? slide : full; }
  int sliding_layers() const;
  int full_layers() const { return layers - sliding_layers(); }
  int last(bool slide_kind) const;  // the last layer of a kind (the drafter reads its KV)

  // One card, or two that each hold half of the heads, of the MLP's and every expert's inner columns and of the
  // vocabulary. Throws when the model does not divide so.
  void check_cards(int cards) const;

  // Throws std::runtime_error naming the key or the broken invariant.
  static Config parse(const model::ModelConfig &mc);
};

// The multi-token drafter ("assistant") of a Gemma 4 target: a small dense decoder with q projections only. Every layer
// attends to the KV the target wrote for its last layer of the same kind, at one constant query position.
struct DrafterConfig {
  int target_hidden = 0;
  int hidden = 0, layers = 0, inter = 0;
  int64_t vocab = 0;
  double rms_eps = 0;
  AttnShape slide{}, full{};
  int window = 0;
  std::vector<bool> sliding;
  const AttnShape &attn(int layer) const { return sliding[static_cast<size_t>(layer)] ? slide : full; }

  static DrafterConfig parse(const model::ModelConfig &mc);
  // Throws when the drafter does not read this target's KV or hidden rows.
  void check_target(const Config &t) const;
  // Every tensor present with its shape; the problems (empty = served).
  std::vector<std::string> validate(const model::Checkpoint &ck) const;
  // The matrices rounded to int8 (they only guess), norms bf16. Two cards: the q heads and the head's rows in halves, the
  // rest on both.
  std::vector<model::DenseSpec> dense_plan(const model::Checkpoint &ck, int cards) const;
};

std::string layer_name(int layer, std::string_view rest);  // kPrefix layers.<layer>.<rest>
std::string expert_name(int layer, int expert, std::string_view rest);

// The int4 symmetric matrix's bytes on the card: codes, one fp16 scale and one 4-bit zero point per (row, group).
double w4_bytes(double n, double k, int group);
// The rows of a prompt call when XEN_PREFILL_CHUNK does not say: the load and the budget size the rings by the same one.
inline constexpr int kDefaultPrefillChunk = 1024;
// KV positions a sliding layer's ring holds: the window and the rows one call writes, in whole 32-token runs.
inline constexpr int64_t ring_tokens(int window, int call_rows) { return (static_cast<int64_t>(window) + call_rows + 31) / 32 * 32; }
// One sequence slot's KV bytes (bf16) over all cards at `context` tokens and calls of at most `call_rows` rows.
int64_t slot_kv_bytes(const Config &c, int64_t context, int call_rows);

model::ArchEntry entry();

}  // namespace xenithium::arch::gemma4
