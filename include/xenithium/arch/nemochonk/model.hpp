// Xenithium · Mistral 5 NemoChonk-Nano-95B-A7B-Preview multi-card model (TP=2 on 2x Arc Pro B70).
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "xenithium/arch/nemochonk/arch.hpp"
#include "xenithium/arch/nemochonk/kernels.hpp"
#include "xenithium/kernels/comm/wire.hpp"
#include "xenithium/kernels/gemm/dense.hpp"
#include "xenithium/kernels/head/head.hpp"
#include "xenithium/rt/fabric.hpp"

namespace xenithium::arch::nemochonk {

inline constexpr int kMaxCards = 2;

struct ModelOptions {
  int64_t context = 32768;
  int slots = 2;
  int prefill_chunk = 256;
  int threads = 16;
};

struct LoadStats {
  double total_s = 0;
  double dense_s = 0;
  double experts_s = 0;
  double vram_per_card_gib = 0;
};

class Model {
 public:
  Model(const l0::Loader &loader, Fabric &fab, const std::string &model_dir, const ModelOptions &opt);
  Model(const Model &) = delete;
  Model &operator=(const Model &) = delete;
  ~Model();

  const Config &config() const { return cfg_; }
  const LoadStats &load_stats() const { return stats_; }
  int slots() const { return slots_; }
  int64_t capacity() const { return cap_; }
  int prefill_chunk() const { return chunk_; }
  int cards() const { return nc_; }

  void begin_sequence(int slot);
  void prefill(int slot, const int32_t *tokens, int n);
  int32_t prefill_pick();
  void prefill_logits(std::vector<float> &row);

  void step(const std::vector<int> &slots, const int32_t *tokens);
  void picks(int rows, int32_t *out);
  void logits(int rows, std::vector<float> &out);

 private:
  struct CardMem;
  struct LayerWeights;
  struct Scratch;

  void load_weights(const std::string &model_dir);
  void alloc_state_and_scratch();
  void run_blocks(int rows, bool is_prefill, int prefill_slot, int64_t pos0,
                  const int32_t *host_slot_ids, const int64_t *host_positions);
  void run_head(int rows, int last_row_only);
  void gemm_card(int c, int rows, const bf16 *x, const kernels::DenseWeights &w, float *y_f32, bf16 *y_b16 = nullptr);
  void all_reduce(int rows, int n, float *const part[kMaxCards], bf16 *const out[kMaxCards]);

  Fabric &fab_;
  Config cfg_;
  int nc_ = 2;
  int slots_ = 2;
  int64_t cap_ = 32768;
  int chunk_ = 256;
  int threads_ = 16;
  LoadStats stats_;

  // Host-pinned token embeddings [vocab][hidden] BF16 (read by embed_gather over PCIe: tiny per step)
  bf16 *embed_host_ = nullptr;

  std::vector<int64_t> pos_;  // [slots]
  int last_rows_ = 0;
  int last_pick_row_ = 0;

  std::unique_ptr<CardMem> card_[kMaxCards];
  int wire_parity_ = 0;
  int rows_wire_parity_ = 0;
};

}  // namespace xenithium::arch::nemochonk
