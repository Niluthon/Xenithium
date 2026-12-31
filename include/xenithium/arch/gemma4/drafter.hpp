// Xenithium · Gemma 4's drafter (the "assistant" checkpoint of a target): a small dense decoder without a KV of its own.
//
// A pass drafts one token per sequence. Its input is the last token's embedding (the target's table, scaled) beside a
// hidden row of the target's width, projected down; every layer attends to what the target wrote for its last layer of
// the same kind; the tied head's argmax is the draft and the output, projected back up, the next pass's hidden row. The
// first hidden row is the target's final norm at the row that gave the last token. Every pass of a round sits at one
// position, the last token's, and reads the positions before it. The passes chain on the card.
// Two cards: each holds the q heads that read its half of the target's KV and half of the head's rows; the rest runs on both.
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "xenithium/arch/gemma4/arch.hpp"
#include "xenithium/arch/gemma4/model.hpp"
#include "xenithium/kernels/head/head.hpp"
#include "xenithium/load/dense_store.hpp"

namespace xenithium::arch::gemma4 {

class Drafter {
 public:
  static constexpr int kMaxDepth = 15;
  Drafter(Fabric &fab, Model &target, const std::string &dir, int threads);
  Drafter(const Drafter &) = delete;
  Drafter &operator=(const Drafter &) = delete;
  ~Drafter();

  // One sequence of a round: its last token is at `length` (the target holds the positions before it).
  struct Seq {
    int slot = 0;
    int32_t token = 0;
    int depth = 0;
  };
  // Keeps row `row` of the target's last call as the slot's hidden row.
  void keep_hidden(int slot, int row);
  // Up to `depth` drafts per sequence (none past the slot's capacity).
  std::vector<std::vector<int32_t>> draft(const std::vector<Seq> &seqs);
  // The coupled noise of a sampled request's next drafts (kernels::draft_gumbel); inv_t 0: argmax.
  void sampling(int slot, uint64_t key, uint64_t pos, float inv_t);

  static size_t weight_bytes(const std::string &dir, int cards);  // one card's
  static size_t buffer_bytes(const DrafterConfig &c, int slots, int cards);

 private:
  struct Layer;
  struct Card;
  Fabric &fab_;
  Model &t_;
  DrafterConfig c_;
  std::unique_ptr<load::DenseStore> store_;
  std::vector<Card> card_;
  std::vector<kernels::DraftNoiseRec> noise_;
};

}  // namespace xenithium::arch::gemma4
