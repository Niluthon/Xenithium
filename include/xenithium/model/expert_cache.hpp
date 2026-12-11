// Xenithium · the decode expert cache's policy, host side: `slots` VRAM slots that hold copies of cold experts. A cold
// expert keeps its pinned host copy while it is cached, so leaving the cache costs no copy (its table entry points back
// at the host copy); entering costs one host-to-card copy on the copy engine. Scores per (layer, expert): + the reads
// since the last round (the cards' histogram, once per decode step an expert is read in), x decay once a round. A round
// first fills empty slots with the best-scoring eligible experts, then moves the best eligible ones in place of the
// weakest residents while the newcomer's score > the resident's x hysteresis + margin: at most `budget` moves a round,
// the largest score gaps first. Host only: the engine (qwen38::Model, ModelOptions::expert_cache) feeds the counts, says
// which experts may enter (cold, in no other VRAM place, no copy of them in flight) and carries the moves out.
#pragma once

#include <cstdint>
#include <vector>

namespace xenithium::model {

struct ExpertCacheOptions {
  int budget = 32;          // moves per round (each one expert's host-to-card copy)
  double decay = 0.90;      // score decay per round
  double hysteresis = 1.5;  // a newcomer replaces a resident when its score > resident x hysteresis + margin
  double margin = 1.0;
};

class ExpertCache {
 public:
  struct Move {
    int slot;   // the slot the move fills
    int out;    // index (layer x experts + expert) that leaves the slot; -1: the slot was empty
    int in;     // index that enters it
    double gain;
  };
  ExpertCache(int layers, int experts, int slots, const ExpertCacheOptions &o);

  // Reads since the last round, [layer][expert] (uint32 wrap-safe deltas from the caller).
  void add_counts(const std::vector<double> &delta);
  // Scores as they are (a fresh cache seeded from the counts so far or a ranking): [layer][expert].
  void set_scores(const std::vector<double> &scores);
  // A round: the moves (resident() already shows them), then the decay. eligible [layer][expert] != 0: may enter.
  // max_moves >= 0 replaces the budget for this round (the first fill takes every slot at once).
  std::vector<Move> round(const std::vector<uint8_t> &eligible, int max_moves = -1);
  // The slot of index k (-1: not cached) and the index a slot holds (-1: empty).
  int slot_of(int k) const { return slot_of_[static_cast<size_t>(k)]; }
  int resident(int slot) const { return held_[static_cast<size_t>(slot)]; }
  // Empties a slot (the caller could not keep the expert there, or another VRAM place took it); its index is no longer
  // cached.
  void drop(int slot);

  int slots() const { return static_cast<int>(held_.size()); }
  int used() const;
  double score(int k) const { return score_[static_cast<size_t>(k)]; }
  int64_t rounds() const { return rounds_; }
  int64_t moves() const { return moves_; }
  const ExpertCacheOptions &options() const { return o_; }

 private:
  ExpertCacheOptions o_;
  std::vector<double> score_;   // [layer][expert]
  std::vector<int> slot_of_;    // [layer][expert] -> slot or -1
  std::vector<int> held_;       // [slot] -> index or -1
  int64_t rounds_ = 0, moves_ = 0;
};

}  // namespace xenithium::model
