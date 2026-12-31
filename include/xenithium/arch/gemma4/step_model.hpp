// Xenithium · core::StepModel adapter over gemma4::Model.
#pragma once

#include <algorithm>
#include <stdexcept>
#include <utility>
#include <vector>

#include "xenithium/arch/gemma4/drafter.hpp"
#include "xenithium/arch/gemma4/model.hpp"
#include "xenithium/core/batch_engine.hpp"
#include "xenithium/kernels/head/head.hpp"

namespace xenithium::arch::gemma4 {

class StepModelAdapter final : public core::StepModel {
 public:
  // drafter null: none. depths: the drafts a sequence gets in a step of 1, 2, ... sequences (the last holds for more).
  explicit StepModelAdapter(Model &m, Drafter *drafter = nullptr, std::vector<int> depths = {}) : m_(m), d_(drafter), depths_(std::move(depths)) {
    if (d_ && depths_.empty()) throw std::invalid_argument("gemma4: a drafter without draft depths");
  }
  int slots() const override { return m_.options().slots; }
  int64_t capacity() const override { return m_.capacity(); }
  int64_t vocab() const override { return m_.config().vocab; }
  int max_rows() const override { return d_ ? kStepRows : slots(); }
  int seg_rows_max() const override { return d_ ? 1 + Drafter::kMaxDepth : 1; }
  int prefill_chunk() const override { return m_.options().prefill_chunk; }
  void begin(int slot) override { m_.begin(slot); }
  void prefill(int slot, const int32_t *tokens, int n, int32_t) override {
    m_.prefill(slot, tokens, n);
    if (d_) d_->keep_hidden(slot, n - 1);
  }
  int32_t prefill_pick() override {
    int32_t t = 0;
    m_.picks(1, &t);
    return t;
  }
  void prefill_logits(std::vector<float> &row) override { logits(1, row); }
  bool prompt_logprobs() const override { return true; }
  void prefill_rows(int slot, const int32_t *tokens, int n, int32_t, const RowsFn &on_rows) override {
    m_.prefill(slot, tokens, n, false);
    if (d_) d_->keep_hidden(slot, n - 1);
    std::vector<float> z;
    for (int r = 0; r < n; r += kStepRows) {
      const int k = std::min(kStepRows, n - r);
      m_.prefill_head(r, k);
      logits(k, z);
      on_rows(r, k, z.data());
    }
    m_.prefill_head(n - 1, 1);  // what prefill_pick / prefill_logits read
  }
  void step(const std::vector<int> &slots, const int32_t *tokens) override {
    std::vector<Model::Row> rows;
    for (size_t i = 0; i < slots.size(); ++i) rows.push_back({slots[i], tokens[i]});
    m_.step(rows);
  }
  void picks(int rows, int32_t *out) override { m_.picks(rows, out); }
  void logits(int rows, std::vector<float> &out) override {
    out.resize(static_cast<size_t>(rows) * static_cast<size_t>(vocab()));
    m_.logits(0, rows, out.data());
  }
  int cand_tiles() const override { return HeadCands::max_tiles(); }
  int cand_cards() const override { return m_.cards() * kernels::head_select_parts(static_cast<int>(vocab()) / m_.cards()); }  // the parts a row's candidates come in
  int logits_cands(int rows, int T, std::vector<int32_t> &ids, std::vector<float> &vals) override { return m_.cands(rows, T, ids, vals, nullptr); }
  bool cand_masks() const override { return true; }
  int logits_cands_masked(int rows, int T, std::vector<int32_t> &ids, std::vector<float> &vals, const uint64_t *const *masks) override {
    return m_.cands(rows, T, ids, vals, masks);
  }

  // Drafts: a verify runs every segment's rows in one step, accept keeps a prefix of each and drafts all of them together.
  int draft_depth(int sequences) const override {
    if (!d_ || sequences < 1) return 0;
    return std::min(depths_[std::min(depths_.size(), static_cast<size_t>(sequences)) - 1], kStepRows / sequences - 1);
  }
  // ms, for the ratios between depths: the verify's rows, a drafter pass per further draft. The dense model reads its int4
  // matrices once per 8 rows (w4a16_gemm_rows on a group-32 matrix), so its steps cost by launches of 8.
  double spec_cost(int sequences, int rows) const override {
    if (!d_) return 0;
    const int all = sequences * rows;
    const Costs &c = kCosts[m_.config().moe ? 0 : 1][m_.cards() - 1];
    return c.step + c.launch * ((all + 7) / 8) + c.row * all + c.pass * (rows - 1);
  }
  int64_t kv_ahead(int depth) const override { return 1 + static_cast<int64_t>(depth); }  // the drafter writes no KV
  bool couples_filtered() const override { return true; }
  void draft_sampling(int slot, uint64_t key, uint64_t pos, float inv_t) override {
    if (d_) d_->sampling(slot, key, pos, inv_t);
  }
  std::vector<int32_t> first_drafts(int slot, int32_t first, int depth, int) override {
    return d_ ? d_->draft({{slot, first, depth}}).front() : std::vector<int32_t>{};
  }
  void verify(const std::vector<SpecSeg> &segs) override {
    std::vector<Model::Row> rows;
    segs_.clear();
    for (const SpecSeg &s : segs) {
      segs_.push_back({s.slot, static_cast<int>(rows.size()), m_.length(s.slot)});
      for (int r = 0; r < s.rows; ++r) rows.push_back({s.slot, s.tokens[r]});
    }
    m_.step(rows);
  }
  std::vector<std::vector<int32_t>> accept(const std::vector<SpecAccept> &a) override {
    std::vector<Drafter::Seq> seqs;
    for (size_t i = 0; i < a.size(); ++i) {
      const Seg &s = segs_.at(i);
      m_.keep(s.slot, s.length + a[i].n);
      d_->keep_hidden(s.slot, s.row0 + a[i].n - 1);
      seqs.push_back({s.slot, a[i].next[a[i].n - 1], a[i].depth});
    }
    return d_->draft(seqs);
  }

 private:
  struct Costs {  // ms: a step, a launch of 8 rows, a row, a drafter pass
    double step, launch, row, pass;
  };
  // [MoE, dense][one card, two], fitted to steps of 1-32 rows on B70s
  static constexpr Costs kCosts[2][2] = {{{11.5, 0, 1.2, 1.3}, {8.0, 0, 0.58, 1.0}}, {{0, 41.5, 1.0, 1.3}, {0, 21.5, 0.2, 1.0}}};
  struct Seg {  // of the last verify
    int slot = 0, row0 = 0;
    int64_t length = 0;
  };
  Model &m_;
  Drafter *d_ = nullptr;
  std::vector<int> depths_;
  std::vector<Seg> segs_;
};

}  // namespace xenithium::arch::gemma4
