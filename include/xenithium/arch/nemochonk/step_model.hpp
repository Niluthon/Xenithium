// Xenithium · core::StepModel adapter over nemochonk::Model.
#pragma once

#include <vector>

#include "xenithium/arch/nemochonk/model.hpp"
#include "xenithium/core/batch_engine.hpp"

namespace xenithium::arch::nemochonk {

class StepModelAdapter final : public core::StepModel {
 public:
  explicit StepModelAdapter(Model &m) : m_(m) {}
  int slots() const override { return m_.slots(); }
  int64_t capacity() const override { return m_.capacity(); }
  int64_t vocab() const override { return m_.config().vocab; }
  int max_rows() const override { return m_.slots(); }
  int prefill_chunk() const override { return m_.prefill_chunk(); }
  void begin(int slot) override { m_.begin_sequence(slot); }
  void prefill(int slot, const int32_t *tokens, int n, int32_t) override { m_.prefill(slot, tokens, n); }
  int32_t prefill_pick() override { return m_.prefill_pick(); }
  void prefill_logits(std::vector<float> &row) override { m_.prefill_logits(row); }
  void step(const std::vector<int> &slots, const int32_t *tokens) override { m_.step(slots, tokens); }
  void picks(int rows, int32_t *out) override { m_.picks(rows, out); }
  void logits(int rows, std::vector<float> &out) override { m_.logits(rows, out); }

 private:
  Model &m_;
};

}  // namespace xenithium::arch::nemochonk
