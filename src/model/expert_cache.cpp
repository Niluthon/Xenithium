// Xenithium · the decode expert cache's policy: see model/expert_cache.hpp.
#include "xenithium/model/expert_cache.hpp"

#include <algorithm>
#include <stdexcept>

namespace xenithium::model {

ExpertCache::ExpertCache(int layers, int experts, int slots, const ExpertCacheOptions &o) : o_(o) {
  if (layers < 1 || experts < 1 || slots < 0 || o.budget < 0 || o.decay < 0 || o.decay > 1 || o.hysteresis < 1 || o.margin < 0)
    throw std::invalid_argument("expert cache: shape / options");
  const size_t n = static_cast<size_t>(layers) * static_cast<size_t>(experts);
  score_.assign(n, 0.0);
  slot_of_.assign(n, -1);
  held_.assign(static_cast<size_t>(slots), -1);
}

void ExpertCache::add_counts(const std::vector<double> &delta) {
  if (delta.size() != score_.size()) throw std::invalid_argument("expert cache: counts of another shape");
  for (size_t i = 0; i < delta.size(); ++i) score_[i] += delta[i];
}

void ExpertCache::set_scores(const std::vector<double> &scores) {
  if (scores.size() != score_.size()) throw std::invalid_argument("expert cache: scores of another shape");
  score_ = scores;
}

int ExpertCache::used() const {
  int n = 0;
  for (const int k : held_) n += k >= 0 ? 1 : 0;
  return n;
}

void ExpertCache::drop(int slot) {
  int &k = held_[static_cast<size_t>(slot)];
  if (k >= 0) slot_of_[static_cast<size_t>(k)] = -1;
  k = -1;
}

std::vector<ExpertCache::Move> ExpertCache::round(const std::vector<uint8_t> &eligible, int max_moves) {
  if (eligible.size() != score_.size()) throw std::invalid_argument("expert cache: eligible of another shape");
  std::vector<Move> mv;
  const int S = slots(), budget = max_moves >= 0 ? max_moves : o_.budget;
  if (S > 0 && budget > 0) {
    // the newcomers: eligible, not cached, read at all; the best first (ties: lower index)
    std::vector<int> cand;
    for (size_t k = 0; k < score_.size(); ++k)
      if (eligible[k] && slot_of_[k] < 0 && score_[k] > 0) cand.push_back(static_cast<int>(k));
    std::vector<int> empty, res;
    for (int s = 0; s < S; ++s) (held_[static_cast<size_t>(s)] < 0 ? empty : res).push_back(s);
    const size_t want = std::min<size_t>(cand.size(), static_cast<size_t>(budget));
    std::partial_sort(cand.begin(), cand.begin() + static_cast<std::ptrdiff_t>(want), cand.end(), [&](int a, int b) {
      return score_[static_cast<size_t>(a)] != score_[static_cast<size_t>(b)] ? score_[static_cast<size_t>(a)] > score_[static_cast<size_t>(b)] : a < b;
    });
    size_t ci = 0;
    // empty slots first: no one leaves, no hysteresis
    for (size_t i = 0; i < empty.size() && ci < want; ++i, ++ci) {
      const int k = cand[ci];
      mv.push_back({empty[i], -1, k, score_[static_cast<size_t>(k)]});
    }
    // then the weakest residents (ties: higher index leaves first) against the strongest newcomers left
    const size_t left = want - ci;
    if (left > 0 && !res.empty()) {
      const size_t r = std::min(left, res.size());
      auto weaker = [&](int a, int b) {
        const double sa = score_[static_cast<size_t>(held_[static_cast<size_t>(a)])], sb = score_[static_cast<size_t>(held_[static_cast<size_t>(b)])];
        return sa != sb ? sa < sb : held_[static_cast<size_t>(a)] > held_[static_cast<size_t>(b)];
      };
      std::partial_sort(res.begin(), res.begin() + static_cast<std::ptrdiff_t>(r), res.end(), weaker);
      for (size_t i = 0; i < r && ci < want; ++i, ++ci) {
        const int s = res[i], out = held_[static_cast<size_t>(s)], in = cand[ci];
        const double si = score_[static_cast<size_t>(in)], so = score_[static_cast<size_t>(out)];
        if (si <= so * o_.hysteresis + o_.margin) break;
        mv.push_back({s, out, in, si - so});
      }
    }
    for (const Move &m : mv) {
      if (m.out >= 0) slot_of_[static_cast<size_t>(m.out)] = -1;
      slot_of_[static_cast<size_t>(m.in)] = m.slot;
      held_[static_cast<size_t>(m.slot)] = m.in;
    }
  }
  moves_ += static_cast<int64_t>(mv.size());
  for (double &x : score_) x *= o_.decay;
  ++rounds_;
  return mv;
}

}  // namespace xenithium::model
