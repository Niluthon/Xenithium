// Xenithium · which form the QSA prompt score (qsa_rows' select batches) launches, as a pure function of the launch
// profile and the call. Every form sums the same products in the same order, so the choice moves no bit: the
// per-group form scores one 4-row group a work-group, the quad form four consecutive groups from one load of each key
// block (the key reads drop 4x, and so do the work-groups), the pages form (qsa_score_kt.cpp) eight rows a thread
// with whole 16-block key pages as the DPAS B operand, and it leaves each page's maximum for the select. qsa_rows
// launches by it; the host tests read the same rule. Host-only (no SYCL).
#pragma once

#include <array>
#include <cstdint>
#include <span>
#include <stdexcept>

#include "xenithium/rt/launch_profile.hpp"
#include "xenithium/rt/occupancy.hpp"

namespace xenithium::kernels {

enum class QsaScoreForm : uint8_t {
  per_group,  // a work-group per 4-row group (the form the decode shares)
  quad,  // a work-group per four 4-row groups, their queries in 16 KB of SLM
  pages,  // a 256-GRF thread per 8 rows, 16-block key pages as the B operand (qsa_score_kt.cpp)
};

inline constexpr int kQsaScoreItems = 16;  // ESIMD work-items (hardware threads) per score work-group
inline constexpr int kQsaScoreQuadGroups = 4;  // 4-row groups a quad work-group scores
inline constexpr int kQsaScoreQuadSlmBytes = kQsaScoreQuadGroups * 1024 * 4;  // their packed queries

// One score launch as the rule sees it: the segments of the batch, the 4-row groups of a segment, and the work-groups
// along the blocks (each item takes a run of blocks).
struct QsaScoreCall {
  int segments = 1;
  int row_groups = 1;
  int block_groups = 1;
};

// The score's launch in `form` for `call` (the pages form's grid does not follow from the call's 4-row groups).
[[nodiscard]] constexpr rt::LaunchShape qsa_score_launch(QsaScoreForm form, const QsaScoreCall &call) {
  if (form == QsaScoreForm::pages) throw std::invalid_argument("qsa_score_launch: the per-group and quad forms only");
  if (form == QsaScoreForm::quad) {
    const int quads = (call.row_groups + kQsaScoreQuadGroups - 1) / kQsaScoreQuadGroups;
    return {.group = {.threads = kQsaScoreItems, .slm_bytes = kQsaScoreQuadSlmBytes, .grf = rt::Grf::k128},
            .groups = int64_t{call.segments} * quads * call.block_groups};
  }
  return {.group = {.threads = kQsaScoreItems, .slm_bytes = 0, .grf = rt::Grf::k128},
          .groups = int64_t{call.segments} * call.row_groups * call.block_groups};
}

// In the order of the form names XEN_LAUNCH_FORMS takes (rt::kQsaScoreFormNames).
inline constexpr std::array kQsaScoreForms = {QsaScoreForm::per_group, QsaScoreForm::quad, QsaScoreForm::pages};
static_assert(kQsaScoreForms.size() == rt::launch_rule_info(rt::LaunchRule::qsa_score).forms.size());

// The pages form is the pick up to this many Xe cores: measured on a B65 (20 cores), not on a B70 (32).
inline constexpr int kQsaScorePagesMaxCores = 20;

// The prompt score's form for `call` on a card of profile `p`: pages up to kQsaScorePagesMaxCores; above it, quads
// when the per-group launch takes more than one wave of the card, else one group a work-group. The quads trade 4x
// fewer key reads for 4x fewer work-groups: worth it only while the per-group launch has parallelism to spare.
// Measured on a B70 (Qwen4-35B-A3B on one card, the score kernel per 4,096-row chunk, quads / per group): 0.60-0.65x
// where per group takes 3-4 waves (chunks below 16K in a 32K load), 1.3-1.8x where it takes under one wave (64-row
// launches from 16K on), 0.95x summed over a 98K load's chunks (per chunk 0.89-1.17x at 2.5-3 waves).
// XEN_LAUNCH_FORMS=qsa-score=<form> forces one.
[[nodiscard]] constexpr QsaScoreForm qsa_score_form(const rt::LaunchProfile &p, const QsaScoreCall &call) {
  if (const auto f = p.forced.forced(rt::LaunchRule::qsa_score)) return kQsaScoreForms[*f];
  if (p.xe_cores <= kQsaScorePagesMaxCores) return QsaScoreForm::pages;
  return rt::waves(p, qsa_score_launch(QsaScoreForm::per_group, call)) > 1 ? QsaScoreForm::quad : QsaScoreForm::per_group;
}

}  // namespace xenithium::kernels
