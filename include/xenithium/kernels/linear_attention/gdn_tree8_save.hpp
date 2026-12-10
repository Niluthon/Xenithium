// Xenithium · where the 8-row GDN tree core keeps a draft tree's only saved state. A branch row's parent state is saved
// when its first child starts and restored for the next child: with several saved rows always in GdnState::tree_S; with
// one (aux bit 48, rows.hpp) either in the work-group's shared local memory or in tree_S as well. Both forms store and
// load the same floats, so the choice moves no bit, only how many work-groups a core holds: the shared-memory form
// reserves the 64 KiB on every launch of the instance, trees without that save included. Host-only (no SYCL).
#pragma once

#include <cstdint>

#include "xenithium/kernels/linear_attention/gdn_core16_form.hpp"

namespace xenithium::kernels {

enum class GdnTree8Save : uint8_t {
  slm,  // in shared local memory: 118 KiB a work-group, one a core (the form the core was tuned with)
  tree_s,  // in tree_S like every other saved state: 54 KiB, two work-groups a core
};

// One value head's saved state (128 x 128 floats) in the shared-memory form.
inline constexpr int kGdnTree8SaveSlmBytes = kGdnCoreDim * kGdnCoreDim * static_cast<int>(sizeof(float));

// The work-group's shared local memory in `form`: the 8-row core's stage, conv rows, outputs and a / b partials
// (gdn_core_slm_bytes), plus the saved state in the shared-memory form; gdn_core.hpp asserts its own size against this.
[[nodiscard]] constexpr int gdn_tree8_slm_bytes(GdnTree8Save form) {
  return gdn_core_slm_bytes(kGdnCoreChunkRows) + (form == GdnTree8Save::slm ? kGdnTree8SaveSlmBytes : 0);
}
static_assert(gdn_tree8_slm_bytes(GdnTree8Save::slm) == 120'832 && gdn_tree8_slm_bytes(GdnTree8Save::tree_s) == 55'296);

}  // namespace xenithium::kernels
